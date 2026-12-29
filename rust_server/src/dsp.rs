//! Waterfall rendering + demod chain configuration for the Rust server.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

use germsdr_dsp::{spectrum_db, ComplexResampler, DemodChain};
use rustfft::num_complex::Complex32;

use crate::filter;

pub const WBFM_IF_RATE: u32 = 300_000;
pub const NFM_IF_RATE: u32 = 48_000;
pub const AM_IF_RATE: u32 = 48_000;
pub const SSB_IF_RATE: u32 = 48_000;
const BASE_RATE: f64 = 2_400_000.0;

// ---------------------------------------------------------------------------
// Window + bin encoding helpers
// ---------------------------------------------------------------------------

type WindowCache = Mutex<HashMap<usize, Arc<Vec<f32>>>>;

pub fn bh_window(n: usize) -> Arc<Vec<f32>> {
    static CACHE: OnceLock<WindowCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap();
    if let Some(w) = guard.get(&n) {
        return w.clone();
    }
    let w: Vec<f32> = filter::window_blackman_harris(n)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let arc = Arc::new(w);
    guard.insert(n, arc.clone());
    arc
}

pub fn encode_bins(db: &[f32]) -> Vec<u8> {
    const SCALE: f32 = 255.0 / 200.0;
    db.iter()
        .map(|&v| {
            let scaled = (v + 160.0) * SCALE;
            scaled.round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

fn map_spectrum(power_db: &[f32], nfft: usize, out_size: usize) -> Vec<f32> {
    if nfft == out_size {
        return power_db[..out_size].to_vec();
    }
    if nfft > out_size {
        let mut out = vec![-160.0f32; out_size];
        for (j, &v) in power_db.iter().take(nfft).enumerate() {
            let g = (j as u64 * out_size as u64 / nfft as u64) as usize;
            if g < out_size && v > out[g] {
                out[g] = v;
            }
        }
        return out;
    }
    let mut out = Vec::with_capacity(out_size);
    for i in 0..out_size {
        let src = (i as u64 * nfft as u64 / out_size as u64) as usize;
        out.push(power_db[src.min(nfft.saturating_sub(1))]);
    }
    out
}

/// Fraction(value).limit_denominator(max_den) equivalent.
fn limit_denominator(value: f64, max_den: u64) -> (u32, u32) {
    if !value.is_finite() || value <= 0.0 || max_den == 0 {
        return (1, 1);
    }
    let max_den_i = max_den as i64;
    let (mut p0, mut q0, mut p1, mut q1) = (0i64, 1i64, 1i64, 0i64);
    let mut n = value;
    loop {
        let a = n.floor() as i64;
        let q2 = q0 + a * q1;
        if q2 > max_den_i {
            break;
        }
        let p2 = p0 + a * p1;
        p0 = p1;
        q0 = q1;
        p1 = p2;
        q1 = q2;
        let frac = n - a as f64;
        if frac < 1e-15 {
            break;
        }
        n = 1.0 / frac;
        if n > 1e15 {
            break;
        }
    }
    let k = (max_den_i - q0) / q1;
    let bound1 = (p0 + k * p1) as f64 / (q0 + k * q1) as f64;
    let bound2 = p1 as f64 / q1 as f64;
    if (bound2 - value).abs() <= (bound1 - value).abs() {
        (p1.max(1) as u32, q1.max(1) as u32)
    } else {
        ((p0 + k * p1).max(1) as u32, (q0 + k * q1).max(1) as u32)
    }
}

/// Same balance as backend/dsp.py: about one row (~27 ms) of signal, but at
/// least 8192 points. Longer FFTs blur speech and Morse into vertical streaks.
fn zoom_target_nfft(slice_rate: f64, fft_size: usize) -> usize {
    let per_row = 1usize << (slice_rate / 36.6).max(1.0).log2().round() as u32;
    per_row.max(8192).min(fft_size)
}

// ---------------------------------------------------------------------------
// Per-client waterfall view (zoom/pan + sliding hi-res accumulator)
// ---------------------------------------------------------------------------

pub struct WaterfallView {
    pub zoom: f64,
    pub pan: f64,
    acc_key: Option<(u32, u32, u32, i64)>,
    acc: Vec<Complex32>,
    /// Down-converter state, continuous across blocks of the same view.
    mix_phase: f64,
    resampler: Option<ComplexResampler>,
}

impl WaterfallView {
    pub fn new() -> Self {
        Self {
            zoom: 1.0,
            pan: 0.5,
            acc_key: None,
            acc: Vec::new(),
            mix_phase: 0.0,
            resampler: None,
        }
    }

    pub fn set_zoom(&mut self, zoom: f64) {
        self.zoom = zoom.clamp(1.0, 64.0);
        self.set_pan(self.pan);
    }

    pub fn set_pan(&mut self, pan: f64) {
        // Keep the whole window inside the captured band: beyond the edge the
        // spectrum wraps around and shows ghosts from the opposite end.
        let half = 0.5 / self.zoom.max(1.0);
        self.pan = pan.clamp(half, 1.0 - half);
    }

    /// Returns (encoded uint8 bins, slice_center_hz, slice_rate_hz).
    pub fn compute(
        &mut self,
        iq: &[Complex32],
        fft_size: usize,
        sample_rate: u32,
        center_freq: f64,
    ) -> (Vec<u8>, f64, f64) {
        if self.zoom <= 1.0 || iq.is_empty() {
            let win_len = if !iq.is_empty() && iq.len() < fft_size {
                iq.len()
            } else {
                fft_size
            };
            let win = bh_window(win_len);
            let db = spectrum_db(iq, &win, fft_size);
            return (encode_bins(&db), center_freq, sample_rate as f64);
        }

        let zoom = self.zoom.min(64.0);
        let offset = self.pan - 0.5;
        let freq_shift = offset * sample_rate as f64;
        let slice_center = center_freq + freq_shift;

        let (up, down) = limit_denominator(1.0 / zoom, 256);
        let key = (
            sample_rate,
            up,
            down,
            slice_center.round() as i64,
        );
        if self.acc_key != Some(key) {
            self.acc.clear();
            self.acc_key = Some(key);
            self.mix_phase = 0.0;
            self.resampler = if up == down {
                None
            } else {
                ComplexResampler::new(up, down, &filter::resample_taps(up, down))
            };
        }

        let n = iq.len();
        let w = -2.0 * PI * freq_shift / sample_rate as f64;
        let mut shifted: Vec<Complex32> = Vec::with_capacity(n);
        for (i, s) in iq.iter().enumerate() {
            let phase = self.mix_phase + w * i as f64;
            let (sinp, cosp) = phase.sin_cos();
            let re = s.re * (cosp as f32) - s.im * (sinp as f32);
            let im = s.im * (cosp as f32) + s.re * (sinp as f32);
            shifted.push(Complex32::new(re, im));
        }

        self.mix_phase = (self.mix_phase + w * n as f64) % (2.0 * PI);
        let narrowed = match &mut self.resampler {
            Some(r) => r.process(&shifted),
            None => shifted,
        };
        let slice_rate = sample_rate as f64 * up as f64 / down as f64;

        let perceived_zoom = if slice_rate > 0.0 {
            BASE_RATE / slice_rate
        } else {
            zoom
        };
        let target_nfft = zoom_target_nfft(slice_rate, fft_size);
        self.acc.extend_from_slice(&narrowed);
        if self.acc.len() > target_nfft {
            let drop = self.acc.len() - target_nfft;
            self.acc.drain(0..drop);
        }

        let nfft_used = if self.acc.len() < target_nfft {
            let nacc = self.acc.len().max(1);
            (1usize << (nacc as f64).log2().floor() as u32).max(16)
        } else {
            target_nfft
        };
        let newest = &self.acc[self.acc.len().saturating_sub(nfft_used)..];
        // Zero-padding draws a smooth curve between the bins of a short FFT.
        let points = if nfft_used < fft_size { nfft_used * 2 } else { nfft_used };
        let mut db = spectrum_db(newest, &bh_window(nfft_used), points);
        // Early accumulator fill: shorter FFT bins are wider than display
        // bins; convert to display-bin noise bandwidth so first rows don't
        // appear white-hot compared with settled rows.
        if nfft_used < fft_size {
            let norm_db = 10.0 * (nfft_used as f32 / fft_size as f32).log10();
            for v in db.iter_mut() {
                *v += norm_db;
            }
        }
        let mut mapped = map_spectrum(&db, points, fft_size);
        // Keep the per-bin noise floor consistent across zoom levels (bin
        // width shrinks with zoom -> +10*log10(perceived_zoom) compensation).
        let zoom_comp = 10.0 * perceived_zoom.max(1.0).log10() as f32;
        for v in mapped.iter_mut() {
            *v += zoom_comp;
        }
        (encode_bins(&mapped), slice_center, slice_rate)
    }
}

// ---------------------------------------------------------------------------
// Demod chain configuration (mirrors backend/dsp.py's tap design)
// ---------------------------------------------------------------------------

fn channelize(chain: &mut DemodChain, sample_rate: u32, target_if: u32) -> u32 {
    if sample_rate <= target_if {
        return sample_rate;
    }
    let decim = (sample_rate / target_if).max(1);
    if decim <= 1 {
        return sample_rate;
    }
    let mut remaining = decim;
    while remaining > 1 {
        let step = [2u32, 3, 4, 5, 6, 7, 8]
            .into_iter()
            .find(|&f| remaining % f == 0)
            .unwrap_or(remaining);
        let taps = ((64 * step).min(513)) | 1;
        let h = filter::decim_lowpass(step, taps as usize);
        chain.configure_channel_stage(step, &h);
        remaining /= step;
    }
    sample_rate / decim
}

/// Smallest (up, down) within 25 ppm; mirrors `_resample_factors` in
/// backend/dsp.py, which explains why the exact ratio is not used.
fn resample_ratio(if_rate: u32, audio_rate: u32) -> (u32, u32) {
    let exact = audio_rate as f64 / if_rate.max(1) as f64;
    for limit in [64u64, 128, 256, 512, 1024, 2048, 4096] {
        let (up, down) = limit_denominator(exact, limit);
        if (up as f64 / down as f64 / exact - 1.0).abs() <= 25e-6 {
            return (up, down);
        }
    }
    let g = gcd(if_rate, audio_rate);
    (audio_rate / g, if_rate / g)
}

fn configure_resampler(chain: &mut DemodChain, if_rate: u32, audio_rate: u32) {
    let (up, down) = resample_ratio(if_rate, audio_rate);
    if up == down || up == 0 || down == 0 {
        chain.configure_resampler(1, 1, None);
    } else {
        let taps = filter::resample_taps(up, down);
        chain.configure_resampler(up, down, Some(&taps));
    }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Build a configured DemodChain for `mode` at the capture rate.
/// Mode strings: wbfm, nfm, am, usb, lsb, cw.
pub fn build_chain(
    mode: &str,
    sample_rate: u32,
    audio_rate: u32,
    bw: u32,
) -> Option<DemodChain> {
    let mode = mode.to_lowercase();
    let mode_id = match mode.as_str() {
        "wbfm" => 0,
        "am" => 1,
        "usb" => 2,
        "lsb" => 3,
        "cw" => 4,
        "nfm" => 5,
        _ => return None,
    };
    let mut chain = DemodChain::create(mode_id, sample_rate, audio_rate, bw)?;
    match mode.as_str() {
        "wbfm" => {
            let if_rate = channelize(&mut chain, sample_rate, WBFM_IF_RATE);
            let carson = 2 * (75_000 + bw as i64);
            let mut pre_bw = (if_rate as i64 / 2 - 10_000).min(carson).max(50_000);
            pre_bw = pre_bw.min(95_000);
            if pre_bw < if_rate as i64 / 2 - 5000 {
                let h = filter::lowpass_hamming(if_rate, pre_bw as f64, 511);
                chain.configure_pre_filter(Some(&h));
            } else {
                chain.configure_pre_filter(None);
            }
            let audio_bw = bw.min(if_rate / 2 - 1000).max(1000);
            let h = filter::lowpass_hamming(if_rate, audio_bw as f64, 127);
            chain.configure_audio_filter(Some(&h));
            configure_resampler(&mut chain, if_rate, audio_rate);
        }
        "nfm" => {
            let if_rate = channelize(&mut chain, sample_rate, NFM_IF_RATE);
            let h = filter::lowpass_hamming(if_rate, bw as f64 / 2.0, 511);
            chain.configure_pre_filter(Some(&h));
            // 300-3400 Hz voice band, without CTCSS tones and hiss.
            let low = filter::lowpass_hamming(audio_rate, 300.0, 511);
            let voice: Vec<f32> = filter::lowpass_hamming(audio_rate, 3_400.0, 511)
                .iter()
                .zip(&low)
                .map(|(high, low)| high - low)
                .collect();
            chain.configure_audio_filter(Some(&voice));
            configure_resampler(&mut chain, if_rate, audio_rate);
        }
        "am" => {
            let if_rate = channelize(&mut chain, sample_rate, AM_IF_RATE);
            // Channel filter before the non-linear envelope detector.
            if (bw as f64) < if_rate as f64 / 2.0 - 1000.0 {
                let h = filter::lowpass_hamming(if_rate, bw as f64, 511);
                chain.configure_pre_filter(Some(&h));
            } else {
                chain.configure_pre_filter(None);
            }
            let audio_bw = bw.min(audio_rate / 2 - 500).max(500);
            let h = filter::lowpass_hamming(audio_rate, audio_bw as f64, 127);
            chain.configure_audio_filter(Some(&h));
            configure_resampler(&mut chain, if_rate, audio_rate);
        }
        _ => {
            let if_rate = channelize(&mut chain, sample_rate, SSB_IF_RATE);
            // The chain shifts the passband centre to DC, applies this
            // half-width lowpass and shifts back (one-sided selection).
            let h = filter::lowpass_hamming(if_rate, bw as f64 / 2.0, 1023);
            chain.configure_pre_filter(Some(&h));
            chain.configure_audio_filter(None);
            configure_resampler(&mut chain, if_rate, audio_rate);
        }
    }
    Some(chain)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: u32 = 2_400_000;
    const BLOCK: usize = 65_536;

    fn tone(freq: f64, start: usize) -> Vec<Complex32> {
        (start..start + BLOCK)
            .map(|n| {
                let p = 2.0 * PI * ((freq / FS as f64 * n as f64) % 1.0);
                Complex32::new(0.1 * p.cos() as f32, 0.1 * p.sin() as f32)
            })
            .collect()
    }

    #[test]
    fn zoom_keeps_carrier_narrow_off_centre() {
        for zoom in [8.0, 10.7, 64.0] {
            let mut view = WaterfallView::new();
            view.set_zoom(zoom);
            view.set_pan(0.6234);
            let freq = 0.1234 * FS as f64 + 0.3 * FS as f64 / zoom;
            let mut bins = Vec::new();
            for i in 0..70 {
                bins = view.compute(&tone(freq, i * BLOCK), 32_768, FS, 0.0).0;
            }
            let max = *bins.iter().max().unwrap();
            // 1 step = 0.78 dB, so 50 steps is about 40 dB. 28 of 32768 bins is
            // under two pixels of a 1900 px window.
            let strong: Vec<usize> =
                (0..bins.len()).filter(|&i| bins[i] as i32 > max as i32 - 50).collect();
            assert!(strong[strong.len() - 1] - strong[0] <= 28, "zoom {zoom}: smeared");
        }
    }

    #[test]
    fn deep_zoom_shows_keying() {
        // 200 ms on, 200 ms off: slow Morse has to be visible as gaps.
        let mut view = WaterfallView::new();
        view.set_zoom(44.0);
        let mut levels = Vec::new();
        for i in 0..70 {
            let mut iq = tone(0.0, i * BLOCK);
            for (k, s) in iq.iter_mut().enumerate() {
                if ((i * BLOCK + k) / (FS as usize / 5)) % 2 == 1 {
                    *s = *s * 1e-4;
                }
            }
            let bins = view.compute(&iq, 32_768, FS, 0.0).0;
            levels.push(*bins.iter().max().unwrap() as i32);
        }
        let settled = &levels[20..];
        let depth = settled.iter().max().unwrap() - settled.iter().min().unwrap();
        assert!(depth > 25, "gaps only {depth} steps deep"); // 20 dB
    }

    #[test]
    fn nfm_demodulates_voice() {
        let mut chain = build_chain("nfm", FS, 48_000, 12_500).unwrap();
        let mut pcm = Vec::new();
        for block in 0..20 {
            let iq: Vec<Complex32> = (block * BLOCK..(block + 1) * BLOCK)
                .map(|n| {
                    let p = 2.0 * (2.0 * PI * 1000.0 * n as f64 / FS as f64).sin();
                    Complex32::new(0.1 * p.cos() as f32, 0.1 * p.sin() as f32)
                })
                .collect();
            pcm.extend(chain.process_block(&iq, 0.0, -160.0));
        }
        let tail = &pcm[pcm.len() / 2..];
        let peak = tail.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let crossings = tail.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
        let tone = crossings as f64 * 48_000.0 / tail.len() as f64;
        assert!((0.2..0.9).contains(&peak), "peak {peak}");
        assert!((tone - 1000.0).abs() < 10.0, "tone {tone}");
    }

    #[test]
    fn odd_rates_use_a_short_resampler() {
        assert_eq!(resample_ratio(300_000, 48_000), (4, 25));
        assert_eq!(resample_ratio(48_000, 48_000), (1, 1));
        assert_eq!(resample_ratio(341_333, 48_000), (9, 64));
        assert_eq!(resample_ratio(48_761, 48_000), (63, 64));
    }

    #[test]
    fn window_stays_inside_band() {
        let mut view = WaterfallView::new();
        view.set_zoom(32.0);
        view.set_pan(0.02);
        view.set_zoom(2.0);
        assert!((view.pan - 0.25).abs() < 1e-9);
    }

    #[test]
    fn ssb_selects_one_sideband() {
        let power = |mode: &str, freq: f64| {
            let mut chain = build_chain(mode, FS, 48_000, 3000).unwrap();
            for i in 0..10 {
                chain.process_block(&tone(freq, i * BLOCK), 0.0, -160.0);
            }
            chain.last_if_power()
        };
        assert!(power("usb", 1000.0) - power("usb", -1000.0) > 45.0);
        assert!(power("lsb", -1000.0) - power("lsb", 1000.0) > 45.0);
    }
}

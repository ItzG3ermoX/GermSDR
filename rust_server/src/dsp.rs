//! Waterfall rendering + demod chain configuration for the Rust server.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

use germsdr_dsp::{resample_poly_complex, spectrum_db, DemodChain};
use rustfft::num_complex::Complex32;

use crate::filter;

pub const WBFM_IF_RATE: u32 = 300_000;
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

fn zoom_target_nfft(zoom: f64, fft_size: usize) -> usize {
    let want = (fft_size as f64).max(2048.0 * zoom);
    let p2 = 1usize << (want.max(256.0).log2().ceil() as u32);
    p2.min(131_072)
}

// ---------------------------------------------------------------------------
// Per-client waterfall view (zoom/pan + sliding hi-res accumulator)
// ---------------------------------------------------------------------------

pub struct WaterfallView {
    pub zoom: f64,
    pub pan: f64,
    acc_key: Option<(u32, u32, u32, i64)>,
    acc: Vec<Complex32>,
}

impl WaterfallView {
    pub fn new() -> Self {
        Self {
            zoom: 1.0,
            pan: 0.5,
            acc_key: None,
            acc: Vec::new(),
        }
    }

    pub fn set_zoom(&mut self, zoom: f64) {
        self.zoom = zoom.clamp(1.0, 64.0);
    }

    pub fn set_pan(&mut self, pan: f64) {
        self.pan = pan.clamp(0.0, 1.0);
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

        let n = iq.len();
        let w = -2.0 * PI * freq_shift / sample_rate as f64;
        let mut shifted: Vec<Complex32> = Vec::with_capacity(n);
        for (i, s) in iq.iter().enumerate() {
            let phase = w * i as f64;
            let (sinp, cosp) = phase.sin_cos();
            let re = s.re * (cosp as f32) - s.im * (sinp as f32);
            let im = s.im * (cosp as f32) + s.re * (sinp as f32);
            shifted.push(Complex32::new(re, im));
        }

        let (up, down) = limit_denominator(1.0 / zoom, 256);
        let narrowed = if up == down {
            shifted
        } else {
            let taps = filter::resample_taps(up, down);
            resample_poly_complex(&shifted, up, down, &taps)
        };
        let slice_rate = sample_rate as f64 * up as f64 / down as f64;

        let perceived_zoom = if slice_rate > 0.0 {
            BASE_RATE / slice_rate
        } else {
            zoom
        };
        let target_nfft = zoom_target_nfft(perceived_zoom, fft_size);
        let key = (
            sample_rate,
            up,
            down,
            slice_center.round() as i64,
        );
        if self.acc_key != Some(key) {
            self.acc.clear();
            self.acc_key = Some(key);
        }
        self.acc.extend_from_slice(&narrowed);
        if self.acc.len() > target_nfft {
            let drop = self.acc.len() - target_nfft;
            self.acc.drain(0..drop);
        }

        let db = if self.acc.len() < target_nfft {
            let nacc = self.acc.len().max(1);
            let nfft = (1usize << (nacc as f64).log2().floor() as u32).max(16);
            let win = bh_window(nfft);
            spectrum_db(&self.acc, &win, nfft)
        } else {
            let win = bh_window(target_nfft);
            spectrum_db(&self.acc[self.acc.len() - target_nfft..], &win, target_nfft)
        };
        let mut db = db;
        let nfft_used = db.len();
        // Early accumulator fill: shorter FFT bins are wider than display
        // bins; convert to display-bin noise bandwidth so first rows don't
        // appear white-hot compared with settled rows.
        if nfft_used < fft_size {
            let norm_db = 10.0 * (nfft_used as f32 / fft_size as f32).log10();
            for v in db.iter_mut() {
                *v += norm_db;
            }
        }
        let mut mapped = map_spectrum(&db, nfft_used, fft_size);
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

fn configure_resampler(chain: &mut DemodChain, if_rate: u32, audio_rate: u32) {
    let g = gcd(if_rate, audio_rate);
    let up = audio_rate / g;
    let down = if_rate / g;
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
/// Mode strings: wbfm, am, usb, lsb, cw.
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
        "am" => {
            let if_rate = channelize(&mut chain, sample_rate, AM_IF_RATE);
            chain.configure_pre_filter(None);
            let audio_bw = bw.min(audio_rate / 2 - 500).max(500);
            let h = filter::lowpass_hamming(audio_rate, audio_bw as f64, 127);
            chain.configure_audio_filter(Some(&h));
            configure_resampler(&mut chain, if_rate, audio_rate);
        }
        _ => {
            let if_rate = channelize(&mut chain, sample_rate, SSB_IF_RATE);
            // CW: carrier is shifted to +700 Hz BFO pitch; widen the USB
            // lowpass by the pitch + half the selected CW bandwidth.
            let cutoff = if mode == "cw" {
                700.0 + bw as f64 / 2.0
            } else {
                bw as f64
            };
            let h = filter::lowpass_hamming(if_rate, cutoff, 255);
            chain.configure_pre_filter(Some(&h));
            chain.configure_audio_filter(None);
            configure_resampler(&mut chain, if_rate, audio_rate);
        }
    }
    Some(chain)
}

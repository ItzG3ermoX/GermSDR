//! FIR filter design + window helpers for the pure-Rust server.
//!
//! These mirror the SciPy designs used by the Python backend closely enough
//! for audio/waterfall use: Hamming/Blackman/Kaiser windowed-sinc lowpasses,
//! scipy-style `firwin` scaling (unit DC gain), Kaiser resampler taps, and a
//! periodic Blackman-Harris window for spectra.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let y = x * x / 4.0;
    for k in 1..80 {
        term *= y / ((k * k) as f64);
        sum += term;
        if term.abs() < 1e-16 * sum.abs() {
            break;
        }
    }
    sum
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

pub fn window_hamming(n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0; n];
    }
    let denom = (n - 1) as f64;
    (0..n)
        .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f64 / denom).cos())
        .collect()
}

pub fn window_blackman(n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0; n];
    }
    let denom = (n - 1) as f64;
    (0..n)
        .map(|i| {
            let x = 2.0 * PI * i as f64 / denom;
            0.42 - 0.5 * x.cos() + 0.08 * (2.0 * x).cos()
        })
        .collect()
}

pub fn window_kaiser(n: usize, beta: f64) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0; n];
    }
    let denom = (n - 1) as f64;
    let i0b = bessel_i0(beta);
    (0..n)
        .map(|i| {
            let r = 2.0 * i as f64 / denom - 1.0;
            bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b
        })
        .collect()
}

/// Periodic Blackman-Harris window (matches scipy blackmanharris(sym=False)).
pub fn window_blackman_harris(n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|i| {
            let x = 2.0 * PI * i as f64 / n as f64;
            0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos() - 0.01168 * (3.0 * x).cos()
        })
        .collect()
}

/// scipy.signal.firwin-style windowed-sinc lowpass. `cutoff_nyquist` is
/// normalised so 1.0 = Nyquist; result is scaled to unit DC gain.
pub fn firwin_lowpass(numtaps: usize, cutoff_nyquist: f64, window: &[f64]) -> Vec<f32> {
    if numtaps == 0 {
        return Vec::new();
    }
    let m = (numtaps - 1) as f64 / 2.0;
    let mut h: Vec<f64> = (0..numtaps)
        .map(|i| cutoff_nyquist * sinc(cutoff_nyquist * (i as f64 - m)) * window[i])
        .collect();
    let sum: f64 = h.iter().sum();
    if sum.abs() > 1e-12 {
        for v in &mut h {
            *v /= sum;
        }
    }
    h.into_iter().map(|v| v as f32).collect()
}

/// Hamming lowpass with cutoff in Hz at `sample_rate` (matches Python _lowpass).
pub fn lowpass_hamming(sample_rate: u32, cutoff_hz: f64, taps: usize) -> Vec<f32> {
    let nyq = sample_rate as f64 / 2.0;
    let norm = (cutoff_hz / nyq).min(0.99);
    firwin_lowpass(taps, norm, &window_hamming(taps))
}

/// Steep Blackman anti-alias FIR for one channelizer decimation stage.
pub fn decim_lowpass(step: u32, taps: usize) -> Vec<f32> {
    let cutoff = (0.85 / step as f64).min(0.95);
    firwin_lowpass(taps, cutoff, &window_blackman(taps))
}

/// Kaiser-windowed resampler taps at the upsampled rate, gain `up`.
pub fn resample_taps_owned(up: u32, down: u32) -> Vec<f32> {
    let max = up.max(down);
    if max == 0 || up == down {
        return Vec::new();
    }
    let half = 10 * max as usize;
    let numtaps = 2 * half + 1;
    let cutoff = 1.0 / max as f64;
    let mut h = firwin_lowpass(numtaps, cutoff, &window_kaiser(numtaps, 8.0));
    let g = up as f32;
    for v in &mut h {
        *v *= g;
    }
    h
}

type TapCache = Mutex<HashMap<(u32, u32), Arc<Vec<f32>>>>;

pub fn resample_taps(up: u32, down: u32) -> Arc<Vec<f32>> {
    static CACHE: OnceLock<TapCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap();
    if let Some(existing) = guard.get(&(up, down)) {
        return existing.clone();
    }
    let taps = Arc::new(resample_taps_owned(up, down));
    guard.insert((up, down), taps.clone());
    taps
}

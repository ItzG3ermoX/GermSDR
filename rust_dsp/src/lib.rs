//! GermSDR native DSP kernels (C ABI, loaded from Python via ctypes).
//!
//! Exposes hot-path primitives and a complete streaming demodulation chain so
//! the Python backend can offload real-time DSP without a Python-specific
//! extension ABI:
//!   * spectrum FFT -> dBFS (windowed, fftshifted)
//!   * stateful complex FIR filter
//!   * stateful real FIR filter
//!   * stateful multistage complex FIR decimator (IQ channelizer)
//!   * stateful polyphase rational resampler
//!   * full demodulation chain (frequency shift, channelize, WBFM/AM/SSB/CW,
//!     de-emphasis, resampling, AGC/FM leveller, mute ramp, squelch)
//!
//! All buffers are passed as raw f32 pointers; complex64 data is interleaved
//! (re, im). State objects are opaque pointers created/freed by the caller.

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::ptr;
use std::slice;
use std::sync::Arc;

use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

/// Bump together with ABI_VERSION in backend/native.py when the meaning of the
/// parameters/taps passed over the C ABI changes.
pub const DSP_ABI_VERSION: u32 = 4;

#[no_mangle]
pub extern "C" fn germsdr_dsp_abi_version() -> u32 {
    DSP_ABI_VERSION
}

// ---------------------------------------------------------------------------
// Shared FIR dot-product helpers (taps are stored reversed for contiguous
// forward reads; unrolled loops give the compiler independent accumulators).
// ---------------------------------------------------------------------------

#[inline]
fn dot_complex(taps: &[f32], w: &[Complex32]) -> (f32, f32) {
    let mut re0 = 0.0f32;
    let mut re1 = 0.0f32;
    let mut re2 = 0.0f32;
    let mut re3 = 0.0f32;
    let mut im0 = 0.0f32;
    let mut im1 = 0.0f32;
    let mut im2 = 0.0f32;
    let mut im3 = 0.0f32;
    let mut tc = taps.chunks_exact(4);
    let mut wc = w.chunks_exact(4);
    for (t, x) in tc.by_ref().zip(wc.by_ref()) {
        re0 += t[0] * x[0].re;
        re1 += t[1] * x[1].re;
        re2 += t[2] * x[2].re;
        re3 += t[3] * x[3].re;
        im0 += t[0] * x[0].im;
        im1 += t[1] * x[1].im;
        im2 += t[2] * x[2].im;
        im3 += t[3] * x[3].im;
    }
    let mut re = (re0 + re1) + (re2 + re3);
    let mut im = (im0 + im1) + (im2 + im3);
    for (t, x) in tc.remainder().iter().zip(wc.remainder().iter()) {
        re += t * x.re;
        im += t * x.im;
    }
    (re, im)
}

#[inline]
fn dot_real(taps: &[f32], w: &[f32]) -> f32 {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;
    let mut tc = taps.chunks_exact(8);
    let mut wc = w.chunks_exact(8);
    for (t, x) in tc.by_ref().zip(wc.by_ref()) {
        a0 += t[0] * x[0];
        a1 += t[1] * x[1];
        a2 += t[2] * x[2];
        a3 += t[3] * x[3];
        a4 += t[4] * x[4];
        a5 += t[5] * x[5];
        a6 += t[6] * x[6];
        a7 += t[7] * x[7];
    }
    let mut acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    for (t, x) in tc.remainder().iter().zip(wc.remainder().iter()) {
        acc += t * x;
    }
    acc
}

#[inline]
fn signal_power_db(iq: &[Complex32]) -> f32 {
    if iq.is_empty() {
        return -160.0;
    }
    let sum: f64 = iq
        .iter()
        .map(|c| (c.re as f64) * (c.re as f64) + (c.im as f64) * (c.im as f64))
        .sum();
    let power = sum / iq.len() as f64;
    let eps = power.max(1e-18);
    (10.0 * eps.log10()) as f32
}

// ---------------------------------------------------------------------------
// FFT spectrum
// ---------------------------------------------------------------------------

struct FftCache {
    planner: FftPlanner<f32>,
    plans: HashMap<usize, Arc<dyn Fft<f32>>>,
    buf: Vec<Complex32>,
    out: Vec<f32>,
}

impl FftCache {
    fn new() -> Self {
        Self {
            planner: FftPlanner::new(),
            plans: HashMap::new(),
            buf: Vec::new(),
            out: Vec::new(),
        }
    }

    fn plan(&mut self, n: usize) -> Arc<dyn Fft<f32>> {
        if let Some(plan) = self.plans.get(&n) {
            return plan.clone();
        }
        let plan = self.planner.plan_fft_forward(n);
        self.plans.insert(n, plan.clone());
        plan
    }
}

thread_local! {
    static FFT_CACHE: RefCell<FftCache> = RefCell::new(FftCache::new());
}

/// Windowed FFT power spectrum in dBFS, fftshifted (DC at index nfft/2).
#[no_mangle]
pub unsafe extern "C" fn germsdr_spectrum_db(
    iq: *const f32,
    n_samples: usize,
    window: *const f32,
    win_len: usize,
    window_norm: f32,
    nfft: usize,
    out: *mut f32,
) -> i32 {
    if out.is_null() || nfft == 0 || (n_samples > 0 && iq.is_null()) {
        return -1;
    }
    let iq_slice: &[f32] = if n_samples > 0 {
        slice::from_raw_parts(iq, n_samples.saturating_mul(2))
    } else {
        &[]
    };
    let win: &[f32] = if !window.is_null() && win_len > 0 {
        slice::from_raw_parts(window, win_len)
    } else {
        &[]
    };
    let norm = if window_norm.is_finite() && window_norm > 1e-9 {
        window_norm as f64
    } else {
        1e-9
    };

    FFT_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.buf.len() < nfft {
            cache.buf.resize(nfft, Complex32::new(0.0, 0.0));
            cache.out.resize(nfft, 0.0);
        }
        let n = n_samples.min(nfft);
        {
            let buf = &mut cache.buf[..nfft];
            for (i, slot) in buf.iter_mut().enumerate() {
                if i < n {
                    let mut re = iq_slice[2 * i];
                    let mut im = iq_slice[2 * i + 1];
                    if i < win.len() {
                        let w = win[i];
                        re *= w;
                        im *= w;
                    }
                    *slot = Complex32::new(re, im);
                } else {
                    *slot = Complex32::new(0.0, 0.0);
                }
            }
        }
        let plan = cache.plan(nfft);
        plan.process(&mut cache.buf[..nfft]);

        let FftCache {
            buf,
            out: out_cache,
            ..
        } = &mut *cache;
        let half = nfft / 2;
        for i in 0..nfft {
            let idx = (i + half) % nfft;
            let c = buf[idx];
            let re = c.re as f64;
            let im = c.im as f64;
            let mag = (re * re + im * im).sqrt();
            out_cache[i] = (20.0 * (mag / norm + 1e-12).log10()) as f32;
        }
        let out_slice = slice::from_raw_parts_mut(out, nfft);
        out_slice.copy_from_slice(&out_cache[..nfft]);
    });
    0
}

/// Safe Rust API: windowed, fftshifted dBFS spectrum of complex samples.
/// `window` is applied to the first min(window.len(), nfft) samples; the rest
/// are zero-padded. Normalisation uses the window's coherent gain (sum).
pub fn spectrum_db(iq: &[Complex32], window: &[f32], nfft: usize) -> Vec<f32> {
    if nfft == 0 {
        return Vec::new();
    }
    let norm = {
        let s: f64 = window.iter().map(|&w| w as f64).sum();
        if s > 1e-9 { s } else { 1e-9 }
    };
    let mut out = vec![0.0f32; nfft];
    FFT_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.buf.len() < nfft {
            cache.buf.resize(nfft, Complex32::new(0.0, 0.0));
            cache.out.resize(nfft, 0.0);
        }
        let n = iq.len().min(nfft);
        {
            let buf = &mut cache.buf[..nfft];
            for (i, slot) in buf.iter_mut().enumerate() {
                if i < n {
                    let mut s = iq[i];
                    if i < window.len() {
                        let w = window[i];
                        s.re *= w;
                        s.im *= w;
                    }
                    *slot = s;
                } else {
                    *slot = Complex32::new(0.0, 0.0);
                }
            }
        }
        let plan = cache.plan(nfft);
        plan.process(&mut cache.buf[..nfft]);
        let FftCache { buf, out: out_cache, .. } = &mut *cache;
        let half = nfft / 2;
        for i in 0..nfft {
            let idx = (i + half) % nfft;
            let c = buf[idx];
            let re = c.re as f64;
            let im = c.im as f64;
            let mag = (re * re + im * im).sqrt();
            out_cache[i] = (20.0 * (mag / norm + 1e-12).log10()) as f32;
        }
        out.copy_from_slice(&out_cache[..nfft]);
    });
    out
}

/// Safe Rust API: streaming polyphase rational resampler for complex IQ.
/// History and output timing carry over between blocks, so consecutive blocks
/// join without a phase or timing jump. `taps` are designed at the upsampled
/// rate.
pub struct ComplexResampler {
    up: u64,
    down: u64,
    phases: Vec<Vec<f32>>,
    /// Last `hist_len` input samples.
    buf: Vec<Complex32>,
    hist_len: usize,
    /// Position of the next output, in 1/up input samples from the start of
    /// the next block.
    next_pos: u64,
}

impl ComplexResampler {
    pub fn new(up: u32, down: u32, taps: &[f32]) -> Option<Self> {
        if up == 0 || down == 0 || taps.is_empty() {
            return None;
        }
        let up_u = up as usize;
        let phases: Vec<Vec<f32>> = (0..up_u)
            .map(|p| {
                let mut v: Vec<f32> = taps.iter().skip(p).step_by(up_u).copied().collect();
                v.reverse();
                v
            })
            .collect();
        let hist_len = phases.iter().map(Vec::len).max().unwrap_or(1).max(1) - 1;
        Some(Self {
            up: up as u64,
            down: down as u64,
            phases,
            buf: vec![Complex32::new(0.0, 0.0); hist_len],
            hist_len,
            next_pos: 0,
        })
    }

    pub fn process(&mut self, input: &[Complex32]) -> Vec<Complex32> {
        self.buf.extend_from_slice(input);
        let end = input.len() as u64 * self.up;
        let mut out = Vec::with_capacity((end / self.down) as usize + 1);
        while self.next_pos < end {
            let q = (self.next_pos / self.up) as usize;
            let taps = &self.phases[(self.next_pos % self.up) as usize];
            let stop = self.hist_len + q + 1;
            let (re, im) = dot_complex(taps, &self.buf[stop - taps.len()..stop]);
            out.push(Complex32::new(re, im));
            self.next_pos += self.down;
        }
        self.next_pos -= end;
        self.buf.drain(..input.len());
        out
    }
}

// ---------------------------------------------------------------------------
// Stateful complex FIR filter (real taps applied to complex data)
// ---------------------------------------------------------------------------

pub struct FirComplex {
    taps: Vec<f32>,
    hist: Vec<Complex32>,
    work: Vec<Complex32>,
}

impl FirComplex {
    fn from_taps(taps: &[f32]) -> Self {
        let mut reversed = taps.to_vec();
        reversed.reverse();
        Self {
            taps: reversed,
            hist: vec![Complex32::new(0.0, 0.0); taps.len().saturating_sub(1)],
            work: Vec::new(),
        }
    }

    fn process_vec(&mut self, input: &[Complex32], out: &mut Vec<Complex32>) {
        out.clear();
        let n = input.len();
        if n == 0 || self.taps.is_empty() {
            return;
        }
        let l = self.taps.len();
        let hist_len = l - 1;
        self.work.clear();
        self.work.extend_from_slice(&self.hist);
        self.work.extend_from_slice(input);
        out.reserve(n);
        let taps = &self.taps;
        let work = &self.work;
        for j in 0..n {
            let (re, im) = dot_complex(taps, &work[j..j + l]);
            out.push(Complex32::new(re, im));
        }
        if hist_len > 0 {
            let start = self.work.len() - hist_len;
            self.hist.copy_from_slice(&self.work[start..]);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_fir_complex_new(
    taps: *const f32,
    taps_len: usize,
) -> *mut FirComplex {
    if taps.is_null() || taps_len == 0 {
        return ptr::null_mut();
    }
    let taps_slice = slice::from_raw_parts(taps, taps_len);
    Box::into_raw(Box::new(FirComplex::from_taps(taps_slice)))
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_fir_complex_free(st: *mut FirComplex) {
    if !st.is_null() {
        drop(Box::from_raw(st));
    }
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_fir_complex_process(
    st: *mut FirComplex,
    input: *const f32,
    n: usize,
    out: *mut f32,
) -> i32 {
    if st.is_null() {
        return -1;
    }
    let fir = &mut *st;
    if n == 0 {
        return 0;
    }
    if input.is_null() || out.is_null() {
        return -1;
    }
    let inp = slice::from_raw_parts(input, n.saturating_mul(2));
    let l = fir.taps.len();
    let hist_len = l - 1;

    fir.work.clear();
    fir.work.extend_from_slice(&fir.hist);
    for i in 0..n {
        fir.work.push(Complex32::new(inp[2 * i], inp[2 * i + 1]));
    }

    let out_slice = slice::from_raw_parts_mut(out, n.saturating_mul(2));
    let taps = &fir.taps;
    let work = &fir.work;
    for j in 0..n {
        let (re, im) = dot_complex(taps, &work[j..j + l]);
        out_slice[2 * j] = re;
        out_slice[2 * j + 1] = im;
    }

    if hist_len > 0 {
        let start = fir.work.len() - hist_len;
        fir.hist.copy_from_slice(&fir.work[start..]);
    }
    0
}

// ---------------------------------------------------------------------------
// Stateful real FIR filter
// ---------------------------------------------------------------------------

pub struct FirReal {
    taps: Vec<f32>,
    hist: Vec<f32>,
    work: Vec<f32>,
}

impl FirReal {
    fn from_taps(taps: &[f32], init: f32) -> Self {
        let mut reversed = taps.to_vec();
        reversed.reverse();
        Self {
            taps: reversed,
            hist: vec![init; taps.len().saturating_sub(1)],
            work: Vec::new(),
        }
    }

    fn process_vec(&mut self, input: &[f32], out: &mut Vec<f32>) {
        out.clear();
        let n = input.len();
        if n == 0 || self.taps.is_empty() {
            return;
        }
        let l = self.taps.len();
        let hist_len = l - 1;
        self.work.clear();
        self.work.extend_from_slice(&self.hist);
        self.work.extend_from_slice(input);
        out.reserve(n);
        let taps = &self.taps;
        let work = &self.work;
        for j in 0..n {
            out.push(dot_real(taps, &work[j..j + l]));
        }
        if hist_len > 0 {
            let start = self.work.len() - hist_len;
            self.hist.copy_from_slice(&self.work[start..]);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_fir_real_new(
    taps: *const f32,
    taps_len: usize,
    init: f32,
) -> *mut FirReal {
    if taps.is_null() || taps_len == 0 {
        return ptr::null_mut();
    }
    let taps_slice = slice::from_raw_parts(taps, taps_len);
    Box::into_raw(Box::new(FirReal::from_taps(taps_slice, init)))
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_fir_real_free(st: *mut FirReal) {
    if !st.is_null() {
        drop(Box::from_raw(st));
    }
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_fir_real_process(
    st: *mut FirReal,
    input: *const f32,
    n: usize,
    out: *mut f32,
) -> i32 {
    if st.is_null() {
        return -1;
    }
    let fir = &mut *st;
    if n == 0 {
        return 0;
    }
    if input.is_null() || out.is_null() {
        return -1;
    }
    let inp = slice::from_raw_parts(input, n);
    let l = fir.taps.len();
    let hist_len = l - 1;

    fir.work.clear();
    fir.work.extend_from_slice(&fir.hist);
    fir.work.extend_from_slice(inp);

    let out_slice = slice::from_raw_parts_mut(out, n);
    let taps = &fir.taps;
    let work = &fir.work;
    for j in 0..n {
        out_slice[j] = dot_real(taps, &work[j..j + l]);
    }

    if hist_len > 0 {
        let start = fir.work.len() - hist_len;
        fir.hist.copy_from_slice(&fir.work[start..]);
    }
    0
}

// ---------------------------------------------------------------------------
// Stateful multistage complex FIR decimator (IQ channelizer)
// ---------------------------------------------------------------------------

struct DecimStage {
    step: usize,
    taps: Vec<f32>,
    hist: Vec<Complex32>,
    /// Cumulative number of input samples seen by this stage, modulo `step`.
    phase: usize,
    work: Vec<Complex32>,
    out: Vec<Complex32>,
}

pub struct Decimator {
    stages: Vec<DecimStage>,
}

impl Decimator {
    fn new() -> Self {
        Self { stages: Vec::new() }
    }

    fn add_stage(&mut self, step: u32, taps: &[f32]) {
        let mut reversed = taps.to_vec();
        reversed.reverse();
        self.stages.push(DecimStage {
            step: step as usize,
            taps: reversed,
            hist: vec![Complex32::new(0.0, 0.0); taps.len().saturating_sub(1)],
            phase: 0,
            work: Vec::new(),
            out: Vec::new(),
        });
    }

    fn process_vec(&mut self, input: &[Complex32]) -> Vec<Complex32> {
        if input.is_empty() {
            return Vec::new();
        }
        if self.stages.is_empty() {
            return input.to_vec();
        }
        let mut current: Vec<Complex32> = input.to_vec();
        for stage in self.stages.iter_mut() {
            let len = current.len();
            if len == 0 {
                continue;
            }
            let l = stage.taps.len();
            let hist_len = l - 1;
            stage.work.clear();
            stage.work.extend_from_slice(&stage.hist);
            stage.work.extend_from_slice(&current);

            stage.out.clear();
            let step = stage.step;
            let start = if stage.phase == 0 { 0 } else { step - stage.phase };
            let taps = &stage.taps;
            let work = &stage.work;
            // Only compute the FIR outputs that survive decimation.
            let mut j = start;
            while j < len {
                let (re, im) = dot_complex(taps, &work[j..j + l]);
                stage.out.push(Complex32::new(re, im));
                j += step;
            }
            if hist_len > 0 {
                let hist_start = stage.work.len() - hist_len;
                stage.hist.copy_from_slice(&stage.work[hist_start..]);
            }
            stage.phase = (stage.phase + len) % step;
            std::mem::swap(&mut current, &mut stage.out);
        }
        current
    }
}

#[no_mangle]
pub extern "C" fn germsdr_decim_new() -> *mut Decimator {
    Box::into_raw(Box::new(Decimator::new()))
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_decim_free(st: *mut Decimator) {
    if !st.is_null() {
        drop(Box::from_raw(st));
    }
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_decim_add_stage(
    st: *mut Decimator,
    step: u32,
    taps: *const f32,
    taps_len: usize,
) -> i32 {
    if st.is_null() || taps.is_null() || taps_len == 0 || step == 0 {
        return -1;
    }
    let dec = &mut *st;
    dec.add_stage(step, slice::from_raw_parts(taps, taps_len));
    0
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_decim_process(
    st: *mut Decimator,
    input: *const f32,
    n: usize,
    out: *mut f32,
    out_cap: usize,
) -> isize {
    if st.is_null() {
        return -1;
    }
    let dec = &mut *st;
    if n > 0 && input.is_null() {
        return -1;
    }
    if n == 0 {
        return 0;
    }
    let inp = slice::from_raw_parts(input, n.saturating_mul(2));
    let mut current: Vec<Complex32> = Vec::with_capacity(n);
    for i in 0..n {
        current.push(Complex32::new(inp[2 * i], inp[2 * i + 1]));
    }
    let result = dec.process_vec(&current);
    if result.len() > out_cap || out.is_null() {
        return -1;
    }
    let out_slice = slice::from_raw_parts_mut(out, result.len().saturating_mul(2));
    for (i, c) in result.iter().enumerate() {
        out_slice[2 * i] = c.re;
        out_slice[2 * i + 1] = c.im;
    }
    result.len() as isize
}

// ---------------------------------------------------------------------------
// Stateful polyphase rational resampler
// ---------------------------------------------------------------------------

struct PolyResampler {
    up: usize,
    down: usize,
    /// Per-phase FIR branches, ordered so taps and sample windows read forward.
    phases: Vec<Vec<f32>>,
    hist_len: usize,
    history: Vec<f32>,
    next_out: u64,
    next_input: u64,
    buf: Vec<f32>,
}

impl PolyResampler {
    fn new(up: u32, down: u32, taps: &[f32]) -> Option<Self> {
        if up == 0 || down == 0 || taps.is_empty() {
            return None;
        }
        let up = up as usize;
        let down = down as usize;
        let mut phases: Vec<Vec<f32>> = Vec::with_capacity(up);
        let mut max_len = 0usize;
        for p in 0..up {
            let mut v = Vec::new();
            let mut idx = p;
            while idx < taps.len() {
                v.push(taps[idx]);
                idx += up;
            }
            v.reverse();
            if v.len() > max_len {
                max_len = v.len();
            }
            phases.push(v);
        }
        if max_len == 0 {
            return None;
        }
        let hist_len = max_len - 1;
        Some(Self {
            up,
            down,
            phases,
            hist_len,
            history: vec![0.0; hist_len],
            next_out: 0,
            next_input: 0,
            buf: Vec::new(),
        })
    }

    fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        out.clear();
        let n = input.len();
        if n == 0 {
            return;
        }
        let hist_len = self.hist_len;
        self.buf.clear();
        self.buf.reserve(hist_len + n);
        self.buf.extend_from_slice(&self.history);
        self.buf.extend_from_slice(input);

        let buf_abs0: i64 = self.next_input as i64 - hist_len as i64;
        let available_end: u64 = self.next_input + n as u64;
        let up = self.up as u64;
        let down = self.down as u64;
        let mut m = self.next_out;
        loop {
            let q = (m * down) / up;
            if q >= available_end {
                break;
            }
            let p = ((m * down) % up) as usize;
            let taps = &self.phases[p];
            let lp = taps.len();
            if lp == 0 {
                out.push(0.0);
            } else {
                let start_i = q as i64 - (lp as i64 - 1) - buf_abs0;
                if start_i < 0 || (start_i as usize + lp) > self.buf.len() {
                    out.push(0.0);
                } else {
                    let s = start_i as usize;
                    out.push(dot_real(taps, &self.buf[s..s + lp]));
                }
            }
            m += 1;
        }
        self.next_out = m;
        self.next_input = available_end;
        if hist_len > 0 {
            let start = self.buf.len() - hist_len;
            self.history.copy_from_slice(&self.buf[start..]);
        }
    }
}

// ---------------------------------------------------------------------------
// Full streaming demodulation chain
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Wbfm,
    Am,
    Usb,
    Lsb,
    Cw,
    Nfm,
}

/// AM carrier-removal pole, same as AM_DC_POLE in backend/dsp.py.
const AM_DC_POLE: f32 = 0.998;
/// Narrow FM constants, same as NFM_* in backend/dsp.py.
const NFM_DEEMPH_S: f64 = 300e-6;
const NFM_GAIN: f32 = 1.2;
const WBFM_NOMINAL_IF_RATE: f32 = 300_000.0;
/// CW BFO pitch: the carrier is shifted to +700 Hz in the USB passband so a
/// zero-beaten station is heard as an audible tone instead of DC.
const CW_PITCH_HZ: f64 = 700.0;

/// Leaves samples below 0.85 alone and bends larger ones toward 1.0.
fn soft_limit(v: f32) -> f32 {
    let a = v.abs();
    if a <= 0.85 {
        return v;
    }
    v.signum() * (0.85 + 0.15 * ((a - 0.85) / 0.15).tanh())
}

pub struct DemodChain {
    mode: Mode,
    sample_rate: u32,
    audio_rate: u32,
    bandwidth_hz: u32,
    decimator: Decimator,
    pre_fir: Option<FirComplex>,
    audio_taps: Option<Vec<f32>>,
    audio_fir: Option<FirReal>,
    resampler: Option<PolyResampler>,
    tune_phase: f64,
    ssb_phase: f64,
    tune_offset_active: f64,
    last_offset: Option<f64>,
    fm_last: Complex32,
    dc_z: f32,
    dc_init: bool,
    deemph_prev: f32,
    agc_level: f64,
    agc_gain: f64,
    fm_level: f32,
    mute_ramp: i32,
    squelch_open: bool,
    squelch_last: f32,
    last_if_power_db: f32,
    last_signal_power_db: f32,
}

impl DemodChain {
    fn new(mode: u32, sample_rate: u32, audio_rate: u32, bandwidth_hz: u32) -> Option<Self> {
        let mode = match mode {
            0 => Mode::Wbfm,
            1 => Mode::Am,
            2 => Mode::Usb,
            3 => Mode::Lsb,
            4 => Mode::Cw,
            5 => Mode::Nfm,
            _ => return None,
        };
        if sample_rate == 0 || audio_rate == 0 {
            return None;
        }
        Some(Self {
            mode,
            sample_rate,
            audio_rate,
            bandwidth_hz,
            decimator: Decimator::new(),
            pre_fir: None,
            audio_taps: None,
            audio_fir: None,
            resampler: None,
            tune_phase: 0.0,
            ssb_phase: 0.0,
            tune_offset_active: 0.0,
            last_offset: None,
            fm_last: Complex32::new(0.0, 0.0),
            dc_z: 0.0,
            dc_init: false,
            deemph_prev: 0.0,
            agc_level: 1e-3,
            agc_gain: 1.0,
            fm_level: 0.25,
            mute_ramp: 0,
            squelch_open: true,
            squelch_last: 0.0,
            last_if_power_db: -160.0,
            last_signal_power_db: -160.0,
        })
    }

    fn effective_if_rate(&self) -> u32 {
        let product: u32 = self
            .decimator
            .stages
            .iter()
            .map(|s| s.step as u32)
            .product();
        if product > 1 {
            self.sample_rate / product
        } else {
            self.sample_rate
        }
    }

    fn frequency_shift(&mut self, iq: &[Complex32], offset: f64) -> Vec<Complex32> {
        if offset == 0.0 {
            self.tune_phase = 0.0;
            self.tune_offset_active = 0.0;
            return iq.to_vec();
        }
        if offset != self.tune_offset_active {
            self.tune_phase = 0.0;
            self.tune_offset_active = offset;
        }
        let fs = self.sample_rate as f64;
        let w = 2.0 * PI * (offset / fs);
        let mut phase = self.tune_phase;
        let mut out = Vec::with_capacity(iq.len());
        for s in iq {
            let (sinp, cosp) = phase.sin_cos();
            let re = s.re * (cosp as f32) + s.im * (sinp as f32);
            let im = s.im * (cosp as f32) - s.re * (sinp as f32);
            out.push(Complex32::new(re, im));
            phase += w;
            if phase >= 2.0 * PI || phase <= -2.0 * PI {
                phase %= 2.0 * PI;
            }
        }
        self.tune_phase = phase;
        out
    }

    fn apply_audio_fir(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if self.audio_taps.is_none() {
            return input.to_vec();
        }
        if self.audio_fir.is_none() {
            let taps = self.audio_taps.as_ref().unwrap().clone();
            self.audio_fir = Some(FirReal::from_taps(&taps, input[0]));
        }
        let mut out = Vec::new();
        if let Some(fir) = &mut self.audio_fir {
            fir.process_vec(input, &mut out);
        }
        out
    }

    fn resample(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        match &mut self.resampler {
            Some(r) => {
                let mut out = Vec::new();
                r.process(input, &mut out);
                out
            }
            None => input.to_vec(),
        }
    }

    /// AGC in ~1 ms steps: fast attack, slow release, never clips. Mirrors
    /// `_agc` in backend/dsp.py, which explains the reasoning.
    fn apply_agc(&mut self, audio: &[f32]) -> Vec<f32> {
        const STEP: usize = 48;
        const TARGET: f64 = 0.4;
        const PEAK: f64 = 0.95;
        const ATTACK_S: f64 = 0.010;
        const RELEASE_S: f64 = 0.300;
        let rate = self.audio_rate as f64;
        let mut level = self.agc_level;
        let gains: Vec<f64> = audio
            .chunks(STEP)
            .map(|c| {
                let n = c.len() as f64;
                let rms = (c.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n).sqrt();
                let peak = c.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
                let tau = if rms > level { ATTACK_S } else { RELEASE_S };
                level += (rms - level) * -(-n / (tau * rate)).exp_m1();
                (TARGET / level.max(1e-6)).min(PEAK / peak.max(1e-9))
            })
            .collect();
        self.agc_level = level;
        let mut out = Vec::with_capacity(audio.len());
        let mut previous = self.agc_gain;
        for (i, c) in audio.chunks(STEP).enumerate() {
            let gain = gains[i];
            let left = gain.min(previous);
            let right = gain.min(*gains.get(i + 1).unwrap_or(&gain));
            for (j, &x) in c.iter().enumerate() {
                let g = left + (right - left) * (j as f64 / c.len() as f64);
                out.push((x as f64 * g) as f32);
            }
            previous = gain;
        }
        self.agc_gain = previous;
        out
    }

    /// Continuous DC blocker: y[n] = x[n] - x[n-1] + r*y[n-1].
    fn dc_block(&mut self, samples: &mut [f32], r: f32) {
        if !self.dc_init {
            if let Some(&first) = samples.first() {
                self.dc_z = -first;
                self.dc_init = true;
            }
        }
        for v in samples {
            let x = *v;
            let y = x + self.dc_z;
            self.dc_z = -x + r * y;
            *v = y;
        }
    }

    fn apply_fm_gain(&mut self, audio: &[f32]) -> Vec<f32> {
        if audio.is_empty() {
            return Vec::new();
        }
        let n = audio.len();
        let sum_sq: f64 = audio.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let rms = (sum_sq / n as f64).sqrt() + 1e-9;
        self.fm_level = 0.90 * self.fm_level + 0.10 * (rms as f32);
        let gain = (20.0f64).min(0.25 / (self.fm_level as f64).max(1e-4)) as f32;
        let mut out = Vec::with_capacity(n);
        for &x in audio {
            out.push(soft_limit(x * gain));
        }
        out
    }

    fn apply_squelch(&mut self, pcm: &mut Vec<f32>, threshold_db: f64) {
        if threshold_db <= -150.0 {
            self.squelch_open = true;
            return;
        }
        let n = pcm.len();
        if n == 0 {
            return;
        }
        let power = self.last_signal_power_db as f64;
        if self.squelch_open {
            if power < threshold_db - 3.0 {
                self.squelch_open = false;
            }
        } else if power > threshold_db {
            self.squelch_open = true;
        }
        if !self.squelch_open {
            let fade_len = 240.min(n);
            if fade_len > 0 {
                let start = self.squelch_last;
                if fade_len == 1 {
                    pcm[0] = start;
                } else {
                    let denom = (fade_len - 1) as f32;
                    for i in 0..fade_len {
                        pcm[i] = start + (0.0 - start) * (i as f32 / denom);
                    }
                }
            }
            for v in pcm.iter_mut().skip(fade_len) {
                *v = 0.0;
            }
            self.squelch_last = 0.0;
            return;
        }
        if self.squelch_last.abs() < 1e-9 {
            let fade_len = 240.min(n);
            if fade_len > 0 {
                let denom = fade_len as f32;
                for i in 0..fade_len {
                    pcm[i] *= i as f32 / denom;
                }
            }
        }
        self.squelch_last = pcm.last().copied().unwrap_or(0.0);
    }

    fn process_wbfm(&mut self, shifted: &[Complex32]) -> Vec<f32> {
        let mut iq_if = self.decimator.process_vec(shifted);
        if let Some(pre) = &mut self.pre_fir {
            let mut out = Vec::new();
            pre.process_vec(&iq_if, &mut out);
            iq_if = out;
        }
        self.last_if_power_db = signal_power_db(&iq_if);
        if iq_if.is_empty() {
            return Vec::new();
        }
        let if_rate = self.effective_if_rate();
        let scale = if_rate as f32 / WBFM_NOMINAL_IF_RATE;
        let mut audio_raw = self.discriminate(&iq_if, scale);

        self.dc_block(&mut audio_raw, 0.9995);

        let mut audio_filt = self.apply_audio_fir(&audio_raw);

        // 50 us de-emphasis at the IF rate.
        self.deemphasize(&mut audio_filt, if_rate, 50e-6);

        let audio_out = self.resample(&audio_filt);
        self.apply_fm_gain(&audio_out)
    }

    /// FM discriminator: phase step per sample times `scale`.
    fn discriminate(&mut self, iq: &[Complex32], scale: f32) -> Vec<f32> {
        let mut prev = self.fm_last;
        let out = iq
            .iter()
            .map(|&s| {
                let prod = s * prev.conj();
                prev = s;
                prod.im.atan2(prod.re) * scale
            })
            .collect();
        self.fm_last = prev;
        out
    }

    fn deemphasize(&mut self, audio: &mut [f32], rate: u32, tau_s: f64) {
        let dt = 1.0 / rate as f64;
        let a = (dt / (tau_s + dt)) as f32;
        for x in audio {
            self.deemph_prev = a * *x + (1.0 - a) * self.deemph_prev;
            *x = self.deemph_prev;
        }
    }

    /// Narrow FM for two-way radio; mirrors demodulate_nfm in backend/dsp.py.
    fn process_nfm(&mut self, shifted: &[Complex32]) -> Vec<f32> {
        let mut iq_if = self.decimator.process_vec(shifted);
        if let Some(pre) = &mut self.pre_fir {
            let mut out = Vec::new();
            pre.process_vec(&iq_if, &mut out);
            iq_if = out;
        }
        self.last_if_power_db = signal_power_db(&iq_if);
        // Full deviation (a fifth of the channel width) becomes 1.0.
        let deviation = self.bandwidth_hz as f64 / 5.0;
        let scale = (self.effective_if_rate() as f64 / (2.0 * PI * deviation)) as f32;
        let raw = self.discriminate(&iq_if, scale);
        let audio = self.resample(&raw);
        let mut audio = self.apply_audio_fir(&audio);
        self.deemphasize(&mut audio, self.audio_rate, NFM_DEEMPH_S);
        for v in audio.iter_mut() {
            *v = soft_limit(*v * NFM_GAIN);
        }
        audio
    }

    fn process_am(&mut self, shifted: &[Complex32]) -> Vec<f32> {
        let mut iq_if = self.decimator.process_vec(shifted);
        // Channel filter before the non-linear envelope detector.
        if let Some(pre) = &mut self.pre_fir {
            let mut out = Vec::new();
            pre.process_vec(&iq_if, &mut out);
            iq_if = out;
        }
        self.last_if_power_db = signal_power_db(&iq_if);
        if iq_if.is_empty() {
            return Vec::new();
        }
        let mut env: Vec<f32> = iq_if
            .iter()
            .map(|c| (c.re * c.re + c.im * c.im).sqrt())
            .collect();
        // Continuous carrier removal; a per-block mean distorts low notes.
        self.dc_block(&mut env, AM_DC_POLE);
        let audio_dec = self.resample(&env);
        let audio_filt = self.apply_audio_fir(&audio_dec);
        self.apply_agc(&audio_filt)
    }

    fn process_ssb(&mut self, shifted: &[Complex32]) -> Vec<f32> {
        let mut iq_if = self.decimator.process_vec(shifted);
        if iq_if.is_empty() {
            self.last_if_power_db = -160.0;
            return Vec::new();
        }
        if self.mode == Mode::Lsb {
            for c in iq_if.iter_mut() {
                c.im = -c.im;
            }
        }
        // Shift the passband centre to DC, lowpass, shift back. The real-tap
        // lowpass alone is symmetric around DC and passes both sidebands.
        let centre_hz = if self.mode == Mode::Cw {
            CW_PITCH_HZ
        } else {
            self.bandwidth_hz as f64 / 2.0
        };
        let w = 2.0 * PI * centre_hz / self.effective_if_rate() as f64;
        let phase0 = self.ssb_phase;
        let osc: Vec<Complex32> = (0..iq_if.len())
            .map(|i| {
                let (s, c) = (phase0 + w * i as f64).sin_cos();
                Complex32::new(c as f32, s as f32)
            })
            .collect();
        self.ssb_phase = (phase0 + w * iq_if.len() as f64) % (2.0 * PI);
        for (x, o) in iq_if.iter_mut().zip(&osc) {
            *x *= o.conj();
        }
        if let Some(pre) = &mut self.pre_fir {
            let mut out = Vec::new();
            pre.process_vec(&iq_if, &mut out);
            iq_if = out;
        }
        self.last_if_power_db = signal_power_db(&iq_if);
        let real: Vec<f32> = iq_if.iter().zip(&osc).map(|(x, o)| (x * o).re).collect();
        let audio_dec = self.resample(&real);
        self.apply_agc(&audio_dec)
    }

    fn process(
        &mut self,
        iq: &[Complex32],
        freq_offset_hz: f64,
        squelch_threshold: f64,
    ) -> Vec<f32> {
        // Offset-change handling: mirror the Python dispatcher's mute-ramp /
        // level-reset behaviour when the listening point moves.
        if let Some(prev) = self.last_offset {
            if freq_offset_hz != prev {
                if (freq_offset_hz - prev).abs() > 50_000.0 {
                    self.agc_level = 1e-3;
                    self.agc_gain = 1.0;
                    self.fm_level = 0.25;
                    self.mute_ramp = (0.010 * self.audio_rate as f64) as i32;
                } else {
                    self.mute_ramp = (0.005 * self.audio_rate as f64) as i32;
                }
            }
        }
        self.last_offset = Some(freq_offset_hz);

        if iq.is_empty() {
            self.last_if_power_db = -160.0;
            self.last_signal_power_db = -160.0;
            return Vec::new();
        }

        // For CW, offset the mixer so the carrier lands at +CW_PITCH_HZ in
        // the USB passband (audible tone). Offset-change handling above still
        // uses the real tuned frequency.
        let shift_hz = if self.mode == Mode::Cw {
            freq_offset_hz - CW_PITCH_HZ
        } else {
            freq_offset_hz
        };
        let shifted = self.frequency_shift(iq, shift_hz);
        let mut pcm = match self.mode {
            Mode::Wbfm => self.process_wbfm(&shifted),
            Mode::Nfm => self.process_nfm(&shifted),
            Mode::Am => self.process_am(&shifted),
            Mode::Usb | Mode::Lsb | Mode::Cw => self.process_ssb(&shifted),
        };
        self.last_signal_power_db = self.last_if_power_db;

        // Mute ramp after DSP reset / retune.
        if self.mute_ramp > 0 && !pcm.is_empty() {
            let fade = (self.mute_ramp as usize).min(pcm.len());
            if fade > 0 {
                let denom = fade as f32;
                for i in 0..fade {
                    pcm[i] *= i as f32 / denom;
                }
                self.mute_ramp -= fade as i32;
            }
        }

        self.apply_squelch(&mut pcm, squelch_threshold);
        pcm
    }
}

/// Safe Rust API for the streaming demodulation chain.
impl DemodChain {
    /// Create a chain. `mode_id`: 0=wbfm, 1=am, 2=usb, 3=lsb, 4=cw, 5=nfm.
    pub fn create(
        mode_id: u32,
        sample_rate: u32,
        audio_rate: u32,
        bandwidth_hz: u32,
    ) -> Option<Self> {
        Self::new(mode_id, sample_rate, audio_rate, bandwidth_hz)
    }

    pub fn configure_channel_stage(&mut self, step: u32, taps: &[f32]) {
        self.decimator.add_stage(step, taps);
    }

    pub fn configure_pre_filter(&mut self, taps: Option<&[f32]>) {
        self.pre_fir = taps.map(FirComplex::from_taps);
    }

    pub fn configure_audio_filter(&mut self, taps: Option<&[f32]>) {
        self.audio_taps = taps.map(|t| t.to_vec());
        self.audio_fir = None;
    }

    pub fn configure_resampler(&mut self, up: u32, down: u32, taps: Option<&[f32]>) {
        self.resampler = match taps {
            Some(t) if up != down => PolyResampler::new(up, down, t),
            _ => None,
        };
    }

    pub fn set_mute_ramp_samples(&mut self, samples: i32) {
        self.mute_ramp = samples.max(0);
    }

    pub fn process_block(
        &mut self,
        iq: &[Complex32],
        freq_offset_hz: f64,
        squelch_threshold: f64,
    ) -> Vec<f32> {
        self.process(iq, freq_offset_hz, squelch_threshold)
    }

    pub fn last_if_power(&self) -> f32 {
        self.last_if_power_db
    }

    pub fn is_squelch_open(&self) -> bool {
        self.squelch_open
    }

    pub fn output_if_rate(&self) -> u32 {
        self.effective_if_rate()
    }
}

#[no_mangle]
pub extern "C" fn germsdr_demod_new(
    mode: u32,
    sample_rate: u32,
    audio_rate: u32,
    bandwidth_hz: u32,
) -> *mut DemodChain {
    match DemodChain::new(mode, sample_rate, audio_rate, bandwidth_hz) {
        Some(chain) => Box::into_raw(Box::new(chain)),
        None => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_demod_free(st: *mut DemodChain) {
    if !st.is_null() {
        drop(Box::from_raw(st));
    }
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_demod_add_channel_stage(
    st: *mut DemodChain,
    step: u32,
    taps: *const f32,
    taps_len: usize,
) -> i32 {
    if st.is_null() || taps.is_null() || taps_len == 0 || step == 0 {
        return -1;
    }
    let chain = &mut *st;
    chain
        .decimator
        .add_stage(step, slice::from_raw_parts(taps, taps_len));
    0
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_demod_set_pre_filter(
    st: *mut DemodChain,
    taps: *const f32,
    taps_len: usize,
) -> i32 {
    if st.is_null() {
        return -1;
    }
    let chain = &mut *st;
    if taps.is_null() || taps_len == 0 {
        chain.pre_fir = None;
        return 0;
    }
    chain.pre_fir = Some(FirComplex::from_taps(slice::from_raw_parts(taps, taps_len)));
    0
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_demod_set_audio_filter(
    st: *mut DemodChain,
    taps: *const f32,
    taps_len: usize,
) -> i32 {
    if st.is_null() {
        return -1;
    }
    let chain = &mut *st;
    if taps.is_null() || taps_len == 0 {
        chain.audio_taps = None;
        chain.audio_fir = None;
        return 0;
    }
    chain.audio_taps = Some(slice::from_raw_parts(taps, taps_len).to_vec());
    chain.audio_fir = None;
    0
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_demod_set_resampler(
    st: *mut DemodChain,
    up: u32,
    down: u32,
    taps: *const f32,
    taps_len: usize,
) -> i32 {
    if st.is_null() {
        return -1;
    }
    let chain = &mut *st;
    if up == down || taps.is_null() || taps_len == 0 {
        chain.resampler = None;
        return 0;
    }
    let taps_slice = slice::from_raw_parts(taps, taps_len);
    match PolyResampler::new(up, down, taps_slice) {
        Some(r) => {
            chain.resampler = Some(r);
            0
        }
        None => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_demod_set_mute_ramp(st: *mut DemodChain, samples: i32) {
    if !st.is_null() {
        (*st).mute_ramp = samples.max(0);
    }
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_demod_process(
    st: *mut DemodChain,
    iq: *const f32,
    n_samples: usize,
    freq_offset_hz: f64,
    squelch_threshold: f64,
    out: *mut f32,
    out_cap: usize,
) -> isize {
    if st.is_null() || (n_samples > 0 && iq.is_null()) {
        return -1;
    }
    let chain = &mut *st;
    let inp: &[f32] = if n_samples > 0 {
        slice::from_raw_parts(iq, n_samples.saturating_mul(2))
    } else {
        &[]
    };
    let mut input: Vec<Complex32> = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        input.push(Complex32::new(inp[2 * i], inp[2 * i + 1]));
    }
    let pcm = chain.process(&input, freq_offset_hz, squelch_threshold);
    if pcm.len() > out_cap || (pcm.len() > 0 && out.is_null()) {
        return -1;
    }
    if !pcm.is_empty() {
        let out_slice = slice::from_raw_parts_mut(out, pcm.len());
        out_slice.copy_from_slice(&pcm);
    }
    pcm.len() as isize
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_demod_last_if_power_db(st: *mut DemodChain) -> f32 {
    if st.is_null() {
        return -160.0;
    }
    (*st).last_if_power_db
}

#[no_mangle]
pub unsafe extern "C" fn germsdr_demod_squelch_open(st: *mut DemodChain) -> i32 {
    if st.is_null() {
        return 0;
    }
    if (*st).squelch_open {
        1
    } else {
        0
    }
}

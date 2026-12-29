//! IQ capture sources for the Rust server: simulated generator and RTL-SDR
//! (via dynamically loaded librtlsdr).

use std::ffi::c_void;
use std::f64::consts::PI;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use libloading::Library;
use rustfft::num_complex::Complex32;
use tokio::sync::broadcast;

use crate::state::Shared;

pub struct IqBlock {
    pub samples: Vec<Complex32>,
    pub sample_rate: u32,
    pub center_freq: i64,
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }
    fn gauss(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

/// Spawn the capture thread. Chooses simulated or RTL based on SDR_SOURCE.
pub fn spawn_capture(
    shared: Arc<Shared>,
    tx: broadcast::Sender<Arc<IqBlock>>,
    stop: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    let source = std::env::var("SDR_SOURCE")
        .unwrap_or_else(|_| "auto".to_string())
        .to_lowercase();
    if source == "sim" || source == "simulated" {
        shared.set_source_name("simulated");
        return thread::Builder::new()
            .name("sdr-sim-capture".into())
            .spawn(move || simulate_loop(shared, tx, stop))
            .expect("spawn sim capture");
    }

    // Try RTL first for "rtl"/"auto".
    match RtlDevice::open(shared.dll_dir.as_deref()) {
        Ok(dev) => {
            shared.set_source_name("rtl-sdr");
            thread::Builder::new()
                .name("rtl-sdr-capture".into())
                .spawn(move || rtl_loop(shared, tx, stop, dev))
                .expect("spawn rtl capture")
        }
        Err(err) => {
            if source == "rtl" || source == "rtlsdr" || source == "rtl-sdr" {
                eprintln!("[capture] RTL-SDR unavailable ({err}); retrying in background, no samples yet");
                shared.set_source_name("rtl-sdr");
            } else {
                eprintln!("[capture] RTL-SDR unavailable ({err}); using simulated source");
                shared.set_source_name("simulated");
            }
            thread::Builder::new()
                .name("sdr-sim-capture".into())
                .spawn(move || {
                    if source == "rtl" || source == "rtlsdr" || source == "rtl-sdr" {
                        // Explicit RTL request: keep retrying until the dongle appears.
                        let mut delay = 1.0f64;
                        loop {
                            if stop.load(Ordering::Relaxed) {
                                return;
                            }
                            thread::sleep(Duration::from_secs_f64(delay));
                            if let Ok(dev) = RtlDevice::open(shared.dll_dir.as_deref()) {
                                rtl_loop(shared, tx, stop, dev);
                                return;
                            }
                            delay = (delay * 2.0).min(30.0);
                        }
                    } else {
                        simulate_loop(shared, tx, stop);
                    }
                })
                .expect("spawn capture")
        }
    }
}

fn simulate_loop(shared: Arc<Shared>, tx: broadcast::Sender<Arc<IqBlock>>, stop: Arc<AtomicBool>) {
    let block = shared.block_size;
    let mut n0: u64 = 0;
    let mut phase = 0.0f64;
    let mut rng = Rng::new(0x9E3779B97F4A7C15);
    while !stop.load(Ordering::Relaxed) {
        let started = Instant::now();
        let (cfg, _offset) = shared.snapshot();
        let sr = cfg.sample_rate as f64;
        let mut samples = Vec::with_capacity(block);
        let mut phase_series = Vec::with_capacity(block);
        // Generate audio + FM phase.
        let mut local_phase = phase;
        for i in 0..block {
            let t = (n0 + i as u64) as f64 / sr;
            let audio = 0.55 * (2.0 * PI * 1_000.0 * t).sin()
                + 0.22 * (2.0 * PI * 230.0 * t).sin()
                + 0.10 * (2.0 * PI * 3_100.0 * t).sin();
            let inc = 2.0 * PI * (75_000.0 * audio) / sr;
            local_phase = (local_phase + inc) % (2.0 * PI);
            phase_series.push(local_phase);
        }
        phase = local_phase;
        for i in 0..block {
            let t = (n0 + i as u64) as f64 / sr;
            let p = phase_series[i];
            let main_re = 0.72 * p.cos();
            let main_im = 0.72 * p.sin();
            let hi_re = 0.18 * (2.0 * PI * 180_000.0 * t).cos();
            let hi_im = 0.18 * (2.0 * PI * 180_000.0 * t).sin();
            let lo_re = 0.12 * (-2.0 * PI * 320_000.0 * t).cos();
            let lo_im = 0.12 * (-2.0 * PI * 320_000.0 * t).sin();
            let b_amp = 0.08 * (1.0 + 0.6 * (2.0 * PI * 3.0 * t).sin());
            let b_ph = 2.0 * PI * 640_000.0 * t;
            let noise_re = 0.025 * rng.gauss();
            let noise_im = 0.025 * rng.gauss();
            samples.push(Complex32::new(
                (main_re + hi_re + lo_re + b_amp * b_ph.cos() + noise_re) as f32,
                (main_im + hi_im + lo_im + b_amp * b_ph.sin() + noise_im) as f32,
            ));
        }
        n0 += block as u64;
        let _ = tx.send(Arc::new(IqBlock {
            samples,
            sample_rate: cfg.sample_rate,
            center_freq: cfg.center_freq,
        }));
        shared.running.store(true, Ordering::Relaxed);
        let elapsed = started.elapsed().as_secs_f64();
        let sleep_for = (block as f64 / sr) - elapsed;
        if sleep_for > 0.0 {
            thread::sleep(Duration::from_secs_f64(sleep_for));
        }
    }
    shared.running.store(false, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// RTL-SDR dynamic FFI
// ---------------------------------------------------------------------------

type OpenFn = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
type CloseFn = unsafe extern "C" fn(*mut c_void) -> i32;
type SetU32Fn = unsafe extern "C" fn(*mut c_void, u32) -> i32;
type SetI32Fn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type ResetFn = unsafe extern "C" fn(*mut c_void) -> i32;
type ReadSyncFn = unsafe extern "C" fn(*mut c_void, *mut c_void, i32, *mut i32) -> i32;

struct RtlApi {
    _lib: Library,
    open: OpenFn,
    close: CloseFn,
    set_sample_rate: SetU32Fn,
    set_center_freq: SetU32Fn,
    set_tuner_gain_mode: SetI32Fn,
    set_tuner_gain: SetI32Fn,
    set_freq_correction: SetI32Fn,
    set_agc_mode: SetI32Fn,
    set_tuner_bandwidth: Option<SetU32Fn>,
    set_bias_tee: Option<SetI32Fn>,
    set_direct_sampling: Option<SetI32Fn>,
    reset_buffer: ResetFn,
    read_sync: ReadSyncFn,
    /// Keeps preloaded runtime DLLs (libusb, msvcr, pthreads) alive.
    _deps: Vec<Library>,
}

struct RtlDevice {
    api: RtlApi,
    dev: *mut c_void,
    /// Correction currently programmed into this handle (a new one is at 0).
    applied_ppm: i32,
}
unsafe impl Send for RtlDevice {}

fn library_candidates(dll_dir: Option<&std::path::Path>) -> Vec<PathBuf> {
    let names: &[&str] = if cfg!(target_os = "windows") {
        &["librtlsdr.dll", "rtlsdr.dll"]
    } else if cfg!(target_os = "macos") {
        &["librtlsdr.dylib", "librtlsdr.so"]
    } else {
        &["librtlsdr.so", "librtlsdr.so.0", "librtlsdr.so.2", "librtlsdr.so.1"]
    };
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(d) = dll_dir {
        dirs.push(d.to_path_buf());
    }
    if let Ok(d) = std::env::var("SDR_DLL_DIR") {
        dirs.push(PathBuf::from(d));
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.clone());
        dirs.push(cwd.join("backend"));
        dirs.push(cwd.join(".."));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.to_path_buf());
            dirs.push(dir.join(".."));
        }
    }
    let mut out = Vec::new();
    for d in dirs {
        for n in names {
            let p = d.join(n);
            if p.is_file() && !out.contains(&p) {
                out.push(p);
            }
        }
    }
    // Bare names last: the system loader finds a packaged librtlsdr
    // (e.g. /usr/lib/x86_64-linux-gnu on Debian).
    if !cfg!(target_os = "windows") {
        out.extend(names.iter().map(PathBuf::from));
    }
    out
}

impl RtlDevice {
    unsafe fn sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, String> {
        let s = lib
            .get::<T>(name)
            .map_err(|e| format!("missing symbol {}: {}", String::from_utf8_lossy(name), e))?;
        Ok(*s)
    }

    fn open(dll_dir: Option<&std::path::Path>) -> Result<Self, String> {
        let candidates = library_candidates(dll_dir);
        if candidates.is_empty() {
            return Err("librtlsdr shared library not found".to_string());
        }
        let mut last_err = String::new();
        for path in candidates {
            // On Windows the DLL's runtime dependencies (libusb-1.0.dll,
            // msvcr100.dll, pthreadVC2.dll, ...) live next to it in the
            // project root. Preload them by full path so the loader can
            // resolve the imports when librtlsdr itself is opened.
            let mut deps: Vec<Library> = Vec::new();
            if let Some(dir) = path.parent() {
                for dep in [
                    "msvcr100.dll",
                    "pthreadVC2.dll",
                    "libwinpthread-1.dll",
                    "libgcc_s_seh-1.dll",
                    "libusb-1.0.dll",
                ] {
                    let p = dir.join(dep);
                    if p.is_file() {
                        if let Ok(l) = unsafe { Library::new(&p) } {
                            deps.push(l);
                        }
                    }
                }
            }
            let lib = match unsafe { Library::new(&path) } {
                Ok(l) => l,
                Err(e) => {
                    last_err = format!("{}: {}", path.display(), e);
                    continue;
                }
            };
            let api = unsafe {
                (|| -> Result<RtlApi, String> {
                    Ok(RtlApi {
                        open: Self::sym(&lib, b"rtlsdr_open\0")?,
                        close: Self::sym(&lib, b"rtlsdr_close\0")?,
                        set_sample_rate: Self::sym(&lib, b"rtlsdr_set_sample_rate\0")?,
                        set_center_freq: Self::sym(&lib, b"rtlsdr_set_center_freq\0")?,
                        set_tuner_gain_mode: Self::sym(&lib, b"rtlsdr_set_tuner_gain_mode\0")?,
                        set_tuner_gain: Self::sym(&lib, b"rtlsdr_set_tuner_gain\0")?,
                        set_freq_correction: Self::sym(&lib, b"rtlsdr_set_freq_correction\0")?,
                        set_agc_mode: Self::sym(&lib, b"rtlsdr_set_agc_mode\0")?,
                        set_tuner_bandwidth: lib
                            .get::<SetU32Fn>(b"rtlsdr_set_tuner_bandwidth\0")
                            .ok()
                            .map(|s| *s),
                        set_bias_tee: lib
                            .get::<SetI32Fn>(b"rtlsdr_set_bias_tee\0")
                            .ok()
                            .map(|s| *s),
                        set_direct_sampling: lib
                            .get::<SetI32Fn>(b"rtlsdr_set_direct_sampling\0")
                            .ok()
                            .map(|s| *s),
                        reset_buffer: Self::sym(&lib, b"rtlsdr_reset_buffer\0")?,
                        read_sync: Self::sym(&lib, b"rtlsdr_read_sync\0")?,
                        _lib: lib,
                        _deps: Vec::new(),
                    })
                })()
            };
            let mut api = match api {
                Ok(a) => a,
                Err(e) => {
                    last_err = format!("{}: {}", path.display(), e);
                    continue;
                }
            };
            api._deps = deps;
            let mut dev: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { (api.open)(&mut dev, 0) };
            if rc != 0 || dev.is_null() {
                last_err = format!("{}: rtlsdr_open failed ({})", path.display(), rc);
                continue;
            }
            unsafe {
                let _ = (api.reset_buffer)(dev);
            }
            return Ok(Self { api, dev, applied_ppm: 0 });
        }
        Err(if last_err.is_empty() {
            "librtlsdr library not found".to_string()
        } else {
            last_err
        })
    }

    unsafe fn configure(&mut self, cfg: &crate::state::RadioConfig) {
        let api = &self.api;
        let dev = self.dev;
        let _ = (api.set_sample_rate)(dev, cfg.sample_rate);
        let ppm = cfg.ppm.round() as i32;
        if ppm != self.applied_ppm {
            // -2 means "already set to this value".
            let r = (api.set_freq_correction)(dev, ppm);
            if r == 0 || r == -2 {
                self.applied_ppm = ppm;
            } else {
                eprintln!("[capture] frequency correction to {ppm} ppm failed ({r})");
            }
        }
        let _ = (api.set_center_freq)(dev, cfg.center_freq as u32);
        if let Some(f) = api.set_tuner_bandwidth {
            let bw = crate::state::tuner_bandwidth(cfg.sample_rate, cfg.wide_filter);
            let _ = f(dev, bw);
        }
        let gl = cfg.gain.to_lowercase();
        if gl == "auto" || gl == "-1" {
            let r = (api.set_tuner_gain_mode)(dev, 0);
            if r != 0 {
                let _ = (api.set_tuner_gain_mode)(dev, 1);
                let _ = (api.set_tuner_gain)(dev, 300);
            }
        } else if let Ok(g) = gl.parse::<f64>() {
            let _ = (api.set_tuner_gain_mode)(dev, 1);
            let _ = (api.set_tuner_gain)(dev, (g * 10.0).round() as i32);
        }
        let _ = (api.set_agc_mode)(dev, if cfg.rtl_agc { 1 } else { 0 });
        if let Some(f) = api.set_bias_tee {
            let _ = f(dev, if cfg.bias_tee { 1 } else { 0 });
        }
        if let Some(f) = api.set_direct_sampling {
            let _ = f(dev, cfg.direct_sampling);
        }
    }
}

impl Drop for RtlDevice {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.close)(self.dev);
        }
    }
}

fn hw_key(c: &crate::state::RadioConfig) -> (u32, i64, String, f64, bool, bool, i32, bool) {
    (
        c.sample_rate,
        c.center_freq,
        c.gain.clone(),
        c.ppm,
        c.rtl_agc,
        c.bias_tee,
        c.direct_sampling,
        c.wide_filter,
    )
}

fn rtl_loop(
    shared: Arc<Shared>,
    tx: broadcast::Sender<Arc<IqBlock>>,
    stop: Arc<AtomicBool>,
    mut dev: RtlDevice,
) {
    let block_size = shared.block_size;
    let mut raw = vec![0u8; block_size * 2];
    let (cfg0, _) = shared.snapshot();
    let mut last_key = hw_key(&cfg0);
    unsafe { dev.configure(&cfg0) };
    shared.running.store(true, Ordering::Relaxed);
    while !stop.load(Ordering::Relaxed) {
        let (cfg, _) = shared.snapshot();
        let key = hw_key(&cfg);
        if key != last_key {
            unsafe { dev.configure(&cfg) };
            last_key = key;
        }
        let mut n_read: i32 = 0;
        let rc = unsafe {
            (dev.api.read_sync)(
                dev.dev,
                raw.as_mut_ptr() as *mut c_void,
                raw.len() as i32,
                &mut n_read,
            )
        };
        if rc != 0 || n_read <= 0 {
            shared.running.store(false, Ordering::Relaxed);
            eprintln!("[capture] rtlsdr_read_sync failed (rc={rc}, n={n_read}); reopening device");
            // Close the failed handle and reopen with exponential backoff,
            // mirroring the Python capture source's recovery loop.
            drop(dev);
            let mut delay = 1.0f64;
            loop {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                thread::sleep(Duration::from_secs_f64(delay));
                match RtlDevice::open(shared.dll_dir.as_deref()) {
                    Ok(mut new_dev) => {
                        let (cfg_now, _) = shared.snapshot();
                        unsafe { new_dev.configure(&cfg_now) };
                        last_key = hw_key(&cfg_now);
                        dev = new_dev;
                        shared.running.store(true, Ordering::Relaxed);
                        eprintln!("[capture] RTL-SDR reopened successfully");
                        break;
                    }
                    Err(e) => {
                        eprintln!("[capture] RTL-SDR reopen failed: {e}");
                        delay = (delay * 2.0).min(30.0);
                    }
                }
            }
            // After a successful reopen, continue the capture loop.
            continue;
        }
        let n = (n_read as usize / 2).min(block_size);
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let re = (raw[2 * i] as f32 - 127.5) / 128.0;
            let im = (raw[2 * i + 1] as f32 - 127.5) / 128.0;
            samples.push(Complex32::new(re, im));
        }
        let _ = tx.send(Arc::new(IqBlock {
            samples,
            sample_rate: cfg.sample_rate,
            center_freq: cfg.center_freq,
        }));
        shared.running.store(true, Ordering::Relaxed);
    }
    shared.running.store(false, Ordering::Relaxed);
}

//! Shared tuner state, request validation and status JSON for the Rust server.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

// RTL-SDR Blog V4 coverage: ~0.5 MHz (HF/upconverter) to 1.75 GHz.
pub const TUNE_MIN_HZ: i64 = 500_000;
pub const TUNE_MAX_HZ: i64 = 1_750_000_000;
pub const VALID_FFT_SIZES: [i64; 5] = [2048, 4096, 8192, 16384, 32768];
pub const AUDIO_RATE: u32 = 48_000;
pub const PPM_LIMIT: f64 = 1000.0;

/// A browser that lost its sockets keeps its listening settings this long.
const SESSION_GRACE: Duration = Duration::from_secs(600);
const MAX_IDLE_SESSIONS: usize = 256;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadioConfig {
    pub center_freq: i64,
    pub sample_rate: u32,
    pub gain: String,
    pub mode: String,
    pub ppm: f64,
    pub fft_size: usize,
    pub demod_bw: i64,
    pub squelch: f64,
    pub rtl_agc: bool,
    pub bias_tee: bool,
    pub direct_sampling: i32,
    /// Tuner filter covers the whole captured band.
    pub wide_filter: bool,
}

impl RadioConfig {
    pub fn new(center_freq: i64, sample_rate: u32, gain: String, ppm: f64, fft_size: usize) -> Self {
        Self {
            center_freq,
            sample_rate,
            gain,
            mode: "wbfm".to_string(),
            ppm,
            fft_size,
            demod_bw: 15_000,
            squelch: -160.0,
            // Matches the Python backend: RTL digital AGC off by default
            // (it boosts ~17 dB and can overload the ADC on strong stations).
            rtl_agc: false,
            bias_tee: false,
            direct_sampling: 0,
            wide_filter: false,
        }
    }
}

#[derive(Clone, Copy)]
pub struct BandwidthPreset {
    pub min: i64,
    pub max: i64,
    pub default: i64,
    pub step: i64,
}

pub fn bandwidth_preset(mode: &str) -> BandwidthPreset {
    match mode {
        "wbfm" => BandwidthPreset { min: 5_000, max: 15_000, default: 15_000, step: 1_000 },
        "nfm" => BandwidthPreset { min: 6_000, max: 25_000, default: 12_500, step: 500 },
        "am" => BandwidthPreset { min: 1_000, max: 20_000, default: 5_000, step: 500 },
        "usb" | "lsb" => BandwidthPreset { min: 200, max: 8_000, default: 3_000, step: 100 },
        "cw" => BandwidthPreset { min: 50, max: 2_000, default: 500, step: 50 },
        _ => BandwidthPreset { min: 1_000, max: 20_000, default: 5_000, step: 500 },
    }
}

pub fn bandwidth_presets_json() -> Value {
    let mut map = serde_json::Map::new();
    for mode in ["wbfm", "nfm", "am", "usb", "lsb", "cw"] {
        let p = bandwidth_preset(mode);
        map.insert(
            mode.to_string(),
            json!({"min": p.min, "max": p.max, "default": p.default, "step": p.step}),
        );
    }
    Value::Object(map)
}

struct RadioInner {
    config: RadioConfig,
    tune_offset_hz: f64,
}

/// Per-browser listening state. Hardware-facing fields (centre, sample rate,
/// gain, ppm, fft_size, advanced RTL controls) stay in the shared RadioConfig;
/// each browser picks its own listening offset/mode/bandwidth/squelch.
#[derive(Clone)]
pub struct ClientSession {
    pub offset_hz: f64,
    pub mode: String,
    pub demod_bw: i64,
    pub squelch: f64,
    pub signal_strength_db: f32,
    pub squelch_open: bool,
    pub last_seen: Instant,
}

impl ClientSession {
    fn from_config(cfg: &RadioConfig) -> Self {
        Self {
            offset_hz: 0.0,
            mode: cfg.mode.clone(),
            demod_bw: cfg.demod_bw,
            squelch: cfg.squelch,
            signal_strength_db: -160.0,
            squelch_open: true,
            last_seen: Instant::now(),
        }
    }
}

#[allow(dead_code)]
pub struct Shared {
    /// Changes on every start, so browsers can detect a server restart.
    instance_id: String,
    inner: RwLock<RadioInner>,
    pub waterfall_clients: AtomicUsize,
    pub audio_clients: AtomicUsize,
    pub dropped_blocks: AtomicU64,
    pub running: AtomicBool,
    pub signal_strength_db: AtomicU32,
    pub squelch_open: AtomicBool,
    /// Distinct browser clients keyed by ?cid= (one browser = waterfall +
    /// audio sockets sharing one cid, reference-counted).
    clients: Mutex<HashMap<String, usize>>,
    /// Per-browser listening sessions keyed by ?cid=.
    sessions: Mutex<HashMap<String, ClientSession>>,
    source_name: RwLock<String>,
    pub frontend_dist: PathBuf,
    pub waterfall_fps: f64,
    pub block_size: usize,
    pub host: String,
    pub port: u16,
    pub dll_dir: Option<PathBuf>,
}

#[derive(Deserialize)]
pub struct TuneRequest {
    pub freq: Option<i64>,
    pub mode: Option<String>,
    pub gain: Option<Value>,
    pub ppm: Option<f64>,
    pub fft_size: Option<i64>,
    pub demod_bw: Option<i64>,
    pub squelch: Option<f64>,
    pub rtl_agc: Option<bool>,
    pub bias_tee: Option<bool>,
    pub direct_sampling: Option<i64>,
    pub wide_filter: Option<bool>,
}

impl TuneRequest {
    /// Settings shared by everyone, so only the admin may change them.
    fn touches_hardware(&self) -> bool {
        self.gain.is_some()
            || self.ppm.is_some()
            || self.fft_size.is_some()
            || self.rtl_agc.is_some()
            || self.bias_tee.is_some()
            || self.direct_sampling.is_some()
            || self.wide_filter.is_some()
    }
}

pub enum TuneError {
    AdminOnly(&'static str),
    Invalid(String),
}

impl From<String> for TuneError {
    fn from(message: String) -> Self {
        Self::Invalid(message)
    }
}

/// Analog filter width of the tuner in Hz.
/// SDR_PUBLIC_TUNING: every listener may move the received band.
pub fn public_tuning() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let value = env_string("SDR_PUBLIC_TUNING", "").to_lowercase();
        matches!(value.as_str(), "1" | "true" | "yes" | "on")
    })
}

pub fn tuner_bandwidth(sample_rate: u32, wide_filter: bool) -> u32 {
    if wide_filter {
        sample_rate
    } else {
        sample_rate.min(1_500_000).max(600_000)
    }
}

impl Shared {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: RadioConfig,
        source_name: String,
        frontend_dist: PathBuf,
        waterfall_fps: f64,
        block_size: usize,
        host: String,
        port: u16,
        dll_dir: Option<PathBuf>,
    ) -> Self {
        let started = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        Self {
            instance_id: format!("{started:x}"),
            inner: RwLock::new(RadioInner {
                config,
                tune_offset_hz: 0.0,
            }),
            waterfall_clients: AtomicUsize::new(0),
            audio_clients: AtomicUsize::new(0),
            dropped_blocks: AtomicU64::new(0),
            running: AtomicBool::new(false),
            signal_strength_db: AtomicU32::new((-160.0f32).to_bits()),
            squelch_open: AtomicBool::new(true),
            clients: Mutex::new(HashMap::new()),
            sessions: Mutex::new(HashMap::new()),
            source_name: RwLock::new(source_name),
            frontend_dist,
            waterfall_fps,
            block_size,
            host,
            port,
            dll_dir,
        }
    }

    pub fn snapshot(&self) -> (RadioConfig, f64) {
        let g = self.inner.read().unwrap();
        (g.config.clone(), g.tune_offset_hz)
    }

    pub fn source_name(&self) -> String {
        self.source_name.read().unwrap().clone()
    }

    /// Register a socket connection under its browser client id (or a fresh
    /// anonymous id when no ?cid= was supplied). Returns the key to unregister.
    pub fn register_client(&self, cid: Option<&str>) -> String {
        static ANON: AtomicU64 = AtomicU64::new(0);
        let key = match cid {
            Some(c) if !c.is_empty() => c.to_string(),
            _ => format!("anon-{}", ANON.fetch_add(1, Ordering::Relaxed)),
        };
        *self
            .clients
            .lock()
            .unwrap()
            .entry(key.clone())
            .or_insert(0) += 1;
        if cid.is_some_and(|c| !c.is_empty()) {
            self.ensure_session(&key);
        }
        key
    }

    pub fn unregister_client(&self, key: &str) {
        {
            let mut map = self.clients.lock().unwrap();
            match map.get_mut(key) {
                Some(n) if *n > 1 => {
                    *n -= 1;
                    return;
                }
                _ => {
                    map.remove(key);
                }
            }
        }
        // Last socket closed: keep the settings for a possible reconnect.
        if let Some(s) = self.sessions.lock().unwrap().get_mut(key) {
            s.last_seen = Instant::now();
        }
        self.purge_idle_sessions();
    }

    /// Forget settings of browsers that have been gone for too long.
    /// Must not be called with the sessions lock held.
    fn purge_idle_sessions(&self) {
        let connected: std::collections::HashSet<String> =
            self.clients.lock().unwrap().keys().cloned().collect();
        let mut sessions = self.sessions.lock().unwrap();
        let mut idle: Vec<(Instant, String)> = sessions
            .iter()
            .filter(|(id, _)| !connected.contains(*id))
            .map(|(id, s)| (s.last_seen, id.clone()))
            .collect();
        idle.sort();
        let excess = idle.len().saturating_sub(MAX_IDLE_SESSIONS);
        for (i, (seen, id)) in idle.iter().enumerate() {
            if i < excess || seen.elapsed() > SESSION_GRACE {
                sessions.remove(id);
            }
        }
    }

    pub fn unique_client_count(&self) -> usize {
        self.clients.lock().unwrap().len()
    }

    fn others_connected(&self, cid: Option<&str>) -> bool {
        self.clients.lock().unwrap().keys().any(|id| Some(id.as_str()) != cid)
    }

    pub fn set_source_name(&self, name: &str) {
        *self.source_name.write().unwrap() = name.to_string();
    }

    pub fn config(&self) -> RadioConfig {
        self.inner.read().unwrap().config.clone()
    }

    pub fn tuned_freq(&self) -> f64 {
        let g = self.inner.read().unwrap();
        g.config.center_freq as f64 + g.tune_offset_hz
    }

    /// Listening session for a browser, or the defaults. Read-only, so that
    /// polling /api/status with made-up ids cannot grow the map.
    pub fn get_session(&self, cid: &str) -> ClientSession {
        let existing = self.sessions.lock().unwrap().get(cid).cloned();
        existing.unwrap_or_else(|| ClientSession::from_config(&self.config()))
    }

    /// Create the stored session for a connected browser if it is missing.
    fn ensure_session(&self, cid: &str) {
        let cfg = self.config();
        self.sessions
            .lock()
            .unwrap()
            .entry(cid.to_string())
            .or_insert_with(|| ClientSession::from_config(&cfg));
    }

    pub fn tuned_freq_for(&self, cid: Option<&str>) -> f64 {
        match cid {
            Some(id) => {
                let cfg = self.config();
                cfg.center_freq as f64 + self.get_session(id).offset_hz
            }
            None => self.tuned_freq(),
        }
    }

    /// Listening parameters for an audio worker: legacy global settings when
    /// cid is None, otherwise the browser's own session.
    pub fn listening_params(&self, cid: Option<&str>) -> (RadioConfig, String, i64, f64, f64) {
        let (cfg, legacy_offset) = self.snapshot();
        match cid {
            Some(id) => {
                let s = self.get_session(id);
                (cfg, s.mode, s.demod_bw, s.squelch, s.offset_hz)
            }
            None => (cfg.clone(), cfg.mode, cfg.demod_bw, cfg.squelch, legacy_offset),
        }
    }

    pub fn set_signal_metrics(&self, cid: Option<&str>, power_db: f32, squelch_open: bool) {
        match cid {
            None => {
                self.signal_strength_db
                    .store(power_db.to_bits(), Ordering::Relaxed);
                self.squelch_open.store(squelch_open, Ordering::Relaxed);
            }
            Some(id) => {
                let mut map = self.sessions.lock().unwrap();
                if let Some(s) = map.get_mut(id) {
                    s.signal_strength_db = power_db;
                    s.squelch_open = squelch_open;
                }
            }
        }
    }

    pub fn reset_signal_metrics(&self, cid: Option<&str>) {
        match cid {
            None => {
                self.signal_strength_db
                    .store((-160.0f32).to_bits(), Ordering::Relaxed);
                self.squelch_open.store(true, Ordering::Relaxed);
            }
            Some(id) => {
                let mut map = self.sessions.lock().unwrap();
                if let Some(s) = map.get_mut(id) {
                    s.signal_strength_db = -160.0;
                    s.squelch_open = true;
                }
            }
        }
    }

    /// Hardware retune for everyone: every session's listening offset resets.
    /// Must be called with the inner lock already held (lock order: inner ->
    /// sessions everywhere) or via scroll_band_to.
    fn reset_client_offsets_locked(&self, inner: &mut RadioInner) {
        inner.tune_offset_hz = 0.0;
        for s in self.sessions.lock().unwrap().values_mut() {
            s.offset_hz = 0.0;
        }
    }

    pub fn signal_db(&self) -> f32 {
        f32::from_bits(self.signal_strength_db.load(Ordering::Relaxed))
    }

    /// Apply the shared-tuner part of a click-to-tune/control request.
    /// Returns (updated config, recentered, new tune_offset).
    pub fn apply_tune(
        &self,
        cid: Option<&str>,
        req: &TuneRequest,
        admin: bool,
    ) -> Result<(RadioConfig, bool, f64), TuneError> {
        if !admin && req.touches_hardware() {
            return Err(TuneError::AdminOnly("Only the admin can change the receiver settings"));
        }
        let alone = !self.others_connected(cid);
        let mut inner = self.inner.write().unwrap();
        let cur = inner.config.clone();

        // Listening defaults: a browser's own session when cid is present
        // (created from the shared defaults on its first tune), otherwise the
        // legacy global state.
        let (base_mode, base_bw, base_squelch, base_offset) = match cid {
            Some(id) => match self.sessions.lock().unwrap().get(id) {
                Some(s) => (s.mode.clone(), s.demod_bw, s.squelch, s.offset_hz),
                None => (cur.mode.clone(), cur.demod_bw, cur.squelch, 0.0),
            },
            None => (
                cur.mode.clone(),
                cur.demod_bw,
                cur.squelch,
                inner.tune_offset_hz,
            ),
        };

        if let Some(freq) = req.freq {
            if !(TUNE_MIN_HZ..=TUNE_MAX_HZ).contains(&freq) {
                return Err(TuneError::Invalid(format!(
                    "center_freq must be between {} and {} Hz",
                    TUNE_MIN_HZ, TUNE_MAX_HZ
                )));
            }
        }
        let next_mode = match &req.mode {
            Some(m) => m.to_lowercase(),
            None => base_mode.clone(),
        };
        if !["wbfm", "nfm", "am", "usb", "lsb", "cw"].contains(&next_mode.as_str()) {
            return Err(TuneError::Invalid("mode must be one of: am, cw, lsb, nfm, usb, wbfm".to_string()));
        }
        let next_fft = match req.fft_size {
            Some(f) => {
                if !VALID_FFT_SIZES.contains(&f) {
                    return Err(TuneError::Invalid("fft_size must be one of: 2048, 4096, 8192, 16384, 32768".to_string()));
                }
                f as usize
            }
            None => cur.fft_size,
        };
        let next_gain = match &req.gain {
            None => cur.gain.clone(),
            Some(Value::String(s)) => {
                let sl = s.to_lowercase();
                if sl == "auto" || sl == "-1" {
                    "auto".to_string()
                } else {
                    let gv: f64 = sl.parse().map_err(|_| format!("gain must be 'auto' or dB, got {:?}", s))?;
                    if !(-10.0..=60.0).contains(&gv) {
                        return Err(TuneError::Invalid(format!("gain {} dB out of range (-10..60)", gv)));
                    }
                    s.clone()
                }
            }
            Some(Value::Number(n)) => {
                let gv = n.as_f64().unwrap_or(f64::NAN);
                if gv == -1.0 {
                    "auto".to_string()
                } else if !(-10.0..=60.0).contains(&gv) {
                    return Err(TuneError::Invalid(format!("gain {} dB out of range (-10..60)", gv)));
                } else {
                    n.to_string()
                }
            }
            Some(_) => return Err(TuneError::Invalid("gain must be 'auto' or a number in dB".to_string())),
        };

        let next_bw = match req.demod_bw {
            Some(b) => {
                if !(50..=250_000).contains(&b) {
                    return Err(TuneError::Invalid("demod_bw must be between 50 and 250000".to_string()));
                }
                b
            }
            None => {
                if req.mode.is_some() && next_mode != base_mode {
                    bandwidth_preset(&next_mode).default
                } else {
                    base_bw
                }
            }
        };
        let preset = bandwidth_preset(&next_mode);
        let next_bw = next_bw.clamp(preset.min, preset.max);

        let next_squelch = req.squelch.unwrap_or(base_squelch);
        let next_rtl_agc = req.rtl_agc.unwrap_or(cur.rtl_agc);
        let next_bias = req.bias_tee.unwrap_or(cur.bias_tee);
        let next_direct = match req.direct_sampling {
            Some(d) if (0..=2).contains(&d) => d as i32,
            Some(_) => return Err(TuneError::Invalid("direct_sampling must be 0, 1 or 2".to_string())),
            None => cur.direct_sampling,
        };
        let next_ppm = req.ppm.unwrap_or(cur.ppm);
        if next_ppm.abs() > PPM_LIMIT {
            return Err(TuneError::Invalid(format!("ppm must be between -{PPM_LIMIT} and {PPM_LIMIT}")));
        }

        let mut recentered = false;
        let mut new_offset = base_offset;
        let mut new_center = cur.center_freq;
        if let Some(freq) = req.freq {
            let offset = freq as f64 - cur.center_freq as f64;
            let edge = 0.45 * cur.sample_rate as f64;
            let may_move = admin || public_tuning();
            if offset.abs() > edge && !may_move {
                return Err(TuneError::AdminOnly(
                    "That is outside the received band; only the admin can move it",
                ));
            }
            // Alone, the admin also gets the band recentred for a station the
            // tuner filter weakens; it would throw other listeners off theirs.
            let reach = if may_move && alone && self.source_name() == "rtl-sdr" {
                edge.min(tuner_bandwidth(cur.sample_rate, cur.wide_filter) as f64 / 2.0 - 100_000.0)
            } else {
                edge
            };
            if offset.abs() <= reach {
                // Click-to-tune inside the captured band: keep the hardware
                // centre, just move the listening point.
                new_offset = offset.clamp(-(cur.sample_rate as f64) / 2.0, cur.sample_rate as f64 / 2.0);
            } else {
                new_center = freq;
                new_offset = 0.0;
                recentered = true;
            }
        }

        // Hardware/control fields are shared; for cid clients the legacy
        // global mode/bandwidth/squelch stay untouched in the shared config.
        let per_client = cid.is_some();
        inner.config = RadioConfig {
            center_freq: new_center,
            sample_rate: cur.sample_rate,
            gain: next_gain,
            mode: if per_client { cur.mode.clone() } else { next_mode.clone() },
            ppm: next_ppm,
            fft_size: next_fft,
            demod_bw: if per_client { cur.demod_bw } else { next_bw },
            squelch: if per_client { cur.squelch } else { next_squelch },
            rtl_agc: next_rtl_agc,
            bias_tee: next_bias,
            direct_sampling: next_direct,
            wide_filter: req.wide_filter.unwrap_or(cur.wide_filter),
        };
        let cfg = inner.config.clone();

        if let Some(id) = cid {
            if recentered {
                self.reset_client_offsets_locked(&mut inner);
            }
            let mut sessions = self.sessions.lock().unwrap();
            let sess = sessions.entry(id.to_string()).or_insert_with(|| ClientSession::from_config(&cur));
            sess.mode = next_mode;
            sess.demod_bw = next_bw;
            sess.squelch = next_squelch;
            sess.offset_hz = if recentered { 0.0 } else { new_offset };
            let mut display = cfg;
            display.mode = sess.mode.clone();
            display.demod_bw = sess.demod_bw;
            display.squelch = sess.squelch;
            let final_offset = sess.offset_hz;
            drop(sessions);
            self.purge_idle_sessions();
            Ok((display, recentered, final_offset))
        } else {
            inner.tune_offset_hz = new_offset;
            if recentered {
                // Hardware moved for everyone: reset all client sessions too.
                self.reset_client_offsets_locked(&mut inner);
            }
            let final_offset = inner.tune_offset_hz;
            Ok((cfg, recentered, final_offset))
        }
    }

    /// Hard retune used by 1x drag-pan (clamped to the tuner range).
    /// Drag past the edge: move the band but leave every station at its
    /// frequency; one that is no longer received stops at the edge.
    pub fn scroll_band_to(&self, target_hz: f64, max_step: f64) {
        let mut inner = self.inner.write().unwrap();
        let center = inner.config.center_freq as f64;
        let target = (target_hz - center).clamp(-max_step, max_step) + center;
        let clamped = target
            .round()
            .clamp(TUNE_MIN_HZ as f64, TUNE_MAX_HZ as f64) as i64;
        if clamped != inner.config.center_freq {
            let moved = (clamped - inner.config.center_freq) as f64;
            let edge = 0.45 * inner.config.sample_rate as f64;
            inner.config.center_freq = clamped;
            inner.tune_offset_hz = (inner.tune_offset_hz - moved).clamp(-edge, edge);
            for s in self.sessions.lock().unwrap().values_mut() {
                s.offset_hz = (s.offset_hz - moved).clamp(-edge, edge);
            }
        }
    }

    pub fn status_json(&self, cid: Option<&str>) -> Value {
        let (config, legacy_offset) = self.snapshot();
        let waterfall_clients = self.waterfall_clients.load(Ordering::Relaxed);
        let audio_clients = self.audio_clients.load(Ordering::Relaxed);
        let total = self.unique_client_count();
        let (display_config, tuned, offset, signal_db, squelch_open) = match cid {
            Some(id) => {
                let s = self.get_session(id);
                let mut merged = config.clone();
                merged.mode = s.mode;
                merged.demod_bw = s.demod_bw;
                merged.squelch = s.squelch;
                (
                    merged,
                    config.center_freq as f64 + s.offset_hz,
                    s.offset_hz,
                    s.signal_strength_db,
                    s.squelch_open,
                )
            }
            None => (
                config.clone(),
                config.center_freq as f64 + legacy_offset,
                legacy_offset,
                self.signal_db(),
                self.squelch_open.load(Ordering::Relaxed),
            ),
        };
        json!({
            "instance_id": self.instance_id,
            "source": self.source_name(),
            "running": self.running.load(Ordering::Relaxed),
            "ring_depth": 0,
            "dropped_blocks": self.dropped_blocks.load(Ordering::Relaxed),
            "waterfall_clients": waterfall_clients,
            "audio_clients": audio_clients,
            "shared_tuner": true,
            "total_clients": total,
            "bandwidth_presets": bandwidth_presets_json(),
            "config": display_config,
            "tuned_freq": tuned,
            "tune_offset": offset,
            "signal_strength_db": signal_db,
            "squelch_open": squelch_open,
            "device_info": {},
        })
    }
}

pub fn env_string(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

pub fn env_int(name: &str, default: i64) -> i64 {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => v.replace('_', "").trim().parse().unwrap_or(default),
        _ => default,
    }
}

pub fn env_float(name: &str, default: f64) -> f64 {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => v.trim().parse().unwrap_or(default),
        _ => default,
    }
}

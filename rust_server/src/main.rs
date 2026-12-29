//! GermSDR pure-Rust server: axum HTTP/WebSocket + tokio tasks + native DSP.
//!
//! Features:
//!   * same REST/WebSocket protocol as the Python FastAPI backend
//!   * per-client waterfall view state (independent zoom/pan + accumulator)
//!   * per-client DSP worker thread for audio (independent demod chain state)
//!   * simulated IQ source by default, RTL-SDR via librtlsdr when available

mod auth;
mod capture;
mod dsp;
mod filter;
mod state;

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{ConnectInfo, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::sync::{broadcast, mpsc};
use tower_http::services::{ServeDir, ServeFile};

use capture::IqBlock;
use state::{RadioConfig, Shared};

#[derive(Clone)]
struct AppState {
    shared: Arc<Shared>,
    tx: broadcast::Sender<Arc<IqBlock>>,
    auth: Arc<auth::AdminAuth>,
}

fn main() {
    let host = state::env_string("SDR_HOST", "0.0.0.0");
    let port = state::env_int("SDR_PORT", 8080).clamp(1, 65535) as u16;
    let rate = state::env_int("SDR_RATE", 2_400_000).max(1) as u32;
    let freq = state::env_int("SDR_FREQ", 100_800_000);
    let gain = state::env_string("SDR_GAIN", "30");
    let mut ppm = state::env_float("SDR_PPM", 0.0);
    if !(ppm.abs() <= state::PPM_LIMIT) {
        eprintln!("[config] invalid SDR_PPM={ppm}, using 0");
        ppm = 0.0;
    }
    let mut fft_size = state::env_int("SDR_FFT", 32_768) as usize;
    if !state::VALID_FFT_SIZES.contains(&(fft_size as i64)) {
        eprintln!("[config] invalid SDR_FFT={fft_size}, using 32768");
        fft_size = 32_768;
    }
    // librtlsdr only accepts whole 512-byte USB packets (256 IQ samples).
    let block_size = (state::env_int("SDR_BLOCK", 65_536).clamp(256, 1 << 22) as usize).div_ceil(256) * 256;
    let fps = state::env_float("SDR_WATERFALL_FPS", 25.0).max(1.0);

    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let default_dist = project_root.join("frontend").join("dist");
    let dist = std::env::var("SDR_FRONTEND_DIST")
        .map(PathBuf::from)
        .unwrap_or(default_dist);
    let dll_dir = std::env::var("SDR_DLL_DIR")
        .map(PathBuf::from)
        .ok()
        .or_else(|| Some(project_root.clone()));

    let password = state::env_string("SDR_ADMIN_PASSWORD", "");
    if password.is_empty() {
        eprintln!(
            "[config] SDR_ADMIN_PASSWORD is not set: only a browser on this computer \
             (http://localhost) can control the receiver"
        );
    } else if password.chars().count() < auth::MIN_PASSWORD_LENGTH {
        eprintln!(
            "[config] SDR_ADMIN_PASSWORD must have at least {} characters",
            auth::MIN_PASSWORD_LENGTH
        );
        std::process::exit(1);
    }
    let admin_auth = Arc::new(auth::AdminAuth::new(password));

    let mut config = RadioConfig::new(freq, rate, gain, ppm, fft_size);
    config.wide_filter = matches!(
        state::env_string("SDR_WIDE_FILTER", "").to_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    );
    let shared = Arc::new(Shared::new(
        config,
        "starting".to_string(),
        dist.clone(),
        fps,
        block_size,
        host.clone(),
        port,
        dll_dir,
    ));

    let (tx, _rx) = broadcast::channel::<Arc<IqBlock>>(64);
    let stop = Arc::new(AtomicBool::new(false));
    let shared_cap = shared.clone();
    let tx_cap = tx.clone();
    let stop_cap = stop.clone();
    let capture_thread = thread::Builder::new()
        .name("sdr-capture".into())
        .spawn(move || {
            let h = capture::spawn_capture(shared_cap, tx_cap, stop_cap);
            let _ = h.join();
        })
        .expect("spawn capture supervisor");

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");
    let shared_rt = shared.clone();
    rt.block_on(async move {
        let index = dist.join("index.html");
        let serve = ServeDir::new(&dist).fallback(ServeFile::new(index));
        let app = Router::new()
            .route("/api/health", get(health))
            .route("/api/status", get(status))
            .route("/api/tune", post(tune))
            .route("/api/login", post(login))
            .route("/api/logout", post(logout))
            .route("/ws/waterfall", get(ws_waterfall))
            .route("/ws/audio", get(ws_audio))
            .fallback_service(serve)
            .with_state(AppState {
                shared: shared_rt.clone(),
                tx: tx.clone(),
                auth: admin_auth,
            });

        let addr = format!("{}:{}", host, port);
        let listener = match tokio::net::TcpListener::bind(&addr).await {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[server] failed to bind {addr}: {e}");
                return;
            }
        };
        println!(
            "[server] GermSDR Rust server listening on http://{addr} (source: {}, frontend: {})",
            shared_rt.source_name(),
            dist.display()
        );
        let result = axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>())
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await;
        if let Err(e) = result {
            eprintln!("[server] error: {e}");
        }
    });
    stop.store(true, Ordering::Relaxed);
    let _ = capture_thread.join();
}

// ---------------------------------------------------------------------------
// REST handlers
// ---------------------------------------------------------------------------

async fn health(State(s): State<AppState>) -> Json<Value> {
    Json(json!({
        "ok": true,
        "running": s.shared.running.load(Ordering::Relaxed),
    }))
}

async fn status(
    State(s): State<AppState>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(params): Query<HashMap<String, String>>,
) -> Json<Value> {
    let cid = params.get("cid").map(|c| c.as_str()).filter(|c| !c.is_empty());
    let mut status = s.shared.status_json(cid);
    let admin = s.auth.is_admin(peer, &headers);
    status["admin"] = admin.into();
    status["can_move_band"] = (admin || state::public_tuning()).into();
    status["login_available"] = s.auth.login_available().into();
    Json(status)
}

fn error(status: StatusCode, detail: &str) -> Response {
    (status, Json(json!({"detail": detail}))).into_response()
}

#[derive(serde::Deserialize)]
struct LoginRequest {
    password: String,
}

async fn login(
    State(s): State<AppState>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(req): Json<LoginRequest>,
) -> Response {
    if !s.auth.login_available() {
        return error(
            StatusCode::FORBIDDEN,
            "Set SDR_ADMIN_PASSWORD on the server to enable the admin login",
        );
    }
    match s.auth.login(peer.ip(), &req.password) {
        Ok(token) => {
            let secure = if auth::is_https(&headers) { "; Secure" } else { "" };
            let cookie = format!(
                "{}={token}; Max-Age={}; Path=/; HttpOnly; SameSite=Strict{secure}",
                auth::COOKIE_NAME,
                auth::SESSION_SECONDS
            );
            ([(header::SET_COOKIE, cookie)], Json(json!({"admin": true}))).into_response()
        }
        Err(auth::LoginError::WrongPassword) => error(StatusCode::UNAUTHORIZED, "Wrong password"),
        Err(auth::LoginError::TooManyAttempts) => error(
            StatusCode::TOO_MANY_REQUESTS,
            "Too many attempts, try again in a minute",
        ),
    }
}

async fn logout() -> Response {
    let cookie = format!("{}=; Max-Age=0; Path=/; HttpOnly; SameSite=Strict", auth::COOKIE_NAME);
    ([(header::SET_COOKIE, cookie)], Json(json!({"admin": false}))).into_response()
}

async fn tune(
    State(s): State<AppState>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(params): Query<HashMap<String, String>>,
    Json(req): Json<state::TuneRequest>,
) -> Response {
    let cid = params.get("cid").map(|c| c.as_str()).filter(|c| !c.is_empty());
    match s.shared.apply_tune(cid, &req, s.auth.is_admin(peer, &headers)) {
        Ok((cfg, recentered, offset)) => {
            let tuned = cfg.center_freq as f64 + offset;
            Json(json!({
                "ok": true,
                "config": cfg,
                "tuned_freq": tuned,
                "tune_offset": offset,
                "recentered": recentered,
            }))
            .into_response()
        }
        Err(state::TuneError::AdminOnly(message)) => error(StatusCode::FORBIDDEN, message),
        Err(state::TuneError::Invalid(message)) => error(StatusCode::BAD_REQUEST, &message),
    }
}

// ---------------------------------------------------------------------------
// Waterfall WebSocket (per-client view + accumulator + worker thread)
// ---------------------------------------------------------------------------

async fn ws_waterfall(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(params): Query<HashMap<String, String>>,
) -> impl IntoResponse {
    let cid = params.get("cid").cloned();
    let admin = state.auth.is_admin(peer, &headers);
    ws.on_upgrade(move |socket| handle_waterfall(socket, state, cid, admin))
}

fn handle_view_control(
    shared: &Arc<Shared>,
    view: &Arc<Mutex<dsp::WaterfallView>>,
    text: &str,
    cid: Option<&str>,
    admin: bool,
) {
    let msg: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(_) => return,
    };
    if !msg.is_object() {
        return;
    }
    let (cfg, _) = shared.snapshot();
    let tuned = shared.tuned_freq_for(cid);
    let mut v = view.lock().unwrap();
    if let Some(z) = msg.get("zoom").and_then(|x| x.as_f64()) {
        v.set_zoom(z);
        // Keep the tuned signal visible: recentre on it if zooming pushed it out.
        let frac = 0.5 + (tuned - cfg.center_freq as f64) / cfg.sample_rate as f64;
        if (frac - v.pan).abs() > 0.5 / v.zoom {
            v.set_pan(frac);
        }
    }
    if let Some(ph) = msg.get("pan_hz").and_then(|x| x.as_f64()) {
        let half = 0.5 / v.zoom;
        let mut frac = 0.5 + (ph - cfg.center_freq as f64) / cfg.sample_rate as f64;
        let past_edge = (half - frac).max(frac - (1.0 - half)) > 1e-3 * half;
        if past_edge && (admin || state::public_tuning()) {
            shared.scroll_band_to(ph, cfg.sample_rate as f64);
            let center = shared.config().center_freq as f64;
            frac = 0.5 + (ph - center) / cfg.sample_rate as f64;
        }
        v.set_pan(frac);
    } else if let Some(p) = msg.get("pan").and_then(|x| x.as_f64()) {
        v.set_pan(p);
    }
}

#[allow(clippy::too_many_arguments)]
fn waterfall_worker(
    tx: broadcast::Sender<Arc<IqBlock>>,
    shared: Arc<Shared>,
    view: Arc<Mutex<dsp::WaterfallView>>,
    out: mpsc::Sender<Vec<u8>>,
    stop: Arc<AtomicBool>,
) {
    let mut rx = tx.subscribe();
    let handle = tokio::runtime::Handle::current();
    let mut seq: u32 = 0;
    while !stop.load(Ordering::Relaxed) {
        // Wait with a short timeout so a disconnected client's worker exits
        // promptly even when no IQ blocks are arriving (e.g. RTL retrying).
        let received = handle.block_on(async {
            tokio::time::timeout(Duration::from_millis(100), rx.recv()).await
        });
        let block = match received {
            Err(_elapsed) => continue,
            Ok(Ok(b)) => b,
            Ok(Err(broadcast::error::RecvError::Lagged(n))) => {
                shared.dropped_blocks.fetch_add(n, Ordering::Relaxed);
                continue;
            }
            Ok(Err(broadcast::error::RecvError::Closed)) => break,
        };
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let cfg = shared.config();
        let fps = shared.waterfall_fps.max(1.0);
        let sr = block.sample_rate.max(1);
        let block_seconds = block.samples.len() as f64 / sr as f64;
        let rows = ((block_seconds * fps - 1e-6).ceil() as i64).clamp(1, 16) as usize;
        let win = (block.samples.len() / rows).max(1);
        let row_interval = if rows > 1 {
            Duration::from_secs_f64(block_seconds * 0.9 / rows as f64)
        } else {
            Duration::ZERO
        };
        let mut v = view.lock().unwrap();
        for r in 0..rows {
            let start = r * win;
            if start >= block.samples.len() {
                break;
            }
            let end = if r == rows - 1 {
                block.samples.len()
            } else {
                ((r + 1) * win).min(block.samples.len())
            };
            let chunk = &block.samples[start..end];
            let (bins, slice_center, slice_rate) =
                v.compute(chunk, cfg.fft_size, sr, block.center_freq as f64);
            let mut frame = Vec::with_capacity(20 + bins.len());
            frame.extend_from_slice(&seq.to_le_bytes());
            frame.extend_from_slice(&slice_center.to_le_bytes());
            frame.extend_from_slice(&(slice_rate as f32).to_le_bytes());
            frame.extend_from_slice(&(bins.len() as u16).to_le_bytes());
            frame.extend_from_slice(&0u16.to_le_bytes());
            frame.extend_from_slice(&bins);
            seq = seq.wrapping_add(1);
            // Non-blocking publish: if the client can't keep up, skip rows
            // rather than stalling the capture pipeline, and account for the
            // dropped frame in the shared drop counter.
            match out.try_send(frame) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Full(_)) => {
                    shared.dropped_blocks.fetch_add(1, Ordering::Relaxed);
                }
                Err(mpsc::error::TrySendError::Closed(_)) => return,
            }
            if r + 1 < rows && !row_interval.is_zero() {
                thread::sleep(row_interval);
            }
        }
        drop(v);
    }
}

async fn handle_waterfall(socket: WebSocket, state: AppState, cid: Option<String>, admin: bool) {
    let (mut sender, mut receiver) = socket.split();
    let shared = state.shared.clone();
    let client_key = shared.register_client(cid.as_deref());
    let view = Arc::new(Mutex::new(dsp::WaterfallView::new()));
    let stop = Arc::new(AtomicBool::new(false));
    let (out_tx, mut out_rx) = mpsc::channel::<Vec<u8>>(8);
    let worker = tokio::task::spawn_blocking({
        let tx = state.tx.clone();
        let shared = shared.clone();
        let view = view.clone();
        let stop = stop.clone();
        move || waterfall_worker(tx, shared, view, out_tx, stop)
    });
    shared.waterfall_clients.fetch_add(1, Ordering::Relaxed);
    loop {
        tokio::select! {
            sent = out_rx.recv() => {
                match sent {
                    Some(bytes) => {
                        if sender.send(Message::Binary(bytes.into())).await.is_err() {
                            break;
                        }
                    }
                    None => break,
                }
            }
            incoming = receiver.next() => {
                match incoming {
                    Some(Ok(Message::Text(text))) => {
                        handle_view_control(&shared, &view, text.as_str(), cid.as_deref(), admin);
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Err(_)) => break,
                    _ => {}
                }
            }
        }
    }
    stop.store(true, Ordering::Relaxed);
    shared.waterfall_clients.fetch_sub(1, Ordering::Relaxed);
    shared.unregister_client(&client_key);
    drop(out_rx);
    let _ = worker.await;
}

// ---------------------------------------------------------------------------
// Audio WebSocket (per-client DSP worker thread + demod chain)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn audio_worker(
    tx: broadcast::Sender<Arc<IqBlock>>,
    shared: Arc<Shared>,
    out: mpsc::Sender<Vec<u8>>,
    stop: Arc<AtomicBool>,
    cid: Option<String>,
) {
    let mut rx = tx.subscribe();
    let handle = tokio::runtime::Handle::current();
    let mut chain: Option<(germsdr_dsp::DemodChain, (String, u32, u32, i64))> = None;
    let mut last_rate: Option<u32> = None;
    while !stop.load(Ordering::Relaxed) {
        let received = handle.block_on(async {
            tokio::time::timeout(Duration::from_millis(100), rx.recv()).await
        });
        let block = match received {
            Err(_elapsed) => continue,
            Ok(Ok(b)) => b,
            Ok(Err(broadcast::error::RecvError::Lagged(n))) => {
                shared.dropped_blocks.fetch_add(n, Ordering::Relaxed);
                continue;
            }
            Ok(Err(broadcast::error::RecvError::Closed)) => break,
        };
        if stop.load(Ordering::Relaxed) {
            break;
        }
        // Per-browser listening settings (or legacy global state without cid).
        let (cfg, mode, bw, squelch, offset) = shared.listening_params(cid.as_deref());
        // Skip blocks captured with the old hardware configuration (e.g. a
        // queued block from before an out-of-band recentre); demodulating
        // them at the new offset produces a burst of wrong-frequency audio.
        if block.center_freq != cfg.center_freq || block.sample_rate != cfg.sample_rate {
            continue;
        }
        let rate = block.sample_rate;
        let rate_changed = last_rate != Some(rate);
        let key = (mode.clone(), rate, state::AUDIO_RATE, bw);
        let need_rebuild = chain.as_ref().map(|(_, k)| k != &key).unwrap_or(true);
        if need_rebuild {
            match dsp::build_chain(&mode, rate, state::AUDIO_RATE, bw.max(50) as u32) {
                Some(mut c) => {
                    let ramp = if rate_changed || last_rate.is_none() { 0.060 } else { 0.005 };
                    c.set_mute_ramp_samples((ramp * state::AUDIO_RATE as f64) as i32);
                    chain = Some((c, key));
                }
                None => chain = None,
            }
            last_rate = Some(rate);
        }
        if let Some((c, _)) = chain.as_mut() {
            let pcm = c.process_block(&block.samples, offset, squelch);
            shared.set_signal_metrics(cid.as_deref(), c.last_if_power(), c.is_squelch_open());
            if !pcm.is_empty() {
                let mut bytes = Vec::with_capacity(pcm.len() * 4);
                for v in &pcm {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                // Audio: drop the packet when the client is backed up (same
                // behaviour as the Python backend's drop-newest audio hub).
                match out.try_send(bytes) {
                    Ok(()) => {}
                    Err(mpsc::error::TrySendError::Full(_)) => {
                        shared.dropped_blocks.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => break,
                }
            }
        }
    }
}

async fn ws_audio(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
    Query(params): Query<HashMap<String, String>>,
) -> impl IntoResponse {
    let cid = params.get("cid").cloned();
    ws.on_upgrade(move |socket| handle_audio(socket, state, cid))
}

async fn handle_audio(socket: WebSocket, state: AppState, cid: Option<String>) {
    let (mut sender, mut receiver) = socket.split();
    let shared = state.shared.clone();
    let client_key = shared.register_client(cid.as_deref());
    let stop = Arc::new(AtomicBool::new(false));
    let (out_tx, mut out_rx) = mpsc::channel::<Vec<u8>>(8);
    let worker = tokio::task::spawn_blocking({
        let tx = state.tx.clone();
        let shared = shared.clone();
        let stop = stop.clone();
        let cid_worker = cid.clone();
        move || audio_worker(tx, shared, out_tx, stop, cid_worker)
    });
    shared.audio_clients.fetch_add(1, Ordering::Relaxed);
    loop {
        tokio::select! {
            sent = out_rx.recv() => {
                match sent {
                    Some(bytes) => {
                        if sender.send(Message::Binary(bytes.into())).await.is_err() {
                            break;
                        }
                    }
                    None => break,
                }
            }
            incoming = receiver.next() => {
                match incoming {
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Err(_)) => break,
                    _ => {}
                }
            }
        }
    }
    stop.store(true, Ordering::Relaxed);
    shared.audio_clients.fetch_sub(1, Ordering::Relaxed);
    shared.unregister_client(&client_key);
    drop(out_rx);
    let _ = worker.await;
    // Reset this client's meter/squelch status AFTER the worker has exited so
    // it can't be overwritten by one more block (legacy global or per-session).
    shared.reset_signal_metrics(cid.as_deref());
}

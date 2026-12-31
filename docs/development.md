# Development

## Layout

```text
backend/          Python server: receivers, sound, waterfall, web API
  decoders/       the decoders, their channels and the map positions
  capture.py      RTL-SDR and simulated receiver
  mirisdr.py      RSP1 and MSi.SDR clones
  dsp.py          filters and demodulators
  native.py       connection to the Rust library
  pipeline.py     sends waterfall and sound to every listener
  visitors.py     visitor list, kick, ban
  reporter.py     PSK Reporter
  server.py       FastAPI routes and WebSockets
frontend/         the page: TypeScript, WebGL 2, Web Audio
rust_dsp/         fast signal processing, used by the Python server
rust_server/      optional server written only in Rust
tools/            builds the decoder programs and the list of cities
tests/            pytest
```

## Run it without a receiver

Backend, on Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
SDR_SOURCE=sim .venv/bin/python -m uvicorn backend.server:app --port 8080
```

On Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
$env:SDR_SOURCE = "sim"
.\.venv\Scripts\python -m uvicorn backend.server:app --port 8080
```

Frontend, in a second window:

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. It passes `/api` and `/ws` on to port 8080.
For a real RTL-SDR also install `requirements-sdr.txt` and set `SDR_SOURCE=rtl`.

Tests: `python -m pytest tests`. Those for a decoder program are skipped when it
is not installed.

## Native Rust DSP core

`rust_dsp/` builds a small C-ABI library (`germsdr_dsp.dll` / `.so`) that
offloads the hot DSP to Rust: windowed FFT spectrum (`rustfft`), stateful
complex/real FIR filters, the stateful multistage IQ channelizer, a polyphase
rational resampler, and a complete streaming demodulation chain (frequency
shift, channelize, WBFM/AM/SSB/CW demod, de-emphasis, resampling, AGC/FM
leveller, mute ramp, and squelch). `backend/native.py` loads it via `ctypes`
and `backend/dsp.py` uses it automatically when present; otherwise it falls
back to NumPy/SciPy. Force the Python path with `SDR_DISABLE_NATIVE=1`.

Build on Windows (after installing Rust via rustup):

```powershell
powershell -ExecutionPolicy Bypass -File rust_dsp\build.ps1
```

The script runs `cargo build --release` and copies the library next to
`backend/native.py`. On Linux/macOS run `cargo build --release` in `rust_dsp/`
and copy `target/release/libgermsdr_dsp.so` (or `.dylib`) to `backend/`.

## Pure-Rust server (optional)

`rust_server/` is a standalone `axum` + `tokio` implementation of the same
HTTP/WebSocket protocol and frontend, built on the Rust DSP core:

- Per-client waterfall views: each `/ws/waterfall` connection owns its own
  zoom/pan state, hi-res FFT accumulator, and worker thread.
- Per-client audio: each `/ws/audio` connection owns a worker thread and its own
  streaming `DemodChain` state (mixer, channelizer, WBFM/AM/SSB/CW, resampling,
  AGC/FM leveller, squelch).
- Shared tuner config/state (`/api/tune`, `/api/status`) matches the Python API.
- Capture: simulated generator, or RTL-SDR via `librtlsdr` loaded dynamically
  (falls back to the simulated source in `auto` mode when no dongle/library is
  available).

Build and run on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File rust_server\build.ps1
$env:SDR_SOURCE = "sim"   # or "rtl" / "auto"
.\rust_server\target\release\germsdr-server.exe
```

It accepts the same `SDR_*` environment variables (host defaults to
`0.0.0.0`, port `8080`, frontend defaults to `frontend/dist`). On Linux/macOS
run `cargo build --release` in `rust_server/`. The Python backend remains the
default and is not replaced; the Docker image builds both the native DSP
library and the Rust server binary (override the container command with
`/app/germsdr-server` to run the Rust server).

## Waterfall protocol

Waterfall frames use a 20-byte little-endian header followed by `fft_size`
single-byte bins:

```text
uint32 seq
float64 center_freq
float32 sample_rate
uint16 fft_size
uint16 flags
uint8  bins[fft_size]
```

Each uint8 bin encodes dBFS as `byte = round((db + 160) / 200 * 255)` (browser
decode: `db = byte / 255 * 200 - 160`, ~0.78 dB quantisation). This is 4x
smaller than float32 (32 KiB per 32k-bin row) and maps directly to the
renderer's R8 texture, so the client does no per-bin float->byte conversion.
If a client GPU cannot allocate a 32,768-wide texture, the renderer keeps
the full-resolution websocket frame and peak-reduces it into the largest
supported single-channel texture.

## Several listeners

The RF front-end is shared (one dongle): hardware `center_freq`, `sample_rate`,
`gain`, `ppm`, `fft_size`, RTL AGC, Bias-T and direct sampling are global.
Each browser sends a per-page `?cid=` id and has its own **listening session**:
independent listening offset, mode, demodulation bandwidth, squelch, signal
meter and audio demodulator state. `/api/tune?cid=...` and
`/api/status?cid=...` operate on that session; requests without `cid` keep the
legacy shared-tuner behaviour. An out-of-band tune (or 1x drag retune) moves
the shared hardware centre and resets every client's offset to 0 while keeping
each client's mode/bandwidth/squelch.

`/api/status` reports `waterfall_clients`, `audio_clients` (socket counts),
`total_clients` (distinct `cid`s), and `shared_tuner: true` so the UI can badge
"shared" when more than one browser is connected. Zoom
and pan of the waterfall belong to each listener too, in both servers.

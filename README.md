# GermSDR WebSDR

High-performance WebSDR starter for RTL-SDR v4 receivers with a Python DSP backend,
binary WebSockets, a WebGL 2 waterfall, and Web Audio playback.

The app defaults to `SDR_SOURCE=auto`: it uses an RTL-SDR when `pyrtlsdr` is
available, otherwise it starts a simulated IQ source so the browser UI can be
tested without hardware.

## Project Layout

```text
backend/
  capture.py      IQ ring buffer plus simulated and RTL-SDR capture sources
  dsp.py          FFT, WBFM, AM, SSB, and CW demodulation helpers
  native.py       ctypes bridge to the optional Rust DSP kernels
  pipeline.py     Single DSP pump that broadcasts waterfall and audio frames
  protocol.py     20-byte binary waterfall frame format (uint8 dB bins)
  server.py       FastAPI REST and WebSocket endpoints
frontend/
  src/            Vanilla TypeScript WebGL/Web Audio client
  public/         AudioWorklet processor
rust_dsp/         Native Rust DSP core (FFT spectrum, FIR filters, channelizer)
tests/            Focused DSP, protocol, and native-parity tests
```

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

## Run Locally

Backend:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
$env:SDR_SOURCE = "sim"
.\.venv\Scripts\python -m uvicorn backend.server:app --host 127.0.0.1 --port 8080
```

Frontend:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. The Vite dev server proxies `/api` and `/ws` to
the backend on port `8080`.

## RTL-SDR v4

Install the optional SDR dependency set when the dongle and driver are ready:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-sdr.txt
$env:SDR_SOURCE = "rtl"
```

Useful environment variables:

```text
SDR_FREQ=100800000
SDR_RATE=2400000
SDR_GAIN=30
SDR_PPM=0
SDR_FFT=32768
SDR_BLOCK=65536
SDR_WIDE_FILTER=0
SDR_ADMIN_PASSWORD=
```

`SDR_WIDE_FILTER=1` passes the whole captured band through the tuner. By default
a 1.5 MHz filter protects the ADC from strong stations, which weakens signals
more than about 750 kHz from the centre.

## Admin and listeners

Everyone can listen: tune inside the received band, choose mode, bandwidth and
squelch, and zoom their own waterfall. Only the admin can move the band or change
gain, PPM, FFT size, Bias-T and the other hardware options.

- Set `SDR_ADMIN_PASSWORD` (at least 8 characters) and use **Log in** in the page.
- Without a password nobody can log in, and only a browser on the server itself
  (`http://localhost:8080`) has control.
- Use HTTPS when the server is reachable from outside: over plain HTTP the
  password can be read on the network, and browsers do not play the audio.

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

## Docker

On Linux hosts with USB pass-through:

```bash
docker compose up --build
```

The compose file maps `/dev/bus/usb` and starts the backend on port `8080`. Put
the admin password into a file named `.env` next to `docker-compose.yml`:

```text
SDR_ADMIN_PASSWORD=choose-a-long-password
```

## Protocol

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

## Multi-user note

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
"shared" when more than one browser is connected. The Rust server also keeps
per-client waterfall zoom/pan views; the Python backend's waterfall view
(zoom/pan) is still shared while its audio/demod path is per-client.

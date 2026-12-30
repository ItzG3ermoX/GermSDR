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
SDR_PUBLIC_TUNING=0
SDR_ADMIN_PASSWORD=
```

`SDR_WIDE_FILTER=1` passes the whole captured band through the tuner. By default
a 1.5 MHz filter protects the ADC from strong stations, which weakens signals
more than about 750 kHz from the centre.

## Admin and listeners

Everyone can listen: tune inside the received band, choose mode, bandwidth and
squelch, and zoom their own waterfall. Only the admin can move the band or change
gain, PPM, FFT size, Bias-T and the other hardware options.

- `SDR_PUBLIC_TUNING=1` lets every listener move the received band. There is one
  receiver, so it moves for everybody. The hardware options stay with the admin.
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

## Visitors, kick and ban

The admin has a gear button at the top right. It lists who is connected, for how
long, where they are tuned and what they decode.

- **Kick** ends that page. The person can open it again.
- **Ban** keeps an address out for an hour, a day, a week or for good. An IPv6 ban
  covers the whole /64 network. Everybody behind the same router or mobile
  provider address is banned together. You cannot ban your own address.
- **Receiver on the map:** search for a city, and the map and the FT8 list show
  distances. Only the city's locator square (such as JO70, about 140 by 110 km) is
  saved, and every visitor can see it. The search runs on this server. City names
  come from [GeoNames](https://www.geonames.org) (CC BY 4.0, shortened by
  `tools/make-cities.py`).

- **PSK Reporter:** sends the stations heard in FT8, FT4 and WSPR to
  [pskreporter.info](https://pskreporter.info), over UDP port 4739. Off by default.
  It works while somebody has one of these decoders open and never with the
  simulated receiver. A station is reported about once an hour per band. PSK
  Reporter publishes the name, the antenna text, the locator square, and what was
  heard when; it also sees the server's internet address. Without a callsign use a
  listener name with your country's prefix, such as `W/SWL/BOSTON`. The square is
  always the large one, such as JO70. FT8 strengths are measured by GermSDR.

Bans, the locator and these settings are kept in `SDR_DATA_DIR` (Docker: the volume `germsdr-data`).
Behind Cloudflare or nginx the visitor's address comes from the proxy's header,
which is believed only if the proxy has a private address. The Rust server has none
of this.

## Recording

The red button next to **Listen** records what you hear; press it again (or
**Stop**) and the browser downloads a .wav file: 48 kHz, 16 bit, mono, about 6 MB
per minute and two hours at most. The name holds the start time (UTC), frequency
and mode. It is made in the visitor's browser and never stored on the server. The
volume slider does not change it, retuning and squelch do.

Press **S** to copy the waterfall, without the controls over it, to the clipboard
as a picture. Where the browser does not allow that, it is downloaded.

## Decoders

The **Decode** tab reads digital signals out of the received band. Pick a
decoder, press one of its usual frequencies or tune yourself, and press
**Start decoder**. It follows you when you tune.

| Decoder | What it shows | Needs |
|---|---|---|
| RDS | name and text of FM stations | built in |
| Morse, RTTY 45, weather RTTY 50 | text | built in |
| SSTV (Martin, Scottie, Robot, PD), weather fax | pictures | built in |
| FT8, FT4 | amateur radio messages | `decode_ft8` (ft8_lib) |
| WSPR | very weak beacons with locator and power | `wsprd` |
| APRS / packet, DTMF, ZVEI, EEA, CCIR | messages and call tones | `multimon-ng` |
| ADS-B | aircraft with position, height, speed | `dump1090` |
| ACARS, VDL2, HFDL | messages of aircraft | `acarsdec`, `dumpvdl2`, `dumphfdl` |
| AIS | ships | `AIS-catcher` |
| Sensors 433 / 868 | weather sensors, remotes, meters | `rtl_433` |
| POCSAG, FLEX | pagers, admin only | `multimon-ng` |

FT8, FT4, WSPR, APRS, ADS-B, AIS and HFDL have a **Map** button: it shows who said
where they are. The map button in the top bar opens the same map at any time and
keeps the last stations after a decoder stops. An FT8 place is the middle of a locator square, so up to about
100 km off. Map pictures come straight from openstreetmap.org to the visitor's
browser, only once the map is opened. No key is needed, but keep the credit on
the map visible.

- The Docker image builds the programs itself. On other Linux systems run
  `sudo tools/build-decoders.sh /opt/decoders`, and `sudo sh tools/build-wspr.sh
  /opt/decoders` for WSPR (the packages it needs are listed
  in the file). On Windows only the built-in ones work.
- Another folder: `SDR_DECODER_DIR`. Decoders at once, for all listeners
  together: `SDR_MAX_DECODERS` (6; 0 turns them off). Listeners on the same
  frequency share one.
- Pager messages are meant for one person, so only the logged-in admin sees them.
- ADS-B, ACARS, VDL2 and AIS need their own band. While you look at 1090 MHz, the
  receiver cannot also receive FM.
- The Rust server has no decoders yet.

### Digital voice

DMR voice is optional and off. It needs `mbelib`, whose authors warn that programs
made from it may be covered by patents. Check whether you may use it, and what you
may listen to, where you live. To switch it on, put `GERMSDR_DIGITAL_VOICE=1` in
`.env` and run `docker compose up -d --build`. Without Docker, install
`libpulse-dev` and run `sudo DECODERS="mbelib dsd" tools/build-decoders.sh /opt/decoders`.

Tune to the channel, start **DMR voice** and press **Listen**. While it runs you
hear only decoded speech. If both time slots talk, you hear the one that began
first. Encrypted calls stay silent. D-STAR, YSF, NXDN, P25 and TETRA are not
included.

## RSP1 and MSi.SDR clones

`SDR_SOURCE=rsp1` receives through [libmirisdr](https://github.com/ericek111/libmirisdr-5)
(version 4, 5 or 6), without SDRplay's own API. The Docker image contains it.

- `SDR_RATE`: 1300000 to 8000000. More than 2400000 shows a wider band and
  needs more CPU.
- `SDR_GAIN`: 0 to 102 dB. Empty or `auto` lets the program control it.
- `SDR_RSP_FLAVOUR`: `default`, or `sdrplay` if some bands are deaf. It selects
  how the input filters are switched, which differs between boards.
- On Windows put `libmirisdr.dll` next to `start.bat` and give the receiver the
  WinUSB driver with Zadig.
- The Rust server supports only the RTL-SDR.

## Server with Docker (Debian)

The kernel's TV and radio drivers take these receivers first. Turn them off once:

```bash
printf 'blacklist dvb_usb_rtl28xxu\nblacklist msi2500\nblacklist msi001\n' | sudo tee /etc/modprobe.d/germsdr.conf
sudo modprobe -r dvb_usb_rtl28xxu msi2500 msi001
```

Then plug the receiver in again and start GermSDR:

```bash
cp .env.example .env
nano .env                       # set the password and the receiver
docker compose up -d --build
docker compose logs -f
```

It listens on port `8073` (`GERMSDR_PORT`). For the sound to work it has to be
opened over HTTPS: put a reverse proxy such as Nginx Proxy Manager in front, with
WebSockets enabled.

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

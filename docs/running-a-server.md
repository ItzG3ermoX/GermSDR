# Running a server

## Docker on Debian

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

## Settings

Put them into `.env`, next to `docker-compose.yml`, and run `docker compose up -d`.

| Setting | Default in Docker | Meaning |
|---|---|---|
| `SDR_ADMIN_PASSWORD` | empty | at least 8 characters; without it nobody can log in |
| `SDR_SOURCE` | `rtl` | `rtl`, `rsp1`, or `sim` for a simulated receiver |
| `GERMSDR_PORT` | `8073` | port on the server |
| `SDR_FREQ` | `100800000` | frequency at the start, in Hz |
| `SDR_RATE` | `2400000` | width of the received band, in Hz |
| `SDR_GAIN` | automatic | gain in dB |
| `SDR_FFT` | `8192` | detail of the waterfall; more needs more network |
| `SDR_PUBLIC_TUNING` | `0` | `1`: every listener may move the band |
| `SDR_MAX_DECODERS` | `6` | decoders at once for all listeners, `0`: none |
| `GERMSDR_DIGITAL_VOICE` | `0` | `1`: build DMR voice, see [Decoders](decoders.md#digital-voice) |
| `SDR_RSP_FLAVOUR` | `default` | only for `rsp1`, see below |

Without Docker there are also `SDR_PPM`, `SDR_BLOCK`, `SDR_DATA_DIR`, `SDR_HOST`,
`SDR_PORT` and `SDR_WIDE_FILTER`. `SDR_WIDE_FILTER=1` passes the whole captured band
through the tuner. By default a 1.5 MHz filter protects the receiver from strong
stations, which weakens signals more than about 750 kHz from the centre.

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

## Gear menu: visitors, map, PSK Reporter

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

# GermSDR

**A radio receiver you share through the browser.** Plug a cheap USB receiver into a
computer, start GermSDR, and anyone with the link can look at the waterfall, tune
and listen. Visitors need no app and no account.

![GermSDR on a computer and on a phone](docs/images/germsdr.png)

*Shown with the built-in simulated receiver.*

## What it does

- **Listen:** WBFM, NFM, AM, USB, LSB and CW, with adjustable bandwidth and squelch.
  Every listener has their own station, mode and sound inside the received band.
- **Look:** a sharp, live waterfall and spectrum with zoom, band plan and station
  labels. Works on phones too.
- **Decode:** RDS, FT8, FT4, WSPR, Morse, RTTY, SSTV, weather fax, APRS, aircraft,
  ships, weather sensors and more. [All decoders](docs/decoders.md)
- **Map:** see where the decoded stations, aircraft and ships are, and how far away.
- **Keep it:** record the sound as a .wav file, or press **S** to copy the waterfall
  as a picture.
- **Report:** send the stations you hear to [PSK Reporter](https://pskreporter.info).
- **Stay in control:** log in as admin to change the receiver, see who is connected,
  and kick or ban.

## Receivers

| Receiver | Setting |
|---|---|
| RTL-SDR (made with the RTL-SDR Blog V4) | `SDR_SOURCE=rtl` |
| RSP1 and MSi.SDR clones | `SDR_SOURCE=rsp1` |
| None, just to try it | `SDR_SOURCE=sim` |

There is one receiver for everybody. It hears a band about 2.4 MHz wide, and
listeners tune inside that. Who may move it is up to you.

## Start it on Linux with Docker

```bash
git clone https://github.com/ItzG3ermoX/GermSDR.git
cd GermSDR
cp .env.example .env
nano .env                         # set a password and your receiver
sudo docker compose up -d --build
```

Then open `http://your-server:8073`. The first build takes a while, because it also
builds the decoders.

- **No signal?** Linux often takes the receiver for a TV stick. The
  [server guide](docs/running-a-server.md#docker-on-debian) shows how to stop that.
- **No sound?** Browsers play it only over HTTPS or on the same computer. Put a
  reverse proxy or a tunnel in front.

**Update:** `git pull && sudo docker compose up -d --build`

## Start it on Windows

Follow [README-WINDOWS.md](README-WINDOWS.md) once, then start `start.bat`. Only the
built-in decoders work there: RDS, Morse, RTTY, SSTV and weather fax.

## Keys

| Key | |
|---|---|
| Arrows | tune |
| + and − | zoom |
| Space | start or stop the sound |
| S | copy the waterfall as a picture |

## Recordings

The red button next to **Listen** records what you hear, up to two hours. Press it
again and your browser downloads the file, about 6 MB per minute. Nothing is stored
on the server.

## More

- [Running a server](docs/running-a-server.md): settings, HTTPS, admin, bans, RSP1
- [Decoders](docs/decoders.md): what each one needs, digital voice
- [Development](docs/development.md): layout, tests, Rust parts, protocol

## Good to know

What you may listen to, and share with others, depends on your country. Check that
before you open your receiver to the public.

City names come from [GeoNames](https://www.geonames.org) (CC BY 4.0), map pictures
from [OpenStreetMap](https://www.openstreetmap.org/copyright).

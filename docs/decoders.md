# Decoders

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
keeps the last stations after a decoder stops. An FT8 place is the middle of a
locator square, so up to about 100 km off. Map pictures come straight from openstreetmap.org to the visitor's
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

## Digital voice

DMR voice is optional and off. It needs `mbelib`, whose authors warn that programs
made from it may be covered by patents. Check whether you may use it, and what you
may listen to, where you live. To switch it on, put `GERMSDR_DIGITAL_VOICE=1` in
`.env` and run `docker compose up -d --build`. Without Docker, install
`libpulse-dev` and run `sudo DECODERS="mbelib dsd" tools/build-decoders.sh /opt/decoders`.

Tune to the channel, start **DMR voice** and press **Listen**. While it runs you
hear only decoded speech. If both time slots talk, you hear the one that began
first. Encrypted calls stay silent. D-STAR, YSF, NXDN, P25 and TETRA are not
included.

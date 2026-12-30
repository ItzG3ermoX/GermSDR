"""Decoders: what can be read out of the received band, and who does it."""
from __future__ import annotations

from .base import Decoder, Emit, Preset, Spec
from .keyed import Morse, Teletype
from .manager import DecoderManager, Subscription, TooManyDecoders
from .pictures import Fax, Sstv
from .programs import Acars, Adsb, Ais, Ft8, Hfdl, Ism, Multimon, Packet, Vdl2, Wspr
from .rds import Rds
from .voice import Dmr

ACARS_CENTER = 131_650_000
ACARS_CHANNELS = (131.450, 131.475, 131.525, 131.550, 131.725, 131.825, 131.850)
VDL2_CENTER = 136_825_000
VDL2_CHANNELS = (136_650_000, 136_675_000, 136_725_000, 136_775_000, 136_825_000, 136_875_000, 136_975_000)

FT8_BANDS = (
    ("80 m", 3_573_000), ("40 m", 7_074_000), ("30 m", 10_136_000), ("20 m", 14_074_000),
    ("17 m", 18_100_000), ("15 m", 21_074_000), ("10 m", 28_074_000), ("2 m", 144_174_000),
)
FT4_BANDS = (("80 m", 3_575_000), ("40 m", 7_047_500), ("20 m", 14_080_000), ("15 m", 21_140_000), ("10 m", 28_180_000))

WSPR_BANDS = (
    ("160 m", 1_836_600), ("80 m", 3_568_600), ("40 m", 7_038_600), ("30 m", 10_138_700), ("20 m", 14_095_600),
    ("17 m", 18_104_600), ("15 m", 21_094_600), ("10 m", 28_124_600), ("2 m", 144_489_000),
)


def _multimon(*demodulators: str):
    return lambda emit, mode: Multimon(emit, demodulators, ("-e",))


SPECS: dict[str, Spec] = {
    spec.key: spec
    for spec in (
        Spec("rds", "RDS", "Broadcast", "Tune to an FM station to see its name and text.",
             lambda emit, mode: Rds(emit), "rds"),
        Spec("cw", "Morse (CW)", "Amateur radio", "Tune to a Morse signal in CW mode.",
             lambda emit, mode: Morse(emit, mode), "text",
             (Preset("40 m", 7_020_000, "cw"), Preset("20 m", 14_030_000, "cw"))),
        Spec("ft8", "FT8", "Amateur radio", "Messages appear every 15 seconds.",
             lambda emit, mode: Ft8(emit), "log",
             tuple(Preset(name, hz, "usb") for name, hz in FT8_BANDS), has_places=True, program="decode_ft8"),
        Spec("ft4", "FT4", "Amateur radio", "Messages appear every 7.5 seconds.",
             lambda emit, mode: Ft8(emit, "FT4"), "log",
             tuple(Preset(name, hz, "usb") for name, hz in FT4_BANDS), has_places=True, program="decode_ft8"),
        Spec("wspr", "WSPR", "Amateur radio", "Weak beacons. Results appear every 2 minutes, at even minutes.",
             lambda emit, mode: Wspr(emit), "log",
             tuple(Preset(name, hz, "usb") for name, hz in WSPR_BANDS), has_places=True, program="wsprd"),
        Spec("rtty", "RTTY 45", "Amateur radio", "Tune so that both tones are inside the marked channel.",
             lambda emit, mode: Teletype(emit, mode, 45.45, 170), "text",
             (Preset("80 m", 3_580_000, "lsb"), Preset("40 m", 7_042_000, "lsb"), Preset("20 m", 14_082_000, "lsb"))),
        Spec("sstv", "SSTV pictures", "Amateur radio", "Draws a picture when one starts. Tune before it begins.",
             lambda emit, mode: Sstv(emit, mode), "image",
             (Preset("80 m", 3_735_000, "lsb"), Preset("40 m", 7_165_000, "lsb"),
              Preset("20 m", 14_230_000, "usb"), Preset("Space station", 145_800_000, "nfm"))),
        Spec("packet", "APRS / packet", "Amateur radio", "Positions and messages from radio amateurs.",
             lambda emit, mode: Packet(emit), "log",
             (Preset("Europe", 144_800_000, "nfm"), Preset("Space station", 145_825_000, "nfm")),
             has_places=True, program="multimon-ng"),
        Spec("fax", "Weather fax", "Weather", "Weather charts on shortwave. A new chart lines up by itself.",
             lambda emit, mode: Fax(emit, mode), "image",
             (Preset("Hamburg 3855", 3_853_100, "usb"), Preset("Hamburg 7880", 7_878_100, "usb"),
              Preset("Hamburg 13882.5", 13_880_600, "usb"), Preset("Northwood 4610", 4_608_100, "usb"),
              Preset("Northwood 8040", 8_038_100, "usb"))),
        Spec("wxrtty", "Weather RTTY 50", "Weather", "Weather reports as text from Hamburg.",
             lambda emit, mode: Teletype(emit, mode, 50.0, 450), "text",
             (Preset("Hamburg 4583", 4_581_500, "usb"), Preset("Hamburg 7646", 7_644_500, "usb"),
              Preset("Hamburg 10100.8", 10_099_300, "usb"))),
        Spec("adsb", "Aircraft (ADS-B)", "Aircraft", "Aircraft with position, height and speed.",
             lambda emit, mode: Adsb(emit), "table", (Preset("1090 MHz", 1_090_000_000, "am"),),
             fixed_hz=1_090_000_000, span_hz=1_800_000, has_places=True, program="dump1090"),
        Spec("acars", "ACARS", "Aircraft", "Text messages between aircraft and the ground.",
             lambda emit, mode: Acars(emit, ACARS_CENTER, ACARS_CHANNELS), "log",
             (Preset("131.525 MHz", 131_525_000, "am"),),
             fixed_hz=ACARS_CENTER, span_hz=420_000, program="acarsdec"),
        Spec("vdl2", "VDL2", "Aircraft", "ACARS over the faster digital link.",
             lambda emit, mode: Vdl2(emit, VDL2_CENTER, VDL2_CHANNELS), "log",
             (Preset("136.975 MHz", 136_975_000, "am"),),
             fixed_hz=VDL2_CENTER, span_hz=380_000, program="dumpvdl2"),
        Spec("hfdl", "HFDL", "Aircraft", "Aircraft far away, over shortwave.",
             lambda emit, mode: Hfdl(emit), "log",
             tuple(Preset(f"{khz} kHz", khz * 1_000, "usb") for khz in (5_720, 6_712, 8_942, 10_081, 11_384, 13_276, 17_919)),
             has_places=True, program="dumphfdl"),
        Spec("ais", "Ships (AIS)", "Ships", "Ships near the sea or on large rivers.",
             lambda emit, mode: Ais(emit), "table", (Preset("162 MHz", 162_000_000, "nfm"),),
             fixed_hz=162_000_000, span_hz=90_000, has_places=True, program="AIS-catcher"),
        Spec("ism", "Sensors 433 / 868", "Home and signals", "Weather sensors, remotes and meters nearby.",
             lambda emit, mode: Ism(emit), "log",
             (Preset("433.92 MHz", 433_920_000, "nfm"), Preset("868.3 MHz", 868_300_000, "nfm")),
             program="rtl_433"),
        Spec("dtmf", "DTMF tones", "Home and signals", "Telephone keypad tones on an FM channel.",
             _multimon("DTMF"), "log", program="multimon-ng"),
        *(Spec(name.lower(), f"{name} call tones", "Home and signals", "Five-tone selective calls on an FM channel.",
               _multimon(name), "log", program="multimon-ng") for name in ("ZVEI1", "ZVEI2", "EEA", "CCIR")),
        Spec("dmr", "DMR voice", "Digital voice", "Tune to a DMR channel and press Listen. Encrypted calls stay silent.",
             lambda emit, mode: Dmr(emit), "voice", program="dsd-fme",
             install="Digital voice is optional: set GERMSDR_DIGITAL_VOICE=1 on the server and build again. See the README."),
        Spec("pocsag", "POCSAG pagers", "Pagers", "Tune to a pager channel in NFM.",
             _multimon("POCSAG512", "POCSAG1200", "POCSAG2400"), "log",
             program="multimon-ng", admin_only=True),
        Spec("flex", "FLEX pagers", "Pagers", "Tune to a pager channel in NFM.",
             _multimon("FLEX"), "log", program="multimon-ng", admin_only=True),
    )
}
# Only these work differently in upper sideband, lower sideband and FM.
USES_MODE = {"cw", "rtty", "wxrtty", "sstv", "fax"}


def decoder_mode(kind: str, mode: str) -> str:
    if kind not in USES_MODE:
        return ""
    return mode if mode in ("usb", "lsb") else ("cw" if kind in ("cw", "rtty", "wxrtty") else "fm")


__all__ = [
    "SPECS", "Decoder", "DecoderManager", "Emit", "Preset", "Spec", "Subscription", "TooManyDecoders", "decoder_mode",
]

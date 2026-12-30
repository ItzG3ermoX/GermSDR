"""Decoders that are programs of their own; tools/build-decoders.sh builds them."""
from __future__ import annotations

import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

from .adsb import AircraftTable
from .base import Decoder, Emit, ProgramDecoder, TextLog, find_program, load_json, program_environment
from . import places
from .channel import FmDemodulator, RealResampler, to_int16


class Multimon(ProgramDecoder):
    """Tones and data in FM audio: pagers, DTMF, selective calls, packet radio."""

    program = "multimon-ng"
    rate = 48_000
    width = 16_000

    def __init__(self, emit: Emit, demodulators: tuple[str, ...], options: tuple[str, ...] = ()):
        super().__init__(emit)
        selected = [word for name in demodulators for word in ("-a", name)]
        self.arguments = ("-q", "-t", "raw", *options, *selected, "-")
        self._fm = FmDemodulator(self.rate)
        self._resampler = RealResampler(self.rate, 22_050)
        self._log = TextLog(emit)

    def encode(self, iq: np.ndarray) -> bytes:
        # 8 kHz deviation is full scale; most services use 2.5 to 5 kHz.
        return to_int16(self._resampler.process(self._fm.process(iq)) / 8_000)

    def line(self, text: str) -> None:
        text = text.strip()
        if text:
            self._log.add(text)

    def snapshot(self) -> list[dict[str, object]]:
        return self._log.events()


class Packet(Multimon):
    """APRS and other packet radio, in the usual SENDER>TARGET:text form."""

    def __init__(self, emit: Emit):
        super().__init__(emit, (), ("-A",))

    def line(self, text: str) -> None:
        text = text.strip().removeprefix("APRS: ")
        if text:
            self._log.add(text, places.from_aprs(text))


class Ism(ProgramDecoder):
    """Sensors, weather stations and remote controls at 433 and 868 MHz."""

    program = "rtl_433"
    rate = 250_000
    arguments = ("-r", "cs16:-", "-s", "250000", "-F", "json", "-M", "level", "-M", "noprotocol")

    def __init__(self, emit: Emit):
        super().__init__(emit)
        self._log = TextLog(emit)
        self._last = ("", 0.0)

    def encode(self, iq: np.ndarray) -> bytes:
        return to_int16(iq)

    def line(self, text: str) -> None:
        data = load_json(text)
        model = str(data.pop("model", "unknown"))
        for name in ("time", "mod", "freq", "freq1", "freq2", "rssi", "noise", "mic"):
            data.pop(name, None)
        snr = data.pop("snr", None)
        message = model + ": " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in data.items())
        now = time.monotonic()
        if message == self._last[0] and now - self._last[1] < 2.0:
            return  # sensors send everything several times
        self._last = (message, now)
        self._log.add(message, **({"snr": snr} if snr is not None else {}))

    def snapshot(self) -> list[dict[str, object]]:
        return self._log.events()


class Adsb(ProgramDecoder):
    program = "dump1090"
    rate = 2_400_000  # no channel filter: it would blur the half-microsecond pulses
    arguments = ("--ifile", "-", "--iformat", "SC16", "--raw", "--fix")

    def __init__(self, emit: Emit):
        super().__init__(emit)
        self._table = AircraftTable(emit)

    def encode(self, iq: np.ndarray) -> bytes:
        return to_int16(iq)

    def line(self, text: str) -> None:
        if text.startswith("*") and text.endswith(";"):
            self._table.message(bytes.fromhex(text[1:-1]))

    def snapshot(self) -> list[dict[str, object]]:
        return self._table.events()


SHIP_FIELDS = {
    "shipname": "name", "callsign": "callsign", "lat": "lat", "lon": "lon", "speed": "speed",
    "course": "course", "destination": "destination", "shiptype_text": "kind", "status_text": "status",
}
# Ships send these values for "not available".
UNKNOWN = {"lat": 91, "lon": 181, "speed": 102.3, "course": 360}


class Ais(ProgramDecoder):
    program = "AIS-catcher"
    rate = 240_000
    width = 100_000
    arguments = ("-r", "CS16", ".", "-s", "240000", "-o", "5")

    def __init__(self, emit: Emit):
        super().__init__(emit)
        self._ships: dict[int, dict[str, object]] = {}

    def encode(self, iq: np.ndarray) -> bytes:
        return to_int16(iq)

    def line(self, text: str) -> None:
        if not text.startswith("{"):
            return
        data = load_json(text)
        number = int(data["mmsi"])
        ship = self._ships.pop(number, {"id": str(number)})
        for source, name in SHIP_FIELDS.items():
            value = data.get(source)
            if value in (None, "") or (source in UNKNOWN and abs(value) >= UNKNOWN[source]):
                continue
            ship[name] = value.split(" - ")[0].strip() if isinstance(value, str) else value
        ship["seen"] = int(time.time())
        self._ships[number] = ship
        if len(self._ships) > 500:
            del self._ships[next(iter(self._ships))]
        self.emit({"type": "row", "row": dict(ship)})

    def snapshot(self) -> list[dict[str, object]]:
        limit = time.time() - 900
        return [{"type": "row", "row": dict(s)} for s in list(self._ships.values()) if s["seen"] > limit]


def find_acars(value: object) -> dict | None:
    """The ACARS part of a VDL2 or HFDL message, wherever it is nested."""
    if isinstance(value, dict):
        if isinstance(value.get("acars"), dict):
            return value["acars"]
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            found = find_acars(item)
            if found is not None:
                return found
    return None


def acars_text(message: dict) -> str:
    registration = str(message.get("tail") or message.get("reg") or "").strip(" .")
    parts = [registration or "ground", str(message.get("flight") or "").strip()]
    label = str(message.get("label") or "").strip()
    text = str(message.get("text") or message.get("msg_text") or "").strip()
    head = " ".join(part for part in parts if part)
    return f"{head} [{label}]" + (f" {text}" if text else "")


class Acars(ProgramDecoder):
    program = "acarsdec"
    rate = 600_000

    def __init__(self, emit: Emit, center_hz: int, channels: tuple[float, ...]):
        super().__init__(emit)
        self.arguments = (
            "--output", "json:file:path=-", "-c", f"{center_hz / 1e6:.3f}",
            "--iqfile", f"file=/dev/stdin,sr={self.rate},format=S16",
            *(f"{mhz:.3f}" for mhz in channels),
        )
        self._log = TextLog(emit)

    def encode(self, iq: np.ndarray) -> bytes:
        return to_int16(iq)

    def line(self, text: str) -> None:
        data = load_json(text)
        if data.get("text") or data.get("flight") or data.get("tail"):
            self._log.add(acars_text(data), mhz=data.get("freq"))

    def snapshot(self) -> list[dict[str, object]]:
        return self._log.events()


class AircraftData(ProgramDecoder):
    """VDL2 and HFDL: ACARS over newer links, with their own frames around it."""

    def __init__(self, emit: Emit):
        super().__init__(emit)
        self._log = TextLog(emit)

    def encode(self, iq: np.ndarray) -> bytes:
        return to_int16(iq)

    def line(self, text: str) -> None:
        data = load_json(text)
        message = data.get("vdl2") or data.get("hfdl") or data
        mhz = message.get("freq", 0) / 1e6
        where = places.from_hfdl(message)
        acars = find_acars(message)
        if acars is not None:
            self._log.add(acars_text(acars), where, mhz=mhz)
            return
        frame = message.get("avlc") or message.get("lpdu") or message.get("spdu") or {}
        source = frame.get("src") or {}
        target = frame.get("dst") or {}
        kind = frame.get("type")
        kind = kind.get("name", "") if isinstance(kind, dict) else frame.get("cmd") or "ground station"
        ends = [str(end.get("addr") or end.get("name") or end.get("id") or "") for end in (source, target)]
        if where is not None:
            kind = f"{where['id']} at {where['lat']:.2f}, {where['lon']:.2f}"
        self._log.add(f"{' to '.join(end for end in ends if end)} {kind}".strip(), where, mhz=mhz)

    def snapshot(self) -> list[dict[str, object]]:
        return self._log.events()


class Vdl2(AircraftData):
    program = "dumpvdl2"
    rate = 1_050_000

    def __init__(self, emit: Emit, center_hz: int, channels: tuple[int, ...]):
        super().__init__(emit)
        self.arguments = (
            "--iq-file", "-", "--sample-format", "S16_LE", "--oversample", "10",
            "--centerfreq", str(center_hz), "--output", "decoded:json:file:path=-",
            *(str(hz) for hz in channels),
        )


class Hfdl(AircraftData):
    program = "dumphfdl"
    rate = 12_000

    arguments = (
        "--iq-file", "-", "--sample-rate", "12000", "--sample-format", "CS16",
        "--read-buffer-size", "9600", "--centerfreq", "0",
        "--output", "decoded:json:file:path=-", "0",
    )

    def __init__(self, emit: Emit, hz: int = 0):
        super().__init__(emit)


class Ft8(Decoder):
    """Everyone sends in the same time slots, so cut the audio at the clock."""

    rate = 12_000

    def __init__(self, emit: Emit, name: str = "FT8", clock=time.time):
        super().__init__(emit)
        self._fast = name == "FT4"
        self._slot = 7.5 if self._fast else 15.0
        self._clock = clock
        self._parts: list[np.ndarray] = []
        self._have = 0
        self._current: int | None = None
        self._log = TextLog(emit, 200)
        self._child: subprocess.Popen[bytes] | None = None
        self._closed = False

    def reset(self) -> None:
        self._parts, self._have, self._current = [], 0, None

    def process(self, iq: np.ndarray) -> None:
        # The dial frequency is the bottom edge: upper sideband is the positive half.
        slot = int(self._clock() // self._slot)
        if self._current is None:
            self._current = slot
        elif slot != self._current:
            if self._have > 0.8 * self._slot * self.rate:
                self._decode(np.concatenate(self._parts), self._current)
            self._parts, self._have, self._current = [], 0, slot
        self._parts.append(iq)
        self._have += iq.size

    def _decode(self, iq: np.ndarray, slot: int) -> None:
        spectrum = np.fft.fft(iq)
        frequency = np.fft.fftfreq(iq.size, 1 / self.rate)
        spectrum[(frequency < 100) | (frequency > 3_100)] = 0
        audio = np.fft.ifft(spectrum).real[: int(self._slot * self.rate)]
        audio *= 0.5 / max(1e-12, float(np.abs(audio).max()))
        path = find_program("decode_ft8")
        if path is None or self._closed:
            return
        with tempfile.TemporaryDirectory(prefix="germsdr-") as folder:
            name = Path(folder) / "slot.wav"
            with wave.open(str(name), "wb") as file:
                file.setnchannels(1)
                file.setsampwidth(2)
                file.setframerate(self.rate)
                file.writeframes(to_int16(audio))
            self._child = subprocess.Popen(
                [path, *(["-ft4"] if self._fast else []), str(name)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=program_environment(),
            )
            try:
                output, _ = self._child.communicate(timeout=self._slot)
            except subprocess.TimeoutExpired:
                self._child.kill()
                output, _ = self._child.communicate()
        for text in output.decode("utf-8", errors="replace").splitlines():
            match = re.match(r"\d{6} +([+-][\d.]+) +([+-][\d.]+) +(\d+) ~ +(.+)", text)
            if match and "Error [" not in text:
                words = match[4].strip()
                self._log.add(words, places.from_ft8(words), audio_hz=int(match[3]), slot=int(slot * self._slot))

    def snapshot(self) -> list[dict[str, object]]:
        return self._log.events()

    def abort(self) -> None:
        self._closed = True
        if self._child is not None and self._child.poll() is None:
            self._child.kill()

"""Pictures sent as tones: SSTV from radio amateurs and weather fax."""
from __future__ import annotations

import base64
import time
from dataclasses import dataclass

import numpy as np
from scipy.signal import firwin, lfilter

from .base import Decoder, Emit
from .channel import FmDemodulator

RATE = 12_000
MS = RATE / 1_000


class ToneTracker:
    """Frequency of the audio tone, for upper or lower sideband or FM."""

    def __init__(self, mode: str, low: float, high: float):
        self._mode = mode
        self._fm = FmDemodulator(RATE) if mode not in ("usb", "lsb") else None
        self._centre = (low + high) / 2
        n = np.arange(129) - 64
        # Passes only positive frequencies, so real audio works as well.
        self._taps = firwin(129, (high - low) / 2, fs=RATE) * np.exp(2j * np.pi * self._centre / RATE * n)
        self._history = np.zeros(128, dtype=np.complex128)
        self._last = 1 + 0j

    def process(self, iq: np.ndarray) -> np.ndarray:
        if not iq.size:
            return np.empty(0)
        signal = np.conj(iq) if self._mode == "lsb" else iq
        if self._fm is not None:
            signal = self._fm.process(iq)
        signal, self._history = lfilter(self._taps, [1.0], signal, zi=self._history)
        joined = np.concatenate(([self._last], signal))
        self._last = joined[-1]
        turn = np.exp(-2j * np.pi * self._centre / RATE)  # keeps the angle far from its jump
        return np.angle(joined[1:] * np.conj(joined[:-1]) * turn) * RATE / (2 * np.pi) + self._centre


class Picture:
    """Sends rows as they come and keeps them for those who join later."""

    def __init__(self, emit: Emit, name: str, width: int, height: int, colours: int):
        self._emit = emit
        self.width, self.height, self.colours = width, height, colours
        self.rows = np.zeros((0, width, colours), dtype=np.uint8)
        self.start = {
            "type": "image", "id": time.time_ns() // 1_000_000, "name": name,
            "width": width, "height": height, "colours": colours,
        }
        emit(self.start)

    def _event(self, first: int, rows: np.ndarray) -> dict[str, object]:
        data = base64.b64encode(rows.tobytes()).decode("ascii")
        return {"type": "rows", "id": self.start["id"], "first": first, "count": len(rows), "data": data}

    def add(self, rows: np.ndarray) -> None:
        rows = np.clip(np.round(rows), 0, 255).astype(np.uint8).reshape(-1, self.width, self.colours)
        first = len(self.rows)
        self.rows = np.concatenate((self.rows, rows))
        self._emit(self._event(first, rows))

    def events(self) -> list[dict[str, object]]:
        rows = self.rows
        return [self.start, *([self._event(0, rows)] if len(rows) else [])]


@dataclass(frozen=True)
class SstvMode:
    name: str
    width: int
    height: int
    line: float  # ms
    sync: tuple[float, float]  # start and length in the line, ms
    parts: tuple[tuple[str, float, float], ...]  # colour, start, length, ms
    lead: float = 0.0  # ms between the VIS code and the first line
    per_line: int = 1


def _martin(name: str, scan: float) -> SstvMode:
    step = scan + 0.572
    parts = tuple((c, 5.434 + i * step, scan) for i, c in enumerate("GBR"))
    return SstvMode(name, 320, 256, 5.434 + 3 * step, (0, 4.862), parts)


def _scottie(name: str, scan: float) -> SstvMode:
    red = 2 * scan + 13.5
    parts = (("G", 1.5, scan), ("B", scan + 3.0, scan), ("R", red, scan))
    return SstvMode(name, 320, 256, red + scan, (2 * scan + 3.0, 9.0), parts, lead=9.0)


def _pd(name: str, width: int, height: int, scan: float) -> SstvMode:
    parts = tuple((c, 22.08 + i * scan, scan) for i, c in enumerate(("Y", "V", "U", "Y2")))
    return SstvMode(name, width, height, 22.08 + 4 * scan, (0, 20.0), parts, per_line=2)


SSTV_MODES = {
    44: _martin("Martin M1", 146.432), 40: _martin("Martin M2", 73.216),
    60: _scottie("Scottie S1", 138.240), 56: _scottie("Scottie S2", 88.064),
    76: _scottie("Scottie DX", 345.600),
    8: SstvMode("Robot 36", 320, 240, 150.0, (0, 9.0), (("Y", 12.0, 88.0), ("VU", 106.0, 44.0))),
    12: SstvMode("Robot 72", 320, 240, 300.0, (0, 9.0),
                 (("Y", 12.0, 138.0), ("V", 156.0, 69.0), ("U", 231.0, 69.0))),
    93: _pd("PD 50", 320, 256, 91.520), 99: _pd("PD 90", 320, 256, 170.240),
    95: _pd("PD 120", 640, 496, 121.600), 98: _pd("PD 160", 512, 400, 195.584),
    96: _pd("PD 180", 640, 496, 183.040), 97: _pd("PD 240", 640, 496, 244.480),
    94: _pd("PD 290", 800, 616, 228.800),
}


def _colours(y: np.ndarray, v: np.ndarray, u: np.ndarray) -> np.ndarray:
    y, v, u = 1.1644 * (y - 16), v - 128, u - 128
    return np.stack((y + 1.5960 * v, y - 0.8130 * v - 0.3918 * u, y + 2.0172 * u), axis=-1)


class Sstv(Decoder):
    rate = RATE

    def __init__(self, emit: Emit, mode: str = "usb"):
        super().__init__(emit)
        self._mode = mode
        self._picture: Picture | None = None
        self.reset()

    def reset(self) -> None:
        self._tones = ToneTracker(self._mode, 1_000, 2_500)
        self._track = np.empty(0)
        self._format: SstvMode | None = None

    def process(self, iq: np.ndarray) -> None:
        self._track = np.concatenate((self._track, self._tones.process(iq)))
        while self._find_header() if self._format is None else self._line():
            pass

    def _means(self, starts: np.ndarray, length: float) -> np.ndarray:
        first = np.clip(np.asarray(starts, dtype=float), 0, self._track.size - 1).astype(int)
        last = np.clip(first + max(1, int(round(length))), 1, self._track.size)
        return (self._sum[last] - self._sum[first]) / (last - first)

    def _find_header(self) -> bool:
        """Leader 1900 Hz, start bit 1200 Hz, seven bits and parity, stop bit."""
        lead, bit = int(250 * MS), 30 * MS
        whole = lead + int(10 * bit) + 2
        if self._track.size < whole + 1_200:
            return False
        self._sum = np.concatenate(([0.0], np.cumsum(self._track)))
        at = np.arange(lead, self._track.size - int(10 * bit) - 1, int(2 * MS))
        leader = self._means(at - lead, 240 * MS)
        # The leader shows how far off the listener is tuned.
        inner = [self._means(at + (n + 0.2) * bit, 0.6 * bit) - (leader - 1_900) for n in range(10)]
        quality = np.abs(inner[0] - 1_200) + np.abs(inner[9] - 1_200)
        good = (np.abs(leader - 1_900) < 180) & (quality < 130)
        for low, high in ((100, 60), (180, 60)):  # steady over the leader, not only on average
            good &= np.abs(self._means(at - low * MS, high * MS) - leader) < 60
        for n in range(1, 9):
            good &= np.minimum(np.abs(inner[n] - 1_100), np.abs(inner[n] - 1_300)) < 75
        hits = np.flatnonzero(good)
        if hits.size:
            # The middle of all fitting positions is the real one.
            run = hits[hits <= hits[0] + 12]
            if run[-1] == at.size - 1:
                return False
            hit = int(run[len(run) // 2])
            bits = [bool(inner[n][hit] < 1_200) for n in range(1, 9)]
            code = sum(value << n for n, value in enumerate(bits[:7]))
            begin = float(at[hit] + 10 * bit)
            if sum(bits) % 2 == 0 and code in SSTV_MODES:
                self._begin(SSTV_MODES[code], begin, float(leader[hit]) - 1_900)
                return True
            self._track = self._track[int(begin) :]
            return True
        self._track = self._track[-whole:]
        return False

    def _begin(self, form: SstvMode, begin: float, offset: float) -> None:
        self._format, self._offset = form, offset
        self._first = begin + form.lead * MS
        self._period = form.line * MS
        self._line_number = 0
        self._cut = 0  # samples already thrown away
        self._errors: list[tuple[int, float]] = []
        self._chroma = {"U": np.full(form.width, 128.0), "V": np.full(form.width, 128.0)}
        self._waiting: np.ndarray | None = None
        self._picture = Picture(self.emit, form.name, form.width, form.height, 3)

    def _line(self) -> bool:
        form = self._format
        assert form is not None and self._picture is not None
        start = self._first + self._line_number * self._period - self._cut
        if start + self._period + 12 * MS > self._track.size:
            return False
        self._sum = np.concatenate(([0.0], np.cumsum(self._track)))
        start += self._correct(start)
        parts: dict[str, np.ndarray] = {}
        for name, at, length in form.parts:
            step = length * MS / form.width
            starts = start + at * MS + np.arange(form.width) * step
            # Fractional ends: pixels are only a few samples long.
            edge = np.interp(np.append(starts, starts[-1] + step), np.arange(self._sum.size), self._sum)
            tone = np.diff(edge) / step - self._offset
            parts[name] = np.clip((tone - 1_500) / 800 * 255, 0, 255)
        if "G" in parts:
            self._picture.add(np.stack((parts["R"], parts["G"], parts["B"]), axis=-1))
        elif "VU" in parts:  # one colour difference per line, in turn
            name = "U" if self._line_number % 2 else "V"
            self._chroma[name] = parts["VU"]
            if self._waiting is None:
                self._waiting = parts["Y"]
            else:
                rows = [_colours(y, self._chroma["V"], self._chroma["U"]) for y in (self._waiting, parts["Y"])]
                self._picture.add(np.stack(rows))
                self._waiting = None
        else:
            luma = [parts[name] for name in ("Y", "Y2") if name in parts]
            self._picture.add(np.stack([_colours(y, parts["V"], parts["U"]) for y in luma]))
        self._line_number += 1
        keep = int(self._first + self._line_number * self._period - self._cut - 20 * MS)
        if keep > 0:
            self._track = self._track[keep:]
            self._cut += keep
        if self._line_number * form.per_line >= form.height:
            self._format = None
        return True

    def _correct(self, start: float) -> float:
        """The sender's clock differs from ours: follow its line pulses."""
        form = self._format
        assert form is not None
        at, length = form.sync[0] * MS, form.sync[1] * MS
        shifts = np.arange(-int(6 * MS), int(6 * MS) + 1)
        means = self._means(start + at + shifts, length) - self._offset
        best = int(np.argmin(means))
        if means[best] < 1_330 and start + at + shifts[0] >= 0:
            self._errors = [*self._errors[-79:], (self._line_number, float(shifts[best]))]
        if len(self._errors) < 6:
            return 0.0
        lines, errors = np.array(self._errors, dtype=float).T
        keep = np.abs(errors - np.median(errors)) < 1.5 * MS
        if keep.sum() < 6:
            return 0.0
        slope, base = np.polyfit(lines[keep], errors[keep], 1) if len(lines) >= 16 else (0.0, errors[keep].mean())
        shift = slope * self._line_number + base
        self._first += base
        self._period += slope
        self._errors = [(int(n), float(e - base - slope * n)) for n, e in zip(lines, errors)]
        return float(shift)

    def snapshot(self) -> list[dict[str, object]]:
        return self._picture.events() if self._picture else []


class Fax(Decoder):
    """120 lines per minute, 576 lines per width: what weather services send."""

    rate = RATE
    LINE = RATE // 2
    WIDTH = 1_200
    MAX_ROWS = 3_000
    PAUSE = 120

    def __init__(self, emit: Emit, mode: str = "usb"):
        super().__init__(emit)
        self._mode = "lsb" if mode == "lsb" else "usb"
        self._picture: Picture | None = None
        self.reset()

    def reset(self) -> None:
        self._tones = ToneTracker(self._mode, 1_300, 2_500)
        self._track = np.empty(0)
        self._phasing: list[np.ndarray] = []
        self._starting = self._new = False
        self._stopped = 0
        self._pause = 0  # lines to skip after the end of a chart

    def process(self, iq: np.ndarray) -> None:
        self._track = np.concatenate((self._track, self._tones.process(iq)))
        while self._track.size >= self.LINE:
            line, self._track = self._track[: self.LINE], self._track[self.LINE :]
            skip = self._one_line(np.clip((line - 1_500) / 800, 0, 1))
            if skip:
                self._track = np.concatenate((line[-(self.LINE - skip) :], self._track))

    @staticmethod
    def _tone(line: np.ndarray, hz: float) -> float:
        """How much of the line is black and white switching at ``hz``."""
        varying = line - line.mean()
        wave = np.exp(-2j * np.pi * hz / RATE * np.arange(line.size))
        return float(np.abs(np.dot(varying, wave)) / (np.sqrt(np.dot(varying, varying) * line.size) + 1e-9))

    def _one_line(self, line: np.ndarray) -> int:
        """Returns by how many samples the line grid has to move on."""
        if self._tone(line, 300) > 0.45:
            self._starting, self._phasing, self._pause, self._misfits = True, [], 0, 0
            return 0
        if self._tone(line, 450) > 0.45:
            self._stopped += 1
            if self._stopped == 3:
                self._pause = self.PAUSE
            return 0
        if self._starting:
            # Black lines with a short white pulse show where the edge is.
            pulse = 0.02 < line.mean() < 0.2
            if self._phasing:  # a dark first line of the chart is not one of them
                pulse = pulse and float(np.abs(line - self._phasing[0]).mean()) < 0.08
            if pulse and len(self._phasing) < 30:
                self._phasing.append(line)
                return 0
            if not self._phasing and self._misfits < 4:
                self._misfits += 1  # the start tone ended inside this line
                return 0
            self._starting = False
            self._new = True
            if len(self._phasing) >= 5:
                total = np.median(self._phasing, axis=0)
                size = self.LINE // 20
                ring = np.concatenate((total, total[:size]))
                sums = np.convolve(ring, np.ones(size), "valid")[: self.LINE]
                self._stopped = 0
                return int(np.argmax(sums) + size // 2) % self.LINE
        self._stopped = 0
        if self._pause:
            self._pause -= 1
            self._new = True
            return 0
        if self._new or self._picture is None or len(self._picture.rows) >= self.MAX_ROWS:
            self._new = False
            self._picture = Picture(self.emit, "Weather fax", self.WIDTH, 0, 1)
        self._picture.add(line.reshape(self.WIDTH, -1).mean(axis=1) * 255)
        return 0

    def snapshot(self) -> list[dict[str, object]]:
        picture = self._picture
        return picture.events() if picture else []

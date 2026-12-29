"""RDS: station name and text hidden above the audio of an FM station."""
from __future__ import annotations

import numpy as np

from ..dsp import DemodState, _resample_zoom_stateful
from .base import Decoder, Emit
from .channel import FmDemodulator

PER_BIT = 16
BIT_RATE = 1187.5
GENERATOR = 0x5B9
OFFSETS = {"A": 0x0FC, "B": 0x198, "C": 0x168, "C'": 0x350, "D": 0x1B4}

HIGH_CHARACTERS = (
    "áàéèíìóòúùÑÇŞβ¡Ĳ" "âäêëîïôöûüñçşǧıĳ" "ªα©‰Ǧěňőπ€£$←↑→↓" "º¹²³±İńűµ¿÷°¼½¾§"
    "ÁÀÉÈÍÌÓÒÚÙŘČŠŽĐĿ" "ÂÄÊËÎÏÔÖÛÜřčšžđŀ" "ÃÅÆŒŷÝÕØÞŊŔĆŚŹŦð" "ãåæœŵýõøþŋŕćśźŧ "
)
PROGRAMME_TYPES = (
    "", "News", "Current affairs", "Information", "Sport", "Education", "Drama", "Culture",
    "Science", "Varied", "Pop music", "Rock music", "Easy listening", "Light classical",
    "Serious classical", "Other music", "Weather", "Finance", "Children", "Social affairs",
    "Religion", "Phone in", "Travel", "Leisure", "Jazz music", "Country music", "National music",
    "Oldies music", "Folk music", "Documentary", "Alarm test", "Alarm",
)


def syndrome(block: int) -> int:
    for bit in range(25, 9, -1):
        if block >> bit & 1:
            block ^= GENERATOR << (bit - 10)
    return block


def _error_table() -> dict[int, int]:
    """Errors of one bit or two neighbouring bits. Correcting longer ones would
    accept too much noise as text."""
    table = {}
    for pattern in (0b11, 0b1):
        for shift in range(26 - pattern.bit_length() + 1):
            table[syndrome(pattern << shift)] = pattern << shift
    return table


ERRORS = _error_table()


def character(code: int) -> str:
    if code >= 0x80:
        return HIGH_CHARACTERS[code - 0x80]
    return chr(code) if 0x20 <= code < 0x7F else " "


class GroupReader:
    """Bits to blocks to groups of four blocks."""

    def __init__(self, group):
        self._group = group
        self.reset()

    def reset(self) -> None:
        self._register = 0
        self._bits = 0
        self._synced = False
        self._position = 0
        self._hits: list[tuple[int, int]] = []
        self._blocks: list[int | None] = [None] * 4
        self._recent: list[bool] = []

    @property
    def synced(self) -> bool:
        return self._synced

    def push(self, bit: int) -> None:
        self._register = (self._register << 1 | bit) & 0x3FFFFFF
        self._bits += 1
        if not self._synced:
            self._search()
        elif self._bits == 26:
            self._bits = 0
            self._take()

    def _search(self) -> None:
        found = syndrome(self._register)
        for index, name in ((0, "A"), (1, "B"), (2, "C"), (2, "C'"), (3, "D")):
            if found != OFFSETS[name]:
                continue
            # Two more blocks in the right places, or it is a coincidence.
            fitting = [
                hit for hit in self._hits
                if (self._bits - hit[0]) % 26 == 0 and self._bits - hit[0] <= 26 * 8
                and (index - hit[1]) % 4 == (self._bits - hit[0]) // 26 % 4
            ]
            self._hits = [h for h in self._hits if self._bits - h[0] <= 26 * 8] + [(self._bits, index)]
            if len(fitting) >= 2:
                self._synced = True
                self._bits = 0
                self._position = (index + 1) % 4
                self._blocks = [None] * 4
                self._recent = []
            return

    def _take(self) -> None:
        value = None
        names = ("C", "C'") if self._position == 2 else ("ABCD"[self._position],)
        for name in names:
            found = syndrome(self._register) ^ OFFSETS[name]
            if found == 0:
                value = self._register >> 10
                break
            if value is None and found in ERRORS and name != "C'":
                value = (self._register ^ ERRORS[found]) >> 10
        self._recent = [*self._recent[-49:], value is not None]
        self._blocks[self._position] = value
        if self._position == 3:
            self._group(self._blocks)
            self._blocks = [None] * 4
        self._position = (self._position + 1) % 4
        if len(self._recent) >= 25 and sum(self._recent) < 0.25 * len(self._recent):
            self.reset()


class StationInfo:
    """Collects groups into what a radio's display shows."""

    def __init__(self, emit: Emit):
        self._emit = emit
        self.reset()

    def reset(self) -> None:
        self.shown: dict[str, object] = {}
        self._pi: int | None = None
        self._pi_seen = 0
        self._name: list[str | None] = [None] * 4
        self._last_name = ""
        self._text: list[str | None] = [None] * 16
        self._text_flag: int | None = None
        self._alternatives: dict[int, int] = {}  # how often each was sent

    def _show(self, **values: object) -> None:
        news = {k: v for k, v in values.items() if self.shown.get(k) != v}
        if news:
            self.shown.update(news)
            self._emit({"type": "rds", **news})

    def group(self, blocks: list[int | None]) -> None:
        a, b, c, d = blocks
        if a is not None:
            if a == self._pi:
                self._pi_seen += 1
            elif self._pi_seen > 1:
                self._pi_seen -= 2  # one bad block does not change the station
            else:
                self.reset()
                self._pi, self._pi_seen = a, 1
            if self._pi_seen >= 2:
                self._show(pi=f"{a:04X}")
        if b is None or self._pi_seen < 2:
            return
        kind, version_b = b >> 12, b >> 11 & 1
        self._show(programme=PROGRAMME_TYPES[b >> 5 & 31], traffic=bool(b >> 10 & 1))
        if kind == 0:
            if c is not None and not version_b:
                for code in (c >> 8, c & 0xFF):
                    if 1 <= code <= 204:
                        self._alternatives[875 + code] = self._alternatives.get(875 + code, 0) + 1
                sure = sorted(mhz for mhz, times in self._alternatives.items() if times >= 3)
                if sure:
                    self._show(also=[mhz / 10 for mhz in sure])
            if d is not None:
                self._name[b & 3] = character(d >> 8) + character(d & 0xFF)
                if b & 3 == 3 and None not in self._name:
                    name = "".join(self._name)  # type: ignore[arg-type]
                    if name == self._last_name:
                        self._show(name=name.strip())
                    self._last_name = name
                    self._name = [None] * 4
        elif kind == 2:
            flag = b >> 4 & 1
            if flag != self._text_flag:
                self._text_flag, self._text = flag, [None] * 16
            segment = b & 15
            words = (d,) if version_b else (c, d)
            if None in words:
                return
            codes = [code for word in words for code in (word >> 8, word & 0xFF)]
            text = "".join("\r" if code == 0x0D else character(code) for code in codes)
            self._text[segment] = text
            joined = ""
            for part in self._text:
                if part is None:
                    return
                joined += part
                if "\r" in part:
                    break
                if version_b and len(joined) >= 32:
                    break
            self._show(text=joined.split("\r")[0].strip())
        elif kind == 4 and not version_b and c is not None and d is not None:
            day = (b & 3) << 15 | c >> 1
            hour, minute = (c & 1) << 4 | d >> 12, d >> 6 & 63
            if hour < 24 and minute < 60:
                offset = (d & 31) * 30 * (-1 if d >> 5 & 1 else 1)
                local = (hour * 60 + minute + offset) % 1440
                self._show(clock=f"{local // 60:02d}:{local % 60:02d}")


class Rds(Decoder):
    rate = 240_000
    width = 180_000

    def __init__(self, emit: Emit):
        super().__init__(emit)
        self._info = StationInfo(emit)
        self._reader = GroupReader(self._info.group)
        # A bit is a pulse and its opposite, half a bit later. The pulse is the
        # one in the RDS standard (EN 50067, 1.7).
        t = (np.arange(2 * PER_BIT) + 0.5) / PER_BIT - 1.0
        first, second = (np.cos(4 * np.pi * x) / (1 - 64 * x * x) for x in (t + 0.25, t - 0.25))
        self._shape = (first - second) / np.linalg.norm(first - second)
        self.reset()

    def reset(self) -> None:
        self._fm = FmDemodulator(self.rate)
        self._resampler = DemodState()
        self._phase = 0.0
        self._rest = np.empty(0, dtype=np.complex64)
        self._energy = np.zeros(PER_BIT)
        self._square = 0j
        self._carrier = 0.0
        self._last = 0
        self._reader.reset()
        self._pending = np.empty(0, dtype=np.complex64)

    def process(self, iq: np.ndarray) -> None:
        audio = self._fm.process(iq) / 75_000
        step = 2 * np.pi * 57_000 / self.rate
        turn = np.exp(-1j * (self._phase + step * np.arange(audio.size)))
        self._phase = (self._phase + step * audio.size) % (2 * np.pi)
        base = _resample_zoom_stateful((audio * turn).astype(np.complex64), 19, 240, self._resampler)
        joined = np.concatenate((self._rest, base))
        if joined.size < 4 * PER_BIT:
            self._rest = joined
            return
        filtered = np.convolve(joined, self._shape[::-1], "valid")
        self._rest = joined[filtered.size:]
        self._pending = np.concatenate((self._pending, filtered))
        while self._pending.size >= 18 * PER_BIT:
            self._chunk()

    def _chunk(self) -> None:
        """16 bits: short enough to follow the carrier and the bit clock."""
        table = self._pending[: 16 * PER_BIT].reshape(16, PER_BIT)
        self._energy = 0.9 * self._energy + (np.abs(table) ** 2).sum(axis=0)
        # Bits are read from column 0. Move the start of the table so that the
        # strongest column, where the bits are, stays there.
        away = int(np.argmax(self._energy))
        away -= PER_BIT if away > PER_BIT // 2 else 0
        if abs(away) == 1 and self._energy[away] < 1.02 * self._energy[0]:
            away = 0
        symbols = self._pending[max(0, away) : 16 * PER_BIT : PER_BIT]
        self._pending = self._pending[16 * PER_BIT + away :]
        self._energy = np.roll(self._energy, -away)
        self._square = 0.8 * self._square + np.sum(symbols**2)
        # Half the angle is known only up to half a turn: stay near the last.
        angle = float(np.angle(self._square)) / 2
        angle += np.pi * round((self._carrier - angle) / np.pi)
        self._carrier = angle
        for value in (symbols * np.exp(-1j * angle)).real > 0:
            now = int(value)
            self._reader.push(now ^ self._last)
            self._last = now

    def snapshot(self) -> list[dict[str, object]]:
        return [{"type": "rds", **self._info.shown}] if self._info.shown else []

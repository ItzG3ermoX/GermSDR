"""Morse and radio teletype: tones that are switched or shifted."""
from __future__ import annotations

import numpy as np

from .base import Decoder, Emit

# fmt: off
MORSE = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G", "....": "H",
    "..": "I", ".---": "J", "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O", ".--.": "P",
    "--.-": "Q", ".-.": "R", "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X",
    "-.--": "Y", "--..": "Z", "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
    ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9", ".-.-.-": ".", "--..--": ",",
    "..--..": "?", "-..-.": "/", "-...-": "=", ".-.-.": "+", "-....-": "-", ".--.-.": "@", "---...": ":",
    "-.--.": "(", "-.--.-": ")", "...-.-": "<SK>", ".-...": "&", ".----.": "'", ".-..-.": '"',
    "----": "CH", "-.-.-": "<KA>", "........": "<ERR>",
}
LETTERS = "\0E\nA SIU\rDRJNFCKTZLWHYPQOBG\0MXV\0"
FIGURES = "\x003\n- '87\r\x054\a,!:(5+)2£6019?&\0./=\0"
# fmt: on


def search_range(mode: str, cw_hz: float = 300.0, reach: float = 3_000.0) -> tuple[float, float]:
    """Where the tones can be, relative to the tuned frequency."""
    if mode == "usb":
        return 100.0, reach
    if mode == "lsb":
        return -reach, -100.0
    return -cw_hz, cw_hz


class StreamText:
    """Text that arrives letter by letter."""

    def __init__(self, emit: Emit):
        self._emit = emit
        self.last = ""

    def add(self, text: str) -> None:
        if text:
            self.last = (self.last + text)[-2_000:]
            self._emit({"type": "text", "text": text})

    def events(self) -> list[dict[str, object]]:
        return [{"type": "text", "text": self.last}] if self.last else []


class Mixer:
    def __init__(self, rate: int):
        self._rate = rate
        self._phase = 0.0

    def process(self, iq: np.ndarray, hz: float) -> np.ndarray:
        step = 2 * np.pi * hz / self._rate
        out = iq * np.exp(-1j * (self._phase + step * np.arange(iq.size)))
        self._phase = (self._phase + step * iq.size) % (2 * np.pi)
        return out


class Average:
    """Mean over the last ``size`` samples, across blocks."""

    def __init__(self, size: int):
        self.size = max(1, size)
        self._tail = np.zeros(self.size - 1, dtype=np.complex128)

    def process(self, data: np.ndarray) -> np.ndarray:
        joined = np.concatenate((self._tail, data))
        if self.size > 1:
            self._tail = joined[-(self.size - 1) :]
        total = np.concatenate(([0], np.cumsum(joined)))
        return (total[self.size :] - total[: -self.size]) / self.size


class Morse(Decoder):
    rate = 4_000
    width = 3_400
    POINTS = 512

    def __init__(self, emit: Emit, mode: str = "cw"):
        super().__init__(emit)
        self._text = StreamText(emit)
        self._range = search_range(mode, reach=1_500.0)
        self.reset()

    def reset(self) -> None:
        self._buffer = np.empty(0, dtype=np.complex64)
        self._spectrum: np.ndarray | None = None
        self._recent: list[np.ndarray] = []
        self._seen = 0
        self._tone: float | None = None
        self._start_tone()

    def _start_tone(self) -> None:
        self._mixer = Mixer(self.rate)
        self._smooth = [Average(48), Average(32)]  # about 60 Hz wide
        self._high = self._low = 0.0
        self._down = False
        self._length = 0  # of the current mark or space, in samples
        self._marks: list[int] = []
        self._elements: list[tuple[bool, int]] = []  # not yet turned into text
        self._dot: float | None = None
        self._symbol = ""
        self._spaced = True

    def process(self, iq: np.ndarray) -> None:
        self._buffer = np.concatenate((self._buffer, iq))
        size = self.POINTS
        while self._buffer.size >= size:
            part, self._buffer = self._buffer[:size], self._buffer[size:]
            self._seen += 1
            self._recent = [*self._recent[-19:], part]
            before = self._tone
            self._find_tone(part)
            if self._tone is None:
                continue
            # Finding a tone takes a while: read what was sent meanwhile, too.
            for each in [part] if before is not None else self._recent:
                self._follow(each)

    def _find_tone(self, part: np.ndarray) -> None:
        power = np.abs(np.fft.fft(part * np.hanning(part.size))) ** 2
        self._spectrum = power if self._spectrum is None else 0.93 * self._spectrum + 0.07 * power
        hz = np.fft.fftfreq(part.size, 1 / self.rate)
        inside = (hz >= self._range[0]) & (hz <= self._range[1])
        candidates = np.where(inside, self._spectrum, 0)
        best = int(np.argmax(candidates))
        strong = candidates[best] > 8 * np.median(self._spectrum[inside])
        if self._tone is None:
            if strong and self._seen >= 12:
                self._tone = float(hz[best])
                self._start_tone()
            return
        current = int(round(self._tone * part.size / self.rate)) % part.size
        near = max(self._spectrum[(current + d) % part.size] for d in (-1, 0, 1))
        if not strong:
            if near < 5 * np.median(self._spectrum[inside]):
                self._tone = None
        elif candidates[best] > 4 * near:  # another station is much stronger
            self._tone = float(hz[best])
            self._start_tone()

    def _follow(self, part: np.ndarray) -> None:
        assert self._tone is not None
        base = self._mixer.process(part, self._tone)
        for smooth in self._smooth:
            base = smooth.process(base)
        for value in np.abs(base)[::8]:
            level = float(value)
            # The high follows marks quickly and forgets slowly; the low is noise.
            self._high += (level - self._high) * (0.2 if level > self._high else 0.0007)
            self._low += (level - self._low) * (0.05 if level < self._low else 0.0007)
            size = self._high - self._low
            down = level > self._low + size * (0.4 if self._down else 0.6) and self._high > 2.5 * self._low
            if down != self._down:
                self._element(self._down, self._length)
                self._down, self._length = down, 0
            self._length += 1
            if not down and self._dot is not None:
                if self._symbol and self._length > 2.0 * self._dot:
                    self._letter()
                elif not self._spaced and self._length > 5.0 * self._dot:
                    self._spaced = True
                    self._text.add(" ")

    def _element(self, mark: bool, length: int) -> None:
        if mark and length >= 5:
            self._marks = [*self._marks[-29:], length]
            self._estimate_dot()
        if self._dot is None:
            self._elements = [*self._elements[-99:], (mark, length)]
            return
        waiting, self._elements = self._elements, []
        for old_mark, old_length in [*waiting, (mark, length)]:
            self._use(old_mark, old_length)

    def _estimate_dot(self) -> None:
        marks = np.sort(np.array(self._marks, dtype=float))
        # A dash is three dots long. Much shorter ones are clicks and noise.
        marks = marks[marks > 0.2 * np.percentile(marks, 80)]
        if marks.size < 6:
            return
        jumps = marks[1:] / marks[:-1]
        cut = int(np.argmax(jumps))
        if jumps[cut] >= 1.6:
            short, long = marks[: cut + 1].mean(), marks[cut + 1 :].mean()
            if long / short < 5:
                self._dot = (short + long / 3) / 2
        elif self._dot is None and marks.size >= 12:
            self._dot = float(marks.mean())  # only dots, or only dashes: a guess

    def _use(self, mark: bool, length: int) -> None:
        assert self._dot is not None
        if mark:
            if length > 0.35 * self._dot:
                self._symbol += "-" if length > 2.0 * self._dot else "."
                self._spaced = False
        else:
            if self._symbol and length > 2.0 * self._dot:
                self._letter()
            if not self._spaced and length > 5.0 * self._dot:
                self._spaced = True
                self._text.add(" ")

    def _letter(self) -> None:
        symbol, self._symbol = self._symbol, ""
        self._text.add(MORSE.get(symbol, "_"))

    def snapshot(self) -> list[dict[str, object]]:
        return self._text.events()


class AsyncReader:
    """Start bit, five data bits, stop bit."""

    def __init__(self, per_bit: float):
        self._per_bit = per_bit
        self._data: list[bool] = []
        self._letters = LETTERS
        self.good = 0.0

    def push(self, marks: np.ndarray) -> str:
        self._data.extend(marks.tolist())
        data, bit = self._data, self._per_bit
        need = int(7 * bit) + 2
        out = []
        at = 1
        while at + need < len(data):
            if data[at] or not data[at - 1]:
                at += 1
                continue
            middle = [data[at + int((n + 0.5) * bit)] for n in range(7)]
            if middle[0]:  # too short for a start bit
                at += 1
                continue
            self.good = 0.92 * self.good + 0.08 * middle[6]
            if not middle[6]:
                at += int(bit)
                continue
            out.append(self._character(sum(value << n for n, value in enumerate(middle[1:6]))))
            at += int(6.4 * bit)
        del data[: at - 1]
        return "".join(out)

    def _character(self, code: int) -> str:
        if code == 27:
            self._letters = FIGURES
            return ""
        if code == 31:
            self._letters = LETTERS
            return ""
        letter = self._letters[code]
        if letter == " ":
            self._letters = LETTERS  # usual on the air: a lost shift code heals here
        return letter if letter in "\n" or letter.isprintable() else ""


class Teletype(Decoder):
    rate = 12_000
    POINTS = 1_024

    def __init__(self, emit: Emit, mode: str, baud: float, shift: float):
        super().__init__(emit)
        self._text = StreamText(emit)
        self._range = search_range(mode, cw_hz=1_000.0)
        self._baud = baud
        self._shift = shift
        self.reset()

    def reset(self) -> None:
        self._buffer = np.empty(0, dtype=np.complex64)
        self._spectrum: np.ndarray | None = None
        self._low: float | None = None
        self._quality = 0.0
        self._start()

    def _start(self) -> None:
        bit = int(self.rate / self._baud)
        self._mixers = [Mixer(self.rate), Mixer(self.rate)]
        self._filters = [Average(int(0.8 * bit)), Average(int(0.8 * bit))]
        self._levels = [0.0, 0.0]
        self._readers = [AsyncReader(self.rate / 12 / self._baud) for _ in range(2)]
        self._waiting = ["", ""]

    def process(self, iq: np.ndarray) -> None:
        self._buffer = np.concatenate((self._buffer, iq))
        while self._buffer.size >= self.POINTS:
            part, self._buffer = self._buffer[: self.POINTS], self._buffer[self.POINTS :]
            self._find(part)
            if self._low is not None:
                self._follow(part)

    def _find(self, part: np.ndarray) -> None:
        power = np.abs(np.fft.fft(part * np.hanning(part.size))) ** 2
        self._spectrum = power if self._spectrum is None else 0.95 * self._spectrum + 0.05 * power
        order = np.fft.fftshift(self._spectrum)
        order = np.convolve(order, np.ones(3) / 3, "same")
        step = self.rate / part.size
        hz = (np.arange(part.size) - part.size // 2) * step
        distance = int(round(self._shift / step))
        # Both tones must be there, and it must be darker between them.
        between = order[distance // 2 : distance // 2 + part.size - distance]
        pairs = np.minimum(order[: part.size - distance], order[distance:]) / (between + 1e-20)
        level = np.minimum(order[: part.size - distance], order[distance:])
        inside = (hz[: pairs.size] >= self._range[0]) & (hz[: pairs.size] + self._shift <= self._range[1])
        noise = float(np.median(order[np.abs(hz) < 0.4 * self.rate]))
        score = np.where(inside & (pairs > 1.5), level / (noise + 1e-20), 0)
        best = int(np.argmax(score))
        if self._low is not None:
            current = int(np.argmin(np.abs(hz[: score.size] - self._low)))
            now = float(score[max(0, current - 2) : current + 3].max())
            self._quality = now
            if now < 2.5:
                self._low = None
            if score[best] < 4 * max(now, 1.0):
                return
        if score[best] > 6:
            # Between two spectrum lines: use the centre of the energy.
            def centre(index: int) -> float:
                window = order[max(0, index - 2) : index + 3]
                return float(np.sum(window * hz[max(0, index - 2) : index + 3]) / np.sum(window))

            self._low = (centre(best) + centre(best + distance) - self._shift) / 2
            self._start()

    def _follow(self, part: np.ndarray) -> None:
        assert self._low is not None
        tones = []
        for index, hz in enumerate((self._low, self._low + self._shift)):
            level = np.abs(self._filters[index].process(self._mixers[index].process(part, hz)))[::12]
            # Fading often hits one tone: compare each with its own strength.
            top = float(np.percentile(level, 90))
            self._levels[index] += (top - self._levels[index]) * (0.5 if top > self._levels[index] else 0.05)
            tones.append(level / (self._levels[index] + 1e-20))
        upper_is_stronger = tones[1] > tones[0]
        # Which tone means "mark" differs between stations: read both ways and
        # show the one whose stop bits are right.
        for index, marks in enumerate((upper_is_stronger, ~upper_is_stronger)):
            self._waiting[index] = (self._waiting[index] + self._readers[index].push(marks))[-40:]
        best = int(self._readers[1].good > self._readers[0].good)
        if self._readers[best].good > 0.85:
            self._text.add(self._waiting[best])
            self._waiting[best] = ""

    def snapshot(self) -> list[dict[str, object]]:
        return self._text.events()

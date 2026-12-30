"""Transmitters for the decoder tests. Each returns complex baseband."""
from __future__ import annotations

import numpy as np

from backend.decoders import keyed, rds

RNG = np.random.default_rng(1)


def fm(audio_hz: np.ndarray, rate: int) -> np.ndarray:
    """``audio_hz``: how far the carrier is off at each sample."""
    return np.exp(2j * np.pi * np.cumsum(audio_hz) / rate)


def tone_track(parts, rate: int) -> np.ndarray:
    """[(Hz, milliseconds)] to a frequency per sample, without rounding drift."""
    hz, ms = np.array(parts, dtype=float).T
    ends = np.round(np.cumsum(ms) * rate / 1_000).astype(int)
    return np.repeat(hz, np.diff(np.concatenate(([0], ends))))


def on_air(signal: np.ndarray, rate: int, offset: float, noise: float, level: float = 0.2) -> np.ndarray:
    """Move it off centre and add noise (per sample, relative to the signal)."""
    n = np.arange(signal.size)
    hiss = RNG.standard_normal(signal.size) + 1j * RNG.standard_normal(signal.size)
    out = signal * np.exp(2j * np.pi * offset / rate * n) + noise / np.sqrt(2) * hiss
    return (level * out).astype(np.complex64)


# --- RDS --------------------------------------------------------------------


def rds_groups(pi: int, name: str, text: str) -> list[list[int]]:
    name, text = name.ljust(8), (text + "\r").ljust(-(-(len(text) + 1) // 4) * 4)
    code = lambda c: 0x80 + rds.HIGH_CHARACTERS.index(c) if ord(c) > 126 else ord(c)  # noqa: E731
    pair = lambda s: code(s[0]) << 8 | code(s[1])  # noqa: E731
    groups = [[pi, 10 << 5 | i, (95 - 87) * 10 << 8 | 125, pair(name[2 * i : 2 * i + 2])] for i in range(4)]
    for i in range(len(text) // 4):
        groups.append([pi, 2 << 12 | 10 << 5 | i, pair(text[4 * i : 4 * i + 2]), pair(text[4 * i + 2 : 4 * i + 4])])
    return groups


def rds_bits(groups: list[list[int]]) -> list[int]:
    bits = []
    for group in groups:
        for word, name in zip(group, "ABCD"):
            block = word << 10
            block |= rds.syndrome(block) ^ rds.OFFSETS[name]
            bits += [block >> n & 1 for n in range(25, -1, -1)]
    return bits


def rds_station(groups: list[list[int]], repeat: int, rate: int, level: float = 2_500, clock: float = 1.0) -> np.ndarray:
    """An FM station: sound, stereo pilot and RDS. ``clock``: its crystal error."""
    coded, last = [], 0
    for bit in rds_bits(groups) * repeat:
        last ^= bit
        coded.append(1 if last else -1)
    size = int(len(coded) / 1_187.5 * rate)
    t = np.arange(size) / rate * clock
    position = t * 1_187.5
    index = np.minimum(position.astype(int), len(coded) - 1)
    shape = np.array(coded)[index] * np.sin(2 * np.pi * (position % 1))
    audio = 40_000 * np.sin(2 * np.pi * 1_000 * t) + 6_000 * np.sin(2 * np.pi * 19_000 * t)
    return fm(audio + level * 1.4 * shape * np.cos(2 * np.pi * 57_000 * t + 0.7), rate)


# --- keyed tones ------------------------------------------------------------


def morse(text: str, words_per_minute: float, rate: int, jitter: float = 0.0) -> np.ndarray:
    codes = {letter: code for code, letter in keyed.MORSE.items()}
    dot = 1.2 / words_per_minute
    parts = [(0, 7 * dot)]
    for letter in text:
        if letter == " ":
            parts.append((0, 4 * dot))
            continue
        for element in codes[letter]:
            wobble = 1 + jitter * RNG.uniform(-1, 1)
            parts += [(1, (3 if element == "-" else 1) * dot * wobble), (0, dot)]
        parts.append((0, 2 * dot))
    keying = np.concatenate([np.full(int(seconds * rate), float(on)) for on, seconds in [*parts, (0, 1.0)]])
    ramp = np.hanning(int(0.005 * rate))
    return np.convolve(keying, ramp / ramp.sum(), "same").astype(complex)


def teletype(text: str, baud: float, shift: float, rate: int, upside_down: bool = False) -> np.ndarray:
    bits = [1] * 60
    figures = False

    def send(code: int) -> None:
        bits.extend([0, *(code >> n & 1 for n in range(5)), 1])

    for letter in text:
        if letter in " \r\n":
            send(keyed.LETTERS.index(letter))
            figures = figures and letter != " "
            continue
        wanted = letter not in keyed.LETTERS
        if wanted != figures:
            send(27 if wanted else 31)
            figures = wanted
        send((keyed.FIGURES if wanted else keyed.LETTERS).index(letter))
    bits += [1] * 40
    levels = np.array(bits) != upside_down
    return fm(tone_track([(shift / 2 if on else -shift / 2, 1_000 / baud) for on in levels], rate), rate)


# --- pictures ---------------------------------------------------------------


def test_picture(width: int, height: int) -> np.ndarray:
    """Colour bars that lean, and a ramp: shows wrong colours, slant and shift."""
    y, x = np.mgrid[0:height, 0:width]
    colours = np.array([[255, 255, 255], [230, 220, 20], [20, 200, 210], [20, 190, 30],
                        [200, 40, 190], [210, 30, 30], [30, 40, 200], [10, 10, 10]], dtype=float)
    picture = colours[(x * 8 // width + (y * 8 // height) % 2) % 8]
    picture[: height // 8] = (x[: height // 8] * 255 / (width - 1))[..., None]
    return picture


def sstv(form, code: int, picture: np.ndarray, rate: int, clock: float = 1.0) -> np.ndarray:
    bits = [code >> n & 1 for n in range(7)]
    parts = [(1_900, 300), (1_200, 10), (1_900, 300), (1_200, 30)]
    parts += [(1_100 if bit else 1_300, 30) for bit in [*bits, sum(bits) % 2]] + [(1_200, 30)]
    if form.lead:
        parts.append((1_200, form.lead))
    red, green, blue = np.moveaxis(picture, -1, 0)
    planes = {
        "R": red, "G": green, "B": blue,
        "Y": 16 + (65.738 * red + 129.057 * green + 25.064 * blue) / 256,
        "V": 128 + (112.439 * red - 94.154 * green - 18.285 * blue) / 256,
        "U": 128 + (-37.945 * red - 74.494 * green + 112.439 * blue) / 256,
    }
    for line in range(form.height // form.per_line):
        spans = [(form.sync[0], [(1_200, form.sync[1])])]
        for name, at, length in form.parts:
            row = line * form.per_line
            if name == "Y2":
                values = planes["Y"][row + 1]
            elif name == "VU":
                pair = row - row % 2
                values = planes["U" if line % 2 else "V"][pair : pair + 2].mean(axis=0)
            elif form.per_line == 2 and name in "VU":
                values = planes[name][row : row + 2].mean(axis=0)
            else:
                values = planes[name][row]
            spans.append((at, [(1_500 + v * 800 / 255, length / form.width) for v in values]))
        now = 0.0
        for at, tones in sorted(spans, key=lambda span: span[0]):
            if at > now:
                parts.append((1_500, at - now))
            parts += tones
            now = at + sum(ms for _, ms in tones)
        if form.line > now + 1e-9:
            parts.append((1_500, form.line - now))
    parts += [(1_500, 300)]
    return tone_track([(hz, ms * clock) for hz, ms in parts], rate)


def fax(picture: np.ndarray, rate: int, shift: float = 0.2) -> np.ndarray:
    """Grey picture, one row per half second, with start tone, phasing and stop."""
    half = rate // 2
    t = np.arange(5 * rate)
    start = np.where(np.sin(2 * np.pi * 300 / rate * t) > 0, 1.0, 0.0)
    white = np.abs((np.arange(half) / half + 0.5) % 1 - 0.5) < 0.025
    phasing = np.tile(np.where(white, 1.0, 0.0), 30)
    columns = np.arange(half) * picture.shape[1] // half
    image = (picture / 255)[:, columns].ravel()
    stop = np.where(np.sin(2 * np.pi * 450 / rate * t) > 0, 1.0, 0.0)
    early = np.full(int(shift * rate), 0.5)
    return 1_500 + 800 * np.concatenate((early, start, phasing, image, stop, np.zeros(rate)))


# --- data -------------------------------------------------------------------


def shaped(bits, rate: int, baud: float, bt: float = 0.5) -> np.ndarray:
    """Bits as +1/-1, smoothed like a GMSK transmitter does."""
    size = int(len(bits) * rate / baud)
    level = np.where(np.array(bits)[(np.arange(size) * baud / rate).astype(int)], 1.0, -1.0)
    width = 0.1874 / bt * rate / baud
    n = np.arange(-int(4 * width), int(4 * width) + 1)
    kernel = np.exp(-(n**2) / (2 * width**2))
    return np.convolve(level, kernel / kernel.sum(), "same")


def pocsag(address: int, text: str, rate: int) -> np.ndarray:
    def word(value: int) -> int:
        value <<= 11
        rest = value
        for bit in range(31, 10, -1):
            if rest >> bit & 1:
                rest ^= 0x769 << (bit - 10)
        value |= rest & 0x7FE
        return value | bin(value).count("1") % 2

    stream = [ord(c) >> n & 1 for c in text for n in range(7)]
    stream += [0] * (-len(stream) % 20)
    words = [word(address >> 3 << 2 | 3)]
    for i in range(0, len(stream), 20):
        words.append(word(1 << 20 | int("".join(map(str, stream[i : i + 20])), 2)))
    slots = [0x7A89C197] * (2 * (address & 7)) + words
    slots += [0x7A89C197] * (-len(slots) % 16)
    bits = [1, 0] * 288
    for i, value in enumerate(slots):
        if i % 16 == 0:
            bits += [0x7CD215D8 >> n & 1 for n in range(31, -1, -1)]
        bits += [value >> n & 1 for n in range(31, -1, -1)]
    return fm(-4_500 * shaped(bits + [0] * 200, rate, 1_200, bt=2.0), rate)


def _crc_x25(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = crc >> 1 ^ (0x8408 if crc & 1 else 0)
    return crc ^ 0xFFFF


def _hdlc(data: bytes, before: list[int], after: int) -> list[int]:
    data += _crc_x25(data).to_bytes(2, "little")
    flag, bits, ones = [0, 1, 1, 1, 1, 1, 1, 0], [], 0
    for bit in (byte >> n & 1 for byte in data for n in range(8)):
        bits.append(bit)
        ones = ones + 1 if bit else 0
        if ones == 5:
            bits.append(0)
            ones = 0
    level, coded = 0, []
    for bit in [*before, *flag, *bits, *flag * after]:
        level ^= 1 - bit
        coded.append(level)
    return coded


def aprs(source: str, target: str, text: str, rate: int) -> np.ndarray:
    def address(call: str, last: bool) -> bytes:
        return bytes(ord(c) << 1 for c in call.ljust(6)) + bytes([0x60 | last])

    frame = address(target, False) + address(source, True) + b"\x03\xf0" + text.encode()
    bits = _hdlc(frame, [0, 1, 1, 1, 1, 1, 1, 0] * 40, 4)
    tones = tone_track([(1_200 if bit else 2_200, 1_000 / 1_200) for bit in bits], rate)
    return fm(3_000 * np.sin(2 * np.pi * np.cumsum(tones) / rate), rate)


def ais(fields: list[tuple[int, int]], channel_hz: float, rate: int) -> np.ndarray:
    """``fields``: (value, bits). The payload goes out byte by byte, reversed."""
    text = "".join(format(value & ((1 << size) - 1), f"0{size}b") for value, size in fields)
    data = bytes(int(text[i : i + 8], 2) for i in range(0, len(text), 8))
    bits = _hdlc(data, [0, 1] * 12, 1)
    burst = fm(2_400 * shaped(bits, rate, 9_600, bt=0.4), rate)
    gap = np.zeros(int(0.05 * rate), dtype=complex)
    burst = burst * np.exp(2j * np.pi * channel_hz / rate * np.arange(burst.size))
    return np.concatenate((gap, burst, gap))


def mode_s(frames: list[bytes], rate: int) -> np.ndarray:
    """Half-microsecond pulses. Drawn at 12 MHz, then averaged down."""
    fine = 12_000_000
    half = fine // 2_000_000
    out = []
    for frame in frames:
        chips = np.zeros(16)
        chips[[0, 2, 7, 9]] = 1
        bits = np.unpackbits(np.frombuffer(frame, dtype=np.uint8))
        data = np.stack((bits, 1 - bits), axis=1).ravel()
        out += [np.zeros(2_400), np.repeat(np.concatenate((chips, data)), half), np.zeros(2_400)]
    pulses = np.concatenate(out)
    step = fine // rate
    return pulses[: pulses.size // step * step].reshape(-1, step).mean(axis=1).astype(complex)


def mode_s_frame(address: int, content: int) -> bytes:
    value = (17 << 3 | 5) << 80 | address << 56 | content
    rest = value << 24
    for bit in range(111, 23, -1):
        if rest >> bit & 1:
            rest ^= 0x1FFF409 << (bit - 24)
    return (value << 24 | rest).to_bytes(14, "big")


def acars(registration: str, flight: str, label: str, text: str, channel_hz: float, rate: int) -> np.ndarray:
    """2400 baud MSK on an AM carrier: 1200 Hz for a change, 2400 Hz for none."""
    body = f"2{registration.rjust(7, '.')}\x15{label}1\x02M01A{flight}{text}\x03"
    odd = lambda c: c | (0x80 if bin(c).count("1") % 2 == 0 else 0)  # noqa: E731
    data = bytes(odd(ord(c)) for c in body)
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = crc >> 1 ^ (0x8408 if crc & 1 else 0)
    frame = b"\xff" * 16 + bytes(odd(c) for c in b"+*\x16\x16\x01") + data + crc.to_bytes(2, "little") + bytes([odd(0x7F)])
    bits = [byte >> n & 1 for byte in frame for n in range(8)]
    last, tones = 1, []
    for bit in bits:
        tones.append((2_400 if bit == last else 1_200, 1_000 / 2_400))
        last = bit
    sound = np.sin(2 * np.pi * np.cumsum(tone_track(tones, rate)) / rate)
    quiet = np.zeros(int(0.1 * rate))
    carrier = 0.5 * (1 + 0.8 * np.concatenate((quiet, sound, quiet)))
    return carrier * np.exp(2j * np.pi * channel_hz / rate * np.arange(carrier.size))


# --- DMR (ETSI TS 102 361-1), a repeater's signal ----------------------------

# Where the bits of a voice frame go: rows and columns for both bits of a symbol.
_AMBE_W = [0, 1] * 14 + [0, 2] * 4
_AMBE_X = [23, 10, 22, 9, 21, 8, 20, 7, 19, 6, 18, 5, 17, 4, 16, 3, 15, 2, 14, 1, 13, 0, 12, 10, 11, 9, 10, 8, 9, 7, 8, 6, 7, 5, 6, 4]
_AMBE_Y = [0, 2] * 4 + [0, 3] * 2 + [1, 3] * 12
_AMBE_Z = [5, 3, 4, 2, 3, 1, 2, 0, 1, 13, 0, 12, 22, 11, 21, 10, 20, 9, 19, 8, 18, 7, 17, 6, 16, 5, 15, 4, 14, 3, 13, 2, 12, 1, 11, 0]
for _i in (23, 25, 27):  # the switch from row 1 to row 2 comes a little earlier
    _AMBE_W[_i] = 2

_BPTC_ROW = [(0, 1, 2, 3, 5, 7, 8), (1, 2, 3, 4, 6, 8, 9), (2, 3, 4, 5, 7, 9, 10), (0, 1, 2, 4, 6, 7, 10)]
_BPTC_COLUMN = [(0, 1, 3, 5, 6), (0, 1, 2, 4, 6, 7), (0, 1, 2, 3, 5, 7, 8), (0, 2, 4, 5, 8)]
_GOLAY_20_8 = [0x3DA, 0xD99, 0x6CD, 0x367, 0xDC6, 0xA97, 0x93E, 0x8EB]
_QR_16_7 = [0x04F, 0x11E, 0x1B7, 0x1E2, 0x1C9, 0x0E5, 0x073]


def _to_bits(value: int, size: int) -> list[int]:
    return [value >> n & 1 for n in range(size - 1, -1, -1)]


def _parity(bits: list[int], rules) -> list[int]:
    return [sum(bits[i] for i in rule) % 2 for rule in rules]


def _linear(bits: list[int], table: list[int], size: int) -> list[int]:
    check = 0
    for bit, row in zip(bits, table):
        check ^= row if bit else 0
    return bits + _to_bits(check, size)


def _golay23(data: list[int]) -> list[int]:
    value = int("".join(map(str, data)), 2) << 11
    rest = value
    for bit in range(22, 10, -1):
        if rest >> bit & 1:
            rest ^= 0xC75 << (bit - 11)
    return _to_bits(value | rest, 23)


def ambe_frame(data: list[int]) -> list[int]:
    """49 bits of speech data as 72 protected bits."""
    first = _golay23(data[:12])
    rows = [[sum(first) % 2, *first[::-1]], [], data[24:35][::-1], data[35:49][::-1]]
    seed = int("".join(map(str, data[:12])), 2) * 16
    second = []
    for bit in _golay23(data[12:24]):
        seed = (173 * seed + 13_849) % 65_536
        second.append(bit ^ seed >> 15)
    rows[1] = second[::-1]
    return [rows[r[i]][c[i]] for i in range(36) for r, c in ((_AMBE_W, _AMBE_X), (_AMBE_Y, _AMBE_Z))]


def speech(pitch: int, gain: int, colour: int) -> list[int]:
    """Parameters of a steady voiced sound."""
    data = [0] * 49
    data[0:4], data[37:40] = _to_bits(pitch, 7)[:4], _to_bits(pitch, 7)[4:]
    data[8:12], data[36] = _to_bits(gain, 5)[:4], gain & 1
    data[12:18] = _to_bits(colour & 63, 6)
    return data


def _call(target: int, source: int) -> list[int]:
    return _to_bits(0, 24) + _to_bits(target, 24) + _to_bits(source, 24)  # clear group call


def _bptc(data: list[int]) -> list[int]:
    data = [0, 0, 0, *data]
    rows = [data[11 * r : 11 * r + 11] for r in range(9)]
    rows = [row + _parity(row, _BPTC_ROW) for row in rows]
    columns = [list(column) for column in zip(*rows)]
    columns = [column + _parity(column, _BPTC_COLUMN) for column in columns]
    plain = [0] + [bit for row in zip(*columns) for bit in row]
    sent = [0] * 196
    for i, bit in enumerate(plain):
        sent[i * 181 % 196] = bit
    return sent


def _gf_multiply(a: int, b: int) -> int:
    out = 0
    while b:
        out ^= a if b & 1 else 0
        a = a << 1 ^ (0x11D if a & 0x80 else 0)
        b >>= 1
    return out


def _header(target: int, source: int, mask: int) -> list[int]:
    text = "".join(map(str, _call(target, source)))
    data = [int(text[i : i + 8], 2) for i in range(0, 72, 8)]
    check = [0, 0, 0]
    for byte in data:
        factor = byte ^ check[0]
        check = [check[1] ^ _gf_multiply(factor, 14), check[2] ^ _gf_multiply(factor, 56), _gf_multiply(factor, 64)]
    return [bit for byte in [*data, *(c ^ mask for c in check)] for bit in _to_bits(byte, 8)]


def _embedded_call(target: int, source: int) -> list[list[int]]:
    bits = _call(target, source)
    total = sum(int("".join(map(str, bits[i : i + 8])), 2) for i in range(0, 72, 8)) % 31
    rows, at = [], 0
    for r in range(7):
        size = 11 if r < 2 else 10
        row = bits[at : at + size] + ([total >> (6 - r) & 1] if r >= 2 else [])
        at += size
        rows.append(row + _parity(row, [*_BPTC_ROW, (0, 2, 5, 6, 8, 9, 10)]))
    rows.append([sum(column) % 2 for column in zip(*rows)])
    sent = [bit for column in zip(*rows) for bit in column]
    return [sent[i : i + 32] for i in range(0, 128, 32)]


def dmr(frames: list[list[int]], target: int, source: int, rate: int, colour: int = 1) -> np.ndarray:
    """A call in slot 1 of a repeater; slot 2 is idle. 18 voice frames are 0.36 s."""
    data_sync, voice_sync = _to_bits(0xDFF57D75DF5D, 48), _to_bits(0x755FD7DF75F7, 48)

    def data_burst(kind: int, info: list[int]) -> list[int]:
        slot = _linear(_to_bits(colour << 4 | kind, 8), _GOLAY_20_8, 12)
        sent = _bptc(info)
        return sent[:98] + slot[:10] + data_sync + slot[10:] + sent[98:]

    def voice_burst(index: int, three: list[list[int]]) -> list[int]:
        middle = voice_sync
        if index:
            start = (1, 3, 3, 2, 0)[index - 1]
            check = _linear(_to_bits(colour << 3 | start, 7), _QR_16_7, 9)
            piece = [0] * 32 if index == 5 else _embedded_call(target, source)[index - 1]
            middle = check[:8] + piece + check[8:]
        bits = [bit for frame in three for bit in ambe_frame(frame)]
        return bits[:108] + middle + bits[108:]

    fill = RNG.integers(0, 2, 96).tolist()
    first = [data_burst(1, _header(target, source, 0x96))] * 3
    for i in range(0, len(frames) // 18 * 18, 3):
        first.append(voice_burst(i // 3 % 6, frames[i : i + 3]))
    first += [data_burst(2, _header(target, source, 0x99))] * 2
    out = []
    places = (0, 4, 8, 12, 14, 18, 22)
    for number, burst in enumerate(b for one in first for b in (one, data_burst(9, fill))):
        slot = number % 2
        status = [1, slot, 0, 0]
        status += _parity(status, [(0, 1, 2), (1, 2, 3), (0, 1, 3)])
        control = RNG.integers(0, 2, 24)
        control[list(places)] = status
        out += control.tolist() + burst
    pairs = np.array(out).reshape(-1, 2)
    symbols = np.array([1, 3, -1, -3])[pairs[:, 0] * 2 + pairs[:, 1]] * 648.0
    # Root raised cosine, a fifth wider than needed, at 10 samples per symbol.
    each = 10
    t = np.arange(-6 * each, 6 * each + 1) / each + 1e-9
    a = 0.2
    shape = (np.sin(np.pi * t * (1 - a)) + 4 * a * t * np.cos(np.pi * t * (1 + a))) / (np.pi * t * (1 - (4 * a * t) ** 2))
    train = np.zeros(symbols.size * each)
    train[::each] = symbols
    track = np.convolve(train, shape, "same")
    assert rate % 48_000 == 0
    return fm(np.repeat(track, rate // 48_000), rate)


# --- WSPR -------------------------------------------------------------------


def wspr(call: str, grid: str, dbm: int, rate: int, hz: float) -> np.ndarray:
    """The 162 tones of a beacon, 1 s into a slot of two minutes."""
    letters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ "
    c = [letters.index(x) for x in (call if call[2].isdigit() else " " + call).ljust(6)]
    n = c[0]
    n = n * 36 + c[1]
    n = n * 10 + c[2]
    for x in c[3:]:
        n = n * 27 + x - 10
    a, b, d, e = ord(grid[0]) - 65, ord(grid[1]) - 65, int(grid[2]), int(grid[3])
    m = ((179 - 10 * a - d) * 180 + 10 * b + e) * 128 + dbm + 64
    bits = [int(x) for x in f"{n:028b}{m:022b}"] + [0] * 31
    coded, register = [], 0
    for bit in bits:
        register = (register << 1 | bit) & 0xFFFFFFFF
        coded += [bin(register & poly).count("1") & 1 for poly in (0xF2D05351, 0xE4613C47)]
    order = [r for r in (int(f"{i:08b}"[::-1], 2) for i in range(256)) if r < 162]
    data = np.zeros(162, int)
    data[order] = coded
    sync = np.array([int(x) for x in (
        "110000001000111000100101111000000010010100000010110011010001101000011010101010010"
        "010110001101010001000001001001110110011010001110000010100110000000110101100011000")])
    tones = np.repeat(sync + 2 * data, 8192 * rate // 12_000)
    phase = np.cumsum(2 * np.pi * (hz + (tones - 1.5) * 12_000 / 8_192) / rate)
    out = np.zeros(120 * rate, dtype=complex)
    out[rate : rate + phase.size] = np.exp(1j * phase)
    return out

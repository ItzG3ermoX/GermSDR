"""Cuts one channel out of the received band, without gaps between blocks."""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from ..dsp import (
    DemodState,
    _decimate_complex_stateful,
    _filter_complex_stateful,
    _frequency_shift,
    _lowpass,
    _resample_factors,
    _resample_zoom_stateful,
)


def _smooth_decimation(limit: int) -> int:
    """Largest number up to ``limit`` made of small factors (cheap filters)."""
    for candidate in range(max(1, limit), 0, -1):
        rest = candidate
        for prime in (2, 3, 5, 7):
            while rest % prime == 0:
                rest //= prime
        if rest == 1:
            return candidate
    return 1


class Channelizer:
    def __init__(self, sample_rate: int, offset_hz: float, out_rate: int, width_hz: float | None = None):
        self.sample_rate = sample_rate
        self.offset_hz = offset_hz
        self._decimation = _smooth_decimation(int(sample_rate // out_rate))
        middle = Fraction(sample_rate, self._decimation)
        if middle == out_rate:
            self._ratio = (1, 1)
        else:
            self._ratio = _resample_factors(int(round(middle)), out_rate)
        self._taps = None
        if width_hz is not None and width_hz < 0.9 * out_rate:
            self._taps = _lowpass(out_rate, width_hz / 2, taps=255)
        self._state = DemodState()

    def process(self, iq: np.ndarray) -> np.ndarray:
        out = _frequency_shift(iq, self.offset_hz, self.sample_rate, state=self._state)
        out = _decimate_complex_stateful(out, self._decimation, state=self._state)
        up, down = self._ratio
        if up != down:
            out = _resample_zoom_stateful(out, up, down, self._state)
        if self._taps is not None and out.size:
            out = _filter_complex_stateful(self._taps, out, state=self._state)
        return out


class FmDemodulator:
    """Frequency of each sample in Hz."""

    def __init__(self, rate: int):
        self._scale = rate / (2 * np.pi)
        self._last = 1 + 0j

    def process(self, iq: np.ndarray) -> np.ndarray:
        if not iq.size:
            return np.empty(0, dtype=np.float32)
        joined = np.concatenate(([self._last], iq))
        self._last = joined[-1]
        return (np.angle(joined[1:] * np.conj(joined[:-1])) * self._scale).astype(np.float32)


class RealResampler:
    def __init__(self, rate: int, out_rate: int):
        self._ratio = _resample_factors(rate, out_rate)
        self._state = DemodState()

    def process(self, audio: np.ndarray) -> np.ndarray:
        return _resample_zoom_stateful(audio.astype(np.complex64), *self._ratio, self._state).real


def to_int16(samples: np.ndarray, scale: float = 32_767.0) -> bytes:
    """Interleaved I/Q for complex input, plain samples for real input."""
    if np.iscomplexobj(samples):
        samples = samples.astype(np.complex64).view(np.float32)
    return np.clip(samples * scale, -32_767, 32_767).astype("<i2").tobytes()

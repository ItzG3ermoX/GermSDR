from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from .state import RadioConfig


# [uint32 seq][float64 center_freq][float32 sample_rate][uint16 fft_size][uint16 flags]
# Little-endian header, followed by fft_size uint8 bins. Each bin is the dBFS
# value encoded as byte = round((db + 160) / 200 * 255), i.e. the browser
# decodes db = byte / 255 * 200 - 160. Quantisation is ~0.78 dB/bin, far below
# the visual resolution of the colour map, and the payload is 4x smaller than
# float32 (32 KiB vs 128 KiB per 32k-bin row), which cuts WebSocket bandwidth
# and client parsing work per frame. The header layout is unchanged.
HEADER_FMT = "<IdfHH"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
FLAG_PEAK_HOLD = 1 << 0

BIN_MIN_DB = -160.0
BIN_SPAN_DB = 200.0
BIN_SCALE = 255.0 / BIN_SPAN_DB


@dataclass(frozen=True)
class WaterfallHeader:
    seq: int
    center_freq: float
    sample_rate: float
    fft_size: int
    flags: int = 0


def encode_bins(bins: np.ndarray) -> np.ndarray:
    """Quantise dBFS waterfall bins to uint8 (clamped to the encoded range)."""
    db = np.asarray(bins, dtype=np.float32)
    scaled = (db - BIN_MIN_DB) * BIN_SCALE
    return np.rint(np.clip(scaled, 0.0, 255.0)).astype(np.uint8)


def decode_bins(payload: np.ndarray | bytes) -> np.ndarray:
    """Inverse of encode_bins(), returning float32 dBFS values."""
    raw = np.frombuffer(payload, dtype=np.uint8) if isinstance(payload, (bytes, bytearray)) else np.asarray(payload, dtype=np.uint8)
    return (raw.astype(np.float32) * (BIN_SPAN_DB / 255.0) + BIN_MIN_DB).astype(np.float32)


def make_waterfall_frame(seq: int, config: RadioConfig, bins: np.ndarray, flags: int = 0) -> bytes:
    payload = encode_bins(bins)
    header = struct.pack(
        HEADER_FMT,
        seq & 0xFFFFFFFF,
        float(config.center_freq),
        float(config.sample_rate),
        int(payload.size),
        flags,
    )
    return header + payload.tobytes(order="C")


def parse_waterfall_header(frame: bytes) -> WaterfallHeader:
    seq, center_freq, sample_rate, fft_size, flags = struct.unpack(
        HEADER_FMT, frame[:HEADER_SIZE]
    )
    return WaterfallHeader(seq, center_freq, sample_rate, fft_size, flags)

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from .auth import MIN_PASSWORD_LENGTH
from .state import validate_ppm


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return int(value.replace("_", ""))
    except (ValueError, TypeError):
        warnings.warn(f"Invalid {name}={value!r}, falling back to default {default}")
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        warnings.warn(f"Invalid {name}={value!r}, falling back to default {default}")
        return default


@dataclass(frozen=True)
class Settings:
    sample_rate: int = 2_400_000
    center_freq: int = 100_800_000
    # 30 dB manual is a clean default for the RTL-SDR Blog V4: auto gain on
    # strong FM stations can drive the 8-bit ADC into clipping/grainy audio.
    gain: str = "30"
    ppm: float = 0.0
    fft_size: int = 32_768
    block_size: int = 65_536
    ring_slots: int = 16
    waterfall_fps: float = 25.0
    audio_rate: int = 48_000
    source: str = "auto"
    # Tuner filter as wide as the captured band. Off: 1.5 MHz, which protects the
    # 8-bit ADC from strong stations but weakens the outer edges of the band.
    wide_filter: bool = False
    # Let every listener move the received band. There is one receiver, so it
    # moves for all of them. Gain, PPM, Bias-T etc. stay with the admin.
    public_tuning: bool = False
    # Bans and the receiver's place on the map are kept here.
    data_dir: Path = Path(__file__).resolve().parents[1] / "data"
    # Decoders running at once, for all listeners together. 0 turns them off.
    max_decoders: int = 6
    admin_password: str = field(default="", repr=False)
    host: str = "0.0.0.0"
    port: int = 8080
    frontend_dist: Path = Path(__file__).resolve().parents[1] / "frontend" / "dist"

    def __post_init__(self) -> None:
        positive_fields = {
            "sample_rate": self.sample_rate,
            "fft_size": self.fft_size,
            "block_size": self.block_size,
            "ring_slots": self.ring_slots,
            "waterfall_fps": self.waterfall_fps,
        }
        for name, value in positive_fields.items():
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero")
        if self.fft_size not in (2_048, 4_096, 8_192, 16_384, 32_768):
            raise ValueError(
                "fft_size must be one of: 2048, 4096, 8192, 16384, 32768"
            )
        if self.block_size % 256:
            raise ValueError("block_size must be a multiple of 256")
        validate_ppm(self.ppm)
        if self.admin_password and len(self.admin_password) < MIN_PASSWORD_LENGTH:
            raise ValueError(
                f"SDR_ADMIN_PASSWORD must have at least {MIN_PASSWORD_LENGTH} characters"
            )
        if self.max_decoders < 0:
            raise ValueError("max_decoders must not be negative")
        if self.audio_rate != 48_000:
            raise ValueError("audio_rate must be 48000 Hz")
        if not 1 <= self.port <= 65_535:
            raise ValueError("port must be between 1 and 65535")

    @classmethod
    def from_env(cls) -> "Settings":
        # librtlsdr only accepts whole 512-byte USB packets (256 IQ samples);
        # with any other size it silently delivers different blocks.
        requested = _env_int("SDR_BLOCK", cls.block_size)
        block_size = -(-requested // 256) * 256
        if block_size != requested:
            warnings.warn(f"SDR_BLOCK={requested} rounded up to {block_size}")
        return cls(
            sample_rate=_env_int("SDR_RATE", cls.sample_rate),
            center_freq=_env_int("SDR_FREQ", cls.center_freq),
            gain=os.getenv("SDR_GAIN") or cls.gain,
            ppm=_env_float("SDR_PPM", cls.ppm),
            fft_size=_env_int("SDR_FFT", cls.fft_size),
            block_size=block_size,
            ring_slots=_env_int("SDR_RING_SLOTS", cls.ring_slots),
            waterfall_fps=_env_float("SDR_WATERFALL_FPS", cls.waterfall_fps),
            audio_rate=_env_int("SDR_AUDIO_RATE", cls.audio_rate),
            source=(os.getenv("SDR_SOURCE") or cls.source).lower(),
            wide_filter=os.getenv("SDR_WIDE_FILTER", "").lower() in {"1", "true", "yes", "on"},
            public_tuning=os.getenv("SDR_PUBLIC_TUNING", "").lower() in {"1", "true", "yes", "on"},
            data_dir=Path(os.getenv("SDR_DATA_DIR") or cls.data_dir),
            max_decoders=_env_int("SDR_MAX_DECODERS", cls.max_decoders),
            admin_password=os.getenv("SDR_ADMIN_PASSWORD", ""),
            host=os.getenv("SDR_HOST", cls.host),
            port=_env_int("SDR_PORT", cls.port),
            frontend_dist=Path(os.getenv("SDR_FRONTEND_DIST", str(cls.frontend_dist))),
        )

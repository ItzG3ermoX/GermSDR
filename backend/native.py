"""ctypes bridge to the native Rust DSP kernels (rust_dsp/).

The Rust library is a plain C-ABI cdylib, so it has no dependency on the Python
version or on Python development headers. If the library is missing or fails
to load, ``AVAILABLE`` is False and backend/dsp.py falls back to the pure
Python/SciPy implementation.

Search order:
  1. $SDR_DSP_DLL (explicit path)
  2. backend/ (next to this file)
  3. project root
  4. rust_dsp/target/{release,debug}/
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

AVAILABLE = False
LOAD_ERROR: str | None = None
LOADED_PATH: str | None = None
_LIB: ctypes.CDLL | None = None
_DLL_DIR_HANDLES: list[object] = []

_f32_p = ctypes.POINTER(ctypes.c_float)

# Must match DSP_ABI_VERSION in rust_dsp/src/lib.rs. Bumped whenever the meaning
# of the taps/parameters passed to the library changes, so a stale build is
# rejected (NumPy fallback) instead of silently producing wrong audio.
ABI_VERSION = 4


def _library_names() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("germsdr_dsp.dll",)
    if sys.platform == "darwin":
        return ("libgermsdr_dsp.dylib", "germsdr_dsp.dll")
    return ("libgermsdr_dsp.so", "germsdr_dsp.dll")


def _candidate_paths() -> Iterable[Path]:
    env = os.getenv("SDR_DSP_DLL") or os.getenv("SDR_NATIVE_DSP")
    if env:
        yield Path(env)
    root = Path(__file__).resolve().parents[1]
    dirs = [
        Path(__file__).resolve().parent,
        root,
        root / "rust_dsp" / "target" / "release",
        root / "rust_dsp" / "target" / "debug",
    ]
    for directory in dirs:
        for name in _library_names():
            yield directory / name


def _configure(lib: ctypes.CDLL) -> None:
    try:
        version_fn = lib.germsdr_dsp_abi_version
    except AttributeError:
        raise RuntimeError("outdated build, run rust_dsp/build.ps1 again") from None
    version_fn.argtypes = []
    version_fn.restype = ctypes.c_uint32
    if version_fn() != ABI_VERSION:
        raise RuntimeError("version mismatch, run rust_dsp/build.ps1 again")

    lib.germsdr_spectrum_db.argtypes = [
        _f32_p, ctypes.c_size_t, _f32_p, ctypes.c_size_t,
        ctypes.c_float, ctypes.c_size_t, _f32_p,
    ]
    lib.germsdr_spectrum_db.restype = ctypes.c_int

    lib.germsdr_fir_complex_new.argtypes = [_f32_p, ctypes.c_size_t]
    lib.germsdr_fir_complex_new.restype = ctypes.c_void_p
    lib.germsdr_fir_complex_process.argtypes = [
        ctypes.c_void_p, _f32_p, ctypes.c_size_t, _f32_p,
    ]
    lib.germsdr_fir_complex_process.restype = ctypes.c_int
    lib.germsdr_fir_complex_free.argtypes = [ctypes.c_void_p]
    lib.germsdr_fir_complex_free.restype = None

    lib.germsdr_fir_real_new.argtypes = [_f32_p, ctypes.c_size_t, ctypes.c_float]
    lib.germsdr_fir_real_new.restype = ctypes.c_void_p
    lib.germsdr_fir_real_process.argtypes = [
        ctypes.c_void_p, _f32_p, ctypes.c_size_t, _f32_p,
    ]
    lib.germsdr_fir_real_process.restype = ctypes.c_int
    lib.germsdr_fir_real_free.argtypes = [ctypes.c_void_p]
    lib.germsdr_fir_real_free.restype = None

    lib.germsdr_decim_new.argtypes = []
    lib.germsdr_decim_new.restype = ctypes.c_void_p
    lib.germsdr_decim_add_stage.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, _f32_p, ctypes.c_size_t,
    ]
    lib.germsdr_decim_add_stage.restype = ctypes.c_int
    lib.germsdr_decim_process.argtypes = [
        ctypes.c_void_p, _f32_p, ctypes.c_size_t, _f32_p, ctypes.c_size_t,
    ]
    lib.germsdr_decim_process.restype = ctypes.c_ssize_t
    lib.germsdr_decim_free.argtypes = [ctypes.c_void_p]
    lib.germsdr_decim_free.restype = None

    lib.germsdr_demod_new.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.germsdr_demod_new.restype = ctypes.c_void_p
    lib.germsdr_demod_add_channel_stage.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, _f32_p, ctypes.c_size_t,
    ]
    lib.germsdr_demod_add_channel_stage.restype = ctypes.c_int
    lib.germsdr_demod_set_pre_filter.argtypes = [
        ctypes.c_void_p, _f32_p, ctypes.c_size_t,
    ]
    lib.germsdr_demod_set_pre_filter.restype = ctypes.c_int
    lib.germsdr_demod_set_audio_filter.argtypes = [
        ctypes.c_void_p, _f32_p, ctypes.c_size_t,
    ]
    lib.germsdr_demod_set_audio_filter.restype = ctypes.c_int
    lib.germsdr_demod_set_resampler.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, _f32_p, ctypes.c_size_t,
    ]
    lib.germsdr_demod_set_resampler.restype = ctypes.c_int
    lib.germsdr_demod_set_mute_ramp.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.germsdr_demod_set_mute_ramp.restype = None
    lib.germsdr_demod_process.argtypes = [
        ctypes.c_void_p, _f32_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_double,
        _f32_p, ctypes.c_size_t,
    ]
    lib.germsdr_demod_process.restype = ctypes.c_ssize_t
    lib.germsdr_demod_last_if_power_db.argtypes = [ctypes.c_void_p]
    lib.germsdr_demod_last_if_power_db.restype = ctypes.c_float
    lib.germsdr_demod_squelch_open.argtypes = [ctypes.c_void_p]
    lib.germsdr_demod_squelch_open.restype = ctypes.c_int
    lib.germsdr_demod_free.argtypes = [ctypes.c_void_p]
    lib.germsdr_demod_free.restype = None


def _load() -> None:
    global AVAILABLE, LOAD_ERROR, LOADED_PATH, _LIB
    if os.getenv("SDR_DISABLE_NATIVE"):
        LOAD_ERROR = "disabled by SDR_DISABLE_NATIVE"
        return
    errors: list[str] = []
    for path in _candidate_paths():
        if not path.is_file():
            continue
        try:
            if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(path.parent)))
            lib = ctypes.CDLL(str(path))
            _configure(lib)
            _LIB = lib
            LOADED_PATH = str(path)
            AVAILABLE = True
            LOAD_ERROR = None
            return
        except Exception as exc:
            # Catch missing-symbol errors too (e.g. an older native DLL built
            # before a newly added kernel): fall back to the Python DSP rather
            # than crashing backend import.
            errors.append(f"{path}: {exc}")
    LOAD_ERROR = "; ".join(errors) if errors else "native DSP library not built"
    if errors:
        logging.getLogger(__name__).warning(
            "Native DSP not loaded, using the slower NumPy path: %s", LOAD_ERROR
        )


_load()


def _ptr_f32(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_float):
    return arr.ctypes.data_as(_f32_p)


def spectrum_db(iq: np.ndarray, window: np.ndarray, window_norm: float, nfft: int) -> np.ndarray:
    """Windowed, fftshifted dBFS spectrum of complex64 ``iq`` (length nfft)."""
    assert _LIB is not None
    iq = np.ascontiguousarray(iq, dtype=np.complex64)
    window = np.ascontiguousarray(window, dtype=np.float32)
    out = np.empty(nfft, dtype=np.float32)
    rc = _LIB.germsdr_spectrum_db(
        _ptr_f32(iq), iq.size,
        _ptr_f32(window), window.size,
        float(window_norm), nfft, _ptr_f32(out),
    )
    if rc != 0:
        raise RuntimeError(f"germsdr_spectrum_db failed ({rc})")
    return out


class NativeFirComplex:
    """Stateful complex FIR filter with real taps; history lives in Rust."""

    def __init__(self, taps: np.ndarray):
        assert _LIB is not None
        taps = np.ascontiguousarray(taps, dtype=np.float32)
        self._ptr = _LIB.germsdr_fir_complex_new(_ptr_f32(taps), taps.size)
        if not self._ptr:
            raise RuntimeError("germsdr_fir_complex_new failed")

    def process(self, data: np.ndarray) -> np.ndarray:
        assert _LIB is not None
        data = np.ascontiguousarray(data, dtype=np.complex64)
        out = np.empty(data.size, dtype=np.complex64)
        rc = _LIB.germsdr_fir_complex_process(
            self._ptr, _ptr_f32(data), data.size, _ptr_f32(out)
        )
        if rc != 0:
            raise RuntimeError(f"germsdr_fir_complex_process failed ({rc})")
        return out

    def close(self) -> None:
        if getattr(self, "_ptr", None) and _LIB is not None:
            _LIB.germsdr_fir_complex_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()


class NativeFirReal:
    """Stateful real FIR filter; history lives in Rust."""

    def __init__(self, taps: np.ndarray, init: float = 0.0):
        assert _LIB is not None
        taps = np.ascontiguousarray(taps, dtype=np.float32)
        self._ptr = _LIB.germsdr_fir_real_new(_ptr_f32(taps), taps.size, float(init))
        if not self._ptr:
            raise RuntimeError("germsdr_fir_real_new failed")

    def process(self, data: np.ndarray) -> np.ndarray:
        assert _LIB is not None
        data = np.ascontiguousarray(data, dtype=np.float32)
        out = np.empty(data.size, dtype=np.float32)
        rc = _LIB.germsdr_fir_real_process(
            self._ptr, _ptr_f32(data), data.size, _ptr_f32(out)
        )
        if rc != 0:
            raise RuntimeError(f"germsdr_fir_real_process failed ({rc})")
        return out

    def close(self) -> None:
        if getattr(self, "_ptr", None) and _LIB is not None:
            _LIB.germsdr_fir_real_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()


class NativeDemodChain:
    """Full streaming demodulation chain (mixer, channelizer, WBFM/AM/SSB/CW,
    de-emphasis, resampling, AGC/FM leveller, mute ramp, squelch)."""

    MODE_IDS = {"wbfm": 0, "am": 1, "usb": 2, "lsb": 3, "cw": 4, "nfm": 5}

    def __init__(
        self,
        mode: str,
        sample_rate: int,
        audio_rate: int,
        bandwidth_hz: int,
    ):
        assert _LIB is not None
        mode_id = self.MODE_IDS.get(mode.lower())
        if mode_id is None:
            raise ValueError(f"unsupported mode: {mode}")
        self._ptr = _LIB.germsdr_demod_new(
            mode_id, int(sample_rate), int(audio_rate), int(bandwidth_hz)
        )
        if not self._ptr:
            raise RuntimeError("germsdr_demod_new failed")

    def add_channel_stage(self, step: int, taps: np.ndarray) -> None:
        assert _LIB is not None
        taps = np.ascontiguousarray(taps, dtype=np.float32)
        rc = _LIB.germsdr_demod_add_channel_stage(
            self._ptr, int(step), _ptr_f32(taps), taps.size
        )
        if rc != 0:
            raise RuntimeError(f"germsdr_demod_add_channel_stage failed ({rc})")

    def set_pre_filter(self, taps: np.ndarray | None) -> None:
        assert _LIB is not None
        if taps is None:
            rc = _LIB.germsdr_demod_set_pre_filter(self._ptr, None, 0)
        else:
            taps = np.ascontiguousarray(taps, dtype=np.float32)
            rc = _LIB.germsdr_demod_set_pre_filter(self._ptr, _ptr_f32(taps), taps.size)
        if rc != 0:
            raise RuntimeError(f"germsdr_demod_set_pre_filter failed ({rc})")

    def set_audio_filter(self, taps: np.ndarray | None) -> None:
        assert _LIB is not None
        if taps is None:
            rc = _LIB.germsdr_demod_set_audio_filter(self._ptr, None, 0)
        else:
            taps = np.ascontiguousarray(taps, dtype=np.float32)
            rc = _LIB.germsdr_demod_set_audio_filter(self._ptr, _ptr_f32(taps), taps.size)
        if rc != 0:
            raise RuntimeError(f"germsdr_demod_set_audio_filter failed ({rc})")

    def set_resampler(
        self, up: int, down: int, taps: np.ndarray | None
    ) -> None:
        assert _LIB is not None
        if taps is None or up == down:
            rc = _LIB.germsdr_demod_set_resampler(self._ptr, int(up), int(down), None, 0)
        else:
            taps = np.ascontiguousarray(taps, dtype=np.float32)
            rc = _LIB.germsdr_demod_set_resampler(
                self._ptr, int(up), int(down), _ptr_f32(taps), taps.size
            )
        if rc != 0:
            raise RuntimeError(f"germsdr_demod_set_resampler failed ({rc})")

    def set_mute_ramp(self, samples: int) -> None:
        assert _LIB is not None
        _LIB.germsdr_demod_set_mute_ramp(self._ptr, int(samples))

    def process(
        self,
        iq: np.ndarray,
        freq_offset_hz: float,
        squelch_threshold: float,
        max_out: int,
    ) -> np.ndarray:
        assert _LIB is not None
        iq = np.ascontiguousarray(iq, dtype=np.complex64)
        out = np.empty(max(1, int(max_out)), dtype=np.float32)
        count = _LIB.germsdr_demod_process(
            self._ptr, _ptr_f32(iq), iq.size,
            float(freq_offset_hz), float(squelch_threshold),
            _ptr_f32(out), out.size,
        )
        if count < 0:
            raise RuntimeError(f"germsdr_demod_process failed ({count})")
        return out[:count]

    @property
    def last_if_power_db(self) -> float:
        assert _LIB is not None
        return float(_LIB.germsdr_demod_last_if_power_db(self._ptr))

    @property
    def squelch_open(self) -> bool:
        assert _LIB is not None
        return bool(_LIB.germsdr_demod_squelch_open(self._ptr))

    def close(self) -> None:
        if getattr(self, "_ptr", None) and _LIB is not None:
            _LIB.germsdr_demod_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()


class NativeDecimator:
    """Stateful multistage complex FIR decimator (the IQ channelizer)."""

    def __init__(self, stages: list[tuple[int, np.ndarray]]):
        assert _LIB is not None
        self._ptr = _LIB.germsdr_decim_new()
        if not self._ptr:
            raise RuntimeError("germsdr_decim_new failed")
        try:
            for step, taps in stages:
                taps = np.ascontiguousarray(taps, dtype=np.float32)
                rc = _LIB.germsdr_decim_add_stage(self._ptr, int(step), _ptr_f32(taps), taps.size)
                if rc != 0:
                    raise RuntimeError(f"germsdr_decim_add_stage failed ({rc})")
        except Exception:
            self.close()
            raise

    def process(self, data: np.ndarray, max_out: int) -> np.ndarray:
        assert _LIB is not None
        data = np.ascontiguousarray(data, dtype=np.complex64)
        out = np.empty(max(1, int(max_out)), dtype=np.complex64)
        count = _LIB.germsdr_decim_process(
            self._ptr, _ptr_f32(data), data.size, _ptr_f32(out), out.size
        )
        if count < 0:
            raise RuntimeError(f"germsdr_decim_process failed ({count})")
        return out[:count]

    def close(self) -> None:
        if getattr(self, "_ptr", None) and _LIB is not None:
            _LIB.germsdr_decim_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()

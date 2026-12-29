"""Receivers with the Mirics MSi2500 + MSi001 chips: the SDRplay RSP1 and its
clones ("MSi.SDR"), through libmirisdr (version 4, 5 or 6).

Compared with an RTL-SDR: 14 bits instead of 8, 0-102 dB of gain, up to 8 MHz
wide, but a zero-IF tuner with a spike in the middle of the band.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .config import Settings
from .state import RadioConfig, RadioState

LOGGER = logging.getLogger(__name__)

MIN_RATE = 1_300_000
MAX_RATE = 8_000_000
# The chip also has 200, 300 and 600 kHz, but libmirisdr then moves the IF.
FILTERS = (1_536_000, 5_000_000, 6_000_000, 7_000_000, 8_000_000)
MAX_GAIN = 102
FLAVOURS = {"default": 0, "sdrplay": 1}

# Automatic gain: keep the strongest peaks of the band in this range (dBFS).
AGC_LOW_DB, AGC_HIGH_DB = -18.0, -6.0
AGC_START_GAIN = 60
AGC_INTERVAL_S = 0.3
AGC_SETTLE_S = 0.1  # samples of the old gain are still on their way

_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_uint32, ctypes.c_void_p)


def _library_names() -> list[str]:
    override = os.environ.get("SDR_MIRISDR_LIB")
    if override:
        return [override]
    if sys.platform == "win32":
        folder = Path(os.environ.get("SDR_DLL_DIR") or Path(__file__).resolve().parents[1])
        return [str(folder / "libmirisdr.dll"), str(folder / "mirisdr.dll")]
    found = ctypes.util.find_library("mirisdr")
    return [*([found] if found else []), "libmirisdr.so.5", "libmirisdr.so.4", "libmirisdr.so"]


def load_library() -> ctypes.CDLL:
    """Load libmirisdr; OSError if it is not installed."""
    errors = []
    for name in _library_names():
        try:
            lib = ctypes.CDLL(name)
        except OSError as exc:
            errors.append(str(exc))
            continue
        dev, u32, i32 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int
        for function, arguments in {
            "open": [ctypes.POINTER(dev), u32],
            "close": [dev],
            "reset_buffer": [dev],
            "set_hw_flavour": [dev, i32],
            "set_sample_rate": [dev, u32],
            "set_sample_format": [dev, ctypes.c_char_p],
            "set_if_freq": [dev, u32],
            "set_bandwidth": [dev, u32],
            "set_center_freq": [dev, u32],
            "set_tuner_gain_mode": [dev, i32],
            "set_tuner_gain": [dev, i32],
            "set_bias": [dev, i32],
            "read_async": [dev, _CALLBACK, ctypes.c_void_p, u32, u32],
            "cancel_async": [dev],
        }.items():
            symbol = getattr(lib, f"mirisdr_{function}")
            symbol.argtypes, symbol.restype = arguments, i32
        lib.mirisdr_get_device_count.argtypes = []
        lib.mirisdr_get_device_count.restype = u32
        lib.mirisdr_get_device_name.argtypes = [u32]
        lib.mirisdr_get_device_name.restype = ctypes.c_char_p
        return lib
    raise OSError("libmirisdr not found: " + "; ".join(errors))


def device_present() -> bool:
    try:
        return load_library().mirisdr_get_device_count() > 0
    except (OSError, AttributeError):
        return False


def filter_width(sample_rate: int, wide: bool) -> int:
    """Tuner filter: the widest inside the captured band, or one that covers it."""
    if wide:
        return next((f for f in FILTERS if f >= sample_rate), FILTERS[-1])
    return max((f for f in FILTERS if f <= sample_rate), default=FILTERS[0])


def next_auto_gain(gain: int, peak_db: float) -> int:
    """One step of the software gain control (the chip has none we can use)."""
    if peak_db > -1.0:
        step = -12  # clipping: the true level is unknown, get out quickly
    elif peak_db > AGC_HIGH_DB:
        step = -3
    elif peak_db < AGC_LOW_DB:
        step = min(6, int((AGC_LOW_DB - peak_db) // 2) + 1)
    else:
        step = 0
    return max(0, min(MAX_GAIN, gain + step))


class MiriSdrCaptureSource:
    name = "rsp1"
    max_gain = MAX_GAIN

    def __init__(self, ring, state: RadioState, settings: Settings):
        rate = state.snapshot().sample_rate
        if not MIN_RATE <= rate <= MAX_RATE:
            raise ValueError(f"SDR_RATE must be {MIN_RATE} to {MAX_RATE} for an RSP1, got {rate}")
        flavour = os.environ.get("SDR_RSP_FLAVOUR", "default").lower()
        if flavour not in FLAVOURS:
            raise ValueError(f"SDR_RSP_FLAVOUR must be one of: {', '.join(FLAVOURS)}")
        self._flavour = FLAVOURS[flavour]
        self._ring = ring
        self._state = state
        self._block_size = settings.block_size
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lib: ctypes.CDLL | None = None
        self._dev = ctypes.c_void_p()
        self._healthy = False
        self._info: dict[str, object] = {}
        self._gain = AGC_START_GAIN
        self._last_samples_at = 0.0
        self._reset_stream()

    # -- what the rest of the program asks ---------------------------------

    @property
    def healthy(self) -> bool:
        return self._healthy

    @property
    def device_info(self) -> dict[str, object]:
        return {**self._info, "tuner_gain": self._gain}

    def filter_width(self, config: RadioConfig) -> int:
        return filter_width(config.sample_rate, config.wide_filter)

    def listen_offset(self, freq: int, config: RadioConfig) -> int:
        """Put a station next to the spike in the middle of the band, not on it."""
        offset = min(250_000, config.sample_rate // 10)
        return offset if freq - offset >= RadioState.TUNE_MIN_HZ else 0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="rsp1-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    # -- samples -----------------------------------------------------------

    def _reset_stream(self) -> None:
        self._block = np.empty(self._block_size, dtype=np.complex64)
        self._filled = 0
        self._dc: complex | None = None
        self._peak = -1  # nothing measured yet

    def _on_samples(self, buffer, length, _context) -> None:
        """Called on the reader thread with interleaved 16-bit I and Q."""
        try:
            raw = np.ctypeslib.as_array(buffer, shape=(length,)).view(np.int16)
            self._last_samples_at = time.monotonic()
            if time.monotonic() >= self._peak_from:
                self._peak = max(self._peak, int(raw.max()), -int(raw.min()))
            iq = (raw.astype(np.float32) / 32768.0).view(np.complex64)
            while iq.size:
                part = iq[: self._block_size - self._filled]
                self._block[self._filled : self._filled + part.size] = part
                self._filled += part.size
                iq = iq[part.size :]
                if self._filled == self._block_size:
                    self._filled = 0
                    self._ring.push(self._without_dc(self._block))
        except Exception:  # must not reach the C library
            LOGGER.exception("RSP1 sample callback failed")

    def _without_dc(self, block: np.ndarray) -> np.ndarray:
        mean = complex(block.mean())
        before = mean if self._dc is None else self._dc
        self._dc = before + 0.1 * (mean - before)
        # A ramp from the old to the new value, so blocks join without a step.
        return block - np.linspace(before, self._dc, block.size, dtype=np.complex64)

    # -- hardware ----------------------------------------------------------

    def _call(self, function: str, *args) -> None:
        result = getattr(self._lib, f"mirisdr_{function}")(self._dev, *args)
        if result < 0:
            raise OSError(f"mirisdr_{function}{args} failed ({result})")

    def _set_gain(self, gain: int) -> None:
        self._gain = gain
        self._call("set_tuner_gain", gain)
        self._peak_from = time.monotonic() + AGC_SETTLE_S

    def _apply(self, config: RadioConfig, before: RadioConfig | None) -> None:
        """Send what changed since ``before`` (None: everything)."""

        def changed(*names: str) -> bool:
            return before is None or any(getattr(config, n) != getattr(before, n) for n in names)

        if changed("wide_filter"):
            self._call("set_bandwidth", self.filter_width(config))
        if changed("bias_tee"):
            self._call("set_bias", int(config.bias_tee))
        if changed("center_freq", "ppm", "bias_tee"):  # tuning also sends the bias bit
            # The library has no correction. A crystal that is ppm too fast
            # tunes too high by the same factor.
            self._call("set_center_freq", round(config.center_freq / (1 + config.ppm * 1e-6)))
            self._dc = None
        if changed("gain"):
            automatic = config.gain in ("auto", "-1")
            self._set_gain(self._gain if automatic else min(MAX_GAIN, max(0, round(float(config.gain)))))

    def _open(self) -> RadioConfig:
        self._lib = load_library()
        self._dev = ctypes.c_void_p()
        if self._lib.mirisdr_get_device_count() == 0:
            raise OSError("no receiver found")
        name = self._lib.mirisdr_get_device_name(0) or b""
        if self._lib.mirisdr_open(ctypes.byref(self._dev), 0) < 0 or not self._dev:
            self._dev = ctypes.c_void_p()
            raise OSError("cannot open the receiver: in use, or no permission for the USB device")
        config = self._state.snapshot()
        self._call("set_hw_flavour", self._flavour)
        self._call("set_sample_format", b"AUTO")
        self._call("set_sample_rate", config.sample_rate)
        self._call("set_if_freq", 0)
        self._call("set_tuner_gain_mode", 1)
        self._apply(config, None)
        self._call("reset_buffer")
        self._info = {"product": name.decode(errors="replace")}
        LOGGER.info("RSP1 opened: %s, %d samples/s", self._info["product"], config.sample_rate)
        return config

    def _close(self) -> None:
        self._healthy = False
        if self._dev:
            self._lib.mirisdr_close(self._dev)
            self._dev = ctypes.c_void_p()

    def _run(self) -> None:
        delay = 1.0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self._stream(self._open())
            except Exception as exc:
                LOGGER.error("RSP1: %s", exc)
            finally:
                self._close()
            if time.monotonic() - started > 30.0:
                delay = 1.0
            if self._stop.wait(delay):
                break
            delay = min(delay * 2, 30.0)
        LOGGER.info("RSP1 closed")

    def _stream(self, config: RadioConfig) -> None:
        """Receive until told to stop or the receiver fails."""
        self._reset_stream()
        self._ring.clear()
        self._last_samples_at = time.monotonic()
        callback = _CALLBACK(self._on_samples)
        reader = threading.Thread(
            target=self._lib.mirisdr_read_async, args=(self._dev, callback, None, 0, 65_536),
            name="rsp1-reader", daemon=True,
        )
        reader.start()
        next_agc = time.monotonic() + AGC_INTERVAL_S
        try:
            while not self._stop.wait(0.03):
                if not reader.is_alive():
                    raise OSError("the data stream ended")
                now = time.monotonic()
                if now - self._last_samples_at > 3.0:
                    raise OSError("no data for 3 seconds")
                self._healthy = True
                wanted = self._state.snapshot()
                if wanted != config:
                    self._apply(wanted, config)
                    if wanted.center_freq != config.center_freq:
                        self._ring.clear()  # samples of the old frequency
                    config = wanted
                    self._peak = -1
                    next_agc = now + AGC_INTERVAL_S
                elif now >= next_agc:
                    next_agc = now + AGC_INTERVAL_S
                    peak, self._peak = self._peak, -1
                    if peak >= 0 and config.gain in ("auto", "-1"):
                        gain = next_auto_gain(self._gain, 20 * np.log10(max(peak, 1) / 32768))
                        if gain != self._gain:
                            self._set_gain(gain)
        finally:
            # Closing while the library still streams crashes it.
            deadline = time.monotonic() + 3.0
            while reader.is_alive() and time.monotonic() < deadline:
                self._lib.mirisdr_cancel_async(self._dev)
                reader.join(timeout=0.05)
            if reader.is_alive():
                self._dev = ctypes.c_void_p()  # leak it rather than crash
                LOGGER.error("RSP1 reader did not stop")

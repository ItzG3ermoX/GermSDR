from __future__ import annotations

import logging
import math
import os
import sys
import threading
import time
import ctypes
from typing import Protocol

# ---------------------------------------------------------------------------
# WINDOWS DLL COMPATIBILITY & V4 PATCH
#
# Problem: pyrtlsdr calls ctypes.CDLL("librtlsdr") which on Windows opens a
# *second* copy of the DLL with its own internal state. The device handle
# (dev_p) returned by the first copy's rtlsdr_open is then passed into the
# second copy's rtlsdr_read_async — which sees an uninitialised struct and
# crashes at a fixed offset (0x24 = 36) from a null base pointer.
#
# Fix strategy:
#  1. Pre-load the DLL using the FULL PATH so Windows returns the SAME handle
#  2. Scoped find_library patch only (no global CDLL.__getattr__ stub);
#     missing symbols are handled loudly at call sites via getattr checks
#  3. Use read_sync() instead of read_async() for V4 driver compatibility
# ---------------------------------------------------------------------------
if sys.platform == "win32":
    import ctypes.util as _ctypes_util
    _orig_find_library = _ctypes_util.find_library

    # Locate librtlsdr.dll relative to the project root (the directory that
    # contains the `backend` package), overridable via the SDR_DLL_DIR env var
    # for non-standard installs. No more hardcoded user paths.
    from pathlib import Path as _Path

    _dll_dir = os.environ.get("SDR_DLL_DIR") or str(_Path(__file__).resolve().parents[1])
    _rtlsdr_dll_path = os.path.join(_dll_dir, "librtlsdr.dll")

    def _patched_find_library(name: str):
        if name in ("rtlsdr", "librtlsdr", "librtlsdr.dll", "rtlsdr.dll"):
            if os.path.exists(_rtlsdr_dll_path):
                return _rtlsdr_dll_path
        return _orig_find_library(name)

    # Scoped to library discovery only. We deliberately do NOT patch
    # ctypes.CDLL.__getattr__ globally: a process-wide stub that returns 0
    # for any missing rtlsdr_* symbol hides real driver errors from every
    # library in the process. Call sites below use getattr + LOGGER.warning
    # so a missing symbol fails loudly at the point of use.
    _ctypes_util.find_library = _patched_find_library

    try:
        for dep in ("msvcr100.dll", "pthreadVC2.dll"):
            p = os.path.join(_dll_dir, dep)
            if os.path.exists(p):
                ctypes.WinDLL(p)

        # Use LoadLibraryEx to force consistent loading
        kernel32 = ctypes.windll.kernel32
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR = 0x00000100
        LOAD_LIBRARY_SEARCH_DEFAULT = 0x00001000
        _h = kernel32.LoadLibraryExW(
            _rtlsdr_dll_path,
            None,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT,
        )
        if _h:
            logging.getLogger(__name__).info(
                "RTL-SDR V4 driver pre-loaded (handle=%s)", _h
            )
        else:
            raise OSError("LoadLibraryExW returned NULL")
    except Exception as _e:
        logging.getLogger(__name__).warning(
            "RTL-SDR DLL pre-load failed (%s); relying on pyrtlsdr loader", _e
        )

import numpy as np

from .config import Settings
from .state import RadioState, tuner_bandwidth

LOGGER = logging.getLogger(__name__)

# Capture recovery constants
_MAX_RETRY_DELAY = 30.0
_RETRY_BACKOFF = 2.0


class IQRingBuffer:
    """Bounded single-producer/single-consumer IQ ring."""

    def __init__(self, slots: int, block_size: int):
        self.slots = slots
        self.block_size = block_size
        self._buffer = np.zeros((slots, block_size), dtype=np.complex64)
        self._write_seq = 0
        self._read_seq = 0
        self._lock = threading.Lock()
        self.dropped_blocks = 0

    @property
    def depth(self) -> int:
        with self._lock:
            return self._write_seq - self._read_seq

    def push(self, samples: np.ndarray) -> None:
        block = np.asarray(samples, dtype=np.complex64)
        if block.size != self.block_size:
            fixed = np.zeros(self.block_size, dtype=np.complex64)
            fixed[: min(block.size, self.block_size)] = block[: self.block_size]
            block = fixed

        with self._lock:
            if self._write_seq - self._read_seq >= self.slots:
                self._read_seq = self._write_seq - self.slots + 1
                self.dropped_blocks += 1
            self._buffer[self._write_seq % self.slots] = block
            self._write_seq += 1

    def clear(self) -> None:
        """Drain all blocks from the ring under lock.

        Call on sample-rate change so the pump never processes a block captured
        at the old rate at the new rate (which phase-rotates at the wrong speed
        and decimates by the wrong factor, producing a block of garbage audio).
        """
        with self._lock:
            self._read_seq = self._write_seq

    def pop(self) -> np.ndarray | None:
        with self._lock:
            if self._read_seq == self._write_seq:
                return None
            out = self._buffer[self._read_seq % self.slots].copy()
            self._read_seq += 1
            return out


class CaptureSource(Protocol):
    name: str

    @property
    def healthy(self) -> bool:
        ...

    def start(self) -> None:
        ...

    def stop(self) -> None:
        ...


class SimulatedCaptureSource:
    name = "simulated"

    def __init__(self, ring: IQRingBuffer, state: RadioState, settings: Settings):
        self._ring = ring
        self._state = state
        self._settings = settings
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._rng = np.random.default_rng(7)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="sdr-sim-capture", daemon=True
        )
        self._thread.start()

    @property
    def healthy(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.5)

    def _run(self) -> None:
        n0 = 0
        phase = 0.0
        block = self._settings.block_size

        while not self._stop.is_set():
            started = time.perf_counter()
            config = self._state.snapshot()
            sample_rate = config.sample_rate
            # float32 cannot count samples beyond ~7 s; the tones broke up.
            n = np.arange(block, dtype=np.float64)
            t = (n0 + n) / sample_rate

            audio = 0.55 * np.sin(2 * np.pi * 1_000 * t)
            audio += 0.22 * np.sin(2 * np.pi * 230 * t)
            audio += 0.10 * np.sin(2 * np.pi * 3_100 * t)

            phase_inc = 2 * np.pi * (75_000 * audio) / sample_rate
            phase_series = phase + np.cumsum(phase_inc, dtype=np.float64)
            phase = float(math.fmod(phase_series[-1], 2 * math.pi))

            main = 0.72 * np.exp(1j * phase_series)
            marker_hi = 0.18 * np.exp(2j * np.pi * 180_000 * t)
            marker_lo = 0.12 * np.exp(-2j * np.pi * 320_000 * t)
            beacon = 0.08 * (1.0 + 0.6 * np.sin(2 * np.pi * 3 * t)) * np.exp(
                2j * np.pi * 640_000 * t
            )
            noise = 0.025 * (
                self._rng.standard_normal(block)
                + 1j * self._rng.standard_normal(block)
            )

            self._ring.push(
                (main + marker_hi + marker_lo + beacon + noise).astype(np.complex64)
            )
            n0 += block

            elapsed = time.perf_counter() - started
            sleep_for = max(0.0, (block / sample_rate) - elapsed)
            self._stop.wait(sleep_for)


class RtlSdrCaptureSource:
    name = "rtl-sdr"
    max_gain = 49

    def __init__(self, ring: IQRingBuffer, state: RadioState, settings: Settings):
        self._ring = ring
        self._state = state
        self._settings = settings
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sdr = None
        self._lib = None
        # Correction currently programmed into the open device handle.
        self._applied_ppm: int = 0
        # Exactly the config last sent to the hardware. Comparing against this,
        # not a fresh snapshot, catches a retune made while configuring.
        self._configured = state.snapshot()
        self._retry_delay: float = 1.0
        self._recovery_mode: bool = False
        self._healthy: bool = False
        # Device info is cached (populated on the capture thread right after
        # configure) so HTTP status handlers never touch the live USB handle
        # concurrently with read_samples().
        self._device_info_cache: dict[str, object] = {}
        self._device_info_lock = threading.Lock()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._retry_delay = 1.0
        self._recovery_mode = False
        self._healthy = False
        self._thread = threading.Thread(
            target=self._run, name="rtl-sdr-capture", daemon=True
        )
        self._thread.start()

    @property
    def healthy(self) -> bool:
        return self._healthy

    def filter_width(self, config) -> int:
        return tuner_bandwidth(config.sample_rate, config.wide_filter)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _try_reinit(self) -> bool:
        """Try to re-open the SDR device after a failure. Returns True on success."""
        from rtlsdr import RtlSdr
        try:
            LOGGER.info("Attempting SDR device re-init (%.1fs delay)...", self._retry_delay)
            self._stop.wait(self._retry_delay)
            if self._stop.is_set():
                return False
            # Close the previous (failed) handle before opening a new one --
            # otherwise the stale RtlSdr object still holds the USB device
            # open and we leak a device handle on every retry, which can
            # eventually make re-opening fail outright ("device busy").
            if self._sdr is not None:
                try:
                    self._sdr.close()
                except Exception:
                    pass
                self._sdr = None
            self._sdr = RtlSdr()
            self._applied_ppm = 0  # fresh handle: librtlsdr starts at 0
            if not self._sdr.dev_p:
                self._sdr.close()
                self._sdr = None
                raise RuntimeError("re-init: dev_p is null")
            try:
                import rtlsdr.librtlsdr as librtlsdr
                self._lib = librtlsdr
            except Exception:
                self._lib = None
            self._configure()
            self._refresh_device_info()
            LOGGER.info("SDR device re-init succeeded")
            self._retry_delay = 1.0  # Reset backoff on success
            self._recovery_mode = False
            return True
        except Exception as exc:
            LOGGER.warning("SDR re-init failed: %s, retrying...", exc)
            self._retry_delay = min(self._retry_delay * _RETRY_BACKOFF, _MAX_RETRY_DELAY)
            return False

    def _apply_ppm(self, config) -> None:
        """Program the frequency correction, only when it really changed.

        librtlsdr returns -2 when asked to set the value it already has, and
        pyrtlsdr's ``freq_correction`` setter reacts to any error by CLOSING the
        device. So skip unchanged values and call librtlsdr directly.
        """
        ppm = int(round(config.ppm))
        if ppm == self._applied_ppm:
            return
        if self._lib is None:
            self._sdr.freq_correction = ppm
        else:
            r = self._lib.rtlsdr_set_freq_correction(self._sdr.dev_p, ppm)
            if r not in (0, -2):
                LOGGER.warning("Frequency correction to %d ppm returned %d", ppm, r)
                return
        self._applied_ppm = ppm

    def _apply_gain(self, config) -> None:
        """Apply gain settings - skip if auto-gain fails (V4 driver quirk)."""
        if not self._sdr or not self._lib:
            return

        try:
            if config.gain in ("auto", "-1"):
                # Try auto-gain, but don't crash if it fails
                LOGGER.debug("Setting tuner gain mode: auto (AGC)")
                r = self._lib.rtlsdr_set_tuner_gain_mode(self._sdr.dev_p, 0)
                if r != 0:
                    LOGGER.warning(
                        "Auto-gain returned %d (V4 driver), falling back to "
                        "30 dB manual gain so the receiver isn't deaf", r
                    )
                    # V4 R828D tuner often rejects the auto-gain API call.
                    # Without a fallback the tuner stays at its power-on default
                    # (sometimes minimum gain -> flat noise floor + 'dead' receiver).
                    # Set manual mode + a sensible middle gain as a safe default.
                    self._lib.rtlsdr_set_tuner_gain_mode(self._sdr.dev_p, 1)
                    self._lib.rtlsdr_set_tuner_gain(self._sdr.dev_p, 300)  # 30 dB
            else:
                gain_db = float(config.gain)
                gain_tenths = int(gain_db * 10)
                LOGGER.debug("Setting tuner gain: %.1f dB (%d tenths)", gain_db, gain_tenths)
                r1 = self._lib.rtlsdr_set_tuner_gain_mode(self._sdr.dev_p, 1)
                r2 = self._lib.rtlsdr_set_tuner_gain(self._sdr.dev_p, gain_tenths)
                if r1 != 0 or r2 != 0:
                    LOGGER.warning(
                        "Manual gain returned mode=%d gain=%d, ignoring (V4 driver)", r1, r2
                    )
        except Exception as exc:
            LOGGER.warning("Gain setting failed: %s", exc)

    def _apply_rtl_agc(self, config) -> None:
        """Enable/disable RTL-SDR digital AGC."""
        if not self._sdr or not self._lib:
            return
        try:
            enabled = 1 if config.rtl_agc else 0
            r = self._lib.rtlsdr_set_agc_mode(self._sdr.dev_p, enabled)
            if r != 0:
                LOGGER.warning("RTL AGC returned %d (V4 driver may not support this)", r)
            else:
                LOGGER.debug("RTL AGC set to %d", enabled)
        except Exception as exc:
            LOGGER.warning("RTL AGC failed: %s", exc)

    def _apply_tuner_bandwidth(self, config) -> None:
        """Set the tuner's analog filter.

        Normally 1.5 MHz: it keeps strong stations further away out of the 8-bit
        ADC, which sounded grainy, but weakens signals more than ~750 kHz from
        the centre. ``wide_filter`` passes the whole captured band instead.
        """
        if not self._sdr or not self._lib:
            return
        try:
            func = getattr(self._lib, "rtlsdr_set_tuner_bandwidth", None)
            if func is None:
                LOGGER.debug("rtlsdr_set_tuner_bandwidth not available")
                return

            bw = tuner_bandwidth(config.sample_rate, config.wide_filter)
            r = func(self._sdr.dev_p, bw)
            if r != 0:
                LOGGER.warning("rtlsdr_set_tuner_bandwidth(%d) returned %d", bw, r)
            else:
                LOGGER.info("R828D IF bandwidth set to %d Hz (sample_rate=%d)", bw, config.sample_rate)
        except Exception as exc:
            LOGGER.warning("Tuner bandwidth setting failed: %s", exc)

    def _apply_bias_tee(self, config) -> None:
        """Enable/disable Bias-T (if supported by the dongle)."""
        if not self._sdr or not self._lib:
            return
        try:
            # rtlsdr_set_bias_tee may not exist in all driver versions
            if hasattr(self._lib, "rtlsdr_set_bias_tee"):
                enabled = 1 if config.bias_tee else 0
                r = self._lib.rtlsdr_set_bias_tee(self._sdr.dev_p, enabled)
                if r != 0:
                    LOGGER.warning("Bias-T returned %d", r)
                else:
                    LOGGER.debug("Bias-T set to %d", enabled)
            else:
                LOGGER.debug("rtlsdr_set_bias_tee not available in this driver")
        except Exception as exc:
            LOGGER.warning("Bias-T failed: %s", exc)

    def _apply_direct_sampling(self, config) -> None:
        """Set direct sampling mode (for HF reception).
        0 = off, 1 = I-channel, 2 = Q-channel."""
        if not self._sdr or not self._lib:
            return
        try:
            mode = int(config.direct_sampling)
            if hasattr(self._lib, "rtlsdr_set_direct_sampling"):
                r = self._lib.rtlsdr_set_direct_sampling(self._sdr.dev_p, mode)
                if r != 0:
                    LOGGER.warning("Direct sampling returned %d", r)
                else:
                    LOGGER.debug("Direct sampling set to %d", mode)
            else:
                LOGGER.debug("rtlsdr_set_direct_sampling not available")
        except Exception as exc:
            LOGGER.warning("Direct sampling failed: %s", exc)

    @property
    def device_info(self) -> dict[str, object]:
        """Return cached RTL-SDR device info (never touches the USB handle)."""
        with self._device_info_lock:
            return dict(self._device_info_cache)

    def _refresh_device_info(self) -> None:
        """Query and cache device info. MUST run on the capture thread only."""
        if not self._sdr or not hasattr(self._sdr, "get_tuner_type"):
            return
        try:
            info: dict[str, object] = {}
            if hasattr(self._sdr, "get_device_usb_strings"):
                man, prod, serial = self._sdr.get_device_usb_strings()
                info["manufacturer"] = man
                info["product"] = prod
                info["serial"] = serial
            if hasattr(self._sdr, "get_tuner_type"):
                info["tuner"] = str(self._sdr.get_tuner_type())
            if hasattr(self._sdr, "get_xtal_freq"):
                info["xtal_freq"] = self._sdr.get_xtal_freq()
            if self._lib and hasattr(self._lib, "rtlsdr_get_tuner_gains"):
                try:
                    gains_arr = (ctypes.c_int * 100)()
                    count = self._lib.rtlsdr_get_tuner_gains(self._sdr.dev_p, gains_arr, 100)
                    if count > 0:
                        info["available_gains"] = [g / 10.0 for g in gains_arr[:count]]
                except Exception:
                    pass
            with self._device_info_lock:
                self._device_info_cache = info
        except Exception as exc:
            LOGGER.warning("Device info query failed: %s", exc)

    def _configure(self) -> None:
        """Push current RadioState to the hardware."""
        config = self._state.snapshot()

        self._sdr.sample_rate = config.sample_rate
        self._apply_ppm(config)
        self._sdr.center_freq = config.center_freq

        # Explicit tuner IF bandwidth: MUST come AFTER center_freq because
        # librtlsdr internally resets the tuner bandwidth EVERY time you set
        # center_freq (r82xx_set_freq → r82xx_set_receiver → r82xx_set_bandwidth).
        # Without this explicit override, 2.4 MHz gets a ~2.5 MHz IF filter
        # that swamps the 8-bit ADC with RF noise, making the channelized
        # audio sound grainy.
        self._apply_tuner_bandwidth(config)

        self._apply_gain(config)
        self._apply_rtl_agc(config)
        self._apply_bias_tee(config)
        self._apply_direct_sampling(config)
        self._configured = config

    def _stop_reader(self, reader: threading.Thread, timeout: float = 3.0) -> bool:
        """Stop the async read; True once the reader thread has ended.

        librtlsdr refuses to cancel a read that has not started streaming yet
        and pyrtlsdr's cancel_read_async() then closes the device, so call the
        library directly and repeat until the thread is gone.
        """
        deadline = time.monotonic() + timeout
        while reader.is_alive() and time.monotonic() < deadline:
            if self._lib is not None:
                self._sdr.read_async_canceling = True
                self._lib.rtlsdr_cancel_async(self._sdr.dev_p)
            else:
                try:
                    self._sdr.cancel_read_async()
                except Exception as exc:
                    LOGGER.warning("cancel_read_async: %s", exc)
            reader.join(timeout=0.05)
        return not reader.is_alive()

    def _on_samples(self, samples, context=None) -> None:
        """librtlsdr async callback: push one IQ block into the ring.

        Runs on pyrtlsdr's reader thread; keep it minimal (the heavy DSP runs
        in the pipeline pump). Using async streaming instead of per-block
        read_sync avoids a small gap between sync reads that made the RTL
        stream slightly slower than real time (~1%), slowly draining the
        browser audio buffer and causing periodic underruns/grain.
        """
        try:
            self._ring.push(np.asarray(samples, dtype=np.complex64))
        except Exception as exc:
            LOGGER.warning("IQ ring push failed in async callback: %s", exc)

    def _run(self) -> None:
        from rtlsdr import RtlSdr

        LOGGER.info("Opening RTL-SDR device...")
        # Retry initial open/configure with backoff instead of letting an
        # unplugged or transiently busy dongle kill the capture thread forever.
        while not self._stop.is_set():
            try:
                self._sdr = RtlSdr()
                self._applied_ppm = 0  # fresh handle: librtlsdr starts at 0
                # Get the lib handle to check for missing symbols
                try:
                    import rtlsdr.librtlsdr as librtlsdr

                    self._lib = librtlsdr
                    LOGGER.info(
                        "librtlsdr handle: id=%s", id(librtlsdr)
                    )
                except Exception as exc:
                    LOGGER.warning("Could not get librtlsdr handle: %s", exc)
                    self._lib = None

                if not self._sdr.dev_p:
                    raise RuntimeError(
                        "RTL-SDR opened but dev_p is null. "
                        "Likely cause: DLL loaded twice (split internal state) or "
                        "device already open in another process."
                    )

                self._configure()
                self._refresh_device_info()
                self._retry_delay = 1.0
                break
            except Exception as exc:
                LOGGER.error("RTL-SDR open/configure failed: %s", exc)
                self._healthy = False
                try:
                    if self._sdr is not None:
                        self._sdr.close()
                except Exception:
                    pass
                self._sdr = None
                self._stop.wait(self._retry_delay)
                self._retry_delay = min(self._retry_delay * _RETRY_BACKOFF, _MAX_RETRY_DELAY)

        if self._stop.is_set() or self._sdr is None:
            return

        self._healthy = True
        last_config = self._configured

        # Async streaming read: librtlsdr continuously fills its USB transfer
        # buffers and calls _on_samples for every block, so the delivered IQ
        # rate matches real time (the old sync read_samples loop added a small
        # gap per block, ~1% slower than 48 kHz audio -> worklet underruns).
        block_size = self._settings.block_size

        LOGGER.info(
            "Starting capture (async): sample_rate=%d center_freq=%d block_size=%d",
            last_config.sample_rate,
            last_config.center_freq,
            block_size,
        )

        def _hw_changed(config) -> bool:
            # Only hardware-affecting fields trigger a reconfigure; DSP-only
            # tweaks (mode/bandwidth/squelch) are applied downstream.
            return (
                config.sample_rate != last_config.sample_rate
                or config.center_freq != last_config.center_freq
                or config.gain != last_config.gain
                or config.ppm != last_config.ppm
                or config.rtl_agc != last_config.rtl_agc
                or config.bias_tee != last_config.bias_tee
                or config.direct_sampling != last_config.direct_sampling
                or config.wide_filter != last_config.wide_filter
            )

        try:
            while not self._stop.is_set():
                reader_errors: list[Exception] = []

                def _reader() -> None:
                    try:
                        self._sdr.read_samples_async(self._on_samples, block_size)
                    except Exception as exc:  # noqa: BLE001 - reported below
                        reader_errors.append(exc)

                reader = threading.Thread(
                    target=_reader, name="rtl-sdr-reader", daemon=True
                )
                reader.start()
                self._healthy = True
                self._recovery_mode = False
                restart = False

                # Monitor config changes while the async reader streams blocks.
                while not self._stop.is_set() and reader.is_alive():
                    self._stop.wait(0.05)
                    if self._stop.is_set():
                        break
                    config = self._state.snapshot()
                    if _hw_changed(config):
                        LOGGER.info("RTL-SDR hardware config changed; reconfiguring")
                        restart = self._stop_reader(reader)
                        break

                if self._stop.is_set():
                    self._stop_reader(reader)
                    break

                if restart:
                    try:
                        self._configure()
                        self._refresh_device_info()
                    except Exception as exc:
                        LOGGER.error("RTL-SDR reconfigure failed: %s", exc)
                        self._healthy = False
                        try:
                            self._sdr.close()
                        except Exception:
                            pass
                        self._sdr = None
                    else:
                        last_config = self._configured
                        self._ring.clear()
                        self._stop.wait(0.02)
                        continue

                if self._sdr is None:
                    # Reconfigure failed above: fall through to reopen/backoff.
                    pass
                else:
                    # Reader stopped without us asking (device error).
                    self._healthy = False
                    err = reader_errors[0] if reader_errors else None
                    if err is not None:
                        LOGGER.error("RTL-SDR async read failed: %s", err)
                    else:
                        LOGGER.error("RTL-SDR async reader stopped unexpectedly")
                    try:
                        self._sdr.close()
                    except Exception:
                        pass
                    self._sdr = None

                # Reopen with backoff until the device is back or we're stopped.
                reopened = False
                while not self._stop.is_set():
                    if self._try_reinit():
                        self._healthy = True
                        last_config = self._configured
                        self._ring.clear()
                        reopened = True
                        break
                if not reopened:
                    break
                continue
        except Exception as exc:
            LOGGER.exception("Capture loop error: %s", exc)
        finally:
            self._healthy = False
            try:
                if self._sdr:
                    try:
                        self._sdr.cancel_read_async()
                    except Exception:
                        pass
                    self._sdr.close()
            except Exception as exc:
                LOGGER.warning("Error closing RTL-SDR: %s", exc)
            self._sdr = None
            LOGGER.info("RTL-SDR device closed.")


def build_capture_source(
    ring: IQRingBuffer,
    state: RadioState,
    settings: Settings,
) -> CaptureSource:
    if settings.source == "sim":
        return SimulatedCaptureSource(ring, state, settings)

    if settings.source in {"rtl", "rtlsdr", "rtl-sdr"}:
        return RtlSdrCaptureSource(ring, state, settings)

    if settings.source in {"rsp", "rsp1", "mirisdr", "miri"}:
        return _rsp1(ring, state, settings)

    try:
        from rtlsdr import RtlSdr

        device = RtlSdr()
        device.close()
    except ImportError:
        LOGGER.warning("pyrtlsdr or librtlsdr is not installed")
    except Exception as exc:
        # Auto mode must remain usable when a driver is installed but no usable
        # dongle is attached (or it is already claimed by another process).
        LOGGER.warning("RTL-SDR unavailable (%s)", exc)
    else:
        return RtlSdrCaptureSource(ring, state, settings)

    from .mirisdr import device_present

    if device_present():
        return _rsp1(ring, state, settings)
    LOGGER.warning("No receiver found; using simulated SDR source")
    return SimulatedCaptureSource(ring, state, settings)


def _rsp1(ring: IQRingBuffer, state: RadioState, settings: Settings) -> CaptureSource:
    from .mirisdr import MiriSdrCaptureSource

    if not os.environ.get("SDR_GAIN"):
        # The default of 30 dB suits an RTL-SDR; here it would be nearly deaf.
        state.update(gain="auto")
    source = MiriSdrCaptureSource(ring, state, settings)
    # Start next to the spike in the middle of the band, as every retune does.
    config = state.snapshot()
    offset = source.listen_offset(config.center_freq, config)
    state.update(center_freq=config.center_freq - offset)
    state.set_tune_offset(offset)
    return source
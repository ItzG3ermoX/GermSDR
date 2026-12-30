from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from threading import RLock


VALID_MODES = {"wbfm", "nfm", "am", "usb", "lsb", "cw"}
VALID_FFT_SIZES = {2_048, 4_096, 8_192, 16_384, 32_768}

# RTL-SDR (R820T/R828D) clean native sample rates, descending. The chip can only
# sample reliably in 225001-300000 Hz and 900001-3200000 Hz; the 300k-900k gap
# drops samples, so we step through these proven-stable rates only. The first
# entry is the reference ("base") rate that perceived zoom is measured against.
HW_RATE_LADDER = (2_400_000, 1_200_000, 960_000, 250_000)
BASE_RATE = HW_RATE_LADDER[0]

# Zoom is now PURELY DIGITAL on the full 2.4 MHz capture band. Previously
# zooming past 4x retuned the RTL-SDR to a lower hardware sample rate (1.2 MHz,
# 960 kHz, 250 kHz). That caused two problems: audio-frame cadence became long
# (55-262 ms blocks, jittery worklet buffering -> grainy/choppy audio at zoom
# >= ~4.8x) and every zoom step reconfigured the tuner. Keeping the hardware at
# 2.4 MHz keeps audio identical at every zoom level; the sliding high-res FFT
# accumulator already gives genuine resolution growth at deep zoom.
# Min 1.0 because we cannot digitally zoom OUT past the captured band.
DIGITAL_ZOOM_MIN = 1.0
DIGITAL_ZOOM_MAX = 64.0

# Demodulation bandwidth presets (Hz) for each mode.
# Format: {"min": min_hz, "max": max_hz, "default": default_hz, "step": step_hz}
BANDWIDTH_PRESETS: dict[str, dict[str, int]] = {
    # WBFM audio is limited by the ±95 kHz pre-demod channel filter, so the
    # audio lowpass cannot usefully exceed ~15 kHz (stereo pilot/subcarriers
    # are intentionally dropped). Keeping max at 15 kHz makes the slider match
    # what the DSP actually does.
    "wbfm": {"min": 5_000, "max": 15_000, "default": 15_000, "step": 1_000},
    # Channel width: 12.5 kHz for PMR/CB/2 m, 25 kHz for older wide channels.
    "nfm":  {"min": 6_000, "max": 25_000, "default": 12_500, "step": 500},
    "am":   {"min": 1_000, "max": 20_000,  "default": 5_000,  "step": 500},
    "usb":  {"min": 200,   "max": 8_000,   "default": 3_000,  "step": 100},
    "lsb":  {"min": 200,   "max": 8_000,   "default": 3_000,  "step": 100},
    "cw":   {"min": 50,    "max": 2_000,   "default": 500,    "step": 50},
}

# Squelch range: -100 dBFS (strong signal) to -20 dBFS (very strong),
# or -160 to disable.
SQUELCH_MIN_DB = -160.0
SQUELCH_MAX_DB = -20.0


# Real crystals are within +/-150 ppm; anything far beyond is a typo or abuse.
PPM_LIMIT = 1_000.0


def validate_ppm(ppm: float) -> float:
    if not (math.isfinite(ppm) and abs(ppm) <= PPM_LIMIT):
        raise ValueError(f"ppm must be between -{PPM_LIMIT:.0f} and {PPM_LIMIT:.0f}")
    return float(ppm)


def tuner_bandwidth(sample_rate: int, wide_filter: bool) -> int:
    """Analog filter width of the tuner in Hz."""
    if wide_filter:
        return sample_rate
    return max(600_000, min(sample_rate, 1_500_000))


def validate_squelch(squelch: float) -> float:
    if not math.isfinite(squelch):
        raise ValueError("squelch must be a finite number in dBFS")
    return float(squelch)


def default_bandwidth(mode: str) -> int:
    """Return the default bandwidth in Hz for a given mode."""
    p = BANDWIDTH_PRESETS.get(mode.lower(), BANDWIDTH_PRESETS["am"])
    return p["default"]


def fit_passband(mode: str, bandwidth: int, low_cut: int) -> tuple[int, int]:
    """Bandwidth and low cut within the limits of the mode, in Hz."""
    preset = BANDWIDTH_PRESETS[mode]
    if mode not in ("usb", "lsb"):
        low_cut = 0
    low_cut = max(0, min(preset["max"] - preset["min"], low_cut))
    return max(preset["min"], min(preset["max"] - low_cut, bandwidth)), low_cut


def hw_rate_for_zoom(perceived_zoom: float) -> int:
    """Pick the widest ladder rate whose required digital zoom stays <= MAX.

    Perceived zoom is relative to BASE_RATE: visible span = BASE_RATE/zoom. At a
    hardware rate R the captured band is R wide, so the residual digital zoom
    needed is zoom * R / BASE_RATE. We want the WIDEST R (least retuning, most
    band visible for audio) that keeps that residual <= DIGITAL_ZOOM_MAX."""
    z = max(1.0, float(perceived_zoom))
    chosen = HW_RATE_LADDER[-1]
    for rate in HW_RATE_LADDER:  # widest first
        if z * rate / BASE_RATE <= DIGITAL_ZOOM_MAX:
            chosen = rate
            break
    else:
        chosen = HW_RATE_LADDER[-1]
    return chosen


def digital_zoom_for(perceived_zoom: float, hw_rate: int) -> float:
    """Residual digital zoom to apply on top of a hardware rate so the visible
    span equals BASE_RATE/perceived_zoom."""
    z = max(1.0, float(perceived_zoom)) * float(hw_rate) / float(BASE_RATE)
    return max(DIGITAL_ZOOM_MIN, z)


@dataclass(frozen=True)
class RadioConfig:
    center_freq: int
    sample_rate: int
    gain: str
    mode: str = "wbfm"
    ppm: float = 0.0
    fft_size: int = 32_768
    demod_bw: int = 15_000  # demodulation bandwidth in Hz
    squelch: float = -160.0  # squelch threshold in dBFS (-160 = off)
    # RTL-SDR digital AGC boosts the signal by ~15-18 dB; on strong stations
    # that pushed the ADC hot and made audio grainy. Off by default; users can
    # enable it for weak signals in Hardware options.
    rtl_agc: bool = False
    bias_tee: bool = False  # Bias-T enable
    direct_sampling: int = 0  # 0=off, 1=I, 2=Q
    wide_filter: bool = False  # tuner filter covers the whole captured band

    def as_dict(self) -> dict[str, int | float | str | bool]:
        return asdict(self)


class View:
    """The part of the captured band shown on a waterfall.

    ``zoom`` is relative to the captured band. ``pan`` is the window's centre as
    a 0..1 fraction of it and is independent of the tuned frequency: the window
    stays where the user put it and only moves when the tuned signal leaves it.
    """

    def __init__(self) -> None:
        self.zoom = 1.0
        self.pan = 0.5

    @property
    def _half(self) -> float:
        return 0.5 / self.zoom

    def set_zoom(self, zoom: float, tuned: float) -> None:
        """Zoom, keeping the tuned signal (0..1 band position) in the window."""
        self.zoom = max(DIGITAL_ZOOM_MIN, min(DIGITAL_ZOOM_MAX, zoom))
        if abs(tuned - self.pan) > self._half:
            self.pan = tuned
        self.set_pan(self.pan)

    def set_pan(self, pan: float) -> None:
        """Clamp the whole window into the band. Beyond the edge the spectrum
        wraps around and shows ghosts from the opposite end."""
        self.pan = min(1.0 - self._half, max(self._half, pan))

    def follow(self, tuned: float) -> None:
        """Move just enough to show a tuned signal that left the window."""
        if tuned < self.pan - self._half:
            self.set_pan(tuned + self._half * 0.9)
        elif tuned > self.pan + self._half:
            self.set_pan(tuned - self._half * 0.9)


class RadioState:
    """Thread-safe tuning state shared by capture and websocket tasks."""

    def __init__(self, config: RadioConfig):
        self._validate_center_freq(config.center_freq)
        self._config = config
        self._lock = RLock()
        # Display-only view state. Kept OUT of RadioConfig so that scrolling the
        # waterfall never triggers a hardware reconfigure in the capture thread.
        # This one serves sockets without a client id; browsers have their own.
        self._view = View()
        # Where, inside the captured band, the user is actually listening. This
        # is the Hz offset of the tuned signal from the hardware centre_freq.
        # Click-to-tune sets this WITHOUT retuning hardware, so the waterfall
        # band stays put while the demodulator + zoom follow the clicked signal.
        # 0 = listening at band centre (the old always-centred behaviour).
        self._tune_offset_hz: float = 0.0

    def snapshot(self) -> RadioConfig:
        with self._lock:
            return self._config

    @property
    def tune_offset(self) -> float:
        """Hz offset of the tuned signal from the hardware centre frequency."""
        with self._lock:
            return self._tune_offset_hz

    @property
    def tuned_freq(self) -> float:
        """Absolute frequency (Hz) the user is currently listening to."""
        with self._lock:
            return float(self._config.center_freq) + self._tune_offset_hz

    @property
    def view(self) -> tuple[float, float]:
        """Current (zoom, pan) display window. Pan is an independent view
        position (NOT derived from the tune offset)."""
        with self._lock:
            return self._view.zoom, self._view.pan

    def set_view(
        self,
        zoom: float | None = None,
        pan: float | None = None,
        pan_hz: float | None = None,
        may_retune: bool = True,
    ) -> None:
        """Update the view. Zoom is purely digital and relative to the captured
        band: the visible span is sample_rate/zoom.

        ``pan`` is the view centre as a 0..1 fraction of the captured band.
        ``pan_hz`` is the same thing expressed as an ABSOLUTE frequency (Hz) --
        used by drag-to-pan, which works in real frequency (it knows the on-screen
        slice's centre/rate, not the captured-band fraction). We convert pan_hz to
        the band fraction here, where the authoritative band centre/rate live.
        """
        with self._lock:
            if zoom is not None:
                self._view.set_zoom(float(zoom), self._offset_to_pan(self._tune_offset_hz))
            if pan_hz is not None:
                if self._view.zoom > 1.0:
                    self._view.set_pan(self.pan_for(float(pan_hz)))
                elif may_retune:
                    self.scroll_band_to(float(pan_hz))
            elif pan is not None:
                self._view.set_pan(float(pan))

    # Allowed hardware tuning range (Hz). The RTL-SDR Blog V4 (R828D) covers
    # ~0.5 MHz - 1.75 GHz (librtlsdr handles the V4 HF/upconverter path below
    # 28.8 MHz automatically when the Blog V4 is detected).
    TUNE_MIN_HZ = 500_000
    TUNE_MAX_HZ = 1_750_000_000

    @classmethod
    def _validate_center_freq(cls, center_freq: int) -> None:
        if not cls.TUNE_MIN_HZ <= center_freq <= cls.TUNE_MAX_HZ:
            raise ValueError(
                f"center_freq must be between {cls.TUNE_MIN_HZ} and {cls.TUNE_MAX_HZ} Hz"
            )

    def pan_for(self, freq_hz: float) -> float:
        """Position of an absolute frequency in the captured band (0..1)."""
        with self._lock:
            return self._offset_to_pan(freq_hz - self._config.center_freq)

    def scroll_band_to(self, freq_hz: float) -> bool:
        """Move the hardware centre toward ``freq_hz``; True if it moved.

        One call moves at most one band width, so a stray value cannot teleport
        the tuner across the spectrum.
        """
        with self._lock:
            center = float(self._config.center_freq)
            step = float(self._config.sample_rate)
            target = min(center + step, max(center - step, freq_hz))
            new_center = int(round(min(self.TUNE_MAX_HZ, max(self.TUNE_MIN_HZ, target))))
            moved = new_center != self._config.center_freq
            if moved:
                self._config = replace(self._config, center_freq=new_center)
                self._tune_offset_hz = 0.0
            self._view.set_pan(0.5)
            return moved

    def _offset_to_pan(self, offset_hz: float) -> float:
        rate = float(self._config.sample_rate) or 1.0
        return 0.5 + offset_hz / rate

    def set_tune_offset(self, offset_hz: float) -> None:
        """Set where in the captured band we listen, clamped to the band edges.

        The zoom window (pan) does NOT recentre on the new point unless that
        point would fall outside the currently visible window -- then the window
        follows so the tuned signal stays reachable (KiwiSDR-style edge-follow).
        """
        with self._lock:
            half = float(self._config.sample_rate) / 2.0
            self._tune_offset_hz = max(-half, min(half, float(offset_hz)))
            self._view.follow(self._offset_to_pan(self._tune_offset_hz))

    def update(
        self,
        *,
        center_freq: int | None = None,
        mode: str | None = None,
        gain: str | float | None = None,
        ppm: float | None = None,
        fft_size: int | None = None,
        demod_bw: int | None = None,
        squelch: float | None = None,
        rtl_agc: bool | None = None,
        bias_tee: bool | None = None,
        direct_sampling: int | None = None,
        wide_filter: bool | None = None,
    ) -> RadioConfig:
        with self._lock:
            if center_freq is not None:
                self._validate_center_freq(center_freq)
            next_ppm = None if ppm is None else validate_ppm(ppm)
            next_mode = (mode or self._config.mode).lower()
            if next_mode not in VALID_MODES:
                allowed = ", ".join(sorted(VALID_MODES))
                raise ValueError(f"mode must be one of: {allowed}")

            next_fft = fft_size or self._config.fft_size
            if next_fft not in VALID_FFT_SIZES:
                allowed = ", ".join(str(v) for v in sorted(VALID_FFT_SIZES))
                raise ValueError(f"fft_size must be one of: {allowed}")

            next_gain = self._config.gain if gain is None else str(gain)
            if gain is not None:
                gl = next_gain.lower()
                if gl in ("auto", "-1"):
                    # Normalise case and the legacy -1 spelling so downstream
                    # capture code doesn't fail float("AUTO") and silently keep
                    # the previous gain.
                    next_gain = "auto"
                else:
                    try:
                        gv = float(next_gain)
                    except (TypeError, ValueError):
                        raise ValueError(f"gain must be 'auto' or dB, got {gain!r}")
                    if not -10.0 <= gv <= 102.0:
                        raise ValueError(f"gain {gv} dB out of range (-10..102)")

            # Demod bandwidth: if mode changed, auto-select default for new mode.
            # If explicitly provided, clamp to the new mode's preset range so
            # the UI slider and DSP can never disagree (single.shared presets).
            if demod_bw is not None:
                next_bw = int(demod_bw)
            elif mode is not None and mode.lower() != self._config.mode:
                next_bw = default_bandwidth(next_mode)
            else:
                next_bw = self._config.demod_bw
            preset = BANDWIDTH_PRESETS[next_mode]
            next_bw = max(preset["min"], min(preset["max"], int(next_bw)))

            # Squelch threshold: -160 = off, -100...-20 = active range
            next_squelch = self._config.squelch if squelch is None else validate_squelch(squelch)

            # RTL-SDR advanced controls
            next_rtl_agc = self._config.rtl_agc if rtl_agc is None else bool(rtl_agc)
            next_bias_tee = self._config.bias_tee if bias_tee is None else bool(bias_tee)
            next_direct_sampling = (
                self._config.direct_sampling
                if direct_sampling is None
                else int(direct_sampling)
            )

            # A hardware retune (centre_freq change) makes the new frequency the
            # band centre, so the listening point is back at offset 0.
            if center_freq is not None and center_freq != self._config.center_freq:
                self._tune_offset_hz = 0.0
                self._view.set_pan(0.5)
            self._config = RadioConfig(
                center_freq=self._config.center_freq if center_freq is None else center_freq,
                sample_rate=self._config.sample_rate,
                gain=next_gain,
                mode=next_mode,
                ppm=self._config.ppm if next_ppm is None else next_ppm,
                fft_size=next_fft,
                demod_bw=next_bw,
                squelch=next_squelch,
                rtl_agc=next_rtl_agc,
                bias_tee=next_bias_tee,
                direct_sampling=next_direct_sampling,
                wide_filter=self._config.wide_filter if wide_filter is None else bool(wide_filter),
            )
            return self._config

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.signal import firwin, lfilter, lfilter_zi, resample_poly, upfirdn

from . import native as _native

# Native Rust kernels (FFT spectrum, FIR filters, multistage decimator) are
# used when the rust_dsp library is built/loadable; otherwise everything falls
# back to the pure NumPy/SciPy implementation. Tests flip _USE_NATIVE to check
# parity between the two paths.
_USE_NATIVE = bool(_native.AVAILABLE)

# The base capture rate that perceived zoom is measured against. Kept in sync
# with state.BASE_RATE — duplicated here to avoid a circular-ish import web.
_BASE_RATE = 2_400_000
# Waterfall rows per second at the base rate and block size.
_ROWS_PER_SECOND = 36.6

try:
    from scipy.signal.windows import blackmanharris
except ImportError:
    blackmanharris = None

DEFAULT_SAMPLE_RATE = 2_400_000
DEFAULT_AUDIO_RATE  = 48_000


class DemodState:
    """Container for all DSP state that was previously module-level globals.

    Each pipeline owns one ``DemodState`` instance so that multiple SDR instances
    can coexist, tests are isolated, and state transitions (zoom/mode/rate changes)
    are explicit and safe.
    """

    __slots__ = (
        # Waterfall zoom accumulator (hi-res zoom buffer)
        "_zoom_accum", "_zoom_accum_key", "_zoom_last_bins",
        # Phase-continuous zoom down-converter (mixer phase + resampler history)
        "_zoom_phase", "_zoom_hist", "_zoom_hist_start", "_zoom_next_out",
        # FM discriminator continuity
        "_fm_last",
        # Per-filter lfilter state (keyed by taps id)
        "_filter_state",
        # Channelizer (IF down-conversion) FIFO states
        "_channel_state", "_channel_phase",
        # Pre-demodulation complex lowpass state
        "_pre_demod_state",
        # SSB/CW passband-centre oscillator phase
        "_ssb_phase",
        # AGC envelope & gain
        "_agc_level", "_agc_gain",
        # FM de-emphasis one-pole state
        "_deemph_prev",
        # DC blocker IIR state
        "_dcblock_zi",
        # FM output leveller
        "_fm_level",
        # Frequency-shift phase accumulator
        "_tune_phase", "_tune_offset_active",
        # Mute ramp counter (samples remaining)
        "_mute_ramp",
        # Squelch state
        "_squelch_open", "_squelch_last",
        # Latest measured signal powers (dBFS)
        "_last_signal_power_db", "_last_if_power_db",
        # Rate/offset change detection
        "_last_demod_rate", "_last_tune_offset",
        # Native (Rust) filter/decimator state objects
        "_native_decim", "_native_fir_complex", "_native_fir_real",
        # Native full demod chain (used when _USE_NATIVE is enabled)
        "_native_chain", "_native_chain_key",
    )

    def __init__(self) -> None:
        self.reset_all()

    def reset_all(self) -> None:
        """Reset ALL DSP state. Call when capture sample rate changes."""
        # Release native filter/decimator state objects before clearing them.
        for attr in ("_native_decim", "_native_fir_complex", "_native_fir_real"):
            existing = getattr(self, attr, None)
            if existing:
                for obj in existing.values():
                    try:
                        obj.close()
                    except Exception:
                        pass
        existing_chain = getattr(self, "_native_chain", None)
        if existing_chain is not None:
            try:
                existing_chain.close()
            except Exception:
                pass
        self._native_chain: object | None = None
        self._native_chain_key: tuple[int, int, int, int] | None = None
        self._native_decim: dict[int, object] = {}
        self._native_fir_complex: dict[bytes, object] = {}
        self._native_fir_real: dict[bytes, object] = {}
        # Waterfall zoom accumulator — key is (hw_rate, up, down, slice_center)
        self._zoom_accum: np.ndarray = np.empty(0, dtype=np.complex64)
        self._zoom_accum_key: tuple[int, ...] | None = None
        self._zoom_last_bins: np.ndarray | None = None
        self._reset_zoom_ddc()
        self._ssb_phase: float = 0.0
        # FM discriminator
        self._fm_last: complex = 0j
        # Filter histories (keyed by filter tap bytes — see _taps_key)
        self._filter_state: dict[bytes, np.ndarray] = {}
        self._channel_state: dict[tuple[int, int, int], np.ndarray] = {}
        self._channel_phase: dict[tuple[int, int, int], int] = {}
        self._pre_demod_state: dict[bytes, np.ndarray] = {}
        # AGC
        self._agc_level: float = 1e-3
        self._agc_gain: float = 1.0
        # De-emphasis
        self._deemph_prev: float = 0.0
        # DC blocker
        self._dcblock_zi: np.ndarray | None = None
        # FM leveller
        self._fm_level: float = 0.25
        # Tuning phase
        self._tune_phase: float = 0.0
        self._tune_offset_active: float = 0.0
        # Mute ramp
        self._mute_ramp: int = 0
        # Squelch
        self._squelch_open: bool = True
        # Last squelch output level (for click-free close/open cross-fades).
        self._squelch_last: float = 0.0
        # Signal power
        self._last_signal_power_db: float = -160.0
        self._last_if_power_db: float = -160.0
        # Rate/offset tracking
        self._last_demod_rate: int | None = None
        self._last_tune_offset: float = 0.0

    def _reset_zoom_ddc(self) -> None:
        """Restart the zoom mixer/resampler (view or capture rate changed)."""
        self._zoom_phase: float = 0.0
        self._zoom_hist: np.ndarray = np.empty(0, dtype=np.complex64)
        self._zoom_hist_start: int = 0
        self._zoom_next_out: int = 0

    # --- Convenience property accessors for module-level API compat ---

    @property
    def squelch_open(self) -> bool:
        return self._squelch_open

    @property
    def last_signal_power_db(self) -> float:
        return self._last_signal_power_db

    @property
    def last_if_power_db(self) -> float:
        return self._last_if_power_db


# Default module-level state used when no DemodState is passed explicitly.
# Functions that accept an optional ``state: DemodState`` parameter will use
# this instance as a fallback, preserving the old module-global API while
# allowing callers (pipeline.py) to pass their own.
_default_state = DemodState()


@lru_cache(maxsize=16)
def _window(fft_size: int, name: str = "blackmanharris") -> np.ndarray:
    if name == "blackmanharris" and blackmanharris is not None:
        return blackmanharris(fft_size, sym=False).astype(np.float32)
    return np.hanning(fft_size).astype(np.float32)


def compute_waterfall(
    iq: np.ndarray,
    fft_size: int = 32_768,
    *,
    window: str = "blackmanharris",
) -> np.ndarray:
    """Return fft_size float32 bins in dBFS, DC-centred."""
    samples = np.asarray(iq, dtype=np.complex64)
    if _USE_NATIVE:
        win_len = samples.size if 0 < samples.size < fft_size else fft_size
        win = _window(win_len, window)
        norm = float(np.sum(win))
        return _native.spectrum_db(samples, win, norm, fft_size)
    if samples.size and samples.size < fft_size:
        # Zoomed slice: fewer real samples than fft_size. Window only the
        # populated region and normalise by that window's coherent gain
        # (sum of taps), NOT by fft_size. Dividing by fft_size here scaled the
        # spectrum down by ~10*log10(n/fft_size) dB -- which is exactly why the
        # waterfall went much darker the more you zoomed in. Windowing the real
        # region keeps the dB level consistent with the full (1x) view.
        win = _window(samples.size, window)
        norm = float(np.sum(win))
        seg = np.zeros(fft_size, dtype=np.complex64)
        seg[: samples.size] = samples * win
        spectrum = np.fft.fftshift(np.fft.fft(seg, fft_size))
    else:
        segment = samples[:fft_size] if samples.size else np.zeros(fft_size, dtype=np.complex64)
        win = _window(fft_size, window)
        norm = float(np.sum(win))
        spectrum = np.fft.fftshift(np.fft.fft(segment * win, fft_size))

    power_db = 20.0 * np.log10(np.abs(spectrum) / max(norm, 1e-9) + 1e-12)
    return power_db.astype(np.float32)


def compute_waterfall_zoom(
    iq: np.ndarray,
    fft_size: int,
    sample_rate: int,
    center_freq: float,
    *,
    zoom: float = 1.0,
    pan: float = 0.5,
    window: str = "blackmanharris",
    state: DemodState = _default_state,
) -> tuple[np.ndarray, float, float]:
    """
    Server-side zoom: render only the visible slice, at full FFT resolution.

    The captured band is center_freq +/- sample_rate/2. ``pan`` (0..1) is the
    centre of the visible window across that band and ``zoom`` shrinks its width.
    When zoom > 1 we digitally down-convert that slice to baseband, low-pass +
    decimate it, then FFT ``fft_size`` bins over the narrowed band -- so the same
    number of bins now covers a much smaller span (finer Hz/bin = sharper).

    Returns (bins_dBFS, slice_center_freq_hz, slice_sample_rate_hz). The caller
    puts the returned centre/rate in the frame header so all downstream
    frequency math (ruler, click-to-tune) keeps working unchanged.
    """
    samples = np.asarray(iq, dtype=np.complex64)
    if zoom <= 1.0 or samples.size == 0:
        return compute_waterfall(samples, fft_size, window=window), float(center_freq), float(sample_rate)

    zoom = float(min(zoom, 64.0))

    # Visible-window centre as a normalised offset from DC, in (-0.5, 0.5).
    offset = (float(pan) - 0.5)
    # Frequency (Hz) of the slice centre, relative to the captured centre.
    freq_shift = offset * sample_rate
    slice_center = float(center_freq) + freq_shift

    # FRACTIONAL decimation so the slice width is EXACTLY sample_rate/zoom -- this
    # is what makes the on-screen frequency scale match the zoom the user picked.
    # A rounded integer decim (the old approach) made the displayed span disagree
    # with the rendered width, so the waterfall looked stretched/soft at any
    # non-integer zoom (and the slider produces fractional zooms constantly).
    # resample_poly(up, down) resamples by up/down; choosing up/down ~= 1/zoom
    # with a small denominator keeps the polyphase filter cheap and steep.
    up, down = _zoom_ratio(zoom)
    slice_rate = sample_rate * up / down

    # Key includes the hardware rate so a hw-rate change (and the new band it
    # implies) always flushes the accumulator -- never mix samples from two
    # different captured bands. The mixer/resampler state follows the same key.
    accum_key = (int(sample_rate), up, down, int(round(slice_center)))
    if accum_key != state._zoom_accum_key:
        state._reset_zoom_ddc()

    # Mix the slice down to baseband. The phase runs on across blocks: the
    # accumulator below FFTs many blocks at once, and restarting the mixer at
    # every block put a phase jump at each seam, smearing narrow carriers.
    w = -2.0 * np.pi * (freq_shift / sample_rate)
    n = np.arange(samples.size, dtype=np.float64)
    mixer = np.exp(1j * (state._zoom_phase + w * n)).astype(np.complex64)
    state._zoom_phase = float((state._zoom_phase + w * samples.size) % (2.0 * np.pi))
    shifted = (samples * mixer).astype(np.complex64)
    narrowed = _resample_zoom_stateful(shifted, up, down, state)

    # --- High-resolution zoom via a sliding accumulator -------------------
    # One decimated block only yields ~block/zoom samples, so the FFT shrinks as
    # fast as the span does -> Hz/bin stays constant and the deep-zoom view never
    # actually gets finer (just a smaller slice of the same coarse grid, upsampled
    # to the display = soft). To get genuine high resolution we KEEP a sliding
    # buffer of the most-recent decimated samples and FFT a large fixed window of
    # it, so Hz/bin keeps shrinking with zoom. The buffer slides forward every
    # frame (always includes the freshest block -> no staleness/lag) and resets
    # the instant zoom or pan changes (key change) so bands never mix.
    #
    # We use the PERCEIVED zoom (BASE_RATE / slice_rate) for the target FFT size
    # so Hz/bin is continuous across hardware rate boundaries. The digital zoom
    # (the ``zoom`` parameter) resets at each boundary, which would halve the
    # target FFT and make the waterfall look less sharp after a rate switch even
    # though the visible span hasn't changed.
    perceived_zoom = float(_BASE_RATE) / float(slice_rate) if slice_rate > 0 else zoom
    target_nfft = _zoom_target_nfft(slice_rate, fft_size)
    bins = _accumulate_and_transform(narrowed, target_nfft, fft_size, accum_key, window, state=state)
    # Compensate PSD per-bin level for the narrower resolution bandwidth: as
    # zoom increases, bin width shrinks by ~zoom so the noise floor per bin
    # drops by ~10*log10(zoom) dB. Adding that back keeps the noise floor
    # (and auto-contrast) visually consistent at every zoom level, while
    # narrow coherent carriers naturally get brighter/sharper.
    zoom_db = float(10.0 * np.log10(max(1.0, perceived_zoom)))
    if zoom_db:
        bins = (bins + np.float32(zoom_db)).astype(np.float32)
    return bins, slice_center, float(slice_rate)


def _resample_zoom_stateful(
    data: np.ndarray, up: int, down: int, state: DemodState
) -> np.ndarray:
    """Polyphase up/down resampler that is continuous across capture blocks.

    Output sample m sits at input time m*down/up of the whole stream, so block
    lengths that are not a multiple of ``down`` cause no timing jump or
    zero-padded edge at the block seams (scipy's resample_poly did both).
    """
    if up == down:
        return data
    taps = _resample_taps(up, down)
    buf = np.concatenate((state._zoom_hist, data))
    start = state._zoom_hist_start  # absolute index of buf[0]; multiple of down
    end = start + buf.size
    base = start // down * up  # absolute output index of upfirdn output 0
    stop_out = -(-end * up // down)  # ceil: outputs whose newest input < end
    out = upfirdn(taps, buf, up, down)[state._zoom_next_out - base : stop_out - base]
    state._zoom_next_out = stop_out
    # Keep enough history for the next output's FIR span, aligned to ``down``.
    keep = max(0, (end - taps.size // up - down - 1) // down * down)
    if keep > start:
        buf = buf[keep - start :]
        start = keep
    state._zoom_hist = buf.copy()
    state._zoom_hist_start = start
    return out.astype(np.complex64)


def _zoom_ratio(zoom: float) -> tuple[int, int]:
    """Rational up/down for resample_poly giving a decimation as close to ``zoom``
    as possible with fine granularity. We pick ``up`` dynamically based on zoom
    so each unit of zoom changes the ratio, avoiding the old "sticky" feel where
    the ratio only jumped every ~0.5 zoom units. Ratio granularity improves as
    zoom increases (up to 1/16 zoom unit steps)."""
    ratio = Fraction(1.0 / max(1.0, zoom)).limit_denominator(256)
    return ratio.numerator, ratio.denominator


def _zoom_target_nfft(slice_rate: float, fft_size: int) -> int:
    """FFT length for the zoomed slice: a balance of sharp in frequency and time.

    An FFT of n points mixes n / slice_rate seconds into one row. Growing n with
    the zoom made rows seconds long: speech, Morse and fading blurred into
    vertical streaks. Use what one row lasts (~27 ms), but at least 8192 points,
    which is already finer than the pixels of a wide screen."""
    per_row = 1 << max(0, int(round(np.log2(max(1.0, slice_rate / _ROWS_PER_SECOND)))))
    return int(min(fft_size, max(per_row, 8192)))


# Per-decim accumulation buffer of narrowed (decimated) IQ, so a large FFT can
# be built up across several capture blocks at high zoom. Reset whenever the
# decimation factor changes (zoom change) so stale samples never mix in.
# (Now stored in DemodState._zoom_accum / _zoom_accum_key / _zoom_last_bins.)


def _accumulate_and_transform(
    narrowed: np.ndarray,
    target_nfft: int,
    out_size: int,
    key: tuple[int, ...],
    window: str,
    state: DemodState = _default_state,
) -> np.ndarray:
    if key != state._zoom_accum_key:
        state._zoom_accum = np.empty(0, dtype=np.complex64)
        state._zoom_accum_key = key
        state._zoom_last_bins = None

    # Append the fresh decimated block and keep only the most recent
    # target_nfft samples (a sliding window). Bound to target_nfft so memory and
    # FFT cost stay fixed and the window always ends on the freshest data.
    state._zoom_accum = np.concatenate((state._zoom_accum, narrowed))
    if state._zoom_accum.size > target_nfft:
        state._zoom_accum = state._zoom_accum[-target_nfft:].copy()

    if state._zoom_accum.size < target_nfft:
        # Still filling: FFT what we have so far (at its natural size) so the
        # waterfall keeps scrolling and progressively sharpens as it fills,
        # instead of stalling or showing a stale frame.
        bins = _hi_res_bins(state._zoom_accum, out_size, window=window)
        state._zoom_last_bins = bins
        return bins

    # Full window: one large FFT every frame over the freshest target_nfft
    # samples -> finest Hz/bin for this zoom, refreshed continuously (no lag).
    bins = _hi_res_bins(state._zoom_accum, out_size, window=window, force_nfft=target_nfft)
    state._zoom_last_bins = bins
    return bins


def _hi_res_bins(
    iq: np.ndarray,
    out_size: int,
    *,
    window: str = "blackmanharris",
    force_nfft: int | None = None,
) -> np.ndarray:
    """Full-resolution dBFS spectrum of a (decimated) slice, resampled to
    ``out_size`` display bins.

    Runs a true FFT (resolution = rate / nfft), then maps the bins onto the
    display width with peak-preserving reduction when downscaling. ``force_nfft``
    pins the transform length (used by the accumulator for a fixed large FFT).
    """
    samples = np.asarray(iq, dtype=np.complex64)
    n = samples.size
    if n == 0:
        return np.full(out_size, -160.0, dtype=np.float32)

    if force_nfft is not None:
        nfft = int(force_nfft)
    else:
        # Largest power-of-two FFT that fits the data -> clean full-resolution
        # transform without zero-pad interpolation artefacts.
        nfft = 1 << int(np.floor(np.log2(max(1, n))))
        nfft = max(16, nfft)

    win = _window(nfft, window)
    norm = float(np.sum(win))
    samples = samples[-nfft:]  # the freshest; all of it gets windowed
    # Zero-padding draws a smooth curve between the bins of a short FFT.
    points = nfft * 2 if nfft < out_size else nfft
    if _USE_NATIVE:
        power_db = _native.spectrum_db(samples, win, norm, points)
    else:
        if n < nfft:
            seg = np.zeros(nfft, dtype=np.complex64)
            seg[: samples.size] = samples
        else:
            seg = samples
        spectrum = np.fft.fftshift(np.fft.fft(seg * win, points))
        power_db = (20.0 * np.log10(np.abs(spectrum) / max(norm, 1e-9) + 1e-12)).astype(np.float32)

    # Early accumulator fill uses a shorter FFT whose bins are wider than the
    # final display bins; upsampling those bins directly made the first rows
    # after a zoom look white-hot. Convert to display-bin noise bandwidth.
    if nfft < out_size:
        power_db = (power_db + np.float32(10.0 * np.log10(nfft / out_size))).astype(np.float32)

    return _map_spectrum(power_db, points, out_size)


def _map_spectrum(power_db: np.ndarray, nfft: int, out_size: int) -> np.ndarray:
    """Map an nfft-bin dB spectrum onto out_size display bins."""
    if nfft == out_size:
        return power_db

    if nfft > out_size:
        # Downscale: peak-preserving reduction using vectorised group-reduce.
        # Each input bin j maps to output bin j * out_size // nfft; with
        # nfft > out_size every output bin is covered by at least one input.
        group = (np.arange(nfft, dtype=np.int64) * out_size // nfft)
        out = np.full(out_size, -160.0, dtype=np.float32)
        np.maximum.at(out, group, power_db)
        return out

    # Upscale (early accumulator fill: nfft < display width). Repeat the
    # nearest FFT bin for each display bin. The old linspace-group mapping
    # collapsed duplicate indices and left most display bins at the -160
    # floor, producing sparse/blank waterfall columns while filling.
    src = (np.arange(out_size, dtype=np.int64) * nfft // out_size)
    return power_db[src].astype(np.float32)


@lru_cache(maxsize=64)
def _decim_lowpass(decim_stage: int, taps: int) -> np.ndarray:
    """Steep anti-alias FIR for one decimation stage, normalised to the stage's
    input Nyquist. Cutoff sits at 0.8/decim_stage so the passband is preserved
    while the stopband lands inside the next Nyquist. Blackman window => deep
    stopband (low aliasing) and the tap count gives a tight transition."""
    cutoff = min(0.95, 0.85 / decim_stage)
    return firwin(taps, cutoff, window="blackman").astype(np.float32)


def _decim_stages(decim: int) -> list[tuple[int, np.ndarray]]:
    """Factor a decimation into stages (smallest factor first) with FIR taps."""
    stages: list[tuple[int, np.ndarray]] = []
    remaining = int(decim)
    while remaining > 1:
        step = next((f for f in (2, 3, 4, 5, 6, 7, 8) if remaining % f == 0), remaining)
        taps = min(513, 64 * step) | 1
        stages.append((step, _decim_lowpass(step, taps)))
        remaining //= step
    return stages


def _decimate_complex_stateful(iq: np.ndarray, decim: int, state: DemodState = _default_state) -> np.ndarray:
    """Like ``_decimate_complex`` but carries each stage's FIR state across
    blocks (keyed by stage ratio + tap count) so the IF channelizer is
    phase-continuous from one capture block to the next -- no per-block click.

    Stage order matters for CPU cost, not just filter count. Each stage's FIR
    has ``64 * step`` taps and runs over WHATEVER data size is current at that
    point. Picking the LARGEST available factor first (e.g. a single 8x stage
    for decim=8) runs the biggest filter (513 taps) over the FULL-RATE block --
    the most expensive combination possible. At 2.4 Msps/65536-sample blocks
    this ate ~56% of the real-time budget on modest hardware, and any extra
    load (waterfall FFT thread, other clients) pushed it over 100%, producing
    dropped/late audio blocks that sound like glitchy, wrong-sample-rate audio
    -- exactly the "1x-3x sounds weird, 3x+ sounds fine" symptom (deeper zoom
    switches to a lower hardware rate with a cheaper decim factor, masking the
    bug). Preferring the SMALLEST factor first instead shrinks the array after
    the very first (cheapest, small-tap) stage, so every subsequent stage's
    bigger filter runs over far fewer samples -- standard multistage
    decimation practice, and it cuts total multiply-adds roughly in half for
    decim=8 (three cheap 2x stages instead of one big 8x stage).
    """
    decim = int(decim)
    if decim <= 1:
        return np.asarray(iq, dtype=np.complex64)
    if _USE_NATIVE:
        # Native path: stage filters + history/phase live in Rust, and only
        # the FIR outputs that survive decimation are computed.
        native_dec = state._native_decim.get(decim)
        if native_dec is None:
            native_dec = _native.NativeDecimator(_decim_stages(decim))
            state._native_decim[decim] = native_dec
        samples = np.asarray(iq, dtype=np.complex64)
        max_out = samples.size // decim + decim + 16
        return native_dec.process(samples, max_out)
    work = np.asarray(iq, dtype=np.complex64)
    remaining = decim
    stage_index = 0
    while remaining > 1:
        step = next((f for f in (2, 3, 4, 5, 6, 7, 8) if remaining % f == 0), remaining)
        taps = min(513, 64 * step) | 1
        h = _decim_lowpass(step, taps)
        key = (stage_index, step, taps)
        zi = state._channel_state.get(key)
        if zi is None or zi.size != taps - 1:
            zi = np.zeros(taps - 1, dtype=np.complex64)
        filtered, zf = lfilter(h, [1.0], work, zi=zi)
        state._channel_state[key] = zf.astype(np.complex64)
        phase = state._channel_phase.get(key, 0)
        start = (-phase) % step
        input_size = work.size
        work = filtered.astype(np.complex64)[start::step]
        remaining //= step
        state._channel_phase[key] = (phase + input_size) % step
        stage_index += 1
    return work.astype(np.complex64)


def _channelize(
    iq: np.ndarray, sample_rate: int, if_rate: int, state: DemodState = _default_state
) -> tuple[np.ndarray, int]:
    """Filter + integer-decimate baseband IQ down toward ``if_rate`` before a
    non-linear detector runs.

    The tuned signal has already been mixed to DC by ``_frequency_shift``. At the
    full capture rate (e.g. 2.4 MHz) the FM discriminator / AM envelope detector
    sees the WHOLE band, so adjacent stations and wideband noise fold into the
    audio (this is the "weird audio until you zoom" + "clicking a few kHz over
    still hears the old station" bug). Decimating the IQ to a narrow IF first
    isolates the wanted channel so the detector only sees it.

    Returns (iq_if, if_rate_actual). When the capture rate is already at/below the
    target IF (deep zoom, where the hardware rate ladder already narrowed the
    band) we pass through unchanged -- which is exactly why audio already worked
    at high zoom.
    """
    samples = np.asarray(iq, dtype=np.complex64)
    if sample_rate <= if_rate or samples.size == 0:
        return samples, int(sample_rate)
    decim = max(1, int(sample_rate // if_rate))
    if decim <= 1:
        return samples, int(sample_rate)
    narrowed = _decimate_complex_stateful(samples, decim, state=state)
    return narrowed, int(sample_rate // decim)





def _taps_key(taps: np.ndarray) -> bytes:
    """Stable dict key for an FIR tap array.

    ``id(taps)`` is not stable: CPython reuses ids after garbage collection,
    so two different filters can collide and share stale ``lfilter`` state
    (clicks / wrong filtering). The raw bytes are stable for identical
    filters and unique across different ones. ``_lowpass`` is ``lru_cache``d
    so this costs one small copy per block versus the FIR itself.
    """
    return np.ascontiguousarray(taps).tobytes()


def _filter_complex_stateful(taps: np.ndarray, data: np.ndarray, state: DemodState = _default_state) -> np.ndarray:
    """Apply a real FIR filter to complex IQ with state continuity across blocks.

    The same real FIR is applied to I and Q independently by lfilter (scipy
    handles complex input with real coefficients natively). State is keyed by
    filter content and carried across blocks so there is no click at boundaries.
    """
    key = _taps_key(taps)
    if _USE_NATIVE:
        fir = state._native_fir_complex.get(key)
        if fir is None:
            fir = _native.NativeFirComplex(taps)
            state._native_fir_complex[key] = fir
        return fir.process(data)
    zi = state._pre_demod_state.get(key)
    if zi is None or zi.size != taps.size - 1:
        zi = np.zeros(taps.size - 1, dtype=np.complex64)
    out, zf = lfilter(taps, [1.0], data, zi=zi)
    state._pre_demod_state[key] = zf.astype(np.complex64)
    return out.astype(np.complex64)


def _reset_audio_dsp_state(state: DemodState = _default_state) -> None:
    """Clear all IIR/FIR/phase/AGC state when the capture sample rate changes.

    This is critical: when the user zooms (hardware rate ladder changes sample_rate),
    the old filter states, FM discriminator history, de-emphasis, DC blocker and
    phase accumulators were computed for a completely different sample rate.
    Keeping them produces garbage audio (crackles, wrong pitch, pumping, etc.)
    until the states slowly decay. Resetting gives a clean start at the new rate.
    """
    state.reset_all()
    # Note: _last_demod_rate is updated by the caller after reset.


def _fm_demod(iq: np.ndarray, state: DemodState = _default_state) -> np.ndarray:
    """Continuous polar-discriminator FM demod.

    Prepends the previous block's final sample so the differential at the block
    boundary is correct and the output length equals the input length.
    """
    if iq.size == 0:
        return np.empty(0, dtype=np.float32)
    prev = np.empty(iq.size + 1, dtype=np.complex64)
    prev[0] = state._fm_last
    prev[1:] = iq
    out = np.angle(prev[1:] * np.conj(prev[:-1])).astype(np.float32)
    state._fm_last = complex(iq[-1])
    return out


# Per-filter lfilter state, keyed by the filter's taps id, carried across blocks
# so the lowpass doesn't restart cold each block (another crackle source).


def _lfilter_stateful(taps: np.ndarray, data: np.ndarray, state: DemodState = _default_state) -> np.ndarray:
    key = _taps_key(taps)
    if _USE_NATIVE:
        fir = state._native_fir_real.get(key)
        if fir is None:
            # Seed the delay line with the first sample: equivalent to
            # lfilter_zi(taps) * data[0] for unity-DC-gain FIR lowpasses,
            # avoiding a start-up step transient.
            init = float(data[0]) if data.size else 0.0
            fir = _native.NativeFirReal(taps, init)
            state._native_fir_real[key] = fir
        return fir.process(data)
    zi = state._filter_state.get(key)
    if zi is None:
        zi = lfilter_zi(taps, [1.0]).astype(np.float32) * (data[0] if data.size else 0.0)
    out, zf = lfilter(taps, [1.0], data, zi=zi)
    state._filter_state[key] = zf
    return out.astype(np.float32)


@lru_cache(maxsize=32)
def _lowpass(sample_rate: int, cutoff_hz: float, taps: int = 127) -> np.ndarray:
    nyquist = sample_rate / 2.0
    normalized = min(0.99, cutoff_hz / nyquist)
    return firwin(taps, normalized, window="hamming").astype(np.float32)


@lru_cache(maxsize=8)
def _resample_factors(sample_rate: int, audio_rate: int):
    """Smallest (up, down) within 25 ppm of audio_rate/sample_rate.

    Exact for the usual rates. Odd capture rates give IF rates such as
    341333 Hz, whose exact ratio 48000/341333 needs a filter with millions of
    taps; 9/64 is the same thing to far better than any receiver's crystal.
    """
    exact = Fraction(audio_rate, sample_rate)
    for limit in (64, 128, 256, 512, 1024, 2048, 4096):
        ratio = exact.limit_denominator(limit)
        if abs(ratio / exact - 1) <= Fraction(25, 1_000_000):
            return ratio.numerator, ratio.denominator
    return exact.numerator, exact.denominator


@lru_cache(maxsize=16)
def _resample_taps(up: int, down: int) -> np.ndarray:
    """Kaiser-windowed anti-alias FIR for the native polyphase resampler.

    Designed at the upsampled rate with cutoff 1/max(up, down) (normalised to
    Nyquist) and gain ``up`` so zero-insertion gain loss is compensated.
    """
    half = 10 * max(up, down)
    numtaps = 2 * half + 1
    cutoff = 1.0 / float(max(up, down))
    taps = firwin(numtaps, cutoff, window=("kaiser", 8.0)).astype(np.float32)
    return (taps * np.float32(up)).astype(np.float32)


# AGC works in ~1 ms steps. Mirrored in rust_dsp (apply_agc).
AGC_STEP = 48
AGC_TARGET = 0.4
AGC_PEAK = 0.95
AGC_ATTACK_S = 0.010
AGC_RELEASE_S = 0.300


def _agc(audio: np.ndarray, audio_rate: int = DEFAULT_AUDIO_RATE, state: DemodState = _default_state) -> np.ndarray:
    """AGC that never clips and has no block-boundary step.

    The level is tracked in ~1 ms steps with fast attack and slow release. Each
    step's gain is also limited so its own peak stays below full scale, and the
    gain between steps is a line joining values that respect BOTH neighbours.
    A station appearing after silence is therefore turned down from its first
    sample; one gain per capture block used to blast ~50 ms of clipped audio.
    """
    if audio.size == 0:
        return audio.astype(np.float32)
    x = np.asarray(audio, dtype=np.float32)
    starts = np.arange(0, x.size, AGC_STEP)
    lengths = np.diff(np.append(starts, x.size))
    rms = np.sqrt(np.add.reduceat(np.square(x, dtype=np.float64), starts) / lengths)
    peak = np.maximum.reduceat(np.abs(x), starts).astype(np.float64)

    level = state._agc_level
    gains = np.empty(starts.size)
    for i, (r, p, n) in enumerate(zip(rms.tolist(), peak.tolist(), lengths.tolist())):
        tau = AGC_ATTACK_S if r > level else AGC_RELEASE_S
        level += (r - level) * -np.expm1(-n / (tau * audio_rate))
        gains[i] = min(AGC_TARGET / max(level, 1e-6), AGC_PEAK / max(p, 1e-9))
    state._agc_level = float(level)

    left = np.minimum(gains, np.concatenate(([state._agc_gain], gains[:-1])))
    right = np.minimum(gains, np.append(gains[1:], gains[-1]))
    state._agc_gain = float(gains[-1])
    frac = (np.arange(x.size) - np.repeat(starts, lengths)) / np.repeat(lengths, lengths)
    ramp = np.repeat(left, lengths) + np.repeat(right - left, lengths) * frac
    return (x * ramp).astype(np.float32)


def _decimate(audio: np.ndarray, sample_rate: int, audio_rate: int) -> np.ndarray:
    """
    Resample to the audio rate using staged polyphase decimation.

    A single resample_poly(up=1, down=50) at 2.4 MHz is extremely slow because
    the polyphase filter is huge. Decimating in stages keeps each filter small:
    factor the integer decimation into smaller pieces, then a final fractional
    resample_poly handles any non-integer remainder.
    """
    if sample_rate == audio_rate:
        return np.asarray(audio, dtype=np.float32)

    work = np.asarray(audio, dtype=np.float32)
    rate = sample_rate

    # Stage down by integer factors (<= 10 each) while the rate stays a clean
    # multiple of the audio rate. This is the bulk of a 2.4M -> 48k decimation.
    while rate % audio_rate == 0 and rate > audio_rate:
        factor = rate // audio_rate
        step = next((f for f in (10, 8, 6, 5, 4, 3, 2) if factor % f == 0), factor)
        if step == 1:
            break
        work = resample_poly(work, 1, step).astype(np.float32)
        rate //= step

    # Final fractional correction (e.g. when sample_rate isn't a clean multiple).
    if rate != audio_rate:
        up, down = _resample_factors(rate, audio_rate)
        work = resample_poly(work, up, down).astype(np.float32)

    return work.astype(np.float32)


# (state is carried in DemodState._deemph_prev / _dcblock_zi)

def _dc_block(x: np.ndarray, r: float = 0.9995, state: DemodState = _default_state) -> np.ndarray:
    """Remove DC / very-low-freq offset with the standard DC-blocker IIR
    (b = [1, -1], a = [1, -r]). The polar-discriminator output carries a DC
    term from any residual tuning offset; left in, it biases the audio. State
    is carried across blocks so there's no click at block edges."""
    if x.size == 0:
        return x
    if state._dcblock_zi is None:
        state._dcblock_zi = (lfilter_zi([1.0, -1.0], [1.0, -r]) * float(x[0])).astype(np.float32)
    y, state._dcblock_zi = lfilter([1.0, -1.0], [1.0, -r], x, zi=state._dcblock_zi)
    return y.astype(np.float32)


@lru_cache(maxsize=8)
def _deemph_alpha(audio_rate: int, tau_us: float) -> float:
    """One-pole de-emphasis coefficient for time constant tau (microseconds).
    Region 1 (Europe) broadcast FM uses 50 us."""
    tau = tau_us * 1e-6
    dt = 1.0 / audio_rate
    return float(dt / (tau + dt))


def _deemphasis(audio: np.ndarray, audio_rate: int, tau_us: float = 50.0, state: DemodState = _default_state) -> np.ndarray:
    """Apply FM de-emphasis (matches the transmitter's pre-emphasis). Without
    this the high frequencies are boosted and FM sounds harsh/hissy. Stateful
    one-pole low-pass; scipy lfilter handles it efficiently and continuously."""
    if audio.size == 0:
        return audio
    a = _deemph_alpha(audio_rate, tau_us)
    # y[n] = a*x[n] + (1-a)*y[n-1]  ==  lfilter([a],[1,-(1-a)]) with state.
    zi = np.array([(1.0 - a) * state._deemph_prev], dtype=np.float32)
    y, zf = lfilter([a], [1.0, -(1.0 - a)], audio, zi=zi)
    state._deemph_prev = float(y[-1])
    return y.astype(np.float32)


# WBFM IF rate: 300 kHz → single decim=8 stage from 2.4 MHz capture.
# A SINGLE stage has passband = 0.85/8 × 1.2 MHz Nyquist = ±127.5 kHz,
# which is well above the ±90 kHz Carson bandwidth needed for broadcast FM
# (2 × (75 kHz dev + 15 kHz audio) = 180 kHz).
#
# The 200 kHz IF rate was WRONG: 2.4M / 200k = 12 = 4 × 3 → TWO stages,
# the second of which (decim=3) has passband = 0.85/3 × 300 kHz = ±85 kHz.
# That clips FM deviation → grainy/crushed audio when zoomed out.
#
# With 300 kHz the channelizer stage is clean, and a pre-demodulation complex
# lowpass (applied after channelization) rejects adjacent channels before the
# non-linear FM discriminator gets them.
WBFM_IF_RATE = 300_000

# CW is demodulated as USB with the carrier shifted to this audio pitch (BFO)
# so a zero-beaten carrier produces an audible ~700 Hz tone instead of DC.
CW_PITCH_HZ = 700.0


def demodulate_wbfm(
    iq: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    audio_rate: int = DEFAULT_AUDIO_RATE,
    bandwidth_hz: int = 15_000,
    state: DemodState = _default_state,
) -> np.ndarray:
    iq_c = np.asarray(iq, dtype=np.complex64)
    # Channelize the IQ down to a narrow IF *before* the (non-linear)
    # discriminator. Without this the discriminator sees the whole captured band
    # -> adjacent stations + wideband noise fold into the audio, and the FM
    # capture effect locks onto whatever carrier is strongest (so clicking a few
    # kHz over still demods the old station). Decimating to a ~200 kHz IF first
    # isolates the wanted channel.
    iq_if, if_rate = _channelize(iq_c, sample_rate, WBFM_IF_RATE, state=state)

    # --- Pre-demodulation complex lowpass filter (adjacent-channel rejection) --
    # The channelizer output covers ±if_rate/2 (~±150 kHz at 300k IF). Adjacent
    # FM broadcast channels sit at ±100 kHz from the tuned carrier (100 kHz
    # raster in Europe). The FM discriminator is non-linear — if adjacent
    # channels reach it they create intermodulation distortion.
    #
    # Carson's rule gives the minimum IF bandwidth needed:
    #   BW = 2 × (Δf + f_max) = 2 × (75 000 + audio_bw) ≈ 180 kHz for 15 kHz audio
    # The wanted signal occupies ±90 kHz. We apply a steep complex lowpass with
    # cutoff at 95 kHz — this passes the full ±90 kHz Carson band cleanly while
    # putting the first adjacent channel at ±100 kHz well into the stopband
    # (a 255-tap Hamming FIR transitions in ~4 kHz at 300k sample rate).
    #
    # Note: 95 kHz may clip FM deviation >95 kHz which only matters for pirate
    # overdeviated signals; legal broadcast stays within 75 kHz nominal.
    carson_bw = int(2 * (75000 + bandwidth_hz))
    pre_bw = max(50000, min(if_rate // 2 - 10000, carson_bw))
    pre_bw = min(pre_bw, 95_000)
    if pre_bw < if_rate // 2 - 5000:
        # 511-tap Hamming FIR gives a very tight transition band (~2 kHz at
        # 300k IF rate) so the first adjacent FM channel at ±100 kHz is deep
        # in the stopband before the non-linear FM discriminator sees it.
        h_pre = _lowpass(if_rate, pre_bw, taps=511)
        iq_if = _filter_complex_stateful(h_pre, iq_if, state=state)

    # Measure signal power from the channelized NARROW IF, not the raw
    # full-band IQ. This gives a zoom-independent reading: the dBFS value
    # reflects power within the actual demodulated channel, so it doesn't
    # change when you zoom in/out.
    state._last_if_power_db = _signal_power_db(iq_if)

    # Polar-discriminator output is proportional to instantaneous frequency.
    audio_raw = _fm_demod(iq_if, state=state)
    # Normalize the discriminator output by the IF rate: the same FM deviation
    # produces a different angle at different IF rates (angle = 2π × Δf / fs).
    # At LOWER fs (deep zoom, 250k) the angle is LARGER, so we multiply by
    # if_rate / WBFM_IF_RATE (250/300 = 0.833× to quiet it, while at 300k it's
    # 300/300 = 1.0). This makes audio level the same at any zoom.
    audio_raw = audio_raw * (float(if_rate) / float(WBFM_IF_RATE))
    # Remove the DC term (residual tuning offset) at the IF rate so audio isn't
    # biased, then shape the FM audio channel at the IF rate.
    audio_dc = _dc_block(audio_raw, state=state)
    # Use configurable audio lowpass bandwidth (e.g., 15 kHz for full FM audio,
    # narrower for weak-signal NFM). Default 15 kHz drops 19 kHz pilot + stereo.
    bw = max(1_000, min(bandwidth_hz, if_rate // 2 - 1_000))
    audio_filt = _lfilter_stateful(_lowpass(if_rate, bw), audio_dc, state=state)
    # 50 us de-emphasis (Region 1), at the rate it actually runs at.
    audio_de = _deemphasis(audio_filt, if_rate, tau_us=50.0, state=state)
    # Now drop from the IF rate to the audio rate (resample_poly anti-aliases).
    audio_out = _decimate(audio_de, if_rate, audio_rate)
    # FM is constant-envelope, so loudness is set by deviation, not signal power.
    # A chasing AGC pumps the audio; use a fixed, soft-clipped gain instead.
    return _fm_gain(audio_out, state=state)


def _soft_limit(out: np.ndarray, threshold: float = 0.85) -> np.ndarray:
    """Leave samples below the threshold alone, bend larger ones toward 1.0.
    A plain tanh compresses normal audio too, which sounded crushed."""
    above = np.abs(out)
    mask = above > threshold
    if np.any(mask):
        headroom = 1.0 - threshold
        limited = threshold + headroom * np.tanh((above - threshold) / headroom)
        out = np.where(mask, np.sign(out) * limited, out)
    return out.astype(np.float32)


def _fm_gain(audio: np.ndarray, target: float = 0.25, state: DemodState = _default_state) -> np.ndarray:
    if audio.size == 0:
        return audio.astype(np.float32)
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) + 1e-9
    # Fast enough to recover from a DSP-reset stale block (~1 s) but slow
    # enough not to pump on individual words (~50 ms syllable-rate floor).
    state._fm_level = 0.90 * state._fm_level + 0.10 * rms
    gain = min(20.0, target / max(state._fm_level, 1e-4))
    out = audio * gain
    return _soft_limit(out)


# Narrow FM (two-way radio). Deviation is about a fifth of the channel width:
# 2.5 kHz in a 12.5 kHz channel, 5 kHz in 25 kHz. Mirrored in rust_dsp.
NFM_IF_RATE = 48_000
NFM_DEEMPH_US = 300.0
NFM_GAIN = 1.2


@lru_cache(maxsize=4)
def _voice_taps(audio_rate: int) -> np.ndarray:
    """300-3400 Hz bandpass: removes sub-audible CTCSS tones and hiss."""
    return _lowpass(audio_rate, 3_400, taps=511) - _lowpass(audio_rate, 300, taps=511)


def demodulate_nfm(
    iq: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    audio_rate: int = DEFAULT_AUDIO_RATE,
    bandwidth_hz: int = 12_500,
    state: DemodState = _default_state,
) -> np.ndarray:
    iq_if, if_rate = _channelize(
        np.asarray(iq, dtype=np.complex64), sample_rate, NFM_IF_RATE, state=state
    )
    iq_if = _filter_complex_stateful(
        _lowpass(if_rate, bandwidth_hz / 2.0, taps=511), iq_if, state=state
    )
    state._last_if_power_db = _signal_power_db(iq_if)
    # Full deviation becomes 1.0, whatever the channel width.
    deviation = bandwidth_hz / 5.0
    audio = _fm_demod(iq_if, state=state) * np.float32(if_rate / (2.0 * np.pi * deviation))
    audio = _decimate(audio, if_rate, audio_rate)
    audio = _lfilter_stateful(_voice_taps(audio_rate), audio, state=state)
    audio = _deemphasis(audio, audio_rate, tau_us=NFM_DEEMPH_US, state=state)
    # Fixed gain: a leveller would pump the noise up between transmissions.
    return _soft_limit(audio * np.float32(NFM_GAIN))


# AM intermediate-frequency rate. An AM channel is ~10 kHz wide, so an IF at the
# audio rate (48 kHz) comfortably passes it while isolating the channel from the
# rest of the captured band before the envelope detector.
AM_IF_RATE = 48_000
# Carrier-removal pole: ~15 Hz corner at the 48 kHz IF. Mirrored in rust_dsp.
AM_DC_POLE = 0.998


def _am_channel_taps(if_rate: int, bandwidth_hz: int) -> np.ndarray | None:
    """Complex-IQ channel filter (+/- bandwidth) used before AM detection."""
    if bandwidth_hz >= if_rate / 2 - 1_000:
        return None
    return _lowpass(if_rate, int(bandwidth_hz), taps=511)


def demodulate_am(
    iq: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    audio_rate: int = DEFAULT_AUDIO_RATE,
    bandwidth_hz: int = 5_000,
    state: DemodState = _default_state,
) -> np.ndarray:
    # Channelize the IQ to a narrow IF first so the envelope detector only sees
    # the wanted AM channel, not the whole captured band (same root fix as WBFM).
    iq_if, if_rate = _channelize(np.asarray(iq, dtype=np.complex64), sample_rate, AM_IF_RATE, state=state)
    # The envelope detector is non-linear: a neighbouring station must be
    # filtered out BEFORE it, no audio filter can remove it afterwards.
    pre = _am_channel_taps(if_rate, bandwidth_hz)
    if pre is not None:
        iq_if = _filter_complex_stateful(pre, iq_if, state=state)
    state._last_if_power_db = _signal_power_db(iq_if)
    envelope = np.abs(iq_if).astype(np.float32)
    # Remove the carrier with a continuous filter. Subtracting each block's mean
    # put a step at every block edge and distorted low notes.
    envelope = _dc_block(envelope, r=AM_DC_POLE, state=state)
    audio_dec = _decimate(envelope, if_rate, audio_rate)
    bw = max(500, min(bandwidth_hz, audio_rate // 2 - 500))
    audio_filt = _lfilter_stateful(_lowpass(audio_rate, bw), audio_dec, state=state)
    return _agc(audio_filt, state=state)


# SSB/CW intermediate-frequency rate. The audio is at most ~3 kHz wide; an IF at
# the audio rate isolates it and lets the steep sideband filter be cheap+sharp
# (a 255-tap FIR against a 2.4 MHz Nyquist cannot cut at 3 kHz at all).
SSB_IF_RATE = 48_000


# Long enough for a ~150 Hz transition at the 48 kHz IF, so the opposite
# sideband and narrow CW neighbours are really rejected.
SSB_FILTER_TAPS = 1023


def _ssb_passband(mode: str, bandwidth_hz: int, low_cut_hz: int = 0) -> tuple[float, float]:
    """(centre, half-width) in Hz of the audio passband."""
    if mode == "cw":
        return CW_PITCH_HZ, bandwidth_hz / 2.0
    return low_cut_hz + bandwidth_hz / 2.0, bandwidth_hz / 2.0


def demodulate_ssb(
    iq: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    audio_rate: int = DEFAULT_AUDIO_RATE,
    sideband: str = "usb",
    bandwidth_hz: int = 3_000,
    low_cut_hz: int = 0,
    state: DemodState = _default_state,
) -> np.ndarray:
    # Channelize to a low IF first so the sideband filter operates at a rate
    # where it can actually be steep.
    samples, if_rate = _channelize(np.asarray(iq, dtype=np.complex64), sample_rate, SSB_IF_RATE, state=state)
    if sideband.lower() == "lsb":
        samples = np.conj(samples)
    # A real-tap lowpass passes +f and -f alike, so filtering at DC and taking
    # the real part received BOTH sidebands. Shift the wanted passband's centre
    # to DC, filter it there (one-sided selection), then shift it back.
    centre_hz, half_hz = _ssb_passband(sideband.lower(), bandwidth_hz, low_cut_hz)
    w = 2.0 * np.pi * centre_hz / if_rate
    osc = np.exp(1j * (state._ssb_phase + w * np.arange(samples.size, dtype=np.float64)))
    state._ssb_phase = float((state._ssb_phase + w * samples.size) % (2.0 * np.pi))
    taps = _lowpass(if_rate, half_hz, taps=SSB_FILTER_TAPS)
    narrow = _filter_complex_stateful(
        taps, (samples * np.conj(osc)).astype(np.complex64), state=state
    )
    state._last_if_power_db = _signal_power_db(narrow)
    filtered = narrow * osc
    audio_dec = _decimate(filtered.real.astype(np.float32), if_rate, audio_rate)
    return _agc(audio_dec, state=state)




def _frequency_shift(iq: np.ndarray, freq_offset_hz: float, sample_rate: int, state: DemodState = _default_state) -> np.ndarray:
    """Digitally down-convert the tuned signal to baseband.

    The hardware captures center_freq +/- sample_rate/2. The signal the user
    actually wants sits at ``freq_offset_hz`` from that centre. Multiplying by
    exp(-j*2*pi*offset/fs*n) slides that signal down to DC so the existing
    demod chain (which assumes the signal is at baseband) works unchanged.

    Phase is accumulated across blocks so there is no discontinuity at block
    boundaries; we also reset the running phase whenever the offset changes so
    a retune doesn't carry a stale phase.
    """
    if freq_offset_hz == 0.0 or iq.size == 0:
        # Reset the running phase/offset when returning to zero so a later
        # retune back to the same offset starts fresh instead of resuming a
        # stale phase (which caused a phase jump/click).
        if freq_offset_hz == 0.0:
            state._tune_phase = 0.0
            state._tune_offset_active = 0.0
        return iq
    if freq_offset_hz != state._tune_offset_active:
        state._tune_phase = 0.0
        state._tune_offset_active = freq_offset_hz
    n = np.arange(iq.size, dtype=np.float64)
    w = 2.0 * np.pi * (freq_offset_hz / float(sample_rate))
    phase = state._tune_phase + w * n
    mixer = np.exp(-1j * phase).astype(np.complex64)
    # Advance the running phase, wrapped to keep it bounded.
    state._tune_phase = float((state._tune_phase + w * iq.size) % (2.0 * np.pi))
    return (np.asarray(iq, dtype=np.complex64) * mixer).astype(np.complex64)


# ---------------------------------------------------------------------------
# Signal power measurement
# ---------------------------------------------------------------------------

def _signal_power_db(iq: np.ndarray) -> float:
    """RMS signal power in dBFS of complex IQ samples.

    Returns a float in dBFS (0 dBFS = full scale of the 8-bit ADC).
    This is the raw power of the channelized IF signal *before* demodulation,
    used by the squelch system and signal strength meter.
    """
    if iq.size == 0:
        return -160.0
    power = float(np.mean(np.real(iq) ** 2 + np.imag(iq) ** 2))
    eps = max(power, 1e-18)
    return float(10.0 * np.log10(eps))


# ---------------------------------------------------------------------------
# Squelch with hysteresis
# ---------------------------------------------------------------------------


def squelch(
    audio: np.ndarray,
    signal_power_db: float,
    threshold_db: float,
    hysteresis_db: float = 3.0,
    state: DemodState = _default_state,
) -> np.ndarray:
    """Apply squelch with hysteresis.

    When the signal power is above ``threshold_db`` the squelch OPENS
    (passes audio). Once open, it stays open until the signal drops more
    than ``hysteresis_db`` below the threshold (prevents rapid
    open/close chattering around the threshold).

    Args:
        audio: PCM audio samples to gate.
        signal_power_db: Current signal power in dBFS (from _signal_power_db).
        threshold_db: Squelch threshold in dBFS. Set to -200 to disable.
        hysteresis_db: Hysteresis window in dB. Default 3 dB.

    Returns:
        audio (gated to zero when squelch is closed) if threshold is valid,
        or the original audio unchanged if threshold is effectively disabled.
    """

    # Squelch disabled: always pass audio, keep state open.
    if threshold_db <= -150.0:
        state._squelch_open = True
        return audio

    if audio.size == 0:
        return audio

    # Hysteresis decision:
    #   Opening: signal must rise ABOVE threshold_db.
    #   Closing: signal must fall BELOW (threshold_db - hysteresis_db).
    if state._squelch_open:
        # Currently open: close only if signal drops below the hysteresis floor.
        if signal_power_db < (threshold_db - hysteresis_db):
            state._squelch_open = False
    else:
        # Currently closed: open only if signal rises above the threshold.
        if signal_power_db > threshold_db:
            state._squelch_open = True

    if not state._squelch_open:
        # Click-free close: ramp the first N samples from the last open
        # level down to silence (cross-block fade), remainder zeros.
        # This removes the open->closed discontinuity at the block boundary.
        out = np.zeros_like(audio)
        fade_len = min(240, audio.size)  # 5 ms at 48 kHz
        if fade_len > 0 and audio.size > 0:
            start = float(state._squelch_last)
            out[:fade_len] = np.linspace(start, 0.0, fade_len, dtype=np.float32)
        state._squelch_last = 0.0
        return out

    # Open: track tail for a future close, and fade in briefly if we just
    # re-opened (last == 0) so closed->open doesn't click either.
    if audio.size == 0:
        return audio
    if abs(float(state._squelch_last)) < 1e-9:
        fade_len = min(240, audio.size)
        if fade_len > 0:
            ramp = np.arange(fade_len, dtype=np.float32) / float(fade_len)
            audio = audio.copy()
            audio[:fade_len] *= ramp
    state._squelch_last = float(audio[-1]) if audio.size else 0.0
    return audio



def squelch_active(state: DemodState = _default_state) -> bool:
    """Return the current squelch open/closed state."""
    return state._squelch_open


def last_signal_power_db(state: DemodState = _default_state) -> float:
    """Return the most recently measured signal power in dBFS."""
    return state._last_signal_power_db


# ---------------------------------------------------------------------------
# Mute transient after DSP state reset — prevents clicks on zoom/rate change
# ---------------------------------------------------------------------------


def _apply_mute_ramp(audio: np.ndarray, state: DemodState = _default_state) -> np.ndarray:
    """Apply a fade-in gain ramp to suppress clicks after DSP state reset.

    The first ``ramp_len`` samples of the output are linearly faded in from
    silence to full gain. This masks the filter transient and phase
    discontinuity that happens when _reset_audio_dsp_state() clears all
    filter histories.

    Args:
        audio: PCM audio block (float32).
        ramp_len: Number of samples to fade in (default 240 = 5 ms at 48 kHz).

    Returns:
        Audio with the leading edge faded in.
    """
    if state._mute_ramp <= 0 or audio.size == 0:
        return audio

    fade = min(state._mute_ramp, audio.size)
    ramp = np.arange(fade, dtype=np.float32) / float(fade)
    audio[:fade] *= ramp
    state._mute_ramp -= fade
    return audio


# ---------------------------------------------------------------------------
# Demodulation dispatcher
# ---------------------------------------------------------------------------


def _channelizer_spec(sample_rate: int, target_if: int) -> tuple[int, int, list[tuple[int, np.ndarray]]]:
    """Return (if_rate, stages) matching _channelize()'s integer decimation."""
    if sample_rate <= target_if:
        return int(sample_rate), []
    decim = max(1, int(sample_rate // target_if))
    if decim <= 1:
        return int(sample_rate), []
    return int(sample_rate // decim), _decim_stages(decim)


def _build_native_chain(mode: str, sample_rate: int, audio_rate: int, bw: int, low_cut: int = 0):
    """Construct a Rust DemodChain with scipy-designed FIR taps."""
    if mode in ("usb", "lsb"):
        # For these the library uses the bandwidth only to place the passband:
        # its centre is half of it. The width comes from the filter below.
        chain = _native.NativeDemodChain(mode, sample_rate, audio_rate, bw + 2 * low_cut)
    else:
        chain = _native.NativeDemodChain(mode, sample_rate, audio_rate, bw)

    if mode == "wbfm":
        if_rate, stages = _channelizer_spec(sample_rate, WBFM_IF_RATE)
        for step, taps in stages:
            chain.add_channel_stage(step, taps)
        carson_bw = int(2 * (75000 + bw))
        pre_bw = max(50000, min(if_rate // 2 - 10000, carson_bw))
        pre_bw = min(pre_bw, 95_000)
        pre_taps = _lowpass(if_rate, pre_bw, taps=511) if pre_bw < if_rate // 2 - 5000 else None
        chain.set_pre_filter(pre_taps)
        audio_bw = max(1000, min(bw, if_rate // 2 - 1000))
        chain.set_audio_filter(_lowpass(if_rate, audio_bw))
        up, down = _resample_factors(if_rate, audio_rate)
        if if_rate == audio_rate:
            chain.set_resampler(1, 1, None)
        else:
            chain.set_resampler(up, down, _resample_taps(up, down))
    elif mode == "nfm":
        if_rate, stages = _channelizer_spec(sample_rate, NFM_IF_RATE)
        for step, taps in stages:
            chain.add_channel_stage(step, taps)
        chain.set_pre_filter(_lowpass(if_rate, bw / 2.0, taps=511))
        chain.set_audio_filter(_voice_taps(audio_rate))
        up, down = _resample_factors(if_rate, audio_rate)
        chain.set_resampler(up, down, None if up == down else _resample_taps(up, down))
    elif mode == "am":
        if_rate, stages = _channelizer_spec(sample_rate, AM_IF_RATE)
        for step, taps in stages:
            chain.add_channel_stage(step, taps)
        chain.set_pre_filter(_am_channel_taps(if_rate, bw))
        audio_bw = max(500, min(bw, audio_rate // 2 - 500))
        chain.set_audio_filter(_lowpass(audio_rate, audio_bw))
        up, down = _resample_factors(if_rate, audio_rate)
        if if_rate == audio_rate:
            chain.set_resampler(1, 1, None)
        else:
            chain.set_resampler(up, down, _resample_taps(up, down))
    else:
        if_rate, stages = _channelizer_spec(sample_rate, SSB_IF_RATE)
        for step, taps in stages:
            chain.add_channel_stage(step, taps)
        # SSB/CW: the chain shifts the passband centre to DC, applies this
        # half-width lowpass and shifts back (see demodulate_ssb).
        _centre_hz, half_hz = _ssb_passband(mode, bw)
        chain.set_pre_filter(_lowpass(if_rate, half_hz, taps=SSB_FILTER_TAPS))
        chain.set_audio_filter(None)
        up, down = _resample_factors(if_rate, audio_rate)
        if if_rate == audio_rate:
            chain.set_resampler(1, 1, None)
        else:
            chain.set_resampler(up, down, _resample_taps(up, down))
    return chain


def _demodulate_native(
    iq: np.ndarray,
    mode: str,
    *,
    sample_rate: int,
    audio_rate: int,
    freq_offset_hz: float,
    bw: int,
    low_cut: int,
    squelch_threshold: float,
    state: DemodState,
) -> np.ndarray:
    rate_changed = sample_rate != state._last_demod_rate
    if rate_changed:
        _reset_audio_dsp_state(state)
        state._last_demod_rate = sample_rate

    key = (mode, sample_rate, audio_rate, bw, low_cut)
    chain = state._native_chain
    if chain is None or state._native_chain_key != key:
        if chain is not None:
            try:
                chain.close()
            except Exception:
                pass
            chain = None
        chain = _build_native_chain(mode, sample_rate, audio_rate, bw, low_cut)
        state._native_chain = chain
        state._native_chain_key = key
        # Rate change -> long mute ramp (startup/filter transient); mode or
        # bandwidth change at the same rate -> short ramp to mask the swap.
        ramp = 0.060 if rate_changed else 0.005
        chain.set_mute_ramp(int(ramp * max(audio_rate, 1)))

    iq_arr = np.asarray(iq, dtype=np.complex64)
    max_out = int(iq_arr.size * audio_rate / max(1, sample_rate)) + 512
    pcm = chain.process(iq_arr, float(freq_offset_hz), float(squelch_threshold), max_out)

    state._last_if_power_db = chain.last_if_power_db
    state._last_signal_power_db = state._last_if_power_db
    state._squelch_open = chain.squelch_open
    state._last_tune_offset = freq_offset_hz
    return pcm


_DEFAULT_BW = {
    "wbfm": 15_000, "nfm": 12_500, "am": 5_000, "usb": 3_000, "lsb": 3_000, "cw": 500,
}


def demodulate(
    iq: np.ndarray,
    mode: str,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    audio_rate: int = DEFAULT_AUDIO_RATE,
    freq_offset_hz: float = 0.0,
    bandwidth_hz: int | None = None,
    squelch_threshold: float = -200.0,
    state: DemodState = _default_state,
    low_cut_hz: int = 0,
) -> np.ndarray:
    mode = mode.lower()
    low_cut = int(low_cut_hz) if mode in ("usb", "lsb") else 0
    if mode not in _DEFAULT_BW:
        raise ValueError(f"unsupported demodulation mode: {mode}")

    if _USE_NATIVE:
        if bandwidth_hz is None:
            bw = _DEFAULT_BW[mode]
        else:
            bw = int(bandwidth_hz)
        return _demodulate_native(
            iq, mode,
            sample_rate=int(sample_rate),
            audio_rate=int(audio_rate),
            freq_offset_hz=float(freq_offset_hz),
            bw=bw,
            low_cut=low_cut,
            squelch_threshold=float(squelch_threshold),
            state=state,
        )

    if sample_rate != state._last_demod_rate:
        _reset_audio_dsp_state(state)
        state._last_demod_rate = sample_rate
        # Start mute ramp to suppress filter startup transient AND any stale IQ
        # block that was captured at the old rate (ring.clear() catches most, but
        # a race can leave one block). Scaled to ~60 ms at the current audio rate,
        # which covers one full block at the worst case (0.25 MHz → ~262 ms block,
        # but the per-block delivery is pipelined so ~60 ms is safe without audible
        # silence gaps).
        state._mute_ramp = int(0.060 * max(audio_rate, 1))
    elif freq_offset_hz != state._last_tune_offset:
        # Every click-to-tune changes the offset. Even a small nearby click
        # means the current IQ block was captured at the OLD offset -- stale
        # data that would produce a brief burst of wrong-frequency audio.
        # Always apply a mute ramp; scale by how far we moved.
        if abs(freq_offset_hz - state._last_tune_offset) > 50_000:
            # Big retune/zoom-induced jump while rate stayed the same:
            # clear AGC / FM leveller so the new signal doesn't inherit
            # pumping or level from the previous one.
            state._agc_level = 1e-3
            state._agc_gain = 1.0
            state._fm_level = 0.25
            state._mute_ramp = int(0.010 * max(audio_rate, 1))  # ~10 ms
        else:
            # Small nearby click: short 5 ms ramp masks the stale-block
            # blurp without audible silence.
            state._mute_ramp = int(0.005 * max(audio_rate, 1))  # ~5 ms

    state._last_tune_offset = freq_offset_hz

    # Slide the tuned signal down to baseband before demodulating. When the
    # user clicks off-centre on the waterfall the band stays put, so the signal
    # is no longer at DC -- this shift brings it there. For CW we offset the
    # shift by -CW_PITCH_HZ so the carrier lands at +CW_PITCH_HZ in the USB
    # passband and is heard as a tone.
    shift_offset_hz = freq_offset_hz - CW_PITCH_HZ if mode == "cw" else freq_offset_hz
    iq_shifted = _frequency_shift(
        np.asarray(iq, dtype=np.complex64), shift_offset_hz, sample_rate, state=state
    )

    # Each demod function sets _last_if_power_db from its channelized IF
    # (zoom-independent reading). The line below was a dead store — always
    # immediately overwritten by the demod's own measurement. Removed.

    # Resolve bandwidth: use mode defaults if not specified.
    if bandwidth_hz is None:
        bw = _DEFAULT_BW[mode]
    else:
        bw = int(bandwidth_hz)

    if mode == "wbfm":
        pcm = demodulate_wbfm(
            iq_shifted, sample_rate=sample_rate, audio_rate=audio_rate, bandwidth_hz=bw, state=state
        )
    elif mode == "nfm":
        pcm = demodulate_nfm(
            iq_shifted, sample_rate=sample_rate, audio_rate=audio_rate, bandwidth_hz=bw, state=state
        )
    elif mode == "am":
        pcm = demodulate_am(
            iq_shifted, sample_rate=sample_rate, audio_rate=audio_rate, bandwidth_hz=bw, state=state
        )
    elif mode in {"usb", "lsb", "cw"}:
        pcm = demodulate_ssb(
            iq_shifted,
            sample_rate=sample_rate,
            audio_rate=audio_rate,
            sideband=mode,
            bandwidth_hz=bw,
            low_cut_hz=low_cut,
            state=state,
        )
    else:
        raise ValueError(f"unsupported demodulation mode: {mode}")

    # Use the channelized IF power (set inside each demod function). This is
    # zoom-independent: it reflects power within the actual demod bandwidth,
    # not the full captured band, so the signal meter isn't misleading.
    state._last_signal_power_db = state._last_if_power_db

    # Apply mute ramp to suppress DSP reset clicks
    pcm = _apply_mute_ramp(pcm, state=state)

    # Apply squelch using the zoom-independent IF signal power
    pcm = squelch(pcm, state._last_signal_power_db, float(squelch_threshold), state=state)

    return pcm

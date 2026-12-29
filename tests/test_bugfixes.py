"""Regression tests for reception, tuner and session bugs."""
import numpy as np
import pytest

from backend import dsp
from backend.capture import IQRingBuffer, RtlSdrCaptureSource
from backend.config import Settings
from backend.pipeline import MAX_IDLE_SESSIONS, SdrPipeline
from backend.state import RadioConfig, RadioState

FS = 2_400_000
BLOCK = 65_536

BACKENDS = [
    False,
    pytest.param(
        True,
        marks=pytest.mark.skipif(not dsp._native.AVAILABLE, reason="native DSP not built"),
    ),
]


def _tone(freq, n):
    return np.exp(2j * np.pi * ((freq / FS) * n % 1.0))


def _audio_level(monkeypatch, native, iq, mode, bw, *freqs):
    """Demodulate in capture-size blocks; return the level (dB) of audio tones."""
    monkeypatch.setattr(dsp, "_USE_NATIVE", native)
    state = dsp.DemodState()
    pcm = np.concatenate([
        dsp.demodulate(
            iq[i : i + BLOCK], mode, sample_rate=FS,
            freq_offset_hz=100_000.0, bandwidth_hz=bw, state=state,
        )
        for i in range(0, iq.size, BLOCK)
    ])
    tail = pcm[pcm.size // 2 :]
    spec = np.abs(np.fft.rfft(tail * np.hanning(tail.size)))
    levels = []
    for f in freqs:
        k = int(round(f * tail.size / 48_000))
        levels.append(20 * np.log10(spec[k - 3 : k + 4].max() + 1e-12))
    return levels


@pytest.mark.parametrize("native", BACKENDS)
@pytest.mark.parametrize("mode,sign", [("usb", 1), ("lsb", -1)])
def test_ssb_rejects_opposite_sideband(monkeypatch, native, mode, sign):
    n = np.arange(BLOCK * 30)
    iq = 0.1 * _tone(100_000 + sign * 1000, n) + 0.1 * _tone(100_000 - sign * 1700, n)
    wanted, image = _audio_level(monkeypatch, native, iq.astype(np.complex64), mode, 3000, 1000, 1700)
    assert wanted - image > 45


@pytest.mark.parametrize("native", BACKENDS)
def test_cw_bandwidth_rejects_nearby_carrier(monkeypatch, native):
    n = np.arange(BLOCK * 30)
    iq = 0.1 * _tone(100_000, n) + 0.1 * _tone(100_000 - 300, n)
    wanted, other = _audio_level(monkeypatch, native, iq.astype(np.complex64), "cw", 100, 700, 400)
    assert wanted - other > 40


@pytest.mark.parametrize("native", BACKENDS)
def test_am_rejects_stronger_adjacent_station(monkeypatch, native):
    n = np.arange(BLOCK * 30)
    wanted = 0.05 * (1 + 0.5 * np.sin(2 * np.pi * 1000 * n / FS)) * _tone(100_000, n)
    neighbour = 0.2 * (1 + 0.5 * np.sin(2 * np.pi * 400 * n / FS)) * _tone(109_000, n)
    iq = (wanted + neighbour).astype(np.complex64)
    a, b = _audio_level(monkeypatch, native, iq, "am", 4000, 1000, 400)
    assert a - b > 40


@pytest.mark.parametrize("zoom", [8.0, 10.7, 64.0])
def test_zoom_keeps_carrier_narrow_off_centre(zoom):
    pan = 0.6234
    freq = (pan - 0.5) * FS + 0.3 * FS / zoom  # well away from the slice centre
    state = dsp.DemodState()
    for i in range(70):
        n = np.arange(i * BLOCK, (i + 1) * BLOCK)
        bins, centre, rate = dsp.compute_waterfall_zoom(
            (0.1 * _tone(freq, n)).astype(np.complex64), 32_768, FS, 0.0,
            zoom=zoom, pan=pan, state=state,
        )
    strong = np.flatnonzero(bins > bins.max() - 40)
    assert strong[-1] - strong[0] <= 6  # Blackman-Harris main lobe
    shown = centre + (int(bins.argmax()) / bins.size - 0.5) * rate
    assert abs(shown - freq) < 3 * rate / bins.size


def test_zoom_resampler_is_independent_of_block_size():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(40_000) + 1j * rng.standard_normal(40_000)).astype(np.complex64)
    for up, down in ((1, 64), (3, 32), (205, 256)):
        whole = dsp._resample_zoom_stateful(x, up, down, dsp.DemodState())
        state = dsp.DemodState()
        cuts = [0, 7, 1000, 1001, 20_011, 40_000]
        parts = [dsp._resample_zoom_stateful(x[a:b], up, down, state) for a, b in zip(cuts, cuts[1:])]
        joined = np.concatenate(parts)
        assert joined.size == whole.size == -(-x.size * up // down)
        assert np.allclose(joined, whole, atol=1e-5)


def _state(rate=FS):
    return RadioState(RadioConfig(center_freq=100_000_000, sample_rate=rate, gain="30"))


def test_visible_window_never_leaves_captured_band():
    state = _state()
    state.set_tune_offset(-1_050_000)
    for kwargs in ({"zoom": 32}, {"zoom": 2}, {"pan": 0.0}, {"zoom": 1.3, "pan": 1.0}):
        state.set_view(**kwargs)
        zoom, pan = state.view
        assert 0.5 / zoom - 1e-9 <= pan <= 1 - 0.5 / zoom + 1e-9


@pytest.mark.parametrize("rate", [1_024_000, 1_200_000, 2_400_000])
def test_view_message_keeps_configured_sample_rate(rate):
    state = _state(rate)
    for zoom in (1, 5, 64, 1):
        state.set_view(zoom=zoom)
        assert state.snapshot().sample_rate == rate
        assert state.view[0] == zoom


def test_ppm_is_programmed_once_and_can_return_to_zero():
    calls = []

    class Lib:
        def __getattr__(self, name):
            def call(_dev, *args):
                if name == "rtlsdr_set_freq_correction":
                    calls.append(args[0])
                return 0
            return call

    class Sdr:
        dev_p = 1

        @property
        def freq_correction(self):
            return 0

        @freq_correction.setter
        def freq_correction(self, _value):
            raise AssertionError("pyrtlsdr setter closes the device on error")

    state = _state()
    source = RtlSdrCaptureSource(IQRingBuffer(2, 16), state, Settings(source="sim"))
    source._sdr, source._lib = Sdr(), Lib()
    state.update(ppm=5)
    source._configure()
    state.update(center_freq=101_000_000)
    source._configure()
    state.update(ppm=0)
    source._configure()
    assert calls == [5, 0]


def test_sessions_survive_reconnect_but_do_not_pile_up():
    pipeline = SdrPipeline(Settings(source="sim"))
    pipeline.register_client("me")
    pipeline.get_session("me").mode = "am"
    pipeline.unregister_client("me")
    pipeline.register_client("me")
    assert pipeline.get_session("me").mode == "am"

    for i in range(50):
        pipeline.status_for(f"poll-{i}")
    assert set(pipeline.sessions) == {"me"}

    for i in range(MAX_IDLE_SESSIONS + 50):
        pipeline.get_session(f"idle-{i}")
    assert len(pipeline.sessions) <= MAX_IDLE_SESSIONS + 1
    assert "me" in pipeline.sessions

    pipeline.unregister_client("me")
    pipeline.sessions["me"].last_seen -= 10_000
    pipeline._purge_idle_sessions()
    assert "me" not in pipeline.sessions


def test_auto_source_uses_working_dongle(monkeypatch):
    import sys
    import types

    from backend.capture import build_capture_source

    class RtlSdr:  # pyrtlsdr's class has no get_device_count()
        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "rtlsdr", types.SimpleNamespace(RtlSdr=RtlSdr))
    source = build_capture_source(IQRingBuffer(2, 16), _state(), Settings(source="auto"))
    assert source.name == "rtl-sdr"

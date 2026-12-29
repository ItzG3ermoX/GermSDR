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
    assert strong[-1] - strong[0] <= 28  # Blackman-Harris main lobe: < 2 px of 1900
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


def _fake_librtlsdr(monkeypatch, state, source_kwargs=None):
    """RtlSdrCaptureSource wired to an in-memory dongle with a slow tuner."""
    import sys
    import threading
    import time
    import types

    hw = types.SimpleNamespace(freq=0, closed=0, starts=0)

    class Lib:
        run = False

        def rtlsdr_cancel_async(self, _dev):
            if not self.run:
                return -2  # like librtlsdr before streaming has started
            self.run = False
            return 0

        def __getattr__(self, name):
            return lambda *a: 0

    lib = Lib()

    class RtlSdr:
        dev_p = 1
        sample_rate = 0

        @property
        def center_freq(self):
            return hw.freq

        @center_freq.setter
        def center_freq(self, value):
            time.sleep(0.12)
            hw.freq = value

        def read_samples_async(self, callback, size):
            time.sleep(0.08)  # USB transfers are being set up
            hw.starts += 1
            lib.run = True
            while lib.run:
                time.sleep(0.01)
                callback(np.zeros(size, dtype=np.complex64))

        def close(self):
            hw.closed += 1

    module = types.ModuleType("rtlsdr")
    module.RtlSdr = RtlSdr
    module.librtlsdr = lib
    monkeypatch.setitem(sys.modules, "rtlsdr", module)
    monkeypatch.setitem(sys.modules, "rtlsdr.librtlsdr", lib)
    source = RtlSdrCaptureSource(IQRingBuffer(4, 512), state, Settings(source="sim", block_size=512))
    return source, hw


def test_retune_during_reconfigure_is_not_lost(monkeypatch):
    import time

    state = _state()
    source, hw = _fake_librtlsdr(monkeypatch, state)
    source.start()
    try:
        time.sleep(0.5)
        for i, gap in enumerate((0.01, 0.06, 0.1, 0.15, 0.2)):
            state.update(center_freq=200_000_000 + i * 10_000_000)
            time.sleep(gap)
            state.update(center_freq=205_000_000 + i * 10_000_000)
            time.sleep(0.9)
            assert hw.freq == state.snapshot().center_freq, f"gap {gap}"
            assert source.healthy
        assert hw.closed == 0, "a normal retune must not close the dongle"
    finally:
        source.stop()


@pytest.mark.parametrize("ppm", [float("inf"), float("nan"), 1e9])
def test_absurd_ppm_is_rejected(ppm):
    state = _state()
    with pytest.raises(ValueError):
        state.update(ppm=ppm)
    assert state.snapshot().ppm == 0
    with pytest.raises(ValueError):
        Settings(source="sim", ppm=ppm)


def test_dsp_failure_does_not_stop_the_server():
    import asyncio

    async def scenario():
        pipeline = SdrPipeline(Settings(source="sim"))
        await pipeline.start()
        try:
            for cid in ("bad", "good"):
                pipeline.register_client(cid)
            _hub, bad = pipeline.subscribe_client_audio("bad")
            _hub, good = pipeline.subscribe_client_audio("good")
            rows = pipeline.waterfall.subscribe()
            pipeline.get_session("bad").demod_bw = "broken"
            await asyncio.wait_for(good.get(), 5)
            assert bad.empty()
            # A failure outside one listener's audio: the whole loop restarts.
            view = pipeline.state._view
            real, view.pan = view.pan, None
            view.zoom = 2.0
            await asyncio.sleep(0.3)
            view.pan = real
            pipeline.get_session("bad").demod_bw = 15_000
            for queue in (bad, good, rows):
                while not queue.empty():
                    queue.get_nowait()
                await asyncio.wait_for(queue.get(), 5)
            assert pipeline.running
            pipeline._task.cancel()
            await asyncio.sleep(0.05)
            assert not pipeline.running
        finally:
            await pipeline.stop()

    asyncio.run(scenario())


def _blocks(iq, mode, bw):
    state = dsp.DemodState()
    return [
        dsp.demodulate(iq[i : i + BLOCK], mode, sample_rate=FS, bandwidth_hz=bw, state=state)
        for i in range(0, iq.size, BLOCK)
    ]


@pytest.mark.parametrize("native", BACKENDS)
@pytest.mark.parametrize("mode", ["am", "usb"])
def test_station_after_silence_is_not_clipped(monkeypatch, native, mode):
    monkeypatch.setattr(dsp, "_USE_NATIVE", native)
    n = np.arange(BLOCK * 30)
    rng = np.random.default_rng(1)
    noise = 0.002 * (rng.standard_normal(n.size) + 1j * rng.standard_normal(n.size))
    signal = _tone(1000, n) if mode == "usb" else 1 + 0.5 * np.sin(2 * np.pi * 1000 * n / FS)
    signal = 0.3 * signal * (n > BLOCK * 15.4)
    pcm = np.concatenate(_blocks((signal + noise).astype(np.complex64), mode, 3000))
    assert np.abs(pcm).max() <= 0.96
    assert 0.15 < pcm[-20_000:].std() < 0.45


@pytest.mark.parametrize("native", BACKENDS)
def test_am_low_notes_are_clean(monkeypatch, native):
    monkeypatch.setattr(dsp, "_USE_NATIVE", native)
    n = np.arange(BLOCK * 60)
    iq = (0.1 * (1 + 0.8 * np.sin(2 * np.pi * 60 * n / FS))).astype(np.complex64)
    pcm = np.concatenate(_blocks(iq, "am", 5000))[24_000:]
    power = np.abs(np.fft.rfft(pcm * np.blackman(pcm.size))) ** 2
    k = int(round(60 * pcm.size / 48_000))
    tone = power[k - 6 : k + 7].sum()
    assert np.sqrt((power.sum() - tone) / tone) < 0.04


@pytest.mark.parametrize("rate", [1_024_000, 2_000_000, 2_048_000, 2_400_000, 2_560_000, 3_200_000])
@pytest.mark.parametrize("target", [300_000, 48_000])
def test_resampler_stays_small_and_accurate(rate, target):
    if_rate, _stages = dsp._channelizer_spec(rate, target)
    up, down = dsp._resample_factors(if_rate, 48_000)
    assert max(up, down) <= 1024
    true_if = rate / (rate // target)
    assert abs(true_if * up / down / 48_000 - 1) < 50e-6


def test_block_size_is_rounded_to_usb_packets(monkeypatch):
    monkeypatch.setenv("SDR_BLOCK", "50000")
    with pytest.warns(UserWarning, match="SDR_BLOCK"):
        assert Settings.from_env().block_size == 50_176
    with pytest.raises(ValueError):
        Settings(source="sim", block_size=50_000)


def test_malformed_view_messages_do_not_drop_or_leak_the_client():
    import time

    from fastapi.testclient import TestClient

    from backend.server import create_app

    app = create_app(Settings(source="sim"))
    with TestClient(app) as client:
        pipeline = app.state.pipeline
        with client.websocket_connect("/ws/waterfall?cid=a") as ws:
            for text in ('{"zoom":1' + "0" * 400 + "}", '{"zoom":[1]}', '{"pan":"x"}', "[1]", "nonsense"):
                ws.send_text(text)
            ws.send_text('{"zoom":4}')
            deadline = time.monotonic() + 5
            while pipeline.get_session("a").view.zoom != 4 and time.monotonic() < deadline:
                ws.receive_bytes()
            assert pipeline.get_session("a").view.zoom == 4
        deadline = time.monotonic() + 5
        while pipeline.waterfall_client_count and time.monotonic() < deadline:
            time.sleep(0.02)
        assert pipeline.waterfall_client_count == 0
        assert pipeline.unique_client_count == 0

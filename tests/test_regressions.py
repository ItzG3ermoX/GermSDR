import sys
import threading
import time
import types

import numpy as np
import pytest

from backend.config import Settings
from backend.dsp import (
    DemodState,
    _frequency_shift,
    _hi_res_bins,
    compute_waterfall_zoom,
)
from backend.state import RadioConfig, RadioState


def test_hi_res_bins_upscale_fills_all_display_bins():
    # Regression: early accumulator fill produces nfft < out_size. The old
    # linspace grouping collapsed duplicate indices and left most display bins
    # at the -160 floor (sparse/blank waterfall columns).
    n = 1024
    t = np.arange(n)
    iq = np.exp(2j * np.pi * 0.1234 * t).astype(np.complex64)
    bins = _hi_res_bins(iq, 4096)
    assert bins.shape == (4096,)
    assert np.isfinite(bins).all()
    assert int(np.count_nonzero(bins > -159.0)) == 4096


def test_compute_waterfall_zoom_early_fill_has_no_blank_bins():
    ds = DemodState()
    sample_rate = 2_400_000
    n = np.arange(65_536)
    rng = np.random.default_rng(1)
    iq = (
        np.exp(2j * np.pi * 150_000 * n / sample_rate)
        + 0.05 * (rng.standard_normal(n.size) + 1j * rng.standard_normal(n.size))
    ).astype(np.complex64)
    bins, _center, _rate = compute_waterfall_zoom(
        iq, 32_768, sample_rate, 100_000_000, zoom=4.0, pan=0.5, state=ds
    )
    assert bins.shape == (32_768,)
    assert int(np.count_nonzero(bins > -159.0)) == 32_768


@pytest.mark.parametrize("bad_fft", [0, 1000, 65_536, 70_000])
def test_settings_rejects_invalid_fft_size(bad_fft):
    with pytest.raises(ValueError):
        Settings(fft_size=bad_fft)


def test_gain_auto_is_normalised():
    state = RadioState(
        RadioConfig(center_freq=100_000_000, sample_rate=2_400_000, gain="auto")
    )
    state.update(gain="AUTO")
    assert state.snapshot().gain == "auto"
    state.update(gain="-1")
    assert state.snapshot().gain == "auto"
    state.update(gain=30)
    assert state.snapshot().gain == "30"


def test_frequency_shift_resets_phase_when_returning_to_zero():
    state = DemodState()
    iq = np.ones(32, dtype=np.complex64)
    _frequency_shift(iq, 1_000.0, 48_000, state=state)
    assert state._tune_phase != 0.0
    _frequency_shift(iq, 0.0, 48_000, state=state)
    assert state._tune_phase == 0.0
    assert state._tune_offset_active == 0.0


def test_health_and_malformed_waterfall_view_message():
    from fastapi.testclient import TestClient

    from backend.server import create_app

    app = create_app(Settings(source="sim"))
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["ok"] is True
        assert body["running"] is True

        with client.websocket_connect("/ws/waterfall") as ws:
            # Non-object JSON must not kill the view listener.
            ws.send_text("[1, 2, 3]")
            ws.send_text('"not-an-object"')
            ws.send_text('{"zoom": 1}')
            frame = ws.receive_bytes()
            assert isinstance(frame, bytes)
            assert len(frame) > 20


def test_tuner_range_covers_v4_hf_to_l_band():
    state = RadioState(
        RadioConfig(center_freq=100_000_000, sample_rate=2_400_000, gain="auto")
    )
    # RTL-SDR Blog V4: 0.5 MHz .. 1.75 GHz.
    assert state.update(center_freq=500_000).center_freq == 500_000
    assert state.update(center_freq=7_100_000).center_freq == 7_100_000
    assert state.update(center_freq=1_750_000_000).center_freq == 1_750_000_000
    with pytest.raises(ValueError):
        state.update(center_freq=499_999)
    with pytest.raises(ValueError):
        state.update(center_freq=1_750_000_001)


def test_unique_client_counting():
    from backend.pipeline import SdrPipeline

    pipeline = SdrPipeline(Settings(source="sim"))
    assert pipeline.status["total_clients"] == 0
    # One browser opens waterfall + audio with the same client id -> 1 client.
    pipeline.register_client("tab-1")
    pipeline.register_client("tab-1")
    assert pipeline.unique_client_count == 1
    assert pipeline.status["total_clients"] == 1
    # A second browser is a second client.
    pipeline.register_client("tab-2")
    assert pipeline.status["total_clients"] == 2
    pipeline.unregister_client("tab-1")
    assert pipeline.status["total_clients"] == 2  # tab-1's audio socket still open
    pipeline.unregister_client("tab-1")
    assert pipeline.status["total_clients"] == 1
    pipeline.unregister_client("tab-2")
    assert pipeline.status["total_clients"] == 0
    # Unregistering an unknown id must not go negative or crash.
    pipeline.unregister_client("unknown")
    assert pipeline.status["total_clients"] == 0


def test_cw_mode_produces_700hz_bfo_tone(monkeypatch):
    from backend import dsp

    sample_rate = 2_400_000
    n = np.arange(sample_rate // 10)
    iq = np.exp(2j * np.pi * 30_000 * n / sample_rate).astype(np.complex64)
    for use_native in (False, True):
        monkeypatch.setattr(dsp, "_USE_NATIVE", use_native)
        state = dsp.DemodState()
        pcm = dsp.demodulate(
            iq, "cw", sample_rate=sample_rate, audio_rate=48_000,
            freq_offset_hz=30_000, bandwidth_hz=500, state=state,
        )
        tail = pcm[pcm.size // 2:]
        spec = np.abs(np.fft.rfft(tail * np.hanning(tail.size)))
        freqs = np.fft.rfftfreq(tail.size, 1.0 / 48_000)
        peak_hz = float(freqs[int(np.argmax(spec))])
        assert abs(peak_hz - 700.0) < 30.0
        assert float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))) > 0.1


def test_per_client_tuning_api():
    from fastapi.testclient import TestClient

    from backend.server import create_app

    app = create_app(Settings(source="sim"))
    with TestClient(app) as client:
        # Client A listens in-band at +100 kHz in AM.
        a = client.post(
            "/api/tune?cid=client-a",
            json={"freq": 100_900_000, "mode": "am", "demod_bw": 5_000},
        ).json()
        assert a["ok"]
        assert a["recentered"] is False
        assert a["tune_offset"] == 100_000
        assert a["tuned_freq"] == 100_900_000
        assert a["config"]["center_freq"] == 100_800_000
        assert a["config"]["mode"] == "am"
        assert a["config"]["demod_bw"] == 5_000

        # Client B is unaffected: still at band centre in the default mode.
        b = client.get("/api/status?cid=client-b").json()
        assert b["tuned_freq"] == 100_800_000
        assert b["tune_offset"] == 0.0
        assert b["config"]["mode"] == "wbfm"
        assert b["config"]["demod_bw"] == 15_000

        # Client B tunes itself -100 kHz in USB (default bandwidth 3 kHz).
        b_tune = client.post(
            "/api/tune?cid=client-b", json={"freq": 100_700_000, "mode": "usb"}
        ).json()
        assert b_tune["tuned_freq"] == 100_700_000
        assert b_tune["tune_offset"] == -100_000
        assert b_tune["config"]["demod_bw"] == 3_000

        # A still has its own offset/mode.
        a_status = client.get("/api/status?cid=client-a").json()
        assert a_status["tuned_freq"] == 100_900_000
        assert a_status["config"]["mode"] == "am"

        # WBFM preset max is now a truthful 15 kHz (not 250 kHz).
        presets = a_status["bandwidth_presets"]
        assert presets["wbfm"]["max"] == 15_000
        clamped = client.post(
            "/api/tune?cid=client-a", json={"mode": "wbfm", "demod_bw": 250_000}
        ).json()
        assert clamped["config"]["demod_bw"] == 15_000

        # Out-of-band retune by A moves the shared hardware centre; B's offset
        # resets to 0 but B keeps its own mode.
        c = client.post("/api/tune?cid=client-a", json={"freq": 90_000_000}).json()
        assert c["recentered"] is True
        assert c["config"]["center_freq"] == 90_000_000
        assert c["tune_offset"] == 0.0
        b_after = client.get("/api/status?cid=client-b").json()
        assert b_after["config"]["center_freq"] == 90_000_000
        assert b_after["tune_offset"] == 0.0
        assert b_after["config"]["mode"] == "usb"
        a_after = client.get("/api/status?cid=client-a").json()
        assert a_after["tune_offset"] == 0.0
        assert a_after["config"]["mode"] == "wbfm"


def test_rtl_capture_retries_initial_open(monkeypatch):
    from backend.capture import IQRingBuffer, RtlSdrCaptureSource

    attempts = {"opens": 0}

    class FakeSdr:
        def __init__(self):
            attempts["opens"] += 1
            if attempts["opens"] == 1:
                raise RuntimeError("device busy")
            self.dev_p = object()
            self.sample_rate = 0
            self.center_freq = 0
            self.freq_correction = 0
            self._cancel = threading.Event()

        def read_samples_async(self, callback, num_samples):
            while self.dev_p is not None and not self._cancel.is_set():
                callback(np.zeros(num_samples, dtype=np.complex64), None)
                time.sleep(0.01)

        def cancel_read_async(self):
            self._cancel.set()
            return 0

        def close(self):
            self._cancel.set()
            self.dev_p = None

    fake_module = types.ModuleType("rtlsdr")
    fake_module.RtlSdr = FakeSdr
    monkeypatch.setitem(sys.modules, "rtlsdr", fake_module)
    monkeypatch.setitem(sys.modules, "rtlsdr.librtlsdr", None)

    settings = Settings(source="rtl", block_size=1024)
    state = RadioState(
        RadioConfig(center_freq=100_000_000, sample_rate=2_400_000, gain="auto")
    )
    ring = IQRingBuffer(4, 1024)
    source = RtlSdrCaptureSource(ring, state, settings)
    source._retry_delay = 0.01
    source.start()
    try:
        deadline = time.time() + 2.0
        while time.time() < deadline and not source.healthy:
            time.sleep(0.01)
        assert source.healthy is True
        assert attempts["opens"] >= 2
    finally:
        source.stop()

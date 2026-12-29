"""Parity tests: native Rust DSP kernels vs the pure Python/SciPy fallback."""
import numpy as np
import pytest

from backend import dsp, native

pytestmark = pytest.mark.skipif(
    not native.AVAILABLE, reason="native Rust DSP library not built/loadable"
)


def test_native_spectrum_matches_python(monkeypatch):
    rng = np.random.default_rng(0)
    iq = (rng.standard_normal(65_536) + 1j * rng.standard_normal(65_536)).astype(np.complex64)

    monkeypatch.setattr(dsp, "_USE_NATIVE", False)
    py_bins = dsp.compute_waterfall(iq, 4096)
    monkeypatch.setattr(dsp, "_USE_NATIVE", True)
    native_bins = dsp.compute_waterfall(iq, 4096)

    assert native_bins.dtype == np.float32
    assert native_bins.shape == (4096,)
    assert np.allclose(native_bins, py_bins, atol=0.02)


def test_native_fir_filters_match_python(monkeypatch):
    rng = np.random.default_rng(1)
    taps_c = dsp._decim_lowpass(2, 129)
    data_c = (rng.standard_normal(8192) + 1j * rng.standard_normal(8192)).astype(np.complex64)
    taps_r = dsp._decim_lowpass(8, 129)
    data_r = rng.standard_normal(8192).astype(np.float32)

    monkeypatch.setattr(dsp, "_USE_NATIVE", False)
    py_state = dsp.DemodState()
    py_c = np.concatenate([
        dsp._filter_complex_stateful(taps_c, data_c[:4000], py_state),
        dsp._filter_complex_stateful(taps_c, data_c[4000:], py_state),
    ])
    py_r = np.concatenate([
        dsp._lfilter_stateful(taps_r, data_r[:4000], py_state),
        dsp._lfilter_stateful(taps_r, data_r[4000:], py_state),
    ])

    monkeypatch.setattr(dsp, "_USE_NATIVE", True)
    native_state = dsp.DemodState()
    native_c = np.concatenate([
        dsp._filter_complex_stateful(taps_c, data_c[:4000], native_state),
        dsp._filter_complex_stateful(taps_c, data_c[4000:], native_state),
    ])
    native_r = np.concatenate([
        dsp._lfilter_stateful(taps_r, data_r[:4000], native_state),
        dsp._lfilter_stateful(taps_r, data_r[4000:], native_state),
    ])

    assert np.allclose(native_c, py_c, atol=1e-4)
    assert np.allclose(native_r, py_r, atol=1e-4)


@pytest.mark.parametrize("decim", [3, 8, 25, 50])
def test_native_decimator_matches_python(monkeypatch, decim):
    rng = np.random.default_rng(decim)
    iq = (rng.standard_normal(131_072) + 1j * rng.standard_normal(131_072)).astype(np.complex64)

    monkeypatch.setattr(dsp, "_USE_NATIVE", False)
    py_state = dsp.DemodState()
    py_out = np.concatenate([
        dsp._decimate_complex_stateful(iq[:65_536], decim, py_state),
        dsp._decimate_complex_stateful(iq[65_536:], decim, py_state),
    ])

    monkeypatch.setattr(dsp, "_USE_NATIVE", True)
    native_state = dsp.DemodState()
    native_out = np.concatenate([
        dsp._decimate_complex_stateful(iq[:65_536], decim, native_state),
        dsp._decimate_complex_stateful(iq[65_536:], decim, native_state),
    ])

    assert native_out.shape == py_out.shape
    assert np.allclose(native_out, py_out, atol=1e-4)


def test_native_hi_res_bins_match_python(monkeypatch):
    rng = np.random.default_rng(7)
    iq = (rng.standard_normal(65_536) + 1j * rng.standard_normal(65_536)).astype(np.complex64)

    monkeypatch.setattr(dsp, "_USE_NATIVE", False)
    py_bins = dsp._hi_res_bins(iq, 4096)
    monkeypatch.setattr(dsp, "_USE_NATIVE", True)
    native_bins = dsp._hi_res_bins(iq, 4096)

    assert native_bins.shape == (4096,)
    assert np.allclose(native_bins, py_bins, atol=0.02)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64))))) if x.size else 0.0


@pytest.mark.parametrize(
    "mode,offset,make_iq",
    [
        ("am", 50_000, lambda n, sr: (1.0 + 0.5 * np.sin(2 * np.pi * 1000 * n / sr)) * np.exp(2j * np.pi * 50_000 * n / sr)),
        ("usb", 30_000, lambda n, sr: np.exp(2j * np.pi * (30_000 + 1200) * n / sr)),
        ("lsb", 30_000, lambda n, sr: np.exp(2j * np.pi * (30_000 - 900) * n / sr)),
        ("cw", 30_000, lambda n, sr: np.exp(2j * np.pi * 30_000 * n / sr)),
    ],
)
def test_native_demod_chain_matches_python_am_ssb(monkeypatch, mode, offset, make_iq):
    sample_rate = 2_400_000
    n = np.arange(sample_rate // 10)
    iq = make_iq(n, sample_rate).astype(np.complex64)

    outputs = {}
    powers = {}
    for use_native in (False, True):
        monkeypatch.setattr(dsp, "_USE_NATIVE", use_native)
        state = dsp.DemodState()
        outputs[use_native] = dsp.demodulate(
            iq, mode, sample_rate=sample_rate, audio_rate=48_000,
            freq_offset_hz=offset, state=state,
        )
        powers[use_native] = state.last_signal_power_db

    py_out, native_out = outputs[False], outputs[True]
    assert native_out.size == py_out.size
    assert np.allclose(native_out, py_out, atol=1e-4)
    assert abs(powers[True] - powers[False]) < 0.05


def test_native_demod_chain_wbfm_matches_python(monkeypatch):
    sample_rate = 2_400_000
    n = np.arange(sample_rate // 4)
    phase = np.cumsum(2 * np.pi * 75_000 * np.sin(2 * np.pi * 1000 * n / sample_rate) / sample_rate)
    iq = np.exp(1j * phase).astype(np.complex64)

    outputs = {}
    for use_native in (False, True):
        monkeypatch.setattr(dsp, "_USE_NATIVE", use_native)
        state = dsp.DemodState()
        outputs[use_native] = dsp.demodulate(
            iq, "wbfm", sample_rate=sample_rate, audio_rate=48_000, state=state
        )

    py_out, native_out = outputs[False], outputs[True]
    assert native_out.size == py_out.size
    assert abs(_rms(native_out) - _rms(py_out)) < 0.02 * _rms(py_out)
    # The native polyphase resampler has a slightly different constant group
    # delay (~10 output samples) than scipy.resample_poly. Align it and check
    # the waveform matches.
    best_corr = -1.0
    length = min(py_out.size, native_out.size)
    for lag in range(-32, 33):
        if lag >= 0:
            a, b = py_out[lag:length], native_out[: length - lag]
        else:
            a, b = py_out[: length + lag], native_out[-lag:length]
        if a.size < 1000:
            continue
        best_corr = max(best_corr, float(np.corrcoef(a, b)[0, 1]))
    assert best_corr > 0.99


def test_native_demod_chain_squelch_and_power(monkeypatch):
    monkeypatch.setattr(dsp, "_USE_NATIVE", True)
    sample_rate = 2_400_000
    state = dsp.DemodState()
    silent = np.zeros(sample_rate // 20, dtype=np.complex64)
    pcm = dsp.demodulate(
        silent, "wbfm", sample_rate=sample_rate, audio_rate=48_000,
        squelch_threshold=-50.0, state=state,
    )
    assert state.squelch_open is False
    assert float(np.max(np.abs(pcm))) == 0.0

    # A strong FM signal opens squelch and reports a high channel power.
    n = np.arange(sample_rate // 20)
    phase = np.cumsum(2 * np.pi * 75_000 * np.sin(2 * np.pi * 1000 * n / sample_rate) / sample_rate)
    strong = np.exp(1j * phase).astype(np.complex64)
    state2 = dsp.DemodState()
    pcm2 = dsp.demodulate(
        strong, "wbfm", sample_rate=sample_rate, audio_rate=48_000,
        squelch_threshold=-50.0, state=state2,
    )
    assert state2.squelch_open is True
    assert state2.last_signal_power_db > -20.0
    assert float(np.max(np.abs(pcm2))) > 0.05

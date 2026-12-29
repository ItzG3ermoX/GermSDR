import struct

import numpy as np

from backend.dsp import DemodState, _taps_key, _lowpass, squelch
from backend.protocol import HEADER_FMT, HEADER_SIZE, make_waterfall_frame, parse_waterfall_header
from backend.state import BANDWIDTH_PRESETS, RadioConfig, RadioState


def test_header_is_little_endian():
    assert HEADER_FMT.startswith("<")
    assert HEADER_SIZE == 20
    config = RadioConfig(center_freq=100_800_000, sample_rate=2_400_000, gain="auto")
    bins = np.linspace(-120, -20, 64, dtype=np.float32)
    frame = make_waterfall_frame(7, config, bins)
    seq = struct.unpack_from("<I", frame, 0)[0]
    assert seq == 7
    header = parse_waterfall_header(frame)
    assert header.seq == 7
    assert header.fft_size == 64
    assert len(frame) == 20 + 64


def test_uint8_bins_clamp_and_encode():
    from backend.protocol import decode_bins, encode_bins

    db = np.array([-200.0, -160.0, -60.0, 40.0, 100.0], dtype=np.float32)
    encoded = encode_bins(db)
    assert encoded.dtype == np.uint8
    assert encoded.tolist() == [0, 0, 128, 255, 255]
    decoded = decode_bins(encoded)
    assert abs(float(decoded[2]) - (-60.0)) < 0.5


def test_taps_key_stable_and_unique():
    a = _lowpass(300_000, 95_000, taps=511)
    b = _lowpass(300_000, 95_000, taps=511)
    c = _lowpass(300_000, 90_000, taps=511)
    assert _taps_key(a) == _taps_key(b)
    assert _taps_key(a) != _taps_key(c)


def test_demod_bw_clamped_to_preset():
    state = RadioState(RadioConfig(center_freq=100_000_000, sample_rate=2_400_000, gain="auto"))
    state.update(mode="am", demod_bw=250_000)  # AM max is 20k
    assert state.snapshot().demod_bw == BANDWIDTH_PRESETS["am"]["max"]
    state.update(mode="cw", demod_bw=1)  # CW min is 50
    assert state.snapshot().demod_bw == BANDWIDTH_PRESETS["cw"]["min"]


def test_gain_validation():
    state = RadioState(RadioConfig(center_freq=100_000_000, sample_rate=2_400_000, gain="auto"))
    state.update(gain="auto")
    state.update(gain=30)
    try:
        state.update(gain="not-a-gain")
    except ValueError:
        pass
    else:
        raise AssertionError("bad gain accepted")
    try:
        state.update(gain=999)
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-range gain accepted")


def test_squelch_close_fades_from_tail():
    s = DemodState()
    open_block = np.full(48_000, 0.5, dtype=np.float32)
    out_open = squelch(open_block, -30.0, -50.0, state=s)
    assert s.squelch_open
    assert float(np.max(np.abs(out_open))) > 0
    closed = squelch(np.full(1000, 0.5, dtype=np.float32), -160.0, -50.0, state=s)
    assert not s.squelch_open
    assert closed.shape == (1000,)
    # Fades from ~0.5 down to 0 over the head, then silence.
    assert abs(float(closed[0]) - 0.5) < 0.01
    assert float(closed[-1]) == 0.0


def test_health_endpoint():
    from backend.config import Settings
    from backend.server import create_app

    app = create_app(Settings(source="sim"))
    routes = {getattr(r, "path", "") for r in app.routes}
    assert "/api/health" in routes

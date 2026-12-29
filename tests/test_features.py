"""Admin login, per-browser waterfall view, tuner filter and narrow FM."""
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import auth, dsp
from backend.config import Settings
from backend.protocol import parse_waterfall_header
from backend.server import create_app
from backend.state import BANDWIDTH_PRESETS, tuner_bandwidth

PASSWORD = "correct horse"
FS = 2_400_000
BLOCK = 65_536
CENTRE = 100_800_000

BACKENDS = [
    False,
    pytest.param(
        True,
        marks=pytest.mark.skipif(not dsp._native.AVAILABLE, reason="native DSP not built"),
    ),
]


def _client(app, peer="192.168.0.5", host="192.168.0.10:8080", scheme="http"):
    return TestClient(app, base_url=f"{scheme}://{host}", client=(peer, 50_000))


def _app(password=PASSWORD, **settings):
    return create_app(Settings(source="sim", admin_password=password, **settings))


# --- who is the admin ------------------------------------------------------


def test_listener_can_listen_but_not_touch_the_receiver():
    app = _app()
    with _client(app) as listener:
        before = app.state.pipeline.state.snapshot()
        for change in (
            {"gain": 10}, {"ppm": 3}, {"fft_size": 8192}, {"rtl_agc": True}, {"bias_tee": True},
            {"direct_sampling": 2}, {"wide_filter": True}, {"freq": 145_000_000},
            {"bias_tee": False}, {"mode": "am", "gain": 10},
        ):
            for query in ("?cid=a", ""):
                assert listener.post(f"/api/tune{query}", json=change).status_code == 403, change
        assert app.state.pipeline.state.snapshot() == before
        assert listener.get("/api/status?cid=a").json()["config"]["mode"] == "wbfm"

        reply = listener.post(
            "/api/tune?cid=a", json={"freq": 101_200_000, "mode": "am", "demod_bw": 4000, "squelch": -80}
        )
        assert reply.status_code == 200
        assert reply.json()["tuned_freq"] == 101_200_000


@pytest.mark.parametrize("query", ["", "?cid=a"])
def test_listener_cannot_scroll_the_band_over_the_websocket(query):
    app = _app()
    with _client(app) as listener:
        pipeline = app.state.pipeline
        with listener.websocket_connect(f"/ws/waterfall{query}") as ws:
            ws.send_text('{"zoom": 4}')
            ws.send_text('{"zoom": 1, "pan_hz": 102000000}')
            ws.send_text('{"pan_hz": 102000000}')
            for _ in range(10):
                ws.receive_bytes()
        assert pipeline.state.snapshot().center_freq == CENTRE


def test_login_logout_and_restart():
    app = _app()
    with _client(app) as browser:
        status = browser.get("/api/status").json()
        assert (status["admin"], status["login_available"]) == (False, True)
        assert browser.post("/api/login", json={"password": "wrong"}).status_code == 401
        reply = browser.post("/api/login", json={"password": PASSWORD})
        assert reply.status_code == 200
        cookie = reply.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=strict" in cookie and "secure" not in cookie
        assert browser.get("/api/status").json()["admin"]
        assert browser.post("/api/tune?cid=a", json={"freq": 145_000_000, "gain": 20}).status_code == 200
        token = browser.cookies[auth.COOKIE_NAME]
        # TestClient opens sockets to "testserver" and so omits the cookie.
        headers = {"cookie": f"{auth.COOKIE_NAME}={token}"}
        with browser.websocket_connect("/ws/waterfall?cid=a", headers=headers) as ws:
            ws.send_text('{"pan_hz": 146000000}')
            deadline = time.monotonic() + 5
            while app.state.pipeline.state.snapshot().center_freq != 146_000_000:
                assert time.monotonic() < deadline
                ws.receive_bytes()
        browser.post("/api/logout")
        assert browser.post("/api/tune?cid=a", json={"gain": 30}).status_code == 403

    assert auth.AdminAuth(PASSWORD).valid_token(token), "login survives a restart"
    assert not auth.AdminAuth("another password").valid_token(token)

    with _client(_app(), scheme="https") as browser:
        reply = browser.post("/api/login", json={"password": PASSWORD})
        assert "secure" in reply.headers["set-cookie"].lower()


def test_forged_and_expired_tokens_are_rejected():
    guard = auth.AdminAuth(PASSWORD)
    good = guard._sign(int(time.time()) + 100)
    assert guard.valid_token(good)
    expires, mac = good.split(".")
    for bad in ("", ".", "abc", f"{int(expires) + 999}.{mac}", f"{expires}.", f"{good}0",
                f"{expires}.\u00e9", "9" * 5000 + ".x", guard._sign(int(time.time()) - 1)):
        assert not guard.valid_token(bad)


def test_password_guessing_is_limited():
    guard = auth.AdminAuth(PASSWORD)
    for _ in range(auth.MAX_ATTEMPTS):
        assert guard.login("1.2.3.4", "guess") is None
    with pytest.raises(auth.TooManyAttempts):
        guard.login("1.2.3.4", PASSWORD)
    assert guard.login("5.6.7.8", PASSWORD)


def test_without_password_only_this_computer_has_control():
    def allowed(peer="127.0.0.1", host="localhost:8080", **headers):
        app = _app(password="")
        with _client(app, peer, host) as browser:
            assert browser.post("/api/login", json={"password": ""}).status_code == 403
            code = browser.post("/api/tune?cid=a", json={"gain": 20}, headers=headers).status_code
            return code == 200

    assert allowed()
    assert allowed(host="127.0.0.1:8080", origin="http://127.0.0.1:8080")
    assert not allowed(peer="192.168.0.5", host="192.168.0.10:8080")
    assert not allowed(peer="192.168.0.5"), "Host header alone proves nothing"
    assert not allowed(**{"x-forwarded-for": "8.8.8.8"}), "reverse proxy on this computer"
    assert not allowed(host="evil.example:8080"), "DNS rebinding"
    assert not allowed(origin="https://evil.example"), "another website"


def test_short_password_is_refused():
    with pytest.raises(ValueError, match="SDR_ADMIN_PASSWORD"):
        Settings(source="sim", admin_password="short")
    assert PASSWORD not in repr(Settings(source="sim", admin_password=PASSWORD))


# --- per-browser view ------------------------------------------------------


def test_each_browser_has_its_own_zoom():
    app = _app()
    with _client(app) as client:
        client.post("/api/tune?cid=b", json={"freq": 101_600_000})
        with client.websocket_connect("/ws/waterfall?cid=a") as a, \
                client.websocket_connect("/ws/waterfall?cid=b") as b, \
                client.websocket_connect("/ws/waterfall") as old:
            b.send_text(json.dumps({"zoom": 8}))

            def settled(ws, rate, centre):
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    head = parse_waterfall_header(ws.receive_bytes())
                    if abs(head.sample_rate - rate) < 1 and abs(head.center_freq - centre) < 1:
                        return True
                return False

            assert settled(b, FS / 8, 101_600_000), "zooms onto ITS station"
            for ws in (a, old):
                for _ in range(5):
                    ws.receive_bytes()
                assert settled(ws, FS, CENTRE)
            a.send_text(json.dumps({"zoom": 2, "pan": 0.25}))
            assert settled(a, FS / 2, CENTRE - FS / 4)
            for _ in range(5):
                b.receive_bytes()
            assert settled(b, FS / 8, 101_600_000)


# --- tuner filter ----------------------------------------------------------


def test_admin_alone_gets_full_strength_at_the_band_edge():
    app = _app()
    pipeline = app.state.pipeline
    pipeline.source.filter_width = lambda c: tuner_bandwidth(c.sample_rate, c.wide_filter)
    with _client(app) as admin:
        admin.post("/api/login", json={"password": PASSWORD})

        def tune(offset):
            return admin.post("/api/tune?cid=a", json={"freq": CENTRE + offset}).json()

        assert not tune(600_000)["recentered"]
        pipeline.register_client("listener")
        assert not tune(900_000)["recentered"], "would move the listener's band"
        pipeline.unregister_client("listener")
        reply = tune(900_000)
        assert reply["recentered"] and reply["tuned_freq"] == CENTRE + 900_000

        admin.post("/api/tune?cid=a", json={"freq": 300_000_000})
        admin.post("/api/tune?cid=a", json={"wide_filter": True})
        reply = admin.post("/api/tune?cid=a", json={"freq": 300_900_000}).json()
        assert not reply["recentered"]


def test_filter_width():
    assert tuner_bandwidth(2_400_000, False) == 1_500_000
    assert tuner_bandwidth(2_400_000, True) == 2_400_000
    assert tuner_bandwidth(250_000, False) == 600_000


# --- narrow FM -------------------------------------------------------------


def _fm(freq, tone, deviation, n):
    phase = freq / FS * n % 1.0 - deviation / tone * np.cos(2 * np.pi * tone * n / FS) / (2 * np.pi)
    return np.exp(2j * np.pi * phase)


def _nfm(monkeypatch, native, iq, offset, bandwidth=12_500):
    monkeypatch.setattr(dsp, "_USE_NATIVE", native)
    state = dsp.DemodState()
    pcm = np.concatenate([
        dsp.demodulate(iq[i : i + BLOCK].astype(np.complex64), "nfm", sample_rate=FS,
                       freq_offset_hz=offset, bandwidth_hz=bandwidth, state=state)
        for i in range(0, iq.size, BLOCK)
    ])
    return pcm


def _level(pcm, freq):
    tail = pcm[pcm.size // 2 :]
    spectrum = np.abs(np.fft.rfft(tail * np.hanning(tail.size))) * 4 / tail.size
    k = int(round(freq * tail.size / 48_000))
    return spectrum[k - 4 : k + 5].max()


@pytest.mark.parametrize("native", BACKENDS)
@pytest.mark.parametrize("bandwidth,deviation", [(12_500, 2_500), (25_000, 5_000)])
def test_nfm_voice_ctcss_and_neighbour(monkeypatch, native, bandwidth, deviation):
    n = np.arange(BLOCK * 30)
    voice = deviation * 0.8 / 1000 * np.cos(2 * np.pi * 1000 * n / FS)
    ctcss = deviation * 0.15 / 88.5 * np.cos(2 * np.pi * 88.5 * n / FS)
    # 700 Hz off frequency, with a 14 dB stronger station in the next channel.
    wanted = 0.05 * np.exp(1j * (2 * np.pi * (100_700 / FS * n % 1.0) - voice - ctcss))
    neighbour = 0.25 * _fm(100_000 + 2 * bandwidth, 1700, deviation * 0.6, n)
    pcm = _nfm(monkeypatch, native, wanted + neighbour, 100_000.0, bandwidth)
    assert 0.2 < _level(pcm, 1000) < 0.8
    for unwanted in (88.5, 1700):
        assert 20 * np.log10(_level(pcm, 1000) / (_level(pcm, unwanted) + 1e-12)) > 35
    assert np.abs(pcm).max() <= 1.0


@pytest.mark.skipif(not dsp._native.AVAILABLE, reason="native DSP not built")
def test_nfm_native_matches_python(monkeypatch):
    n = np.arange(BLOCK * 8)
    rng = np.random.default_rng(2)
    iq = 0.1 * _fm(100_000, 1000, 2000, n) + 0.001 * (rng.standard_normal(n.size) + 1j * rng.standard_normal(n.size))
    python = _nfm(monkeypatch, False, iq, 100_000.0)[4_000:]
    native = _nfm(monkeypatch, True, iq, 100_000.0)[4_000:]
    size = min(python.size, native.size)
    assert abs(python.std() / native.std() - 1) < 0.02
    assert abs(size - 48_000 * n.size / FS + 4_000) < 200


def test_nfm_preset_is_offered():
    assert BANDWIDTH_PRESETS["nfm"]["default"] == 12_500
    with _client(_app()) as listener:
        config = listener.post("/api/tune?cid=a", json={"mode": "NFM"}).json()["config"]
    assert (config["mode"], config["demod_bw"]) == ("nfm", 12_500)


@pytest.mark.parametrize("native", [False, True])
def test_deep_zoom_shows_keying(monkeypatch, native):
    """200 ms on, 200 ms off must appear as gaps, not as one blurred streak."""
    from backend import dsp

    if native and not dsp._USE_NATIVE:
        pytest.skip("native DSP not built")
    monkeypatch.setattr(dsp, "_USE_NATIVE", native)
    state = dsp.DemodState()
    rate, block = 2_400_000, 65536
    levels = []
    for i in range(70):
        n = np.arange(i * block, (i + 1) * block)
        iq = np.where(n // (rate // 5) % 2 == 0, 0.1, 1e-5).astype(np.complex64)
        bins, _center, _rate = dsp.compute_waterfall_zoom(
            iq, 32768, rate, 0, zoom=44.0, pan=0.5, state=state
        )
        levels.append(float(bins.max()))
    settled = levels[20:]
    assert max(settled) - min(settled) > 20


def test_drag_past_the_edge_moves_the_band_and_keeps_the_station():
    pipeline = _app().state.pipeline
    session = pipeline.get_session("a")
    session.offset_hz = 300_000.0
    start = pipeline.state.snapshot().center_freq
    # Inside the band only the window moves.
    pipeline.set_client_view("a", zoom=4.0, pan_hz=start + 500_000, may_retune=True)
    assert pipeline.state.snapshot().center_freq == start
    assert session.view.pan == pytest.approx(0.5 + 500_000 / 2_400_000)
    # A listener stops at the edge, the admin takes the receiver along.
    pipeline.set_client_view("a", pan_hz=start + 1_200_000, may_retune=False)
    assert pipeline.state.snapshot().center_freq == start
    pipeline.set_client_view("a", pan_hz=start + 1_200_000, may_retune=True)
    assert pipeline.state.snapshot().center_freq == start + 1_200_000
    assert session.offset_hz == -900_000 and session.view.pan == pytest.approx(0.5)
    # The station left the band: it stops at the edge.
    pipeline.set_client_view("a", zoom=1.0, pan_hz=start + 2_400_000, may_retune=True)
    assert session.offset_hz == -0.45 * 2_400_000


def test_public_tuning_lets_listeners_move_the_band_only():
    app = _app(public_tuning=True)
    with _client(app) as listener:
        pipeline = app.state.pipeline
        status = listener.get("/api/status?cid=a").json()
        assert (status["admin"], status["can_move_band"]) == (False, True)
        reply = listener.post("/api/tune?cid=a", json={"freq": 145_500_000, "mode": "nfm"})
        assert reply.status_code == 200 and reply.json()["tuned_freq"] == 145_500_000
        with listener.websocket_connect("/ws/waterfall?cid=a") as ws:
            ws.send_text('{"pan_hz": 146000000}')
            deadline = time.monotonic() + 5
            while pipeline.state.snapshot().center_freq != 146_000_000:
                assert time.monotonic() < deadline
                ws.receive_bytes()
        for change in ({"gain": 10}, {"bias_tee": True}, {"freq": 100_000_000, "ppm": 3}):
            assert listener.post("/api/tune?cid=a", json=change).status_code == 403
        assert pipeline.state.snapshot().center_freq == 146_000_000

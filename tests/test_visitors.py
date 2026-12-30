from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.requests import HTTPConnection
from starlette.websockets import WebSocketDisconnect

from backend import cities
from backend.auth import AdminAuth, TooManyAttempts
from backend.config import Settings
from backend.dsp import DemodState, demodulate
from backend.server import create_app
from backend.state import fit_passband
from backend.visitors import ban_key, browser_name, visitor_address

PASSWORD = "long-password"


@pytest.fixture
def app(tmp_path):
    return create_app(Settings(source="sim", admin_password=PASSWORD, data_dir=tmp_path))


def client_of(app, address: str, admin: bool = False, beside: TestClient | None = None) -> TestClient:
    """A browser behind the tunnel: the peer is the proxy on this computer.
    ``beside``: a running client whose event loop it shares, as on a real server."""
    client = TestClient(app, base_url="https://sdr.example", client=("172.18.0.1", 5), headers={
        "cf-connecting-ip": address, "cf-ipcountry": "CZ", "user-agent": "Mozilla/5.0 (Windows NT 10.0) Chrome/140 Safari/537",
    })
    if beside is not None:
        client.portal = beside.portal
    if admin:
        assert client.post("/api/login", json={"password": PASSWORD}).status_code == 200
    return client


def connection(peer: str, **headers: str) -> HTTPConnection:
    raw = [(k.replace("_", "-").encode(), v.encode()) for k, v in headers.items()]
    return HTTPConnection({"type": "http", "headers": raw, "client": (peer, 1)})


@pytest.mark.parametrize("peer, headers, address", [
    ("172.18.0.1", {"cf_connecting_ip": "203.0.113.9"}, "203.0.113.9"),
    ("127.0.0.1", {"x_forwarded_for": "198.51.100.1, 203.0.113.9"}, "203.0.113.9"),
    ("192.168.0.5", {}, "192.168.0.5"),
    ("172.18.0.1", {"cf_connecting_ip": "nonsense"}, "172.18.0.1"),
    # From the internet directly: whatever it claims is not believed.
    ("8.8.8.8", {"cf_connecting_ip": "203.0.113.9"}, "8.8.8.8"),
])
def test_visitor_address(peer, headers, address):
    assert visitor_address(connection(peer, **headers)) == address


def test_names():
    assert ban_key("2001:db8:1:2:3:4:5:6") == ban_key("2001:db8:1:2::9") == "2001:db8:1:2::/64"
    assert ban_key(ban_key("2001:db8:1:2::9")) == "2001:db8:1:2::/64"
    assert ban_key("::ffff:203.0.113.9") == "203.0.113.9"
    with pytest.raises(ValueError):
        ban_key("everyone")
    assert browser_name("Mozilla/5.0 (X11; Linux x86_64) Firefox/140") == "Firefox on Linux"
    assert browser_name("") == "unknown program"


def test_only_the_admin_sees_and_acts(app):
    with client_of(app, "203.0.113.9") as visitor:
        assert visitor.get("/api/admin/visitors").status_code == 403
        for path, body in (("kick", {"cid": "x"}), ("ban", {"address": "203.0.113.1"}),
                           ("unban", {"address": "203.0.113.1"}), ("place", {"locator": "JO70"})):
            assert visitor.post(f"/api/admin/{path}", json=body).status_code == 403
        assert app.state.visitors.bans() == []


def test_list_kick_and_ban(app, tmp_path):
    with client_of(app, "203.0.113.1", admin=True) as admin:
        visitor, neighbour = (client_of(app, a, beside=admin) for a in ("203.0.113.9", "203.0.113.10"))
        with visitor.websocket_connect("/ws/waterfall?cid=v1") as picture, visitor.websocket_connect("/ws/audio?cid=v1"):
            picture.receive_bytes()
            visitor.post("/api/tune?cid=v1", json={"freq": 100_900_000, "mode": "am"})
            data = admin.get("/api/admin/visitors").json()
            [seen] = data["visitors"]
            assert data["address"] == "203.0.113.1"
            assert (seen["address"], seen["country"], seen["browser"]) == ("203.0.113.9", "CZ", "Chrome on Windows")
            assert (seen["hz"], seen["mode"], seen["listening"], seen["admin"]) == (100_900_000, "am", True, False)
            assert 0 <= seen["seconds"] < 30

            assert admin.post("/api/admin/kick", json={"cid": "v1"}).status_code == 200
            with pytest.raises(WebSocketDisconnect) as closed:
                while True:
                    picture.receive_bytes()
            assert closed.value.code == 4001
        assert admin.get("/api/admin/visitors").json()["visitors"] == []
        assert admin.post("/api/admin/kick", json={"cid": "v1"}).status_code == 404
        # The kicked page stays out; the person may open the page again.
        assert visitor.get("/api/status?cid=v1").json()["ended"] == 4001
        with visitor.websocket_connect("/ws/waterfall?cid=v1") as again, pytest.raises(WebSocketDisconnect):
            again.receive_bytes()
        with visitor.websocket_connect("/ws/waterfall?cid=v2") as picture:
            picture.receive_bytes()
            reply = admin.post("/api/admin/ban", json={"address": "203.0.113.9", "hours": 1, "note": "noise"})
            assert reply.json() == {"address": "203.0.113.9", "saved": True}
            with pytest.raises(WebSocketDisconnect) as closed:
                while True:
                    picture.receive_bytes()
            assert closed.value.code == 4003
        assert visitor.get("/api/status").status_code == 403
        assert visitor.get("/").status_code == 403
        assert visitor.get("/api/health").status_code == 200
        assert neighbour.get("/api/status").status_code == 200

        # A restart keeps the ban; unbanning lets the visitor in again.
        assert (tmp_path / "germsdr.json").stat().st_mode & 0o077 == 0
        later = create_app(Settings(source="sim", admin_password=PASSWORD, data_dir=tmp_path))
        assert client_of(later, "203.0.113.9").get("/api/status").status_code == 403
        assert admin.post("/api/admin/unban", json={"address": "203.0.113.9"}).status_code == 200
        assert visitor.get("/api/status").status_code == 200
        assert admin.post("/api/admin/unban", json={"address": "203.0.113.9"}).status_code == 404


def test_ban_runs_out_and_spares_the_admin(app, monkeypatch):
    with client_of(app, "203.0.113.1", admin=True) as admin:
        for own in ("203.0.113.1", "::ffff:203.0.113.1"):
            assert "own address" in admin.post("/api/admin/ban", json={"address": own}).json()["detail"]
        assert admin.post("/api/admin/ban", json={"address": "everyone"}).status_code == 400
        assert admin.post("/api/admin/ban", json={"address": "203.0.113.9", "hours": 2}).status_code == 200
        away = client_of(app, "203.0.113.9")
        assert away.get("/api/status").status_code == 403
        away.cookies = admin.cookies  # the admin, at a banned address
        assert away.get("/api/status").json()["admin"] is True
        import backend.visitors as module

        now = module.time.time()
        monkeypatch.setattr(module.time, "time", lambda: now + 7_300)
        assert client_of(app, "203.0.113.9").get("/api/status").status_code == 200


def test_place_of_the_receiver(app):
    with client_of(app, "203.0.113.1", admin=True) as admin:
        assert admin.get("/api/status").json()["locator"] == ""
        assert admin.post("/api/admin/place", json={"locator": "jo70fc"}).json()["locator"] == "JO70FC"
        assert client_of(app, "203.0.113.9").get("/api/status").json()["locator"] == "JO70FC"
        assert admin.post("/api/admin/place", json={"locator": "Praha"}).status_code == 400
        assert admin.post("/api/admin/place", json={"locator": ""}).json()["locator"] == ""


@pytest.mark.parametrize("text, name, square", [
    ("Praha", "Prague", "JO70"), ("prah", "Prague", "JO70"), ("vídeň", "Vienna", "JN88"), ("prague", "Prague", "JO70"), ("PLZEN", "Pilsen", "JN69"), ("wien", "Vienna", "JN88"),
    ("mnichov", "Munich", "JN58"), ("ceske bud", "České Budějovice", "JN78"), ("köln", "Köln", "JO30"),
    ("new york", "New York City", "FN20"), ("berlin", "Berlin", "JO62"), ("łódź", "Łódź", "JO91"),
])
def test_city_search(text, name, square):
    first = cities.search(text)[0]
    assert (first["name"], first["locator"]) == (name, square)


def test_city_suggestions(app):
    assert "Prague" in [city["name"] for city in cities.search("pra")]
    assert cities.search("ústí")[0]["name"] == "Ústí nad Labem"
    assert "Jindřichův Hradec" in [city["name"] for city in cities.search("hradec")]
    assert cities.search("a") == cities.search("  ") == cities.search("qqqqq") == []
    with client_of(app, "203.0.113.1", admin=True) as admin:
        reply = admin.post("/api/admin/cities", json={"text": "brno"}).json()
        assert reply[0] == {"name": "Brno", "region": "South Moravian", "country": "CZ", "locator": "JN89"}
        assert client_of(app, "203.0.113.9").post("/api/admin/cities", json={"text": "brno"}).status_code == 403


def test_broken_or_unwritable_store(tmp_path):
    (tmp_path / "germsdr.json").write_text('{"bans": {"203.0.113.9": {"since": 1, "until": null}, "x": 5}}')
    app = create_app(Settings(source="sim", admin_password=PASSWORD, data_dir=tmp_path))
    assert client_of(app, "203.0.113.9").get("/api/status").status_code == 403
    (tmp_path / "file").write_text("")
    app = create_app(Settings(source="sim", admin_password=PASSWORD, data_dir=tmp_path / "file"))
    with client_of(app, "203.0.113.1", admin=True) as admin:
        assert admin.post("/api/admin/ban", json={"address": "203.0.113.9"}).json()["saved"] is False
        assert client_of(app, "203.0.113.9").get("/api/status").status_code == 403


def test_one_guesser_does_not_lock_out_the_admin():
    auth = AdminAuth(PASSWORD)
    for _ in range(10):
        assert auth.login("203.0.113.9", "wrong", proxy="172.18.0.1") is None
    with pytest.raises(TooManyAttempts):
        auth.login("203.0.113.9", PASSWORD, proxy="172.18.0.1")
    assert auth.login("203.0.113.1", PASSWORD, proxy="172.18.0.1")
    # Made-up addresses do not give endless tries.
    with pytest.raises(TooManyAttempts):
        for n in range(100):
            auth.login(f"203.0.113.{n + 20}", "wrong", proxy="172.18.0.1")


# --- passband ---------------------------------------------------------------


def test_fit_passband():
    assert fit_passband("usb", 2_400, 300) == (2_400, 300)
    assert fit_passband("usb", 8_000, 300) == (7_700, 300)
    assert fit_passband("lsb", 10, 9_000) == (200, 7_800)
    assert fit_passband("am", 5_000, 300) == (5_000, 0)


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("mode, side", [("usb", 1), ("lsb", -1)])
def test_low_cut_removes_only_what_is_below(mode, side, native, monkeypatch):
    import backend.dsp as dsp

    if native and not dsp._USE_NATIVE:
        pytest.skip("native library not built")
    monkeypatch.setattr(dsp, "_USE_NATIVE", native)
    rate = 240_000
    t = np.arange(rate) / rate

    def level(tone_hz: float, low_cut: int) -> float:
        """How strong a tone is next to a steady one inside the passband."""
        iq = 0.1 * (np.exp(2j * np.pi * side * tone_hz * t) + np.exp(2j * np.pi * side * 1_500 * t))
        state = DemodState()
        out = [demodulate(iq[i : i + 24_000].astype(np.complex64), mode, sample_rate=rate, bandwidth_hz=2_100,
                          low_cut_hz=low_cut, state=state) for i in range(0, rate, 24_000)]
        spectrum = np.abs(np.fft.rfft(np.concatenate(out)[-24_000:] * np.hanning(24_000)))
        return 20 * np.log10(spectrum[int(tone_hz / 2)] / spectrum[750])

    assert abs(level(400, 0)) < 1 and level(2_500, 0) < -40
    assert level(400, 600) < -40 and abs(level(2_500, 600)) < 1  # the pitch stays the same


def test_low_cut_is_kept_until_the_mode_changes(app):
    with client_of(app, "203.0.113.9") as client:
        def tune(**changes):
            config = client.post("/api/tune?cid=a", json=changes).json()["config"]
            return config["mode"], config["demod_bw"], config["low_cut"]

        assert tune(mode="lsb", demod_bw=2_400, low_cut=300) == ("lsb", 2_400, 300)
        assert tune(freq=100_810_000) == ("lsb", 2_400, 300)
        assert client.get("/api/status?cid=a").json()["config"]["low_cut"] == 300
        assert tune(mode="usb") == ("usb", 3_000, 0)
        assert tune(mode="am", low_cut=300) == ("am", 5_000, 0)

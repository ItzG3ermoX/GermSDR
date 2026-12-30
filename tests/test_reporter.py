from __future__ import annotations

import asyncio
import socket
import struct
import time

import pytest

from backend import reporter as psk
from backend.config import Settings
from backend.reporter import Reporter, ReportSettings
from backend.server import create_app
from test_visitors import PASSWORD, client_of

ON = ReportSettings(True, "OK/SWL/TEST", "wire")


def message(text, snr=-7, slot=None, hz=1_200):
    return {"type": "message", "text": text, "snr": snr, "audio_hz": hz, "slot": slot or int(time.time())}


def read(data):
    """An own reader of the protocol. Returns header, templates and records."""
    version, length, sent, sequence, session = struct.unpack_from("!HHIII", data)
    assert version == 10 and length == len(data) and length % 4 == 0
    sets, at = [], 16
    while at < length:
        number, size = struct.unpack_from("!HH", data, at)
        sets.append((number, data[at + 4 : at + size]))
        at += size
    records = []
    for number, content in sets:
        if number != psk.SENDER:
            continue
        at = 0

        while len(content) - at > 3:
            values = []
            for kind in "sIbsBsI":
                if kind == "s":
                    size = content[at]
                    values.append(content[at + 1 : at + 1 + size].decode())
                    at += 1 + size
                else:
                    values += struct.unpack_from("!" + kind, content, at)
                    at += struct.calcsize("!" + kind)
            records.append(tuple(values))
    return (sequence, session), [n for n, _ in sets], records


@pytest.fixture
def server():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(2)
        yield sock


def test_reports_arrive(server):
    one = Reporter(ON, "JO70", server=server.getsockname())
    one.heard("ft8", 14_074_000, message("CQ DL1XYZ JO62", -7, 1_800_000_000))
    one.heard("ft8", 14_074_000, message("DL1XYZ G4ABC IO91", 3, 1_800_000_000, 900))
    one.heard("wspr", 7_038_600, message("OK1ABC JO70 23", -21, 1_800_000_000, 1_480))
    one.heard("ft8", 14_074_000, message("G4ABC DL1XYZ -10"))
    one.heard("packet", 144_800_000, message("CQ DL2XYZ JO62"))
    asyncio.run(one.flush())
    data, _ = server.recvfrom(2_000)
    (sequence, _), sets, records = read(data)
    assert sequence == 0 and sets == [3, 2, psk.RECEIVER, psk.SENDER]
    assert b"\x0bOK/SWL/TEST\x04JO70" in data and b"\x04wire" in data
    assert records == [
        ("DL1XYZ", 14_075_200, -7, "FT8", 1, "JO62", 1_800_000_000),
        ("G4ABC", 14_074_900, 3, "FT8", 1, "IO91", 1_800_000_000),
        ("OK1ABC", 7_040_080, -21, "WSPR", 1, "JO70", 1_800_000_000),
    ]
    assert one.status()["sent"] == 3 and one.status()["waiting"] == 0


def test_templates_are_those_of_the_specification():
    # As printed on pskreporter.info/pskdev.html (receiver with antenna).
    assert psk.TEMPLATES.startswith(bytes.fromhex(
        "0003002C99920004000180 02FFFF0000768F8004FFFF0000768F8008FFFF0000768F8009FFFF0000768F0000"))
    assert psk.TEMPLATES[44:] == bytes.fromhex(
        "0002003C99930007 8001FFFF0000768F 800500040000768F 800600010000768F 800AFFFF0000768F"
        "800B00010000768F 8003FFFF0000768F 00960004")


def test_a_station_only_once_an_hour(server):
    one = Reporter(ON, "JO70", server=server.getsockname())
    for _ in range(3):
        one.heard("ft8", 14_074_000, message("CQ DL1XYZ JO62"))
    asyncio.run(one.flush())
    one.heard("ft8", 14_074_000, message("CQ DL1XYZ JO62"))
    one.heard("ft8", 14_074_000, message("CQ DL1XYZ"))
    assert one.status()["waiting"] == 0
    one.heard("ft8", 7_074_000, message("CQ DL1XYZ JO62"))  # another band
    assert one.status()["waiting"] == 1
    key = ("DL1XYZ", 14, "FT8")
    one._reported[key] = (time.time() - 3_700, "JO62")
    one.heard("ft8", 14_074_000, message("CQ DL1XYZ JO62"))
    assert one.status()["waiting"] == 2


def test_many_stations_need_several_packets(server):
    one = Reporter(ON, "JO70", server=server.getsockname())
    for i in range(150):
        one.heard("ft8", 14_074_000, message(f"CQ DL{i % 10}{chr(65 + i // 10)}AB JO62"))
    asyncio.run(one.flush())
    packets = [server.recvfrom(2_000)[0] for _ in range(5)]
    assert max(map(len, packets)) < 1_400
    parts = [read(p) for p in packets]
    assert [head[0] for head, _, _ in parts] == [0, 35, 70, 105, 140]
    assert len({head[1] for head, _, _ in parts}) == 1
    assert [3 in sets for _, sets, _ in parts] == [True, True, True, False, False]
    assert len({r[0] for _, _, records in parts for r in records}) == 150


def test_unreachable_keeps_them(monkeypatch):
    one = Reporter(ON, "JO70")
    one.heard("ft8", 14_074_000, message("CQ DL1XYZ JO62"))

    def fail(packets):
        raise socket.gaierror("no name")

    monkeypatch.setattr(one, "_send", fail)
    asyncio.run(one.flush())
    assert one.status()["waiting"] == 1 and one.status()["sent"] == 0 and one.problem


@pytest.mark.parametrize("reporter", [
    Reporter(ReportSettings(False, "OK1ABC"), "JO70"), Reporter(ON, ""), Reporter(ON, "JO70", genuine=False),
])
def test_silent_unless_everything_is_right(reporter):
    reporter.heard("ft8", 14_074_000, message("CQ DL1XYZ JO62"))
    assert reporter.status()["waiting"] == 0


def test_settings(tmp_path):
    app = create_app(Settings(source="sim", admin_password=PASSWORD, data_dir=tmp_path))
    with client_of(app, "203.0.113.1", admin=True) as admin:
        path = "/api/admin/reports"
        body = {"on": True, "name": " ok/swl/test ", "antenna": "wire"}
        assert client_of(app, "203.0.113.9").post(path, json=body).status_code == 403
        assert admin.post(path, json=body).json()["detail"] == "Pick your city first"
        admin.post("/api/admin/place", json={"locator": "JO70FC"})
        for bad in ("", "a b", "12345", "OK1ABC/", "<b>"):
            assert admin.post(path, json={**body, "name": bad}).status_code == 400
        reply = admin.post(path, json=body).json()
        assert reply["on"] and reply["saved"] and reply["name"] == "OK/SWL/TEST"
        assert "real receiver" in reply["problem"]  # this one is simulated
        assert app.state.reporter.locator == "JO70"
        assert "reports" not in client_of(app, "203.0.113.9").get("/api/status").json()
    again = create_app(Settings(source="sim", admin_password=PASSWORD, data_dir=tmp_path))
    assert again.state.reporter.settings == ON and again.state.reporter.locator == "JO70"

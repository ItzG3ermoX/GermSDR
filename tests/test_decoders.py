from __future__ import annotations

import base64
import dataclasses
import time

import numpy as np
import pytest
import signals
from fastapi.testclient import TestClient

from backend import decoders
from backend.config import Settings
from backend.decoders import SPECS, adsb, places, rds
from backend.decoders.channel import Channelizer
from backend.decoders.pictures import SSTV_MODES
from backend.decoders.programs import AircraftData, Ft8, Wspr
from backend.decoders.voice import Dmr, SlotChooser
from backend.server import create_app


def needs(kind: str):
    return pytest.mark.skipif(not SPECS[kind].available, reason=f"{SPECS[kind].program} is not installed")


def decode(kind, signal, rate, offset, mode="", block=16_384):
    decoder = SPECS[kind].create(lambda event: None, decoders.decoder_mode(kind, mode))
    channel = Channelizer(rate, offset, decoder.rate, decoder.width)
    try:
        for i in range(0, signal.size - block + 1, block):
            decoder.process(channel.process(signal[i : i + block]))
        if hasattr(decoder, "finish"):
            decoder.finish()
        return decoder.snapshot()
    finally:
        decoder.close()


def texts(events):
    return [event["text"] for event in events]


def padded(signal, rate):
    quiet = np.zeros(rate // 2, dtype=complex)
    return np.concatenate((quiet, signal, quiet))


# --- broadcast and keyed tones ---------------------------------------------


@pytest.mark.parametrize("noise, clock", [(0.1, 1.0001), (0.4, 0.99995)])
def test_rds_name_and_text(noise, clock):
    groups = signals.rds_groups(0x2201, "RADIOŽ", "Právě hraje: Test")
    station = signals.rds_station(groups, 10, 480_000, clock=clock)
    [shown] = decode("rds", signals.on_air(station, 480_000, 90_000, noise), 480_000, 90_000)
    assert shown["name"] == "RADIOŽ" and shown["text"] == "Právě hraje: Test"
    assert shown["pi"] == "2201" and shown["programme"] == "Pop music" and shown["also"] == [95.5, 100.0]


def test_rds_checks_blocks():
    bits = signals.rds_bits([[0x2201, 0, 0, 0]] * 6)
    seen = []
    reader = rds.GroupReader(lambda blocks: seen.append(list(blocks)))
    bits[26 * 12 + 3] ^= 1  # corrected
    for i in (0, 5, 9, 14):  # beyond repair
        bits[26 * 17 + i] ^= 1
    for bit in bits:
        reader.push(bit)
    assert seen[-3:] == [[0x2201, 0, 0, 0], [0x2201, None, 0, 0], [0x2201, 0, 0, 0]]


@pytest.mark.parametrize("speed", [12, 20, 35])
def test_morse(speed):
    signal = signals.morse("CQ CQ DE OK1ABC OK1ABC K " * 2, speed, 48_000, jitter=0.1)
    [event] = decode("cw", signals.on_air(signal, 48_000, 5_130, 0.7), 48_000, 5_000, "cw", 2_048)
    assert event["text"].endswith("DE OK1ABC OK1ABC K CQ CQ DE OK1ABC OK1ABC K ")


@pytest.mark.parametrize("kind, baud, shift, mode, offset", [
    ("rtty", 45.45, 170, "lsb", -2_200), ("wxrtty", 50, 450, "usb", 1_500),
])
@pytest.mark.parametrize("upside_down", [False, True])
def test_teletype(kind, baud, shift, mode, offset, upside_down):
    text = "CQ DE OK1ABC 599 001 (TEST) 14:30\r\nTHE QUICK BROWN FOX 0123456789\r\n"
    signal = signals.teletype("RYRYRYRY " + text, baud, shift, 48_000, upside_down)
    [event] = decode(kind, signals.on_air(signal, 48_000, 4_000 + offset, 0.8), 48_000, 4_000, mode, 2_048)
    assert text.replace("\r", "") in event["text"]


@pytest.mark.parametrize("kind", ["cw", "rtty", "wxrtty", "rds", "sstv"])
def test_noise_is_not_text(kind):
    noise = signals.on_air(np.zeros(240_000 * 12, dtype=complex), 240_000, 0, 1.0)
    assert decode(kind, noise, 240_000, 20_000, "usb") == []


# --- pictures ---------------------------------------------------------------


def pixels(events):
    start, rows = events
    data = np.frombuffer(base64.b64decode(rows["data"]), np.uint8)
    return start, data.reshape(-1, start["width"], start["colours"]).astype(float)


@pytest.mark.parametrize("code, mode, clock, off", [
    (44, "usb", 1.0, 0), (60, "lsb", 1.0003, 40), (8, "nfm", 0.9998, 0), (12, "usb", 1.0, 0), (93, "usb", 1.0002, -30),
])
def test_sstv(code, mode, clock, off):
    form = SSTV_MODES[code]
    picture = signals.test_picture(form.width, form.height)
    signal = signals.fm(signals.sstv(form, code, picture, 48_000, clock) + off, 48_000)
    if mode == "lsb":
        signal = np.conj(signal)
    elif mode == "nfm":
        signal = signals.fm(3_000 * signal.real, 48_000)
    received = signals.on_air(padded(signal, 48_000), 48_000, 6_000, 0.2)
    start, image = pixels(decode("sstv", received, 48_000, 6_000, mode, 4_096))
    assert start["name"] == form.name and image.shape == picture.shape
    assert np.abs(image - picture)[8:].mean() < 14  # no slant, no swapped colours


def test_weather_fax_lines_up_and_stays():
    picture = signals.test_picture(600, 60).mean(axis=2)
    signal = signals.fm(signals.fax(picture, 48_000), 48_000)
    _, image = pixels(decode("fax", signals.on_air(signal, 48_000, 5_000, 0.2), 48_000, 5_000, "usb", 4_096))
    assert len(image) == 60
    small = image[..., 0].reshape(60, 600, 2).mean(axis=2)
    assert np.abs(small - picture).mean() < 10


# --- external programs ------------------------------------------------------


@needs("pocsag")
def test_pager():
    signal = signals.on_air(padded(signals.pocsag(1_234_567, "Test zprava 42", 240_000), 240_000), 240_000, 30_000, 0.4)
    assert any("1234567" in t and "Test zprava 42" in t for t in texts(decode("pocsag", signal, 240_000, 30_000)))


@needs("packet")
def test_packet_radio():
    burst = signals.aprs("OK1ABC", "APRS", "!5004.52N/01426.27E-Test", 240_000)
    signal = signals.on_air(padded(burst, 240_000), 240_000, 30_000, 0.4)
    assert texts(decode("packet", signal, 240_000, 30_000)) == ["OK1ABC>APRS:!5004.52N/01426.27E-Test"]


@needs("adsb")
@pytest.mark.parametrize("offset", [0, 200_000])
def test_aircraft(offset):
    frames = [bytes.fromhex(f) for f in ("8D4840D6202CC371C32CE0576098", "8D40621D58C386435CC412692AD6",
                                         "8D40621D58C382D690C8AC2863A7", "8D485020994409940838175B284F")]
    signal = np.concatenate((np.zeros(240_000), signals.mode_s(frames * 2, 2_400_000), np.zeros(2_400_000)))
    received = signals.on_air(signal, 2_400_000, offset, 0.1)
    rows = {e["row"]["id"]: e["row"] for e in decode("adsb", received, 2_400_000, offset, block=65_536)}
    assert rows["4840D6"]["flight"] == "KLM1023"
    assert (rows["40621D"]["altitude"], rows["40621D"]["lat"], rows["40621D"]["lon"]) == (38_000, 52.2572, 3.91937)
    assert (rows["485020"]["speed"], rows["485020"]["course"], rows["485020"]["climb"]) == (159, 183, -832)


def test_aircraft_table_ignores_other_frames():
    events = []
    table = adsb.AircraftTable(events.append)
    table.message(bytes.fromhex("02E197B00179C3"))
    table.message(bytes(14))
    assert events == [] and table.events() == []
    assert [adsb.longitude_zones(lat) for lat in (0, 52.2572, -87.5)] == [59, 36, 1]


@needs("acars")
def test_acars():
    burst = signals.acars("OK-TST", "OK0123", "H1", "AHOJ PRAHO", -125_000, 960_000)
    signal = signals.on_air(padded(burst, 960_000), 960_000, -100_000, 0.4)
    [event] = decode("acars", signal, 960_000, -100_000)
    assert event["text"] == "OK-TST OK0123 [H1] AHOJ PRAHO" and event["mhz"] == 131.525


@needs("vdl2")
@pytest.mark.parametrize("kind, rate", [("vdl2", 2_400_000), ("hfdl", 240_000)])
def test_digital_aircraft_links_start_and_accept_samples(kind, rate):
    noise = signals.on_air(np.zeros(rate * 2, dtype=complex), rate, 0, 1.0)
    decoder = SPECS[kind].create(lambda event: None, "")
    channel = Channelizer(rate, 0.0, decoder.rate, decoder.width)
    try:
        for i in range(0, noise.size - 16_383, 16_384):
            decoder.process(channel.process(noise[i : i + 16_384]))
        assert decoder._process is not None and decoder._process.poll() is None
        decoder.finish()
        assert decoder._process.returncode == 0
    finally:
        decoder.close()


def test_aircraft_data_lines():
    lines = []
    reader = AircraftData(lines.append)
    reader.line('{"vdl2":{"freq":136975000,"avlc":{"src":{"addr":"49D123"},"acars":'
                '{"reg":".OK-TST","label":"H1","flight":"OK0123","msg_text":"HELLO"}}}}')
    reader.line('{"hfdl":{"freq":8942000,"lpdu":{"type":{"name":"Logon"},"src":{"type":"Aircraft","id":7},'
                '"dst":{"type":"Ground station","name":"Shannon"}}}}')
    assert texts(lines) == ["OK-TST OK0123 [H1] HELLO", "7 to Shannon Logon"]


@needs("ft8")
def test_ft8_waits_for_the_time_slot(tmp_path):
    import subprocess
    import wave

    from scipy.signal import hilbert

    name = tmp_path / "ft8.wav"
    subprocess.run([decoders.base.find_program("gen_ft8"), "CQ OK1ABC JO70", str(name), "1200"],
                   check=True, capture_output=True)
    with wave.open(str(name)) as file:
        audio = np.frombuffer(file.readframes(file.getnframes()), np.int16) / 32_768
    signal = signals.on_air(np.concatenate((hilbert(audio), np.zeros(12_000))), 12_000, 0, 2.0)
    events, now = [], [0.0]
    decoder = Ft8(events.append, clock=lambda: now[0])
    for i in range(0, signal.size, 1_200):
        decoder.process(signal[i : i + 1_200])
        now[0] += 0.1
    decoder.finish()
    assert [(e["text"], e["audio_hz"], e["slot"]) for e in events] == [("CQ OK1ABC JO70", 1_200, 0)]
    assert events[0]["place"] == {"id": "OK1ABC", "lat": 50.5, "lon": 15.0, "detail": "JO70"}


def in_time(kind, signal, rate=12_000):
    """Everything a decoder with time slots finds in a signal that begins with one."""
    events, now = [], [0.0]
    decoder = kind(events.append, clock=lambda: now[0])
    for i in range(0, signal.size, rate // 10):
        decoder.process(signal[i : i + rate // 10])
        now[0] = (i + rate // 10) / rate + 1e-6
    decoder.finish()
    decoder.close()
    return events


def hiss_for(snr, rate=12_000):
    """Noise for on_air(), so that a signal has this strength in 2500 Hz."""
    return (rate / 2_500 / 10 ** (snr / 10)) ** 0.5


@needs("ft8")
@pytest.mark.parametrize("fast, true_snr, late", [
    (False, -15, 0.0), (False, -5, 0.5), (False, 10, 0.0), (True, -10, 0.0), (True, 5, 0.6), (True, 5, -0.4)])
def test_ft8_strength(tmp_path, fast, true_snr, late):
    import subprocess
    import wave

    from scipy.signal import hilbert

    name = tmp_path / "ft8.wav"
    subprocess.run([decoders.base.find_program("gen_ft8"), "CQ OK1ABC JO70", str(name), "1200", *(["-ft4"] * fast)],
                   check=True, capture_output=True)
    with wave.open(str(name)) as file:
        audio = np.frombuffer(file.readframes(file.getnframes()), np.int16) / 32_768
    signal = hilbert(audio)
    signal /= np.abs(signal).max()
    # Stations begin 0.5 s into their slot.
    signal = signal[np.argmax(np.abs(signal) > 0.5) :]
    signal = np.concatenate((np.zeros(int((0.5 + late) * 12_000)), signal))
    slot = 90_000 if fast else 180_000
    signal = np.concatenate((signal, np.zeros(2 * slot)))[: slot + 6_000]
    [event] = in_time(lambda emit, clock: Ft8(emit, "FT4" if fast else "FT8", clock),
                      signals.on_air(signal, 12_000, 0, hiss_for(true_snr)))
    assert event["text"] == "CQ OK1ABC JO70" and abs(event["snr"] - true_snr) <= 2


@needs("wspr")
def test_wspr():
    two = signals.wspr("OK1ABC", "JO70", 23, 12_000, 1_480) + 0.5 * signals.wspr("G4XYZ", "IO91", 37, 12_000, 1_555)
    signal = np.concatenate((two, np.zeros(12_000)))
    events = in_time(Wspr, signals.on_air(signal, 12_000, 0, hiss_for(-18)))
    found = {e["text"]: e for e in events}
    assert set(found) == {"OK1ABC JO70 23", "G4XYZ IO91 37"}
    first = found["OK1ABC JO70 23"]
    assert abs(first["audio_hz"] - 1_480) <= 1 and abs(first["snr"] + 18) <= 2 and first["slot"] == 0
    assert first["place"] == {"id": "OK1ABC", "lat": 50.5, "lon": 15.0, "detail": "JO70, 0.2 W"}


@needs("wspr")
def test_wspr_started_a_little_late():
    signal = np.concatenate((signals.wspr("OK1ABC", "JO70", 23, 12_000, 1_500), np.zeros(12_000)))
    signal = signals.on_air(signal, 12_000, 0, hiss_for(-10))
    events, now = [], [4.0]
    decoder = Wspr(events.append, clock=lambda: now[0])
    for i in range(48_000, signal.size, 1_200):
        now[0] = i / 12_000
        decoder.process(signal[i : i + 1_200])
    decoder.finish()
    assert texts(events) == ["OK1ABC JO70 23"]


@pytest.mark.parametrize("kind, text, found", [
    ("ft8", "CQ OK1ABC JO70", ("OK1ABC", "JO70")), ("ft8", "CQ DX OK1ABC JO70", ("OK1ABC", "JO70")),
    ("ft8", "DL1XYZ OK1ABC JO70", ("OK1ABC", "JO70")), ("ft8", "CQ OL100RAF", ("OL100RAF", "")),
    ("ft4", "CQ TEST 3DA0RU KG53", ("3DA0RU", "KG53")), ("ft8", "CQ OK/DL1XYZ/P", ("OK/DL1XYZ/P", "")),
    ("ft8", "DL1XYZ OK1ABC -12", None), ("ft8", "DL1XYZ OK1ABC RR73", None), ("ft8", "DL1XYZ <OK1ABC> JO70", None),
    ("ft8", "CQ <...> JO70", None), ("ft8", "TNX BOB 73 GL", None), ("ft8", "CQ", None), ("ft8", "", None),
    ("ft8", "CQ JO70", None), ("wspr", "OK1ABC JO70 23", ("OK1ABC", "JO70")), ("wspr", "PJ4/K1ABC 37", ("PJ4/K1ABC", "")),
    ("wspr", "<OK1ABC> JO70FC 23", None), ("wspr", "nonsense", None),
])
def test_who_sent_it(kind, text, found):
    assert places.sender(kind, text) == found


def dmr_call(seconds, rate=48_000):
    frames = [signals.speech(30 + i // 9 % 30, 18, i) for i in range(int(seconds * 50))]
    return signals.dmr(frames, 9_112, 2_300_123, rate)


@needs("dmr")
@pytest.mark.parametrize("noise", [0.1, 0.5])
def test_dmr_voice(noise):
    events = []
    decoder = SPECS["dmr"].create(events.append, "")
    channel = Channelizer(240_000, 30_000, decoder.rate, decoder.width)
    signal = signals.on_air(padded(dmr_call(3.6, 240_000), 240_000), 240_000, 30_000, noise)
    try:
        for i in range(0, signal.size - 16_383, 16_384):
            decoder.process(channel.process(signal[i : i + 16_384]))
        decoder.finish()
    finally:
        decoder.close()
    assert texts(e for e in events if e["type"] == "message") == ["Slot 1: 2300123 to group 9112"]
    sound = np.concatenate([np.frombuffer(e["pcm"], "<f4") for e in events if e["type"] == "sound"])
    assert 3.3 < sound.size / 48_000 < 4.0
    assert 0.02 < np.sqrt(np.mean(sound**2)) < 0.5 and np.abs(sound).max() <= 1.1


def test_dmr_log_and_slots():
    lines = []
    reader = Dmr(lines.append)
    for _ in range(3):
        reader.line("\x1b[32m SLOT 2 TGT=9 SRC=2300001 Private Call \x1b[0m")
    reader.line("\x1b[31m SLOT 1 TGT=5 SRC=6 Group Encrypted Call")
    reader.line("00:50:18 Sync: +DMR  [slot1]  slot2  | Color Code=01 | IDLE")
    assert texts(lines) == ["Slot 2: 2300001 privately to 9", "Slot 1: 6 to group 5 (encrypted, no sound)"]

    chooser = SlotChooser()
    one, two, quiet = (np.tile(np.array(pair, dtype=np.int16), (4_000, 1)) for pair in ((5, 0), (7, 9), (0, 9)))
    heard = [int(chooser.choose(part)[0]) for part in (one, two, quiet, quiet, quiet, two)]
    assert heard == [5, 7, 0, 0, 9, 9]


# --- places for the map ------------------------------------------------------


@pytest.mark.parametrize("text, found", [
    ("CQ OK1ABC JO70", ("OK1ABC", 50.5, 15.0)),
    ("CQ DX PY2XYZ GG66", ("PY2XYZ", -23.5, -47.0)),
    ("DL1XYZ <OK1ABC/P> FN42", ("OK1ABC/P", 42.5, -71.0)),
    ("DL1XYZ OK1ABC RR73", None), ("DL1XYZ OK1ABC R-12", None), ("CQ OK1ABC", None), ("HELLO WORLD JO70", None), ("", None),
])
def test_place_in_ft8(text, found):
    place = places.from_ft8(text)
    assert (place and (place["id"], place["lat"], place["lon"])) == found


@pytest.mark.parametrize("text, found", [
    ("OK1ABC>APRS:!5004.52N/01426.27E-Test", ("OK1ABC", 50.07533, 14.43783, "Test")),
    ("PY2XYZ-9>APRS,WIDE1-1:@092345z2330.00S/04637.50W>", ("PY2XYZ-9", -23.5, -46.625, None)),
    ("N0CALL>APRS:=/5L!!<*e7>7P[note", ("N0CALL", 49.5, -72.75, "note")),
    ("OK0ABC>APRS:;OK0DEF   *111111z5004.52N/01426.27ErRepeater", ("OK0DEF", 50.07533, 14.43783, "Repeater")),
    ("OK1ABC>APRS:)Shop!5004.52N/01426.27E-", ("Shop", 50.07533, 14.43783, None)),
    ("OK1ABC>APRS:!0000.00N/00000.00E-", None), ("OK1ABC>APRS:!9904.52N/01426.27E-", None),
    ("OK1ABC>APRS:>status 5004.52N", None), ("OK1ABC>APRS::DL1XYZ   :hello", None), ("nothing", None), ("A>B:", None),
])
def test_place_in_aprs(text, found):
    place = places.from_aprs(text)
    if found is None:
        assert place is None
        return
    assert (place["id"], place.get("detail")) == (found[0], found[3])
    assert (place["lat"], place["lon"]) == pytest.approx(found[1:3], abs=0.001)


def test_place_in_hfdl():
    lines = []
    reader = AircraftData(lines.append)
    reader.line('{"hfdl":{"freq":8942000,"lpdu":{"src":{"id":7},"dst":{"id":1},"hfnpdu":{"flight_id":"OK0123",'
                '"pos":{"lat":51.25,"lon":-20.5}}}}}')
    reader.line('{"hfdl":{"freq":8942000,"lpdu":{"src":{"id":7},"hfnpdu":{"flight_id":"OK0123","pos":{"lat":180.0,"lon":180.0}}}}}')
    assert lines[0]["text"] == "7 to 1 OK0123 at 51.25, -20.50" and lines[0]["place"]["id"] == "OK0123"
    assert "place" not in lines[1]


# --- the server -------------------------------------------------------------


@pytest.fixture
def app():
    return create_app(Settings(source="sim", admin_password="long-password", max_decoders=2))


def status(ws):
    while (event := ws.receive_json())["type"] != "status":
        pass
    return event


def test_decoder_follows_the_listener_and_is_shared(app):
    with TestClient(app) as client:
        manager = app.state.pipeline.decoders
        with client.websocket_connect("/ws/decoder?cid=a&kind=rds") as a:
            assert status(a)["state"] == "running"
            with client.websocket_connect("/ws/decoder?cid=b&kind=rds") as b:
                assert status(b)["state"] == "running"
                assert manager.active == 1
                assert client.post("/api/tune?cid=b", json={"freq": 101_200_000}).status_code == 200
                assert b.receive_json() == {"type": "retuned", "hz": 101_200_000}
                assert status(b)["hz"] == 101_200_000
                assert manager.active == 2
                with client.websocket_connect("/ws/decoder?cid=c&kind=cw") as c:
                    assert c.receive_json()["state"] == "refused"
        deadline = time.monotonic() + 3
        while manager.active:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert client.get("/api/status").json()["total_clients"] == 0


@needs("adsb")
def test_service_outside_the_band_says_so(app):
    with TestClient(app) as client, client.websocket_connect("/ws/decoder?cid=a&kind=adsb") as ws:
        assert status(ws)["state"] == "outside"


def test_pagers_are_for_the_admin(app):
    with TestClient(app, base_url="https://sdr.example", client=("192.0.2.1", 5)) as client:
        listed = {d["key"]: d for d in client.get("/api/decoders").json()}
        assert not listed["pocsag"]["allowed"] and listed["rds"]["allowed"]
        with client.websocket_connect("/ws/decoder?cid=a&kind=pocsag") as ws:
            assert "private" in ws.receive_json()["text"]
        client.post("/api/login", json={"password": "long-password"})
        assert {d["key"]: d for d in client.get("/api/decoders").json()}["pocsag"]["allowed"]


def test_voice_decoder_replaces_the_raw_sound(app, monkeypatch):
    class Speaker(decoders.Decoder):
        def process(self, iq):
            self.emit({"type": "sound", "pcm": np.full(10, 0.25, "<f4").tobytes()})

    spec = dataclasses.replace(SPECS["dmr"], create=lambda emit, mode: Speaker(emit), program=None)
    monkeypatch.setitem(SPECS, "dmr", spec)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/audio?cid=a") as sound, client.websocket_connect("/ws/audio?cid=b") as other:
            assert len(sound.receive_bytes()) > 40
            with client.websocket_connect("/ws/decoder?cid=a&kind=dmr") as ws:
                assert status(ws)["state"] == "running"
                while len(sound.receive_bytes()) != 40:  # what was already on its way
                    pass
                assert [len(sound.receive_bytes()) for _ in range(5)] == [40] * 5
                assert len(other.receive_bytes()) > 40
            while len(sound.receive_bytes()) == 40:
                pass


def test_unknown_decoder_and_switched_off():
    with TestClient(create_app(Settings(source="sim", max_decoders=0))) as client:
        assert client.get("/api/decoders").json() == []
        with client.websocket_connect("/ws/decoder?cid=a&kind=rds") as ws:
            assert ws.receive_json()["state"] == "refused"


def test_programs_do_not_see_the_password(monkeypatch):
    monkeypatch.setenv("SDR_ADMIN_PASSWORD", "long-password")
    assert "SDR_ADMIN_PASSWORD" not in decoders.base.program_environment()

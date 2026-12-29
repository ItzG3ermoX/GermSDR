"""RSP1 (MSi.SDR) support, against a stand-in for libmirisdr."""

import ctypes
import threading
import time

import numpy as np
import pytest

from backend import mirisdr
from backend.capture import IQRingBuffer, build_capture_source
from backend.config import Settings
from backend.pipeline import SdrPipeline
from backend.state import RadioConfig, RadioState

STATION = 100_000_000


class FakeLibrary:
    """One tone at STATION and a DC offset; the gain really scales the tone."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.present = True
        self.gain = 0
        self.freq = 0
        self.rate = 0
        self.running = False
        self.cancel = threading.Event()

    def mirisdr_get_device_count(self):
        return int(self.present)

    def mirisdr_get_device_name(self, index):
        return b"Fake"

    def mirisdr_open(self, pointer, index):
        pointer._obj.value = 1
        return 0

    def mirisdr_close(self, dev):
        assert not self.running, "closed while streaming"
        self.calls.append(("close",))
        return 0

    def mirisdr_cancel_async(self, dev):
        self.cancel.set()
        return 0

    def mirisdr_read_async(self, dev, callback, context, count, length):
        self.running = True
        self.cancel.clear()
        n = np.arange(length // 4)
        while self.present and not self.cancel.wait(0.002):
            level = min(0.9, 0.2 * 10 ** ((self.gain - 60) / 20))
            tone = level * np.exp(2j * np.pi * ((STATION - self.freq) / self.rate * n % 1.0)) + 0.05
            raw = np.empty(length // 2, dtype=np.int16)
            raw[0::2], raw[1::2] = tone.real * 32767, tone.imag * 32767
            callback(raw.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), length, None)
        self.running = False
        return 0

    def __getattr__(self, name):
        def call(dev, *args):
            self.calls.append((name.removeprefix("mirisdr_"), *args))
            if name == "mirisdr_set_tuner_gain":
                self.gain = args[0]
            elif name == "mirisdr_set_center_freq":
                self.freq = args[0]
            elif name == "mirisdr_set_sample_rate":
                self.rate = args[0]
            return 0

        return call


def until(condition, seconds=4.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.fixture
def library(monkeypatch):
    fake = FakeLibrary()
    monkeypatch.setattr(mirisdr, "load_library", lambda: fake)
    monkeypatch.delenv("SDR_GAIN", raising=False)
    return fake


@pytest.fixture
def receiver(library):
    state = RadioState(RadioConfig(center_freq=STATION, sample_rate=2_400_000, gain="30"))
    settings = Settings(source="rsp1", block_size=16_384)
    ring = IQRingBuffer(4, settings.block_size)
    source = build_capture_source(ring, state, settings)
    source.start()
    until(lambda: source.healthy)
    yield source, state, ring
    source.stop()
    assert not library.running


def newest_block(ring):
    ring.clear()
    until(lambda: ring.depth)
    return ring.pop()


def test_station_is_received_next_to_the_spike(receiver, library):
    source, state, ring = receiver
    assert state.tuned_freq == STATION
    assert library.freq == STATION - 240_000
    spectrum = np.abs(np.fft.fft(newest_block(ring)))
    assert np.argmax(spectrum) == round(240_000 / 2_400_000 * spectrum.size)
    assert spectrum[0] < 0.02 * spectrum.max(), "DC spike left"


def test_auto_gain_reaches_its_range(receiver, library):
    source, state, ring = receiver
    assert state.snapshot().gain == "auto"

    def level():
        block = newest_block(ring)
        return 20 * np.log10(max(np.abs(block.real).max(), np.abs(block.imag).max()))

    state.update(gain=90)
    until(lambda: library.gain == 90)
    state.update(gain="auto")
    until(lambda: mirisdr.AGC_LOW_DB - 2 < level() < mirisdr.AGC_HIGH_DB + 1)
    settled = library.gain
    time.sleep(1.0)
    assert library.gain == settled, "hunts"


def test_auto_gain_steps():
    assert mirisdr.next_auto_gain(50, 0.0) == 38
    assert mirisdr.next_auto_gain(50, -5.0) == 47
    assert mirisdr.next_auto_gain(50, -12.0) == 50
    assert mirisdr.next_auto_gain(50, -60.0) == 56
    assert mirisdr.next_auto_gain(101, -60.0) == 102
    assert mirisdr.next_auto_gain(3, 0.0) == 0


def test_retune_does_not_interrupt_the_stream(receiver, library):
    source, state, ring = receiver
    library.calls.clear()
    state.update(center_freq=7_000_000, ppm=10.0, bias_tee=True, wide_filter=True)
    until(lambda: library.freq == round(7_000_000 / 1.00001))
    until(lambda: ("set_bandwidth", 5_000_000) in library.calls)
    assert ("set_bias", 1) in library.calls and ("close",) not in library.calls
    assert source.healthy


def test_survives_unplugging(receiver, library):
    source, state, ring = receiver
    library.present = False
    until(lambda: not source.healthy)
    library.present = True
    until(lambda: source.healthy, 8.0)
    newest_block(ring)


def test_auto_source_falls_back_to_the_rsp1(library, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def without_rtlsdr(name, *args, **kwargs):
        if name == "rtlsdr":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_rtlsdr)
    assert SdrPipeline(Settings(source="auto")).source.name == "rsp1"
    library.present = False
    assert SdrPipeline(Settings(source="auto")).source.name == "simulated"


def test_new_listener_starts_on_the_station(library):
    pipeline = SdrPipeline(Settings(source="rsp1", center_freq=STATION))
    status = pipeline.status_for("new")
    assert status["tuned_freq"] == STATION and status["max_gain"] == 102


def test_rejects_rates_the_chip_cannot_do(library):
    with pytest.raises(ValueError, match="SDR_RATE"):
        SdrPipeline(Settings(source="rsp1", sample_rate=1_000_000))


@pytest.mark.parametrize("rate, narrow, wide", [
    (2_400_000, 1_536_000, 5_000_000), (6_000_000, 6_000_000, 6_000_000), (8_000_000, 8_000_000, 8_000_000),
    (1_300_000, 1_536_000, 1_536_000),
])
def test_filters(rate, narrow, wide):
    assert (mirisdr.filter_width(rate, False), mirisdr.filter_width(rate, True)) == (narrow, wide)

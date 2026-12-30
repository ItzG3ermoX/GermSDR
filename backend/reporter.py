"""Tells PSK Reporter (pskreporter.info) which radio amateurs were heard.

Off until the admin turns it on. It sends the name the admin chose, the large
locator square of the receiver, and for every station its callsign, locator,
frequency, mode, strength and time. Protocol: https://pskreporter.info/pskdev.html
"""
from __future__ import annotations

import asyncio
import logging
import random
import re
import socket
import struct
import time
from dataclasses import dataclass, field

from .decoders import places


LOGGER = logging.getLogger(__name__)

SERVER = ("report.pskreporter.info", 4739)
SOFTWARE = "GermSDR 1.0"
MODES = {"ft8": "FT8", "ft4": "FT4", "wspr": "WSPR"}
# The rules: at most one packet in five minutes, not on the clock, unless there
# is too much for one; the same station on the same band about once an hour.
PAUSE_SECONDS = 300
AGAIN_SECONDS = 3_600
STATIONS_PER_PACKET = 35  # stays below the usual packet size of networks
MOST_WAITING = 2_000
AUTOMATIC = 1
# W/SWL/BOSTON is what PSK Reporter proposes to listeners without a callsign.
NAME = re.compile(r"(?=.*[A-Z])[A-Z0-9]{1,12}(?:[/-][A-Z0-9]{1,12}){0,3}")

ENTERPRISE = 30351
RECEIVER, SENDER = 0x9992, 0x9993
VARIABLE = 0xFFFF


def _fields(*fields: tuple[int, int]) -> bytes:
    return b"".join(struct.pack("!HHI", 0x8000 | number, size, ENTERPRISE) for number, size in fields)


def _set(number: int, content: bytes) -> bytes:
    content += bytes(-len(content) % 4)
    return struct.pack("!HH", number, 4 + len(content)) + content


def _text(value: str) -> bytes:
    data = value.encode("utf-8")[:254]
    return bytes((len(data),)) + data


# What the records below consist of. Field numbers are PSK Reporter's own.
TEMPLATES = (
    _set(3, struct.pack("!HHH", RECEIVER, 4, 1)  # receiver, its locator, software, antenna
         + _fields((2, VARIABLE), (4, VARIABLE), (8, VARIABLE), (9, VARIABLE)))
    # station, frequency, strength, mode, source, its locator, time
    + _set(2, struct.pack("!HH", SENDER, 7)
           + _fields((1, VARIABLE), (5, 4), (6, 1), (10, VARIABLE), (11, 1), (3, VARIABLE)) + struct.pack("!HH", 150, 4))
)


@dataclass(frozen=True)
class Heard:
    call: str
    grid: str
    hz: int
    snr: int
    mode: str
    time: int


@dataclass
class ReportSettings:
    on: bool = False
    name: str = ""
    antenna: str = ""

    @classmethod
    def read(cls, data: object) -> ReportSettings:
        if not isinstance(data, dict):
            return cls()
        name = str(data.get("name", ""))
        if not NAME.fullmatch(name):
            return cls()
        return cls(data.get("on") is True, name, str(data.get("antenna", ""))[:60])


def packet(stations: list[Heard], settings: ReportSettings, locator: str, sequence: int, session: int,
           templates: bool, now: float) -> bytes:
    body = TEMPLATES if templates else b""
    body += _set(RECEIVER, _text(settings.name) + _text(locator) + _text(SOFTWARE) + _text(settings.antenna))
    body += _set(SENDER, b"".join(
        _text(s.call) + struct.pack("!Ib", s.hz, s.snr) + _text(s.mode) + bytes((AUTOMATIC,)) + _text(s.grid)
        + struct.pack("!I", s.time) for s in stations
    ))
    return struct.pack("!HHIII", 10, 16 + len(body), int(now), sequence & 0xFFFFFFFF, session) + body


@dataclass
class Reporter:
    settings: ReportSettings
    locator: str = ""
    genuine: bool = True  # never report what the simulated receiver "hears"
    sent: int = 0
    last: float | None = None
    problem: str = ""
    server: tuple[str, int] = SERVER
    _waiting: dict[tuple[str, int, str], Heard] = field(default_factory=dict)
    _reported: dict[tuple[str, int, str], tuple[float, str]] = field(default_factory=dict)
    _socket: socket.socket | None = None
    _session: int = field(default_factory=lambda: random.getrandbits(32))
    _packets: int = 0
    _templates_at: float = 0.0
    _task: asyncio.Task[None] | None = None

    @property
    def active(self) -> bool:
        return self.settings.on and bool(self.settings.name and self.locator) and self.genuine

    def heard(self, kind: str, dial_hz: int, event: dict[str, object]) -> None:
        """A decoded message, whichever browser asked for it."""
        if kind not in MODES or not self.active or event.get("type") != "message":
            return
        station = places.sender(kind, str(event["text"]))
        if station is None or "snr" not in event or station[0] == self.settings.name:
            return
        call, grid = station
        found = Heard(call, grid, dial_hz + int(event["audio_hz"]), max(-60, min(60, round(event["snr"]))),
                      MODES[kind], int(event["slot"]))
        key = (call, found.hz // 1_000_000, found.mode)
        before = self._reported.get(key)
        if before is not None and time.time() - before[0] < AGAIN_SECONDS and grid in ("", before[1]):
            return
        waiting = self._waiting.get(key)
        if waiting is None and len(self._waiting) >= MOST_WAITING:
            return
        if waiting is None or grid or not waiting.grid:  # a message with the locator says more
            self._waiting[key] = found

    def change(self, settings: ReportSettings, locator: str) -> None:
        if not settings.on or settings.name != self.settings.name or locator[:4] != self.locator:
            self._waiting.clear()
            self._reported.clear()
        self.settings = settings
        # Never more exact than the large square, whatever is stored.
        self.locator = locator[:4]
        self.problem = ""

    def status(self) -> dict[str, object]:
        problem = self.problem
        if self.settings.on and not self.genuine:
            problem = "No real receiver is connected, so nothing is sent"
        elif self.settings.on and not self.locator:
            problem = "Pick your city first"
        return {
            "on": self.settings.on, "name": self.settings.name, "antenna": self.settings.antenna,
            "waiting": len(self._waiting), "sent": self.sent, "last": self.last, "problem": problem,
        }

    def _send(self, data: list[bytes]) -> None:
        """Always from the same port: that is how the server knows the templates."""
        address = socket.getaddrinfo(*self.server, socket.AF_INET, socket.SOCK_DGRAM)[0][4]
        if self._socket is None:
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for one in data:
            self._socket.sendto(one, address)

    async def flush(self) -> None:
        if not self.active or not self._waiting:
            return
        now = time.time()
        keys, stations = list(self._waiting), list(self._waiting.values())
        packets, sequence = [], self.sent
        templates_at = self._templates_at
        for i in range(0, len(stations), STATIONS_PER_PACKET):
            part = stations[i : i + STATIONS_PER_PACKET]
            templates = self._packets + len(packets) < 3 or now - templates_at > 3_600
            if templates:
                templates_at = now
            packets.append(packet(part, self.settings, self.locator, sequence, self._session, templates, now))
            sequence += len(part)
        self._waiting.clear()
        try:
            await asyncio.to_thread(self._send, packets)
        except OSError as exc:
            LOGGER.warning("Cannot reach PSK Reporter: %s", exc)
            self.problem = "PSK Reporter could not be reached; trying again"
            for key, station in zip(keys, stations):
                self._waiting.setdefault(key, station)
            return
        self.problem = ""
        self._packets += len(packets)
        self._templates_at = templates_at
        self.sent, self.last = sequence, now
        self._reported = {k: v for k, v in self._reported.items() if now - v[0] < AGAIN_SECONDS}
        self._reported.update((key, (now, station.grid)) for key, station in zip(keys, stations))

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(PAUSE_SECONDS + random.uniform(5, 45))
            try:
                await self.flush()
            except Exception:
                LOGGER.exception("Reporting to PSK Reporter failed")

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="psk-reporter")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        if self._socket is not None:
            self._socket.close()
            self._socket = None

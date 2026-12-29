"""Reads ADS-B messages (Mode S extended squitter) into a table of aircraft."""
from __future__ import annotations

import math
import time

from .base import Emit

CALLSIGN = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ##### ###############0123456789######"
PAIR_SECONDS = 10.0


def _bits(message: int, first: int, last: int) -> int:
    """Bits ``first`` to ``last`` (counted from 1) of the 56-bit content."""
    return (message >> (56 - last)) & ((1 << (last - first + 1)) - 1)


def longitude_zones(latitude: float) -> int:
    if abs(latitude) >= 87:
        return 1 if abs(latitude) > 87 else 2
    if latitude == 0:
        return 59
    ratio = 1 - (1 - math.cos(math.pi / 30)) / math.cos(math.radians(latitude)) ** 2
    return int(2 * math.pi / math.acos(ratio))


def position(even: tuple[int, int], odd: tuple[int, int], newest_odd: bool) -> tuple[float, float] | None:
    """Latitude and longitude from a pair of compact position reports."""
    lat0, lon0, lat1, lon1 = (value / 131_072 for value in (*even, *odd))
    j = math.floor(59 * lat0 - 60 * lat1 + 0.5)
    latitudes = [6.0 * (j % 60 + lat0), 360 / 59 * (j % 59 + lat1)]
    latitudes = [lat - 360 if lat >= 270 else lat for lat in latitudes]
    if any(abs(lat) > 90 for lat in latitudes) or longitude_zones(latitudes[0]) != longitude_zones(latitudes[1]):
        return None  # the aircraft crossed a zone between the two
    latitude = latitudes[newest_odd]
    zones = longitude_zones(latitude)
    n = max(1, zones - newest_odd)
    m = math.floor(lon0 * (zones - 1) - lon1 * zones + 0.5)
    longitude = 360 / n * (m % n + (lon1 if newest_odd else lon0))
    return latitude, longitude - 360 if longitude >= 180 else longitude


def altitude_feet(code: int) -> int | None:
    if not code & 0x10:  # old 100-foot steps, only some very high aircraft
        return None
    return ((code >> 5) << 4 | (code & 0xF)) * 25 - 1_000


class AircraftTable:
    def __init__(self, emit: Emit):
        self._emit = emit
        self._aircraft: dict[str, dict[str, object]] = {}
        self._reports: dict[str, dict[int, tuple[float, int, int]]] = {}
        self._sent: dict[str, float] = {}

    def message(self, frame: bytes) -> None:
        # Only frames whose checksum stands for itself (17, and 18 from ground
        # equipment); dump1090 has already checked it.
        if len(frame) != 14 or frame[0] >> 3 not in (17, 18):
            return
        address = frame[1:4].hex().upper()
        content = int.from_bytes(frame[4:11], "big")
        kind = _bits(content, 1, 5)
        row: dict[str, object] = {}
        now = time.monotonic()
        if 1 <= kind <= 4:
            letters = [CALLSIGN[_bits(content, 9 + 6 * i, 14 + 6 * i)] for i in range(8)]
            name = "".join(letters).strip()
            if name and "#" not in name:
                row["flight"] = name
        elif 9 <= kind <= 18 or 20 <= kind <= 22:
            if kind <= 18:
                altitude = altitude_feet(_bits(content, 9, 20))
                if altitude is not None:
                    row["altitude"] = altitude
            odd = _bits(content, 22, 22)
            reports = self._reports.setdefault(address, {})
            reports[odd] = (now, _bits(content, 23, 39), _bits(content, 40, 56))
            if len(reports) == 2 and abs(reports[0][0] - reports[1][0]) < PAIR_SECONDS:
                place = position(reports[0][1:], reports[1][1:], bool(odd))
                if place is not None:
                    row["lat"], row["lon"] = round(place[0], 5), round(place[1], 5)
        elif kind == 19:
            subtype = _bits(content, 6, 8)
            if subtype in (1, 2):
                scale = 4 if subtype == 2 else 1
                east, north = _bits(content, 15, 24), _bits(content, 26, 35)
                if east and north:
                    x = (east - 1) * scale * (-1 if _bits(content, 14, 14) else 1)
                    y = (north - 1) * scale * (-1 if _bits(content, 25, 25) else 1)
                    row["speed"] = round(math.hypot(x, y))
                    row["course"] = round(math.degrees(math.atan2(x, y)) % 360)
            climb = _bits(content, 38, 46)
            if climb:
                row["climb"] = (climb - 1) * 64 * (-1 if _bits(content, 37, 37) else 1)
        if not row:
            return
        aircraft = self._aircraft.pop(address, {"id": address})
        news = any(aircraft.get(name) is None for name in row)
        aircraft.update(row, seen=int(time.time()))
        self._aircraft[address] = aircraft
        if len(self._aircraft) > 500:
            oldest = next(iter(self._aircraft))
            for table in (self._aircraft, self._reports, self._sent):
                table.pop(oldest, None)
        if news or now - self._sent.get(address, -9.0) >= 1.0:
            self._sent[address] = now
            self._emit({"type": "row", "row": dict(aircraft)})

    def events(self) -> list[dict[str, object]]:
        limit = time.time() - 120
        return [{"type": "row", "row": dict(a)} for a in list(self._aircraft.values()) if a["seen"] > limit]

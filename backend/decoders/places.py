"""Finds the sender's position in decoded messages, for the map."""
from __future__ import annotations

import re

Place = dict[str, object]

GRID = re.compile(r"[A-R]{2}[0-9]{2}")
CALLSIGN = re.compile(r"(?=[A-Z0-9/]*[A-Z])(?=[A-Z0-9/]*[0-9])[A-Z0-9/]{3,13}")
# A callsign as radio amateurs have them, maybe with a country before or /P after it.
AMATEUR = re.compile(
    r"(?:[A-Z0-9]{1,4}/)?(?:[A-Z]{1,2}|[A-Z][0-9]|[0-9][A-Z]{1,2})[0-9]{1,4}[A-Z]{1,6}(?:/[A-Z0-9]{1,4})?")
PLAIN = re.compile(r"(\d\d)([0-5][\d ]\.[\d ]{2})([NS])[!-~](\d{3})([0-5][\d ]\.[\d ]{2})([EW])[!-~]")
PACKED = re.compile(r"[/\\A-Za-j]([!-{]{4})([!-{]{4})[!-~]")
TIME = re.compile(r"\d{6}[zh/]")


def place(name: str, lat: float, lon: float, detail: str = "") -> Place | None:
    # 0, 0 is what broken positioning reports, not a ship off Africa.
    if not name or not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
        return None
    found: Place = {"id": name, "lat": round(lat, 5), "lon": round(lon, 5)}
    if detail:
        found["detail"] = detail
    return found


def grid_centre(grid: str) -> tuple[float, float]:
    """Middle of a locator square such as JO70: 2 by 1 degrees."""
    lon = (ord(grid[0]) - 65) * 20 + int(grid[2]) * 2 + 1 - 180
    lat = (ord(grid[1]) - 65) * 10 + int(grid[3]) + 0.5 - 90
    return lat, lon


def from_ft8(text: str) -> Place | None:
    """CQ OK1ABC JO70 or DL1XYZ OK1ABC JO70: the sender and then the locator."""
    words = text.split()
    if len(words) < 3 or not GRID.fullmatch(words[-1]) or words[-1] == "RR73":
        return None  # RR73 means "received, best regards", and lies in the Arctic
    name = words[-2].strip("<>")
    if not CALLSIGN.fullmatch(name):
        return None
    return place(name, *grid_centre(words[-1]), words[-1])


def from_wspr(text: str) -> Place | None:
    """OK1ABC JO70 23: the sender, the locator and the power in dBm."""
    words = text.split()
    if len(words) != 3 or not GRID.fullmatch(words[1][:4]) or not CALLSIGN.fullmatch(words[0].strip("<>")):
        return None
    watts = 10 ** (int(words[2]) / 10) / 1_000
    return place(words[0].strip("<>"), *grid_centre(words[1][:4]), f"{words[1]}, {watts:.2g} W")


def sender(kind: str, text: str) -> tuple[str, str] | None:
    """Callsign and locator ("" = not said) of who sent this, only if both the
    message and the callsign leave no doubt. For reports to others."""
    words = text.split()
    grid = ""
    if kind == "wspr":
        if len(words) not in (2, 3):
            return None
        call = words[0]
        if len(words) == 3:
            grid = words[1]
    else:
        if len(words) > 2 and GRID.fullmatch(words[-1]) and words[-1] != "RR73":
            grid = words.pop()
        elif not words or words[0] != "CQ":
            return None  # as WSJT-X does: calls to everybody, or with a locator
        if len(words) < 2:
            return None
        call = words[-1]
    # <OK1ABC> came as a short checksum that several callsigns share.
    if not AMATEUR.fullmatch(call) or (grid and not re.fullmatch(r"[A-R]{2}[0-9]{2}(?:[A-X]{2})?", grid)):
        return None
    return call, grid


def _degrees(whole: str, minutes: str, side: str) -> float:
    value = int(whole) + float(minutes.replace(" ", "5")) / 60  # blanks: rounded on purpose
    return -value if side in "SW" else value


def _base91(text: str) -> int:
    value = 0
    for letter in text:
        value = value * 91 + ord(letter) - 33
    return value


def from_aprs(text: str) -> Place | None:
    """SENDER>TARGET,PATH:content, with a plain or a compressed position."""
    header, colon, content = text.partition(":")
    name = header.partition(">")[0].strip()
    if not colon or not content or not name:
        return None
    kind, rest = content[0], content[1:]
    if kind == ";" and len(rest) > 17 and rest[9] == "*":  # an object somebody reports
        name, rest = rest[:9].strip(), rest[10:]
    elif kind == ")" and (item := re.match(r"([ -~]{3,9})!", rest)):
        name, rest = item[1].strip(), rest[item.end():]
    elif kind not in "!=/@":
        return None
    if TIME.match(rest):
        rest = rest[7:]
    if match := PLAIN.match(rest):
        note = rest[match.end():].strip()
        return place(name, _degrees(*match.group(1, 2, 3)), _degrees(*match.group(4, 5, 6)), note[:80])
    if match := PACKED.match(rest):
        lat, lon = 90 - _base91(match[1]) / 380_926, _base91(match[2]) / 190_463 - 180
        return place(name, lat, lon, rest[13:].strip()[:80])
    return None


def from_hfdl(message: dict) -> Place | None:
    data = (message.get("lpdu") or {}).get("hfnpdu") or {}
    position = data.get("pos") or {}
    if "lat" not in position or "lon" not in position:
        return None
    return place(str(data.get("flight_id") or "").strip(), float(position["lat"]), float(position["lon"]))

"""Who is connected, and who may not be: sessions, kick and ban.

Addresses are personal data: they are shown to the admin and never logged. Only
bans are stored, in the data folder.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import ipaddress
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qs

from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse, PlainTextResponse

from .auth import AdminAuth
from .reporter import ReportSettings


LOGGER = logging.getLogger(__name__)

KICKED, BANNED = 4001, 4003  # WebSocket close codes the page understands
KICK_SECONDS = 3_600.0  # the kicked page itself stays out; reloading starts a new session
REMEMBER_SECONDS = 60.0  # a short interruption does not restart the clock
MESSAGES = {
    KICKED: "The admin ended your session",
    BANNED: "You have been banned from this receiver",
}
LOCATOR = re.compile(r"[A-R]{2}[0-9]{2}(?:[A-X]{2})?")


def visitor_address(conn: HTTPConnection) -> str:
    """The visitor's own address, also behind a proxy on this computer or network.

    Cloudflare and nginx tell it in a header. That is believed only from a
    private address: anybody on the internet can send such a header."""
    peer = conn.client.host if conn.client else ""
    try:
        if not ipaddress.ip_address(peer).is_private:
            return peer
    except ValueError:
        return peer
    forwarded = conn.headers.get("x-forwarded-for", "").rpartition(",")[2]
    for claimed in (conn.headers.get("cf-connecting-ip"), conn.headers.get("x-real-ip"), forwarded):
        with contextlib.suppress(ValueError):
            return str(ipaddress.ip_address((claimed or "").strip()))
    return peer


def ban_key(address: str) -> str:
    """What a ban covers. An IPv6 user can change address freely inside a /64."""
    parsed = ipaddress.ip_address(address.partition("/")[0].strip())
    if parsed.version == 6:
        if parsed.ipv4_mapped:
            return str(parsed.ipv4_mapped)
        return str(ipaddress.ip_network((parsed, 64), strict=False))
    return str(parsed)


def browser_name(agent: str) -> str:
    browser = next((name for mark, name in (
        ("Edg", "Edge"), ("OPR/", "Opera"), ("SamsungBrowser", "Samsung Internet"), ("Firefox", "Firefox"),
        ("FxiOS", "Firefox"), ("CriOS", "Chrome"), ("Chrome", "Chrome"), ("Safari", "Safari"),
    ) if mark in agent), "")
    system = next((name for mark, name in (
        ("Android", "Android"), ("iPhone", "iPhone"), ("iPad", "iPad"), ("Windows", "Windows"),
        ("Mac OS", "Mac"), ("CrOS", "ChromeOS"), ("Linux", "Linux"),
    ) if mark in agent), "")
    return " on ".join(part for part in (browser, system) if part) or "unknown program"


@dataclass(eq=False)
class Visit:
    cid: str
    address: str
    country: str
    browser: str
    admin: bool
    since: float = field(default_factory=time.time)
    left: float | None = None
    sockets: set = field(default_factory=set)  # functions that close one


class Store:
    """Small settings file. Without a writable folder it lasts until a restart."""

    def __init__(self, folder: Path):
        self._path = folder / "germsdr.json"
        self.bans: dict[str, dict[str, object]] = {}
        self.locator = ""
        self.reports = ReportSettings()
        try:
            data = json.loads(self._path.read_text("utf-8"))
            for key, ban in data.get("bans", {}).items():
                until = ban.get("until")
                self.bans[ban_key(key)] = {
                    "since": float(ban["since"]), "until": None if until is None else float(until),
                    "note": str(ban.get("note", ""))[:100],
                }
            locator = str(data.get("locator", ""))
            self.locator = locator if LOCATOR.fullmatch(locator) else ""
            self.reports = ReportSettings.read(data.get("psk_reporter"))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            LOGGER.exception("Cannot read %s completely", self._path)

    def save(self) -> bool:
        temporary = self._path.with_suffix(".tmp")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as file:
                json.dump({
                    "bans": self.bans, "locator": self.locator, "psk_reporter": dataclasses.asdict(self.reports),
                }, file, indent=1)
            os.replace(temporary, self._path)
        except OSError as exc:
            LOGGER.warning("Cannot save %s (%s): bans last until the next restart", self._path, exc)
            return False
        return True


class Visitors:
    def __init__(self, folder: Path):
        self.store = Store(folder)
        self._visits: dict[str, Visit] = {}
        self._kicked: dict[str, float] = {}

    def verdict(self, address: str, cid: str | None) -> int | None:
        """KICKED or BANNED, or None for a welcome visitor."""
        now = time.time()
        with contextlib.suppress(ValueError):
            key = ban_key(address)
            ban = self.store.bans.get(key)
            if ban is not None:
                if ban["until"] is None or ban["until"] > now:
                    return BANNED
                del self.store.bans[key]
        if cid is not None and self._kicked.get(cid, 0.0) > now:
            return KICKED
        return None

    def enter(self, cid: str, conn: HTTPConnection, admin: bool, close) -> Visit:
        now = time.time()
        for old in [c for c, v in self._visits.items() if v.left is not None and now - v.left > REMEMBER_SECONDS]:
            del self._visits[old]
        visit = self._visits.get(cid)
        if visit is None:
            country = conn.headers.get("cf-ipcountry", "")
            visit = self._visits[cid] = Visit(
                cid, "", country if re.fullmatch(r"[A-Z]{2}", country) and country != "XX" else "", "", admin,
            )
        visit.address = visitor_address(conn)
        visit.browser = browser_name(conn.headers.get("user-agent", ""))
        visit.admin = admin
        visit.left = None
        visit.sockets.add(close)
        return visit

    def leave(self, visit: Visit, close) -> None:
        visit.sockets.discard(close)
        if not visit.sockets:
            visit.left = time.time()

    def present(self) -> list[Visit]:
        return sorted((v for v in self._visits.values() if v.sockets), key=lambda v: v.since)

    async def _close(self, visits: list[Visit], code: int) -> None:
        closing = [close(code) for visit in visits for close in tuple(visit.sockets)]
        await asyncio.gather(*closing, return_exceptions=True)

    async def kick(self, cid: str) -> bool:
        visit = self._visits.get(cid)
        if visit is None or not visit.sockets:
            return False
        now = time.time()
        self._kicked = {c: until for c, until in self._kicked.items() if until > now}
        self._kicked[cid] = now + KICK_SECONDS
        await self._close([visit], KICKED)
        return True

    async def ban(self, address: str, hours: float | None, note: str = "") -> tuple[str, bool]:
        key = ban_key(address)
        now = time.time()
        self.store.bans[key] = {"since": now, "until": None if hours is None else now + hours * 3600, "note": note}
        saved = self.store.save()
        banned = []
        for visit in self.present():
            with contextlib.suppress(ValueError):
                if not visit.admin and ban_key(visit.address) == key:
                    banned.append(visit)
        await self._close(banned, BANNED)
        return key, saved

    def unban(self, key: str) -> bool:
        if self.store.bans.pop(key, None) is None:
            return False
        self.store.save()
        return True

    def bans(self) -> list[dict[str, object]]:
        now = time.time()
        return [
            {"address": key, **ban} for key, ban in self.store.bans.items()
            if ban["until"] is None or ban["until"] > now
        ]


class VisitorGate:
    """Notes who opens a connection and turns away who may not."""

    def __init__(self, app, visitors: Visitors, auth: AdminAuth):
        self._app = app
        self._visitors = visitors
        self._auth = auth

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self._app(scope, receive, send)
        conn = HTTPConnection(scope)
        cid = parse_qs(scope.get("query_string", b"").decode("latin-1")).get("cid", [None])[0]
        admin = self._auth.is_admin(conn)
        refused = None if admin else self._visitors.verdict(visitor_address(conn), cid)

        if scope["type"] == "http":
            path = scope["path"]
            if refused is None or path == "/api/health" or (refused == KICKED and not path.startswith("/api/")):
                return await self._app(scope, receive, send)
            text = MESSAGES[refused]
            if path.startswith("/api/"):
                response = JSONResponse({"detail": text, "ended": refused}, 403)
            else:
                response = PlainTextResponse(text, 403)
            return await response(scope, receive, send)

        if refused is not None:
            # Accept first: a refused handshake cannot say why.
            await receive()
            await send({"type": "websocket.accept"})
            await send({"type": "websocket.close", "code": refused, "reason": MESSAGES[refused]})
            return None

        async def close(code: int) -> None:
            await send({"type": "websocket.close", "code": code, "reason": MESSAGES[code]})

        visit = self._visitors.enter(cid or f"anonymous-{id(scope)}", conn, admin, close)
        try:
            await self._app(scope, receive, send)
        finally:
            self._visitors.leave(visit, close)

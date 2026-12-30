"""Admin login: listeners may listen, only the admin controls the receiver.

With SDR_ADMIN_PASSWORD set, the admin logs in and gets a signed cookie. Without
it nobody can log in, and only a browser on the server's own computer
(http://localhost) has control, so a forgotten password never leaves the tuner
or Bias-T open to the network.
"""
from __future__ import annotations

import hashlib
import hmac
import time
from collections import deque
from urllib.parse import urlsplit

from starlette.requests import HTTPConnection

COOKIE_NAME = "germsdr_admin"
SESSION_SECONDS = 30 * 24 * 3600
MIN_PASSWORD_LENGTH = 8
MAX_ATTEMPTS = 10
MAX_ATTEMPTS_PER_PROXY = 60  # all visitors that come through one
ATTEMPT_WINDOW_SECONDS = 60.0

LOCAL_PEERS = {"127.0.0.1", "::1"}
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}
# Any of these means a proxy passed on somebody else's request.
PROXY_HEADERS = ("x-forwarded-for", "x-real-ip", "forwarded", "cf-connecting-ip", "via")


class TooManyAttempts(Exception):
    pass


class AdminAuth:
    def __init__(self, password: str):
        self._password = password.encode()
        # Derived from the password, so a login survives a server restart and
        # changing the password logs everyone out. Same scheme in rust_server.
        self._key = hashlib.sha256(b"germsdr-admin\0" + self._password).digest()
        self._attempts: dict[str, deque[float]] = {}

    @property
    def login_available(self) -> bool:
        return bool(self._password)

    def is_admin(self, conn: HTTPConnection) -> bool:
        if self.login_available:
            return self.valid_token(conn.cookies.get(COOKIE_NAME, ""))
        return _is_local(conn)

    def login(self, visitor: str, password: str, proxy: str = "") -> str | None:
        """Return a session token, or None for a wrong password.

        A visitor's address told by a proxy could be made up by somebody on the
        local network, so the proxy itself has a limit, too."""
        now = time.monotonic()
        limits = [(visitor, MAX_ATTEMPTS)]
        if proxy and proxy != visitor:
            limits.append((f"via {proxy}", MAX_ATTEMPTS_PER_PROXY))
        counted = []
        for name, limit in limits:
            attempts = self._attempts.setdefault(name, deque())
            while attempts and now - attempts[0] > ATTEMPT_WINDOW_SECONDS:
                attempts.popleft()
            if len(attempts) >= limit:
                raise TooManyAttempts
            counted.append(attempts)
        for attempts in counted:
            attempts.append(now)
        if len(self._attempts) > 1_000:
            self._attempts = {
                p: a for p, a in self._attempts.items() if a and now - a[-1] <= ATTEMPT_WINDOW_SECONDS
            }
        if not self.login_available or not hmac.compare_digest(password.encode(), self._password):
            return None
        counted[0].clear()
        return self._sign(int(time.time()) + SESSION_SECONDS)

    def _sign(self, expires: int) -> str:
        mac = hmac.new(self._key, str(expires).encode(), hashlib.sha256).hexdigest()
        return f"{expires}.{mac}"

    def valid_token(self, token: str) -> bool:
        expires, _, _mac = token.partition(".")
        if not (expires.isascii() and expires.isdigit() and len(expires) <= 12):
            return False
        if not hmac.compare_digest(token.encode(), self._sign(int(expires)).encode()):
            return False
        return int(expires) > time.time()


def _is_local(conn: HTTPConnection) -> bool:
    """True for a browser on this very computer, addressed as localhost."""
    if conn.client is None or conn.client.host not in LOCAL_PEERS:
        return False
    if any(name in conn.headers for name in PROXY_HEADERS):
        return False
    host = conn.headers.get("host", "")
    # The name check stops DNS rebinding, the origin check stops other websites
    # open in the same browser from controlling the receiver.
    if urlsplit(f"//{host}").hostname not in LOCAL_HOSTS:
        return False
    origin = conn.headers.get("origin")
    return origin is None or urlsplit(origin).netloc == host


def is_https(conn: HTTPConnection) -> bool:
    return conn.url.scheme == "https" or conn.headers.get("x-forwarded-proto") == "https"

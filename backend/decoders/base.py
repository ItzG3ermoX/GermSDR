from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Callable

import numpy as np


LOGGER = logging.getLogger(__name__)

Emit = Callable[[dict[str, object]], None]


class Decoder:
    """One running decoder. All methods are called on its worker thread, except
    ``emit``, which any thread may call."""

    rate = 48_000  # samples per second it wants
    width: float | None = None  # channel filter; None = all of ``rate``

    def __init__(self, emit: Emit):
        self.emit = emit

    def process(self, iq: np.ndarray) -> None:
        raise NotImplementedError

    def reset(self) -> None:
        """The signal was interrupted."""

    def snapshot(self) -> list[dict[str, object]]:
        """What a listener who joins later should see first."""
        return []

    def abort(self) -> None:
        """Make a blocked ``process`` return. Called from another thread."""

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class Preset:
    label: str
    hz: int
    mode: str


@dataclass(frozen=True)
class Spec:
    key: str
    label: str
    group: str
    help: str
    create: Callable[..., Decoder]  # (emit, mode)
    view: str  # how the page shows it: text, log, rds, table, image, voice
    presets: tuple[Preset, ...] = ()
    # Decoders of a whole service listen here, whatever the listener is tuned to.
    fixed_hz: int | None = None
    span_hz: int = 0  # how much around it is needed
    program: str | None = None
    install: str = ""  # shown when the program is missing
    has_places: bool = False  # senders tell where they are: offer a map
    # Messages meant for one person: pagers. Not for a public page.
    admin_only: bool = False

    @property
    def available(self) -> bool:
        return self.program is None or find_program(self.program) is not None


def decoder_dir() -> Path:
    return Path(os.environ.get("SDR_DECODER_DIR") or "/opt/decoders")


def find_program(name: str) -> str | None:
    own = decoder_dir() / "bin" / name
    return str(own) if own.is_file() else shutil.which(name)


def program_environment() -> dict[str, str]:
    # Not the whole environment: it holds the admin password.
    keep = ("PATH", "HOME", "TMPDIR", "SYSTEMROOT", "TEMP", "TMP")
    env = {name: os.environ[name] for name in keep if name in os.environ}
    env["TZ"] = "UTC"
    env["LC_ALL"] = "C"
    if sys.platform != "win32":
        env["LD_LIBRARY_PATH"] = str(decoder_dir() / "lib")
    return env


class ProgramDecoder(Decoder):
    """Feeds samples to an external program and reads its output lines."""

    program = ""
    arguments: tuple[str, ...] = ()
    speaks = False  # sound on the standard output, text on the error output

    def __init__(self, emit: Emit):
        super().__init__(emit)
        self._process: subprocess.Popen[bytes] | None = None
        self._started_at = 0.0
        self._closed = False

    def encode(self, iq: np.ndarray) -> bytes:
        raise NotImplementedError

    def line(self, text: str) -> None:
        """One line of output. Called on the reader thread."""
        raise NotImplementedError

    def process(self, iq: np.ndarray) -> None:
        data = self.encode(iq)
        if not data or self._closed:
            return
        if self._process is None or self._process.poll() is not None:
            if time.monotonic() - self._started_at < 5.0:
                return
            if self._process is not None:
                LOGGER.warning("%s ended with code %s; restarting it", self.program, self._process.returncode)
            self._start()
        assert self._process is not None and self._process.stdin is not None
        try:
            self._process.stdin.write(data)
            self._process.stdin.flush()
        except (OSError, ValueError):
            pass  # it ended: started again above

    def _start(self) -> None:
        self._started_at = time.monotonic()
        path = find_program(self.program)
        if path is None:
            raise FileNotFoundError(self.program)
        self._process = subprocess.Popen(
            [path, *self.arguments], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if self.speaks else subprocess.DEVNULL,
            env=program_environment(), cwd=tempfile.gettempdir(),
        )
        lines = self._process.stderr if self.speaks else self._process.stdout
        readers = [(self._read, lines)]
        if self.speaks:
            readers.append((self._read_sound, self._process.stdout))
        for reader, pipe in readers:
            threading.Thread(target=reader, args=(pipe,), name=f"{self.program}-output", daemon=True).start()

    def sound(self, data: bytes) -> None:
        """Some sound. Called on a reader thread."""

    def _read_sound(self, pipe: IO[bytes]) -> None:
        with contextlib.suppress(ValueError):  # closed meanwhile
            while (data := pipe.read1(65_536)) and not self._closed:
                self.sound(data)

    def _read(self, pipe: IO[bytes]) -> None:
        with contextlib.suppress(ValueError):
            self._read_lines(pipe)

    def _read_lines(self, pipe: IO[bytes]) -> None:
        for raw in iter(lambda: pipe.readline(65_536), b""):
            if self._closed:
                break
            text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            try:
                self.line(text)
            except Exception:  # odd output must not end the reading
                LOGGER.debug("%s: cannot read %r", self.program, text, exc_info=True)

    def finish(self, timeout: float = 20.0) -> None:
        """End of the signal: let it print what it still has. For tests."""
        if self._process is not None and self._process.stdin is not None:
            self._process.stdin.close()
            self._process.wait(timeout)
            time.sleep(0.2)

    def abort(self) -> None:
        self._closed = True
        if self._process is not None:
            self._process.kill()

    def close(self) -> None:
        self.abort()
        if self._process is not None:
            self._process.wait()
            for pipe in (self._process.stdin, self._process.stdout, self._process.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass


class TextLog:
    """Keeps the last messages for listeners who join later."""

    def __init__(self, emit: Emit, size: int = 60):
        self._emit = emit
        self._last: deque[dict[str, object]] = deque(maxlen=size)

    def add(self, text: str, place: dict[str, object] | None = None, **more: object) -> None:
        event = {"type": "message", "time": int(time.time()), "text": text[:2_000], **more}
        if place is not None:
            event["place"] = place
        self._last.append(event)
        self._emit(event)

    def events(self) -> list[dict[str, object]]:
        return list(self._last)


def load_json(text: str) -> dict:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("not an object")
    return value

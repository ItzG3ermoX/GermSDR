"""Digital voice: speech out of dsd-fme, an optional program."""
from __future__ import annotations

import re
import time

import numpy as np

from .base import Emit, ProgramDecoder, TextLog
from .channel import FmDemodulator, RealResampler, to_int16

COLOURS = re.compile(r"\x1b\[[0-9;]*m")
CALL = re.compile(r"SLOT (\d) TGT=(\d+) SRC=(\d+) (.*)")


class SlotChooser:
    """Two calls can share a channel. Stay with the one that spoke first."""

    HOLD = 8_000  # samples of silence before the other slot may take over

    def __init__(self) -> None:
        self._slot = 0
        self._silent = self.HOLD

    def choose(self, slots: np.ndarray) -> np.ndarray:
        loud = np.abs(slots.astype(np.int32)).max(axis=0) > 0
        if loud[self._slot]:
            self._silent = 0
        else:
            self._silent += len(slots)
            if self._silent > self.HOLD and loud[1 - self._slot]:
                self._slot, self._silent = 1 - self._slot, 0
        return slots[:, self._slot]


class Dmr(ProgramDecoder):
    program = "dsd-fme"
    speaks = True
    rate = 48_000
    width = 12_500
    arguments = ("-fs", "-i", "-", "-o", "-")

    def __init__(self, emit: Emit):
        super().__init__(emit)
        self._fm = FmDemodulator(self.rate)
        self._chooser = SlotChooser()
        self._resampler = RealResampler(8_000, 48_000)
        self._rest = b""
        self._spoke_at = -9.0
        self._log = TextLog(emit)
        self._calls: dict[str, tuple[str, float]] = {}

    def encode(self, iq: np.ndarray) -> bytes:
        return to_int16(self._fm.process(iq) / 8_000)

    def sound(self, data: bytes) -> None:
        data = self._rest + data
        whole = len(data) // 4 * 4
        self._rest = data[whole:]
        if not whole:
            return
        speech = self._chooser.choose(np.frombuffer(data[:whole], dtype="<i2").reshape(-1, 2))
        if time.monotonic() - self._spoke_at > 0.5:
            # A little silence first: the frames of a call arrive unevenly.
            speech = np.concatenate((np.zeros(1_200, dtype=np.int16), speech))
        self._spoke_at = time.monotonic()
        pcm = self._resampler.process(speech / 32_768)
        self.emit({"type": "sound", "pcm": pcm.astype("<f4").tobytes()})

    def line(self, text: str) -> None:
        text = COLOURS.sub("", text)
        match = CALL.search(text)
        if match:
            slot, target, source, kind = match.groups()
            what = "private call to" if "Private" in kind else "group"
            message = f"Slot {slot}: {source} to {what} {target}".replace("to private call to", "privately to")
            if "Encrypted" in kind:
                message += " (encrypted, no sound)"
        elif "Encrypted" in text and (found := re.search(r"SLOT (\d)", text)):
            slot, message = found[1], f"Slot {found[1]}: encrypted, no sound"
        else:
            return
        now = time.monotonic()
        last, seen = self._calls.get(slot, ("", -9.0))
        self._calls[slot] = (message, now)
        if message != last or now - seen > 3.0:  # repeated during the whole call
            self._log.add(message)

    def snapshot(self) -> list[dict[str, object]]:
        return self._log.events()

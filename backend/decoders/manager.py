"""Runs decoders beside the audio. A slow decoder loses its own samples and
nothing else: every one has a thread and a short queue."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..state import RadioConfig
from .base import Decoder, Spec
from .channel import Channelizer


LOGGER = logging.getLogger(__name__)

SETTLE_SECONDS = 0.8  # tuning must rest this long before a decoder follows it
QUEUE_BLOCKS = 40


Play = Callable[[str, bytes], None]  # (listener, 48 kHz float samples)
Heard = Callable[[str, int, dict[str, object]], None]  # (decoder, Hz, event)


class TooManyDecoders(RuntimeError):
    pass


@dataclass(frozen=True)
class Key:
    kind: str
    hz: int
    mode: str


class Runner:
    def __init__(self, spec: Spec, key: Key, play: Play, heard: Heard):
        self.spec = spec
        self.key = key
        self.listeners: set[Subscription] = set()
        self._play = play
        self._heard = heard
        self._blocks: queue.Queue[tuple[np.ndarray, int, int] | None] = queue.Queue(QUEUE_BLOCKS)
        self._loop = asyncio.get_running_loop()
        self._stopped = False
        self._lost = False
        self._status: dict[str, object] | None = None
        self._decoder = spec.create(self.emit, key.mode)
        self._thread = threading.Thread(target=self._run, name=f"decoder-{key.kind}", daemon=True)
        self._thread.start()

    def emit(self, event: dict[str, object]) -> None:
        if not self._stopped:
            with contextlib.suppress(RuntimeError):  # the server is closing
                self._loop.call_soon_threadsafe(self._publish, event)

    def _publish(self, event: dict[str, object]) -> None:
        self._heard(self.key.kind, self.key.hz, event)
        for listener in tuple(self.listeners):
            if event["type"] == "sound":
                self._play(listener.cid, event["pcm"])
            else:
                listener.put(event)

    def _set_status(self, state: str, text: str) -> None:
        status = {"type": "status", "state": state, "text": text, "hz": self.key.hz}
        if status != self._status:
            self._status = status
            self.emit(status)

    def add(self, listener: Subscription) -> None:
        self.listeners.add(listener)
        for event in [self._status, *self._decoder.snapshot()]:
            if event is not None:
                listener.put(event)

    def feed(self, iq: np.ndarray, config: RadioConfig) -> None:
        try:
            self._blocks.put_nowait((iq, config.center_freq, config.sample_rate))
        except queue.Full:
            self._lost = True

    def _run(self) -> None:
        channel: Channelizer | None = None
        tuned: tuple[int, int] | None = None
        decoder = self._decoder
        try:
            while (item := self._blocks.get()) is not None:
                iq, center, rate = item
                offset = self.key.hz - center
                needed = max(decoder.width or decoder.rate, self.spec.span_hz) / 2
                if rate < decoder.rate or abs(offset) + min(needed, 0.1 * rate) > 0.5 * rate:
                    channel = tuned = None
                    self._set_status("outside", "Outside the received band")
                    continue
                if tuned != (center, rate) or self._lost:
                    self._lost = False
                    tuned = (center, rate)
                    channel = Channelizer(rate, float(offset), decoder.rate, decoder.width)
                    decoder.reset()
                self._set_status("running", "Listening")
                assert channel is not None
                decoder.process(channel.process(iq))
        except Exception:
            LOGGER.exception("Decoder %s failed", self.key.kind)
            self._set_status("failed", "The decoder stopped because of an error")
            while self._blocks.get() is not None:
                pass
        finally:
            decoder.close()

    def stop(self) -> None:
        self._stopped = True
        self._decoder.abort()
        while True:  # make room, so the end marker always fits
            try:
                self._blocks.put_nowait(None)
                return
            except queue.Full:
                with contextlib.suppress(queue.Empty):
                    self._blocks.get_nowait()

    def join(self, timeout: float) -> None:
        self._thread.join(timeout)


@dataclass(eq=False)
class Subscription:
    """One browser's decoder window."""

    spec: Spec
    cid: str
    events: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(500))
    runner: Runner | None = None
    wanted: Key | None = None
    wanted_since: float = 0.0

    def put(self, event: dict[str, object]) -> None:
        if self.events.full():  # a stalled browser: keep the newest
            self.events.get_nowait()
        self.events.put_nowait(event)


class DecoderManager:
    def __init__(self, limit: int, play: Play = lambda cid, pcm: None,
                 heard: Heard = lambda kind, hz, event: None):
        self._limit = limit
        self._play = play
        self._heard = heard
        self._runners: dict[Key, Runner] = {}
        self._subscriptions: set[Subscription] = set()

    @property
    def active(self) -> int:
        return len(self._runners)

    @property
    def wanted(self) -> bool:
        return bool(self._subscriptions)

    def speaks_to(self, cid: str) -> bool:
        """This listener hears a decoder instead of the raw signal."""
        return any(s.cid == cid and s.spec.view == "voice" for s in self._subscriptions)

    def used_by(self, cid: str) -> str:
        return next((s.spec.label for s in self._subscriptions if s.cid == cid), "")

    def key_for(self, spec: Spec, tuned_hz: float, mode: str) -> Key:
        if spec.fixed_hz is not None:
            return Key(spec.key, spec.fixed_hz, "")
        return Key(spec.key, int(round(tuned_hz)), mode)

    def subscribe(self, spec: Spec, cid: str, tuned_hz: float, mode: str) -> Subscription:
        key = self.key_for(spec, tuned_hz, mode)
        if key not in self._runners and len(self._runners) >= self._limit:
            raise TooManyDecoders
        subscription = Subscription(spec, cid)
        self._subscriptions.add(subscription)
        subscription.wanted = key
        self._attach(subscription, key)
        return subscription

    def unsubscribe(self, subscription: Subscription) -> None:
        self._subscriptions.discard(subscription)
        self._detach(subscription)

    def _attach(self, subscription: Subscription, key: Key) -> None:
        runner = self._runners.get(key)
        if runner is None:
            runner = self._runners[key] = Runner(subscription.spec, key, self._play, self._heard)
        subscription.runner = runner
        runner.add(subscription)

    def _detach(self, subscription: Subscription) -> None:
        runner, subscription.runner = subscription.runner, None
        if runner is None:
            return
        runner.listeners.discard(subscription)
        if not runner.listeners and self._runners.get(runner.key) is runner:
            del self._runners[runner.key]
            runner.stop()

    def follow(self, tuning) -> None:
        """Move decoders to where their listeners are tuned now.
        ``tuning(cid)`` returns (Hz, mode)."""
        now = time.monotonic()
        for subscription in tuple(self._subscriptions):
            key = self.key_for(subscription.spec, *tuning(subscription.cid))
            if key != subscription.wanted:
                subscription.wanted = key
                subscription.wanted_since = now
            runner = subscription.runner
            if (runner is None or runner.key != key) and now - subscription.wanted_since >= SETTLE_SECONDS:
                self._detach(subscription)
                if key in self._runners or len(self._runners) < self._limit:
                    subscription.put({"type": "retuned", "hz": key.hz})
                    self._attach(subscription, key)

    def feed(self, iq: np.ndarray, config: RadioConfig) -> None:
        for runner in self._runners.values():
            runner.feed(iq, config)

    async def close(self) -> None:
        runners = list(self._runners.values())
        self._runners.clear()
        self._subscriptions.clear()
        for runner in runners:
            runner.stop()
        for runner in runners:
            await asyncio.to_thread(runner.join, 3.0)

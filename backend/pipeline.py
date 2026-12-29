from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time
from uuid import uuid4

import numpy as np

from .capture import CaptureSource, IQRingBuffer, build_capture_source
from .config import Settings
from dataclasses import dataclass, field
import dataclasses

from .dsp import (
    DemodState,
    _signal_power_db,
    compute_waterfall_zoom,
    demodulate,
)
from .protocol import make_waterfall_frame
from .state import RadioConfig, RadioState


LOGGER = logging.getLogger(__name__)


# A browser that lost its sockets keeps its listening settings this long, so a
# network drop does not throw it back to the default station and mode.
SESSION_GRACE_SECONDS = 600.0
MAX_IDLE_SESSIONS = 256


class BroadcastHub:
    """Simple pub/sub using per-client asyncio.Queue.

    ``drop_newest`` controls overflow behaviour:
      True  (waterfall) → drop the OLDEST frame when full, always deliver the latest.
      False (audio)     → skip publishing (drop newest) when full, preserving stream continuity.

    On unsubscribe we put a sentinel (None) so any task currently blocked
    on queue.get() wakes up immediately instead of hanging forever.
    Consumers must treat None as "hub closed for this subscriber".
    """

    def __init__(self, max_queue: int = 2, drop_newest: bool = False):
        self._queues: set[asyncio.Queue[bytes | None]] = set()
        self._max_queue = max_queue
        self._drop_newest = drop_newest

    @property
    def client_count(self) -> int:
        return len(self._queues)

    def subscribe(self) -> asyncio.Queue[bytes | None]:
        queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=self._max_queue)
        self._queues.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[bytes | None]) -> None:
        self._queues.discard(queue)
        # Wake up any waiter blocked in queue.get() so the consumer task
        # can exit its loop cleanly instead of leaking.
        try:
            queue.put_nowait(None)
        except asyncio.QueueFull:
            pass

    def publish(self, payload: bytes) -> None:
        for queue in tuple(self._queues):
            if queue.full():
                if self._drop_newest:
                    # Drop oldest so the newest frame (always the latest
                    # waterfall row) gets through without delay.
                    with contextlib.suppress(asyncio.QueueEmpty):
                        queue.get_nowait()
                    with contextlib.suppress(asyncio.QueueFull):
                        queue.put_nowait(payload)
                else:
                    # Audio: dropping oldest creates audible gaps. Skip
                    # this packet entirely — the player's jitter buffer
                    # carries on with what it has, continuous but slightly
                    # more delayed. No gap, no click.
                    pass
            else:
                with contextlib.suppress(asyncio.QueueFull):
                    queue.put_nowait(payload)


@dataclass
class ClientSession:
    """Per-browser listening state (independent of other clients)."""

    offset_hz: float
    mode: str
    demod_bw: int
    squelch: float
    demod_state: DemodState = field(default_factory=DemodState)
    signal_strength_db: float = -160.0
    squelch_open: bool = True
    last_seen: float = field(default_factory=time.monotonic)


class SdrPipeline:
    def __init__(self, settings: Settings):
        initial_config = RadioConfig(
            center_freq=settings.center_freq,
            sample_rate=settings.sample_rate,
            gain=settings.gain,
            ppm=settings.ppm,
            fft_size=settings.fft_size,
        )
        self.settings = settings
        # Changes on every start, so browsers can tell the server restarted and
        # re-send their settings instead of adopting the defaults.
        self.instance_id = uuid4().hex
        self.state = RadioState(initial_config)
        self.ring = IQRingBuffer(settings.ring_slots, settings.block_size)
        self.waterfall = BroadcastHub(max_queue=2, drop_newest=True)
        # Legacy audio hub for sockets without a client id; per-client hubs live
        # in client_audio_hubs keyed by cid so each browser can demodulate its
        # own frequency/mode/bandwidth/squelch.
        self.audio = BroadcastHub(max_queue=4)
        self.client_audio_hubs: dict[str, BroadcastHub] = {}
        self.sessions: dict[str, ClientSession] = {}
        # Waterfall row pacing runs in its own publisher task so sleeping
        # between rows at low hardware sample rates never stalls the DSP pump
        # (which would delay audio frames and cause worklet underruns/grain).
        self._waterfall_frames: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue(maxsize=64)
        self._waterfall_task: asyncio.Task[None] | None = None
        self.demod_state = DemodState()
        self.source: CaptureSource = build_capture_source(self.ring, self.state, settings)
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._seq = 0
        self._last_waterfall_at = 0.0
        self._last_dsp_error_at = float("-inf")
        # Signal strength tracking for status / squelch
        self._signal_strength_db: float = -160.0
        self._squelch_open: bool = True
        # Unique browser/client tracking. One browser opens two sockets
        # (waterfall + audio) with the same ?cid=... query parameter; the
        # reference count lets /api/status report distinct clients instead of
        # socket count (which made a single browser with audio look like two
        # clients sharing the tuner).
        self._client_refs: dict[str, int] = {}

    def register_client(self, client_id: str) -> None:
        self._client_refs[client_id] = self._client_refs.get(client_id, 0) + 1

    def unregister_client(self, client_id: str) -> None:
        n = self._client_refs.get(client_id, 0) - 1
        if n > 0:
            self._client_refs[client_id] = n
        else:
            self._client_refs.pop(client_id, None)
            # Last socket for this browser closed: keep its settings for a
            # possible reconnect, but release the (large) DSP state now.
            session = self.sessions.get(client_id)
            if session is not None:
                session.demod_state = DemodState()
                session.last_seen = time.monotonic()
            self._purge_idle_sessions()

    def _purge_idle_sessions(self) -> None:
        """Forget settings of browsers that have been gone for too long."""
        idle = sorted(
            (s.last_seen, cid)
            for cid, s in self.sessions.items()
            if cid not in self._client_refs
        )
        cutoff = time.monotonic() - SESSION_GRACE_SECONDS
        excess = len(idle) - MAX_IDLE_SESSIONS
        for i, (seen, cid) in enumerate(idle):
            if i < excess or seen < cutoff:
                del self.sessions[cid]

    @property
    def unique_client_count(self) -> int:
        return len(self._client_refs)

    def get_session(self, cid: str) -> ClientSession:
        """Return (creating if needed) the listening session for a client."""
        session = self.sessions.get(cid)
        if session is None:
            session = self._default_session()
            self.sessions[cid] = session
            self._purge_idle_sessions()
        return session

    def _default_session(self) -> ClientSession:
        cfg = self.state.snapshot()
        return ClientSession(
            offset_hz=0.0,
            mode=cfg.mode,
            demod_bw=cfg.demod_bw,
            squelch=cfg.squelch,
        )

    def reset_client_offsets(self) -> None:
        """Called when the shared hardware retunes: every client's band moved."""
        self.state.set_tune_offset(0.0)
        for session in self.sessions.values():
            session.offset_hz = 0.0

    def subscribe_client_audio(self, cid: str) -> tuple[BroadcastHub, asyncio.Queue[bytes | None]]:
        hub = self.client_audio_hubs.get(cid)
        if hub is None:
            hub = BroadcastHub(max_queue=4)
            self.client_audio_hubs[cid] = hub
        return hub, hub.subscribe()

    def release_client_audio(
        self, cid: str, hub: BroadcastHub, queue: asyncio.Queue[bytes | None]
    ) -> None:
        hub.unsubscribe(queue)
        if hub.client_count == 0 and self.client_audio_hubs.get(cid) is hub:
            self.client_audio_hubs.pop(cid, None)
            session = self.sessions.get(cid)
            if session is not None:
                session.signal_strength_db = -160.0
                session.squelch_open = True

    @property
    def running(self) -> bool:
        """True while samples arrive AND the DSP task is alive."""
        pump_alive = self._task is not None and not self._task.done()
        return self._running and pump_alive and self.source.healthy

    @property
    def signal_strength_db(self) -> float:
        return self._signal_strength_db

    def status_for(self, cid: str | None = None) -> dict[str, object]:
        from .state import BANDWIDTH_PRESETS

        device_info = {}
        if hasattr(self.source, "device_info"):
            device_info = self.source.device_info
        config = self.state.snapshot()
        audio_clients = self.audio.client_count + sum(
            hub.client_count for hub in self.client_audio_hubs.values()
        )
        if cid is not None:
            # Read-only: polling status must not create a stored session.
            session = self.sessions.get(cid) or self._default_session()
            display_config = dataclasses.replace(
                config,
                mode=session.mode,
                demod_bw=session.demod_bw,
                squelch=session.squelch,
            )
            tuned_freq = float(config.center_freq) + session.offset_hz
            tune_offset = session.offset_hz
            signal_db = session.signal_strength_db
            squelch_open = session.squelch_open
        else:
            display_config = config
            tuned_freq = self.state.tuned_freq
            tune_offset = self.state.tune_offset
            signal_db = self._signal_strength_db
            squelch_open = self._squelch_open
        return {
            "instance_id": self.instance_id,
            "source": self.source.name,
            "running": self.running,
            "ring_depth": self.ring.depth,
            "dropped_blocks": self.ring.dropped_blocks,
            "waterfall_clients": self.waterfall.client_count,
            "audio_clients": audio_clients,
            # Shared RF front-end (hardware centre/rate/gain), but each browser
            # has its own listening frequency/mode/bandwidth/squelch.
            "shared_tuner": True,
            "total_clients": self.unique_client_count,
            "bandwidth_presets": BANDWIDTH_PRESETS,
            "config": display_config.as_dict(),
            "tuned_freq": tuned_freq,
            "tune_offset": tune_offset,
            "signal_strength_db": signal_db,
            "squelch_open": squelch_open,
            "device_info": device_info,
        }

    @property
    def status(self) -> dict[str, object]:
        return self.status_for(None)

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.source.start()
        self._task = asyncio.create_task(self._pump(), name="sdr-dsp-pump")
        self._waterfall_task = asyncio.create_task(
            self._waterfall_publisher(), name="sdr-waterfall-publisher"
        )
        LOGGER.info("SDR pipeline started with %s source", self.source.name)

    async def stop(self) -> None:
        self._running = False
        self.source.stop()
        for task in (self._task, self._waterfall_task):
            if task:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._task = None
        self._waterfall_task = None

    async def _waterfall_publisher(self) -> None:
        """Publish paced waterfall rows without blocking the audio/DSP pump."""
        while True:
            delay, payload = await self._waterfall_frames.get()
            if delay > 0.0:
                await asyncio.sleep(delay)
            self.waterfall.publish(payload)

    def _log_dsp_error(self, what: str) -> None:
        """Log the current exception, at most once per 5 s (blocks repeat it)."""
        now = time.monotonic()
        if now - self._last_dsp_error_at >= 5.0:
            self._last_dsp_error_at = now
            LOGGER.exception("%s failed; restarting it", what)

    async def _pump(self) -> None:
        """Keep the DSP loop alive: one failure must not silence the server."""
        while self._running:
            try:
                await self._pump_blocks()
            except Exception:
                self._log_dsp_error("DSP processing")
                self.demod_state = DemodState()
                await asyncio.sleep(0.1)

    async def _pump_blocks(self) -> None:
        # Target waterfall ROW rate (rows/sec). We hold this CONSTANT regardless of
        # the hardware sample rate. One capture block spans block_size/rate seconds;
        # at 2.4 MHz that's ~27 ms (fine), but a hardware-rate auto-switch down to
        # 0.25 MHz makes one block ~262 ms -> only ~4 rows/sec -> the waterfall
        # visibly stutters at deep zoom. So we slice each block into as many time
        # sub-windows as needed to keep ~target_row_rate rows/sec at every rate.
        target_row_rate = max(1.0, float(self.settings.waterfall_fps))
        last_pump_rate: int = 0
        last_pump_center: int = 0
        last_pump_offset: float = 0.0
        while self._running:
            iq = self.ring.pop()
            if iq is None:
                await asyncio.sleep(0.002)
                continue

            config = self.state.snapshot()
            offset = self.state.tune_offset

            # Stale-block guard: skip IQ blocks captured with the OLD hardware
            # configuration whenever the sample rate or hardware centre freq
            # changed. Frequency-shifting / channelizing / demodulating an old
            # block at the NEW rate produces garbage audio for one block
            # (~27-262 ms).
            #
            # tune_offset is intentionally NOT a stale trigger: an in-band
            # click-to-tune does not move the hardware band, so queued blocks
            # are still valid IQ of the same band and can simply be demodulated
            # at the new offset. Clearing the ring here dropped every queued
            # audio block on each waterfall click (up to ~260 ms dead air at
            # the 250 kHz hardware rate); demodulate()'s own mute ramp handles
            # the filter transient instead.
            #
            # The capture thread calls ring.clear() on hardware changes, but
            # this catches the race where clear() runs after pop().
            stale = False
            if last_pump_rate != 0:
                if config.sample_rate != last_pump_rate:
                    stale = True
                elif config.center_freq != last_pump_center:
                    stale = True
            if stale:
                # A state change can race the capture thread's reconfiguration
                # check. Drain every queued block rather than assuming only the
                # one we popped was captured with the previous parameters.
                self.ring.clear()
                last_pump_rate = config.sample_rate
                last_pump_center = config.center_freq
                last_pump_offset = offset
                continue
            last_pump_rate = config.sample_rate
            last_pump_center = config.center_freq
            last_pump_offset = offset

            # Audio paths: legacy global hub (sockets without cid) plus one
            # independent demodulator per client session with an audio socket.
            legacy_audio = self.audio.client_count > 0
            client_audio = [
                (cid, hub)
                for cid, hub in tuple(self.client_audio_hubs.items())
                if hub.client_count > 0
            ]
            if legacy_audio or client_audio:
                if legacy_audio:
                    pcm = await asyncio.to_thread(
                        demodulate,
                        iq,
                        config.mode,
                        sample_rate=config.sample_rate,
                        audio_rate=self.settings.audio_rate,
                        # Listen at the clicked offset within the band (0 = centre).
                        freq_offset_hz=self.state.tune_offset,
                        bandwidth_hz=config.demod_bw,
                        squelch_threshold=config.squelch,
                        state=self.demod_state,
                    )
                    self.audio.publish(np.asarray(pcm, dtype="<f4").tobytes(order="C"))
                    # When audio is on, power is measured from the channelized IF
                    # (zoom-independent, reflects only the tuned signal).
                    self._signal_strength_db = self.demod_state.last_signal_power_db
                    self._squelch_open = self.demod_state.squelch_open
            elif self.waterfall.client_count:
                # No active audio path: measure signal power from the raw
                # capture block. This includes the full captured band, so it
                # will read higher than the channelized IF measurement used
                # when audio is on — the signal meter may shift a few dB when
                # toggling audio.
                self._signal_strength_db = _signal_power_db(iq)
            else:
                self._signal_strength_db = -160.0

            # Every listener has its own DSP state and the native code runs
            # without the GIL, so spread the work over the CPU cores. Wait for
            # ALL of it even on failure: a leftover worker must never share
            # state with the next block.
            jobs = [self._demodulate_client(iq, config, cid, hub) for cid, hub in client_audio]
            if self.waterfall.client_count and iq.size:
                jobs.append(self._render_waterfall(iq, config, target_row_rate))
            for result in await asyncio.gather(*jobs, return_exceptions=True):
                if isinstance(result, BaseException):
                    raise result

    async def _demodulate_client(
        self, iq: np.ndarray, config: RadioConfig, cid: str, hub: BroadcastHub
    ) -> None:
        session = self.get_session(cid)
        try:
            pcm = await asyncio.to_thread(
                demodulate,
                iq,
                session.mode,
                sample_rate=config.sample_rate,
                audio_rate=self.settings.audio_rate,
                freq_offset_hz=session.offset_hz,
                bandwidth_hz=session.demod_bw,
                squelch_threshold=session.squelch,
                state=session.demod_state,
            )
        except Exception:
            # Only this listener is affected; start it afresh.
            self._log_dsp_error("Demodulation for one listener")
            session.demod_state = DemodState()
            return
        hub.publish(np.asarray(pcm, dtype="<f4").tobytes(order="C"))
        session.signal_strength_db = session.demod_state.last_signal_power_db
        session.squelch_open = session.demod_state.squelch_open

    async def _render_waterfall(
        self, iq: np.ndarray, config: RadioConfig, target_row_rate: float
    ) -> None:
        zoom, pan = self.state.view

        # How many rows this block should yield to hold the target rate.
        # Round UP (ceil) so a block spanning >1 row period is never under-
        # sampled into a single row (e.g. a 55 ms block at 1.2 MHz would
        # round to 1 -> only ~18 rows/s and slightly chunky; ceil -> 2).
        block_seconds = iq.size / max(1.0, float(config.sample_rate))
        rows = math.ceil(block_seconds * target_row_rate - 1e-6)
        rows = max(1, min(rows, 16))  # never explode work on a slow block
        win = iq.size // rows

        # PACING: a slow (low-rate / deep-zoom) block represents a long
        # span of real time but we compute all its sub-rows in a few ms.
        # Publishing them back-to-back makes the waterfall lurch forward
        # several rows then freeze until the next block (~262 ms at
        # 0.25 MHz) -- which reads as "rows come slowly". Spread the rows
        # across (slightly less than) the block's real duration so they
        # stream out smoothly at the target rate. Pace to 90% so we always
        # finish before the next block is ready (never fall behind).
        row_interval = (block_seconds * 0.9 / rows) if rows > 1 else 0.0

        # Batch all row FFTs in ONE worker hop (not N): one to_thread
        # call instead of up to 16 keeps the default thread pool from
        # thrashing and preserves accumulator order (sequential in
        # the worker). Pacing sleeps stay in the event loop.
        chunks = [
            iq[r * win : iq.size if r == rows - 1 else (r + 1) * win]
            for r in range(rows)
        ]
        fft_size = config.fft_size
        sr = config.sample_rate
        cf = config.center_freq
        demod = self.demod_state

        def _compute_all() -> list[tuple[np.ndarray, float, float]]:
            out: list[tuple[np.ndarray, float, float]] = []
            for ch in chunks:
                out.append(
                    compute_waterfall_zoom(
                        ch, fft_size, sr, cf,
                        zoom=zoom, pan=pan, state=demod,
                    )
                )
            return out

        computed = await asyncio.to_thread(_compute_all)

        for r, (bins, slice_center, slice_rate) in enumerate(computed):
            # Header carries the *slice* centre/rate so the client's freq
            # math (ruler, click-to-tune) describes exactly what's on screen.
            frame_config = dataclasses.replace(
                config,
                center_freq=int(round(slice_center)),
                sample_rate=int(round(slice_rate)),
            )
            payload = make_waterfall_frame(self._seq, frame_config, bins)
            self._seq = (self._seq + 1) & 0xFFFFFFFF
            delay = row_interval if r > 0 else 0.0
            try:
                self._waterfall_frames.put_nowait((delay, payload))
            except asyncio.QueueFull:
                # Publisher fell behind: drop the oldest pending row so
                # the waterfall stays real-time instead of lagging.
                with contextlib.suppress(asyncio.QueueEmpty):
                    self._waterfall_frames.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    self._waterfall_frames.put_nowait((delay, payload))

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time
from typing import Callable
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
from .decoders import DecoderManager
from .protocol import make_waterfall_frame
from .state import RadioConfig, RadioState, View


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
    low_cut: int = 0  # USB and LSB: where the passband begins, Hz from the carrier
    demod_state: DemodState = field(default_factory=DemodState)
    signal_strength_db: float = -160.0
    squelch_open: bool = True
    last_seen: float = field(default_factory=time.monotonic)
    # Own waterfall window; separate DSP state because it runs in parallel
    # with this listener's demodulator.
    view: View = field(default_factory=View)
    waterfall_state: DemodState = field(default_factory=DemodState)


class SdrPipeline:
    def __init__(self, settings: Settings):
        initial_config = RadioConfig(
            center_freq=settings.center_freq,
            sample_rate=settings.sample_rate,
            gain=settings.gain,
            ppm=settings.ppm,
            fft_size=settings.fft_size,
            wide_filter=settings.wide_filter,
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
        self.client_waterfall_hubs: dict[str, BroadcastHub] = {}
        self.sessions: dict[str, ClientSession] = {}
        # Waterfall row pacing runs in its own publisher task so sleeping
        # between rows at low hardware sample rates never stalls the DSP pump
        # (which would delay audio frames and cause worklet underruns/grain).
        self._waterfall_frames: asyncio.Queue[
            tuple[float, list[tuple[BroadcastHub, bytes]]]
        ] = asyncio.Queue(maxsize=64)
        self._waterfall_task: asyncio.Task[None] | None = None
        self.demod_state = DemodState()
        self.source: CaptureSource = build_capture_source(self.ring, self.state, settings)
        self.decoders = DecoderManager(
            settings.max_decoders, self._play_decoded, lambda kind, hz, event: self.heard(kind, hz, event)
        )
        # Set by the server: gets every decoded message, for reports.
        self.heard: Callable[[str, int, dict[str, object]], None] = lambda kind, hz, event: None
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
                session.waterfall_state = DemodState()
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
            offset_hz=float(self.listen_offset()),
            mode=cfg.mode,
            demod_bw=cfg.demod_bw,
            squelch=cfg.squelch,
        )

    def listen_offset(self, freq: int | None = None) -> int:
        """Where in the band a new station is put, in Hz from the centre. Not 0
        for a tuner with a spike there."""
        config = self.state.snapshot()
        choose = getattr(self.source, "listen_offset", None)
        return choose(config.center_freq if freq is None else freq, config) if choose else 0

    def reset_client_offsets(self, offset: float) -> None:
        """Called when the shared hardware retunes: every client's band moved."""
        self.state.set_tune_offset(offset)
        for session in self.sessions.values():
            session.offset_hz = float(offset)
            session.view.set_pan(self.state.pan_for(self.state.snapshot().center_freq + offset))

    def _scroll_band_to(self, freq_hz: float) -> None:
        """Drag past the edge: move the band, but leave every station and window
        at its frequency. One that is no longer received stops at the edge."""
        old_offset = self.state.tune_offset
        before = self.state.snapshot().center_freq
        if not self.state.scroll_band_to(freq_hz):
            return
        config = self.state.snapshot()
        moved = config.center_freq - before
        edge = 0.45 * config.sample_rate
        self.state.set_tune_offset(max(-edge, min(edge, old_offset - moved)))
        for session in self.sessions.values():
            session.offset_hz = max(-edge, min(edge, session.offset_hz - moved))
            session.view.set_pan(session.view.pan - moved / config.sample_rate)

    def activity_of(self, cid: str) -> dict[str, object]:
        """What a connected browser is doing, for the admin's list."""
        hub = self.client_audio_hubs.get(cid)
        if cid not in self.sessions:
            return {"hz": None, "mode": "", "listening": False, "decoder": self.decoders.used_by(cid)}
        hz, mode = self.tuning_of(cid)
        return {
            "hz": round(hz), "mode": mode, "listening": hub is not None and hub.client_count > 0,
            "decoder": self.decoders.used_by(cid),
        }

    def _play_decoded(self, cid: str, pcm: bytes) -> None:
        hub = self.client_audio_hubs.get(cid)
        if hub is not None:
            hub.publish(pcm)

    def tuning_of(self, cid: str) -> tuple[float, str]:
        session = self.get_session(cid)
        return self.state.snapshot().center_freq + session.offset_hz, session.mode

    def others_connected(self, cid: str | None) -> bool:
        return any(client != cid for client in self._client_refs)

    def reach_hz(self) -> float:
        """How far from the centre a station still comes in at full strength."""
        config = self.state.snapshot()
        band_edge = 0.45 * config.sample_rate
        width = getattr(self.source, "filter_width", None)
        return min(band_edge, width(config) / 2 - 100_000) if width else band_edge

    def set_client_view(
        self,
        cid: str,
        zoom: float | None = None,
        pan: float | None = None,
        pan_hz: float | None = None,
        may_retune: bool = False,
    ) -> None:
        """Move one browser's waterfall window; the others keep theirs."""
        # Convert everything first: a bad value must not change half the view.
        zoom, pan, pan_hz = (None if v is None else float(v) for v in (zoom, pan, pan_hz))
        session = self.get_session(cid)
        if zoom is not None:
            tuned = self.state.snapshot().center_freq + session.offset_hz
            session.view.set_zoom(zoom, self.state.pan_for(tuned))
        if pan_hz is not None:
            pan = self.state.pan_for(pan_hz)
            half = 0.5 / session.view.zoom
            past_edge = max(half - pan, pan - (1.0 - half)) > 1e-3 * half
            if past_edge and may_retune:
                self._scroll_band_to(pan_hz)
                pan = self.state.pan_for(pan_hz)
            session.view.set_pan(pan)
        elif pan is not None:
            session.view.set_pan(pan)

    def subscribe_client_waterfall(
        self, cid: str
    ) -> tuple[BroadcastHub, asyncio.Queue[bytes | None]]:
        self.get_session(cid)
        hub = self.client_waterfall_hubs.get(cid)
        if hub is None:
            hub = BroadcastHub(max_queue=2, drop_newest=True)
            self.client_waterfall_hubs[cid] = hub
        return hub, hub.subscribe()

    def release_client_waterfall(
        self, cid: str, hub: BroadcastHub, queue: asyncio.Queue[bytes | None]
    ) -> None:
        hub.unsubscribe(queue)
        if hub.client_count == 0 and self.client_waterfall_hubs.get(cid) is hub:
            del self.client_waterfall_hubs[cid]

    @property
    def waterfall_client_count(self) -> int:
        return self.waterfall.client_count + sum(
            hub.client_count for hub in self.client_waterfall_hubs.values()
        )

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
            "waterfall_clients": self.waterfall_client_count,
            "audio_clients": audio_clients,
            # Shared RF front-end (hardware centre/rate/gain), but each browser
            # has its own listening frequency/mode/bandwidth/squelch.
            "shared_tuner": True,
            "total_clients": self.unique_client_count,
            "bandwidth_presets": BANDWIDTH_PRESETS,
            "config": {**display_config.as_dict(), "low_cut": 0 if cid is None else session.low_cut},
            "tuned_freq": tuned_freq,
            "tune_offset": tune_offset,
            "signal_strength_db": signal_db,
            "squelch_open": squelch_open,
            "device_info": device_info,
            "max_gain": getattr(self.source, "max_gain", 49),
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
        await self.decoders.close()

    async def _waterfall_publisher(self) -> None:
        """Publish paced waterfall rows without blocking the audio/DSP pump."""
        while True:
            delay, row = await self._waterfall_frames.get()
            if delay > 0.0:
                await asyncio.sleep(delay)
            for hub, payload in row:
                hub.publish(payload)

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

            if self.decoders.wanted:
                self.decoders.follow(self.tuning_of)
                self.decoders.feed(iq, config)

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
            elif self.waterfall_client_count:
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
            if self.waterfall_client_count and iq.size:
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
                low_cut_hz=session.low_cut,
            )
        except Exception:
            # Only this listener is affected; start it afresh.
            self._log_dsp_error("Demodulation for one listener")
            session.demod_state = DemodState()
            return
        # The sound of a digital voice decoder takes the place of its buzzing.
        if not self.decoders.speaks_to(cid):
            hub.publish(np.asarray(pcm, dtype="<f4").tobytes(order="C"))
        session.signal_strength_db = session.demod_state.last_signal_power_db
        session.squelch_open = session.demod_state.squelch_open

    async def _render_waterfall(self, iq: np.ndarray, config: RadioConfig, row_rate: float) -> None:
        """Render this block for every distinct view and queue it for publishing.

        Everyone looking at the whole band shares one picture. A zoomed browser
        has its own window and its own high-resolution accumulator.
        """
        views: list[tuple[list[BroadcastHub], float, float, DemodState]] = []
        whole_band: list[BroadcastHub] = []
        zoom, pan = self.state.view
        if self.waterfall.client_count:
            if zoom > 1.0:
                views.append(([self.waterfall], zoom, pan, self.demod_state))
            else:
                whole_band.append(self.waterfall)
        for cid, hub in self.client_waterfall_hubs.items():
            session = self.get_session(cid)
            if session.view.zoom > 1.0:
                views.append(([hub], session.view.zoom, session.view.pan, session.waterfall_state))
            else:
                whole_band.append(hub)
        if whole_band:
            views.append((whole_band, 1.0, 0.5, self.demod_state))

        # Split a long block (low sample rate) into several rows. Rounding up
        # keeps the target row rate; the cap bounds the work.
        block_seconds = iq.size / max(1.0, float(config.sample_rate))
        rows = max(1, min(math.ceil(block_seconds * row_rate - 1e-6), 16))
        edges = [r * (iq.size // rows) for r in range(rows)] + [iq.size]
        first_seq = self._seq
        self._seq = (self._seq + rows) & 0xFFFFFFFF

        def render(zoom: float, pan: float, state: DemodState) -> list[bytes]:
            frames = []
            for r in range(rows):
                bins, center, rate = compute_waterfall_zoom(
                    iq[edges[r] : edges[r + 1]],
                    config.fft_size, config.sample_rate, config.center_freq,
                    zoom=zoom, pan=pan, state=state,
                )
                # The header describes the visible slice, so the browser's ruler
                # and click-to-tune match what is on screen.
                shown = dataclasses.replace(
                    config, center_freq=int(round(center)), sample_rate=int(round(rate))
                )
                frames.append(make_waterfall_frame((first_seq + r) & 0xFFFFFFFF, shown, bins))
            return frames

        results = await asyncio.gather(
            *(asyncio.to_thread(render, zoom, pan, state) for _hubs, zoom, pan, state in views),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

        # The rows of one block are computed at once but cover its whole
        # duration: spread them out (90 %, to finish before the next block).
        interval = block_seconds * 0.9 / rows if rows > 1 else 0.0
        for r in range(rows):
            row = [(hub, frames[r]) for (hubs, *_), frames in zip(views, results) for hub in hubs]
            if self._waterfall_frames.full():
                # Publisher fell behind: drop the oldest row to stay real-time.
                self._waterfall_frames.get_nowait()
            self._waterfall_frames.put_nowait((interval if r else 0.0, row))

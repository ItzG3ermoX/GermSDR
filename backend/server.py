from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator
from uuid import uuid4

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings
from .pipeline import SdrPipeline
from .state import (
    BANDWIDTH_PRESETS,
    VALID_MODES,
    RadioState,
    default_bandwidth,
    validate_squelch,
)


class TuneRequest(BaseModel):
    freq: int | None = Field(
        default=None,
        ge=RadioState.TUNE_MIN_HZ,
        le=RadioState.TUNE_MAX_HZ,
        description="Center frequency in Hz",
    )
    mode: str | None = Field(default=None, description="wbfm, am, usb, lsb, or cw")
    gain: str | float | None = Field(default=None, description="'auto' or gain in dB")
    ppm: float | None = Field(default=None, description="Frequency correction in PPM")
    fft_size: int | None = Field(default=None, description="Requested waterfall FFT size")
    demod_bw: int | None = Field(default=None, ge=50, le=250_000, description="Demodulation bandwidth in Hz")
    squelch: float | None = Field(default=None, description="Squelch threshold in dBFS (-160 = off)")
    rtl_agc: bool | None = Field(default=None, description="RTL-SDR hardware AGC")
    bias_tee: bool | None = Field(default=None, description="Bias-T enable")
    direct_sampling: int | None = Field(default=None, ge=0, le=2, description="Direct sampling mode: 0=off, 1=I, 2=Q")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    pipeline = SdrPipeline(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await pipeline.start()
        try:
            yield
        finally:
            await pipeline.stop()

    app = FastAPI(title="GermSDR WebSDR", version="1.0.0", lifespan=lifespan)
    app.state.pipeline = pipeline

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        # Liveness/probe: never touches the tuner, safe for load balancers.
        # Include capture-source health so a dead dongle doesn't report healthy.
        return {"ok": True, "running": pipeline.running}

    @app.get("/api/status")
    async def status(cid: str | None = None) -> dict[str, object]:
        return pipeline.status_for(cid)

    def _tune_legacy(req: TuneRequest) -> dict[str, object]:
        """Global/shared tune used when no ?cid= is supplied (old clients)."""
        current = pipeline.state.snapshot()
        recentered = False
        # Click-to-tune: if the requested frequency falls inside the captured
        # band we just move the listening point (tune offset) and leave the
        # hardware centre -- and therefore the waterfall -- exactly where it
        # is. Only when the target is outside the band (or close enough to the
        # edge that the demod passband would clip) do we retune the hardware.
        if req.freq is not None:
            offset = float(req.freq) - float(current.center_freq)
            edge = 0.45 * float(current.sample_rate)
            if abs(offset) <= edge:
                pipeline.state.set_tune_offset(offset)
                config = pipeline.state.update(
                    center_freq=None,
                    mode=req.mode,
                    gain=req.gain,
                    ppm=req.ppm,
                    fft_size=req.fft_size,
                    demod_bw=req.demod_bw,
                    squelch=req.squelch,
                    rtl_agc=req.rtl_agc,
                    bias_tee=req.bias_tee,
                    direct_sampling=req.direct_sampling,
                )
            else:
                config = pipeline.state.update(
                    center_freq=int(req.freq),
                    mode=req.mode,
                    gain=req.gain,
                    ppm=req.ppm,
                    fft_size=req.fft_size,
                    demod_bw=req.demod_bw,
                    squelch=req.squelch,
                    rtl_agc=req.rtl_agc,
                    bias_tee=req.bias_tee,
                    direct_sampling=req.direct_sampling,
                )
                pipeline.reset_client_offsets()
                recentered = True
        else:
            config = pipeline.state.update(
                center_freq=None,
                mode=req.mode,
                gain=req.gain,
                ppm=req.ppm,
                fft_size=req.fft_size,
                demod_bw=req.demod_bw,
                squelch=req.squelch,
                rtl_agc=req.rtl_agc,
                bias_tee=req.bias_tee,
                direct_sampling=req.direct_sampling,
            )
        return {
            "ok": True,
            "config": config.as_dict(),
            "tuned_freq": pipeline.state.tuned_freq,
            "tune_offset": pipeline.state.tune_offset,
            "recentered": recentered,
        }

    def _tune_client(cid: str, req: TuneRequest) -> dict[str, object]:
        """Per-browser tune: listening settings live in the client session;
        only hardware/control fields (and out-of-band retunes) are global."""
        current = pipeline.state.snapshot()
        session = pipeline.get_session(cid)
        next_mode = req.mode.lower() if req.mode is not None else session.mode
        if next_mode not in VALID_MODES:
            allowed = ", ".join(sorted(VALID_MODES))
            raise ValueError(f"mode must be one of: {allowed}")
        if req.demod_bw is not None:
            next_bw = int(req.demod_bw)
        elif req.mode is not None and next_mode != session.mode:
            next_bw = default_bandwidth(next_mode)
        else:
            next_bw = session.demod_bw
        preset = BANDWIDTH_PRESETS[next_mode]
        next_bw = max(preset["min"], min(preset["max"], next_bw))
        next_squelch = session.squelch if req.squelch is None else validate_squelch(req.squelch)

        recentered = False
        new_center: int | None = None
        new_offset = session.offset_hz
        if req.freq is not None:
            offset = float(req.freq) - float(current.center_freq)
            edge = 0.45 * float(current.sample_rate)
            if abs(offset) <= edge:
                half = float(current.sample_rate) / 2.0
                new_offset = max(-half, min(half, offset))
            else:
                new_center = int(req.freq)
                new_offset = 0.0
                recentered = True

        # Shared hardware/control fields are validated + stored in RadioState.
        config = pipeline.state.update(
            center_freq=new_center,
            gain=req.gain,
            ppm=req.ppm,
            fft_size=req.fft_size,
            rtl_agc=req.rtl_agc,
            bias_tee=req.bias_tee,
            direct_sampling=req.direct_sampling,
        )
        if recentered:
            # Hardware centre moved for everyone: every client's band moved.
            pipeline.reset_client_offsets()
            new_offset = 0.0

        session.mode = next_mode
        session.demod_bw = next_bw
        session.squelch = next_squelch
        session.offset_hz = new_offset
        display_config = dataclasses.replace(
            config,
            mode=session.mode,
            demod_bw=session.demod_bw,
            squelch=session.squelch,
        )
        return {
            "ok": True,
            "config": display_config.as_dict(),
            "tuned_freq": float(config.center_freq) + session.offset_hz,
            "tune_offset": session.offset_hz,
            "recentered": recentered,
        }

    @app.post("/api/tune")
    async def tune(req: TuneRequest, cid: str | None = None) -> dict[str, object]:
        try:
            if cid is None:
                return _tune_legacy(req)
            return _tune_client(cid, req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.websocket("/ws/waterfall")
    async def ws_waterfall(ws: WebSocket) -> None:
        await ws.accept()
        client_key = ws.query_params.get("cid") or uuid4().hex
        pipeline.register_client(client_key)
        queue = pipeline.waterfall.subscribe()

        async def receive_view() -> None:
            # Client sends {"zoom": float, "pan": float, "pan_hz": float} as JSON
            # text to drive server-side zoom/pan. pan_hz (absolute view-centre
            # frequency) comes from drag-to-pan. Last-writer-wins; no ack needed.
            while True:
                try:
                    msg = await ws.receive_json()
                    if not isinstance(msg, dict):
                        continue
                    before_center = pipeline.state.snapshot().center_freq
                    pipeline.state.set_view(
                        zoom=msg.get("zoom"),
                        pan=msg.get("pan"),
                        pan_hz=msg.get("pan_hz"),
                    )
                    if pipeline.state.snapshot().center_freq != before_center:
                        pipeline.reset_client_offsets()
                except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
                    continue  # malformed message: ignore it, keep the client
                except (WebSocketDisconnect, RuntimeError):
                    return

        receiver = asyncio.create_task(receive_view())
        try:
            while True:
                queue_get = asyncio.create_task(queue.get())
                done, _ = await asyncio.wait(
                    {queue_get, receiver}, return_when=asyncio.FIRST_COMPLETED
                )
                if receiver in done:
                    queue_get.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await queue_get
                    break
                data = queue_get.result()
                if data is None:
                    # Unsubscribe sentinel (client gone or hub shutting down)
                    break
                try:
                    await ws.send_bytes(data)
                except (WebSocketDisconnect, RuntimeError):
                    # Client disconnected or uvicorn already closed the socket
                    # (common when Vite proxy / page reloads / rapid reconnects).
                    break
        except WebSocketDisconnect:
            pass
        except RuntimeError:
            # Catch any late RuntimeError from the send path (ASGI send after close).
            pass
        finally:
            # Unsubscribe first, so nothing below can leave a ghost client.
            pipeline.waterfall.unsubscribe(queue)
            pipeline.unregister_client(client_key)
            receiver.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await receiver

    @app.websocket("/ws/audio")
    async def ws_audio(ws: WebSocket) -> None:
        await ws.accept()
        cid = ws.query_params.get("cid")
        client_key = cid or uuid4().hex
        pipeline.register_client(client_key)
        if cid is not None:
            hub, queue = pipeline.subscribe_client_audio(cid)
        else:
            hub, queue = None, pipeline.audio.subscribe()

        async def wait_for_disconnect() -> None:
            try:
                while True:
                    await ws.receive()
            except (WebSocketDisconnect, RuntimeError):
                # Starlette raises RuntimeError if receive() is called after a
                # disconnect message; treat it as a clean disconnect so the
                # finally block below still unsubscribes/unregisters.
                return

        disconnect = asyncio.create_task(wait_for_disconnect())
        try:
            while True:
                queue_get = asyncio.create_task(queue.get())
                done, _ = await asyncio.wait(
                    {queue_get, disconnect}, return_when=asyncio.FIRST_COMPLETED
                )
                if disconnect in done:
                    queue_get.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await queue_get
                    break
                data = queue_get.result()
                if data is None:
                    break
                try:
                    await ws.send_bytes(data)
                except (WebSocketDisconnect, RuntimeError):
                    break
        except WebSocketDisconnect:
            pass
        except RuntimeError:
            pass
        finally:
            disconnect.cancel()
            with contextlib.suppress(asyncio.CancelledError, RuntimeError):
                await disconnect
            if cid is not None and hub is not None:
                pipeline.release_client_audio(cid, hub, queue)
            else:
                pipeline.audio.unsubscribe(queue)
            pipeline.unregister_client(client_key)

    frontend = Path(settings.frontend_dist)
    if frontend.exists():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    else:

        @app.get("/")
        async def index_placeholder() -> dict[str, str]:
            return {
                "message": "Frontend build not found. Run `npm install` and `npm run build` in frontend/."
            }

        @app.get("/favicon.ico")
        async def favicon_placeholder() -> FileResponse:
            raise HTTPException(status_code=404)

    return app


app = create_app()

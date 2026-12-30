from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth import COOKIE_NAME, SESSION_SECONDS, AdminAuth, TooManyAttempts, is_https
from .config import Settings
from .decoders import SPECS, TooManyDecoders
from .pipeline import SdrPipeline
from .state import (
    BANDWIDTH_PRESETS,
    VALID_MODES,
    RadioState,
    default_bandwidth,
    validate_squelch,
)


LOGGER = logging.getLogger(__name__)

# Shared by everyone, so only the admin may change them.
HARDWARE_FIELDS = (
    "gain", "ppm", "fft_size", "rtl_agc", "bias_tee", "direct_sampling", "wide_filter",
)


class LoginRequest(BaseModel):
    password: str = Field(max_length=1_000)


class TuneRequest(BaseModel):
    freq: int | None = Field(
        default=None,
        ge=RadioState.TUNE_MIN_HZ,
        le=RadioState.TUNE_MAX_HZ,
        description="Center frequency in Hz",
    )
    mode: str | None = Field(default=None, description="wbfm, nfm, am, usb, lsb, or cw")
    gain: str | float | None = Field(default=None, description="'auto' or gain in dB")
    ppm: float | None = Field(default=None, description="Frequency correction in PPM")
    fft_size: int | None = Field(default=None, description="Requested waterfall FFT size")
    demod_bw: int | None = Field(default=None, ge=50, le=250_000, description="Demodulation bandwidth in Hz")
    squelch: float | None = Field(default=None, description="Squelch threshold in dBFS (-160 = off)")
    rtl_agc: bool | None = Field(default=None, description="RTL-SDR hardware AGC")
    bias_tee: bool | None = Field(default=None, description="Bias-T enable")
    direct_sampling: int | None = Field(default=None, ge=0, le=2, description="Direct sampling mode: 0=off, 1=I, 2=Q")
    wide_filter: bool | None = Field(default=None, description="Tuner filter covers the whole band")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    pipeline = SdrPipeline(settings)
    auth = AdminAuth(settings.admin_password)
    if not auth.login_available:
        LOGGER.warning(
            "SDR_ADMIN_PASSWORD is not set: only a browser on this computer "
            "(http://localhost) can control the receiver"
        )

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
    async def status(request: Request, cid: str | None = None) -> dict[str, object]:
        return {
            **pipeline.status_for(cid),
            "admin": auth.is_admin(request),
            "can_move_band": settings.public_tuning or auth.is_admin(request),
            "login_available": auth.login_available,
        }

    def _new_center(freq: int, cid: str | None, may_move: bool) -> int | None:
        """New hardware centre needed to receive ``freq``, None to stay.

        Inside the captured band only the listening point moves. Who may
        move the band, while alone, also gets the band recentred for a station the tuner filter
        weakens; with others connected that would throw them off their stations.
        """
        distance = abs(freq - pipeline.state.snapshot().center_freq)
        if distance > 0.45 * pipeline.state.snapshot().sample_rate:
            if not may_move:
                raise HTTPException(403, "That is outside the received band; only the admin can move it")
            return freq - pipeline.listen_offset(freq)
        if may_move and distance > pipeline.reach_hz() and not pipeline.others_connected(cid):
            return freq - pipeline.listen_offset(freq)
        return None

    def _tune(cid: str | None, req: TuneRequest, admin: bool) -> dict[str, object]:
        hardware = {name: getattr(req, name) for name in HARDWARE_FIELDS}
        if not admin and any(value is not None for value in hardware.values()):
            raise HTTPException(403, "Only the admin can change the receiver settings")
        center = None if req.freq is None else _new_center(
            req.freq, cid, admin or settings.public_tuning
        )

        if cid is None:
            # Old clients without an id share one listening state.
            config = pipeline.state.update(
                center_freq=center, mode=req.mode, demod_bw=req.demod_bw,
                squelch=req.squelch, **hardware,
            )
        else:
            # Check the whole request before storing any part of it.
            session = pipeline.get_session(cid)
            mode = session.mode if req.mode is None else req.mode.lower()
            if mode not in VALID_MODES:
                raise ValueError(f"mode must be one of: {', '.join(sorted(VALID_MODES))}")
            bandwidth = session.demod_bw
            if req.demod_bw is not None:
                bandwidth = req.demod_bw
            elif mode != session.mode:
                bandwidth = default_bandwidth(mode)
            preset = BANDWIDTH_PRESETS[mode]
            squelch = session.squelch if req.squelch is None else validate_squelch(req.squelch)
            config = pipeline.state.update(center_freq=center, **hardware)
            session.mode = mode
            session.demod_bw = max(preset["min"], min(preset["max"], bandwidth))
            session.squelch = squelch

        if center is not None:
            # The band moved: everyone lands on the new station.
            pipeline.reset_client_offsets(req.freq - config.center_freq)
        elif req.freq is not None:
            offset = float(req.freq - config.center_freq)
            if cid is None:
                pipeline.state.set_tune_offset(offset)
            else:
                session.offset_hz = offset
                session.view.follow(pipeline.state.pan_for(req.freq))

        if cid is None:
            offset = pipeline.state.tune_offset
        else:
            offset = session.offset_hz
            config = dataclasses.replace(
                config, mode=session.mode, demod_bw=session.demod_bw, squelch=session.squelch
            )
        return {
            "ok": True,
            "config": config.as_dict(),
            "tuned_freq": float(config.center_freq) + offset,
            "tune_offset": offset,
            "recentered": center is not None,
        }

    @app.post("/api/tune")
    async def tune(req: TuneRequest, request: Request, cid: str | None = None) -> dict[str, object]:
        try:
            return _tune(cid, req, auth.is_admin(request))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/login")
    async def login(req: LoginRequest, request: Request, response: Response) -> dict[str, bool]:
        if not auth.login_available:
            raise HTTPException(403, "Set SDR_ADMIN_PASSWORD on the server to enable the admin login")
        peer = request.client.host if request.client else ""
        try:
            token = auth.login(peer, req.password)
        except TooManyAttempts:
            raise HTTPException(429, "Too many attempts, try again in a minute") from None
        if token is None:
            raise HTTPException(401, "Wrong password")
        response.set_cookie(
            COOKIE_NAME, token, max_age=SESSION_SECONDS, path="/",
            httponly=True, samesite="strict", secure=is_https(request),
        )
        return {"admin": True}

    @app.post("/api/logout")
    async def logout(response: Response) -> dict[str, bool]:
        response.delete_cookie(COOKIE_NAME, path="/")
        return {"admin": False}

    @app.websocket("/ws/waterfall")
    async def ws_waterfall(ws: WebSocket) -> None:
        await ws.accept()
        cid = ws.query_params.get("cid")
        client_key = cid or uuid4().hex
        may_move = settings.public_tuning or auth.is_admin(ws)
        pipeline.register_client(client_key)
        if cid is not None:
            hub, queue = pipeline.subscribe_client_waterfall(cid)
        else:
            hub, queue = pipeline.waterfall, pipeline.waterfall.subscribe()

        async def receive_view() -> None:
            # Client sends {"zoom": float, "pan": float, "pan_hz": float} as JSON
            # text to drive server-side zoom/pan. pan_hz (absolute view-centre
            # frequency) comes from drag-to-pan. No ack needed.
            while True:
                try:
                    msg = await ws.receive_json()
                    if not isinstance(msg, dict):
                        continue
                    view = {name: msg.get(name) for name in ("zoom", "pan", "pan_hz")}
                    if cid is not None:
                        pipeline.set_client_view(cid, **view, may_retune=may_move)
                        continue
                    before_center = pipeline.state.snapshot().center_freq
                    pipeline.state.set_view(**view, may_retune=may_move)
                    if pipeline.state.snapshot().center_freq != before_center:
                        pipeline.reset_client_offsets(0)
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
            if cid is not None:
                pipeline.release_client_waterfall(cid, hub, queue)
            else:
                hub.unsubscribe(queue)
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

    @app.get("/api/decoders")
    async def decoders(request: Request) -> list[dict[str, object]]:
        if not settings.max_decoders:
            return []
        admin = auth.is_admin(request)
        return [
            {
                "key": spec.key, "label": spec.label, "group": spec.group, "help": spec.help,
                "view": spec.view, "map": spec.has_places, "available": spec.available,
                "install": "" if spec.available else spec.install,
                "allowed": admin or not spec.admin_only,
                "presets": [dataclasses.asdict(preset) for preset in spec.presets],
            }
            for spec in SPECS.values()
        ]

    @app.websocket("/ws/decoder")
    async def ws_decoder(ws: WebSocket) -> None:
        await ws.accept()
        cid = ws.query_params.get("cid")
        spec = SPECS.get(ws.query_params.get("kind", ""))

        async def refuse(text: str) -> None:
            with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                await ws.send_json({"type": "status", "state": "refused", "text": text})
                await ws.close()

        if not cid or spec is None or not settings.max_decoders:
            return await refuse("Unknown decoder")
        if spec.admin_only and not auth.is_admin(ws):
            return await refuse("Pager messages are private: only the admin can read them")
        if not spec.available:
            return await refuse("This decoder is not installed on the server")

        pipeline.register_client(cid)
        subscription = None

        async def wait_for_disconnect() -> None:
            with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                while True:
                    await ws.receive()

        disconnect = asyncio.create_task(wait_for_disconnect())
        try:
            try:
                subscription = pipeline.decoders.subscribe(spec, cid, *pipeline.tuning_of(cid))
            except TooManyDecoders:
                return await refuse("Too many decoders are running, try again later")
            while True:
                event = asyncio.create_task(subscription.events.get())
                done, _ = await asyncio.wait({event, disconnect}, return_when=asyncio.FIRST_COMPLETED)
                if disconnect in done:
                    event.cancel()
                    break
                await ws.send_json(event.result())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            if subscription is not None:
                pipeline.decoders.unsubscribe(subscription)
            pipeline.unregister_client(cid)
            disconnect.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await disconnect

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

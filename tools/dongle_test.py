"""Hardware check: runs the real backend against a connected RTL-SDR.

Receive only; never enables Bias-T. Run it with test-dongle.bat (Windows) or
``python tools/dongle_test.py`` while no other program uses the dongle.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# backend.server builds its own app on import; keep that one off the dongle.
os.environ["SDR_SOURCE"] = "sim"

import httpx  # noqa: E402
import numpy as np  # noqa: E402

from backend import native  # noqa: E402
from backend.config import Settings  # noqa: E402
from backend.protocol import HEADER_SIZE, decode_bins, parse_waterfall_header  # noqa: E402
from backend.server import create_app  # noqa: E402

FM_CENTRE = 100_800_000
results: list[bool] = []


def report(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}", flush=True)


async def collect(queue: asyncio.Queue, seconds: float) -> list[bytes]:
    while not queue.empty():
        queue.get_nowait()
    out, end = [], time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        try:
            out.append(await asyncio.wait_for(queue.get(), left))
        except asyncio.TimeoutError:
            break
    return out


async def main() -> None:
    print("native DSP:", native.LOADED_PATH or f"not used ({native.LOAD_ERROR})")
    app = create_app(Settings(source="rtl", center_freq=FM_CENTRE))
    pipe = app.state.pipeline
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:

            async def tune(**body) -> dict:
                r = await http.post("/api/tune?cid=test", json=body)
                r.raise_for_status()
                await asyncio.sleep(1.5)
                return r.json()

            for _ in range(100):
                if pipe.source.healthy:
                    break
                await asyncio.sleep(0.1)
            report("dongle opened", pipe.source.healthy)
            if not pipe.source.healthy:
                print("Close SDR++ / GermSDR or any other program using the dongle and retry.")
                return
            print("device:", pipe.source.device_info)

            pipe.register_client("test")
            rows = pipe.waterfall.subscribe()
            _hub, audio = pipe.subscribe_client_audio("test")

            async def streaming(name: str) -> None:
                got = await collect(audio, 2.0)
                samples = sum(len(b) for b in got) // 4
                report(name, pipe.source.healthy and samples > 70_000, f"{samples / 2:.0f} samples/s")

            await asyncio.sleep(1.5)
            station = FM_CENTRE
            frames = await collect(rows, 2.0)
            report("waterfall running", len(frames) > 30, f"{len(frames) / 2:.0f} rows/s")
            if frames:
                spec = np.mean([decode_bins(f[HEADER_SIZE:]) for f in frames], axis=0)
                head = parse_waterfall_header(frames[-1])
                hz = head.sample_rate / spec.size
                width = int(150_000 / hz)
                power = np.convolve(10 ** (spec / 10), np.ones(width) / width, "same")
                freqs = head.center_freq + (np.arange(spec.size) - spec.size / 2) * hz
                power[np.abs(freqs - head.center_freq) > 650_000] = 0
                station = int(round(freqs[power.argmax()] / 100_000)) * 100_000
                snr = 10 * np.log10(power.max() / np.median(power[power > 0]))
                print(f"strongest FM station: {station / 1e6:.1f} MHz, {snr:.0f} dB above median")
                await tune(freq=station, mode="wbfm")

            before = pipe.ring.dropped_blocks
            got = await collect(audio, 10.0)
            pcm = np.frombuffer(b"".join(got), dtype="<f4")
            report("audio rate", abs(pcm.size / 10 - 48_000) < 1_500, f"{pcm.size / 10:.0f} samples/s")
            report("no dropped IQ blocks", pipe.ring.dropped_blocks == before,
                   f"{pipe.ring.dropped_blocks - before} in 10 s")
            if pcm.size:
                report("FM audio present", float(np.std(pcm)) > 0.02 and bool(np.isfinite(pcm).all()),
                       f"RMS {np.std(pcm):.3f}")

            lib, sdr = pipe.source._lib, pipe.source._sdr
            corr = lambda: lib.rtlsdr_get_freq_correction(sdr.dev_p)  # noqa: E731
            await tune(ppm=5)
            report("ppm 5 programmed", corr() == 5, f"dongle says {corr()}")
            await tune(freq=145_000_000)
            await streaming("retune with ppm set")
            await tune(gain=20)
            await streaming("gain change with ppm set")
            report("dongle was not reopened", pipe.source._sdr is sdr)
            await tune(ppm=0)
            report("ppm back to 0", corr() == 0, f"dongle says {corr()}")

            wrong = []
            for i, gap in enumerate((0.03, 0.06, 0.1, 0.15, 0.2, 0.3)):
                for freq in (120_000_000 + i * 10_000_000, 125_000_000 + i * 10_000_000):
                    r = await http.post("/api/tune?cid=test", json={"freq": freq})
                    r.raise_for_status()
                    await asyncio.sleep(gap)
                await asyncio.sleep(1.5)
                sdr = pipe.source._sdr
                actual = lib.rtlsdr_get_center_freq(sdr.dev_p) if sdr else 0
                if actual != freq:
                    wrong.append(f"{actual / 1e6:.3f} instead of {freq / 1e6:.3f} MHz")
            report("fast double retune", not wrong, "; ".join(wrong) or "6 of 6 correct")
            await streaming("streaming after fast retunes")

            for mode in ("nfm", "am", "usb", "lsb", "cw"):
                await tune(mode=mode)
                await streaming(f"mode {mode.upper()}")

            for zoom in (8, 64, 1):
                pipe.state.set_view(zoom=zoom)
                await asyncio.sleep(0.5)
                frames = await collect(rows, 1.5)
                rate = parse_waterfall_header(frames[-1]).sample_rate if frames else 0
                report(f"zoom {zoom}x", len(frames) > 20 and abs(rate * zoom - 2_400_000) < 24_000,
                       f"{len(frames) / 1.5:.0f} rows/s, {rate / 1000:.1f} kHz wide")

            # The same station in the centre and 1 MHz off it, with both tuner filters.
            async def station_level(offset: int, wide: bool) -> float:
                pipe.state.update(center_freq=station - offset, wide_filter=wide)
                await asyncio.sleep(1.5)
                frames = await collect(rows, 2.0)
                spec = np.mean([10 ** (decode_bins(f[HEADER_SIZE:]) / 10) for f in frames], axis=0)
                hz = parse_waterfall_header(frames[-1]).sample_rate / spec.size
                freqs = (np.arange(spec.size) - spec.size / 2) * hz
                return float(10 * np.log10(spec[np.abs(freqs - offset) < 75_000].mean()))

            loss = {}
            for wide in (False, True):
                centre = await station_level(0, wide)
                loss[wide] = centre - await station_level(1_000_000, wide)
            pipe.state.update(wide_filter=False)
            report("full-band filter helps at the edge", loss[True] <= loss[False] + 1,
                   f"1 MHz off centre: {loss[False]:.1f} dB weaker normally, {loss[True]:.1f} dB with it")

            await tune(freq=7_100_000, mode="lsb")
            await streaming("HF 7.1 MHz")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        asyncio.run(main())
    except Exception as exc:  # noqa: BLE001 - the log must show what went wrong
        logging.exception("test aborted")
        report("test finished", False, repr(exc))
    print(f"RESULT: {sum(results)} of {len(results)} checks passed", flush=True)
    sys.exit(0 if results and all(results) else 1)

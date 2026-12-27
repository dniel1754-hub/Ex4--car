"""FastAPI server for mobile-first autonomous FPV control & live tuning.

Covers SRS requirements:
- FR-12: Mobile dashboard with MJPEG overlay stream, Start/Stop, gauges, 60s timer.
- FR-13: Live Tuning sliders for Kp, Kd, Max Speed, HSV & ROI without restart.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.car_interface import create_source
from src.config import SystemConfig
from src.race_engine import RaceEngine
from src.simulator import TRACK_PRESETS

STATIC_DIR = Path(__file__).resolve().parent / "static"
VIDEOS_DIR = Path(__file__).resolve().parents[2] / "videos"


class RecordToggleRequest(BaseModel):
    enabled: bool


class SourceSwitchRequest(BaseModel):
    kind: str
    track: Optional[str] = "course_mat"
    mirror: bool = False
    path: Optional[str] = None
    car_config: Optional[Dict[str, Any]] = None


class CarBenchTestRequest(BaseModel):
    action: str


def _build_initial_source():
    kind = os.environ.get("RC_SOURCE", "sim").strip().lower()
    track = os.environ.get("RC_TRACK", "course_mat").strip()
    video_path = os.environ.get("RC_VIDEO", "").strip()
    if kind == "video" and not video_path:
        # Fallback to first available video if RC_VIDEO wasn't specified.
        mp4s = sorted(VIDEOS_DIR.glob("*.mp4")) if VIDEOS_DIR.is_dir() else []
        if mp4s:
            video_path = str(mp4s[0])
        else:
            kind = "sim"
    return create_source(kind, track=track, path=video_path)


def create_app(config: Optional[SystemConfig] = None) -> FastAPI:
    """Create and configure the FastAPI smartphone dashboard application."""
    cfg = config if config is not None else SystemConfig()
    if config is None and os.environ.get("RC_LINE_MODE"):
        # start-car-white.cmd: the white-line race mat instead of the black-line board.
        cfg.update(line_mode=os.environ["RC_LINE_MODE"])
    if config is None and os.environ.get("RC_BACKUP_SEC"):
        # start-car-reverse.cmd: back up (3-point turn) in hairpins the car cannot make.
        cfg.update(backup_sec=float(os.environ["RC_BACKUP_SEC"]))

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        source = _build_initial_source()
        engine = RaceEngine(cfg, source)
        app_instance.state.config = cfg
        app_instance.state.engine = engine
        engine.start()
        try:
            yield
        finally:
            engine.shutdown()

    app_obj = FastAPI(
        title="The Amazing Race — Autonomous FPV RC Car",
        version="1.0.0",
        lifespan=lifespan,
    )
    app_obj.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app_obj.middleware("http")
    async def disable_browser_cache(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response

    @app_obj.get("/")
    async def index() -> FileResponse:
        return FileResponse(
            str(STATIC_DIR / "index.html"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    @app_obj.get("/video.mjpg")
    async def video_mjpeg(
        max_frames: Optional[int] = Query(default=None, ge=1, le=10000),
    ) -> StreamingResponse:
        engine: RaceEngine = app_obj.state.engine

        async def stream_frames() -> AsyncIterator[bytes]:
            last_id = -1
            sent = 0
            while True:
                fid, jpg = engine.get_jpeg()
                if fid != last_id and jpg:
                    last_id = fid
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg
                        + b"\r\n"
                    )
                    sent += 1
                    if max_frames is not None and sent >= max_frames:
                        break
                await asyncio.sleep(0.01)

        return StreamingResponse(
            stream_frames(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app_obj.get("/api/snapshot.jpg")
    async def snapshot_jpg() -> Response:
        engine: RaceEngine = app_obj.state.engine
        _, jpg = engine.get_jpeg()
        return Response(content=jpg, media_type="image/jpeg")

    @app_obj.get("/api/status")
    async def api_status() -> Dict[str, Any]:
        engine: RaceEngine = app_obj.state.engine
        return engine.status()

    @app_obj.post("/api/start")
    async def api_start() -> Dict[str, Any]:
        engine: RaceEngine = app_obj.state.engine
        return engine.start_race()

    @app_obj.post("/api/stop")
    async def api_stop() -> Dict[str, Any]:
        engine: RaceEngine = app_obj.state.engine
        return engine.stop_race()

    @app_obj.post("/api/record")
    async def api_record(req: RecordToggleRequest) -> Dict[str, Any]:
        engine: RaceEngine = app_obj.state.engine
        return engine.set_recording(req.enabled)

    @app_obj.get("/api/config")
    async def api_get_config() -> Dict[str, Any]:
        return cfg.to_dict()

    @app_obj.post("/api/config")
    async def api_update_config(body: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return cfg.update(**body)
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app_obj.post("/api/config/reset")
    async def api_reset_config() -> Dict[str, Any]:
        defaults = SystemConfig().to_dict()
        return cfg.update(**defaults)

    @app_obj.get("/api/tracks")
    async def api_tracks() -> Dict[str, Any]:
        return {"tracks": list(TRACK_PRESETS)}

    @app_obj.get("/api/videos")
    async def api_videos() -> Dict[str, Any]:
        files = []
        if VIDEOS_DIR.is_dir():
            files = [str(Path("videos") / p.name) for p in sorted(VIDEOS_DIR.glob("*.mp4"))]
        return {"videos": files}

    @app_obj.post("/api/source")
    async def api_switch_source(req: SourceSwitchRequest) -> Dict[str, Any]:
        engine: RaceEngine = app_obj.state.engine
        kind = req.kind.strip().lower()
        if kind not in {"sim", "video", "car"}:
            raise HTTPException(status_code=400, detail=f"Invalid source kind '{req.kind}'.")
        return engine.switch_source(
            kind=kind,
            track=req.track or "course_mat",
            mirror=req.mirror,
            path=req.path,
            car_config=req.car_config,
        )

    @app_obj.post("/api/reset")
    async def api_reset_source() -> Dict[str, Any]:
        engine: RaceEngine = app_obj.state.engine
        return engine.reset_source()

    @app_obj.get("/api/car/config")
    async def api_get_car_config() -> Dict[str, Any]:
        engine: RaceEngine = app_obj.state.engine
        return engine.get_car_config()

    @app_obj.post("/api/car/config")
    async def api_update_car_config(body: Dict[str, Any]) -> Dict[str, Any]:
        engine: RaceEngine = app_obj.state.engine
        try:
            return engine.update_car_config(**body)
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app_obj.post("/api/car/test")
    async def api_car_bench_test(req: CarBenchTestRequest) -> Dict[str, Any]:
        engine: RaceEngine = app_obj.state.engine
        try:
            return engine.bench_test_car(req.action)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return app_obj


app = create_app()

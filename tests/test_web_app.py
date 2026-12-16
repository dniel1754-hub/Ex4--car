"""Integration tests for the FastAPI Smartphone Web Application."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

os.environ["RC_SOURCE"] = "sim"
os.environ["RC_TRACK"] = "oval"

from src.config import SystemConfig
from src.simulator import TRACK_PRESETS
from src.web_app.main import create_app


def test_web_app_endpoints_and_mjpeg_stream(tmp_path: Path) -> None:
    cfg = SystemConfig(recordings_dir=str(tmp_path / "rec"))
    app = create_app(config=cfg)
    with TestClient(app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "START RACE" in r_idx.text

        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        st = r_status.json()
        for key in (
            "running",
            "recording",
            "remaining_sec",
            "wheel",
            "speed",
            "status",
            "failsafe_active",
            "fps",
            "latency_ms",
            "source",
        ):
            assert key in st

        r_cfg = client.post("/api/config", json={"kp": 1.2})
        assert r_cfg.status_code == 200
        assert r_cfg.json()["kp"] == 1.2
        assert client.get("/api/config").json()["kp"] == 1.2

        r_bad = client.post("/api/config", json={"nonexistent_param": 42})
        assert r_bad.status_code == 400

        r_start = client.post("/api/start")
        assert r_start.status_code == 200
        assert r_start.json()["running"] is True

        r_snap = client.get("/api/snapshot.jpg")
        assert r_snap.status_code == 200
        assert r_snap.content.startswith(b"\xff\xd8")

        r_mjpeg = client.get("/video.mjpg?max_frames=2")
        assert r_mjpeg.status_code == 200
        assert b"--frame" in r_mjpeg.content

        r_stop = client.post("/api/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["running"] is False

        r_tracks = client.get("/api/tracks")
        assert r_tracks.status_code == 200
        assert set(r_tracks.json()["tracks"]) == set(TRACK_PRESETS)
        assert "pink_board" in r_tracks.json()["tracks"]
        assert "white_board" in r_tracks.json()["tracks"]

        # Live line_mode switching and reset endpoint
        r_mode = client.post("/api/config", json={"line_mode": "dark"})
        assert r_mode.status_code == 200
        assert r_mode.json()["line_mode"] == "dark"
        assert client.post("/api/config", json={"line_mode": "auto"}).status_code == 200

        r_reset = client.post("/api/reset")
        assert r_reset.status_code == 200
        assert r_reset.json()["laps"] == 0

        # Real RC Car calibration & safe bench-test endpoints
        r_car_get = client.get("/api/car/config")
        assert r_car_get.status_code == 200
        assert r_car_get.json()["car_ip"] == "172.16.11.1"

        r_car_upd = client.post("/api/car/config", json={"invert_steering": True, "throttle_max_forward": 155})
        assert r_car_upd.status_code == 200
        assert r_car_upd.json()["invert_steering"] is True
        assert r_car_upd.json()["throttle_max_forward"] == 155

        r_bench = client.post("/api/car/test", json={"action": "left"})
        assert r_bench.status_code == 200
        assert r_bench.json()["ok"] is True

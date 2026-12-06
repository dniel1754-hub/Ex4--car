"""Integration tests for the FastAPI Smartphone Web Application."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

os.environ["RC_SOURCE"] = "sim"
os.environ["RC_TRACK"] = "oval"

from src.config import SystemConfig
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
        assert set(r_tracks.json()["tracks"]) == {"course_mat", "oval", "wavy"}

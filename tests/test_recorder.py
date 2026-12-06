"""Unit tests for synchronized RaceRecorder (original.mp4, overlay.mp4, commands.csv)."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.recorder import RaceRecorder, make_session_dir


def test_recorder_artifacts_and_sync(tmp_path: Path) -> None:
    out_dir = tmp_path / "race_test"
    fps = 25.0
    n_frames = 30
    rec = RaceRecorder(out_dir, fps=fps, frame_size=(320, 180))

    for i in range(n_frames):
        raw = np.full((180, 320, 3), (i * 5) % 255, dtype=np.uint8)
        ov = raw.copy()
        cv2.putText(ov, f"F{i}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        # Deliberately pass out-of-range values to verify clamping
        idx = rec.write_frame(raw, ov, wheel=-10.0 if i == 0 else 120.0 if i == 1 else 55.0, speed=150.0 if i == 2 else 60.0)
        assert idx == i

    summary = rec.close()
    assert summary.frame_count == n_frames
    assert summary.original_path.is_file()
    assert summary.overlay_path.is_file()
    assert summary.csv_path.is_file()

    with summary.csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["time", "frame", "wheel", "speed"]
    assert len(rows) == n_frames + 1
    assert rows[1] == [f"{0 / fps:.4f}", "0", "0.00", "60.00"]
    assert rows[2] == [f"{1 / fps:.4f}", "1", "100.00", "60.00"]
    assert rows[3] == [f"{2 / fps:.4f}", "2", "55.00", "100.00"]

    for vid_path in (summary.original_path, summary.overlay_path):
        cap = cv2.VideoCapture(str(vid_path))
        assert cap.isOpened()
        assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(fps, abs=0.5)
        cnt = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            cnt += 1
        cap.release()
        assert cnt == n_frames


def test_recorder_resizes_mismatched_frame_and_rejects_after_close(tmp_path: Path) -> None:
    rec = RaceRecorder(tmp_path / "resize", fps=30.0, frame_size=(320, 180))
    big = np.zeros((360, 640, 3), dtype=np.uint8)
    rec.write_frame(big, big, wheel=50.0, speed=40.0)
    rec.close()

    with pytest.raises(RuntimeError):
        rec.write_frame(big, big, wheel=50.0, speed=40.0)


def test_make_session_dir_unique(tmp_path: Path) -> None:
    d1 = make_session_dir(tmp_path, prefix="sim_oval")
    d2 = make_session_dir(tmp_path, prefix="sim_oval")
    assert d1.is_dir() and d2.is_dir()
    assert d1 != d2

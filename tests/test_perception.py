"""Unit tests for hybrid OpenCV lane perception and overlay rendering."""

from __future__ import annotations

import numpy as np

from src.config import SystemConfig
from src.perception import LaneDetector, draw_overlay
from src.simulator import FPVSimulator
from tests.conftest import make_line_frame


def test_centered_line_zero_error() -> None:
    det = LaneDetector(SystemConfig())
    frame = make_line_frame(offset_px=0)
    res = det.process(frame)
    assert res.detected is True
    assert res.used_memory is False
    assert res.lost_frames == 0
    assert abs(res.error) < 0.05


def test_shifted_line_error_sign() -> None:
    det_r = LaneDetector(SystemConfig())
    res_r = det_r.process(make_line_frame(offset_px=90))
    assert res_r.detected is True
    assert res_r.error > 0.10

    det_l = LaneDetector(SystemConfig())
    res_l = det_l.process(make_line_frame(offset_px=-90))
    assert res_l.detected is True
    assert res_l.error < -0.10


def test_memory_hold_and_recovery() -> None:
    det = LaneDetector(SystemConfig())
    res1 = det.process(make_line_frame(offset_px=75))
    assert res1.detected is True
    assert res1.lost_frames == 0

    blank = make_line_frame(draw_line=False)
    for expected_lost in (1, 2, 3):
        res_mem = det.process(blank)
        assert res_mem.detected is False
        assert res_mem.used_memory is True
        assert res_mem.has_estimate is True
        assert res_mem.lost_frames == expected_lost
        assert res_mem.error > 0.05

    res_back = det.process(make_line_frame(offset_px=0))
    assert res_back.detected is True
    assert res_back.used_memory is False
    assert res_back.lost_frames == 0


def test_ema_smoothing_interpolates_step_change() -> None:
    det = LaneDetector(SystemConfig(ema_alpha=0.5))
    res_a = det.process(make_line_frame(offset_px=0))
    res_b = det.process(make_line_frame(offset_px=120))
    assert res_a.error < res_b.error
    # With alpha=0.5, one step should sit noticeably below the full unsmoothed offset (120/320 = 0.375)
    assert 0.08 < res_b.error < 0.30


def test_red_curb_white_blocks_suppressed() -> None:
    det = LaneDetector(SystemConfig(exclude_red_curbs=True))
    frame = make_line_frame(offset_px=0, curb_right=True)
    res = det.process(frame)
    assert res.detected is True
    assert abs(res.error) < 0.08


def test_top_clutter_and_yellow_strip_ignored() -> None:
    det = LaneDetector(SystemConfig())
    frame = make_line_frame(offset_px=0, top_clutter=True, yellow_strip=True)
    res = det.process(frame)
    assert res.detected is True
    assert abs(res.error) < 0.06


def test_resolution_independence_via_proc_width() -> None:
    det_lo = LaneDetector(SystemConfig(proc_width=640))
    det_hi = LaneDetector(SystemConfig(proc_width=640))
    f_lo = make_line_frame(offset_px=64, w=640, h=360)
    f_hi = make_line_frame(offset_px=128, w=1280, h=720)
    r_lo = det_lo.process(f_lo)
    r_hi = det_hi.process(f_hi)
    assert r_lo.detected and r_hi.detected
    assert abs(r_lo.error - r_hi.error) < 0.05
    assert len(r_hi.lane_points) >= 2
    assert r_hi.roi_bounds[0] >= 350


def test_draw_overlay_contains_yellow_and_keeps_shape() -> None:
    cfg = SystemConfig()
    det = LaneDetector(cfg)
    frame = make_line_frame(offset_px=0)
    res = det.process(frame)
    out = draw_overlay(frame, res, wheel=55.0, speed=60.0, config=cfg)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    # Yellow in BGR has high G and R and low B
    yellow_mask = (out[:, :, 0] < 60) & (out[:, :, 1] > 180) & (out[:, :, 2] > 180)
    assert int(np.count_nonzero(yellow_mask)) > 100


def test_perception_latency_under_33ms() -> None:
    det = LaneDetector(SystemConfig())
    frame = make_line_frame(offset_px=40, curb_right=True, top_clutter=True)
    times = [det.process(frame).processing_ms for _ in range(50)]
    mean_ms = float(np.mean(times))
    assert mean_ms < 33.0, f"Mean latency {mean_ms:.2f} ms exceeded 33 ms"


def test_simulator_start_frame_detected_centered() -> None:
    sim = FPVSimulator("oval")
    frame = sim.render()
    det = LaneDetector(SystemConfig())
    res = det.process(frame)
    assert res.detected is True
    assert abs(res.error) < 0.15


def test_bright_pink_and_white_boards_auto_dark_line_detection() -> None:
    for track_name in ("pink_board", "white_board"):
        sim = FPVSimulator(track_name)
        frame = sim.render()
        det = LaneDetector(SystemConfig(line_mode="auto"))
        res = det.process(frame)
        assert res.detected is True, f"Failed to detect center line on {track_name}"
        assert res.active_line_mode == "dark", f"Auto mode should pick dark line on {track_name}"
        assert abs(res.error) < 0.15, f"Centered error too large on {track_name}: {res.error}"
        typical_ms = float(np.median([det.process(frame).processing_ms for _ in range(15)]))
        assert typical_ms < 33.0

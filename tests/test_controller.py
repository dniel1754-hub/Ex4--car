"""Unit tests for PID steering, adaptive forward speed, and failsafe."""

from __future__ import annotations

import pytest

from src.config import SystemConfig
from src.controller import PIDController
from src.perception import LaneDetector, PerceptionResult
from tests.conftest import make_line_frame


def _perc(error: float = 0.0, lost: int = 0, has_est: bool = True) -> PerceptionResult:
    return PerceptionResult(
        detected=(lost == 0 and has_est),
        used_memory=(lost > 0 and has_est),
        has_estimate=has_est,
        error=error,
        target_point=(320, 240) if has_est else None,
        lost_frames=lost,
    )


def test_proportional_wheel_and_clipping() -> None:
    cfg = SystemConfig(kp=1.0, ki=0.0, kd=0.0, steering_trim=0.0)
    ctrl = PIDController(cfg)
    cmd = ctrl.compute(_perc(error=0.25), dt=1 / 30.0)
    assert cmd.wheel == pytest.approx(50.0 + 1.0 * 0.25 * 50.0)

    cmd_hi = ctrl.compute(_perc(error=1.0), dt=1 / 30.0)
    ctrl2 = PIDController(SystemConfig(kp=3.0, ki=0.0, kd=0.0))
    cmd_clip_hi = ctrl2.compute(_perc(error=1.0), dt=1 / 30.0)
    cmd_clip_lo = ctrl2.compute(_perc(error=-1.0), dt=1 / 30.0)
    assert cmd_hi.wheel == 100.0
    assert cmd_clip_hi.wheel == 100.0
    assert cmd_clip_lo.wheel == 0.0


def test_adaptive_speed_and_no_reverse() -> None:
    cfg = SystemConfig(min_speed=25.0, max_speed=80.0, k_speed=60.0)
    ctrl = PIDController(cfg)

    c_straight = ctrl.compute(_perc(error=0.0), dt=1 / 30.0)
    c_mid = ctrl.compute(_perc(error=0.5), dt=1 / 30.0)
    c_sharp = ctrl.compute(_perc(error=1.0), dt=1 / 30.0)

    assert c_straight.speed == pytest.approx(80.0)
    assert c_mid.speed == pytest.approx(50.0)
    assert c_sharp.speed == pytest.approx(25.0)
    assert c_sharp.speed >= 0.0


def test_lane_lost_failsafe_threshold() -> None:
    cfg = SystemConfig(max_lost_frames=15)
    ctrl = PIDController(cfg)

    cmd_ok = ctrl.compute(_perc(error=0.2, lost=15), dt=1 / 30.0)
    assert cmd_ok.failsafe_active is False

    cmd_fs = ctrl.compute(_perc(error=0.2, lost=16), dt=1 / 30.0)
    assert cmd_fs.failsafe_active is True
    assert cmd_fs.failsafe_reason == "lane_lost"
    assert cmd_fs.wheel == 50.0
    assert cmd_fs.speed == 0.0


def test_feed_stall_failsafe_threshold() -> None:
    cfg = SystemConfig(max_feed_stall_sec=0.50)
    ctrl = PIDController(cfg)

    cmd_ok = ctrl.compute(_perc(error=0.1), dt=1 / 30.0, frame_age_sec=0.50)
    assert cmd_ok.failsafe_active is False

    cmd_fs = ctrl.compute(_perc(error=0.1), dt=1 / 30.0, frame_age_sec=0.51)
    assert cmd_fs.failsafe_active is True
    assert cmd_fs.failsafe_reason == "feed_stall"
    assert cmd_fs.wheel == 50.0
    assert cmd_fs.speed == 0.0


def test_searching_and_disabled_states() -> None:
    ctrl = PIDController(SystemConfig())
    cmd_search = ctrl.compute(_perc(has_est=False), dt=1 / 30.0)
    assert cmd_search.status == "SEARCHING"
    assert cmd_search.speed == 0.0

    cmd_off = ctrl.compute(_perc(error=0.4, has_est=True), dt=1 / 30.0, enabled=False)
    assert cmd_off.status == "STOPPED"
    assert cmd_off.speed == 0.0
    assert cmd_off.wheel == 50.0


def test_derivative_and_integral_clamp() -> None:
    cfg = SystemConfig(kp=0.0, ki=0.0, kd=0.5)
    ctrl = PIDController(cfg)
    c1 = ctrl.compute(_perc(error=0.0), dt=0.1)
    assert c1.d_term == 0.0
    c2 = ctrl.compute(_perc(error=0.2), dt=0.1)
    assert c2.d_term == pytest.approx(0.5 * (0.2 / 0.1))
    c3 = ctrl.compute(_perc(error=0.0), dt=0.1)
    assert c3.d_term < 0.0

    cfg_i = SystemConfig(kp=0.0, ki=2.0, kd=0.0, integral_limit=0.3)
    ctrl_i = PIDController(cfg_i)
    for _ in range(20):
        ci = ctrl_i.compute(_perc(error=1.0), dt=0.5)
    assert ci.i_term == pytest.approx(2.0 * 0.3)


def test_target_offset_shifts_perceived_error() -> None:
    frame = make_line_frame(offset_px=0)
    det_center = LaneDetector(SystemConfig(target_offset=0.0))
    det_shifted = LaneDetector(SystemConfig(target_offset=0.25))
    r0 = det_center.process(frame)
    r1 = det_shifted.process(frame)
    assert abs(r0.error) < 0.05
    assert r1.error == pytest.approx(r0.error - 0.25, abs=0.03)

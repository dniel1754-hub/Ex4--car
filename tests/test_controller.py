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


def _lost(frames: int) -> PerceptionResult:
    return PerceptionResult(detected=False, used_memory=False, has_estimate=True, error=0.0,
                            target_point=None, lost_frames=frames)


def _seen(error: float) -> PerceptionResult:
    return PerceptionResult(detected=True, used_memory=False, has_estimate=True, error=error,
                            target_point=(320, 300), lost_frames=0, steer_direct=True)


def test_recovery_keeps_turning_the_same_way_then_stops() -> None:
    cfg = SystemConfig(recovery_sec=1.0, min_speed=30.0, max_speed=40.0)
    ctrl = PIDController(cfg)
    assert ctrl.compute(_seen(0.8), dt=0.1).wheel > 85.0  # Hard right while the line is seen.
    cmds = [ctrl.compute(_lost(cfg.max_lost_frames + 1 + i), dt=0.1) for i in range(15)]
    turning = [c for c in cmds if c.status == "RECOVERY"]
    assert 9 <= len(turning) <= 11, "about recovery_sec of turning"
    assert all(c.wheel == 100.0 and c.speed == 30.0 and not c.failsafe_active for c in turning)
    assert cmds[-1].failsafe_active and cmds[-1].speed == 0.0


def test_no_recovery_when_driving_straight_or_disabled() -> None:
    for cfg, error in ((SystemConfig(), 0.05), (SystemConfig(recovery_sec=0.0), -0.9)):
        ctrl = PIDController(cfg)
        ctrl.compute(_seen(error), dt=0.1)
        cmd = ctrl.compute(_lost(cfg.max_lost_frames + 1), dt=0.1)
        assert cmd.failsafe_active and cmd.speed == 0.0


def test_recovery_starts_fresh_after_the_line_is_seen_again() -> None:
    cfg = SystemConfig(recovery_sec=0.5)
    ctrl = PIDController(cfg)
    ctrl.compute(_seen(-0.8), dt=0.1)
    for i in range(4):
        assert ctrl.compute(_lost(16 + i), dt=0.1).wheel == 0.0
    ctrl.compute(_seen(-0.8), dt=0.1)
    assert ctrl.compute(_lost(16), dt=0.1).status == "RECOVERY"


def test_predicted_pose_replays_the_commands_already_sent() -> None:
    import math

    cfg = SystemConfig(latency_sec=0.5, car_speed_cm_s_min=10.0, car_speed_cm_s_max=10.0, min_turn_radius_cm=12.0)
    ctrl = PIDController(cfg)
    ctrl._clock = 1.0
    ctrl._history.extend([(0.0, 50.0, 40.0), (0.2, 50.0, 40.0)])
    x, z, th = ctrl._predicted_pose(cfg)
    assert x == pytest.approx(0.0) and th == pytest.approx(0.0)
    assert z == pytest.approx(10.0 * 0.5)  # Only the last latency_sec of driving counts.

    ctrl._history.clear()
    ctrl._history.append((0.0, 100.0, 40.0))  # Full right lock.
    x, z, th = ctrl._predicted_pose(cfg)
    assert th == pytest.approx(10.0 * 0.5 / 12.0)
    assert x > 0.0 and z > 0.0
    assert math.hypot(x, z) == pytest.approx(2 * 12.0 * math.sin(th / 2), rel=1e-6)


def test_compensation_counts_the_turn_already_under_way() -> None:
    # A straight lane 2 cm to the right. While the car is already turning hard right, the
    # compensated command must ask for less right turn than the delayed picture suggests.
    path = [(2.0, z) for z in range(4, 30)]
    seen = PerceptionResult(detected=True, used_memory=False, has_estimate=True, error=0.3,
                            target_point=(320, 300), lost_frames=0, steer_direct=True, ground_path=path)
    plain = PIDController(SystemConfig(latency_sec=0.0, wide_entry_cm=0.0)).compute(seen, dt=0.1)
    cfg = SystemConfig(latency_sec=0.5, wide_entry_cm=0.0, ema_alpha=1.0)
    ctrl = PIDController(cfg)
    for _ in range(6):
        ctrl._clock += 0.1
        ctrl._history.append((ctrl._clock, 100.0, 50.0))
    assert ctrl.compute(seen, dt=0.1).wheel < plain.wheel - 10.0


def test_hairpin_rule_holds_the_outside_then_turns_at_full_lock() -> None:
    import math

    import numpy as np

    # Straight for 10 cm, then a right U-turn of radius 9 cm (centre at x=9, z=10).
    a = np.linspace(0, math.pi, 40)
    path = np.vstack((np.column_stack((np.zeros(20), np.linspace(0.5, 10, 20))),
                      np.column_stack((9 - 9 * np.cos(a), 10 + 9 * np.sin(a)))))
    cfg = SystemConfig(hairpin_radius_cm=10.7, hairpin_turn_in_cm=2.0, wide_entry_cm=3.0, latency_sec=0.0)
    ctrl = PIDController(cfg)
    far = ctrl._hairpin_error(cfg, path)
    assert ctrl._hairpin_mode == "hold" and far is not None and far < 0.2  # Not turning yet.
    near = path - [0.0, 12.0]  # Corner centre beside the rear axle (3 cm behind the camera).
    near = near[near[:, 1] > 0.5]
    assert ctrl._hairpin_error(cfg, near) == 1.0 and ctrl._hairpin_mode == "turn"
    assert ctrl._hairpin_error(SystemConfig(), path) is None  # Off by default.


def test_slows_to_turn_speed_before_a_corner_in_view() -> None:
    import math

    import numpy as np

    straight = [(0.0, float(z)) for z in range(2, 28)]
    a = np.linspace(0, math.pi / 2, 20)
    corner = straight[:12] + [(8 - 8 * math.cos(t), 13 + 8 * math.sin(t)) for t in a]
    cfg = SystemConfig(min_speed=36.0, max_speed=100.0, latency_sec=0.0, wide_entry_cm=0.0)
    for path, fast in ((straight, True), (corner, False)):
        seen = PerceptionResult(detected=True, used_memory=False, has_estimate=True, error=0.0,
                                target_point=(320, 300), lost_frames=0, steer_direct=True, ground_path=path)
        speed = PIDController(cfg).compute(seen, dt=0.05).speed
        assert (speed > 90.0) if fast else (speed == 36.0)

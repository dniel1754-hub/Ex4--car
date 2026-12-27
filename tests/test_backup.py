"""3-point-turn backup for hairpins tighter than the car can turn."""
from src.car_interface import RealCarConfig, speed_to_throttle_byte
from src.config import SystemConfig
from src.controller import PIDController
from src.perception import PerceptionResult


def _seen(path):
    return PerceptionResult(detected=True, used_memory=False, has_estimate=True, error=1.0,
                            target_point=None, steer_direct=True, ground_path=path)


def test_reverse_speed_mirrors_forward_throttle():
    cfg = RealCarConfig()
    assert speed_to_throttle_byte(0.0, cfg) == cfg.throttle_stop
    assert speed_to_throttle_byte(-100.0, cfg) == 2 * cfg.throttle_stop - cfg.throttle_max_forward
    assert speed_to_throttle_byte(-1.0, cfg) < cfg.throttle_stop < speed_to_throttle_byte(1.0, cfg)


def test_lane_inside_the_turning_circle_starts_a_backup():
    cfg = SystemConfig(backup_sec=0.5, min_turn_radius_cm=11.0)
    c = PIDController(cfg)
    c._last_turn_wheel = 100.0  # Already at full right lock.
    hairpin = [(x * 0.5, 4.0) for x in range(0, 26)]  # Lane crosses right in front, to the right.
    cmds = [c.compute(_seen(hairpin), dt=1 / 30) for _ in range(40)]
    statuses = [k.status for k in cmds]
    assert "BACKUP" in statuses
    reverse = [k for k in cmds if k.status == "BACKUP" and k.speed < 0]
    assert reverse and all(k.wheel == 0.0 for k in reverse)  # Wheels turned the other way.


def test_backup_off_by_default():
    c = PIDController(SystemConfig())
    c._last_turn_wheel = 100.0
    hairpin = [(x * 0.5, 6.0) for x in range(0, 26)]
    assert all(c.compute(_seen(hairpin), dt=1 / 30).speed >= 0 for _ in range(40))


def test_lost_lane_gets_three_backups_then_the_failsafe():
    cfg = SystemConfig(backup_sec=0.4)
    c = PIDController(cfg)
    c._last_turn_wheel = 100.0
    starts, prev = 0, "RUNNING"
    for k in range(400):
        lost = PerceptionResult(detected=False, used_memory=True, has_estimate=True, error=0.0,
                                target_point=None, steer_direct=True, lost_frames=k + 1)
        cmd = c.compute(lost, dt=1 / 30)
        starts += cmd.status == "BACKUP" and prev != "BACKUP"
        prev = cmd.status
    assert starts == 3
    assert cmd.failsafe_active

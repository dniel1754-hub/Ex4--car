"""PID steering controller, adaptive forward speed, and safety failsafe.

Covers SRS requirements:
- FR-06: Fully autonomous command calculation (no human in the loop).
- FR-07: Steering Wheel in [0%, 100%] (50% = straight, >50% = right, <50% = left).
- FR-08: Adaptive forward Speed in [0%, 100%] (no reverse).
- FR-09: Failsafe override (Speed = 0%, Wheel = 50%) on feed stall > 0.5s
         or consecutive lost frames > max_lost_frames (default: 15).
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.config import SystemConfig
from src.ground_lane import _outside_shift
from src.perception import PerceptionResult


@dataclass
class ControlCommand:
    """Single-frame autonomous driving command and telemetry snapshot."""

    wheel: float  # [0.0, 100.0] — 50.0 = straight, >50.0 = right, <50.0 = left
    speed: float  # [-100.0, 100.0] — below 0 only while backing up (BACKUP status)
    error: float  # Normalized Cross-Track Error in [-1.0, 1.0]
    raw_steering: float = 0.0  # Unclipped PID output u(t)
    p_term: float = 0.0
    i_term: float = 0.0
    d_term: float = 0.0
    failsafe_active: bool = False
    failsafe_reason: str = ""  # "" | "lane_lost" | "feed_stall"
    status: str = "RUNNING"  # "RUNNING" | "MEMORY" | "SEARCHING" | "FAILSAFE" | "STOPPED"


def _turn_ahead_deg(path) -> float:
    """Largest heading change along the visible lane path (degrees, 0 without a path)."""
    if len(path) < 6:
        return 0.0
    p = np.asarray(path, dtype=np.float64)
    d = np.diff(p, axis=0)
    turn = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
    return float(np.degrees(np.max(np.abs(turn - turn[0]))))


class PIDController:
    """Real-time PID steering + adaptive speed controller with automatic failsafe."""

    def __init__(self, config: Optional[SystemConfig] = None) -> None:
        self.config = config if config is not None else SystemConfig()
        self._integral: float = 0.0
        self._prev_error: Optional[float] = None
        self._last_update_time: Optional[float] = None
        self._last_frame_time: Optional[float] = None
        self._last_turn_wheel: float = 50.0  # Last steering while the lane was seen.
        self._lost_sec: float = 0.0  # Time since the lane was lost (for the recovery turn).
        self._clock: float = 0.0  # Controller time (sum of steps), for the command history.
        self._history: deque = deque(maxlen=200)  # (clock, wheel, speed) of sent commands.
        self._comp_error: Optional[float] = None
        self._hairpin_mode: Optional[str] = None  # "hold" / "turn" while a tight corner is handled.
        self._backup_t: Optional[float] = None  # Time into a 3-point-turn backup, None when off.
        self._backup_dir = 0.0  # +1: the car was turning right when it backed up.
        self._backup_need = 0  # Frames in a row the path needed a tighter turn than full lock.
        self._backup_cool = 0.0  # Seconds left before another backup may start.
        self._backup_on_loss = 0  # Backups since the lane was lost (BACKUP_LOSS_TRIES at most).

    def reset(self) -> None:
        """Reset internal PID memory (call when starting/stopping a race)."""
        self._integral = 0.0
        self._prev_error = None
        self._last_update_time = None
        self._last_frame_time = None
        self._last_turn_wheel = 50.0
        self._lost_sec = 0.0
        self._clock = 0.0
        self._history.clear()
        self._comp_error = None
        self._backup_t = None
        self._backup_need = 0
        self._backup_cool = 0.0
        self._backup_on_loss = 0

    def mark_frame_received(self, now: Optional[float] = None) -> None:
        """Record timestamp of the latest frame for stall detection."""
        self._last_frame_time = time.monotonic() if now is None else now

    def frame_stall_age(self, now: Optional[float] = None) -> float:
        """Return seconds elapsed since the last received frame (0 if none yet)."""
        if self._last_frame_time is None:
            return 0.0
        current = time.monotonic() if now is None else now
        return max(0.0, current - self._last_frame_time)

    def make_failsafe_command(self, reason: str, error: float = 0.0) -> ControlCommand:
        """Build an immediate safe stop command and clear integral windup."""
        cfg = self.config.snapshot()
        self._integral = 0.0
        self._prev_error = None
        return ControlCommand(
            wheel=cfg.failsafe_wheel,
            speed=cfg.failsafe_speed,
            error=error,
            failsafe_active=True,
            failsafe_reason=reason,
            status="FAILSAFE",
        )

    def _recovery_command(self, cfg: SystemConfig, dt: Optional[float], error: float) -> Optional[ControlCommand]:
        """Keep turning hard the same way for a short time after losing the lane in a turn.

        A car that turns wider than the corner loses sight of the line on the inside of the
        turn; stopping there ends the race, while turning on brings the line back into view.
        Returns ``None`` (normal failsafe) after ``recovery_sec`` or when the car was not turning.
        """
        now = time.monotonic()
        if dt is None:
            step = 1.0 / 30.0 if self._last_update_time is None else max(1e-3, min(0.5, now - self._last_update_time))
        else:
            step = max(1e-3, min(0.5, float(dt)))
        self._last_update_time = now
        self._lost_sec += step
        turn = self._last_turn_wheel - 50.0 - cfg.steering_trim
        if self._lost_sec > cfg.recovery_sec or abs(turn) < cfg.recovery_min_turn:
            return None
        self._integral = 0.0
        self._prev_error = None
        return ControlCommand(
            wheel=100.0 if turn > 0 else 0.0,
            speed=max(0.0, min(cfg.min_speed, cfg.max_speed)),
            error=error,
            status="RECOVERY",
        )

    def compute(
        self,
        perception: PerceptionResult,
        dt: Optional[float] = None,
        frame_age_sec: float = 0.0,
        enabled: bool = True,
    ) -> ControlCommand:
        """Compute the command for the latest frame and remember it for delay compensation."""
        if dt is None:
            now = time.monotonic()
            last = getattr(self, "_clock_wall", None)
            step = 1.0 / 30.0 if last is None else max(1e-3, min(0.5, now - last))
            self._clock_wall = now
        else:
            step = max(1e-3, min(0.5, float(dt)))
        self._clock += step
        cmd = self._backup_command(perception, step, frame_age_sec, enabled)
        if cmd is None:
            cmd = self._compute(perception, dt, frame_age_sec, enabled)
        self._history.append((self._clock, cmd.wheel, cmd.speed))
        return cmd

    # --- 3-point turn ----------------------------------------------------------
    BACKUP_BRAKE_SEC = 0.15  # Stop before and after reversing (motor and steering settle).
    BACKUP_LOSS_TRIES = 3  # A lost lane stopped the car for good on 27.12; retry this often.
    # v2.4 backed up 7 times in 9 s on a curve it was already making going forward, so a
    # backup needs the lane clearly inside the circle for a while, and a pause after one.
    BACKUP_NEED_FRAMES = 5
    BACKUP_COOL_SEC = 2.0

    def _needs_backup(self, cfg: SystemConfig, perception: PerceptionResult) -> bool:
        """True when the car, already at full lock, cannot make the turn ahead going forward."""
        last_turn = self._last_turn_wheel - 50.0 - cfg.steering_trim
        if abs(last_turn) < 40.0:
            self._backup_need = 0
            return False
        if not perception.detected:
            # Lane lost while turning at full lock: the car ran wide of the corner.
            self._backup_need = 0
            # Back up and retry a few times before the failsafe stops the car for good.
            if perception.lost_frames >= 4 and self._backup_on_loss < self.BACKUP_LOSS_TRIES:
                self._backup_on_loss += 1
                return True
            return False
        self._backup_on_loss = 0
        path = perception.ground_path
        if not perception.steer_direct or len(path) < 2:
            self._backup_need = 0
            return False
        pts = np.asarray(path, dtype=np.float64)
        # Centre of the tightest circle the car can drive, beside the rear axle.
        side = 1.0 if last_turn > 0 else -1.0
        radius = cfg.min_turn_radius_cm if side > 0 else cfg.turn_radius_left_cm
        dist = np.hypot(pts[:, 0] - side * radius, pts[:, 1] + cfg.camera_to_axle_cm)
        # The lane passes inside that circle: going forward the car cannot stay on it.
        inside = float(np.min(dist)) < radius * cfg.backup_ratio
        self._backup_need = self._backup_need + 1 if inside else 0
        return self._backup_need >= self.BACKUP_NEED_FRAMES

    def _backup_command(self, perception: PerceptionResult, step: float, frame_age_sec: float,
                        enabled: bool) -> Optional[ControlCommand]:
        """Drive a 3-point-turn backup when one is due; ``None`` means normal driving."""
        cfg = self.config.snapshot()
        self._backup_cool = max(0.0, self._backup_cool - step)
        if cfg.backup_sec <= 0.0 or not enabled or frame_age_sec > cfg.max_feed_stall_sec:
            self._backup_t = None
            return None
        if self._backup_t is None:
            if self._backup_cool > 0.0 or not self._needs_backup(cfg, perception):
                return None
            self._backup_t = 0.0
            self._backup_dir = 1.0 if self._last_turn_wheel - 50.0 - cfg.steering_trim > 0 else -1.0
        else:
            self._backup_t += step
        t, brake, d = self._backup_t, self.BACKUP_BRAKE_SEC, self._backup_dir
        lock = 100.0 if d > 0 else 0.0
        if t < brake:
            wheel, speed = 100.0 - lock, 0.0  # Stop, and turn the wheels the other way.
        elif t < brake + cfg.backup_sec:
            wheel, speed = 100.0 - lock, -cfg.backup_speed
        elif t < 2.0 * brake + cfg.backup_sec:
            wheel, speed = lock, 0.0
        else:
            self._backup_t, self._backup_need = None, 0
            self._backup_cool = self.BACKUP_COOL_SEC
            self._lost_sec = 0.0
            self._integral, self._prev_error, self._comp_error = 0.0, None, None
            return None
        return ControlCommand(wheel=wheel, speed=speed, error=perception.error, status="BACKUP")

    def _car_speed_cm_s(self, cfg: SystemConfig, speed: float) -> float:
        if speed <= 0.0:
            return 0.0
        s = min(100.0, speed) / 100.0
        return cfg.car_speed_cm_s_min + s * (cfg.car_speed_cm_s_max - cfg.car_speed_cm_s_min)

    def _predicted_pose(self, cfg: SystemConfig) -> tuple:
        """Where the car will be when a command sent now takes effect, in the frame's car pose.

        The frame shows the car ``latency_sec`` before the new command can act, so the car
        still drives that long on the commands already sent: replay them on a bicycle model.
        """
        x = z = th = 0.0
        t_end = self._clock
        t0 = t_end - cfg.latency_sec
        hist = list(self._history)
        radius = max(1.0, cfg.min_turn_radius_cm)
        for i, (t, wheel, speed) in enumerate(hist):
            a = max(t, t0)
            b = hist[i + 1][0] if i + 1 < len(hist) else t_end
            if b <= a:
                continue
            v = self._car_speed_cm_s(cfg, speed)
            k = max(-1.0, min(1.0, (wheel - 50.0 - cfg.steering_trim) / 50.0)) / radius
            d_th = v * k * (b - a)
            if abs(k) < 1e-6:
                x += v * (b - a) * math.sin(th)
                z += v * (b - a) * math.cos(th)
            else:
                x += (math.cos(th) - math.cos(th + d_th)) / k
                z += (math.sin(th + d_th) - math.sin(th)) / k
            th += d_th
        return x, z, th

    def _compensated_error(self, cfg: SystemConfig, perception: PerceptionResult) -> Optional[float]:
        """Pure pursuit from the predicted pose (``None`` when the path is too short for it)."""
        if cfg.latency_sec <= 0.0 or len(perception.ground_path) < 4:
            return None
        x, z, th = self._predicted_pose(cfg)
        p = np.asarray(perception.ground_path, dtype=np.float64)
        dx, dz = p[:, 0] - x, p[:, 1] - z
        c, s = math.cos(th), math.sin(th)
        ahead = np.column_stack((dx * c - dz * s, dx * s + dz * c))
        ahead = ahead[ahead[:, 1] > 0.5]
        if len(ahead) < 4:
            return None
        hairpin = self._hairpin_error(cfg, ahead)
        if hairpin is not None:
            return hairpin
        return self._pursuit_error(cfg, _outside_shift(ahead, cfg.wide_entry_cm))

    @staticmethod
    def _pursuit_error(cfg: SystemConfig, aim: np.ndarray) -> float:
        axle = cfg.camera_to_axle_cm
        r = np.hypot(aim[:, 0], aim[:, 1] + axle)
        beyond = np.flatnonzero(r >= cfg.lookahead_cm + axle)
        tx, tz = aim[int(beyond[0])] if beyond.size else aim[-1]
        curvature = 2.0 * float(tx) / max(1.0, float(tx) ** 2 + (float(tz) + axle) ** 2)
        return max(-1.0, min(1.0, curvature * cfg.min_turn_radius_cm))

    def _hairpin_error(self, cfg: SystemConfig, ahead: np.ndarray) -> Optional[float]:
        """Tight corner ahead that the car can only just make: use the whole lane.

        Pure pursuit starts turning a look-ahead early and drifts to the inside, which loses
        the room a U-turn needs. Instead hold the outer edge, parallel to the lane, and turn
        at full lock once the corner's centre is beside the rear axle (in the predicted pose).
        ``None`` means no tight corner in view: normal pure pursuit.
        """
        self._hairpin_mode = None
        if max(cfg.hairpin_radius_cm, cfg.hairpin_radius_left_cm) <= 0.0 or len(ahead) < 8:
            return None
        d = np.diff(ahead, axis=0)
        turn = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
        turn = turn - turn[0]
        big = np.flatnonzero(np.abs(turn) > math.radians(60.0))
        if not big.size:
            return None
        sign = 1.0 if turn[big[0]] > 0 else -1.0
        radius = cfg.hairpin_radius_cm if sign > 0 else cfg.hairpin_radius_left_cm
        if radius <= 0.0:
            return None  # Rule off for this side.
        start = int(np.flatnonzero(np.abs(turn) > math.radians(15.0))[0])
        arc = ahead[start : big[0] + 2]
        if len(arc) < 4:
            return None
        A = np.column_stack((2.0 * arc[:, 0], 2.0 * arc[:, 1], np.ones(len(arc))))
        sol = np.linalg.lstsq(A, arc[:, 0] ** 2 + arc[:, 1] ** 2, rcond=None)[0]
        cx, cz = float(sol[0]), float(sol[1])
        if math.sqrt(max(0.0, float(sol[2]) + cx * cx + cz * cz)) > 1.3 * radius:
            return None  # A gentle corner: pure pursuit takes it fine.
        if cz + cfg.camera_to_axle_cm <= cfg.hairpin_turn_in_cm:
            self._hairpin_mode = "turn"
            return sign
        self._hairpin_mode = "hold"
        pre = ahead[: max(2, start + 1)]
        direction = pre[-1] - pre[0]
        norm = float(np.hypot(direction[0], direction[1]))
        direction = direction / norm if norm > 1e-6 else np.array([0.0, 1.0])
        straight = np.vstack((pre, pre[-1] + np.outer(np.arange(0.5, 40.0, 0.5), direction)))
        straight[:, 0] -= sign * cfg.wide_entry_cm
        return self._pursuit_error(cfg, straight)

    def _compute(
        self,
        perception: PerceptionResult,
        dt: Optional[float] = None,
        frame_age_sec: float = 0.0,
        enabled: bool = True,
    ) -> ControlCommand:
        """Compute ``Wheel %`` and ``Speed %`` for the latest perception frame.

        Args:
            perception: Output of ``LaneDetector.process(frame)``.
            dt: Time step in seconds (pass ``1.0 / fps`` for deterministic video
                replay or simulation; omit to measure monotonic wall-clock delta).
            frame_age_sec: Seconds elapsed since the frame arrived (used to trigger
                the ``> 0.5s`` video stall failsafe).
            enabled: When ``False``, returns neutral stopped command without error.
        """
        cfg = self.config.snapshot()

        if not enabled:
            self._integral = 0.0
            self._prev_error = None
            self._last_update_time = None
            return ControlCommand(
                wheel=cfg.failsafe_wheel,
                speed=0.0,
                error=perception.error,
                status="STOPPED",
            )

        # FR-09: Video feed stall check (> 0.5s by default).
        if frame_age_sec > cfg.max_feed_stall_sec:
            return self.make_failsafe_command("feed_stall", error=perception.error)

        # FR-09: Continuous lane loss check (> 15 consecutive frames by default).
        if perception.lost_frames > cfg.max_lost_frames:
            recovery = self._recovery_command(cfg, dt, perception.error)
            if recovery is not None:
                return recovery
            return self.make_failsafe_command("lane_lost", error=perception.error)
        self._lost_sec = 0.0

        # Wait safely before ever acquiring a first lane lock (no blind throttle).
        if not perception.has_estimate:
            self._integral = 0.0
            self._prev_error = None
            return ControlCommand(
                wheel=cfg.failsafe_wheel,
                speed=0.0,
                error=0.0,
                status="SEARCHING",
            )

        # Resolve safe time step dt.
        now = time.monotonic()
        if dt is None:
            if self._last_update_time is None:
                step_dt = 1.0 / 30.0
            else:
                step_dt = max(1e-3, min(0.5, now - self._last_update_time))
        else:
            step_dt = max(1e-3, min(0.5, float(dt)))
        self._last_update_time = now

        # FR-07: PID steering calculation.
        error = max(-1.0, min(1.0, float(perception.error)))
        direct = perception.steer_direct
        if direct and perception.detected:
            predicted = self._compensated_error(cfg, perception)
            if predicted is not None and self._hairpin_mode == "turn":
                error = predicted  # Full lock now, without smoothing delay.
                self._comp_error = error
            elif predicted is not None:
                # Same smoothing as the uncompensated path (perception's EMA), against jitter.
                prev = self._comp_error if self._comp_error is not None else predicted
                error = cfg.ema_alpha * predicted + (1.0 - cfg.ema_alpha) * prev
                self._comp_error = error
        else:
            self._comp_error = None
        p_term = (cfg.ground_kp if direct else cfg.kp) * error

        if cfg.ki > 0.0:
            self._integral = max(
                -cfg.integral_limit,
                min(cfg.integral_limit, self._integral + error * step_dt),
            )
            i_term = cfg.ki * self._integral
        else:
            self._integral = 0.0
            i_term = 0.0

        if self._prev_error is not None and not direct:
            d_term = cfg.kd * ((error - self._prev_error) / step_dt)
        else:
            d_term = 0.0
        self._prev_error = error

        raw_u = p_term + i_term + d_term
        wheel = max(0.0, min(100.0, 50.0 + cfg.steering_trim + raw_u * 50.0))

        # FR-08: Adaptive forward-only speed (fast on straights, slower on turns).
        v_min = max(0.0, min(cfg.min_speed, cfg.max_speed))
        v_max = min(100.0, max(cfg.min_speed, cfg.max_speed))
        raw_speed = (
            v_max
            - cfg.k_speed * abs(error)
            - cfg.curvature_speed_gain * max(0.0, perception.curvature)
        )
        speed = max(v_min, min(v_max, raw_speed))
        if direct and perception.detected and _turn_ahead_deg(perception.ground_path) > cfg.corner_slow_deg > 0.0:
            speed = v_min  # A corner is coming: arrive at turn speed, not at full speed.

        status = "MEMORY" if perception.used_memory else "RUNNING"
        if not perception.used_memory:
            self._last_turn_wheel = wheel
        return ControlCommand(
            wheel=wheel,
            speed=speed,
            error=error,
            raw_steering=raw_u,
            p_term=p_term,
            i_term=i_term,
            d_term=d_term,
            failsafe_active=False,
            failsafe_reason="",
            status=status,
        )

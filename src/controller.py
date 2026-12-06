"""PID steering controller, adaptive forward speed, and safety failsafe.

Covers SRS requirements:
- FR-06: Fully autonomous command calculation (no human in the loop).
- FR-07: Steering Wheel in [0%, 100%] (50% = straight, >50% = right, <50% = left).
- FR-08: Adaptive forward Speed in [0%, 100%] (no reverse).
- FR-09: Failsafe override (Speed = 0%, Wheel = 50%) on feed stall > 0.5s
         or consecutive lost frames > max_lost_frames (default: 15).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from src.config import SystemConfig
from src.perception import PerceptionResult


@dataclass
class ControlCommand:
    """Single-frame autonomous driving command and telemetry snapshot."""

    wheel: float  # [0.0, 100.0] — 50.0 = straight, >50.0 = right, <50.0 = left
    speed: float  # [0.0, 100.0] — forward only (no reverse)
    error: float  # Normalized Cross-Track Error in [-1.0, 1.0]
    raw_steering: float = 0.0  # Unclipped PID output u(t)
    p_term: float = 0.0
    i_term: float = 0.0
    d_term: float = 0.0
    failsafe_active: bool = False
    failsafe_reason: str = ""  # "" | "lane_lost" | "feed_stall"
    status: str = "RUNNING"  # "RUNNING" | "MEMORY" | "SEARCHING" | "FAILSAFE" | "STOPPED"


class PIDController:
    """Real-time PID steering + adaptive speed controller with automatic failsafe."""

    def __init__(self, config: Optional[SystemConfig] = None) -> None:
        self.config = config if config is not None else SystemConfig()
        self._integral: float = 0.0
        self._prev_error: Optional[float] = None
        self._last_update_time: Optional[float] = None
        self._last_frame_time: Optional[float] = None

    def reset(self) -> None:
        """Reset internal PID memory (call when starting/stopping a race)."""
        self._integral = 0.0
        self._prev_error = None
        self._last_update_time = None
        self._last_frame_time = None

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

    def compute(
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
            return self.make_failsafe_command("lane_lost", error=perception.error)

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
        p_term = cfg.kp * error

        if cfg.ki > 0.0:
            self._integral = max(
                -cfg.integral_limit,
                min(cfg.integral_limit, self._integral + error * step_dt),
            )
            i_term = cfg.ki * self._integral
        else:
            self._integral = 0.0
            i_term = 0.0

        if self._prev_error is not None:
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

        status = "MEMORY" if perception.used_memory else "RUNNING"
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

"""Kinematic bicycle model with first-order actuator lag and frame latency."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Tuple


@dataclass
class CarState:
    """2D pose and actuator state of the simulated mini RC car."""

    x: float
    y: float
    heading: float  # radians, measured from +x toward +y (increasing = right turn)
    speed_mps: float = 0.0
    steer_rad: float = 0.0


class KinematicCar:
    """Ackermann bicycle model accepting ``Wheel [0..100]`` and ``Speed [0..100]``."""

    def __init__(
        self,
        wheelbase_m: float = 0.10,
        max_steer_deg: float = 30.0,
        max_speed_mps: float = 1.2,
        steer_tau_s: float = 0.08,
        speed_tau_s: float = 0.25,
        latency_frames: int = 1,
    ) -> None:
        self.wheelbase_m = max(0.02, float(wheelbase_m))
        self.max_steer_rad = math.radians(float(max_steer_deg))
        self.max_speed_mps = max(0.05, float(max_speed_mps))
        self.steer_tau_s = max(1e-3, float(steer_tau_s))
        self.speed_tau_s = max(1e-3, float(speed_tau_s))
        self.latency_frames = max(0, int(latency_frames))
        self._cmd_queue: Deque[Tuple[float, float]] = deque()

    def reset(self) -> None:
        """Clear pending command latency FIFO."""
        self._cmd_queue.clear()

    def step(self, state: CarState, wheel: float, speed: float, dt: float) -> CarState:
        """Advance car state by ``dt`` seconds given Wheel% and Speed%."""
        dt = max(1e-4, float(dt))
        w_clamped = max(0.0, min(100.0, float(wheel)))
        s_clamped = max(0.0, min(100.0, float(speed)))

        self._cmd_queue.append((w_clamped, s_clamped))
        if len(self._cmd_queue) > self.latency_frames:
            eff_wheel, eff_speed = self._cmd_queue.popleft()
        else:
            eff_wheel, eff_speed = 50.0, 0.0

        # Wheel > 50 steers right -> positive delta -> heading increases (y-down).
        delta_cmd = ((eff_wheel - 50.0) / 50.0) * self.max_steer_rad
        v_cmd = (eff_speed / 100.0) * self.max_speed_mps  # forward only, never negative

        alpha_steer = min(1.0, dt / self.steer_tau_s)
        alpha_speed = min(1.0, dt / self.speed_tau_s)

        steer = state.steer_rad + (delta_cmd - state.steer_rad) * alpha_steer
        vel = max(0.0, state.speed_mps + (v_cmd - state.speed_mps) * alpha_speed)

        x = state.x + vel * math.cos(state.heading) * dt
        y = state.y + vel * math.sin(state.heading) * dt
        heading = state.heading + (vel / self.wheelbase_m) * math.tan(steer) * dt
        # Normalize heading to [-pi, pi]
        heading = math.atan2(math.sin(heading), math.cos(heading))

        return CarState(x=x, y=y, heading=heading, speed_mps=vel, steer_rad=steer)

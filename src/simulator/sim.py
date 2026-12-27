"""Closed-loop FPV simulator combining Track, KinematicCar, and FPVCamera."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional

import numpy as np

from src.simulator.car_model import CarState, KinematicCar
from src.simulator.camera import FPVCamera
from src.simulator.track import FOAM_BOARDS, TRACK_PRESETS, Track


@dataclass
class SimConfig:
    """Physical, optical, and evaluation parameters for FPVSimulator."""

    width: int = 640
    height: int = 360
    fps: float = 30.0
    hfov_deg: float = 108.0
    cam_height_m: float = 0.048
    cam_pitch_deg: float = -1.5
    lens_distortion: float = 0.10
    wheelbase_m: float = 0.10
    max_steer_deg: float = 30.0
    max_speed_mps: float = 1.2
    steer_tau_s: float = 0.08
    speed_tau_s: float = 0.25
    latency_frames: int = 1
    road_half_width_m: float = 0.16
    px_per_m: int = 300
    noise_sigma: float = 3.0
    departure_threshold_m: float = 0.12
    respawn_threshold_m: float = 0.30
    seed: int = 0


def real_board_config(base: SimConfig) -> SimConfig:
    """Real foam-board race with the class car as measured on 23.12.2026.

    12 cm lane, 6.5 cm car (4 cm wheelbase), lens 3.25 cm above the floor, about 12 cm
    turning radius at full right lock (``max_steer_deg``; full left is wider on the real car)
    and about 0.55 s from a command until its effect shows in the video (``latency_frames``).
    """
    return replace(
        base,
        wheelbase_m=0.04,
        cam_height_m=0.0325,
        max_steer_deg=18.0,
        max_speed_mps=REAL_CAR_SPEED_CM_S[1] / 100.0,
        latency_frames=16,
        road_half_width_m=0.06,
        px_per_m=800,
        departure_threshold_m=0.045,
        respawn_threshold_m=0.12,
    )


# Real car speed (cm/s) at Speed 1% and 100%: it never crawls slower than about 10 cm/s.
REAL_CAR_SPEED_CM_S = (10.0, 17.0)


def _real_car_speed(speed: float) -> float:
    """Speed % for the linear sim car that gives the real car's speed at ``speed`` %."""
    if speed <= 0.0:
        return 0.0
    lo, hi = REAL_CAR_SPEED_CM_S
    return 100.0 * (lo + min(100.0, speed) / 100.0 * (hi - lo)) / hi


class FPVSimulator:
    """Lightweight FPV racing-mat simulator with exact lap and CTE telemetry."""

    def __init__(
        self,
        track: str = "course_mat",
        mirror: bool = False,
        config: Optional[SimConfig] = None,
    ) -> None:
        self.config = config if config is not None else SimConfig()
        if track in FOAM_BOARDS:
            self.config = real_board_config(self.config)
        self.dt = 1.0 / max(1.0, float(self.config.fps))

        self.track = Track(
            name=track,
            road_half_width_m=self.config.road_half_width_m,
            px_per_m=self.config.px_per_m,
            mirror=mirror,
            seed=self.config.seed,
        )
        self.canvas, _ = self.track.render_canvas()
        self.car = KinematicCar(
            wheelbase_m=self.config.wheelbase_m,
            max_steer_deg=self.config.max_steer_deg,
            max_speed_mps=self.config.max_speed_mps,
            steer_tau_s=self.config.steer_tau_s,
            speed_tau_s=self.config.speed_tau_s,
            latency_frames=self.config.latency_frames,
        )
        if track in FOAM_BOARDS:
            linear_step = self.car.step
            self.car.step = lambda state, wheel, speed, dt: linear_step(state, wheel, _real_car_speed(speed), dt)
        self.camera = FPVCamera(
            width=self.config.width,
            height=self.config.height,
            hfov_deg=self.config.hfov_deg,
            cam_height_m=self.config.cam_height_m,
            pitch_deg=self.config.cam_pitch_deg,
            lens_distortion=self.config.lens_distortion,
            noise_sigma=self.config.noise_sigma,
            seed=self.config.seed,
        )

        self.state = CarState(0.0, 0.0, 0.0)
        self.sim_time: float = 0.0
        self.step_count: int = 0
        self.progress_m: float = 0.0
        self.lap_count: int = 0
        self.lap_times: List[float] = []
        self._last_lap_sim_time: float = 0.0
        self.departures: int = 0
        self.respawns: int = 0
        self._in_departure: bool = False
        self._last_s: float = 0.0
        self._hint_idx: Optional[int] = None
        self._true_d: float = 0.0

        self.reset()

    def reset(self, start_s: float = 0.0) -> None:
        """Place the car on the track centerline and reset race counters."""
        x, y, heading = self.track.pose_at(start_s)
        self.state = CarState(x=x, y=y, heading=heading, speed_mps=0.0, steer_rad=0.0)
        self.car.reset()
        s, d, idx = self.track.project(x, y, hint_idx=None)
        self._last_s = s
        self._true_d = d
        self._hint_idx = idx
        self.sim_time = 0.0
        self.step_count = 0
        self.progress_m = 0.0
        self.lap_count = 0
        self.lap_times = []
        self._last_lap_sim_time = 0.0
        self.departures = 0
        self.respawns = 0
        self._in_departure = False

    def render(self) -> np.ndarray:
        """Render the current FPV camera frame (BGR uint8)."""
        return self.camera.render(self.canvas, self.track, self.state)

    def step(self, wheel: float, speed: float) -> Dict[str, Any]:
        """Advance simulation by one fixed frame ``dt`` and return telemetry."""
        self.state = self.car.step(self.state, wheel, speed, self.dt)
        self.sim_time += self.dt
        self.step_count += 1

        s, d, idx = self.track.project(self.state.x, self.state.y, hint_idx=self._hint_idx)
        self._hint_idx = idx

        # Unwrapped forward progress across start/finish wrap boundary
        half_L = self.track.length * 0.5
        ds = s - self._last_s
        if ds < -half_L:
            ds += self.track.length
        elif ds > half_L:
            ds -= self.track.length
        self._last_s = s
        self.progress_m += ds

        new_laps = max(0, int(math.floor(self.progress_m / self.track.length)))
        while new_laps > self.lap_count:
            self.lap_count += 1
            lap_dur = self.sim_time - self._last_lap_sim_time
            self.lap_times.append(lap_dur)
            self._last_lap_sim_time = self.sim_time

        # Rising-edge departure counter + off-track safety respawn
        off_lane = abs(d) > self.config.departure_threshold_m
        if off_lane and not self._in_departure:
            self.departures += 1
        self._in_departure = off_lane

        if abs(d) > self.config.respawn_threshold_m:
            rx, ry, rhead = self.track.pose_at(s)
            self.state = CarState(x=rx, y=ry, heading=rhead, speed_mps=0.0, steer_rad=0.0)
            self.car.reset()
            _, d, idx = self.track.project(rx, ry, hint_idx=idx)
            self._hint_idx = idx
            self._in_departure = False
            self.respawns += 1

        self._true_d = d
        return self.telemetry()

    def telemetry(self) -> Dict[str, Any]:
        """Return current ground-truth simulator metrics."""
        best_lap = min(self.lap_times) if self.lap_times else None
        last_lap = self.lap_times[-1] if self.lap_times else None
        return {
            "track": self.track.name,
            "mirror": self.track.mirror,
            "sim_time": self.sim_time,
            "lap_count": self.lap_count,
            "lap_times": list(self.lap_times),
            "best_lap": best_lap,
            "last_lap": last_lap,
            "departures": self.departures,
            "respawns": self.respawns,
            "true_cte_m": self._true_d,
            "true_cte_norm": self._true_d / max(1e-6, self.track.road_half_width_m),
            "progress_m": self.progress_m,
            "speed_mps": self.state.speed_mps,
        }


__all__ = ["FPVSimulator", "SimConfig", "Track", "TRACK_PRESETS"]

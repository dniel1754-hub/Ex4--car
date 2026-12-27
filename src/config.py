"""Shared live-tunable configuration for the Autonomous FPV Mini RC Car.

All parameters can be read safely from the real-time vision/control loop and
updated on the fly (e.g., from CLI flags or the FastAPI Live Tuning sliders)
without restarting the application.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Tuple

# (min_value, max_value) validation bounds for numeric parameters.
_NUMERIC_BOUNDS: Dict[str, Tuple[float, float]] = {
    "roi_top_ratio": (0.20, 0.85),
    "roi_bottom_ratio": (0.50, 1.00),
    "white_s_max": (0, 255),
    "white_v_min": (0, 255),
    "dark_v_max": (20, 180),
    "dark_contrast_min": (15, 120),
    "auto_bright_road_v": (80, 210),
    "red_h_low_max": (0, 40),
    "red_h_high_min": (140, 180),
    "red_s_min": (0, 255),
    "red_v_min": (0, 255),
    "red_touch_dilate_ratio": (0.002, 0.08),
    "num_slices": (3, 16),
    "min_run_width_px": (1, 100),
    "max_run_width_ratio": (0.03, 0.60),
    "min_slice_pixels": (1, 500),
    "edge_margin_ratio": (0.0, 0.25),
    "max_slice_jump_ratio": (0.05, 0.60),
    "ema_alpha": (0.05, 1.00),
    "lookahead_ratio": (0.05, 0.95),
    "target_offset": (-0.80, 0.80),
    "proc_width": (160, 1920),
    "ground_contrast": (0.10, 0.60),
    "cam_hfov_deg": (60.0, 140.0),
    "cam_height_cm": (2.0, 12.0),
    "cam_horizon_ratio": (0.35, 0.65),
    "camera_to_axle_cm": (0.0, 10.0),
    "lookahead_cm": (6.0, 22.0),
    "mat_scale": (1.0, 3.0),
    "wide_entry_cm": (0.0, 5.0),
    "min_turn_radius_cm": (4.0, 60.0),
    "ground_kp": (0.0, 4.0),
    "poly_min_points_quad": (3, 12),
    "kp": (0.0, 5.0),
    "ki": (0.0, 2.0),
    "kd": (0.0, 2.0),
    "integral_limit": (0.0, 2.0),
    "steering_trim": (-25.0, 25.0),
    "min_speed": (0.0, 100.0),
    "max_speed": (0.0, 100.0),
    "k_speed": (0.0, 150.0),
    "curvature_speed_gain": (0.0, 100.0),
    "max_lost_frames": (1, 150),
    "max_feed_stall_sec": (0.1, 5.0),
    "recovery_sec": (0.0, 5.0),
    "backup_sec": (0.0, 2.0),
    "backup_speed": (0.0, 100.0),
    "backup_ratio": (0.5, 1.5),
    "turn_radius_left_cm": (4.0, 60.0),
    "corner_slow_deg": (0.0, 180.0),
    "hairpin_radius_cm": (0.0, 40.0),
    "hairpin_turn_in_cm": (-10.0, 15.0),
    "hairpin_radius_left_cm": (0.0, 40.0),
    "latency_sec": (0.0, 1.5),
    "car_speed_cm_s_min": (0.0, 100.0),
    "car_speed_cm_s_max": (0.0, 100.0),
    "recovery_min_turn": (0.0, 50.0),
    "failsafe_wheel": (0.0, 100.0),
    "failsafe_speed": (0.0, 100.0),
    "race_duration_sec": (5.0, 600.0),
    "overlay_line_thickness": (2, 24),
}

_INT_FIELDS = {
    "white_s_max",
    "white_v_min",
    "dark_v_max",
    "dark_contrast_min",
    "auto_bright_road_v",
    "red_h_low_max",
    "red_h_high_min",
    "red_s_min",
    "red_v_min",
    "num_slices",
    "min_run_width_px",
    "min_slice_pixels",
    "poly_min_points_quad",
    "proc_width",
    "max_lost_frames",
    "overlay_line_thickness",
}

_BOOL_FIELDS = {
    "use_ground_tracker",
    "ground_white",
    "exclude_red_curbs",
    "use_curb_fallback",
    "draw_debug",
}

_VALID_LINE_MODES = {"auto", "white", "dark"}


@dataclass
class SystemConfig:
    """Centralized, thread-safe configuration for perception, control & recording."""

    # --- Perception: Region of Interest (FR-02) ---
    # Lower ~43% of the frame ignores lab chairs, desks, podium rails, and lights.
    roi_top_ratio: float = 0.57
    roi_bottom_ratio: float = 1.00

    # --- Perception: HSV White Dashed Center-Line Filter (FR-03) ---
    # Calibrated on real classroom FPV video under auto-exposure dimming:
    # Low saturation (<=45) rejects beige walls, yellow stripes, sand & red curbs.
    # Value (>=140) catches dimmed white dashes while keeping checkered start/finish
    # squares separate from curbs and rejecting dark asphalt & grey chevrons.
    white_s_max: int = 45
    white_v_min: int = 140

    # --- Perception: Bright-Board Dark-Line Mode (Pink / White Foam Boards) ---
    # "auto" measures median brightness of the lower-center road patch:
    #   - Dark asphalt mat (median V < auto_bright_road_v) -> white dashed line.
    #   - Bright pink/white board (median V >= auto_bright_road_v) -> black dashed line.
    line_mode: str = "auto"  # "auto" | "white" | "dark"
    dark_v_max: int = 72
    dark_contrast_min: int = 42
    auto_bright_road_v: int = 128

    # --- Perception: Red-and-White Curb Handling ---
    # White blocks on the red-and-white border touch red pixels; suppressing
    # components that border red prevents locking onto the outer curb in turns.
    exclude_red_curbs: bool = True
    use_curb_fallback: bool = True
    red_h_low_max: int = 12
    red_h_high_min: int = 165
    red_s_min: int = 85
    red_v_min: int = 65
    red_touch_dilate_ratio: float = 0.012

    # --- Perception: Horizontal Slicing & Curve Fitting ---
    num_slices: int = 7
    min_run_width_px: int = 3
    max_run_width_ratio: float = 0.16
    min_slice_pixels: int = 10
    edge_margin_ratio: float = 0.04
    max_slice_jump_ratio: float = 0.24
    poly_min_points_quad: int = 3

    # --- Perception: Memory, Smoothing & Lookahead (FR-04) ---
    ema_alpha: float = 0.60
    lookahead_ratio: float = 0.35
    target_offset: float = 0.0
    proc_width: int = 640

    # --- Bird's-eye tracker for black-line boards (src/ground_lane.py) ---
    use_ground_tracker: bool = True
    ground_contrast: float = 0.28
    cam_hfov_deg: float = 108.0
    cam_height_cm: float = 3.25  # Lens centre above the floor, measured 2.5-4 cm on the class car.
    cam_horizon_ratio: float = 0.53
    camera_to_axle_cm: float = 3.0
    wide_entry_cm: float = 3.0  # Shift toward the outside of the lane before sharp corners.
    lookahead_cm: float = 13.0
    # Tightest circle the car can drive at Wheel = 0% / 100%.
    min_turn_radius_cm: float = 11.0
    ground_kp: float = 1.0
    # White-line race mat: follow its white dashes with the same bird's-eye tracker, sized
    # mat_scale times the foam boards (estimated from the class photo: ~24 cm road, ~5 cm dashes).
    ground_white: bool = False
    mat_scale: float = 2.0

    # --- Controller: PID Steering (FR-07) ---
    # Wheel = clip(50 + trim + u(t) * 50, 0, 100); 50 = straight, >50 = right.
    kp: float = 1.05
    ki: float = 0.00
    kd: float = 0.16
    integral_limit: float = 0.30
    steering_trim: float = 0.0

    # --- Controller: Adaptive Forward Speed (FR-08, No Reverse) ---
    # Speed = clip(max_speed - k_speed * |e(t)|, min_speed, max_speed)
    min_speed: float = 25.0
    max_speed: float = 70.0
    k_speed: float = 55.0
    curvature_speed_gain: float = 0.0

    # --- Safety Failsafe (FR-09) ---
    # Active if feed stalls > 0.5s OR lost_frames > 15.
    max_lost_frames: int = 15
    max_feed_stall_sec: float = 0.50
    failsafe_wheel: float = 50.0
    failsafe_speed: float = 0.0
    # Lane lost in a turn: keep full lock the same way this long before the failsafe stop
    # (only when the last steering was at least ``recovery_min_turn`` % off centre).
    recovery_sec: float = 2.0
    # Hairpins tighter than the car can turn (class board, 27.12.2026): back up with the
    # wheels the other way for ``backup_sec`` at ``backup_speed`` % reverse, then go on
    # (a 3-point turn). 0 = off. It starts when, with the wheel already at full lock, the
    # lane passes inside the car's tightest turning circle (radius times ``backup_ratio``),
    # or when the lane is lost at full lock.
    backup_sec: float = 0.0
    backup_speed: float = 80.0  # 60% barely moved the real car back, 100% jumped too far (27.12.2026).
    backup_ratio: float = 0.8  # 1.0 backed up on curves the car could make (v2.4).
    turn_radius_left_cm: float = 15.0  # Measured 27.12.2026 (right: min_turn_radius_cm).
    # Drop to min_speed while the visible lane turns more than this ahead (0 = off): with
    # Max Speed 100 the car reached a corner at full speed and left the board (27.12.2026).
    corner_slow_deg: float = 45.0
    # Tight corners: the car's real turning radius (measured 10.7 cm from above, 27.12.2026;
    # 0 turns the rule off) and how far the corner's centre may still be ahead of the rear
    # axle when full lock starts. Off by default: on a copy of the 27.12 board it crossed the
    # lines as often as without it (3 noise seeds each) and drove slower.
    hairpin_radius_cm: float = 0.0
    hairpin_turn_in_cm: float = 2.0
    # Left: 0 = rule off. The car turns ~15 cm to the left, too wide for U-turns, and cutting
    # 90 deg left corners works better (simulated on the 27.12 board).
    hairpin_radius_left_cm: float = 0.0
    # Delay compensation (black-line boards): steer from where the car will be when the
    # command acts. Measured 23.12.2026: ~0.55 s from command to the turn showing in the video;
    # compensating 0.3 s of it was steadiest in simulation at both 7 and 12 cm/s.
    latency_sec: float = 0.30
    # Real car speed for Speed 1%..100% (measured 23.12.2026: ~11 cm/s at 36%, ~16 cm/s near 100%).
    car_speed_cm_s_min: float = 10.0
    car_speed_cm_s_max: float = 17.0
    recovery_min_turn: float = 20.0

    # --- Overlay, Race & Recording (FR-05, FR-14) ---
    race_duration_sec: float = 60.0
    overlay_line_thickness: int = 10
    draw_debug: bool = False
    recordings_dir: str = "recordings"

    # Internal lock excluded from serialization and repr.
    _lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self._clamp_all()

    def _clamp_all(self) -> None:
        for name, (lo, hi) in _NUMERIC_BOUNDS.items():
            val = getattr(self, name)
            clamped = max(lo, min(hi, float(val)))
            setattr(self, name, int(round(clamped)) if name in _INT_FIELDS else clamped)

        if self.roi_bottom_ratio <= self.roi_top_ratio + 0.05:
            self.roi_bottom_ratio = min(1.0, self.roi_top_ratio + 0.10)
        if self.min_speed > self.max_speed:
            self.min_speed = self.max_speed
        mode = str(self.line_mode).strip().lower()
        self.line_mode = mode if mode in _VALID_LINE_MODES else "auto"

    def update(self, **kwargs: Any) -> Dict[str, Any]:
        """Thread-safely update one or more config fields with range clamping."""
        unknown = [k for k in kwargs if not hasattr(self, k) or k.startswith("_")]
        if unknown:
            raise KeyError(f"Unknown configuration parameter(s): {', '.join(unknown)}")

        with self._lock:
            for key, raw_val in kwargs.items():
                if raw_val is None:
                    continue
                if key in _BOOL_FIELDS:
                    setattr(self, key, bool(raw_val))
                elif key in _INT_FIELDS:
                    setattr(self, key, int(round(float(raw_val))))
                elif key in _NUMERIC_BOUNDS:
                    setattr(self, key, float(raw_val))
                elif key == "line_mode":
                    mode = str(raw_val).strip().lower()
                    if mode not in _VALID_LINE_MODES:
                        raise ValueError(f"Invalid line_mode '{raw_val}'. Choose from {sorted(_VALID_LINE_MODES)}.")
                    setattr(self, key, mode)
                else:
                    setattr(self, key, str(raw_val))
            self._clamp_all()
            return self.to_dict()

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable copy of all public parameters."""
        with self._lock:
            return {
                f.name: getattr(self, f.name)
                for f in fields(self)
                if not f.name.startswith("_")
            }

    def snapshot(self) -> "SystemConfig":
        """Return an isolated copy so a frame sees consistent settings."""
        return SystemConfig(**self.to_dict())

    def save_json(self, path: str | Path) -> Path:
        """Persist current settings to a JSON file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> "SystemConfig":
        """Load configuration overrides from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = cls()
        cfg.update(**data)
        return cfg

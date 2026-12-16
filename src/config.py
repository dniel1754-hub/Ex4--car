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

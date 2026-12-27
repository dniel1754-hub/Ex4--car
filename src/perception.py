"""Hybrid OpenCV lane perception with EMA smoothing and memory fallback.

Covers SRS requirements:
- FR-02: Lower-frame ROI crop (ignores indoor lab background clutter).
- FR-03: HSV white dashed center-line detection + 2nd-degree polynomial fit.
- FR-04: EMA smoothing and multi-frame memory hold across dash gaps / glare.
- FR-05: Yellow lane-center overlay, Wheel/Speed readout, and Failsafe banner.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.version import VERSION
from src.config import SystemConfig
from src.ground_lane import GroundLaneTracker

# Standard BGR colors used in overlays.
COLOR_YELLOW = (0, 255, 255)
COLOR_YELLOW_MEMORY = (0, 210, 255)
COLOR_GREEN_HUD = (70, 255, 70)
COLOR_RED_ALERT = (40, 40, 235)
COLOR_WHITE = (255, 255, 255)
COLOR_DARK_BG = (18, 18, 18)


@dataclass
class PerceptionResult:
    """Output produced for every input FPV frame."""

    detected: bool
    used_memory: bool
    has_estimate: bool
    error: float  # Normalized Cross-Track Error in [-1.0, 1.0] (+ => lane is right)
    target_point: Optional[Tuple[int, int]]
    lane_points: List[Tuple[int, int]] = field(default_factory=list)
    slice_centroids: List[Tuple[int, int]] = field(default_factory=list)
    poly_coeffs: Optional[Tuple[float, float, float]] = None  # x = a*yn^2 + b*yn + c
    curvature: float = 0.0
    lost_frames: int = 0
    steer_direct: bool = False  # error is already a steering fraction (bird's-eye tracker)
    ground_path: List[Tuple[float, float]] = field(default_factory=list)  # Lane centre, cm (x right, z ahead)
    source_cue: str = "none"  # "white_center" | "curb_midpoint" | "dark_center" | "border_midpoint" | "memory" | "none"
    active_line_mode: str = "white"  # Resolved mode: "white" | "dark"
    confidence: float = 0.0
    roi_bounds: Tuple[int, int] = (0, 0)  # (roi_top, roi_bottom)
    processing_ms: float = 0.0
    debug_mask: Optional[np.ndarray] = None


class LaneDetector:
    """Fast CPU-friendly lane-center detector tailored for the FPV racing mat.

    Pipeline per frame:
      1. Crop lower ROI below the horizon.
      2. Convert ROI to HSV and threshold crisp white markings (rejecting dark
         asphalt, faint grey chevrons, and high-saturation yellow crossings).
      3. Detect red border tiles and suppress white connected components that
         directly border red so sharp-turn red-and-white curbs do not hijack the
         center-line tracker.
      4. Scan 5-8 horizontal slices bottom-to-top using continuity tracking to
         extract center-line centroids (with optional red-curb midpoint fallback).
      5. Fit a 2nd-degree polynomial (or linear fallback with 2 points) and
         stabilize coefficients via Exponential Moving Average (EMA).
      6. Hold the last valid lane estimate during momentary dropouts while
         incrementing ``lost_frames`` (resetting to 0 on re-detection).
    """

    def __init__(self, config: Optional[SystemConfig] = None) -> None:
        self.config = config if config is not None else SystemConfig()
        self._ema_coeffs: Optional[np.ndarray] = None
        self._last_frame_width: Optional[int] = None
        self._last_top_y_norm: float = 0.0
        self.lost_frames: int = 0
        self._ground = GroundLaneTracker()
        self._ground_last: Optional[PerceptionResult] = None
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def reset(self) -> None:
        """Clear temporal smoothing memory and dropout counter."""
        self._ema_coeffs = None
        self._last_frame_width = None
        self._last_top_y_norm = 0.0
        self.lost_frames = 0
        self._ground.reset()
        self._ground_last = None

    def process(self, frame: np.ndarray) -> PerceptionResult:
        """Detect the lane center in a single BGR video frame."""
        t0 = time.perf_counter()
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        cfg = self.config.snapshot()
        orig_h, orig_w = frame.shape[:2]

        if orig_w > cfg.proc_width:
            scale_x = orig_w / float(cfg.proc_width)
            proc_w = cfg.proc_width
            proc_h = max(20, int(round(orig_h / scale_x)))
            work = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        else:
            scale_x = 1.0
            proc_w = orig_w
            proc_h = orig_h
            work = frame

        res = self._process_core(work, cfg)

        if scale_x != 1.0:
            scale_y = orig_h / float(proc_h)
            res.lane_points = [
                (
                    int(round(max(0.0, min(float(orig_w - 1), px * scale_x)))),
                    int(round(max(0.0, min(float(orig_h - 1), py * scale_y)))),
                )
                for px, py in res.lane_points
            ]
            res.slice_centroids = [
                (
                    int(round(max(0.0, min(float(orig_w - 1), px * scale_x)))),
                    int(round(max(0.0, min(float(orig_h - 1), py * scale_y)))),
                )
                for px, py in res.slice_centroids
            ]
            if res.target_point is not None:
                tx, ty = res.target_point
                res.target_point = (
                    int(round(max(0.0, min(float(orig_w - 1), tx * scale_x)))),
                    int(round(max(0.0, min(float(orig_h - 1), ty * scale_y)))),
                )
            roi_top_orig = max(0, min(orig_h - 10, int(round(orig_h * cfg.roi_top_ratio))))
            roi_bottom_orig = max(roi_top_orig + 10, min(orig_h, int(round(orig_h * cfg.roi_bottom_ratio))))
            res.roi_bounds = (roi_top_orig, roi_bottom_orig)

        res.processing_ms = (time.perf_counter() - t0) * 1000.0
        return res

    def _process_core(self, frame: np.ndarray, cfg: SystemConfig) -> PerceptionResult:
        """Core lane detection operating at normalized/processed frame resolution."""
        h, w = frame.shape[:2]

        # Reset polynomial memory if processed resolution changed mid-run.
        if self._last_frame_width is not None and self._last_frame_width != w:
            self.reset()
        self._last_frame_width = w

        roi_top = max(0, min(h - 10, int(round(h * cfg.roi_top_ratio))))
        roi_bottom = max(roi_top + 10, min(h, int(round(h * cfg.roi_bottom_ratio))))
        roi_h = roi_bottom - roi_top
        roi = frame[roi_top:roi_bottom, :]

        # Slight blur suppresses JPEG / wireless FPV noise before thresholding.
        blurred = cv2.GaussianBlur(roi, (3, 3), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        active_mode = self._resolve_line_mode(hsv, roi_h, w, cfg)
        if cfg.use_ground_tracker and (active_mode == "dark" or cfg.ground_white):
            return self._process_ground(frame, cfg, (roi_top, roi_bottom), bright=active_mode == "white")
        if active_mode == "dark":
            dark_mask = self._build_dark_mask(hsv, roi_h, w, cfg)
            dash_mask, border_mask = self._split_dark_dashes_and_borders(dark_mask, roi_h, w)
            slice_pts, source_cue = self._extract_dark_lane_centroids(
                dash_mask, border_mask, roi_top, roi_h, w, cfg
            )
            debug_vis_mask = dash_mask
        else:
            white_mask = self._build_white_mask(hsv, cfg)
            red_mask: Optional[np.ndarray] = None
            if cfg.exclude_red_curbs or cfg.use_curb_fallback:
                red_mask = self._build_red_mask(hsv, cfg)

            if cfg.exclude_red_curbs and red_mask is not None:
                white_mask = self._suppress_curb_white(white_mask, red_mask, w, cfg)

            # Extract candidate centroids bottom-to-top from horizontal slices.
            slice_pts = self._extract_white_centroids(white_mask, roi_top, roi_h, w, cfg)
            source_cue = "white_center"

            # Optional fallback: infer track center from left + right red curb edges.
            if len(slice_pts) < 2 and cfg.use_curb_fallback and red_mask is not None:
                curb_pts = self._extract_curb_midpoints(red_mask, roi_top, roi_h, w, cfg)
                if len(curb_pts) > len(slice_pts):
                    slice_pts = curb_pts
                    source_cue = "curb_midpoint"
            debug_vis_mask = white_mask

        # Fit polynomial and update EMA / memory state.
        raw_coeffs = self._fit_polynomial(slice_pts, roi_top, roi_h, cfg)
        if raw_coeffs is not None:
            self.lost_frames = 0
            detected = True
            used_memory = False
            if self._ema_coeffs is None:
                self._ema_coeffs = raw_coeffs
            else:
                a = cfg.ema_alpha
                self._ema_coeffs = a * raw_coeffs + (1.0 - a) * self._ema_coeffs

            min_y = min(py for _, py in slice_pts)
            top_yn = max(0.0, min(0.75, (min_y - roi_top) / float(roi_h) - 0.08))
            self._last_top_y_norm = 0.5 * top_yn + 0.5 * self._last_top_y_norm
            confidence = min(1.0, len(slice_pts) / float(max(3, cfg.num_slices - 1)))
        else:
            self.lost_frames += 1
            detected = False
            if self._ema_coeffs is not None:
                used_memory = True
                source_cue = "memory"
                decay = max(0.0, 1.0 - self.lost_frames / float(cfg.max_lost_frames + 1))
                confidence = 0.5 * decay
            else:
                used_memory = False
                source_cue = "none"
                confidence = 0.0

        has_estimate = self._ema_coeffs is not None
        lane_points: List[Tuple[int, int]] = []
        target_point: Optional[Tuple[int, int]] = None
        error = 0.0
        curvature = 0.0
        coeffs_tuple: Optional[Tuple[float, float, float]] = None

        if has_estimate and self._ema_coeffs is not None:
            a_c, b_c, c_c = (
                float(self._ema_coeffs[0]),
                float(self._ema_coeffs[1]),
                float(self._ema_coeffs[2]),
            )
            coeffs_tuple = (a_c, b_c, c_c)
            curvature = abs(a_c) / max(1.0, float(w))

            # Sample smooth polyline from near-top of ROI down to bottom of ROI.
            draw_top_yn = max(0.05, min(self._last_top_y_norm, cfg.lookahead_ratio * 0.6))
            y_norms = np.linspace(draw_top_yn, 1.0, num=28)
            xs = a_c * (y_norms ** 2) + b_c * y_norms + c_c
            ys = roi_top + y_norms * roi_h
            for x_val, y_val in zip(xs, ys):
                if -0.15 * w <= x_val <= 1.15 * w:
                    px = int(round(max(0.0, min(float(w - 1), float(x_val)))))
                    py = int(round(max(float(roi_top), min(float(roi_bottom - 1), float(y_val)))))
                    lane_points.append((px, py))

            # Evaluate lookahead point for Cross-Track Error e(t) in [-1, 1].
            la_yn = cfg.lookahead_ratio
            x_target = a_c * (la_yn ** 2) + b_c * la_yn + c_c
            y_target = int(round(roi_top + la_yn * roi_h))
            half_w = w * 0.5
            error = float(np.clip((x_target - half_w) / half_w - cfg.target_offset, -1.0, 1.0))
            tx = int(round(max(0.0, min(float(w - 1), x_target))))
            target_point = (tx, y_target)

        return PerceptionResult(
            detected=detected,
            used_memory=used_memory,
            has_estimate=has_estimate,
            error=error,
            target_point=target_point,
            lane_points=lane_points,
            slice_centroids=slice_pts,
            poly_coeffs=coeffs_tuple,
            curvature=curvature,
            lost_frames=self.lost_frames,
            source_cue=source_cue,
            active_line_mode=active_mode,
            confidence=confidence,
            roi_bounds=(roi_top, roi_bottom),
            processing_ms=0.0,
            debug_mask=debug_vis_mask if cfg.draw_debug else None,
        )

    def _process_ground(
        self, frame: np.ndarray, cfg: SystemConfig, roi_bounds: Tuple[int, int], bright: bool = False
    ) -> PerceptionResult:
        """Follow the dashes on the floor plane (see ground_lane.py): black lines on the boards,
        or white lines on the race mat when ``bright``."""
        mode = "white" if bright else "dark"
        path = self._ground.process(frame, cfg, bright=bright)
        if path is None:
            self.lost_frames += 1
            last = self._ground_last
            return PerceptionResult(
                detected=False,
                used_memory=last is not None,
                has_estimate=last is not None,
                error=last.error if last is not None else 0.0,
                target_point=last.target_point if last is not None else None,
                lane_points=list(last.lane_points) if last is not None else [],
                lost_frames=self.lost_frames,
                steer_direct=True,
                source_cue="memory" if last is not None else "none",
                active_line_mode=mode,
                roi_bounds=roi_bounds,
            )

        self.lost_frames = 0
        h, w = frame.shape[:2]
        steer = float(np.clip(path.curvature * cfg.min_turn_radius_cm, -1.0, 1.0))
        if self._ground_last is not None:
            steer = cfg.ema_alpha * steer + (1.0 - cfg.ema_alpha) * self._ground_last.error
        points = [self._ground.to_image(x, z) for x, z in path.points]
        result = PerceptionResult(
            detected=True,
            used_memory=False,
            has_estimate=True,
            error=steer,
            target_point=self._ground.to_image(*path.target),
            lane_points=[(max(0, min(w - 1, px)), max(0, min(h - 1, py))) for px, py in points],
            lost_frames=0,
            steer_direct=True,
            source_cue="border_midpoint" if path.from_border else f"{mode}_center",
            active_line_mode=mode,
            confidence=0.4 if path.from_border else min(1.0, path.dashes / 3.0),
            roi_bounds=roi_bounds,
            ground_path=[(float(x), float(z)) for x, z in path.points],
        )
        self._ground_last = replace(result, ground_path=[])
        return result

    @staticmethod
    def _resolve_line_mode(hsv: np.ndarray, roi_h: int, frame_w: int, cfg: SystemConfig) -> str:
        """Choose 'white' (dark asphalt mat) or 'dark' (bright pink/white board)."""
        mode = cfg.line_mode
        if mode in ("white", "dark"):
            return mode
        # Sample lower-center road patch (subsampled by 2 for <0.05 ms cost).
        y0 = roi_h // 3
        x0 = frame_w // 5
        x1 = (4 * frame_w) // 5
        v_patch = hsv[y0::2, x0:x1:2, 2]
        if v_patch.size == 0:
            return "white"
        road_v = float(np.median(v_patch))
        return "dark" if road_v >= cfg.auto_bright_road_v else "white"

    @staticmethod
    def _build_dark_mask(hsv: np.ndarray, roi_h: int, frame_w: int, cfg: SystemConfig) -> np.ndarray:
        """Extract narrow dark marker strokes on bright boards via separable Black-Hat.

        Black-Hat (closing - original) responds strongly to thin dark lines flanked
        by a bright pink/white board, while naturally yielding ~0 on wide dark floor
        tiles outside the board and on smooth classroom shadows.
        """
        v_chan = hsv[:, :, 2]
        kw = max(21, int(round(frame_w * 0.075)) | 1)
        kh = max(9, int(round(roi_h * 0.11)) | 1)
        k_horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))
        k_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kh))
        bh_h = cv2.morphologyEx(v_chan, cv2.MORPH_BLACKHAT, k_horiz, borderType=cv2.BORDER_REPLICATE)
        bh_v = cv2.morphologyEx(v_chan, cv2.MORPH_BLACKHAT, k_vert, borderType=cv2.BORDER_REPLICATE)
        bh = cv2.max(bh_h, bh_v)
        mask = ((bh >= cfg.dark_contrast_min) & (v_chan <= cfg.dark_v_max)).astype(np.uint8) * 255
        return mask

    @staticmethod
    def _split_dark_dashes_and_borders(
        dark_mask: np.ndarray, roi_h: int, frame_w: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Separate short isolated center dashes from long continuous solid border lines."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)
        if num_labels <= 1:
            empty = np.zeros_like(dark_mask)
            return empty, empty

        roi_area = float(max(1, roi_h * frame_w))
        dash_lut = np.zeros(num_labels, dtype=np.uint8)
        border_lut = np.zeros(num_labels, dtype=np.uint8)

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 10 or area > 0.14 * roi_area:
                continue
            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh_box = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            diag = math.hypot(bw, bh_box)

            # Reject wide dark floor strips grazing the horizon edge of the ROI.
            if y0 <= 2 and bw >= 0.14 * frame_w and bh_box <= 0.18 * roi_h:
                continue

            touches_lr = (x0 <= 3) or (x0 + bw >= frame_w - 3)
            touches_top = y0 <= 3
            touches_tb = touches_top or (y0 + bh_box >= roi_h - 3)

            # Solid borders span the majority of ROI height/width, start from the horizon
            # edge, or clip the side edges — never a close-up bottom center dash.
            is_border = (
                bh_box >= 0.55 * roi_h
                or (touches_top and bh_box >= 0.30 * roi_h)
                or bw >= 0.32 * frame_w
                or (touches_lr and touches_tb)
                or (touches_lr and diag >= 0.12 * frame_w)
            )
            if is_border:
                border_lut[lbl] = 255
            else:
                dash_lut[lbl] = 255

        return dash_lut[labels], border_lut[labels]

    def _extract_dark_lane_centroids(
        self,
        dash_mask: np.ndarray,
        border_mask: np.ndarray,
        roi_top: int,
        roi_h: int,
        frame_w: int,
        cfg: SystemConfig,
    ) -> Tuple[List[Tuple[int, int]], str]:
        """Track black center dashes between solid black lane borders bottom-to-top."""
        n = cfg.num_slices
        slice_h = roi_h / float(n)
        min_run_w = max(2, cfg.min_run_width_px - 1)
        max_run_w = max(min_run_w + 2, int(round(frame_w * cfg.max_run_width_ratio)))
        min_px = max(5, cfg.min_slice_pixels - 4)
        margin_x = frame_w * cfg.edge_margin_ratio
        base_jump = frame_w * cfg.max_slice_jump_ratio

        selected: List[Tuple[int, int]] = []
        last_slice_idx: Optional[int] = None
        dash_hits = 0
        border_hits = 0

        for i in range(n):
            y1 = int(round(roi_h - i * slice_h))
            y0 = int(round(roi_h - (i + 1) * slice_h))
            y0 = max(0, min(y1 - 1, y0))
            band_dash = dash_mask[y0:y1, :]
            band_border = border_mask[y0:y1, :]
            if band_dash.size == 0:
                continue

            band_h = y1 - y0
            y_mid_roi = 0.5 * (y0 + y1)
            y_mid_full = int(round(roi_top + y_mid_roi))
            y_norm = y_mid_roi / float(roi_h)
            col_thresh = max(1, min(2, band_h // 5))

            dash_cols = np.count_nonzero(band_dash, axis=0)
            dash_runs = self._find_horizontal_runs(
                dash_cols >= col_thresh, dash_cols, min_run_w, max_run_w, min_px
            )

            border_cols = np.count_nonzero(band_border, axis=0)
            border_runs = self._find_horizontal_runs(
                border_cols >= col_thresh, border_cols, min_run_w, max_run_w, min_px
            )

            prev_x = self._predict_prev_x(y_norm)
            if not selected:
                expected_x = prev_x if prev_x is not None else frame_w * 0.5
                limit = frame_w * (0.32 if prev_x is not None else 0.42)
            else:
                assert last_slice_idx is not None
                gap = i - last_slice_idx
                if len(selected) >= 2:
                    dx = selected[-1][0] - selected[-2][0]
                    dy = max(1.0, float(selected[-2][1] - selected[-1][1]))
                    step_y = float(selected[-1][1] - y_mid_full)
                    slope_step = np.clip((dx / dy) * step_y * 0.75, -base_jump, base_jump)
                    expected_x = selected[-1][0] + float(slope_step)
                else:
                    expected_x = float(selected[-1][0])
                if prev_x is not None:
                    expected_x = 0.70 * expected_x + 0.30 * prev_x
                limit = min(frame_w * 0.45, base_jump * (1.0 + 0.55 * (gap - 1)))

            # Identify enclosing left/right solid lane borders around expected_x.
            border_xs = sorted(b[0] for b in border_runs)
            left_borders = [bx for bx in border_xs if bx < expected_x - 10.0]
            right_borders = [bx for bx in border_xs if bx > expected_x + 10.0]
            left_b = left_borders[-1] if left_borders else None
            right_b = right_borders[0] if right_borders else None
            if left_b is not None and right_b is not None:
                span = right_b - left_b
                if span < frame_w * 0.12 or span > frame_w * 0.98:
                    left_b, right_b = None, None

            # Keep only dashes strictly inside the enclosing solid borders (blocks marks outside lane).
            pad_b = frame_w * 0.025
            inside_dashes = [
                d
                for d in dash_runs
                if (left_b is None or d[0] > left_b + pad_b)
                and (right_b is None or d[0] < right_b - pad_b)
            ]

            picked_x: Optional[float] = None
            picked_from_dash = False

            if inside_dashes:
                if not selected:
                    filtered = [
                        c
                        for c in inside_dashes
                        if (margin_x <= c[0] <= frame_w - margin_x)
                        or (prev_x is not None and abs(c[0] - prev_x) < frame_w * 0.14)
                    ]
                    pool = filtered if filtered else inside_dashes
                else:
                    pool = inside_dashes
                best = min(pool, key=lambda c: abs(c[0] - expected_x))
                if abs(best[0] - expected_x) <= limit:
                    picked_x = best[0]
                    picked_from_dash = True

            # Dash-gap fallback: midpoint between left and right solid borders.
            if picked_x is None and left_b is not None and right_b is not None:
                mid = 0.5 * (left_b + right_b)
                if abs(mid - expected_x) <= limit:
                    picked_x = mid

            if picked_x is not None:
                selected.append((int(round(picked_x)), y_mid_full))
                last_slice_idx = i
                if picked_from_dash:
                    dash_hits += 1
                else:
                    border_hits += 1

        cue = "dark_center" if dash_hits > 0 else ("border_midpoint" if border_hits > 0 else "none")
        return selected, cue

    def _build_white_mask(self, hsv: np.ndarray, cfg: SystemConfig) -> np.ndarray:
        """Threshold bright low-saturation white lane markings."""
        lower = np.array([0, 0, cfg.white_v_min], dtype=np.uint8)
        upper = np.array([180, cfg.white_s_max, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_kernel)
        return mask

    def _build_red_mask(self, hsv: np.ndarray, cfg: SystemConfig) -> np.ndarray:
        """Threshold red curb tiles (wraps around hue 0 / 180 in OpenCV HSV)."""
        low1 = np.array([0, cfg.red_s_min, cfg.red_v_min], dtype=np.uint8)
        up1 = np.array([cfg.red_h_low_max, 255, 255], dtype=np.uint8)
        low2 = np.array([cfg.red_h_high_min, cfg.red_s_min, cfg.red_v_min], dtype=np.uint8)
        up2 = np.array([180, 255, 255], dtype=np.uint8)
        mask = cv2.bitwise_or(cv2.inRange(hsv, low1, up1), cv2.inRange(hsv, low2, up2))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_kernel)
        return mask

    @staticmethod
    def _suppress_curb_white(
        white_mask: np.ndarray,
        red_mask: np.ndarray,
        frame_w: int,
        cfg: SystemConfig,
    ) -> np.ndarray:
        """Remove white connected components that physically border red curb tiles."""
        if not np.any(red_mask):
            return white_mask

        radius = max(3, int(round(frame_w * cfg.red_touch_dilate_ratio)))
        k_w = radius * 2 + 1
        k_h = max(3, radius + (1 - radius % 2))
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_w, k_h))
        red_halo = cv2.dilate(red_mask, dil_kernel)

        num_labels, labels = cv2.connectedComponents(white_mask, connectivity=8)
        if num_labels <= 1:
            return white_mask

        # Find all white component IDs overlapping the dilated red border.
        touching_ids = np.unique(labels[red_halo > 0])
        if touching_ids.size == 0:
            return white_mask

        keep = np.ones(num_labels, dtype=np.uint8) * 255
        keep[0] = 0
        keep[touching_ids] = 0
        return keep[labels]

    def _predict_prev_x(self, y_norm: float) -> Optional[float]:
        """Evaluate previous-frame EMA polynomial at normalized ROI height."""
        if self._ema_coeffs is None or self.lost_frames > 8:
            return None
        a_c, b_c, c_c = self._ema_coeffs
        return float(a_c * (y_norm ** 2) + b_c * y_norm + c_c)

    def _extract_white_centroids(
        self,
        white_mask: np.ndarray,
        roi_top: int,
        roi_h: int,
        frame_w: int,
        cfg: SystemConfig,
    ) -> List[Tuple[int, int]]:
        """Scan horizontal ROI slices bottom-to-top and track the center line."""
        n = cfg.num_slices
        slice_h = roi_h / float(n)
        max_run_w = max(cfg.min_run_width_px + 2, int(round(frame_w * cfg.max_run_width_ratio)))
        margin_x = frame_w * cfg.edge_margin_ratio
        base_jump = frame_w * cfg.max_slice_jump_ratio

        selected: List[Tuple[int, int]] = []
        last_slice_idx: Optional[int] = None

        # Iterate i = 0 (bottom slice, closest to car) -> n - 1 (top slice, lookahead).
        for i in range(n):
            y1 = int(round(roi_h - i * slice_h))
            y0 = int(round(roi_h - (i + 1) * slice_h))
            y0 = max(0, min(y1 - 1, y0))
            band = white_mask[y0:y1, :]
            if band.size == 0:
                continue

            band_h = y1 - y0
            y_mid_roi = 0.5 * (y0 + y1)
            y_mid_full = int(round(roi_top + y_mid_roi))
            y_norm = y_mid_roi / float(roi_h)

            # Find contiguous horizontal runs with active white pixels.
            col_counts = np.count_nonzero(band, axis=0)
            active = col_counts >= max(1, min(2, band_h // 4))
            candidates = self._find_horizontal_runs(
                active, col_counts, cfg.min_run_width_px, max_run_w, cfg.min_slice_pixels
            )
            if not candidates:
                continue

            prev_x = self._predict_prev_x(y_norm)

            if not selected:
                # Filter extreme outer borders unless prior lane was genuinely there.
                anchor = prev_x if prev_x is not None else frame_w * 0.5
                max_anchor_dist = frame_w * (0.30 if prev_x is not None else 0.42)
                filtered = [
                    c for c in candidates
                    if (margin_x <= c[0] <= frame_w - margin_x)
                    or (prev_x is not None and abs(c[0] - prev_x) < frame_w * 0.12)
                ]
                pool = filtered if filtered else candidates
                best = min(pool, key=lambda c: abs(c[0] - anchor))
                if abs(best[0] - anchor) <= max_anchor_dist:
                    selected.append((int(round(best[0])), y_mid_full))
                    last_slice_idx = i
            else:
                # Predict next slice x using damped linear extrapolation for sharp turns.
                assert last_slice_idx is not None
                gap = i - last_slice_idx
                if len(selected) >= 2:
                    dx = selected[-1][0] - selected[-2][0]
                    dy = max(1.0, float(selected[-2][1] - selected[-1][1]))
                    step_y = float(selected[-1][1] - y_mid_full)
                    slope_step = np.clip((dx / dy) * step_y * 0.75, -base_jump, base_jump)
                    expected_x = selected[-1][0] + float(slope_step)
                else:
                    expected_x = float(selected[-1][0])

                if prev_x is not None:
                    expected_x = 0.70 * expected_x + 0.30 * prev_x

                jump_limit = min(frame_w * 0.45, base_jump * (1.0 + 0.55 * (gap - 1)))
                best = min(candidates, key=lambda c: abs(c[0] - expected_x))
                if abs(best[0] - expected_x) <= jump_limit:
                    selected.append((int(round(best[0])), y_mid_full))
                    last_slice_idx = i

        return selected

    @staticmethod
    def _find_horizontal_runs(
        active: np.ndarray,
        col_counts: np.ndarray,
        min_w: int,
        max_w: int,
        min_pixels: int,
    ) -> List[Tuple[float, int, int]]:
        """Return ``(weighted_cx, width, pixel_count)`` for valid white runs."""
        if not np.any(active):
            return []

        # Pad with False to locate rising and falling edges cleanly in NumPy.
        padded = np.empty(active.size + 2, dtype=np.uint8)
        padded[0] = 0
        padded[1:-1] = active.astype(np.uint8)
        padded[-1] = 0
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)

        runs: List[Tuple[float, int, int]] = []
        for s, e in zip(starts, ends):
            width = int(e - s)
            if width < min_w or width > max_w:
                continue
            weights = col_counts[s:e]
            total_px = int(weights.sum())
            if total_px < min_pixels:
                continue
            xs = np.arange(s, e, dtype=np.float64)
            cx = float(np.dot(xs, weights) / total_px)
            runs.append((cx, width, total_px))
        return runs

    @staticmethod
    def _extract_curb_midpoints(
        red_mask: np.ndarray,
        roi_top: int,
        roi_h: int,
        frame_w: int,
        cfg: SystemConfig,
    ) -> List[Tuple[int, int]]:
        """Fallback: midpoint between left and right red curbs when both appear."""
        n = cfg.num_slices
        slice_h = roi_h / float(n)
        mid_x = frame_w // 2
        pts: List[Tuple[int, int]] = []

        for i in range(n):
            y1 = int(round(roi_h - i * slice_h))
            y0 = max(0, int(round(roi_h - (i + 1) * slice_h)))
            band = red_mask[y0:y1, :]
            col_counts = np.count_nonzero(band, axis=0)
            left_cols = np.flatnonzero(col_counts[:mid_x] >= 2)
            right_cols = np.flatnonzero(col_counts[mid_x:] >= 2)
            if left_cols.size >= 3 and right_cols.size >= 3:
                inner_left = int(left_cols[-1])
                inner_right = int(mid_x + right_cols[0])
                if inner_right - inner_left >= int(frame_w * 0.20):
                    cx = (inner_left + inner_right) // 2
                    cy = int(round(roi_top + 0.5 * (y0 + y1)))
                    pts.append((cx, cy))
        return pts

    def _fit_polynomial(
        self,
        slice_pts: List[Tuple[int, int]],
        roi_top: int,
        roi_h: int,
        cfg: SystemConfig,
    ) -> Optional[np.ndarray]:
        """Fit ``x(y_norm) = a*y_norm^2 + b*y_norm + c`` from slice centroids."""
        count = len(slice_pts)
        if count == 0:
            return None

        xs = np.array([p[0] for p in slice_pts], dtype=np.float64)
        ys = np.array([(p[1] - roi_top) / float(roi_h) for p in slice_pts], dtype=np.float64)
        y_span = float(ys.max() - ys.min())

        if count >= cfg.poly_min_points_quad and y_span >= 0.30:
            coeffs = np.polyfit(ys, xs, deg=2)
            return coeffs.astype(np.float64)

        if count >= 2 and y_span >= 0.10:
            slope, intercept = np.polyfit(ys, xs, deg=1)
            return np.array([0.0, float(slope), float(intercept)], dtype=np.float64)

        # Single detected dash: shift previous curve horizontally if available.
        x0, y0 = float(xs[0]), float(ys[0])
        if self._ema_coeffs is not None:
            a_p, b_p, _ = self._ema_coeffs
            c_new = x0 - a_p * (y0 ** 2) - b_p * y0
            return np.array([float(a_p) * 0.5, float(b_p) * 0.7, float(c_new)], dtype=np.float64)
        return np.array([0.0, 0.0, x0], dtype=np.float64)


def draw_overlay(
    frame: np.ndarray,
    perception: PerceptionResult,
    wheel: float,
    speed: float,
    status: str = "RUNNING",
    failsafe_active: bool = False,
    failsafe_reason: str = "",
    fps: Optional[float] = None,
    config: Optional[SystemConfig] = None,
) -> np.ndarray:
    """Render the yellow lane-center curve and Wheel/Speed HUD onto a frame copy."""
    out = frame.copy()
    h, w = out.shape[:2]
    cfg = config.snapshot() if config is not None else SystemConfig()
    scale = max(0.55, min(1.35, w / 640.0))

    # 1. Optional debug markings (ROI line, slice centroids, lookahead vector).
    roi_top, roi_bottom = perception.roi_bounds
    if cfg.draw_debug and roi_bottom > roi_top:
        cv2.line(out, (0, roi_top), (w, roi_top), (255, 190, 0), 1, cv2.LINE_AA)
        for cx, cy in perception.slice_centroids:
            cv2.circle(out, (cx, cy), max(4, int(5 * scale)), (255, 0, 255), -1, cv2.LINE_AA)

    # 2. Yellow smooth lane-center curve (hidden once Failsafe declares lane lost).
    if len(perception.lane_points) >= 2 and not (failsafe_active and perception.used_memory):
        pts = np.array(perception.lane_points, dtype=np.int32)
        thickness = max(3, int(round(cfg.overlay_line_thickness * scale)))
        line_color = COLOR_YELLOW_MEMORY if perception.used_memory else COLOR_YELLOW

        # Blend only inside the polyline's tight bounding box for low latency.
        pad = thickness + 2
        x0 = max(0, int(pts[:, 0].min()) - pad)
        y0 = max(0, int(pts[:, 1].min()) - pad)
        x1 = min(w, int(pts[:, 0].max()) + pad + 1)
        y1 = min(h, int(pts[:, 1].max()) + pad + 1)
        if x1 > x0 and y1 > y0:
            sub = out[y0:y1, x0:x1]
            glow = sub.copy()
            local_pts = (pts - np.array([x0, y0], dtype=np.int32)).reshape((-1, 1, 2))
            cv2.polylines(
                glow,
                [local_pts],
                isClosed=False,
                color=line_color,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )
            cv2.addWeighted(glow, 0.78, sub, 0.22, 0.0, sub)

    if cfg.draw_debug and perception.target_point is not None:
        tx, ty = perception.target_point
        mid_x = w // 2
        cv2.line(out, (mid_x, ty), (tx, ty), (0, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(out, (mid_x, ty), max(4, int(4 * scale)), (200, 200, 200), -1)
        cv2.circle(out, (tx, ty), max(5, int(6 * scale)), (0, 140, 255), -1)

    # 3. Wheel & Speed HUD readout (right side above road, matching assignment image).
    wheel_text = f"Wheel: {round(wheel):d}%"
    speed_text = f"Speed: {round(speed):d}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.85 * scale
    font_thick = max(2, int(round(2.2 * scale)))

    (wt_w, wt_h), _ = cv2.getTextSize(wheel_text, font, font_scale, font_thick)
    (st_w, st_h), _ = cv2.getTextSize(speed_text, font, font_scale, font_thick)
    box_w = max(wt_w, st_w) + int(24 * scale)
    box_h = wt_h + st_h + int(30 * scale)

    box_x = max(8, int(w * 0.57))
    if box_x + box_w > w - 10:
        box_x = max(8, w - box_w - 10)
    box_y = max(int(44 * scale), int(h * 0.62) - box_h // 2)
    if box_y + box_h > h - 10:
        box_y = max(8, h - box_h - 10)

    _blend_rect(out, (box_x, box_y), (box_x + box_w, box_y + box_h), COLOR_DARK_BG, 0.45)

    text_color = (90, 90, 255) if failsafe_active else COLOR_GREEN_HUD
    tx_pos = box_x + int(12 * scale)
    ty_wheel = box_y + wt_h + int(10 * scale)
    ty_speed = ty_wheel + st_h + int(10 * scale)
    _put_shadow_text(out, wheel_text, (tx_pos, ty_wheel), font, font_scale, text_color, font_thick)
    _put_shadow_text(out, speed_text, (tx_pos, ty_speed), font, font_scale, text_color, font_thick)

    # 4. Compact status badge (top-left) and telemetry timing (top-right).
    status_label = status
    if perception.used_memory and not failsafe_active:
        status_label = f"MEMORY HOLD ({perception.lost_frames}/{cfg.max_lost_frames})"
    badge_color = (
        COLOR_RED_ALERT
        if failsafe_active
        else (0, 165, 255)
        if perception.used_memory
        else (40, 160, 40)
        if status == "RUNNING"
        else (100, 100, 100)
    )
    _draw_pill(out, status_label, (10, 10), badge_color, scale * 0.55)

    meta_parts = [f"{perception.processing_ms:.1f}ms"]
    if fps is not None and fps > 0:
        meta_parts.append(f"{fps:.0f} FPS")
        meta_parts.append(f"v{VERSION}")
    meta_text = " | ".join(meta_parts)
    (mw, _), _ = cv2.getTextSize(meta_text, font, 0.5 * scale, 1)
    _draw_pill(out, meta_text, (max(10, w - mw - int(26 * scale)), 10), (45, 45, 45), scale * 0.50)

    # 5. Optional debug HSV mask inset (bottom-left).
    if cfg.draw_debug and perception.debug_mask is not None:
        inset_w = max(80, w // 4)
        inset_h = max(40, int(inset_w * perception.debug_mask.shape[0] / max(1, perception.debug_mask.shape[1])))
        inset = cv2.resize(perception.debug_mask, (inset_w, inset_h), interpolation=cv2.INTER_NEAREST)
        inset_bgr = cv2.cvtColor(inset, cv2.COLOR_GRAY2BGR)
        y_end = h - 8
        y_start = max(0, y_end - inset_h)
        out[y_start:y_end, 8 : 8 + inset_w] = inset_bgr[: y_end - y_start, :inset_w]
        cv2.rectangle(out, (8, y_start), (8 + inset_w, y_end), COLOR_WHITE, 1)

    # 6. Failsafe active alert banner (FR-09).
    if failsafe_active:
        banner_h = max(40, int(52 * scale))
        banner_y0 = int(42 * scale)
        banner_y1 = min(h, banner_y0 + banner_h)
        _blend_rect(out, (0, banner_y0), (w, banner_y1), COLOR_RED_ALERT, 0.82)

        reason_map = {
            "lane_lost": f"LANE LOST > {cfg.max_lost_frames} FRAMES",
            "feed_stall": f"VIDEO STALLED > {cfg.max_feed_stall_sec:.1f}s",
        }
        detail = reason_map.get(failsafe_reason, failsafe_reason.upper())
        msg = f"FAILSAFE ACTIVE - {detail}" if detail else "FAILSAFE ACTIVE"
        b_scale = 0.65 * scale
        (tw, th), _ = cv2.getTextSize(msg, font, b_scale, max(2, int(2 * scale)))
        if tw > w - 20:
            b_scale *= (w - 20) / float(tw)
            (tw, th), _ = cv2.getTextSize(msg, font, b_scale, 2)
        tx = max(10, (w - tw) // 2)
        ty = banner_y0 + (banner_h + th) // 2 - 2
        _put_shadow_text(out, msg, (tx, ty), font, b_scale, COLOR_WHITE, max(2, int(2 * scale)))

    return out


def _blend_rect(
    img: np.ndarray,
    top_left: Tuple[int, int],
    bottom_right: Tuple[int, int],
    color: Tuple[int, int, int],
    alpha: float,
) -> None:
    """Alpha-blend a solid rectangle directly on its ROI slice (no full-frame copy)."""
    h, w = img.shape[:2]
    x0 = max(0, min(w, top_left[0]))
    y0 = max(0, min(h, top_left[1]))
    x1 = max(0, min(w, bottom_right[0]))
    y1 = max(0, min(h, bottom_right[1]))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    tint = np.empty_like(roi)
    tint[:] = color
    cv2.addWeighted(tint, alpha, roi, 1.0 - alpha, 0.0, roi)


def _put_shadow_text(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font: int,
    scale: float,
    color: Tuple[int, int, int],
    thickness: int,
) -> None:
    x, y = org
    cv2.putText(img, text, (x + 2, y + 2), font, scale, COLOR_DARK_BG, thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _draw_pill(
    img: np.ndarray,
    text: str,
    top_left: Tuple[int, int],
    bg_color: Tuple[int, int, int],
    font_scale: float,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = max(1, int(round(font_scale * 2.4)))
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thick)
    pad_x, pad_y = 8, 6
    x0, y0 = top_left
    x1, y1 = x0 + tw + pad_x * 2, y0 + th + pad_y * 2
    _blend_rect(img, (x0, y0), (x1, y1), bg_color, 0.78)
    cv2.putText(img, text, (x0 + pad_x, y0 + pad_y + th), font, font_scale, COLOR_WHITE, thick, cv2.LINE_AA)

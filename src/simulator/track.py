"""Track geometry and top-down racing-mat renderer for the FPV simulator.

Coordinate convention (image-aligned, y-down, world units in meters):
  - Heading psi is measured from +x toward +y.
  - Forward unit vector: (cos(psi), sin(psi)).
  - Right unit vector  : (-sin(psi), cos(psi)).
"""

from __future__ import annotations

import math
from typing import Tuple

import cv2
import numpy as np

TRACK_PRESETS = ["course_mat", "oval", "wavy"]

# BGR palette closely matching the physical classroom racing mat.
SURROUND_BGR = (55, 90, 55)
ASPHALT_BGR = (82, 66, 52)
WHITE_EDGE_BGR = (242, 244, 246)
WHITE_DASH_BGR = (242, 244, 246)
CURB_RED_BGR = (35, 35, 225)
CURB_WHITE_BGR = (245, 245, 245)
CHEVRON_BGR = (110, 100, 92)
YELLOW_STRIPE_BGR = (30, 220, 240)


def _sample_preset(name: str, num_raw: int = 4000) -> np.ndarray:
    """Return raw closed centerline points ``(num_raw, 2)`` in meters."""
    if name == "oval":
        straight = 1.6
        r = 0.50
        half_s = straight * 0.5
        perim = 2.0 * straight + 2.0 * math.pi * r
        ts = np.linspace(0.0, perim, num_raw, endpoint=False)
        pts = np.empty((num_raw, 2), dtype=np.float64)
        arc = math.pi * r
        for i, d in enumerate(ts):
            if d < straight:
                pts[i] = (-half_s + d, -r)
            elif d < straight + arc:
                ang = -math.pi * 0.5 + (d - straight) / r
                pts[i] = (half_s + r * math.cos(ang), r * math.sin(ang))
            elif d < 2.0 * straight + arc:
                u = d - (straight + arc)
                pts[i] = (half_s - u, r)
            else:
                ang = math.pi * 0.5 + (d - (2.0 * straight + arc)) / r
                pts[i] = (-half_s + r * math.cos(ang), r * math.sin(ang))
        return pts

    theta = np.linspace(0.0, 2.0 * math.pi, num_raw, endpoint=False)
    if name == "course_mat":
        r = 1.0 + 0.22 * np.cos(2.0 * theta) + 0.10 * np.sin(3.0 * theta)
        x = 1.15 * r * np.cos(theta)
        y = 0.80 * r * np.sin(theta)
        return np.column_stack((x, y))

    if name == "wavy":
        r = 1.0 + 0.06 * np.sin(5.0 * theta)
        x = 1.0 * r * np.cos(theta)
        y = 0.85 * r * np.sin(theta)
        return np.column_stack((x, y))

    raise ValueError(f"Unknown track preset '{name}'. Available: {TRACK_PRESETS}")


class Track:
    """Closed 2D track centerline, spatial projector, and mat canvas generator."""

    def __init__(
        self,
        name: str = "course_mat",
        road_half_width_m: float = 0.16,
        px_per_m: int = 300,
        mirror: bool = False,
        spacing_m: float = 0.005,
        seed: int = 0,
    ) -> None:
        if name not in TRACK_PRESETS:
            raise ValueError(f"Unknown track preset '{name}'. Choose from {TRACK_PRESETS}.")

        self.name = name
        self.road_half_width_m = float(road_half_width_m)
        self.px_per_m = int(px_per_m)
        self.mirror = bool(mirror)
        self.spacing_m = float(spacing_m)
        self.seed = int(seed)

        raw = _sample_preset(name, num_raw=4000)
        if mirror:
            raw = raw[::-1].copy()

        # Close loop for arc-length computation, then resample uniformly.
        closed = np.vstack((raw, raw[0:1]))
        diffs = np.diff(closed, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum_s[-1])

        n_pts = max(120, int(round(total_len / self.spacing_m)))
        s_uniform = np.linspace(0.0, total_len, n_pts, endpoint=False)
        x_u = np.interp(s_uniform, cum_s, closed[:, 0])
        y_u = np.interp(s_uniform, cum_s, closed[:, 1])

        self.points = np.column_stack((x_u, y_u))
        self.s = s_uniform
        self.length = total_len
        self.n_points = n_pts

        # Central-difference unit tangents and right-hand normals.
        prev_pts = np.roll(self.points, 1, axis=0)
        next_pts = np.roll(self.points, -1, axis=0)
        tang = next_pts - prev_pts
        norms = np.hypot(tang[:, 0], tang[:, 1])
        norms = np.maximum(norms, 1e-9)
        self.tangents = tang / norms[:, None]
        # Right unit normal in y-down coordinates: (-ty, tx)
        self.normals = np.column_stack((-self.tangents[:, 1], self.tangents[:, 0]))

        # Bounding box and canvas mapping with 1.0 m margin.
        margin_m = 1.0
        self.min_x = float(self.points[:, 0].min()) - margin_m
        self.max_x = float(self.points[:, 0].max()) + margin_m
        self.min_y = float(self.points[:, 1].min()) - margin_m
        self.max_y = float(self.points[:, 1].max()) + margin_m
        self.canvas_w = int(math.ceil((self.max_x - self.min_x) * self.px_per_m))
        self.canvas_h = int(math.ceil((self.max_y - self.min_y) * self.px_per_m))

    def min_radius(self) -> float:
        """Estimate minimum centerline curvature radius in meters."""
        prev_t = np.roll(self.tangents, 1, axis=0)
        next_t = np.roll(self.tangents, -1, axis=0)
        # Signed angle change across 2*ds
        cross = prev_t[:, 0] * next_t[:, 1] - prev_t[:, 1] * next_t[:, 0]
        dot = np.clip(prev_t[:, 0] * next_t[:, 0] + prev_t[:, 1] * next_t[:, 1], -1.0, 1.0)
        dtheta = np.arctan2(np.abs(cross), dot)
        ds2 = 2.0 * (self.length / float(self.n_points))
        kappa = dtheta / max(1e-9, ds2)
        max_kappa = float(np.max(kappa))
        return float("inf") if max_kappa < 1e-9 else (1.0 / max_kappa)

    def world_to_canvas(self, x: float, y: float) -> Tuple[float, float]:
        """Convert world coordinates (meters) to canvas pixel coordinates."""
        px = (x - self.min_x) * self.px_per_m
        py = (y - self.min_y) * self.px_per_m
        return px, py

    def world_points_to_canvas(self, pts: np.ndarray) -> np.ndarray:
        """Vectorized conversion of ``(N, 2)`` world points to int32 canvas pixels."""
        px = (pts[:, 0] - self.min_x) * self.px_per_m
        py = (pts[:, 1] - self.min_y) * self.px_per_m
        return np.round(np.column_stack((px, py))).astype(np.int32)

    def project(
        self, x: float, y: float, hint_idx: int | None = None
    ) -> Tuple[float, float, int]:
        """Project ``(x, y)`` onto centerline -> ``(s, signed_d, nearest_idx)``.

        Positive ``d`` means the point is to the RIGHT of the centerline.
        """
        if hint_idx is None:
            dx = self.points[:, 0] - x
            dy = self.points[:, 1] - y
            dist2 = dx * dx + dy * dy
            idx = int(np.argmin(dist2))
        else:
            offsets = np.arange(-60, 61)
            cand_idx = (int(hint_idx) + offsets) % self.n_points
            cand_pts = self.points[cand_idx]
            dx = cand_pts[:, 0] - x
            dy = cand_pts[:, 1] - y
            best_local = int(np.argmin(dx * dx + dy * dy))
            idx = int(cand_idx[best_local])

        vx = x - float(self.points[idx, 0])
        vy = y - float(self.points[idx, 1])
        d = vx * float(self.normals[idx, 0]) + vy * float(self.normals[idx, 1])
        return float(self.s[idx]), float(d), idx

    def pose_at(self, s: float) -> Tuple[float, float, float]:
        """Return ``(x, y, heading_rad)`` at arc-length ``s`` (wraps around loop)."""
        s_mod = float(s) % self.length
        idx = int(np.searchsorted(self.s, s_mod, side="right")) - 1
        idx = max(0, min(self.n_points - 1, idx))
        x = float(self.points[idx, 0])
        y = float(self.points[idx, 1])
        heading = math.atan2(float(self.tangents[idx, 1]), float(self.tangents[idx, 0]))
        return x, y, heading

    def render_canvas(self) -> Tuple[np.ndarray, float]:
        """Render the full racing-mat canvas BGR image and return ``(canvas, px_per_m)``."""
        ppm = float(self.px_per_m)
        w_m = self.road_half_width_m
        canvas = np.empty((self.canvas_h, self.canvas_w, 3), dtype=np.uint8)
        canvas[:] = SURROUND_BGR

        # 2. Dark asphalt road surface
        center_px = self.world_points_to_canvas(self.points).reshape((-1, 1, 2))
        road_thick = max(4, int(round(2.0 * w_m * ppm)))
        road_mask = np.zeros((self.canvas_h, self.canvas_w), dtype=np.uint8)
        cv2.polylines(road_mask, [center_px], True, 255, road_thick, cv2.LINE_AA)
        cv2.polylines(canvas, [center_px], True, ASPHALT_BGR, road_thick, cv2.LINE_AA)

        # Light seeded asphalt grain on road pixels
        rng = np.random.default_rng(self.seed + 17)
        noise = rng.integers(-6, 7, size=(self.canvas_h, self.canvas_w, 1), dtype=np.int16)
        road_idx = road_mask > 0
        noisy_road = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        canvas[road_idx] = noisy_road[road_idx]

        # 3. White solid edge lines at +/- (W - 0.005 m)
        edge_thick = max(2, int(round(0.010 * ppm)))
        edge_offset = w_m - 0.005
        for sign in (-1.0, 1.0):
            edge_world = self.points + sign * edge_offset * self.normals
            edge_px = self.world_points_to_canvas(edge_world).reshape((-1, 1, 2))
            cv2.polylines(canvas, [edge_px], True, WHITE_EDGE_BGR, edge_thick, cv2.LINE_AA)

        # 4. Red/white alternating curbs physically touching edge lines at +/- (W + 0.012 m)
        curb_thick = max(3, int(round(0.024 * ppm)))
        curb_offset = w_m + 0.012
        curb_tile_len = 0.040
        step_pts = max(1, int(round(curb_tile_len / self.spacing_m)))
        for sign in (-1.0, 1.0):
            curb_world = self.points + sign * curb_offset * self.normals
            curb_px = self.world_points_to_canvas(curb_world)
            for idx, start in enumerate(range(0, self.n_points, step_pts)):
                end = min(self.n_points, start + step_pts + 1)
                seg = curb_px[start:end]
                if end == self.n_points and start > 0:
                    seg = np.vstack((seg, curb_px[0:1]))
                if len(seg) < 2:
                    continue
                col = CURB_RED_BGR if (idx % 2 == 0) else CURB_WHITE_BGR
                cv2.polylines(canvas, [seg.reshape((-1, 1, 2))], False, col, curb_thick, cv2.LINE_AA)

        # 5. Faint grey lane chevrons every 0.35 m in each half-lane (+/- W/2)
        chev_step = max(4, int(round(0.35 / self.spacing_m)))
        chev_thick = max(1, int(round(0.008 * ppm)))
        half_lane = w_m * 0.50
        arm_back = 0.032
        arm_wide = 0.032
        for i in range(0, self.n_points, chev_step):
            c = self.points[i]
            t = self.tangents[i]
            n = self.normals[i]
            for sign in (-1.0, 1.0):
                apex = c + sign * half_lane * n + 0.015 * t
                p_left = apex - arm_back * t - arm_wide * n
                p_right = apex - arm_back * t + arm_wide * n
                tri = self.world_points_to_canvas(np.vstack((p_left, apex, p_right)))
                cv2.polylines(canvas, [tri.reshape((-1, 1, 2))], False, CHEVRON_BGR, chev_thick, cv2.LINE_AA)

        # 6. Crisp white dashed center line (dash 0.05 m, gap 0.035 m, width 0.012 m)
        dash_len = 0.050
        gap_len = 0.035
        cycle = dash_len + gap_len
        dash_thick = max(2, int(round(0.012 * ppm)))
        s_pos = 0.0
        while s_pos < self.length - 0.015:
            s_end = min(self.length, s_pos + dash_len)
            i0 = int(np.searchsorted(self.s, s_pos))
            i1 = int(np.searchsorted(self.s, s_end))
            if i1 > i0 + 1:
                seg = center_px[i0:i1]
                cv2.polylines(canvas, [seg], False, WHITE_DASH_BGR, dash_thick, cv2.LINE_AA)
            s_pos += cycle

        # 7. Checkered start/finish band at s=0 and yellow crossing stripes at s=L/2
        self._draw_start_finish(canvas, idx=0)
        mid_idx = self.n_points // 2
        self._draw_yellow_stripes(canvas, idx=mid_idx)

        return canvas, ppm

    def _draw_start_finish(self, canvas: np.ndarray, idx: int) -> None:
        c = self.points[idx]
        t = self.tangents[idx]
        n = self.normals[idx]
        sq = 0.020
        n_across = max(4, int(round((2.0 * self.road_half_width_m) / sq)))
        for row in range(2):
            s_off = (row - 0.5) * sq
            for col in range(n_across):
                d0 = -self.road_half_width_m + col * sq
                d1 = min(self.road_half_width_m, d0 + sq)
                corners = np.array(
                    [
                        c + s_off * t + d0 * n,
                        c + (s_off + sq) * t + d0 * n,
                        c + (s_off + sq) * t + d1 * n,
                        c + s_off * t + d1 * n,
                    ]
                )
                poly = self.world_points_to_canvas(corners)
                color = (245, 245, 245) if ((row + col) % 2 == 0) else (25, 25, 25)
                cv2.fillConvexPoly(canvas, poly, color, cv2.LINE_AA)

    def _draw_yellow_stripes(self, canvas: np.ndarray, idx: int) -> None:
        c = self.points[idx]
        t = self.tangents[idx]
        n = self.normals[idx]
        stripe_len = 0.030
        stripe_w = 0.026
        gap = 0.018
        step = stripe_w + gap
        d = -self.road_half_width_m + 0.02
        while d + stripe_w <= self.road_half_width_m - 0.015:
            corners = np.array(
                [
                    c - 0.5 * stripe_len * t + d * n,
                    c + 0.5 * stripe_len * t + d * n,
                    c + 0.5 * stripe_len * t + (d + stripe_w) * n,
                    c - 0.5 * stripe_len * t + (d + stripe_w) * n,
                ]
            )
            poly = self.world_points_to_canvas(corners)
            cv2.fillConvexPoly(canvas, poly, YELLOW_STRIPE_BGR, cv2.LINE_AA)
            d += step

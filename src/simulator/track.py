"""Track geometry and top-down racing-mat renderer for the FPV simulator.

Coordinate convention (image-aligned, y-down, world units in meters):
  - Heading psi is measured from +x toward +y.
  - Forward unit vector: (cos(psi), sin(psi)).
  - Right unit vector  : (-sin(psi), cos(psi)).

Presets:
  - ``course_mat``     : 1:1 topological replica of the classroom serpentine racing mat
                         (left main straight, 5 alternating 180-deg hairpins, sand
                         infields, blue river, tire barriers, parking lot).
  - ``double_hairpin`` : Technical mat with opposing deep left/right hairpins.
  - ``s_chicane``      : Flowing alternating S-chicanes paired with fast straights.
  - ``grand_prix``     : Asymmetric GP circuit mixing sweeping curves & tight hairpins.
  - ``oval``           : Baseline fast stadium loop.
  - ``wavy``           : Smooth continuous slalom loop.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import cv2
import numpy as np

TRACK_PRESETS = [
    "course_mat",
    "pink_board",
    "white_board",
    "double_hairpin",
    "s_chicane",
    "grand_prix",
    "oval",
    "wavy",
]

FOAM_BOARDS = ("pink_board", "white_board")
FOAM_BOARD_SCALE = 0.35

# BGR palette closely matching the physical classroom racing mat & foam boards.
SURROUND_BGR = (92, 84, 68)  # Dark slate-teal vinyl mat border
PINK_BOARD_BGR = (196, 134, 244)
PINK_FLOOR_TILE_BGR = (204, 204, 206)
PINK_FLOOR_GROUT_BGR = (164, 164, 168)
WHITE_BOARD_BGR = (238, 238, 240)
WHITE_FLOOR_DARK_BGR = (84, 82, 80)
WHITE_FLOOR_LIGHT_BGR = (146, 144, 142)
MARKER_BLACK_BGR = (28, 26, 30)
START_BLUE_BGR = (212, 160, 118)
GRASS_BGR = (60, 148, 72)
SAND_BGR = (88, 174, 224)
RIVER_BGR = (224, 158, 86)
PARKING_BGR = (114, 106, 98)  # Below white_v_min=140 so never mistaken for white line
PARKING_LINE_BGR = (45, 190, 220)
TIRE_BGR = (42, 42, 46)
ASPHALT_BGR = (82, 66, 52)
WHITE_EDGE_BGR = (242, 244, 246)
WHITE_DASH_BGR = (242, 244, 246)
CURB_RED_BGR = (35, 35, 225)
CURB_WHITE_BGR = (245, 245, 245)
CHEVRON_BGR = (106, 96, 88)
YELLOW_STRIPE_BGR = (30, 220, 240)


def _build_rounded_loop(
    vertices: Sequence[Tuple[float, float]],
    radii: float | Sequence[float],
    arc_step_deg: float = 0.4,
) -> np.ndarray:
    """Build a C1 tangent-continuous closed polyline by rounding polygon corners."""
    pts = [np.array(v, dtype=np.float64) for v in vertices]
    n = len(pts)
    if n < 3:
        raise ValueError("A closed track loop requires at least 3 vertices.")
    if isinstance(radii, (int, float)):
        r_list = [float(radii)] * n
    else:
        r_list = [float(r) for r in radii]
        if len(r_list) != n:
            raise ValueError("Length of radii must match vertices.")

    # Precompute tangent trim lengths at every corner so consecutive arcs never overlap.
    trims: List[float] = []
    unit_prev: List[np.ndarray] = []
    unit_next: List[np.ndarray] = []
    half_angles: List[float] = []
    eff_radii: List[float] = []

    edge_lens = [float(np.linalg.norm(pts[(i + 1) % n] - pts[i])) for i in range(n)]
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        u1 = p_prev - p_curr
        u2 = p_next - p_curr
        l1 = float(np.linalg.norm(u1))
        l2 = float(np.linalg.norm(u2))
        u1 /= max(1e-9, l1)
        u2 /= max(1e-9, l2)
        cos_a = float(np.clip(np.dot(u1, u2), -0.9999, 0.9999))
        angle = math.acos(cos_a)  # interior angle between incoming and outgoing edges
        half_a = 0.5 * angle
        tan_half = max(1e-6, math.tan(half_a))

        # Clamp trim to <= 48.5% of adjacent edge lengths so adjacent corners stay clean.
        max_trim = 0.485 * min(edge_lens[(i - 1) % n], edge_lens[i])
        desired_trim = r_list[i] / tan_half
        trim = min(desired_trim, max_trim)
        eff_r = trim * tan_half

        trims.append(trim)
        unit_prev.append(u1)
        unit_next.append(u2)
        half_angles.append(half_a)
        eff_radii.append(eff_r)

    out_pts: List[np.ndarray] = []
    for i in range(n):
        p_curr = pts[i]
        u1 = unit_prev[i]
        u2 = unit_next[i]
        trim = trims[i]
        eff_r = eff_radii[i]
        half_a = half_angles[i]

        t_in = p_curr + trim * u1
        t_out = p_curr + trim * u2

        # Center of tangent circle lies along angle bisector at distance R / sin(half_a).
        bis = u1 + u2
        bis_norm = float(np.linalg.norm(bis))
        if bis_norm < 1e-6 or eff_r < 1e-4:
            out_pts.append(p_curr)
            continue
        bis /= bis_norm
        center = p_curr + (eff_r / max(1e-6, math.sin(half_a))) * bis

        a0 = math.atan2(float(t_in[1] - center[1]), float(t_in[0] - center[0]))
        a1 = math.atan2(float(t_out[1] - center[1]), float(t_out[0] - center[0]))
        # Choose shortest angular sweep from a0 to a1
        da = math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))
        steps = max(4, int(math.ceil(abs(math.degrees(da)) / arc_step_deg)))
        for k in range(steps + 1):
            ang = a0 + da * (k / float(steps))
            out_pts.append(
                np.array([center[0] + eff_r * math.cos(ang), center[1] + eff_r * math.sin(ang)])
            )

    return np.vstack(out_pts)


def _sample_preset(name: str, num_raw: int = 4000) -> Tuple[np.ndarray, Tuple[float, float] | None]:
    """Return ``(raw_closed_points, start_anchor_xy)`` in world meters."""
    if name == "course_mat":
        # Exact 1:1 topological replica of the classroom serpentine racing mat:
        # Left main straight (x=0) up -> top straight -> 5 alternating hairpins -> bottom straight.
        verts = [
            (0.00, 3.80),  # bottom-left corner
            (0.00, 0.00),  # top-left corner (left main straight going UP)
            (2.65, 0.00),  # top-right upper
            (2.65, 0.76),  # top-right lower (180-deg hairpin #1)
            (0.84, 0.76),  # upper-inner-left top
            (0.84, 1.52),  # upper-inner-left bottom (180-deg hairpin #2)
            (2.38, 1.52),  # mid-right top beside river
            (2.38, 2.28),  # mid-right bottom beside river (180-deg hairpin #3)
            (0.84, 2.28),  # lower-inner-left top
            (0.84, 3.04),  # lower-inner-left bottom (180-deg hairpin #4)
            (2.65, 3.04),  # bottom-right upper above parking lot
            (2.65, 3.80),  # bottom-right lower (180-deg hairpin #5 -> bottom straight)
        ]
        radii = [0.42, 0.42, 0.365, 0.365, 0.365, 0.365, 0.365, 0.365, 0.365, 0.365, 0.365, 0.365]
        # Start/finish line sits on the left straight at (0.00, 1.45) heading UP (-y).
        return _build_rounded_loop(verts, radii), (0.00, 1.45)

    if name == "pink_board":
        # Replica of the classroom pink foam board (C-shaped dual right hairpins + straight inner spine).
        verts = [
            (0.00, 3.00),  # bottom-left corner
            (0.00, 0.00),  # top-left corner (left main straight going UP)
            (1.92, 0.00),  # top-right upper
            (1.92, 0.74),  # top-right lower (180-deg top hairpin)
            (0.76, 0.74),  # inner C-bay top-left
            (0.76, 2.26),  # inner C-bay bottom-left (vertical inner straight)
            (1.92, 2.26),  # bottom-right upper
            (1.92, 3.00),  # bottom-right lower (180-deg bottom hairpin)
        ]
        radii = [0.40, 0.40, 0.355, 0.355, 0.35, 0.35, 0.355, 0.355]
        return _build_rounded_loop(verts, radii), (0.00, 1.50)

    if name == "white_board":
        # Replica of classroom white foam board #1 (compact top lobe, curved inner C-bend, wider bottom lobe).
        verts = [
            (0.00, 3.06),  # bottom-left corner
            (0.00, 0.00),  # top-left corner (left straight with blue start mark)
            (1.90, 0.00),  # top-right upper
            (1.90, 0.78),  # top-right lower (compact top lobe)
            (0.84, 0.78),  # upper inner curve
            (0.84, 1.88),  # curved inner C-bend bottom
            (2.04, 1.88),  # wider bottom-right lobe upper
            (2.04, 3.06),  # wider bottom-right lobe lower
        ]
        radii = [0.38, 0.38, 0.37, 0.37, 0.38, 0.42, 0.54, 0.54]
        return _build_rounded_loop(verts, radii), (0.00, 1.48)

    if name == "double_hairpin":
        # Two deep opposing U-turn hairpins dipping into the center with >= 0.40 m radii.
        verts = [
            (0.00, 2.60),
            (0.00, 0.00),
            (1.30, 0.00),
            (1.30, 1.40),
            (2.15, 1.40),
            (2.15, 0.00),
            (3.50, 0.00),
            (3.50, 2.60),
        ]
        radii = [0.45, 0.45, 0.40, 0.40, 0.40, 0.40, 0.45, 0.45]
        return _build_rounded_loop(verts, radii), (0.00, 1.30)

    if name == "s_chicane":
        # Fast main straight at bottom + flowing left/right/left/right S-chicane across top.
        verts = [
            (0.00, 2.30),
            (0.00, 0.65),
            (0.95, 0.65),
            (0.95, 0.00),
            (1.90, 0.00),
            (1.90, 0.90),
            (2.85, 0.90),
            (2.85, 0.00),
            (3.85, 0.00),
            (3.85, 2.30),
        ]
        radii = [0.46, 0.38, 0.36, 0.36, 0.38, 0.38, 0.38, 0.38, 0.42, 0.46]
        return _build_rounded_loop(verts, radii), (1.90, 2.30)

    if name == "grand_prix":
        # Asymmetric GP circuit: long straight, fast sweeper, inner hairpin, diagonal stretch.
        verts = [
            (0.00, 2.80),
            (0.00, 0.00),
            (3.30, 0.00),
            (3.75, 1.28),
            (2.50, 1.68),
            (2.50, 0.74),
            (1.48, 0.74),
            (1.48, 2.02),
            (3.40, 2.22),
            (3.20, 3.06),
            (0.80, 3.06),
        ]
        radii = [0.44, 0.48, 0.55, 0.44, 0.40, 0.40, 0.40, 0.42, 0.40, 0.42, 0.45]
        return _build_rounded_loop(verts, radii), (0.00, 1.35)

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
        return pts, None

    theta = np.linspace(0.0, 2.0 * math.pi, num_raw, endpoint=False)
    if name == "wavy":
        r = 1.0 + 0.06 * np.sin(5.0 * theta)
        x = 1.0 * r * np.cos(theta)
        y = 0.85 * r * np.sin(theta)
        return np.column_stack((x, y)), None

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
        if name == "pink_board":
            self.surround_bgr = PINK_FLOOR_TILE_BGR
        elif name == "white_board":
            self.surround_bgr = WHITE_FLOOR_LIGHT_BGR
        else:
            self.surround_bgr = SURROUND_BGR

        # The real foam boards are ~70 x 100 cm; their presets are drawn in larger units.
        self.board_scale = FOAM_BOARD_SCALE if name in FOAM_BOARDS else 1.0
        raw, start_anchor = _sample_preset(name, num_raw=4000)
        if self.board_scale != 1.0:
            raw = raw * self.board_scale
            if start_anchor is not None:
                start_anchor = (start_anchor[0] * self.board_scale, start_anchor[1] * self.board_scale)

        # Close loop for arc-length computation, then resample uniformly.
        closed = np.vstack((raw, raw[0:1]))
        diffs = np.diff(closed, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        keep = np.concatenate(([True], seg_lens > 1e-7))
        closed = closed[keep]
        diffs = np.diff(closed, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum_s[-1])

        n_pts = max(120, int(round(total_len / self.spacing_m)))
        s_uniform = np.linspace(0.0, total_len, n_pts, endpoint=False)
        x_u = np.interp(s_uniform, cum_s, closed[:, 0])
        y_u = np.interp(s_uniform, cum_s, closed[:, 1])
        pts = np.column_stack((x_u, y_u))

        # Roll so s=0 sits cleanly on the intended start/finish straight.
        if start_anchor is not None:
            dx = pts[:, 0] - start_anchor[0]
            dy = pts[:, 1] - start_anchor[1]
            start_idx = int(np.argmin(dx * dx + dy * dy))
            pts = np.roll(pts, -start_idx, axis=0)

        if mirror:
            # Keep index 0 at the start/finish anchor while reversing travel direction.
            pts = np.vstack((pts[0:1], pts[1:][::-1]))

        self.points = pts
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

        # Bounding box and canvas mapping with 0.90 m margin.
        margin_m = 0.90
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
        """Render the full racing-mat or foam-board canvas BGR image."""
        ppm = float(self.px_per_m)
        if self.name in ("pink_board", "white_board"):
            return self._render_foam_board_canvas(ppm), ppm

        w_m = self.road_half_width_m
        canvas = np.empty((self.canvas_h, self.canvas_w, 3), dtype=np.uint8)
        canvas[:] = SURROUND_BGR

        # 1. Scenic infield decorations drawn beneath the road layer
        if self.name == "course_mat":
            self._draw_course_mat_scenery(canvas, ppm)
        else:
            # Subtle green racing-mat infield inside the closed loop
            loop_px = self.world_points_to_canvas(self.points).reshape((-1, 1, 2))
            cv2.fillPoly(canvas, [loop_px], (58, 98, 62), cv2.LINE_AA)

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

        # 7. Checkered start/finish band at s=0 and yellow crossing stripes
        self._draw_start_finish(canvas, idx=0)
        if self.name == "course_mat":
            for frac in (0.28, 0.55, 0.78):
                self._draw_yellow_stripes(canvas, idx=int(self.n_points * frac) % self.n_points)
        else:
            self._draw_yellow_stripes(canvas, idx=self.n_points // 2)

        return canvas, ppm

    def _render_foam_board_canvas(self, ppm: float) -> np.ndarray:
        """Render the classroom pink or white foam-board tracks with black lines."""
        is_pink = self.name == "pink_board"
        k = self.board_scale  # All markings below are written for the 1:1 layout
        canvas = np.empty((self.canvas_h, self.canvas_w, 3), dtype=np.uint8)

        # 1. Tiled classroom floor background (60 cm tiles)
        tile_px = max(32, int(round(0.60 * ppm)))
        if is_pink:
            canvas[:] = PINK_FLOOR_TILE_BGR
            for gx in range(0, self.canvas_w, tile_px):
                cv2.line(canvas, (gx, 0), (gx, self.canvas_h), PINK_FLOOR_GROUT_BGR, 2)
            for gy in range(0, self.canvas_h, tile_px):
                cv2.line(canvas, (0, gy), (self.canvas_w, gy), PINK_FLOOR_GROUT_BGR, 2)
        else:
            # Alternating dark charcoal & medium grey floor tiles matching white_board_real.jpg
            for row, gy in enumerate(range(0, self.canvas_h, tile_px)):
                y1 = min(self.canvas_h, gy + tile_px)
                for col, gx in enumerate(range(0, self.canvas_w, tile_px)):
                    x1 = min(self.canvas_w, gx + tile_px)
                    tile_col = WHITE_FLOOR_DARK_BGR if ((row + col) % 2 == 0) else WHITE_FLOOR_LIGHT_BGR
                    canvas[gy:y1, gx:x1] = tile_col
            for gx in range(0, self.canvas_w, tile_px):
                cv2.line(canvas, (gx, 0), (gx, self.canvas_h), (105, 103, 100), 2)
            for gy in range(0, self.canvas_h, tile_px):
                cv2.line(canvas, (0, gy), (self.canvas_w, gy), (105, 103, 100), 2)

        # 2. Rectangular foam board with subtle edge shadow & realistic matte foam grain
        pad_x = self.road_half_width_m + 0.11 * k
        pad_y = self.road_half_width_m + 0.11 * k
        bx0, by0 = self.world_to_canvas(
            float(self.points[:, 0].min()) - pad_x,
            float(self.points[:, 1].min()) - pad_y,
        )
        bx1, by1 = self.world_to_canvas(
            float(self.points[:, 0].max()) + pad_x + 0.04 * k,
            float(self.points[:, 1].max()) + pad_y,
        )
        ix0, iy0 = max(0, int(round(bx0))), max(0, int(round(by0)))
        ix1, iy1 = min(self.canvas_w - 1, int(round(bx1))), min(self.canvas_h - 1, int(round(by1)))

        # Subtle board drop shadow
        cv2.rectangle(canvas, (ix0 + 5, iy0 + 5), (ix1 + 5, iy1 + 5), (120, 120, 124), -1)
        board_bgr = PINK_BOARD_BGR if is_pink else WHITE_BOARD_BGR
        cv2.rectangle(canvas, (ix0, iy0), (ix1, iy1), board_bgr, -1)

        rng = np.random.default_rng(self.seed + (31 if is_pink else 47))
        grain = rng.integers(-4, 5, size=(max(1, iy1 - iy0), max(1, ix1 - ix0), 1), dtype=np.int16)
        board_roi = canvas[iy0:iy1, ix0:ix1]
        canvas[iy0:iy1, ix0:ix1] = np.clip(board_roi.astype(np.int16) + grain, 0, 255).astype(np.uint8)

        # 3. Solid black inner & outer lane border lines
        border_thick = max(2, int(round(0.011 * k * ppm)))
        for sign in (-1.0, 1.0):
            edge_world = self.points + sign * self.road_half_width_m * self.normals
            edge_px = self.world_points_to_canvas(edge_world).reshape((-1, 1, 2))
            cv2.polylines(canvas, [edge_px], True, MARKER_BLACK_BGR, border_thick, cv2.LINE_AA)

        # 4. Black dashed center line (medium dashes on pink board, shorter dashes on white #1)
        center_px = self.world_points_to_canvas(self.points).reshape((-1, 1, 2))
        dash_len = k * (0.068 if is_pink else 0.038)
        gap_len = k * (0.044 if is_pink else 0.048)
        cycle = dash_len + gap_len
        dash_thick = max(2, int(round((0.012 if is_pink else 0.013) * k * ppm)))
        s_pos = 0.0
        while s_pos < self.length - 0.015 * k:
            s_end = min(self.length, s_pos + dash_len)
            i0 = int(np.searchsorted(self.s, s_pos))
            i1 = int(np.searchsorted(self.s, s_end))
            if i1 > i0 + 1:
                cv2.polylines(canvas, [center_px[i0:i1]], False, MARKER_BLACK_BGR, dash_thick, cv2.LINE_AA)
            s_pos += cycle

        # 5. Authentic board landmarks outside the lane & subtle start line at s=0
        if is_pink:
            # Red circular arrow icon in the right C-bay (matches pink_board_real.jpg)
            ax, ay = self.world_to_canvas(1.74 * k, 1.66 * k)
            icx, icy = int(round(ax)), int(round(ay))
            rad = int(round(0.11 * k * ppm))
            cv2.line(canvas, (icx + rad, icy), (icx + int(round(0.27 * k * ppm)), icy), (48, 44, 52), max(4, int(0.024 * k * ppm)), cv2.LINE_AA)
            cv2.circle(canvas, (icx, icy), rad, (58, 54, 195), -1, cv2.LINE_AA)
            cv2.circle(canvas, (icx, icy), rad, MARKER_BLACK_BGR, max(2, int(0.010 * k * ppm)), cv2.LINE_AA)
            cv2.circle(canvas, (icx, icy), int(rad * 0.68), (225, 222, 232), -1, cv2.LINE_AA)
            arrow_pts = np.array(
                [
                    [icx - int(rad * 0.40), icy],
                    [icx + int(rad * 0.10), icy - int(rad * 0.36)],
                    [icx + int(rad * 0.10), icy - int(rad * 0.14)],
                    [icx + int(rad * 0.42), icy - int(rad * 0.14)],
                    [icx + int(rad * 0.42), icy + int(rad * 0.14)],
                    [icx + int(rad * 0.10), icy + int(rad * 0.14)],
                    [icx + int(rad * 0.10), icy + int(rad * 0.36)],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(canvas, [arrow_pts], MARKER_BLACK_BGR, cv2.LINE_AA)
        else:
            # Pale-blue dashed start/finish mark on the left straight & "#1" label on the right
            c0 = self.points[0]
            n0 = self.normals[0]
            p_l = tuple(int(round(v)) for v in self.world_to_canvas(*(c0 - self.road_half_width_m * n0)))
            p_r = tuple(int(round(v)) for v in self.world_to_canvas(*(c0 + self.road_half_width_m * n0)))
            cv2.line(canvas, p_l, p_r, START_BLUE_BGR, max(2, int(0.008 * k * ppm)), cv2.LINE_AA)

            tx, ty = self.world_to_canvas(1.66 * k, 1.38 * k)
            cv2.putText(
                canvas,
                "#1",
                (int(round(tx)), int(round(ty))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.0095 * k * ppm,
                MARKER_BLACK_BGR,
                max(3, int(round(0.016 * k * ppm))),
                cv2.LINE_AA,
            )

        return canvas

    def _draw_course_mat_scenery(self, canvas: np.ndarray, ppm: float) -> None:
        """Paint the physical course mat landmarks beneath the road (sand, river, tires, parking)."""
        def rect(x0: float, y0: float, x1: float, y1: float, color: Tuple[int, int, int]) -> None:
            p0 = tuple(int(round(v)) for v in self.world_to_canvas(x0, y0))
            p1 = tuple(int(round(v)) for v in self.world_to_canvas(x1, y1))
            cv2.rectangle(canvas, p0, p1, color, -1)

        # Sand infield strip between left main straight (x=0) and inner left hairpins (x=0.84)
        rect(0.16, 0.18, 0.85, 3.62, SAND_BGR)
        # Upper-right green grass + tire barrier island (between row 0 and row 1/2)
        rect(1.05, 0.94, 2.30, 1.34, GRASS_BGR)
        # Middle orange sand island with 4 black tires (between row 2 and row 3)
        rect(0.84, 1.70, 2.18, 2.10, SAND_BGR)
        for tx in (1.28, 1.50, 1.72, 1.94):
            cx, cy = self.world_to_canvas(tx, 1.90)
            cv2.circle(canvas, (int(cx), int(cy)), int(0.08 * ppm), TIRE_BGR, int(0.032 * ppm), cv2.LINE_AA)
        for tx in (1.22, 1.44, 1.66, 1.88):
            cx, cy = self.world_to_canvas(tx, 1.14)
            cv2.circle(canvas, (int(cx), int(cy)), int(0.075 * ppm), TIRE_BGR, int(0.03 * ppm), cv2.LINE_AA)

        # Blue river along the right side beside the middle hairpin
        rect(2.55, 1.15, 2.94, 2.68, RIVER_BGR)

        # Grey parking lot with yellow diagonal bays (between row 4 and row 5)
        rect(0.86, 3.22, 2.38, 3.62, PARKING_BGR)
        for bx in np.linspace(1.12, 2.20, 6):
            p0 = tuple(int(round(v)) for v in self.world_to_canvas(float(bx), 3.26))
            p1 = tuple(int(round(v)) for v in self.world_to_canvas(float(bx - 0.10), 3.56))
            cv2.line(canvas, p0, p1, PARKING_LINE_BGR, max(2, int(0.012 * ppm)), cv2.LINE_AA)

        # Green bushes along the bottom edge and inner sand margins
        rect(0.45, 3.96, 2.25, 4.18, GRASS_BGR)
        for gx, gy in [(0.42, 0.55), (0.42, 1.88), (0.42, 3.30), (2.74, 1.10), (2.74, 2.65)]:
            cx, cy = self.world_to_canvas(gx, gy)
            cv2.circle(canvas, (int(cx), int(cy)), int(0.11 * ppm), GRASS_BGR, -1, cv2.LINE_AA)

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

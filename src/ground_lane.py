"""Bird's-eye lane tracker for small boards with black dashes and solid borders.

The camera image is warped onto the floor plane, so every marking is measured in
centimetres. Dashes are recognised by their real size, linked into a path that
starts at the car, and may never cross a solid border line. Steering then follows
an arc to a point on that path (pure pursuit).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

CM_PER_PX = 0.125
X_HALF_CM = 15.0
Z_FAR_CM = 28.0
MAX_DASH_LEN_CM = 7.5
MAX_DASH_WIDTH_CM = 2.0
MIN_DASH_LEN_CM = 0.7
MAX_LINK_CM = 9.0
HALF_LANE_CM = 5.5
MAX_BORDER_THICKNESS_CM = 1.6  # Border strokes are ~0.7 cm; chair legs and shadows are wider.
MAX_BOARD_TEXTURE = 0.05  # Bare board stays below ~0.03, the carpet starts at ~0.08.
# Board colour (Lab a/b) learned while the lane is tracked well: marks on another colour, such as
# floor tiles beside the board, are not lane marks. Pink board vs grey tiles differ by ~30.
BOARD_COLOUR_TOL = 14.0
BOARD_COLOUR_RATE = 0.05
BOARD_COLOUR_WINDOW_CM = 3.0
BOARD_LIGHTNESS_WEIGHT = 0.5  # White-line mat only (see _markings).
WHITE_MIN_CONTRAST = 0.38
CURB_RED_A = 150.0  # Lab a above this is curb red (road ~127, pink board ~160 is black-line mode).
MIN_ROAD_SHARE = 0.3  # White-line mat: share of road-coloured surface around a dash.


@dataclass
class GroundPath:
    """Lane centre ahead of the car: x = right (cm), z = forward (cm)."""

    points: List[Tuple[float, float]] = field(default_factory=list)
    target: Tuple[float, float] = (0.0, 10.0)
    curvature: float = 0.0  # 1/cm, positive = right
    dashes: int = 0
    from_border: bool = False


@dataclass
class _Dash:
    x: float
    z: float
    dx: float
    dz: float
    length: float


def _outside_shift(path: np.ndarray, wide_cm: float, scale: float = 1.0) -> np.ndarray:
    """Aim to the outside of the lane before a sharp corner, so a car that cannot turn as
    tight as the centre line still fits: wide entry, then full lock from the outside edge.

    The shift is whole until the corner (50 deg of turn along the path) is 10 cm away and
    fades out by 4 cm, so the car turns in on time.
    """
    if wide_cm <= 0.0 or len(path) < 6:
        return path
    d = np.diff(path, axis=0)
    s = np.concatenate(([0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))))
    turn = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
    turn = turn - turn[0]
    hit = np.flatnonzero(np.abs(turn) > math.radians(50.0))
    if not hit.size:
        return path
    ramp = float(np.clip((s[hit[0]] - 4.0 * scale) / (6.0 * scale), 0.0, 1.0))
    out = path.copy()
    out[:, 0] -= math.copysign(wide_cm * ramp, float(turn[hit[0]]))
    return out


class GroundLaneTracker:
    """Finds the dashed centre line on the floor plane, frame by frame."""

    def __init__(self) -> None:
        self._key: Optional[tuple] = None
        self._prev: Optional[np.ndarray] = None
        self._missed = 0
        self._lost = False  # Track lost after having one: be strict about a new one.
        self._on_dashes = True  # False once the dashes were missed: check the surface to return.
        self._half_lane = HALF_LANE_CM
        # Size of the markings relative to the foam boards: 1 there, cfg.mat_scale on the
        # white-line race mat, whose lane and dashes are about twice as large.
        self._s = 1.0
        self._bright = False  # White lines on a dark road instead of black lines on a bright board.
        self._board_ab: Optional[np.ndarray] = None
        self._ab: Optional[np.ndarray] = None
        self._road_share: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev = None
        self._missed = 0
        self._lost = False
        self._on_dashes = True
        self._half_lane = HALF_LANE_CM * self._s
        self._board_ab = None

    # --- geometry -----------------------------------------------------------
    def _setup(self, w: int, h: int, cfg) -> None:
        key = (w, h, cfg.cam_hfov_deg, cfg.cam_height_cm, cfg.cam_horizon_ratio)
        if key == self._key:
            return
        self._key = key
        self.f = (w / 2.0) / math.tan(math.radians(cfg.cam_hfov_deg / 2.0))
        self.cx, self.hy, self.H = w / 2.0, cfg.cam_horizon_ratio * h, cfg.cam_height_cm
        self.z_near = self.f * self.H / max(5.0, h - 2 - self.hy)
        xs = np.arange(-X_HALF_CM, X_HALF_CM, CM_PER_PX)
        zs = np.arange(Z_FAR_CM, self.z_near, -CM_PER_PX)
        gx, gz = np.meshgrid(xs, zs)
        self.map_x = (self.cx + self.f * gx / gz).astype(np.float32)
        self.map_y = (self.hy + self.f * self.H / gz).astype(np.float32)
        self.valid = ((self.map_x >= 1) & (self.map_x <= w - 2)).astype(np.uint8)
        # Black-Hat reacts to the edge of the visible wedge, so ignore a thin rim.
        self.inner = cv2.erode(self.valid, np.ones((5, 5), np.uint8), borderValue=1)

    def to_image(self, x: float, z: float) -> Tuple[int, int]:
        z = max(z, self.z_near)
        return int(round(self.cx + self.f * x / z)), int(round(self.hy + self.f * self.H / z))

    def _cell(self, x: float, z: float) -> Tuple[int, int]:
        return int((x + X_HALF_CM) / CM_PER_PX), int((Z_FAR_CM - z) / CM_PER_PX)

    # --- markings -----------------------------------------------------------
    def _markings(self, frame: np.ndarray, cfg) -> Tuple[List[_Dash], np.ndarray]:
        bev = cv2.remap(frame, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Black lines: dark in every channel. White lines: bright in every channel, so the
        # smallest channel inverted, which leaves out yellow stripes and red curbs.
        v = 255 - bev.min(axis=2) if self._bright else bev.max(axis=2)
        v = cv2.GaussianBlur(v, (3, 3), 0)
        k = int(round(2.4 * self._s / CM_PER_PX)) | 1
        hat = cv2.max(
            cv2.morphologyEx(v, cv2.MORPH_BLACKHAT, np.ones((1, k), np.uint8)),
            cv2.morphologyEx(v, cv2.MORPH_BLACKHAT, np.ones((k, 1), np.uint8)),
        )
        # Contrast relative to the local board brightness works in dim and bright rooms.
        board = np.maximum(v.astype(np.float32) + hat, 40.0)
        # Surface colour around each point, from the unmarked pixels only, so dashes and solid
        # lines do not pull it towards grey.
        lab = cv2.cvtColor(bev, cv2.COLOR_BGR2LAB).astype(np.float32)
        # A grey road and a grey floor differ only in lightness, so it counts on the mat.
        lab[:, :, 0] *= BOARD_LIGHTNESS_WEIGHT if self._bright else 0.0
        ab = lab
        plain = (hat <= 0.15 * board).astype(np.float32)
        kc = int(round(BOARD_COLOUR_WINDOW_CM / CM_PER_PX)) | 1
        weight = cv2.blur(plain, (kc, kc))[:, :, None]
        self._ab = cv2.blur(ab * plain[:, :, None], (kc, kc)) / np.maximum(weight, 1e-3)
        self._road_share = None
        if self._bright and self._board_ab is not None:
            # The mat's yellow stripes and curbs sit right beside the dashes and would shift an
            # average colour, so count the share of road-coloured surface around each point.
            road = plain * (np.linalg.norm(ab - self._board_ab, axis=2) <= BOARD_COLOUR_TOL)
            self._road_share = cv2.blur(road, (kc, kc)) / np.maximum(weight[:, :, 0], 1e-3)
        # White paint on the mat stands out far more than its grey chevron arrows do.
        contrast = max(WHITE_MIN_CONTRAST, cfg.ground_contrast) if self._bright else cfg.ground_contrast
        mask = ((hat > contrast * board) & (self.inner > 0)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        curb = None
        if self._bright:
            # White blocks of the red-and-white curbs touch red: they are not centre dashes.
            red = (lab[:, :, 1] > CURB_RED_A).astype(np.uint8)
            r = int(round(1.0 * self._s / CM_PER_PX)) | 1
            curb = cv2.dilate(red, np.ones((r, r), np.uint8)) > 0
        dashes: List[_Dash] = []
        border = np.zeros(n, np.uint8)
        for i in range(1, n):
            bx, by, bw, bh, area = stats[i]
            if area < 10:
                continue
            ys, xs = np.nonzero(labels[by:by + bh, bx:bx + bw] == i)
            px = (xs + bx) * CM_PER_PX - X_HALF_CM
            pz = Z_FAR_CM - (ys + by) * CM_PER_PX
            mx, mz = float(px.mean()), float(pz.mean())
            cov = np.cov(np.vstack((px, pz))) + np.eye(2) * 1e-6
            _, vec = np.linalg.eigh(cov)
            ax, az = float(vec[0, 1]), float(vec[1, 1])
            along = (px - mx) * ax + (pz - mz) * az
            across = -(px - mx) * az + (pz - mz) * ax
            length, width = float(np.ptp(along)), float(np.ptp(across))
            if length > MAX_DASH_LEN_CM * self._s:
                border[i] = 1
            elif length >= MIN_DASH_LEN_CM and width <= MAX_DASH_WIDTH_CM * self._s:
                if not self._on_board_colour(np.array([(mx, mz)])):
                    continue
                if curb is not None and curb[ys + by, xs + bx].any():
                    continue
                if az < 0:
                    ax, az = -ax, -az
                if self._bright and by + bh >= labels.shape[0] - 1 and length < 2.0 * self._dir_len:
                    # Cut off by the near edge of the view: the piece left says nothing about
                    # the dash's direction (on the mat it looked sideways and led the car off).
                    length = min(length, 0.99 * self._dir_len)
                dashes.append(_Dash(mx, mz, ax, az, length))
        # Share of dark texture per pixel, used to tell the plain board from the carpet.
        self._speckle = (hat > 0.15 * board) & (self.inner > 0)
        return dashes, border[labels]

    def _colour_at(self, pts: np.ndarray, image: Optional[np.ndarray] = None) -> np.ndarray:
        image = self._ab if image is None else image
        assert image is not None
        rows, cols = image.shape[:2]
        c = np.clip(((pts[:, 0] + X_HALF_CM) / CM_PER_PX).astype(int), 0, cols - 1)
        r = np.clip(((Z_FAR_CM - pts[:, 1]) / CM_PER_PX).astype(int), 0, rows - 1)
        return image[r, c]

    def _on_board_colour(self, pts: np.ndarray, loose: bool = False) -> bool:
        """True when most points sit on the board's colour (always true before it is learned).

        ``loose``: half a lane in from the board's edge, where the window also sees floor.
        """
        if self._board_ab is None or self._ab is None or not len(pts):
            return True
        if self._road_share is not None:
            ok = self._colour_at(pts, self._road_share) >= (MIN_ROAD_SHARE / 2 if loose else MIN_ROAD_SHARE)
        else:
            tol = BOARD_COLOUR_TOL * (1.6 if loose else 1.0)
            ok = np.linalg.norm(self._colour_at(pts) - self._board_ab, axis=1) <= tol
        return float(np.mean(ok)) >= 0.6

    def _learn_board_colour(self, path: np.ndarray) -> None:
        near = path[path[:, 1] < 16.0]
        if len(near) < 4 or self._ab is None:
            return
        ab = np.median(self._colour_at(near), axis=0)
        if self._board_ab is None:
            self._board_ab = ab
        elif self._bright and np.linalg.norm(ab - self._board_ab) > BOARD_COLOUR_TOL:
            return  # Yellow stripes beside the dashes: not the road's colour, do not learn it.
        else:
            self._board_ab = self._board_ab + BOARD_COLOUR_RATE * (ab - self._board_ab)

    @property
    def _dir_len(self) -> float:
        """A dash longer than this shows which way the line runs (longer than a dash is wide)."""
        return 1.2 * self._s

    def _crosses_border(self, border: np.ndarray, a: Tuple[float, float], b: Tuple[float, float]) -> bool:
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.1))
        hits = 0
        for t in np.linspace(0.0, 1.0, n):
            c, r = self._cell(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            if 0 <= r < border.shape[0] and 0 <= c < border.shape[1] and border[r, c]:
                hits += 1
                if hits >= 2:
                    return True
        return False

    # --- path ---------------------------------------------------------------
    def _chain(self, first: _Dash, dashes: List[_Dash], border: np.ndarray, heading: Tuple[float, float]) -> List[_Dash]:
        chain, cur, hd = [first], first, heading
        if first.length > self._dir_len:
            s = 1.0 if first.dx * hd[0] + first.dz * hd[1] >= 0 else -1.0
            hd = (first.dx * s, first.dz * s)
        left = [d for d in dashes if d is not first]
        while left and len(chain) < 10:
            best, best_cost, best_dir = None, 1e9, hd
            for d in left:
                lx, lz = d.x - cur.x, d.z - cur.z
                dist = math.hypot(lx, lz)
                if not 0.8 < dist <= MAX_LINK_CM * self._s:
                    continue
                ux, uz = lx / dist, lz / dist
                turn = math.degrees(math.acos(max(-1.0, min(1.0, ux * hd[0] + uz * hd[1]))))
                if turn > 25.0 + 5.0 * dist / self._s:
                    continue
                skew = 0.0
                if d.length > self._dir_len:
                    skew = math.degrees(math.acos(min(1.0, abs(ux * d.dx + uz * d.dz))))
                    if skew > 50.0:
                        continue
                cost = dist + 0.06 * turn + 0.04 * skew
                if cost < best_cost and not self._crosses_border(border, (cur.x, cur.z), (d.x, d.z)):
                    best, best_cost, best_dir = d, cost, (ux, uz)
            if best is None:
                break
            hd = best_dir
            if best.length > self._dir_len:
                s = 1.0 if best.dx * hd[0] + best.dz * hd[1] >= 0 else -1.0
                hd = (0.5 * hd[0] + 0.5 * s * best.dx, 0.5 * hd[1] + 0.5 * s * best.dz)
                m = math.hypot(*hd) or 1.0
                hd = (hd[0] / m, hd[1] / m)
            chain.append(best)
            left = [d for d in left if d is not best]
            cur = best
        return chain

    def _dist_to_prev(self, x: float, z: float) -> float:
        assert self._prev is not None
        return float(np.min(np.hypot(self._prev[:, 0] - x, self._prev[:, 1] - z)))

    def _dense_path(self, best: List[_Dash]) -> np.ndarray:
        pts = np.array([(d.x, d.z) for d in best], dtype=np.float64)
        first, last = best[0], best[-1]
        # Extend by one dash direction at the far end, so a single dash still gives a path.
        if len(best) > 1:
            ex, ez = pts[-1] - pts[-2]
            m = math.hypot(ex, ez) or 1.0
            ex, ez = ex / m, ez / m
        else:
            # One dash has no order, so keep going the way the last path went.
            ex, ez = self._travel_dir(first.x, first.z)
            if first.length > self._dir_len:
                s = 1.0 if first.dx * ex + first.dz * ez >= 0 else -1.0
                ex, ez = s * first.dx, s * first.dz
        ext = 4.0 * self._s
        pts = np.vstack((pts, (last.x + ext * ex, last.z + ext * ez)))
        dense = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            n = max(1, int(np.hypot(*(b - a)) / 0.5))
            dense.extend(a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:])
        return np.array(dense)

    def _border_points(self, border: np.ndarray) -> np.ndarray:
        rows, cols = np.nonzero(border)
        return np.column_stack((cols * CM_PER_PX - X_HALF_CM, Z_FAR_CM - rows * CM_PER_PX))

    def _border_gap(self, path: np.ndarray, border: np.ndarray) -> float:
        """Median distance from the path to the closest border (infinite without one)."""
        pts = self._border_points(border)[::3]
        if not len(pts):
            return math.inf
        return float(np.median([np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - z)) for x, z in path[::4]]))

    def _on_plain_board(self, path: np.ndarray, border: np.ndarray) -> bool:
        """True when the surface beside the dashes is smooth, unlike the carpet."""
        line = [np.array([self._cell(x, z) for x, z in path if z < 16.0], dtype=np.int32).reshape(-1, 1, 2)]
        beside = np.zeros(border.shape, np.uint8)
        cv2.polylines(beside, line, False, 1, 29)
        cv2.polylines(beside, line, False, 0, 13)
        beside[(self.inner == 0) | (cv2.dilate(border, np.ones((7, 7), np.uint8)) > 0)] = 0
        n = int(beside.sum())
        if n < 200:  # Too little visible surface to judge.
            return not self._lost
        return float(self._speckle[beside > 0].mean()) < MAX_BOARD_TEXTURE

    def _path_from_border(self, border: np.ndarray) -> Optional[np.ndarray]:
        """Walk half a lane beside a solid border, on the side and in the direction of the last path."""
        assert self._prev is not None
        half, prev = self._half_lane, self._prev
        n, labels = cv2.connectedComponents(border, connectivity=8)
        best, best_err = None, 2.5
        for i in range(1, n):
            stroke = (labels == i).astype(np.uint8)
            if 2.0 * cv2.distanceTransform(stroke, cv2.DIST_L2, 3).max() * CM_PER_PX > MAX_BORDER_THICKNESS_CM * self._s:
                continue
            pts = self._border_points(stroke)
            err = abs(self._border_gap(prev, stroke) - half)
            if err < best_err:
                best, best_err = pts, err
        if best is None:
            return None

        def beside(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            q = best[int(np.argmin(np.hypot(best[:, 0] - p[0], best[:, 1] - p[1])))]
            away = p - q
            return q + away * (half / max(0.1, float(np.hypot(*away)))), q

        heading = prev[min(6, len(prev) - 1)] - prev[0]
        cur, anchor = beside(prev[0])
        path, stuck = [cur], 0
        for _ in range(40):
            heading = heading / max(1e-6, float(np.hypot(*heading)))
            nxt, q = beside(cur + 0.5 * heading)
            step = nxt - cur
            # The nearest border point stops moving at the end of the visible border.
            stuck = stuck + 1 if float(np.hypot(*(q - anchor))) < 0.15 else 0
            if stuck > 4 or float(step @ heading) <= 0.0:
                break
            path.append(nxt)
            cur, anchor, heading = nxt, q, 0.5 * heading + 0.5 * step / float(np.hypot(*step))
        if len(path) < 8 or not self._on_board_colour(np.array(path), loose=True):
            return None
        return np.array(path)

    def _pursue(self, path: np.ndarray, cfg, dashes: int, from_border: bool = False) -> GroundPath:
        """Pure pursuit from the rear axle: arc through the path point at the lookahead distance."""
        self._prev, self._missed, self._lost, self._on_dashes = path, 0, False, not from_border
        axle = cfg.camera_to_axle_cm
        aim = _outside_shift(path, cfg.wide_entry_cm * self._s, self._s)
        r = np.hypot(aim[:, 0], aim[:, 1] + axle)
        lookahead = cfg.lookahead_cm * min(self._s, 1.5)
        beyond = np.flatnonzero(r >= lookahead + axle)
        tx, tz = aim[int(beyond[0])] if beyond.size else aim[-1]
        curvature = 2.0 * float(tx) / max(1.0, float(tx) ** 2 + (float(tz) + axle) ** 2)
        points = [(float(x), float(z)) for x, z in path]
        return GroundPath(points, (float(tx), float(tz)), curvature, dashes, from_border)

    def _travel_dir(self, x: float, z: float) -> Tuple[float, float]:
        """Driving direction of the last path beside a point (straight ahead without one)."""
        if self._prev is None:
            return 0.0, 1.0
        i = int(np.argmin(np.hypot(self._prev[:, 0] - x, self._prev[:, 1] - z)))
        a, b = self._prev[max(0, i - 3)], self._prev[min(len(self._prev) - 1, i + 3)]
        m = math.hypot(*(b - a)) or 1.0
        return float(b[0] - a[0]) / m, float(b[1] - a[1]) / m

    def process(self, frame: np.ndarray, cfg, bright: bool = False) -> Optional[GroundPath]:
        """Return the lane centre path, or ``None`` when neither dashes nor a border can be trusted.

        ``bright``: white lines on a dark road (the race mat) instead of black lines on a board.
        """
        scale = float(getattr(cfg, "mat_scale", 1.0)) if bright else 1.0
        if bright != self._bright or scale != self._s:
            self._bright, self._s = bright, scale
            self.reset()
        h, w = frame.shape[:2]
        self._setup(w, h, cfg)
        dashes, border = self._markings(frame, cfg)
        car = (0.0, self.z_near)
        tracked = self._prev is not None and self._missed <= 12

        best: Optional[List[_Dash]] = None
        best_score = -1e9
        for d in dashes:
            reach = math.hypot(d.x, d.z - self.z_near)
            if reach > 13.0 * self._s:
                continue
            blocked = self._crosses_border(border, car, (d.x, d.z))
            jump = self._dist_to_prev(d.x, d.z) if tracked else 0.0
            if tracked and jump > 3.5 + 0.4 * self._missed:
                continue
            if blocked and not (tracked and jump < 1.5):
                continue
            m = math.hypot(d.x, d.z) or 1.0
            if tracked:
                # In a corner the dashes lie across the view: only the last path tells which way is on.
                heading = self._travel_dir(d.x, d.z)
            else:
                heading = (0.4 * d.x / m, 1.0) if d.length <= self._dir_len else (d.dx, d.dz)
            chain = self._chain(d, dashes, border, heading)
            score = 2.0 * min(len(chain), 5) - 0.5 * reach - 1.2 * jump - (0.0 if tracked else 0.5 * abs(d.x))
            if tracked and len(chain) > 1:
                score -= 0.6 * np.mean([self._dist_to_prev(c.x, c.z) for c in chain[1:4]])
            if len(chain) == 1 and not tracked:
                score -= 3.0
            if score > best_score:
                best, best_score = chain, score

        path = self._dense_path(best) if best is not None else None
        gap = self._border_gap(path, border) if path is not None and len(best) >= 2 else math.inf
        if path is not None and not self._on_dashes:
            # Returning to the dashes after a miss: floor specks must not pass for a lane, so ask
            # for a chain on a plain surface with the border at the right distance.
            enough = len(best) >= (3 if self._lost else 2)
            border_ok = abs(gap - self._half_lane) <= 1.5 * self._s or (gap == math.inf and not self._lost)
            if not (enough and border_ok and self._on_plain_board(path, border)):
                path = None
        if path is None:
            path = self._path_from_border(border) if tracked else None
            if path is not None:
                return self._pursue(path, cfg, 0, from_border=True)
            self._missed += 1
            self._on_dashes = False
            if self._missed > 12 and self._prev is not None:
                self._prev, self._lost = None, True
            return None

        if len(best) >= 3 and 4.0 * self._s <= gap <= 7.0 * self._s:
            self._half_lane += 0.05 * (gap - self._half_lane)
        if len(best) >= 3 and self._on_dashes:
            self._learn_board_colour(path)
        return self._pursue(path, cfg, len(best))

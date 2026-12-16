"""Ground-plane homography FPV camera renderer matching the mini RC roof camera."""

from __future__ import annotations

import math
from typing import Tuple

import cv2
import numpy as np

from src.simulator.car_model import CarState
from src.simulator.track import SURROUND_BGR, Track


class FPVCamera:
    """Projects the 2D track canvas into a wide-angle low-roof FPV camera image."""

    def __init__(
        self,
        width: int = 640,
        height: int = 360,
        hfov_deg: float = 108.0,
        cam_height_m: float = 0.048,
        pitch_deg: float = -1.5,
        lens_distortion: float = 0.10,
        noise_sigma: float = 3.0,
        seed: int = 0,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.hfov_deg = float(hfov_deg)
        self.cam_height_m = float(cam_height_m)
        self.pitch_deg = float(pitch_deg)
        self.lens_distortion = float(lens_distortion)
        self.noise_sigma = float(noise_sigma)
        self._rng = np.random.default_rng(int(seed))

        self.u0 = self.width * 0.5
        self.v0 = self.height * 0.5
        # Compensate slightly when barrel distortion magnifies center so displayed HFOV stays accurate.
        pinhole_hfov = min(132.0, self.hfov_deg + max(0.0, self.lens_distortion) * 65.0)
        self.f = self.u0 / math.tan(math.radians(pinhole_hfov) * 0.5)
        self.pitch_rad = math.radians(self.pitch_deg)

        v_horizon = self.v0 - self.f * math.tan(self.pitch_rad)
        self.v_top = max(4, min(self.height - 20, int(math.ceil(v_horizon)) + 4))

        self._image_quad = np.array(
            [
                [0.0, float(self.v_top)],
                [float(self.width - 1), float(self.v_top)],
                [0.0, float(self.height - 1)],
                [float(self.width - 1), float(self.height - 1)],
            ],
            dtype=np.float32,
        )

        # Precompute 360-degree classroom/auditorium panorama for rows above horizon.
        self._pano_w = max(self.width * 2, int(round(2.0 * math.pi * self.f)))
        self._panorama = self._build_room_panorama(self._pano_w, self.v_top, int(seed))
        self._col_base = np.arange(self.width, dtype=np.int32)

        # Precompute fixed-point wide-angle barrel lens remap tables (3x faster than float32).
        self._map1: np.ndarray | None = None
        self._map2: np.ndarray | None = None
        if abs(self.lens_distortion) > 1e-4:
            xs = (np.arange(self.width, dtype=np.float32) - self.u0) / max(1.0, self.u0)
            ys = (np.arange(self.height, dtype=np.float32) - self.v0) / max(1.0, self.u0)
            grid_x, grid_y = np.meshgrid(xs, ys)
            r2 = grid_x * grid_x + grid_y * grid_y
            r2_max = 1.0 + (self.v0 / max(1.0, self.u0)) ** 2
            k1 = self.lens_distortion
            scale = (1.0 + k1 * r2) / (1.0 + k1 * r2_max)
            map_x = (self.u0 + grid_x * scale * self.u0).astype(np.float32)
            map_y = (self.v0 + grid_y * scale * self.u0).astype(np.float32)
            self._map1, self._map2 = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)

        # Subtle corner vignette as uint8 3-channel mask for SIMD cv2.multiply (~0.15 ms).
        vx = np.linspace(-1.0, 1.0, self.width, dtype=np.float32)
        vy = np.linspace(-1.0, 1.0, self.height, dtype=np.float32)
        vgx, vgy = np.meshgrid(vx, vy)
        vr2 = vgx * vgx + vgy * vgy
        vig_1ch = np.round(np.clip(1.0 - 0.055 * vr2, 0.88, 1.0) * 255.0).astype(np.uint8)
        self._vignette_u8 = np.repeat(vig_1ch[:, :, None], 3, axis=2)

        # Precompute split uint8 (+/-) Gaussian noise bank for SIMD saturating add/sub.
        self._noise_bank = None
        self._noise_idx = 0
        if self.noise_sigma > 0.0:
            self._noise_bank = []
            for _ in range(12):
                raw = np.round(self._rng.normal(0.0, self.noise_sigma, size=(self.height, self.width, 3)))
                pos = np.clip(raw, 0, 255).astype(np.uint8)
                neg = np.clip(-raw, 0, 255).astype(np.uint8)
                self._noise_bank.append((pos, neg))

    @staticmethod
    def _build_room_panorama(pano_w: int, pano_h: int, seed: int) -> np.ndarray:
        """Build a realistic lecture-hall/lab panorama matching real FPV recordings."""
        rng = np.random.default_rng(seed + 99)
        pano = np.zeros((pano_h, pano_w, 3), dtype=np.uint8)

        # Ceiling (top 22%) -> warm neutral auditorium wall (lower 78%)
        ceil_h = max(14, int(pano_h * 0.22))
        y_ceil = np.linspace(0.0, 1.0, ceil_h, dtype=np.float32)[:, None]
        pano[:ceil_h, :, 0] = (158 + 20 * y_ceil).astype(np.uint8)
        pano[:ceil_h, :, 1] = (166 + 20 * y_ceil).astype(np.uint8)
        pano[:ceil_h, :, 2] = (174 + 18 * y_ceil).astype(np.uint8)

        wall_h = max(1, pano_h - ceil_h)
        y_wall = np.linspace(0.0, 1.0, wall_h, dtype=np.float32)[:, None]
        pano[ceil_h:, :, 0] = (176 - 28 * y_wall).astype(np.uint8)
        pano[ceil_h:, :, 1] = (182 - 24 * y_wall).astype(np.uint8)
        pano[ceil_h:, :, 2] = (188 - 20 * y_wall).astype(np.uint8)

        # Recessed warm-white auditorium ceiling lights
        light_y = max(4, ceil_h // 2)
        for lx in range(25, pano_w - 40, max(95, pano_w // 18)):
            cv2.ellipse(pano, (lx, light_y), (14, max(3, ceil_h // 5)), 0, 0, 360, (240, 246, 250), -1, cv2.LINE_AA)

        # Acoustic wood wall slats & bright windows
        for wx in range(55, pano_w - 90, max(165, pano_w // 10)):
            if rng.random() > 0.35:
                # Warm wooden acoustic wall panel
                pw = int(rng.integers(24, 42))
                ph = int(pano_h * 0.56)
                cv2.rectangle(pano, (wx, ceil_h + 6), (wx + pw, min(pano_h, ceil_h + 6 + ph)), (95, 130, 162), -1)
                cv2.rectangle(pano, (wx, ceil_h + 6), (wx + pw, min(pano_h, ceil_h + 6 + ph)), (65, 88, 112), 1)
            else:
                ww = int(rng.integers(85, 135))
                wh = max(18, int(pano_h * 0.42))
                cv2.rectangle(pano, (wx, ceil_h + 4), (wx + ww, ceil_h + 4 + wh), (236, 240, 244), -1)
                cv2.rectangle(pano, (wx, ceil_h + 4), (wx + ww, ceil_h + 4 + wh), (125, 128, 132), 2)

        # Auditorium desks / podium panels along lower half
        desk_y = max(ceil_h + 10, int(pano_h * 0.54))
        for dx in range(0, pano_w, max(185, pano_w // 10)):
            dw = int(rng.integers(110, 170))
            dh = pano_h - desk_y
            tone = int(rng.integers(82, 122))
            cv2.rectangle(pano, (dx, desk_y), (min(pano_w, dx + dw), pano_h), (tone, tone + 28, tone + 54), -1)
            cv2.rectangle(pano, (dx, desk_y), (min(pano_w, dx + dw), desk_y + max(3, dh // 9)), (tone + 22, tone + 42, tone + 64), -1)

        # Dark chairs / backpacks / equipment silhouettes near floor edge
        for cx in range(40, pano_w - 60, max(155, pano_w // 12)):
            cw = int(rng.integers(32, 66))
            ch = int(rng.integers(max(18, int(pano_h * 0.30)), max(24, int(pano_h * 0.62))))
            cy0 = max(ceil_h + 4, pano_h - ch)
            col = (34, 36, 40) if rng.random() > 0.30 else (88, 118, 148)
            cv2.rectangle(pano, (cx, cy0), (cx + cw, pano_h), col, -1)

        return pano

    def _backproject_to_world(self, u: float, v: float, state: CarState) -> Tuple[float, float]:
        xc = (u - self.u0) / self.f
        yc = (v - self.v0) / self.f
        cos_p = math.cos(self.pitch_rad)
        sin_p = math.sin(self.pitch_rad)

        ray_fwd = cos_p - yc * sin_p
        ray_right = xc
        ray_down = max(1e-3, sin_p + yc * cos_p)

        t = self.cam_height_m / ray_down
        fwd = t * ray_fwd
        right = t * ray_right

        cos_h = math.cos(state.heading)
        sin_h = math.sin(state.heading)
        wx = state.x + fwd * cos_h - right * sin_h
        wy = state.y + fwd * sin_h + right * cos_h
        return wx, wy

    def render(self, canvas: np.ndarray, track: Track, state: CarState) -> np.ndarray:
        """Render a synthetic FPV BGR frame from the car's current pose."""
        canvas_quad = np.empty((4, 2), dtype=np.float32)
        for idx, (u, v) in enumerate(self._image_quad):
            wx, wy = self._backproject_to_world(float(u), float(v), state)
            cx, cy = track.world_to_canvas(wx, wy)
            canvas_quad[idx, 0] = cx
            canvas_quad[idx, 1] = cy

        border_col = getattr(track, "surround_bgr", SURROUND_BGR)
        homography = cv2.getPerspectiveTransform(canvas_quad, self._image_quad)
        frame = cv2.warpPerspective(
            canvas,
            homography,
            (self.width, self.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_col,
        )

        # Composite wrapped classroom panorama above the mat horizon.
        col_offset = int(round(state.heading * self.f)) % self._pano_w
        cols = (self._col_base + col_offset) % self._pano_w
        frame[: self.v_top, :, :] = self._panorama[:, cols, :]

        # Subtle wide-angle mini FPV lens barrel curvature + gentle corner vignette.
        if self._map1 is not None and self._map2 is not None:
            frame = cv2.remap(
                frame,
                self._map1,
                self._map2,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        # Subtle lens softness + SIMD corner vignette + wireless FPV sensor noise.
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        frame = cv2.multiply(frame, self._vignette_u8, scale=1.0 / 255.0)
        if self._noise_bank is not None:
            pos, neg = self._noise_bank[self._noise_idx]
            self._noise_idx = (self._noise_idx + 1) % len(self._noise_bank)
            frame = cv2.add(frame, pos)
            frame = cv2.subtract(frame, neg)
        return frame

"""Ground-plane homography FPV camera renderer with classroom horizon backdrop."""

from __future__ import annotations

import math

import cv2
import numpy as np

from src.simulator.car_model import CarState
from src.simulator.track import SURROUND_BGR, Track


class FPVCamera:
    """Projects the 2D track canvas into a low-angle FPV camera image."""

    def __init__(
        self,
        width: int = 640,
        height: int = 360,
        hfov_deg: float = 90.0,
        cam_height_m: float = 0.065,
        pitch_deg: float = 4.0,
        noise_sigma: float = 3.0,
        seed: int = 0,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.hfov_deg = float(hfov_deg)
        self.cam_height_m = float(cam_height_m)
        self.pitch_deg = float(pitch_deg)
        self.noise_sigma = float(noise_sigma)
        self._rng = np.random.default_rng(int(seed))

        self.u0 = self.width * 0.5
        self.v0 = self.height * 0.5
        self.f = self.u0 / math.tan(math.radians(self.hfov_deg) * 0.5)
        self.pitch_rad = math.radians(self.pitch_deg)

        v_horizon = self.v0 - self.f * math.tan(self.pitch_rad)
        self.v_top = max(4, min(self.height - 20, int(math.ceil(v_horizon)) + 8))

        self._image_quad = np.array(
            [
                [0.0, float(self.v_top)],
                [float(self.width - 1), float(self.v_top)],
                [0.0, float(self.height - 1)],
                [float(self.width - 1), float(self.height - 1)],
            ],
            dtype=np.float32,
        )

        # Precompute 360-degree classroom/lab panorama for rows above horizon.
        self._pano_w = max(self.width * 2, int(round(2.0 * math.pi * self.f)))
        self._panorama = self._build_room_panorama(self._pano_w, self.v_top, int(seed))
        self._col_base = np.arange(self.width, dtype=np.int32)

        # Precompute a small bank of seeded Gaussian noise frames for fast CPU rendering.
        self._noise_bank = None
        self._noise_idx = 0
        if self.noise_sigma > 0.0:
            self._noise_bank = [
                np.round(self._rng.normal(0.0, self.noise_sigma, size=(self.height, self.width, 3))).astype(np.int16)
                for _ in range(12)
            ]

    @staticmethod
    def _build_room_panorama(pano_w: int, pano_h: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed + 99)
        pano = np.zeros((pano_h, pano_w, 3), dtype=np.uint8)

        # Wall vertical gradient (light neutral grey/cream ceiling -> warmer lower wall)
        y_frac = np.linspace(0.0, 1.0, pano_h, dtype=np.float32)[:, None]
        wall_b = (178 - 35 * y_frac).astype(np.uint8)
        wall_g = (182 - 30 * y_frac).astype(np.uint8)
        wall_r = (186 - 25 * y_frac).astype(np.uint8)
        pano[:, :, 0] = wall_b
        pano[:, :, 1] = wall_g
        pano[:, :, 2] = wall_r

        # Bright windows along upper wall
        for wx in range(60, pano_w - 140, max(280, pano_w // 6)):
            ww = int(rng.integers(90, 150))
            wh = max(20, int(pano_h * 0.52))
            cv2.rectangle(pano, (wx, 10), (wx + ww, 10 + wh), (242, 245, 248), -1)
            cv2.rectangle(pano, (wx, 10), (wx + ww, 10 + wh), (130, 130, 130), 2)

        # Lab desks / cabinets along lower half of panorama
        desk_y = max(12, int(pano_h * 0.56))
        for dx in range(0, pano_w, max(190, pano_w // 10)):
            dw = int(rng.integers(110, 175))
            dh = pano_h - desk_y
            tone = int(rng.integers(75, 115))
            cv2.rectangle(pano, (dx, desk_y), (min(pano_w, dx + dw), pano_h), (tone, tone + 28, tone + 52), -1)
            cv2.rectangle(pano, (dx, desk_y), (min(pano_w, dx + dw), desk_y + max(3, dh // 8)), (tone + 20, tone + 40, tone + 62), -1)

        # Dark office chair silhouettes / cardboard boxes
        for cx in range(45, pano_w - 60, max(160, pano_w // 12)):
            cw = int(rng.integers(36, 70))
            ch = int(rng.integers(max(20, int(pano_h * 0.35)), max(25, int(pano_h * 0.68))))
            cy0 = max(6, pano_h - ch)
            col = (38, 40, 44) if rng.random() > 0.35 else (92, 124, 154)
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

        homography = cv2.getPerspectiveTransform(canvas_quad, self._image_quad)
        frame = cv2.warpPerspective(
            canvas,
            homography,
            (self.width, self.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=SURROUND_BGR,
        )

        # Composite wrapped classroom panorama above the mat horizon.
        col_offset = int(round(state.heading * self.f)) % self._pano_w
        cols = (self._col_base + col_offset) % self._pano_w
        frame[: self.v_top, :, :] = self._panorama[:, cols, :]

        # Subtle lens softness + wireless FPV sensor noise.
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        if self._noise_bank is not None:
            noise = self._noise_bank[self._noise_idx]
            self._noise_idx = (self._noise_idx + 1) % len(self._noise_bank)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return frame

"""Shared synthetic frame builders for unit tests."""

from __future__ import annotations

import cv2
import numpy as np


def make_line_frame(
    offset_px: int = 0,
    w: int = 640,
    h: int = 360,
    draw_line: bool = True,
    curb_right: bool = False,
    top_clutter: bool = False,
    yellow_strip: bool = False,
) -> np.ndarray:
    """Create a synthetic dark-asphalt FPV frame with configurable road features."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = int(round(h * 0.50))

    # Sky/lab background above horizon
    if top_clutter:
        img[:horizon, :] = (230, 230, 230)
        cv2.rectangle(img, (20, 15), (w - 20, horizon - 10), (252, 252, 252), -1)
    else:
        img[:horizon, :] = (145, 150, 155)

    # Dark asphalt road below horizon
    img[horizon:, :] = (82, 66, 52)

    if yellow_strip:
        yy = horizon + int((h - horizon) * 0.40)
        for kx in range(w // 6, (5 * w) // 6, 48):
            cv2.rectangle(img, (kx - 14, yy - 6), (kx + 14, yy + 6), (25, 225, 240), -1)

    if curb_right:
        seg_h = 18
        for idx, y0 in enumerate(range(horizon + 4, h, seg_h)):
            y1 = min(h - 1, y0 + seg_h)
            col = (35, 35, 225) if (idx % 2 == 0) else (245, 245, 245)
            x0 = int(w * 0.68 + 0.18 * w * ((y0 - horizon) / max(1, h - horizon)))
            x1 = int(w * 0.68 + 0.18 * w * ((y1 - horizon) / max(1, h - horizon)))
            cv2.line(img, (min(w - 6, x0), y0), (min(w - 6, x1), y1), col, 12, cv2.LINE_AA)

    if draw_line:
        cx = int(w // 2 + offset_px)
        cx = max(12, min(w - 13, cx))
        dash_w = max(5, int(round(w * 0.015)))
        for y0 in range(horizon + 10, h, 36):
            y1 = min(h - 2, y0 + 22)
            cv2.line(img, (cx, y0), (cx, y1), (245, 245, 245), dash_w, cv2.LINE_AA)

    return img

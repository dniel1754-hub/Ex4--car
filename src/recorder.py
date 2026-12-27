"""Synchronized race recorder for FPV videos and telemetry commands.

Covers SRS requirement FR-14 — for every recorded race/test run, automatically
saves three frame-synchronized artifacts at the original video FPS:
  1. ``original.mp4`` — Raw unmodified FPV video.
  2. ``overlay.mp4``  — Processed video with yellow lane center + Wheel/Speed HUD.
  3. ``commands.csv`` — Exact columns: ``time,frame,wheel,speed``.
"""

from __future__ import annotations

import csv
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

CSV_HEADER = ("time", "frame", "wheel", "speed")
DEFAULT_CODECS: Tuple[str, ...] = ("mp4v", "avc1", "XVID")


@dataclass
class RecordingSummary:
    """Metadata returned once a recording session is finalized."""

    output_dir: Path
    original_path: Path
    overlay_path: Path
    csv_path: Path
    fps: float
    frame_size: Tuple[int, int]  # (width, height)
    frame_count: int
    duration_sec: float
    codec: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "original_path": str(self.original_path),
            "overlay_path": str(self.overlay_path),
            "csv_path": str(self.csv_path),
            "fps": self.fps,
            "width": self.frame_size[0],
            "height": self.frame_size[1],
            "frame_count": self.frame_count,
            "duration_sec": self.duration_sec,
            "codec": self.codec,
        }


def make_session_dir(base_dir: str | Path = "recordings", prefix: str = "race") -> Path:
    """Create a unique timestamped directory inside ``base_dir``."""
    safe_prefix = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in prefix).strip("_")
    safe_prefix = safe_prefix or "race"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(base_dir)
    candidate = root / f"{safe_prefix}_{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = root / f"{safe_prefix}_{stamp}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


class RaceRecorder:
    """Thread-safe synchronized writer for original.mp4, overlay.mp4 & commands.csv."""

    def __init__(
        self,
        output_dir: str | Path,
        fps: float,
        frame_size: Tuple[int, int],
        codecs: Sequence[str] = DEFAULT_CODECS,
        flush_every: int = 30,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"FPS must be positive, got {fps}.")
        width, height = int(frame_size[0]), int(frame_size[1])
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid frame_size: {frame_size}.")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.frame_size = (width, height)
        self._flush_every = max(1, int(flush_every))

        self.original_path = self.output_dir / "original.mp4"
        self.overlay_path = self.output_dir / "overlay.mp4"
        self.csv_path = self.output_dir / "commands.csv"

        self._lock = threading.Lock()
        self._frame_count: int = 0
        self._is_open: bool = False
        self._codec: str = ""

        self._orig_writer: Optional[cv2.VideoWriter] = None
        self._over_writer: Optional[cv2.VideoWriter] = None
        self._csv_file: Optional[IO[str]] = None
        self._csv_writer: Optional[Any] = None

        self._open_writers(codecs)

    def _open_writers(self, codecs: Sequence[str]) -> None:
        w, h = self.frame_size
        for codec in codecs:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            orig = cv2.VideoWriter(str(self.original_path), fourcc, self.fps, (w, h))
            over = cv2.VideoWriter(str(self.overlay_path), fourcc, self.fps, (w, h))
            if orig.isOpened() and over.isOpened():
                self._orig_writer = orig
                self._over_writer = over
                self._codec = codec
                break
            orig.release()
            over.release()

        if self._orig_writer is None or self._over_writer is None:
            raise RuntimeError(
                f"Failed to open OpenCV VideoWriter in '{self.output_dir}' "
                f"with codecs {list(codecs)}."
            )

        self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(CSV_HEADER)
        self._csv_file.flush()
        self._is_open = True

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def frame_count(self) -> int:
        with self._lock:
            return self._frame_count

    def write_frame(
        self,
        original_frame: np.ndarray,
        overlay_frame: np.ndarray,
        wheel: float,
        speed: float,
        timestamp_sec: Optional[float] = None,
    ) -> int:
        """Write one synchronized triplet (raw frame, overlay frame, CSV row).

        Args:
            original_frame: Unmodified BGR image.
            overlay_frame: BGR image with yellow lane line and HUD overlay.
            wheel: Steering percentage in ``[0, 100]``.
            speed: Forward speed percentage in ``[0, 100]``.
            timestamp_sec: Optional explicit timestamp in seconds. Defaults to
                ``frame_index / fps`` to match the exact output video timeline.

        Returns:
            The 0-based frame index written.
        """
        with self._lock:
            if not self._is_open:
                raise RuntimeError("Cannot write to a closed RaceRecorder.")
            assert self._orig_writer is not None
            assert self._over_writer is not None
            assert self._csv_writer is not None
            assert self._csv_file is not None

            orig = self._ensure_bgr_and_size(original_frame)
            over = self._ensure_bgr_and_size(overlay_frame)

            idx = self._frame_count
            ts = (idx / self.fps) if timestamp_sec is None else max(0.0, float(timestamp_sec))
            wheel_clamped = max(0.0, min(100.0, float(wheel)))
            speed_clamped = max(-100.0, min(100.0, float(speed)))  # Below 0: 3-point-turn reverse.

            self._orig_writer.write(orig)
            self._over_writer.write(over)
            self._csv_writer.writerow(
                [f"{ts:.4f}", idx, f"{wheel_clamped:.2f}", f"{speed_clamped:.2f}"]
            )

            self._frame_count += 1
            if self._frame_count % self._flush_every == 0:
                self._csv_file.flush()
            return idx

    def _ensure_bgr_and_size(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            raise ValueError("Cannot record an empty frame.")
        out = frame
        if out.ndim == 2:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        elif out.shape[2] == 4:
            out = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)
        w, h = self.frame_size
        if out.shape[1] != w or out.shape[0] != h:
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)
        return out

    def close(self) -> RecordingSummary:
        """Flush and release video writers and CSV file (safe to call repeatedly)."""
        with self._lock:
            if self._orig_writer is not None:
                self._orig_writer.release()
                self._orig_writer = None
            if self._over_writer is not None:
                self._over_writer.release()
                self._over_writer = None
            if self._csv_file is not None:
                self._csv_file.flush()
                self._csv_file.close()
                self._csv_file = None
                self._csv_writer = None
            self._is_open = False
            return RecordingSummary(
                output_dir=self.output_dir,
                original_path=self.original_path,
                overlay_path=self.overlay_path,
                csv_path=self.csv_path,
                fps=self.fps,
                frame_size=self.frame_size,
                frame_count=self._frame_count,
                duration_sec=self._frame_count / self.fps,
                codec=self._codec,
            )

    def stop(self) -> RecordingSummary:
        """Alias for ``close()``."""
        return self.close()

    def __enter__(self) -> "RaceRecorder":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

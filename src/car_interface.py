"""Pluggable input/control interfaces for Video Files, FPV Simulator, and Real RC Car.

Covers SRS requirements FR-01 (interchangeable video/control sources) and FR-11
(unified perception & control loop across simulator and real car), plus the
UDP + RTSP protocol from the course starter repository (`beginner_car_control.py`).
"""

from __future__ import annotations

import socket
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from src.simulator import FPVSimulator, SimConfig

# Fixed 16-byte UDP command template from the course mini FPV RC car protocol.
BASE_PACKET = bytearray.fromhex(
    "ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99"
)
STEERING_BYTE_OFFSET = 9
THROTTLE_BYTE_OFFSET = 10
CHECKSUM_BYTE_OFFSET = 14
CHECKSUM_INPUT_OFFSETS = (9, 10, 11)
CENTER_BYTE = 0x80


@dataclass
class RealCarConfig:
    """Network and actuator calibration for the physical WiFi FPV RC car."""

    car_ip: str = "172.16.11.1"
    control_port: int = 23458
    rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1"
    steer_min: int = 0x40
    steer_max: int = 0xC0
    throttle_stop: int = 0x80
    throttle_max_forward: int = 0xA0
    invert_steering: bool = False
    invert_throttle: bool = False
    heartbeat_hz: float = 20.0
    command_timeout_s: float = 0.50
    frame_size: Tuple[int, int] = (640, 360)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable snapshot of car hardware calibration."""
        data = asdict(self)
        data["frame_size"] = list(self.frame_size)
        return data

    def update(self, **kwargs: Any) -> Dict[str, Any]:
        """Update hardware connection/calibration fields with safe clamping."""
        if "car_ip" in kwargs and kwargs["car_ip"]:
            self.car_ip = str(kwargs["car_ip"]).strip()
        if "control_port" in kwargs and kwargs["control_port"] is not None:
            self.control_port = max(1, min(65535, int(kwargs["control_port"])))
        if "rtsp_url" in kwargs and kwargs["rtsp_url"]:
            self.rtsp_url = str(kwargs["rtsp_url"]).strip()
        if "steer_min" in kwargs and kwargs["steer_min"] is not None:
            self.steer_min = _clamp_byte(int(kwargs["steer_min"]), 0x10, 0x7F)
        if "steer_max" in kwargs and kwargs["steer_max"] is not None:
            self.steer_max = _clamp_byte(int(kwargs["steer_max"]), 0x81, 0xF0)
        if "throttle_stop" in kwargs and kwargs["throttle_stop"] is not None:
            self.throttle_stop = _clamp_byte(int(kwargs["throttle_stop"]), 0x40, 0xC0)
        if "throttle_max_forward" in kwargs and kwargs["throttle_max_forward"] is not None:
            self.throttle_max_forward = _clamp_byte(int(kwargs["throttle_max_forward"]), 0x80, 0xFF)
        if "invert_steering" in kwargs and kwargs["invert_steering"] is not None:
            self.invert_steering = bool(kwargs["invert_steering"])
        if "invert_throttle" in kwargs and kwargs["invert_throttle"] is not None:
            self.invert_throttle = bool(kwargs["invert_throttle"])
        return self.to_dict()


def _clamp_byte(val: int, low: int = 0, high: int = 255) -> int:
    return max(low, min(high, int(val)))


def build_packet(steering_byte: int, throttle_byte: int) -> bytearray:
    """Build a 16-byte UDP drive packet with XOR checksum at byte 14."""
    s_b = _clamp_byte(steering_byte)
    t_b = _clamp_byte(throttle_byte)
    packet = BASE_PACKET[:]
    packet[STEERING_BYTE_OFFSET] = s_b
    packet[THROTTLE_BYTE_OFFSET] = t_b

    checksum = 0
    for offset in CHECKSUM_INPUT_OFFSETS:
        checksum ^= packet[offset]
    packet[CHECKSUM_BYTE_OFFSET] = checksum
    return packet


def wheel_to_steering_byte(wheel: float, cfg: RealCarConfig) -> int:
    """Map normalized ``Wheel [0..100]`` (50 = straight) to car byte."""
    w = max(0.0, min(100.0, float(wheel)))
    delta = (w - 50.0) / 50.0  # [-1.0, +1.0]
    if cfg.invert_steering:
        delta = -delta
    if delta >= 0.0:
        span = max(0, cfg.steer_max - CENTER_BYTE)
    else:
        span = max(0, CENTER_BYTE - cfg.steer_min)
    raw = int(round(CENTER_BYTE + delta * span))
    return _clamp_byte(raw, min(cfg.steer_min, cfg.steer_max), max(cfg.steer_min, cfg.steer_max))


def speed_to_throttle_byte(speed: float, cfg: RealCarConfig) -> int:
    """Map forward-only ``Speed [0..100]`` to car throttle byte (no reverse)."""
    s = max(0.0, min(100.0, float(speed))) / 100.0
    span = max(0, cfg.throttle_max_forward - cfg.throttle_stop)
    offset = int(round(s * span))
    raw = (cfg.throttle_stop - offset) if cfg.invert_throttle else (cfg.throttle_stop + offset)
    return _clamp_byte(raw, 0, 255)


class FrameSource(ABC):
    """Abstract video + command interface shared by video, sim, and real car."""

    name: str = "source"
    fps: float = 30.0
    is_live: bool = False

    @abstractmethod
    def open(self) -> None:
        """Initialize the underlying stream or hardware connection."""

    @abstractmethod
    def read(self) -> Optional[Tuple[np.ndarray, float]]:
        """Return ``(bgr_frame, monotonic_timestamp)`` or ``None`` if unavailable."""

    @abstractmethod
    def send_command(self, wheel: float, speed: float) -> None:
        """Apply or transmit steering ``Wheel%`` and forward ``Speed%``."""

    @abstractmethod
    def close(self) -> None:
        """Safely stop actuation and release resources."""

    def telemetry(self) -> Dict[str, Any]:
        """Optional source-specific telemetry (e.g. simulator laps & CTE)."""
        return {}


class VideoFileSource(FrameSource):
    """Replays a recorded FPV video file in a loop (or single pass)."""

    def __init__(self, path: str | Path, loop: bool = True) -> None:
        self.path = Path(path)
        self.loop = bool(loop)
        self.name = f"video:{self.path.name}"
        self.fps = 30.0
        self.is_live = False
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {self.path}")
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = raw_fps if 1.0 < raw_fps <= 240.0 else 30.0
        self._cap = cap

    def read(self) -> Optional[Tuple[np.ndarray, float]]:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            if not self.loop:
                return None
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return None
        return frame, time.monotonic()

    def send_command(self, wheel: float, speed: float) -> None:
        return None  # Recorded video cannot be steered.

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class SimSource(FrameSource):
    """Wraps ``FPVSimulator`` as an interactive closed-loop ``FrameSource``."""

    def __init__(
        self,
        track: str = "course_mat",
        mirror: bool = False,
        sim_config: Optional[SimConfig] = None,
    ) -> None:
        self.track = track
        self.mirror = bool(mirror)
        self.sim_config = sim_config if sim_config is not None else SimConfig()
        self.name = f"sim:{track}{'_mirror' if mirror else ''}"
        self.fps = float(self.sim_config.fps)
        self.is_live = False
        self.sim: Optional[FPVSimulator] = None

    def open(self) -> None:
        if self.sim is None:
            self.sim = FPVSimulator(track=self.track, mirror=self.mirror, config=self.sim_config)
        else:
            self.sim.reset()

    def reset(self) -> None:
        if self.sim is not None:
            self.sim.reset()

    def read(self) -> Optional[Tuple[np.ndarray, float]]:
        if self.sim is None:
            return None
        return self.sim.render(), time.monotonic()

    def send_command(self, wheel: float, speed: float) -> None:
        if self.sim is not None:
            self.sim.step(wheel, speed)

    def telemetry(self) -> Dict[str, Any]:
        if self.sim is None:
            return {}
        return self.sim.telemetry()

    def close(self) -> None:
        self.sim = None


class RealRCCarSource(FrameSource):
    """Live RTSP video + UDP heartbeat driver for the WiFi FPV mini RC car."""

    def __init__(self, car_config: Optional[RealCarConfig] = None) -> None:
        self.car_config = car_config if car_config is not None else RealCarConfig()
        self.name = f"car:{self.car_config.car_ip}"
        self.fps = 30.0
        self.is_live = True

        self._cap: Optional[cv2.VideoCapture] = None
        self._sock: Optional[socket.socket] = None
        self._stop_event = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None
        self._heartbeat_thread: Optional[threading.Thread] = None

        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_ts: float = 0.0
        self._last_read_ts: float = 0.0

        self._cmd_lock = threading.Lock()
        self._steer_byte: int = CENTER_BYTE
        self._throttle_byte: int = self.car_config.throttle_stop
        self._last_cmd_ts: float = 0.0

    def open(self) -> None:
        cfg = self.car_config
        cap = cv2.VideoCapture(cfg.rtsp_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Could not open RC car RTSP video stream at '{cfg.rtsp_url}'. "
                "Troubleshooting: (1) Confirm this PC is connected to the car's WiFi network, "
                f"(2) Verify car IP '{cfg.car_ip}', and (3) Sanity-check the URL in VLC "
                "(Media > Open Network Stream)."
            )

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = raw_fps if 5.0 <= raw_fps <= 120.0 else 30.0
        self._cap = cap
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._stop_event.clear()

        with self._cmd_lock:
            self._steer_byte = CENTER_BYTE
            self._throttle_byte = cfg.throttle_stop
            self._last_cmd_ts = time.monotonic()

        self._reader_thread = threading.Thread(
            target=self._reader_loop, name="rc-rtsp-reader", daemon=True
        )
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, name="rc-udp-heartbeat", daemon=True
        )
        self._reader_thread.start()
        self._heartbeat_thread.start()

    def _reader_loop(self) -> None:
        w, h = self.car_config.frame_size
        while not self._stop_event.is_set() and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            if frame.shape[1] != w or frame.shape[0] != h:
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            now = time.monotonic()
            with self._frame_lock:
                self._latest_frame = frame
                self._latest_frame_ts = now

    def _heartbeat_loop(self) -> None:
        cfg = self.car_config
        interval = 1.0 / max(5.0, float(cfg.heartbeat_hz))
        while not self._stop_event.is_set() and self._sock is not None:
            now = time.monotonic()
            with self._cmd_lock:
                if now - self._last_cmd_ts > cfg.command_timeout_s:
                    s_b = CENTER_BYTE
                    t_b = cfg.throttle_stop
                else:
                    s_b = self._steer_byte
                    t_b = self._throttle_byte
            try:
                pkt = build_packet(s_b, t_b)
                self._sock.sendto(pkt, (cfg.car_ip, cfg.control_port))
            except OSError:
                pass
            time.sleep(interval)

    def read(self) -> Optional[Tuple[np.ndarray, float]]:
        with self._frame_lock:
            if self._latest_frame is None or self._latest_frame_ts <= self._last_read_ts:
                return None
            self._last_read_ts = self._latest_frame_ts
            return self._latest_frame.copy(), self._latest_frame_ts

    def send_command(self, wheel: float, speed: float) -> None:
        cfg = self.car_config
        s_b = wheel_to_steering_byte(wheel, cfg)
        t_b = speed_to_throttle_byte(speed, cfg)
        now = time.monotonic()
        with self._cmd_lock:
            self._steer_byte = s_b
            self._throttle_byte = t_b
            self._last_cmd_ts = now
        if self._sock is not None:
            try:
                self._sock.sendto(build_packet(s_b, t_b), (cfg.car_ip, cfg.control_port))
            except OSError:
                pass

    def send_bench_pulse(self, wheel: float, speed: float, duration_s: float = 0.35) -> None:
        """Send a brief, safe bench-test pulse and immediately return to stop + center."""
        dur = max(0.05, min(0.8, float(duration_s)))
        end = time.monotonic() + dur
        while time.monotonic() < end and not self._stop_event.is_set():
            self.send_command(wheel, speed)
            time.sleep(0.05)
        self.send_command(50.0, 0.0)

    def close(self) -> None:
        self._stop_event.set()
        # Repeat STOP + CENTER 10x at 50ms (matches starter stop_and_center for UDP safety).
        if self._sock is not None:
            stop_pkt = build_packet(CENTER_BYTE, self.car_config.throttle_stop)
            for _ in range(10):
                try:
                    self._sock.sendto(stop_pkt, (self.car_config.car_ip, self.car_config.control_port))
                except OSError:
                    break
                time.sleep(0.05)

        if self._reader_thread is not None:
            self._reader_thread.join(timeout=1.5)
            self._reader_thread = None
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=1.5)
            self._heartbeat_thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def create_source(kind: str, **kwargs: Any) -> FrameSource:
    """Factory creating ``SimSource``, ``VideoFileSource``, or ``RealRCCarSource``."""
    normalized = str(kind).strip().lower()
    if normalized == "sim":
        return SimSource(
            track=str(kwargs.get("track") or "course_mat"),
            mirror=bool(kwargs.get("mirror", False)),
            sim_config=kwargs.get("sim_config"),
        )
    if normalized == "video":
        path = kwargs.get("path")
        if not path:
            raise ValueError("Video source requires a 'path' argument.")
        return VideoFileSource(path=path, loop=bool(kwargs.get("loop", True)))
    if normalized == "car":
        return RealRCCarSource(car_config=kwargs.get("car_config"))
    raise ValueError(f"Unknown source kind '{kind}'. Expected 'sim', 'video', or 'car'.")

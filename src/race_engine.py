"""Background real-time race loop managing perception, control, MJPEG, and recording."""

from __future__ import annotations

import json
import traceback
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from src.version import VERSION
from src.car_interface import (
    CENTER_BYTE,
    FrameSource,
    RealCarConfig,
    RealRCCarSource,
    SimSource,
    VIDEO_REOPEN_SEC,
    build_packet,
    create_source,
    speed_to_throttle_byte,
    wheel_to_steering_byte,
)
import socket
from src.config import SystemConfig
from src.controller import ControlCommand, PIDController
from src.perception import LaneDetector, PerceptionResult, draw_overlay
from src.recorder import RaceRecorder, make_session_dir


def _make_placeholder_frame(message: str = "NO VIDEO", w: int = 640, h: int = 360) -> np.ndarray:
    """Render a clean dark status frame when no live frame is available yet."""
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    lines = [line.strip() for line in message.splitlines() if line.strip()] or ["NO VIDEO"]
    font = cv2.FONT_HERSHEY_SIMPLEX
    y = max(60, h // 2 - (len(lines) - 1) * 18)
    for idx, line in enumerate(lines[:5]):
        scale = 0.75 if idx == 0 else 0.45
        thick = 2 if idx == 0 else 1
        color = (80, 95, 245) if idx == 0 else (200, 205, 215)
        text = line[:78]
        (tw, _), _ = cv2.getTextSize(text, font, scale, thick)
        tx = max(12, (w - tw) // 2)
        cv2.putText(img, text, (tx, y), font, scale, color, thick, cv2.LINE_AA)
        y += 32 if idx == 0 else 24
    return img


MAX_START_FRAME_AGE_SEC = 1.0
SLOW_PROCESSING_MS = 120.0
SLOW_FRAME_GAP_SEC = 0.15


class StallBooster:
    """Raises the speed while the car is told to drive but the floor in view stands still.

    Measured on the recordings: the image difference below is 0.4-1.3 on a standing car
    and about 2 or more on a moving one, even at crawling speed.
    """

    MOTION_THRESHOLD = 1.5
    COMPARE_SEC = 0.4
    STILL_SEC = 0.5
    RAMP_PER_SEC = 25.0
    DROP_PER_SEC = 150.0
    MAX_SPEED = 60.0

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._history: Deque[Tuple[float, np.ndarray]] = deque()
        self._still_since: Optional[float] = None
        self._boost = 0.0

    def update(self, frame: np.ndarray, ts: float, speed: float) -> float:
        """Return the speed to send for a normal (non-failsafe) driving command."""
        # Only the lower half: people walking behind the track are not car motion.
        floor = cv2.resize(frame[frame.shape[0] // 2:], (64, 18), interpolation=cv2.INTER_AREA)
        small = cv2.cvtColor(floor, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if speed <= 0.0 or (self._history and ts - self._history[-1][0] > 0.5):
            self.reset()  # Stopped, or a video gap: nothing is known about motion.
        dt = ts - self._history[-1][0] if self._history else 0.0
        self._history.append((ts, small))
        while len(self._history) > 2 and ts - self._history[1][0] >= self.COMPARE_SEC:
            self._history.popleft()

        old_ts, old = self._history[0]
        if speed <= 0.0 or ts - old_ts < self.COMPARE_SEC:
            return speed
        if float(np.mean(np.abs(small - old))) >= self.MOTION_THRESHOLD:
            self._still_since = None
            self._boost = max(0.0, self._boost - self.DROP_PER_SEC * dt)
        else:
            if self._still_since is None:
                self._still_since = old_ts
            if ts - self._still_since >= self.STILL_SEC:
                self._boost = min(max(0.0, self.MAX_SPEED - speed), self._boost + self.RAMP_PER_SEC * dt)
        return max(speed, min(self.MAX_SPEED, speed + self._boost))


class RaceEngine:
    """Thread-safe real-time autonomous driving engine backing the Web UI."""

    def __init__(
        self,
        config: SystemConfig,
        source: FrameSource,
        car_config: Optional[RealCarConfig] = None,
    ) -> None:
        self.config = config
        self.source = source
        self.car_config = car_config if car_config is not None else RealCarConfig()
        if isinstance(source, RealRCCarSource):
            self.car_config = source.car_config
        self._sync_turn_radius(source)
        self.detector = LaneDetector(config)
        self.controller = PIDController(config)
        self._booster = StallBooster()
        self._bench_abort = threading.Event()  # Set to end a running circle test.

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._running: bool = False
        self._record_enabled: bool = True
        self._recorder: Optional[RaceRecorder] = None
        self._rec_frame_idx: int = 0
        self._race_start: Optional[float] = None
        self._race_duration: float = float(config.race_duration_sec)
        self._race_finished: bool = False
        self._last_recording: Optional[Dict[str, Any]] = None
        self._error: str = ""
        self._start_error: str = ""  # Why the last START was refused.
        self._rec_start: float = 0.0
        self._connecting: bool = False  # A source is being opened outside the lock.

        self._pending_switch: Optional[Tuple[str, Dict[str, Any]]] = None
        self._last_raw_frame: Optional[np.ndarray] = None
        self._last_frame_ts: float = time.monotonic()

        self._frame_id: int = 0
        self._latest_jpeg: bytes = self._encode_jpeg(_make_placeholder_frame("INITIALIZING..."))
        self._telemetry: Dict[str, Any] = {
            "wheel": 50.0,
            "speed": 0.0,
            "status": "STOPPED",
            "failsafe_active": False,
            "failsafe_reason": "",
            "lost_frames": 0,
            "fps": 0.0,
            "latency_ms": 0.0,
            "laps": 0,
            "best_lap": None,
            "last_lap": None,
            "departures": 0,
            "active_line_mode": "white",
            "source_cue": "none",
        }

    def _sync_turn_radius(self, source: FrameSource) -> None:
        """Tell the lane tracker how tightly the active car can turn."""
        if isinstance(source, RealRCCarSource):
            self.config.update(min_turn_radius_cm=self.car_config.effective_turn_radius_cm())
        elif isinstance(source, SimSource):
            self.config.update(min_turn_radius_cm=SystemConfig().min_turn_radius_cm)

    def start(self) -> None:
        """Open the initial source and start the background control loop."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            try:
                self.source.open()
                self._error = ""
            except Exception as exc:
                self._error = str(exc)
                self._publish_frame(_make_placeholder_frame(f"NO VIDEO\n{self._error}"))

            self._last_frame_ts = time.monotonic()
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, name="race-engine", daemon=True)
            self._thread.start()

    def shutdown(self) -> None:
        """Stop driving, close recorder and source, and join worker thread."""
        self.stop_race()
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._lock:
            self._close_recorder_locked()
            try:
                self.source.close()
            except Exception:
                pass

    def start_race(self) -> Dict[str, Any]:
        """Enable autonomous driving, reset 60s timer, and start recording if enabled."""
        with self._lock:
            if self._connecting or self._pending_switch is not None:
                return self.status()
            age = time.monotonic() - self._last_frame_ts
            if self.source.is_live and (self._last_raw_frame is None or age > MAX_START_FRAME_AGE_SEC):
                self._start_error = (
                    "Race not started: no live video from the car. Check that this PC is on the "
                    "car's WiFi and wait for the picture to move, then press START again."
                )
                return self.status()
            self._start_error = ""
            self._close_recorder_locked()
            self.detector.reset()
            self.controller.reset()
            self._booster.reset()
            if isinstance(self.source, SimSource):
                self.source.reset()

            cfg = self.config.snapshot()
            self._race_duration = float(cfg.race_duration_sec)
            self._race_start = time.monotonic()
            self._race_finished = False
            self._running = True
            self._rec_frame_idx = 0
            self._last_frame_ts = time.monotonic()

            if self._record_enabled and self._last_raw_frame is not None:
                self._open_recorder_locked(self._last_raw_frame.shape[1], self._last_raw_frame.shape[0])
            return self.status()

    def stop_race(self) -> Dict[str, Any]:
        """Halt autonomous driving, center/stop car, and finalize any active recording."""
        self._bench_abort.set()
        with self._lock:
            was_running = self._running
            self._running = False
            self._race_start = None
            if was_running:
                try:
                    self.source.send_command(50.0, 0.0)
                except Exception:
                    pass
            self._close_recorder_locked()
            self._telemetry["wheel"] = 50.0
            self._telemetry["speed"] = 0.0
            self._telemetry["status"] = "STOPPED"
            return self.status()

    def set_recording(self, enabled: bool) -> Dict[str, Any]:
        """Toggle race recording preference (and open/close immediately if mid-race)."""
        with self._lock:
            self._record_enabled = bool(enabled)
            if self._running:
                if self._record_enabled and self._recorder is None and self._last_raw_frame is not None:
                    self._rec_frame_idx = 0
                    self._open_recorder_locked(
                        self._last_raw_frame.shape[1], self._last_raw_frame.shape[0]
                    )
                elif not self._record_enabled and self._recorder is not None:
                    self._close_recorder_locked()
            return self.status()

    def switch_source(self, kind: str, **kwargs: Any) -> Dict[str, Any]:
        """Stop any active race and safely swap the active ``FrameSource``."""
        self.stop_race()
        if kind == "car":
            if "car_config" in kwargs and isinstance(kwargs["car_config"], dict):
                with self._lock:
                    self.car_config.update(**kwargs["car_config"])
            kwargs["car_config"] = self.car_config
        # Wait briefly for loop thread to process swap cleanly in-thread.
        with self._lock:
            self._pending_switch = (kind, dict(kwargs))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with self._lock:
                if self._pending_switch is None and not self._connecting:
                    break
            time.sleep(0.01)
        return self.status()

    def reset_source(self) -> Dict[str, Any]:
        """Reset simulator position and detector/controller state (when stopped)."""
        self.stop_race()
        with self._lock:
            self.detector.reset()
            self.controller.reset()
            self._race_finished = False
            if isinstance(self.source, SimSource):
                self.source.reset()
                self._telemetry["laps"] = 0
                self._telemetry["best_lap"] = None
                self._telemetry["last_lap"] = None
                self._telemetry["departures"] = 0
        return self.status()

    def get_car_config(self) -> Dict[str, Any]:
        """Return current Real RC Car hardware & network calibration."""
        with self._lock:
            return self.car_config.to_dict()

    def update_car_config(self, **kwargs: Any) -> Dict[str, Any]:
        """Update Real RC Car network/calibration parameters live."""
        with self._lock:
            updated = self.car_config.update(**kwargs)
            if isinstance(self.source, RealRCCarSource):
                self.source.car_config = self.car_config
                self._sync_turn_radius(self.source)
            return updated

    CIRCLE_TEST_SEC = 6.0

    def _circle_test(self, act: str) -> Dict[str, Any]:
        """Drive slowly at full lock for a few seconds, to measure the real turning circle.

        Ends early on any other bench button, START, a source switch or a closed car link.
        """
        wheel = 0.0 if act == "circle_left" else 100.0
        with self._lock:
            if self._running:
                raise RuntimeError("Stop the race before running a bench test.")
            src = self.source
            speed = max(1.0, min(self.config.snapshot().min_speed, 60.0))
            self._bench_abort.clear()
        if not isinstance(src, RealRCCarSource) or src._sock is None:
            raise ValueError("The circle test needs a connected real car.")
        end = time.monotonic() + self.CIRCLE_TEST_SEC
        try:
            while time.monotonic() < end and not self._bench_abort.is_set():
                with self._lock:
                    if self._running or self.source is not src:
                        break
                src.send_command(wheel, speed)
                time.sleep(0.05)
        finally:
            src.send_command(50.0, 0.0)
        return {"ok": True, "action": act, "mode": "car", "wheel": wheel, "speed": speed}

    def bench_test_car(self, action: str) -> Dict[str, Any]:
        """Run a short, safe bench test (left/right/center/forward/stop) while stopped."""
        act = str(action).strip().lower()
        if act in ("circle_left", "circle_right"):
            return self._circle_test(act)
        self._bench_abort.set()  # Any other button (Stop included) ends a running circle test.
        actions = {
            "left": (0.0, 0.0, 0.60),
            "right": (100.0, 0.0, 0.60),
            "center": (50.0, 0.0, 0.15),
            "forward": (50.0, 35.0, 0.35),
            "stop": (50.0, 0.0, 0.10),
        }
        if act not in actions:
            raise ValueError(f"Invalid bench test action '{action}'. Choose from {sorted(actions)}.")

        with self._lock:
            if self._running:
                raise RuntimeError("Stop the race before running a bench test.")
            src = self.source
            ccfg = self.car_config

        wheel, speed, dur = actions[act]
        if isinstance(src, RealRCCarSource):
            if src._sock is not None:
                src.send_bench_pulse(wheel, speed, duration_s=dur)
                return {"ok": True, "action": act, "mode": "car", "wheel": wheel, "speed": speed}
            # Allow UDP bench test even if RTSP video has not opened yet.
            s_b = wheel_to_steering_byte(wheel, ccfg)
            t_b = speed_to_throttle_byte(speed, ccfg)
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                end = time.monotonic() + dur
                while time.monotonic() < end:
                    sock.sendto(build_packet(s_b, t_b), (ccfg.car_ip, ccfg.control_port))
                    time.sleep(0.05)
                stop_pkt = build_packet(CENTER_BYTE, ccfg.throttle_stop)
                for _ in range(3):
                    sock.sendto(stop_pkt, (ccfg.car_ip, ccfg.control_port))
                    time.sleep(0.03)
            finally:
                sock.close()
            return {"ok": True, "action": act, "mode": "car_udp_only", "wheel": wheel, "speed": speed}

        if isinstance(src, SimSource):
            with self._lock:
                steps = 10 if act in ("left", "right", "forward") else 1
                sim_spd = max(25.0, speed) if act in ("left", "right") else speed
                for _ in range(steps):
                    src.send_command(wheel, sim_spd)
            return {"ok": True, "action": act, "mode": "sim", "wheel": wheel, "speed": speed}

        return {"ok": False, "action": act, "mode": "video", "detail": "Bench test is available in Car or Simulator mode."}

    def get_jpeg(self) -> Tuple[int, bytes]:
        """Return ``(monotonic_frame_id, jpeg_bytes)`` for MJPEG/snapshot endpoints."""
        with self._lock:
            return self._frame_id, self._latest_jpeg

    def status(self) -> Dict[str, Any]:
        """Return JSON-serializable telemetry & race state snapshot."""
        with self._lock:
            now = time.monotonic()
            if self._running and self._race_start is not None:
                elapsed = max(0.0, now - self._race_start)
                remaining = max(0.0, self._race_duration - elapsed)
            else:
                elapsed = 0.0
                remaining = 0.0 if self._race_finished else float(self.config.race_duration_sec)

            return {
                "version": VERSION,
                "running": self._running,
                "recording": self._recorder is not None and self._recorder.is_open,
                "record_enabled": self._record_enabled,
                "remaining_sec": round(remaining, 2),
                "elapsed_sec": round(elapsed, 2),
                "wheel": round(float(self._telemetry["wheel"]), 1),
                "speed": round(float(self._telemetry["speed"]), 1),
                "status": self._telemetry["status"],
                "failsafe_active": bool(self._telemetry["failsafe_active"]),
                "failsafe_reason": self._telemetry["failsafe_reason"],
                "lost_frames": int(self._telemetry["lost_frames"]),
                "fps": round(float(self._telemetry["fps"]), 1),
                "latency_ms": round(float(self._telemetry["latency_ms"]), 2),
                "source": self.source.name,
                "source_kind": self.source.name.split(":", 1)[0] if ":" in self.source.name else "sim",
                "active_line_mode": self._telemetry["active_line_mode"],
                "source_cue": self._telemetry["source_cue"],
                "laps": int(self._telemetry["laps"]),
                "best_lap": self._telemetry["best_lap"],
                "last_lap": self._telemetry["last_lap"],
                "departures": int(self._telemetry["departures"]),
                "last_recording": self._last_recording,
                "error": self._error or self._start_error or ("Connecting..." if self._connecting else ""),
                "connecting": self._connecting,
                "video": self.source.telemetry() if self.source.is_live else {},
                "race_finished": self._race_finished,
            }

    def _open_recorder_locked(self, w: int, h: int) -> None:
        cfg = self.config.snapshot()
        fps = self.source.fps if self.source.fps > 0 else 30.0
        prefix = self.source.name.replace(":", "_")
        out_dir = make_session_dir(cfg.recordings_dir, prefix=prefix)
        self._recorder = RaceRecorder(out_dir, fps=fps, frame_size=(w, h))
        self._rec_start = time.monotonic()

    def _close_recorder_locked(self) -> None:
        if self._recorder is not None:
            summary = self._recorder.close()
            self._last_recording = summary.to_dict()
            self._recorder = None
            if isinstance(self.source, RealRCCarSource):
                stats = self.source.video_stats(since=self._rec_start)
                self._last_recording["video"] = stats
                try:
                    path = summary.output_dir / "video_stats.json"
                    path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
                except OSError:
                    pass

    def _apply_pending_switch(self) -> None:
        with self._lock:
            pending = self._pending_switch
            if pending is None:
                return
            kind, kwargs = pending
            self._pending_switch = None
            self._connecting = True
            old = self.source
            self.detector.reset()
            self.controller.reset()
            self._last_raw_frame = None
            self._race_finished = False
            self._start_error = ""
            self._error = ""

        # Opening the car's video can block for seconds, so never hold the lock here.
        self._publish_frame(_make_placeholder_frame("CONNECTING..."))
        new_src: Optional[FrameSource] = None
        error = ""
        try:
            old.close()
        except Exception:
            pass
        try:
            new_src = create_source(kind, **kwargs)
            new_src.open()
        except Exception as exc:
            error = str(exc)

        with self._lock:
            self._connecting = False
            self._error = error
            if not error and new_src is not None:
                self.source = new_src
                self._sync_turn_radius(new_src)
                self._last_frame_ts = time.monotonic()
        if error:
            self._publish_frame(_make_placeholder_frame(f"SOURCE ERROR\n{error}"))

    def _publish_frame(self, bgr: np.ndarray) -> None:
        jpg = self._encode_jpeg(bgr)
        with self._lock:
            self._latest_jpeg = jpg
            self._frame_id += 1

    @staticmethod
    def _encode_jpeg(bgr: np.ndarray, quality: int = 75) -> bytes:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return buf.tobytes() if ok else b""

    def _run_loop(self) -> None:
        """Run the engine loop; an unexpected error stops the race instead of killing the loop."""
        while not self._stop_event.is_set():
            try:
                self._run_loop_body()
            except Exception:
                traceback.print_exc()
                with self._lock:
                    self._running = False
                    self._error = ""
                try:
                    self.source.send_command(50.0, 0.0)
                except Exception:
                    pass
                time.sleep(0.2)

    def _run_loop_body(self) -> None:
        fps_ema = 0.0
        next_tick = time.monotonic()

        while not self._stop_event.is_set():
            self._apply_pending_switch()

            with self._lock:
                src = self.source
                has_error = bool(self._error)
            if has_error:
                time.sleep(0.05)
                continue

            loop_start = time.monotonic()
            item = src.read()
            now = time.monotonic()

            if item is None:
                self._handle_missing_frame(src, now)
                time.sleep(0.005)
                continue

            frame, frame_ts = item
            frame_gap = frame_ts - self._last_frame_ts
            self._last_frame_ts = frame_ts

            with self._lock:
                self._last_raw_frame = frame
                self._start_error = ""  # Video is back.
                running = self._running
                rec_enabled = self._record_enabled
                race_start = self._race_start
                race_dur = self._race_duration

                # Auto-stop race once 60-second timer expires.
                if running and race_start is not None and (now - race_start) >= race_dur:
                    self._running = False
                    self._race_finished = True
                    self._race_start = None
                    running = False
                    try:
                        src.send_command(50.0, 0.0)
                    except Exception:
                        pass
                    self._close_recorder_locked()

                # Lazily open recorder on first frame if race started before a frame arrived.
                if running and rec_enabled and self._recorder is None:
                    self._rec_frame_idx = 0
                    self._open_recorder_locked(frame.shape[1], frame.shape[0])

            cfg = self.config.snapshot()
            dt = (1.0 / max(1.0, src.fps)) if not src.is_live else None

            t0 = time.perf_counter()
            perception = self.detector.process(frame)
            cmd = self.controller.compute(
                perception,
                dt=dt,
                frame_age_sec=0.0,
                enabled=running,
            )
            if src.is_live:
                drive = cmd.speed if running and not cmd.failsafe_active else 0.0
                boosted = self._booster.update(frame, frame_ts, drive)
                if drive > 0.0:
                    cmd.speed = boosted
                    # A slow loop (busy PC, stuttering video) reacts late: drive at turn speed.
                    if perception.processing_ms > SLOW_PROCESSING_MS or frame_gap > SLOW_FRAME_GAP_SEC:
                        cmd.speed = min(cmd.speed, max(1.0, cfg.min_speed))
            proc_ms = (time.perf_counter() - t0) * 1000.0
            inst_fps = 1000.0 / max(0.5, proc_ms)
            fps_ema = inst_fps if fps_ema == 0.0 else (0.2 * inst_fps + 0.8 * fps_ema)

            overlay = draw_overlay(
                frame=frame,
                perception=perception,
                wheel=cmd.wheel,
                speed=cmd.speed,
                status=cmd.status,
                failsafe_active=cmd.failsafe_active,
                failsafe_reason=cmd.failsafe_reason,
                fps=min(fps_ema, 999.0),
                config=cfg,
            )

            tel = src.telemetry()
            if "lap_count" in tel:
                best = tel.get("best_lap")
                best_txt = f"{best:.1f}s" if best is not None else "--"
                lap_txt = f"Lap: {tel['lap_count']}  Best: {best_txt}"
                cv2.putText(overlay, lap_txt, (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 20), 3, cv2.LINE_AA)
                cv2.putText(overlay, lap_txt, (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)

            with self._lock:
                # STOP may have been pressed while this frame was processed: re-check
                # under the lock so a stale drive command never follows the stop command.
                if running and not self._running:
                    running = False
                    cmd = self.controller.compute(perception, enabled=False)
                if running:
                    try:
                        src.send_command(cmd.wheel, cmd.speed)
                    except Exception:
                        pass

                if running and self._recorder is not None and self._recorder.is_open:
                    ts_rec = (
                        (self._rec_frame_idx / max(1.0, src.fps))
                        if not src.is_live
                        else max(0.0, time.monotonic() - (self._race_start or time.monotonic()))
                    )
                    self._recorder.write_frame(
                        original_frame=frame,
                        overlay_frame=overlay,
                        wheel=cmd.wheel,
                        speed=cmd.speed,
                        timestamp_sec=ts_rec,
                    )
                    self._rec_frame_idx += 1

                self._telemetry.update(
                    {
                        "wheel": cmd.wheel,
                        "speed": cmd.speed,
                        "status": cmd.status,
                        "failsafe_active": cmd.failsafe_active,
                        "failsafe_reason": cmd.failsafe_reason,
                        "lost_frames": perception.lost_frames,
                        "fps": fps_ema,
                        "latency_ms": proc_ms,
                        "laps": int(tel.get("lap_count", 0)),
                        "best_lap": tel.get("best_lap"),
                        "last_lap": tel.get("last_lap"),
                        "departures": int(tel.get("departures", 0)),
                        "active_line_mode": perception.active_line_mode,
                        "source_cue": perception.source_cue,
                    }
                )

            self._publish_frame(overlay)

            # Pace non-live sources (simulator / video replay) to their nominal FPS.
            if not src.is_live:
                frame_period = 1.0 / max(1.0, src.fps)
                next_tick += frame_period
                sleep_s = next_tick - time.monotonic()
                if sleep_s > 0.0:
                    time.sleep(min(0.1, sleep_s))
                elif next_tick < time.monotonic() - 0.5:
                    next_tick = time.monotonic()
            else:
                # Tiny yield so API threads remain snappy.
                elapsed = time.monotonic() - loop_start
                if elapsed < 0.002:
                    time.sleep(0.002)

    def _handle_missing_frame(self, src: FrameSource, now: float) -> None:
        cfg = self.config.snapshot()
        with self._lock:
            # The 60 s race also ends while the video is gone, so its recording is closed.
            if self._running and self._race_start is not None and now - self._race_start >= self._race_duration:
                self._running = False
                self._race_finished = True
                self._race_start = None
                try:
                    src.send_command(50.0, 0.0)
                except Exception:
                    pass
                self._close_recorder_locked()
            running = self._running
            last_raw = self._last_raw_frame
            stall_age = now - self._last_frame_ts

        if src.is_live and running and stall_age > cfg.max_feed_stall_sec:
            cmd = self.controller.make_failsafe_command("feed_stall")
            self._booster.reset()
            if stall_age > VIDEO_REOPEN_SEC:
                self.detector.reset()  # After a long gap the old path must not steer the car.
            try:
                src.send_command(cmd.wheel, cmd.speed)
            except Exception:
                pass
            base = last_raw if last_raw is not None else _make_placeholder_frame("VIDEO STALLED")
            empty_perc = PerceptionResult(
                detected=False,
                used_memory=False,
                has_estimate=False,
                error=0.0,
                target_point=None,
                lost_frames=self.detector.lost_frames,
            )
            overlay = draw_overlay(
                frame=base,
                perception=empty_perc,
                wheel=cmd.wheel,
                speed=cmd.speed,
                status=cmd.status,
                failsafe_active=True,
                failsafe_reason="feed_stall",
                config=cfg,
            )
            with self._lock:
                self._telemetry.update(
                    {
                        "wheel": cmd.wheel,
                        "speed": cmd.speed,
                        "status": cmd.status,
                        "failsafe_active": True,
                        "failsafe_reason": "feed_stall",
                    }
                )
            self._publish_frame(overlay)

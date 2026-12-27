"""Safety tests for the real-time RaceEngine control loop."""

from __future__ import annotations

import json
import threading
import time
from typing import Callable, List, Optional, Tuple

import numpy as np
import pytest

import src.car_interface as car_interface
from src.car_interface import CENTER_BYTE, FrameSource, RealCarConfig, RealRCCarSource
from src.config import SystemConfig
from src.perception import PerceptionResult
from src.race_engine import RaceEngine, StallBooster


def _wait(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


class _FakeLiveCar(FrameSource):
    """Live source that records every command instead of driving a car."""

    name = "car:fake"
    is_live = True

    def __init__(self) -> None:
        self.commands: List[Tuple[float, float]] = []

    def open(self) -> None:
        return None

    def read(self) -> Optional[Tuple[np.ndarray, float]]:
        return np.zeros((360, 640, 3), dtype=np.uint8), time.monotonic()

    def send_command(self, wheel: float, speed: float) -> None:
        self.commands.append((wheel, speed))

    def close(self) -> None:
        return None


def test_stop_during_frame_processing_is_the_last_command() -> None:
    """STOP pressed mid-frame must not be followed by a stale drive command."""
    car = _FakeLiveCar()
    engine = RaceEngine(SystemConfig(), car)
    engine.set_recording(False)
    frames_seen = 0

    def process_and_stop(_frame: np.ndarray) -> PerceptionResult:
        nonlocal frames_seen
        if engine.status()["running"]:
            frames_seen += 1
            if frames_seen == 3:
                engine.stop_race()
        return PerceptionResult(
            detected=True,
            used_memory=False,
            has_estimate=True,
            error=0.0,
            target_point=None,
            lost_frames=0,
        )

    engine.detector.process = process_and_stop  # type: ignore[method-assign]
    engine.start()
    try:
        _wait(lambda: engine._last_raw_frame is not None)  # START needs live video.
        assert engine.start_race()["running"]
        deadline = time.monotonic() + 5.0
        while frames_seen < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.2)  # Let the interrupted frame and a few more finish.
    finally:
        engine.shutdown()

    assert frames_seen == 3
    assert any(speed > 0.0 for _, speed in car.commands), "car never drove"
    assert car.commands[-1] == (50.0, 0.0)


# --- anti-stall boost ---------------------------------------------------------
def _floor(shift: int) -> np.ndarray:
    base = np.random.default_rng(1).integers(0, 255, (36, 128, 3), dtype=np.uint8)
    return np.roll(base, shift, axis=1).repeat(10, axis=0).repeat(5, axis=1)


def _drive(booster: StallBooster, start: float, seconds: float, moving: bool, speed: float = 25.0) -> List[float]:
    return [
        booster.update(_floor(i if moving else 0), start + i / 25.0, speed) for i in range(int(seconds * 25))
    ]


def test_boost_ramps_when_still_and_drops_when_moving() -> None:
    booster = StallBooster()
    still = _drive(booster, 0.0, 3.0, moving=False)
    assert still[10] == 25.0, "boosted before half a second"
    assert max(b - a for a, b in zip(still, still[1:])) <= 2.0, "boost must ramp"
    assert still[-1] == StallBooster.MAX_SPEED
    moving = _drive(booster, 3.0, 1.0, moving=True)
    assert moving[-1] == 25.0
    assert _drive(StallBooster(), 0.0, 3.0, moving=True) == [25.0] * 75


def test_no_boost_after_stop_failsafe_or_video_gap() -> None:
    booster = StallBooster()
    _drive(booster, 0.0, 3.0, moving=False)
    assert booster.update(_floor(0), 3.0, 0.0) == 0.0  # STOP and failsafe send speed 0
    assert booster.update(_floor(0), 3.04, 25.0) == 25.0
    _drive(booster, 3.08, 3.0, moving=False)
    assert booster.update(_floor(0), 12.0, 25.0) == 25.0  # First frame after a gap


# --- live video ---------------------------------------------------------------
class _FakeSocket:
    sent: List[bytes] = []

    def __init__(self, *_args: object) -> None:
        return None

    def sendto(self, data: bytes, _addr: object) -> None:
        _FakeSocket.sent.append(bytes(data))

    def close(self) -> None:
        return None


class _FakeCapture:
    """Stand-in for cv2.VideoCapture: frames flow while ``alive`` is true."""

    alive = True
    online = True
    created = 0

    def __init__(self, *_args: object) -> None:
        cls = type(self)
        cls.created += 1
        self.opened = cls.online
        self.dead = False

    def isOpened(self) -> bool:
        return self.opened

    def set(self, *_args: object) -> bool:
        return True

    def get(self, *_args: object) -> float:
        return 25.0

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        time.sleep(0.01)
        self.dead = self.dead or not type(self).alive  # A broken stream never recovers by itself.
        if self.dead or not self.opened:
            return False, None
        return True, np.full((360, 640, 3), 190, dtype=np.uint8)

    def release(self) -> None:
        self.opened = False


@pytest.fixture
def fake_net(monkeypatch: pytest.MonkeyPatch) -> type:
    """Replace video and UDP: nothing here can reach a real car."""

    class Capture(_FakeCapture):
        pass

    _FakeSocket.sent = []
    monkeypatch.setattr(car_interface.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(car_interface.socket, "socket", _FakeSocket)
    monkeypatch.setattr(car_interface, "VIDEO_GAP_SEC", 0.1)
    monkeypatch.setattr(car_interface, "VIDEO_REOPEN_SEC", 0.2)
    monkeypatch.setattr(car_interface, "VIDEO_RETRY_SEC", 0.05)
    return Capture


def test_dead_stream_is_reopened_and_gap_is_counted(fake_net: type) -> None:
    car = RealRCCarSource(RealCarConfig())
    car.open()
    try:
        _wait(lambda: car.read() is not None)
        assert car.telemetry()["gap_count"] == 0
        fake_net.alive = fake_net.online = False
        _wait(lambda: fake_net.created >= 3)  # Keeps retrying while the car is away.
        assert car.telemetry()["gap_count"] == 1, "an ongoing gap must be visible"
        car.read()
        assert car.read() is None
        fake_net.alive = fake_net.online = True
        _wait(lambda: car.read() is not None)
        stats = car.telemetry()
        assert stats["gap_count"] == 1
        assert stats["reconnects"] == 1
        assert stats["longest_gap_sec"] >= 0.2
        assert car.video_stats(since=time.monotonic())["gap_count"] == 0
    finally:
        car.close()
    assert not any(t.name == "rc-rtsp-reader" and t.is_alive() for t in threading.enumerate())


def _throttles() -> List[int]:
    return [packet[car_interface.THROTTLE_BYTE_OFFSET] for packet in _FakeSocket.sent]


def test_race_stops_without_video_and_saves_video_stats(fake_net: type, tmp_path) -> None:
    car = RealRCCarSource(RealCarConfig())
    cfg = SystemConfig(recordings_dir=str(tmp_path), max_feed_stall_sec=0.1)
    engine = RaceEngine(cfg, car)
    engine.detector.process = lambda _f: PerceptionResult(  # type: ignore[method-assign]
        detected=True, used_memory=False, has_estimate=True, error=0.0, target_point=None, lost_frames=0
    )
    engine.start()
    try:
        _wait(lambda: engine._last_raw_frame is not None)
        assert engine.start_race()["running"]
        _wait(lambda: _throttles()[-1:] != [] and _throttles()[-1] > CENTER_BYTE)

        fake_net.alive = fake_net.online = False
        _wait(lambda: engine.status()["failsafe_reason"] == "feed_stall")
        time.sleep(0.05)
        _FakeSocket.sent.clear()
        time.sleep(0.4)
        assert _throttles() and set(_throttles()) == {CENTER_BYTE}, "car must stay stopped without video"

        fake_net.alive = fake_net.online = True
        _wait(lambda: engine.status()["video"]["reconnects"] == 1)
        _wait(lambda: not engine.status()["failsafe_active"])
        engine.stop_race()
        saved = json.loads(next(tmp_path.glob("*/video_stats.json")).read_text(encoding="utf-8"))
        assert saved["gap_count"] == 1 and saved["reconnects"] == 1
        header = next(tmp_path.glob("*/commands.csv")).read_text(encoding="utf-8").splitlines()[0]
        assert header == "time,frame,wheel,speed"
    finally:
        engine.shutdown()
    assert _throttles()[-1] == CENTER_BYTE


def test_start_is_refused_without_fresh_video() -> None:
    car = _FakeLiveCar()
    car.read = lambda: None  # type: ignore[method-assign]
    engine = RaceEngine(SystemConfig(), car)
    engine.start()
    try:
        status = engine.start_race()
        assert not status["running"] and not status["recording"]
        assert "no live video" in status["error"]

        car.read = lambda: _FakeLiveCar.read(car)  # type: ignore[method-assign]
        _wait(lambda: engine.status()["error"] == "")  # Message leaves once video is back.
        car.read = lambda: None  # type: ignore[method-assign]
        time.sleep(1.1)
        assert not engine.start_race()["running"], "an old frame is not live video"
    finally:
        engine.shutdown()
    assert all(speed == 0.0 for _, speed in car.commands)


def test_slow_connection_does_not_block_status_or_start(monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()

    class SlowCar(_FakeLiveCar):
        def open(self) -> None:
            release.wait(5.0)
            raise RuntimeError("camera did not answer")

    monkeypatch.setattr("src.race_engine.create_source", lambda _kind, **_kw: SlowCar())
    engine = RaceEngine(SystemConfig(), _FakeLiveCar())
    engine.start()
    try:
        switch = threading.Thread(target=engine.switch_source, args=("car",))
        switch.start()
        _wait(lambda: engine.status()["connecting"])
        t0 = time.monotonic()
        status = engine.start_race()
        assert time.monotonic() - t0 < 0.2, "the engine lock was held while connecting"
        assert not status["running"] and status["error"] == "Connecting..."
        release.set()
        _wait(lambda: engine.status()["error"] == "camera did not answer")
        switch.join(3.0)
        assert not engine.start_race()["running"]
    finally:
        release.set()
        engine.shutdown()


def _steers() -> List[int]:
    return [packet[car_interface.STEERING_BYTE_OFFSET] for packet in _FakeSocket.sent]


def test_circle_test_turns_at_full_lock_and_stop_ends_it(fake_net: type, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RaceEngine, "CIRCLE_TEST_SEC", 3.0)
    car = RealRCCarSource(RealCarConfig())
    engine = RaceEngine(SystemConfig(min_speed=35.0), car)
    engine.start()
    try:
        result: dict = {}
        worker = threading.Thread(target=lambda: result.update(engine.bench_test_car("circle_right")))
        started = time.monotonic()
        worker.start()
        _wait(lambda: any(s > CENTER_BYTE for s in _steers()) and max(_throttles()) > CENTER_BYTE)
        engine.bench_test_car("stop")
        worker.join(timeout=2.0)
        assert not worker.is_alive() and time.monotonic() - started < 2.5, "Stop must end the circle test"
        assert result["wheel"] == 100.0 and result["speed"] == 35.0
        assert max(_steers()) == RealCarConfig().steer_max, "full right lock"
        time.sleep(0.1)
        assert _throttles()[-1] == CENTER_BYTE and _steers()[-1] == CENTER_BYTE
    finally:
        engine.shutdown()


def test_circle_test_needs_a_real_car() -> None:
    from src.car_interface import create_source

    engine = RaceEngine(SystemConfig(), create_source("sim", track="oval"))
    try:
        with pytest.raises(ValueError):
            engine.bench_test_car("circle_left")
    finally:
        engine.shutdown()


def test_race_ends_on_time_and_saves_recording_while_video_is_gone(fake_net: type, tmp_path) -> None:
    car = RealRCCarSource(RealCarConfig())
    cfg = SystemConfig(recordings_dir=str(tmp_path), max_feed_stall_sec=0.1, race_duration_sec=5.0)
    engine = RaceEngine(cfg, car)
    engine.start()
    try:
        _wait(lambda: engine._last_raw_frame is not None)
        assert engine.start_race()["running"]
        with engine._lock:
            engine._race_duration = 1.0  # A short race keeps the test fast.
        time.sleep(0.3)
        fake_net.alive = fake_net.online = False  # The PC left the car's WiFi mid-race.
        _wait(lambda: not engine.status()["running"], timeout=4.0)
        assert next(tmp_path.glob("*/video_stats.json")).exists(), "recording must be closed"
    finally:
        engine.shutdown()

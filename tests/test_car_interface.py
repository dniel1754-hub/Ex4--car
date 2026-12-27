"""Unit tests for CarInterface packet encoding, VideoFileSource & SimSource."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.car_interface import (
    BASE_PACKET,
    CHECKSUM_BYTE_OFFSET,
    RealCarConfig,
    SimSource,
    STEERING_BYTE_OFFSET,
    THROTTLE_BYTE_OFFSET,
    VideoFileSource,
    build_packet,
    create_source,
    speed_to_throttle_byte,
    wheel_to_steering_byte,
)


def test_build_packet_and_checksum() -> None:
    pkt = build_packet(0x80, 0x80)
    assert pkt == BASE_PACKET
    assert pkt[CHECKSUM_BYTE_OFFSET] == 0x80

    rng = np.random.default_rng(42)
    for _ in range(20):
        s_b = int(rng.integers(0, 256))
        t_b = int(rng.integers(0, 256))
        p = build_packet(s_b, t_b)
        assert len(p) == 16
        assert p[STEERING_BYTE_OFFSET] == s_b
        assert p[THROTTLE_BYTE_OFFSET] == t_b
        assert p[CHECKSUM_BYTE_OFFSET] == (p[9] ^ p[10] ^ p[11])


def test_wheel_and_speed_byte_mapping() -> None:
    cfg = RealCarConfig()
    assert wheel_to_steering_byte(50.0, cfg) == 128
    assert wheel_to_steering_byte(100.0, cfg) == cfg.steer_max
    assert wheel_to_steering_byte(0.0, cfg) == cfg.steer_min

    inv_cfg = RealCarConfig(invert_steering=True)
    assert wheel_to_steering_byte(100.0, inv_cfg) == inv_cfg.steer_min
    assert wheel_to_steering_byte(0.0, inv_cfg) == inv_cfg.steer_max

    assert speed_to_throttle_byte(0.0, cfg) == cfg.throttle_stop
    assert speed_to_throttle_byte(100.0, cfg) == cfg.throttle_max_forward
    assert speed_to_throttle_byte(-25.0, cfg) < cfg.throttle_stop  # Reverse (3-point-turn backup).
    assert speed_to_throttle_byte(-0.0, cfg) == cfg.throttle_stop


def test_video_file_source_reads_and_loops(tmp_path: Path) -> None:
    vid_path = tmp_path / "mini.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 120))
    for i in range(4):
        writer.write(np.full((120, 160, 3), i * 40, dtype=np.uint8))
    writer.release()

    src = VideoFileSource(vid_path, loop=True)
    src.open()
    try:
        assert src.fps == pytest.approx(25.0, abs=0.5)
        frames = [src.read() for _ in range(6)]
        assert all(item is not None for item in frames)
        assert frames[0][0].shape == (120, 160, 3)  # type: ignore[index]
    finally:
        src.close()


def test_sim_source_lifecycle() -> None:
    src = create_source("sim", track="oval")
    assert isinstance(src, SimSource)
    src.open()
    try:
        item = src.read()
        assert item is not None
        frame, _ = item
        assert frame.shape == (360, 640, 3)
        src.send_command(50.0, 60.0)
        tel = src.telemetry()
        assert tel["track"] == "oval"
        assert tel["sim_time"] > 0.0
    finally:
        src.close()


def test_low_delay_video_uses_few_decoder_threads(monkeypatch) -> None:
    import src.car_interface as ci

    opened = []

    class Capture:
        def __init__(self, url, api, params):
            opened.append(list(params))

        def set(self, *_a):
            return True

    monkeypatch.setattr(ci.cv2, "VideoCapture", Capture)
    car = ci.RealRCCarSource(ci.RealCarConfig())
    car._open_capture()
    params = opened[-1]
    assert params[params.index(ci.cv2.CAP_PROP_N_THREADS) + 1] == ci.LOW_DELAY_DECODER_THREADS
    assert 1 < ci.LOW_DELAY_DECODER_THREADS < 8
    assert car.video_mode == "low_delay"

    car.car_config.update(low_delay_video=False)
    car._open_capture()
    assert ci.cv2.CAP_PROP_N_THREADS not in opened[-1]
    assert car.video_mode == "normal"


def test_low_delay_falls_back_when_frames_come_too_slowly(monkeypatch) -> None:
    import time as _time

    import src.car_interface as ci

    class Capture:
        def __init__(self, url, api, params):
            self.low = ci.cv2.CAP_PROP_N_THREADS in params

        def set(self, *_a):
            return True

        def isOpened(self):
            return True

        def read(self):
            _time.sleep(0.15 if self.low else 0.02)  # ~7 vs ~50 frames/s
            return True, ci.np.zeros((360, 640, 3), ci.np.uint8)

        def get(self, _p):
            return 25.0

        def release(self):
            return None

    class Sock:
        def __init__(self, *_a):
            pass

        def sendto(self, *_a):
            pass

        def close(self):
            pass

    monkeypatch.setattr(ci.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(ci.socket, "socket", Sock)
    monkeypatch.setattr(ci, "LOW_DELAY_CHECK_SEC", 0.6)
    car = ci.RealRCCarSource(ci.RealCarConfig())
    car.open()
    try:
        assert car.telemetry()["mode"] == "low_delay"
        deadline = _time.monotonic() + 3.0
        while car.telemetry()["mode"] != "normal" and _time.monotonic() < deadline:
            _time.sleep(0.05)
        assert car.telemetry()["mode"] == "normal"
        assert car.telemetry()["reconnects"] == 1
    finally:
        car.close()


def test_low_delay_falls_back_when_the_stream_gives_no_frame(monkeypatch) -> None:
    import src.car_interface as ci

    modes = []

    class Capture:
        def __init__(self, url, api, params):
            self.low = ci.cv2.CAP_PROP_N_THREADS in params
            modes.append(self.low)

        def set(self, *_a):
            return True

        def isOpened(self):
            return True

        def read(self):
            return (False, None) if self.low else (True, ci.np.zeros((360, 640, 3), ci.np.uint8))

        def get(self, _p):
            return 25.0

        def release(self):
            return None

    class Sock:
        def __init__(self, *_a):
            pass

        def sendto(self, *_a):
            pass

        def close(self):
            pass

    monkeypatch.setattr(ci.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(ci.socket, "socket", Sock)
    car = ci.RealRCCarSource(ci.RealCarConfig())
    car.open()
    try:
        assert modes[:2] == [True, False]
        assert car.telemetry()["mode"] == "normal"
    finally:
        car.close()

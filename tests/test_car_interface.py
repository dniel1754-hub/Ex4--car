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
    assert speed_to_throttle_byte(-25.0, cfg) == cfg.throttle_stop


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

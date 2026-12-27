"""Bird's-eye tracker: follow the dashes, never a border, a chair leg or the floor."""

from __future__ import annotations

import math
from typing import List, Tuple

import cv2
import numpy as np
import pytest

from src.car_interface import RealCarConfig, speed_to_throttle_byte
from src.config import SystemConfig
from src.ground_lane import GroundLaneTracker, _Dash
from src.perception import LaneDetector
from src.simulator import FPVSimulator


@pytest.mark.parametrize("track_name", ["pink_board", "white_board"])
@pytest.mark.parametrize("offset_cm,yaw_deg", [(0.0, 0.0), (2.0, 0.0), (-2.0, 0.0), (0.0, 12.0), (0.0, -12.0)])
def test_path_stays_on_centre_line(track_name: str, offset_cm: float, yaw_deg: float) -> None:
    sim = FPVSimulator(track_name)
    cfg = SystemConfig(wide_entry_cm=0.0)  # The aim point itself, without the wide corner entry.
    found, wrong = 0, 0
    for s in np.linspace(0.0, sim.track.length, 24, endpoint=False):
        x, y, heading = sim.track.pose_at(float(s))
        sim.state.x = x - math.sin(heading) * offset_cm / 100.0
        sim.state.y = y + math.cos(heading) * offset_cm / 100.0
        sim.state.heading = th = heading + math.radians(yaw_deg)
        path = GroundLaneTracker().process(sim.render(), cfg)
        if path is None:
            continue
        found += 1
        right, forward = path.target[0] / 100.0, path.target[1] / 100.0
        wx = sim.state.x + forward * math.cos(th) - right * math.sin(th)
        wy = sim.state.y + forward * math.sin(th) + right * math.cos(th)
        off = float(np.min(np.hypot(sim.track.points[:, 0] - wx, sim.track.points[:, 1] - wy)))
        wrong += off > 0.03  # Borders are 5.6 cm from the centre line
    assert found >= 21
    assert wrong <= 1


def test_blank_board_gives_no_path() -> None:
    frame = np.full((360, 640, 3), 190, dtype=np.uint8)
    assert GroundLaneTracker().process(frame, SystemConfig()) is None


def test_low_speed_is_above_motor_dead_zone_and_zero_is_stop() -> None:
    cfg = RealCarConfig()
    assert speed_to_throttle_byte(0.0, cfg) == cfg.throttle_stop
    assert speed_to_throttle_byte(1.0, cfg) >= cfg.throttle_min_forward
    assert speed_to_throttle_byte(100.0, cfg) == cfg.throttle_max_forward


def test_wider_steering_range_means_tighter_turns_up_to_the_wheel_stop() -> None:
    cfg = RealCarConfig()
    assert (cfg.steer_min, cfg.steer_max) == (38, 218)
    wide = cfg.effective_turn_radius_cm()
    cfg.update(steer_min=64, steer_max=192)
    assert cfg.effective_turn_radius_cm() == pytest.approx(cfg.turn_radius_cm)
    assert wide < 0.75 * cfg.turn_radius_cm
    cfg.update(steer_min=1, steer_max=255)
    assert cfg.effective_turn_radius_cm() == pytest.approx(wide), "no gain past the wheel stop"


BLANK = np.full((360, 640, 3), 190, dtype=np.uint8)


class _Scene:
    """Feeds a tracker with markings given in centimetres instead of an image."""

    def __init__(self, tracker: GroundLaneTracker) -> None:
        tracker._setup(640, 360, SystemConfig())
        self.tracker = tracker
        self.dashes: List[_Dash] = []
        self.border: List[Tuple[float, float]] = []
        tracker._markings = self._markings  # type: ignore[method-assign]

    def _markings(self, _frame: np.ndarray, _cfg: SystemConfig) -> Tuple[List[_Dash], np.ndarray]:
        mask = np.zeros(self.tracker.valid.shape, np.uint8)
        if self.border:
            line = np.array([self.tracker._cell(x, z) for x, z in self.border], dtype=np.int32)
            cv2.polylines(mask, [line.reshape(-1, 1, 2)], False, 1, 5)
        self.tracker._speckle = np.zeros(mask.shape, bool)
        return list(self.dashes), mask


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_corner_steering_does_not_reverse_near_the_dashes(side: float) -> None:
    """Drive 170716: dashes lying across the view were followed backwards just before the loss."""
    tracker = GroundLaneTracker()
    scene = _Scene(tracker)
    # Measured at frame 346: the lane enters on the outside and leaves on the inside of the corner.
    tracker._prev = np.array([(side * x, 9.0 - 0.02 * x * x) for x in np.arange(-7.0, 9.0, 0.5)])
    for step in range(8):
        near = 0.5 * step
        spots = [(-7.6, 6.6 - near), (-0.3, 8.8 - near), (6.8, 7.8 - near)]
        scene.dashes = [_Dash(side * x, z, -side, 0.05, 3.0) for x, z in spots if z > tracker.z_near]
        path = tracker.process(BLANK, SystemConfig())
        if step < 3:
            assert path is not None
        if path is not None:
            assert side * path.curvature > 0.0, f"steering reversed at step {step}"


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_border_fallback_keeps_half_a_lane_on_the_lane_side(side: float) -> None:
    scene = _Scene(GroundLaneTracker())
    border = [(side * 5.5, 4.0), (side * 5.5, 20.0)]
    scene.border = border
    assert scene.tracker.process(BLANK, SystemConfig()) is None, "a border alone must not start a track"

    scene.dashes = [_Dash(0.0, z, 0.0, 1.0, 2.0) for z in (5.0, 9.0, 13.0)]
    path = scene.tracker.process(BLANK, SystemConfig())
    assert path is not None and not path.from_border

    scene.dashes = []
    for _ in range(30):
        path = scene.tracker.process(BLANK, SystemConfig())
        assert path is not None and path.from_border
        assert max(abs(x) for x, _ in path.points) < 0.6
        assert path.points[-1][1] > path.points[0][1] + 5.0, "must keep the driving direction"

    scene.border = []
    assert scene.tracker.process(BLANK, SystemConfig()) is None


def test_border_cue_is_reported() -> None:
    detector = LaneDetector(SystemConfig(line_mode="dark"))
    scene = _Scene(detector._ground)
    scene.border = [(5.5, 4.0), (5.5, 20.0)]
    scene.dashes = [_Dash(0.0, z, 0.0, 1.0, 2.0) for z in (5.0, 9.0, 13.0)]
    assert detector.process(BLANK).source_cue == "dark_center"
    scene.dashes = []
    result = detector.process(BLANK)
    assert result.source_cue == "border_midpoint" and result.detected and result.lost_frames == 0


def test_lost_track_does_not_return_on_floor_specks() -> None:
    def carpet(tracker: GroundLaneTracker, seed: int) -> np.ndarray:
        rng, img = np.random.default_rng(seed), BLANK.copy()
        for _ in range(90):
            x, z = rng.uniform(-14, 14), rng.uniform(tracker.z_near, 26)
            size = 0.9 * tracker.f / z / 2
            cv2.ellipse(img, tracker.to_image(x, z), (int(size), max(1, int(size * SystemConfig().cam_height_cm / z))), 0, 0, 360, (40,) * 3, -1)
        return img

    cfg = SystemConfig()
    fresh, lost = 0, 0
    for seed in range(15):
        tracker = GroundLaneTracker()
        tracker._setup(640, 360, cfg)
        frame = carpet(tracker, seed)
        fresh += tracker.process(frame, cfg) is not None
        tracker.reset()
        tracker._lost, tracker._on_dashes = True, False
        lost += tracker.process(frame, cfg) is not None
    assert fresh >= 10, "the specks should look like dashes, or this test proves nothing"
    # At the measured 3.25 cm camera one sparse random patch (seed 14) has a clean margin and
    # passes; the real carpet and floor in drives 161338 and 165415 give no detection at all.
    assert lost <= 1


def test_dashes_on_the_floor_beside_the_board_are_ignored() -> None:
    """Drives 030701/030824: past a corner the camera saw the grey tile floor, took its specks
    for dashes and steered off the board. Once the board colour is known, they do not count."""
    cfg = SystemConfig()
    sim = FPVSimulator("pink_board")
    tracker = GroundLaneTracker()
    for s in np.linspace(0.0, 0.3, 8):
        sim.state.x, sim.state.y, sim.state.heading = sim.track.pose_at(float(s))
        tracker.process(sim.render(), cfg)
    assert tracker._board_ab is not None, "the board colour is learned while tracking"

    floor = np.full((360, 640, 3), 150, dtype=np.uint8)  # Grey tiles.
    probe = GroundLaneTracker()
    probe._setup(640, 360, cfg)
    for z in np.arange(probe.z_near + 1.0, 24.0, 3.0):
        cv2.line(floor, probe.to_image(-0.5, z), probe.to_image(-0.5, z + 1.5), (40, 40, 40), max(2, int(6 * 10 / z)))
    assert GroundLaneTracker().process(floor, cfg) is not None, "without a colour the marks pass for dashes"
    for _ in range(3):
        path = tracker.process(floor, cfg)
        assert path is None or path.from_border


def test_lost_track_returns_on_the_real_lane() -> None:
    found = 0
    sim = FPVSimulator("pink_board")
    for s in np.linspace(0.0, sim.track.length, 24, endpoint=False):
        sim.state.x, sim.state.y, sim.state.heading = sim.track.pose_at(float(s))
        tracker = GroundLaneTracker()
        tracker._lost, tracker._on_dashes = True, False
        found += tracker.process(sim.render(), SystemConfig()) is not None
    assert found >= 18


def test_wide_entry_aims_outside_before_a_sharp_corner_only() -> None:
    from src.ground_lane import _outside_shift

    straight = np.column_stack((np.zeros(40), np.arange(40) * 0.5))
    assert np.array_equal(_outside_shift(straight, 3.0), straight)
    # Straight for 12 cm, then a tight right turn: aim left (negative x) before it.
    a = np.linspace(0, math.pi / 2, 30)
    corner = np.vstack((straight[:25], np.column_stack((6 - 6 * np.cos(a), 12 + 6 * np.sin(a)))))
    shifted = _outside_shift(corner, 3.0)
    assert np.allclose(shifted[:, 0] - corner[:, 0], -3.0)
    mirrored = corner * [-1, 1]
    assert np.allclose(_outside_shift(mirrored, 3.0)[:, 0] - mirrored[:, 0], 3.0)
    # The shift fades out once the corner is close, so the car turns in on time.
    near = corner[24:] - corner[24]  # The corner starts right here.
    assert abs((_outside_shift(near, 3.0) - near)[0, 0]) < 1.0
    assert np.array_equal(_outside_shift(corner, 0.0), corner)


def test_white_line_mode_drives_the_course_mat_with_the_real_car() -> None:
    """Race-day fallback: the white-dashed mat, about twice the boards' scale, with the real
    car (size, delay, speed, turn radius). It must stay in its lane past curbs and stripes."""
    from dataclasses import replace

    import src.simulator.sim as sim_mod
    from src.controller import PIDController

    sim_cfg = replace(sim_mod.real_board_config(sim_mod.SimConfig(seed=5)), road_half_width_m=0.12,
                      px_per_m=500, departure_threshold_m=0.09, respawn_threshold_m=0.18)
    sim = FPVSimulator("course_mat", config=sim_cfg)
    step = sim.car.step
    sim.car.step = lambda st, w, sp, dt: step(st, w, sim_mod._real_car_speed(sp), dt)
    cfg = SystemConfig(line_mode="white", ground_white=True, mat_scale=2.0, min_speed=36, max_speed=100)
    detector, controller = LaneDetector(cfg), PIDController(cfg)
    lost, worst = 0, 0.0
    for _ in range(30 * 25):
        r = detector.process(sim.render())
        u = controller.compute(r, dt=1 / 30)
        sim.step(u.wheel, u.speed)
        lost += not r.detected
        worst = max(worst, abs(sim._true_d))
    assert r.active_line_mode == "white"
    assert sim.progress_m > 3.0
    assert sim.departures == 0 and sim.respawns == 0
    assert worst < 0.07
    assert lost < 30

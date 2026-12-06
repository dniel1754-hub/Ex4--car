"""Lightweight custom FPV simulator package."""

from src.simulator.sim import FPVSimulator, SimConfig
from src.simulator.track import TRACK_PRESETS, Track

__all__ = ["FPVSimulator", "SimConfig", "Track", "TRACK_PRESETS"]

"""Version of the car software, shown in the app header and on every overlay frame.

2.0  27.12.2026  Bird's-eye lane tracker for the real car, white-line mat mode.
2.1  27.12.2026  3-point-turn backup in hairpins (start-car-reverse.cmd).
2.2  27.12.2026  Backup at full reverse power; recordings log reverse; version shown.
2.3  27.12.2026  A lost lane gets up to 3 backup-and-retry rounds before the failsafe stop;
                 race copy (run-car) drives the centre line: wide entry 0 (user idea, same laps
                 in simulation, steadier straights).
"""

VERSION = "2.3"

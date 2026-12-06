"""Closed-loop FPV simulator runner (Gate 0 — Part 2).

Runs the exact same ``LaneDetector`` and ``PIDController`` modules inside the
custom lightweight FPV simulator and optionally exports ``original.mp4``,
``overlay.mp4``, and ``commands.csv`` at the simulator frame rate.

Usage:
    python run_sim.py --track course_mat --duration 60
    python run_sim.py --track oval --show --realtime
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from src.config import SystemConfig
from src.controller import PIDController
from src.perception import LaneDetector, draw_overlay
from src.recorder import RaceRecorder, RecordingSummary, make_session_dir
from src.simulator import FPVSimulator, SimConfig, TRACK_PRESETS


def run_closed_loop(
    track: str = "course_mat",
    duration_s: float = 60.0,
    config: Optional[SystemConfig] = None,
    sim_config: Optional[SimConfig] = None,
    mirror: bool = False,
    record: bool = True,
    output_dir: Optional[str | Path] = None,
    show: bool = False,
    realtime: bool = False,
) -> Dict[str, Any]:
    """Run autonomous perception + PID control inside ``FPVSimulator``."""
    cfg = config if config is not None else SystemConfig()
    scfg = sim_config if sim_config is not None else SimConfig()

    sim = FPVSimulator(track=track, mirror=mirror, config=scfg)
    detector = LaneDetector(cfg)
    controller = PIDController(cfg)

    total_frames = max(1, int(round(float(duration_s) * scfg.fps)))
    dt = sim.dt

    recorder: Optional[RaceRecorder] = None
    summary: Optional[RecordingSummary] = None
    if record:
        target_dir = (
            Path(output_dir)
            if output_dir is not None
            else make_session_dir(cfg.recordings_dir, prefix=f"sim_{track}")
        )
        recorder = RaceRecorder(target_dir, fps=scfg.fps, frame_size=(scfg.width, scfg.height))

    latencies_ms: List[float] = []
    abs_true_cte: List[float] = []
    abs_perc_err: List[float] = []
    wheels: List[float] = []
    speeds: List[float] = []
    failsafe_frames = 0
    frames_run = 0
    window_name = f"FPV Simulator — {track}" + (" (mirrored)" if mirror else "")

    try:
        for idx in range(total_frames):
            loop_start = time.perf_counter()
            frame = sim.render()
            tel_before = sim.telemetry()

            proc_start = time.perf_counter()
            perception = detector.process(frame)
            cmd = controller.compute(perception, dt=dt, frame_age_sec=0.0, enabled=True)
            instant_fps = 1000.0 / max(0.1, (time.perf_counter() - proc_start) * 1000.0)
            overlay = draw_overlay(
                frame=frame,
                perception=perception,
                wheel=cmd.wheel,
                speed=cmd.speed,
                status=cmd.status,
                failsafe_active=cmd.failsafe_active,
                failsafe_reason=cmd.failsafe_reason,
                fps=min(instant_fps, 999.0),
                config=cfg,
            )
            _draw_lap_hud(overlay, tel_before["lap_count"], tel_before["best_lap"], tel_before["sim_time"])
            proc_ms = (time.perf_counter() - proc_start) * 1000.0

            if recorder is not None:
                recorder.write_frame(
                    original_frame=frame,
                    overlay_frame=overlay,
                    wheel=cmd.wheel,
                    speed=cmd.speed,
                    timestamp_sec=idx * dt,
                )

            sim.step(cmd.wheel, cmd.speed)
            tel_after = sim.telemetry()

            latencies_ms.append(proc_ms)
            abs_true_cte.append(abs(float(tel_after["true_cte_norm"])))
            if perception.has_estimate and not cmd.failsafe_active:
                abs_perc_err.append(abs(perception.error))
            wheels.append(cmd.wheel)
            speeds.append(cmd.speed)
            if cmd.failsafe_active:
                failsafe_frames += 1
            frames_run += 1

            if show:
                cv2.imshow(window_name, overlay)
                wait_ms = 1
                if realtime:
                    elapsed = time.perf_counter() - loop_start
                    wait_ms = max(1, int(round(max(0.001, dt - elapsed) * 1000.0)))
                key = cv2.waitKey(wait_ms) & 0xFF
                if key in (ord("q"), 27):
                    break
            elif realtime:
                elapsed = time.perf_counter() - loop_start
                if elapsed < dt:
                    time.sleep(dt - elapsed)
    except KeyboardInterrupt:
        print("\n[INFO] Simulation interrupted — finalizing recordings...")
    finally:
        if recorder is not None:
            summary = recorder.close()
        if show:
            cv2.destroyAllWindows()

    final_tel = sim.telemetry()
    lat_arr = np.array(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
    mean_ms = float(lat_arr.mean())
    p95_ms = float(np.percentile(lat_arr, 95))
    eff_fps = (1000.0 / mean_ms) if mean_ms > 0 else 0.0

    return {
        "track": track,
        "mirror": mirror,
        "track_length_m": sim.track.length,
        "duration_s": float(duration_s),
        "frames": frames_run,
        "laps": final_tel["lap_count"],
        "lap_times": final_tel["lap_times"],
        "best_lap": final_tel["best_lap"],
        "mean_lap": float(np.mean(final_tel["lap_times"])) if final_tel["lap_times"] else None,
        "departures": final_tel["departures"],
        "respawns": final_tel["respawns"],
        "mean_abs_true_cte": float(np.mean(abs_true_cte)) if abs_true_cte else 0.0,
        "mean_abs_perceived_cte": float(np.mean(abs_perc_err)) if abs_perc_err else 0.0,
        "mean_latency_ms": mean_ms,
        "p95_latency_ms": p95_ms,
        "effective_fps": eff_fps,
        "meets_nfr01": mean_ms < 33.0,
        "failsafe_frames": failsafe_frames,
        "wheel_min": float(min(wheels)) if wheels else 50.0,
        "wheel_max": float(max(wheels)) if wheels else 50.0,
        "speed_min": float(min(speeds)) if speeds else 0.0,
        "speed_max": float(max(speeds)) if speeds else 0.0,
        "recording": summary.to_dict() if summary is not None else None,
    }


def _draw_lap_hud(
    img: np.ndarray, lap_count: int, best_lap: Optional[float], sim_time: float
) -> None:
    """Draw a compact lap/timer indicator below the status badge."""
    best_txt = f"{best_lap:.1f}s" if best_lap is not None else "--"
    txt = f"Lap: {lap_count}  Best: {best_txt}  t={sim_time:.1f}s"
    h, w = img.shape[:2]
    scale = max(0.45, min(0.9, w / 640.0)) * 0.52
    cv2.putText(img, txt, (12, int(48 * (w / 640.0))), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.putText(img, txt, (12, int(48 * (w / 640.0))), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 240, 240), 1, cv2.LINE_AA)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run closed-loop autonomous driving in the custom FPV simulator.")
    p.add_argument("--track", default="course_mat", choices=TRACK_PRESETS, help="Track layout preset")
    p.add_argument("--mirror", action="store_true", help="Reverse driving direction around the track")
    p.add_argument("--duration", type=float, default=60.0, help="Simulated race duration in seconds")
    p.add_argument("--output", "-o", default=None, help="Output recording folder")
    p.add_argument("--no-record", action="store_true", help="Disable recording output files")
    p.add_argument("--show", action="store_true", help="Show live preview window (q to quit)")
    p.add_argument("--realtime", action="store_true", help="Pace simulation to real-time FPS")
    p.add_argument("--debug", action="store_true", help="Show debug ROI/centroids/mask overlay")
    p.add_argument("--config", default=None, help="Optional SystemConfig JSON path")
    p.add_argument("--kp", type=float, default=None, help="Override Kp")
    p.add_argument("--kd", type=float, default=None, help="Override Kd")
    p.add_argument("--max-speed", type=float, default=None, help="Override max_speed %%")
    return p


def _print_report(stats: Dict[str, Any]) -> None:
    best_txt = f"{stats['best_lap']:.2f}s" if stats["best_lap"] is not None else "N/A"
    nfr_tag = "PASS (< 33 ms)" if stats["meets_nfr01"] else "WARN (>= 33 ms)"
    print("\n=== FPV Closed-Loop Simulation Summary ===")
    print(f"Track          : {stats['track']} ({'mirrored' if stats['mirror'] else 'normal'}, "
          f"length={stats['track_length_m']:.2f} m)")
    print(f"Duration       : {stats['duration_s']:.1f}s ({stats['frames']} frames)")
    print(f"Laps Completed : {stats['laps']} | Best Lap: {best_txt}")
    print(f"Safety         : {stats['departures']} lane departures | {stats['respawns']} respawns | "
          f"{stats['failsafe_frames']} failsafe frames")
    print(f"Mean |CTE|     : true={stats['mean_abs_true_cte']:.3f} (norm) | "
          f"perceived={stats['mean_abs_perceived_cte']:.3f}")
    print(f"Latency        : mean {stats['mean_latency_ms']:.2f} ms | "
          f"p95 {stats['p95_latency_ms']:.2f} ms [{nfr_tag}] ({stats['effective_fps']:.1f} FPS)")
    rec = stats["recording"]
    if rec is not None:
        print("\nSaved Synchronized Artifacts:")
        print(f"  1. {rec['original_path']}")
        print(f"  2. {rec['overlay_path']}")
        print(f"  3. {rec['csv_path']}")


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = SystemConfig.load_json(args.config) if args.config else SystemConfig()
    overrides = {
        "draw_debug": True if args.debug else None,
        "kp": args.kp,
        "kd": args.kd,
        "max_speed": args.max_speed,
    }
    cfg.update(**{k: v for k, v in overrides.items() if v is not None})

    stats = run_closed_loop(
        track=args.track,
        duration_s=args.duration,
        config=cfg,
        mirror=args.mirror,
        record=not args.no_record,
        output_dir=args.output,
        show=args.show,
        realtime=args.realtime,
    )
    _print_report(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

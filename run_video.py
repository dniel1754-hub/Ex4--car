"""CLI runner for processing real FPV videos (Gate 0 — Part 1).

Reads an input FPV video file, detects the white dashed lane center in real
time, computes autonomous Wheel % and Speed % commands via PID + adaptive speed
with Failsafe, and records synchronized ``original.mp4``, ``overlay.mp4``, and
``commands.csv`` at the original video frame rate.

Usage:
    python run_video.py --input path/to/fpv_video.mp4
    python run_video.py --input path/to/fpv_video.mp4 --show --realtime --debug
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


def process_video(
    input_path: str | Path,
    output_dir: Optional[str | Path] = None,
    config: Optional[SystemConfig] = None,
    record: bool = True,
    show: bool = False,
    realtime: bool = False,
    max_frames: Optional[int] = None,
) -> Dict[str, Any]:
    """Run perception + control + optional synchronized recording on a video file."""
    src_path = Path(input_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Input video not found: {src_path}")

    cfg = config if config is not None else SystemConfig()
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {src_path}")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if raw_fps <= 1.0 or raw_fps > 240.0:
        fps = 30.0
        print(f"[WARN] Invalid source FPS metadata ({raw_fps:.2f}); defaulting to {fps:.1f} FPS.")
    else:
        fps = raw_fps

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dt = 1.0 / fps

    detector = LaneDetector(cfg)
    controller = PIDController(cfg)

    recorder: Optional[RaceRecorder] = None
    summary: Optional[RecordingSummary] = None
    if record:
        target_dir = (
            Path(output_dir)
            if output_dir is not None
            else make_session_dir(cfg.recordings_dir, prefix=src_path.stem)
        )
        # Wait to initialize recorder until first valid frame confirms (w, h).
        recorder_target: Optional[Path] = target_dir
    else:
        recorder_target = None

    latencies_ms: List[float] = []
    abs_errors: List[float] = []
    wheels: List[float] = []
    speeds: List[float] = []
    detected_frames = 0
    memory_frames = 0
    failsafe_frames = 0
    frame_idx = 0
    window_name = f"FPV Autonomous Control — {src_path.name}"

    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break

            loop_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if recorder_target is not None and recorder is None:
                fh, fw = frame.shape[:2]
                width, height = fw, fh
                recorder = RaceRecorder(recorder_target, fps=fps, frame_size=(fw, fh))

            # Full per-frame processing budget: perception + control + overlay (NFR-01 < 33 ms).
            proc_start = time.perf_counter()
            perception = detector.process(frame)
            cmd = controller.compute(perception, dt=dt, frame_age_sec=0.0, enabled=True)
            instant_fps = (
                1000.0 / max(0.1, (time.perf_counter() - proc_start) * 1000.0)
            )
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
            proc_ms = (time.perf_counter() - proc_start) * 1000.0

            if recorder is not None:
                recorder.write_frame(
                    original_frame=frame,
                    overlay_frame=overlay,
                    wheel=cmd.wheel,
                    speed=cmd.speed,
                    timestamp_sec=frame_idx / fps,
                )

            latencies_ms.append(proc_ms)
            wheels.append(cmd.wheel)
            speeds.append(cmd.speed)
            if perception.has_estimate and not cmd.failsafe_active:
                abs_errors.append(abs(perception.error))
            if cmd.failsafe_active:
                failsafe_frames += 1
            elif perception.detected:
                detected_frames += 1
            elif perception.used_memory:
                memory_frames += 1

            frame_idx += 1

            if show:
                cv2.imshow(window_name, overlay)
                wait_ms = 1
                if realtime:
                    elapsed = time.perf_counter() - loop_start
                    remaining = max(0.001, dt - elapsed)
                    wait_ms = max(1, int(round(remaining * 1000.0)))
                key = cv2.waitKey(wait_ms) & 0xFF
                if key in (ord("q"), 27):
                    print("[INFO] Playback stopped by user.")
                    break
            elif realtime:
                elapsed = time.perf_counter() - loop_start
                if elapsed < dt:
                    time.sleep(dt - elapsed)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user — finalizing recordings safely...")
    finally:
        cap.release()
        if recorder is not None:
            summary = recorder.close()
        if show:
            cv2.destroyAllWindows()

    lat_arr = np.array(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
    mean_ms = float(lat_arr.mean())
    p95_ms = float(np.percentile(lat_arr, 95))
    max_ms = float(lat_arr.max())
    eff_fps = (1000.0 / mean_ms) if mean_ms > 0 else 0.0

    return {
        "input_path": str(src_path),
        "width": width,
        "height": height,
        "source_fps": fps,
        "frames_processed": frame_idx,
        "mean_latency_ms": mean_ms,
        "p95_latency_ms": p95_ms,
        "max_latency_ms": max_ms,
        "effective_fps": eff_fps,
        "meets_nfr01": mean_ms < 33.0,
        "detected_frames": detected_frames,
        "memory_frames": memory_frames,
        "failsafe_frames": failsafe_frames,
        "detection_rate_pct": (100.0 * detected_frames / frame_idx) if frame_idx else 0.0,
        "mean_abs_cte": float(np.mean(abs_errors)) if abs_errors else 0.0,
        "wheel_min": float(min(wheels)) if wheels else 50.0,
        "wheel_max": float(max(wheels)) if wheels else 50.0,
        "speed_min": float(min(speeds)) if speeds else 0.0,
        "speed_max": float(max(speeds)) if speeds else 0.0,
        "recording": summary.to_dict() if summary is not None else None,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Process an FPV RC car video with real-time lane overlay and control telemetry."
    )
    p.add_argument("--input", "-i", required=True, help="Path to input FPV video (.mp4/.avi/.mov)")
    p.add_argument("--output", "-o", default=None, help="Output folder (default: recordings/<name>_<ts>)")
    p.add_argument("--config", default=None, help="Optional JSON file with SystemConfig parameters")
    p.add_argument("--show", action="store_true", help="Display live overlay preview window (press q to quit)")
    p.add_argument("--debug", action="store_true", help="Show ROI line, slice centroids & HSV mask inset")
    p.add_argument("--realtime", action="store_true", help="Pace execution to the original video FPS")
    p.add_argument("--no-record", action="store_true", help="Skip saving original.mp4, overlay.mp4 & commands.csv")
    p.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (optional)")

    # Quick live-tuning parameter overrides
    p.add_argument("--roi-top", type=float, default=None, help="Top of ROI as fraction of height (e.g. 0.52)")
    p.add_argument("--white-v-min", type=int, default=None, help="HSV minimum brightness for white line (0-255)")
    p.add_argument("--white-s-max", type=int, default=None, help="HSV maximum saturation for white line (0-255)")
    p.add_argument("--line-mode", choices=["auto", "white", "dark"], default=None, help="Center-line color mode")
    p.add_argument("--dark-v-max", type=int, default=None, help="Max brightness V for black lines on bright boards")
    p.add_argument("--ema-alpha", type=float, default=None, help="EMA smoothing factor alpha (0.05-1.0)")
    p.add_argument("--lookahead", type=float, default=None, help="Lookahead ratio inside ROI (0.05-0.95)")
    p.add_argument("--kp", type=float, default=None, help="PID proportional gain Kp")
    p.add_argument("--ki", type=float, default=None, help="PID integral gain Ki")
    p.add_argument("--kd", type=float, default=None, help="PID derivative gain Kd")
    p.add_argument("--min-speed", type=float, default=None, help="Minimum adaptive speed %% (0-100)")
    p.add_argument("--max-speed", type=float, default=None, help="Maximum adaptive speed %% (0-100)")
    p.add_argument("--k-speed", type=float, default=None, help="Speed reduction factor per |CTE|")
    return p


def _print_report(stats: Dict[str, Any]) -> None:
    nfr_tag = "PASS (< 33 ms)" if stats["meets_nfr01"] else "WARN (>= 33 ms)"
    total = max(1, stats["frames_processed"])
    mem_pct = 100.0 * stats["memory_frames"] / total
    fs_pct = 100.0 * stats["failsafe_frames"] / total

    print("\n=== FPV Video Processing Summary ===")
    print(f"Input          : {stats['input_path']}")
    print(f"Video Format   : {stats['width']}x{stats['height']} @ {stats['source_fps']:.2f} FPS "
          f"({stats['frames_processed']} frames)")
    print(f"Latency        : mean {stats['mean_latency_ms']:.2f} ms | "
          f"p95 {stats['p95_latency_ms']:.2f} ms | max {stats['max_latency_ms']:.2f} ms  [{nfr_tag}]")
    print(f"Throughput     : {stats['effective_fps']:.1f} FPS (CPU)")
    print(f"Lane Detection : {stats['detection_rate_pct']:.1f}% fresh | "
          f"{mem_pct:.1f}% memory hold | {fs_pct:.1f}% failsafe")
    print(f"Mean |CTE|     : {stats['mean_abs_cte']:.3f} (normalized [-1, 1])")
    print(f"Wheel Range    : {stats['wheel_min']:.1f}% .. {stats['wheel_max']:.1f}%")
    print(f"Speed Range    : {stats['speed_min']:.1f}% .. {stats['speed_max']:.1f}%")

    rec = stats["recording"]
    if rec is not None:
        print("\nSaved Synchronized Artifacts:")
        print(f"  1. {rec['original_path']}")
        print(f"  2. {rec['overlay_path']}")
        print(f"  3. {rec['csv_path']}")
        print(f"  ({rec['frame_count']} frames @ {rec['fps']:.2f} FPS, codec={rec['codec']})")


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = SystemConfig.load_json(args.config) if args.config else SystemConfig()

    overrides = {
        "draw_debug": True if args.debug else None,
        "roi_top_ratio": args.roi_top,
        "white_v_min": args.white_v_min,
        "white_s_max": args.white_s_max,
        "line_mode": args.line_mode,
        "dark_v_max": args.dark_v_max,
        "ema_alpha": args.ema_alpha,
        "lookahead_ratio": args.lookahead,
        "kp": args.kp,
        "ki": args.ki,
        "kd": args.kd,
        "min_speed": args.min_speed,
        "max_speed": args.max_speed,
        "k_speed": args.k_speed,
    }
    cfg.update(**{k: v for k, v in overrides.items() if v is not None})

    try:
        stats = process_video(
            input_path=args.input,
            output_dir=args.output,
            config=cfg,
            record=not args.no_record,
            show=args.show,
            realtime=args.realtime,
            max_frames=args.max_frames,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    _print_report(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

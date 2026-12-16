"""Automated benchmark and simulator parameter-tuning script.

Usage:
    python -m tests.benchmark
    python -m tests.benchmark --tune --trials 20 --track course_mat --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from run_sim import run_closed_loop
from run_video import process_video
from src.config import SystemConfig
from src.simulator import TRACK_PRESETS

VIDEOS_DIR = Path(__file__).resolve().parents[1] / "videos"


def run_sim_benchmark(
    config: Optional[SystemConfig] = None, duration_s: float = 60.0
) -> List[Dict[str, Any]]:
    """Run closed-loop benchmark across all simulator presets + mirrored classroom tracks."""
    runs = [(name, False) for name in TRACK_PRESETS] + [
        ("course_mat", True),
        ("pink_board", True),
        ("white_board", True),
    ]
    results: List[Dict[str, Any]] = []
    for name, mirror in runs:
        cfg = config.snapshot() if config is not None else SystemConfig()
        stats = run_closed_loop(track=name, mirror=mirror, duration_s=duration_s, config=cfg, record=False)
        passed = (
            stats["meets_nfr01"]
            and stats["laps"] >= 1
            and stats["best_lap"] is not None
            and stats["best_lap"] < 60.0
            and stats["departures"] == 0
        )
        results.append(
            {
                "label": f"{name}{'_mirror' if mirror else ''}",
                "track": name,
                "mirror": mirror,
                "duration_s": duration_s,
                "laps": stats["laps"],
                "best_lap": stats["best_lap"],
                "mean_lap": stats["mean_lap"],
                "departures": stats["departures"],
                "respawns": stats["respawns"],
                "mean_abs_true_cte": stats["mean_abs_true_cte"],
                "mean_abs_perceived_cte": stats["mean_abs_perceived_cte"],
                "mean_latency_ms": stats["mean_latency_ms"],
                "p95_latency_ms": stats["p95_latency_ms"],
                "effective_fps": stats["effective_fps"],
                "failsafe_frames": stats["failsafe_frames"],
                "pass": passed,
            }
        )
    return results


def run_video_benchmark(
    video_paths: List[Path], config: Optional[SystemConfig] = None
) -> List[Dict[str, Any]]:
    """Benchmark perception & control replay on real FPV videos."""
    results: List[Dict[str, Any]] = []
    for path in video_paths:
        cfg = config.snapshot() if config is not None else SystemConfig()
        stats = process_video(path, config=cfg, record=False)
        total = max(1, stats["frames_processed"])
        results.append(
            {
                "file": path.name,
                "width": stats["width"],
                "height": stats["height"],
                "source_fps": stats["source_fps"],
                "frames": stats["frames_processed"],
                "mean_latency_ms": stats["mean_latency_ms"],
                "p95_latency_ms": stats["p95_latency_ms"],
                "effective_fps": stats["effective_fps"],
                "detection_pct": stats["detection_rate_pct"],
                "memory_pct": 100.0 * stats["memory_frames"] / total,
                "failsafe_pct": 100.0 * stats["failsafe_frames"] / total,
                "mean_abs_cte": stats["mean_abs_cte"],
                "pass": stats["meets_nfr01"],
            }
        )
    return results


def format_markdown_report(
    sim_rows: List[Dict[str, Any]], video_rows: List[Dict[str, Any]]
) -> str:
    """Format simulator and real-video benchmark tables in GitHub Markdown."""
    lines = ["# 📊 Benchmark Report", ""]
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## 1. Closed-Loop Simulator Benchmark (60 s per track)")
    lines.append("")
    lines.append("| Track | Laps | Best Lap | Mean Lap | Departures | Mean |True CTE| | Mean |Perceived e| | Latency (mean / p95) | FPS | Result |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in sim_rows:
        best = f"{r['best_lap']:.2f}s" if r["best_lap"] is not None else "N/A"
        mean_l = f"{r['mean_lap']:.2f}s" if r["mean_lap"] is not None else "N/A"
        res = "PASS" if r["pass"] else "FAIL"
        lines.append(
            f"| `{r['label']}` | {r['laps']} | {best} | {mean_l} | {r['departures']} | "
            f"{r['mean_abs_true_cte']:.3f} | {r['mean_abs_perceived_cte']:.3f} | "
            f"{r['mean_latency_ms']:.2f} / {r['p95_latency_ms']:.2f} ms | "
            f"{r['effective_fps']:.1f} | **{res}** |"
        )

    lines.append("")
    lines.append("## 2. Real FPV Video Replay Benchmark")
    lines.append("")
    if not video_rows:
        lines.append("_No `.mp4` videos found in `videos/`._")
    else:
        lines.append("| Video | Resolution @ FPS | Frames | Fresh / Mem / Failsafe | Mean |e| | Latency (mean / p95) | CPU FPS | Result |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for v in video_rows:
            res = "PASS" if v["pass"] else "FAIL"
            lines.append(
                f"| `{v['file']}` | {v['width']}x{v['height']} @ {v['source_fps']:.2f} | "
                f"{v['frames']} | {v['detection_pct']:.1f}% / {v['memory_pct']:.1f}% / {v['failsafe_pct']:.1f}% | "
                f"{v['mean_abs_cte']:.3f} | {v['mean_latency_ms']:.2f} / {v['p95_latency_ms']:.2f} ms | "
                f"{v['effective_fps']:.1f} | **{res}** |"
            )
    lines.append("")
    return "\n".join(lines)


def run_random_search_tune(
    track: str = "course_mat",
    trials: int = 20,
    seed: int = 0,
    duration_s: float = 30.0,
    out_path: Path = Path("configs/sim_tuned.json"),
) -> Dict[str, Any]:
    """Seeded random search optimizing laps, zero departures, and low CTE."""
    rng = np.random.default_rng(seed)
    best_score = -1e9
    best_cfg: Optional[SystemConfig] = None
    trial_logs: List[Dict[str, Any]] = []

    print(f"\n=== Auto-Tuning on '{track}' ({trials} trials x {duration_s:.0f}s, seed={seed}) ===")
    print("Trial |   Kp |   Kd | MaxSpd | K_spd | Look | Laps | Dep | MeanCTE |  Score")
    print("-" * 76)

    for idx in range(trials):
        cfg = SystemConfig()
        # Trial 0 evaluates the baseline defaults before random exploration.
        if idx > 0:
            cfg.update(
                kp=round(float(rng.uniform(0.4, 1.6)), 3),
                kd=round(float(rng.uniform(0.0, 0.4)), 3),
                max_speed=round(float(rng.uniform(40.0, 95.0)), 1),
                k_speed=round(float(rng.uniform(20.0, 80.0)), 1),
                lookahead_ratio=round(float(rng.uniform(0.30, 0.60)), 3),
            )

        stats = run_closed_loop(track=track, duration_s=duration_s, config=cfg, record=False)
        score = (
            float(stats["laps"])
            - 10.0 * float(stats["departures"])
            - 0.5 * float(stats["mean_abs_true_cte"])
        )
        trial_logs.append(
            {
                "trial": idx,
                "kp": cfg.kp,
                "kd": cfg.kd,
                "max_speed": cfg.max_speed,
                "k_speed": cfg.k_speed,
                "lookahead_ratio": cfg.lookahead_ratio,
                "laps": stats["laps"],
                "departures": stats["departures"],
                "mean_abs_true_cte": stats["mean_abs_true_cte"],
                "score": score,
            }
        )
        print(
            f"{idx:5d} | {cfg.kp:4.2f} | {cfg.kd:4.2f} | {cfg.max_speed:6.1f} | "
            f"{cfg.k_speed:5.1f} | {cfg.lookahead_ratio:4.2f} | {stats['laps']:4d} | "
            f"{stats['departures']:3d} | {stats['mean_abs_true_cte']:7.3f} | {score:6.2f}"
        )
        if score > best_score:
            best_score = score
            best_cfg = cfg

    assert best_cfg is not None
    saved = best_cfg.save_json(out_path)
    print(f"\nBest score={best_score:.2f} saved to {saved}")
    return {"best_score": best_score, "saved_path": str(saved), "trials": trial_logs}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Benchmark & tune autonomous FPV driving pipeline.")
    p.add_argument("--config", default=None, help="Optional SystemConfig JSON path")
    p.add_argument("--duration", type=float, default=60.0, help="Sim duration per track (seconds)")
    p.add_argument("--videos", nargs="*", default=None, help="Explicit video paths (default: videos/*.mp4)")
    p.add_argument("--tune", action="store_true", help="Run seeded random-search parameter tuning")
    p.add_argument("--trials", type=int, default=20, help="Number of tuning trials")
    p.add_argument("--track", default="course_mat", choices=TRACK_PRESETS, help="Track for --tune")
    p.add_argument("--seed", type=int, default=0, help="Random seed for --tune")
    args = p.parse_args(argv)

    cfg = SystemConfig.load_json(args.config) if args.config else SystemConfig()

    if args.tune:
        run_random_search_tune(track=args.track, trials=args.trials, seed=args.seed)
        return 0

    sim_rows = run_sim_benchmark(config=cfg, duration_s=args.duration)
    video_paths = (
        [Path(v) for v in args.videos]
        if args.videos is not None
        else (sorted(VIDEOS_DIR.glob("*.mp4")) if VIDEOS_DIR.is_dir() else [])
    )
    video_rows = run_video_benchmark(video_paths, config=cfg)

    md = format_markdown_report(sim_rows, video_rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(cfg.recordings_dir) / f"benchmark_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark.md").write_text(md, encoding="utf-8")
    (out_dir / "benchmark.json").write_text(
        json.dumps({"sim": sim_rows, "video": video_rows}, indent=2), encoding="utf-8"
    )

    print("\n" + md)
    print(f"Saved benchmark artifacts to: {out_dir}")

    all_pass = all(r["pass"] for r in sim_rows) and all(v["pass"] for v in video_rows)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

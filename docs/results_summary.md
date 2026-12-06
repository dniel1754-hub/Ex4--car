# 📈 Results Summary & Race Report

**Project:** Ex4 — The Amazing Race: Autonomous FPV Mini RC Car  
**Date:** 2026-12-06  
**Environment:** Windows (Laptop CPU) · Python `3.15.0` · OpenCV `5.1.0.95` · NumPy `2.5.5` · FastAPI `0.165.1`

---

## 1. Automated Verification Summary
- **Test Suite (`python -m pytest -q`):** **30 passed** in `7.88 s` (covering perception, PID/adaptive speed/failsafe, synchronized recorder, simulator geometry & closed-loop driving, car packet protocol, and FastAPI endpoints + MJPEG stream).
- **Benchmark Report Artifact:** `recordings/benchmark_20261206_113521/benchmark.md` (`benchmark.json`).

---

## 2. Closed-Loop Simulator Benchmark (60 s per track, default `SystemConfig`)

| Track | Laps (in 60 s) | Best Lap | Mean Lap | Departures | Mean \|True CTE\| | Mean \|Perceived e\| | Latency (mean / p95) | CPU FPS | Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `course_mat` | **5** | 10.33 s | 10.41 s | **0** | 0.166 | 0.240 | 4.19 / 5.94 ms | 238.4 | **PASS** |
| `oval` | **6** | 9.70 s | 9.74 s | **0** | 0.167 | 0.243 | 3.81 / 5.36 ms | 262.8 | **PASS** |
| `wavy` | **6** | 8.90 s | 8.98 s | **0** | 0.167 | 0.244 | 3.93 / 5.68 ms | 254.7 | **PASS** |
| `course_mat_mirror` | **5** | 10.37 s | 10.39 s | **0** | 0.165 | 0.234 | 4.76 / 8.13 ms | 210.1 | **PASS** |

*Every preset completes 5–6 clean laps in 60 seconds with zero lane departures and ~4–5 ms per-frame processing latency (well under the `33 ms` / `30 FPS` requirement `NFR-01`).*

---

## 3. Real FPV Video Replay Benchmark

| Video | Resolution @ FPS | Frames | Fresh / Memory / Failsafe | Mean \|e\| | Latency (mean / p95) | CPU FPS | Latency Check |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `20260629103348.mp4` | 1920×1080 @ 25.02 | 1505 | 91.6% / 5.1% / 3.3% | 0.336 | 10.31 / 14.87 ms | 97.0 | **PASS (< 33 ms)** |

> [!NOTE]
> `videos/20260629103348.mp4` comes from the course starter repository (`naomital/my-car-control`) and shows manual driving on a **plain grey lab floor without racing-mat lane markings**. It validates real-car 1080p video decoding, `proc_width=640` downscaling (`10.31 ms` mean latency / `97.0 FPS`), and robustness; its detection percentage reflects floor seams/glare rather than dashed-line lane accuracy. Add racing-mat FPV videos from the course Drive folders into `videos/` and re-run `python -m tests.benchmark` to record mat-specific lane metrics below.

---

## 4. Physical RC Car Races & Live Classroom Demo *(To Be Filled During Track Sessions)*

| Race # | Date | Track Layout | Laps in 60 s | Best Lap (s) | Lane Departures | Recording Folder (`recordings/...`) | Notes / Tuning Applied |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| 1 | | | | | | | |
| 2 | | | | | | | |
| 3 | | | | | | | |
| **Official Demo** | | | | | | | |

- **Live Classroom Demo Video Link:** `<add YouTube / Google Drive link here>`

---

## 5. Conclusions, Lessons Learned & Future Work

### Conclusions
- **Classic Hybrid CV Beats Heavy ML for Gate 0 & Track Changes:** Combining lower-ROI HSV filtering, red-curb white-block suppression, 7-slice continuity tracking, 2nd-degree polynomial fitting, and EMA memory achieves **4–10 ms/frame** on CPU and adapts immediately to new track geometries (`course_mat`, `oval`, `wavy`, mirrored) without retraining.
- **Unified Loop (`FR-11`):** Running the exact same `LaneDetector` and `PIDController` across `SimSource`, `VideoFileSource`, and `RealRCCarSource` ensures all overlay rendering, failsafe rules, and synchronized recording behave identically across testing and live racing.
- **KISS Smartphone Operation:** The FastAPI mobile UI lets non-CS teammates start/stop 60-second races, watch live telemetry, record artifacts, and tune `Kp`, `Kd`, and `Max Speed` in real time.

### Lessons Learned
- **Red-and-White Curb Rejection Is Essential:** In sharp corners, white curb blocks can mimic the center dashed line; filtering out white connected components adjacent to red curb tiles prevents corner lock-on errors.
- **Downscaling High-Res FPV Streams (`proc_width=640`):** Processing 1080p frames directly wastes CPU time; normalizing processing width to `640 px` keeps latency near `~10 ms` while drawing crisp full-resolution overlays.
- **Windows Path & Audio-Free OpenCV Details:** Using `cv2.imencode`/`imdecode` avoids OpenCV Unicode path issues on Windows, and precomputing noise buffers keeps simulation rendering fast without GPU acceleration.

### Future Work
- Calibrate `RealCarConfig` steering/throttle limits and lighting-specific `white_v_min` on the physical track mat before the official 1-minute class race.
- Add optional lap-line visual detection (checkered start/finish pattern recognition) on the physical mat for automatic real-world lap counting.

# 📈 Results Summary & Race Report

**Project:** Ex4 — The Amazing Race: Autonomous FPV Mini RC Car  
**Date:** 2026-12-14  
**Environment:** Windows (Laptop CPU) · Python `3.15.0` · OpenCV `5.1.0.95` · NumPy `2.5.5` · FastAPI `0.165.1`

---

## 1. Automated Verification Summary
- **Test Suite (`python -m pytest -q`):** **38 passed** in `19.86 s` (covering dark-asphalt white-line & bright-board dark-line auto perception, PID/adaptive speed/failsafe, synchronized recorder, all 8 simulator tracks & closed-loop driving on `oval`, `pink_board`, and `white_board`, UDP/RTSP car protocol, and FastAPI endpoints + MJPEG + safe bench test).
- **Benchmark Report Artifact:** `recordings/benchmark_20261214_200258/benchmark.md` (`benchmark.json`).
- **Calibrated Unified Defaults (`src/config.py`):** `line_mode = "auto"`, `roi_top_ratio = 0.57`, `white_s_max = 45`, `white_v_min = 140`, `dark_v_max = 72`, `dark_contrast_min = 42`, `lookahead_ratio = 0.35`, `kp = 1.05`, `kd = 0.16`.
- **Calibrated Roof-Camera FOV (`src/simulator/sim.py`):** `hfov_deg = 108.0°`, `cam_height_m = 0.048 m`, `cam_pitch_deg = -1.5°`, `lens_distortion = 0.10` (horizon at `y ≈ 53%`, matching `videos/2026110811251900.mp4`).

---

## 2. Closed-Loop Simulator Benchmark (60 s per track, unified default `SystemConfig`)

| Track | Length | Laps (in 60 s) | Best Lap | Mean Lap | Departures | Mean \|True CTE\| | Mean \|Perceived e\| | Latency (mean / p95) | CPU FPS | Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `course_mat` *(exact classroom mat)* | 17.7 m | **2** | 26.97 s | 27.10 s | **0** | 0.191 | 0.223 | 3.77 / 5.52 ms | 265.5 | **PASS** |
| `pink_board` *(exact pink foam board)* | 10.9 m | **3** | 17.10 s | 17.20 s | **0** | 0.224 | 0.251 | 3.89 / 5.32 ms | 257.1 | **PASS** |
| `white_board` *(exact white board #1)* | 10.9 m | **3** | 16.77 s | 16.86 s | **0** | 0.218 | 0.242 | 3.98 / 5.66 ms | 251.1 | **PASS** |
| `double_hairpin` | 13.5 m | **3** | 19.87 s | 19.97 s | **0** | 0.177 | 0.200 | 3.33 / 4.55 ms | 300.2 | **PASS** |
| `s_chicane` | 12.4 m | **3** | 19.37 s | 19.47 s | **0** | 0.211 | 0.248 | 4.01 / 5.89 ms | 249.5 | **PASS** |
| `grand_prix` | 16.4 m | **2** | 23.90 s | 24.02 s | **0** | 0.174 | 0.199 | 5.24 / 8.45 ms | 191.0 | **PASS** |
| `oval` | 6.3 m | **6** | 9.33 s | 9.38 s | **0** | 0.175 | 0.198 | 7.92 / 11.61 ms | 126.2 | **PASS** |
| `wavy` | 6.0 m | **6** | 8.90 s | 8.97 s | **0** | 0.201 | 0.228 | 8.49 / 11.16 ms | 117.8 | **PASS** |
| `course_mat_mirror` *(reversed)* | 17.7 m | **2** | 27.00 s | 27.10 s | **0** | 0.186 | 0.215 | 8.60 / 11.26 ms | 116.2 | **PASS** |
| `pink_board_mirror` *(reversed)* | 10.9 m | **3** | 17.07 s | 17.18 s | **0** | 0.223 | 0.250 | 10.55 / 13.68 ms | 94.8 | **PASS** |
| `white_board_mirror` *(reversed)* | 10.9 m | **3** | 16.77 s | 16.86 s | **0** | 0.213 | 0.237 | 10.54 / 13.23 ms | 94.9 | **PASS** |

*Every preset — including all 3 physical classroom surfaces (`course_mat`, `pink_board`, `white_board`) in both forward and mirrored directions — completes multiple clean laps in 60 seconds with **0 lane departures**, **0 respawns**, and **0 failsafe frames**, well under the `33 ms` / `30 FPS` requirement (`NFR-01`).*

- **Verified 60 s Synchronized Recordings:**
  - `recordings/gate0_sim_course_mat/` (`original.mp4`, `overlay.mp4`, `commands.csv`)
  - `recordings/gate0_sim_pink_board/` (`original.mp4`, `overlay.mp4`, `commands.csv`)
  - `recordings/gate0_sim_white_board/` (`original.mp4`, `overlay.mp4`, `commands.csv`)

---

## 3. Real FPV Video Replay Benchmark

| Video | Scene Type | Resolution @ FPS | Frames | Fresh / Memory / Failsafe | Mean \|e\| | Latency (mean / p95) | CPU FPS | Result |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2026110811251900.mp4` | **Real classroom racing mat** | 1920×1080 @ 24.96 | 712 | **98.3% / 1.7% / 0.0%** | 0.345 | 18.79 / 27.10 ms | 53.2 | **PASS (< 33 ms)** |
| `20260629103348.mp4` | Starter-repo lab floor *(latency test)* | 1920×1080 @ 25.02 | 1505 | 97.8% / 2.2% / 0.0% | 0.390 | 19.78 / 26.02 ms | 50.6 | **PASS (< 33 ms)** |

### Real Racing-Mat Calibration Impact (`videos/2026110811251900.mp4`)
| Setting | `roi_top_ratio` | `white_s_max` | `white_v_min` | `lookahead_ratio` | Fresh Detection | Memory Hold | Failsafe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Before calibration | 0.52 | 65 | 185 | 0.42 | 76.1% | 23.2% | 0.7% |
| **After calibration (unified default)** | **0.57** | **45** | **140** | **0.35** | **98.3%** | **1.7%** | **0.0%** |

- **Gate 0 Recorded Output:** `recordings/gate0_real_mat_2026110811251900/` (`original.mp4`, `overlay.mp4`, `commands.csv` — `712/712` synchronized frames @ `24.96 FPS`).

> [!NOTE]
> `videos/20260629103348.mp4` comes from the course starter repository (`naomital/my-car-control`) and shows manual driving on a **plain grey lab floor without racing-mat lane markings**; it is kept strictly for 1080p decoding/latency validation.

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
- **Auto Multi-Surface Hybrid CV (`line_mode="auto"`):** Measuring lower-center road brightness automatically switches between HSV white-line + red-curb suppression (dark vinyl mats) and separable morphological Black-Hat + solid-border isolation (bright pink/white foam boards with black dashes), achieving **3.3–18.8 ms/frame** on CPU and **0 lane departures** across all 11 simulator test runs without retraining.
- **Sim-to-Real FOV Fidelity:** Matching the mini RC roof camera (`108°` wide-angle FOV, `4.8 cm` lens height, `-1.5°` pitch, gentle barrel curvature, horizon at `~53%`) makes simulator perspective match real car video closely and kept `kp = 1.05, kd = 0.16` tightly centered (`|CTE| ≈ 0.17–0.22`) across sharp 180° hairpins.
- **Zero-Code Real Car Operation (KISS):** The redesigned mobile/desktop Web App (`launch_app.bat` / `launch_car.bat`) adds 1-tap track switching, visual rotating steering-wheel telemetry, live `Auto / White / Black` line mode switching, live `steering_trim` & PID sliders, and a **Safe Bench Test** panel so the car can be connected and polarity-calibrated directly from a smartphone browser.

### Lessons Learned
- **Separable Black-Hat Morphology Rejects Dark Floor Tiles & Shadows:** On the white foam board (`#1`), dark charcoal tiles around the board perimeter fooled naive brightness thresholds; separable horizontal/vertical Black-Hat (`closing - original`) extracts thin black marker lines while naturally yielding `0` on broad floor tiles and smooth shadows.
- **Solid-Border vs. Close-Up Dash Separation:** Long bottom-of-frame center dashes can exceed `35%` of ROI height on a low `4.8 cm` camera; distinguishing solid borders by horizon contact (`y0 <= 3`), edge contact (`touches_lr`), or `>= 55%` ROI span prevents misclassifying close dashes while keeping outer solid borders completely isolated.
- **SIMD Optimization Matters for High-FPS Simulation:** Using fixed-point `cv2.convertMaps` + `cv2.multiply` vignette + split uint8 saturating noise cut simulator rendering overhead by >3× while preserving wide-angle lens realism.

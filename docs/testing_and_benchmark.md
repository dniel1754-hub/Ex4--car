# 🧪 Training/Calibration, Benchmarking & Testing Strategy

**Project:** Ex4 — The Amazing Race: Autonomous FPV Mini RC Car  
**Related Specs:** [docs/SOW.md](SOW.md) · [docs/SRS.md](SRS.md) · [docs/sim_review.md](sim_review.md)

---

## 1. Training & Calibration Mechanism (Zero-Retraining Hybrid Pipeline)

Because our vision pipeline uses **classic hybrid computer vision (HSV filtering + horizontal slicing + 2nd-degree polynomial + EMA memory)** rather than an end-to-end neural network, it adapts immediately to modified track layouts (`NFR-02`) without collecting datasets or retraining weights. Instead, calibration uses four fast, transparent mechanisms:

### 1.1 Automated Simulator Parameter Tuning (`--tune`)
`tests/benchmark.py --tune` performs a seeded random search over the key control/lookahead parameters (`kp`, `kd`, `max_speed`, `k_speed`, `lookahead_ratio`), running 30-second closed-loop episodes in `FPVSimulator` and ranking each candidate by:
$$\text{Score} = \text{Laps} - 10 \times \text{Departures} - 0.5 \times \overline{|\text{CTE}_{\text{true}}|}$$
The winning parameter set is exported to `configs/sim_tuned.json` for immediate replay or comparison.

### 1.2 HSV & ROI Calibration on Real FPV Videos
When moving to a new room or lighting setup (e.g., fluorescent classroom lights vs. natural daylight):
1. Run `run_video.py --input videos/<clip>.mp4 --debug --show` (or switch the Smartphone Web App to `Recorded Video` / `Real WiFi RC Car` with **Show Debug ROI & HSV Mask** enabled).
2. Adjust **`roi_top_ratio`** so the cyan horizon line sits just below desks, chairs, and ceiling lights (`~0.48–0.55`).
3. Adjust **`white_v_min`** (raise if floor glare leaks into the bottom-left binary mask; lower if the white dashes break up) and **`white_s_max`** (keep low enough to reject yellow crossings and red curbs).
4. If the camera is mounted off-center or the car should hug one side of the centerline, adjust **`target_offset`** (`[-0.8, +0.8]`).

### 1.3 Sim-to-Real Camera & Dynamics Alignment
The custom simulator (`src/simulator/camera.py` & `car_model.py`) models the physical mini RC car's wide-angle roof camera (`hfov_deg = 108.0°`, `cam_height_m = 0.048 m`, `cam_pitch_deg = -1.5°`, gentle barrel lens distortion `0.10`, placing the horizon at `y ≈ 53%`) together with realistic actuator dynamics (`steer_tau_s = 0.08 s`, `speed_tau_s = 0.25 s`, `latency_frames = 1`). This aligns closely with real classroom FPV footage (`videos/2026110811251900.mp4`) so PID gains tuned in simulation transfer reliably to the physical car.

### 1.4 Physical RC Car Bench Calibration (Wheels Off Ground — Directly in the Web App)
Before placing the car on the track:
1. Lift the car so its wheels spin freely.
2. Connect the PC to the car's WiFi network (`172.16.11.1`) and double-click **`launch_car.bat`** (or run `python start.py --source car`).
3. In the Web App's **Real RC Car** tab, use the built-in **Safe Bench Test** buttons (`Left`, `Center`, `Right`, `Pulse Motor`, `Stop`):
   - Confirm **Right** turns the front wheels right (otherwise check **Invert Steering** and tap **Save Hardware Calibration** — no code editing needed).
   - Confirm **Pulse Motor** spins the drive wheels forward (otherwise check **Invert Throttle**).
   - If the car pulls slightly left/right at `Wheel = 50%`, adjust **Steering Trim** in Live Tuning.
   - Tune **Max Forward Throttle Byte** (default `160` / `0xA0`) so `Speed = 100%` is fast yet controllable indoors without sliding off tight turns.
   - Select **Auto** (or explicitly **White Line** for dark mats / **Black Line** for pink & white foam boards) in Live Tuning.

---

## 2. Benchmark Metrics & Acceptance Thresholds

| Metric | Target / Threshold | Requirement | How Measured |
| :--- | :---: | :---: | :--- |
| **Lap Completion Time** | `< 60.0 s` for 1+ full lap (maximize laps in 60 s) | Course Goal | `FPVSimulator` unwrapped progress (`tests/benchmark.py`) & live stopwatch |
| **Lane Departures** | `0` off-track events per valid lap | Course Goal | Simulator `|d| > 0.12 m` crossing count & visual observation |
| **Mean \|CTE\|** | Tracked & minimized (`< 0.30` norm in sim) | `SRS §4` | True lateral offset `d / road_half_width` & perceived `|e(t)|` |
| **Per-Frame Latency** | Mean `< 33.0 ms` (`>= 30 FPS` on laptop CPU) | `NFR-01` | Wall-clock timing of `perception + control + overlay` |
| **Continuous Stability** | `>= 60 s` run with zero crashes or frozen streams | `NFR-04` | 65 s `RaceEngine` + `TestClient` automated reliability run |
| **Synchronized Recording** | Exact frame-count & FPS match across 3 artifacts | `FR-14` | Automated inspection of `original.mp4`, `overlay.mp4`, `commands.csv` |

---

## 3. Testing Strategy (Test Pyramid)

| Layer | Scope & Purpose | Command |
| :--- | :--- | :--- |
| **1. Unit Tests** | Config bounds, HSV/curb filtering, EMA memory, PID/speed/failsafe thresholds, CSV/MP4 sync, UDP XOR checksum packet encoding | `pytest -q tests/test_perception.py tests/test_controller.py tests/test_recorder.py tests/test_car_interface.py` |
| **2. Simulator Closed-Loop Tests** | Track curvature (`min_radius >= 0.30 m`), kinematic bicycle motion, 20s/60s multi-lap driving across `course_mat`, `oval`, `wavy`, and `--mirror` | `pytest -q tests/test_simulator.py` & `python -m tests.benchmark` |
| **3. Real FPV Video Replay** | Latency (`< 33 ms`), 1080p downscaling (`proc_width=640`), overlay rendering, and synchronized artifact export on real car footage | `python run_video.py --input videos/<file>.mp4 --debug` |
| **4. Smartphone Web App & 60s Reliability** | FastAPI endpoints, live config slider updates, MJPEG streaming, and uninterrupted 60-second race timer + auto-stop | `pytest -q tests/test_web_app.py` |
| **5. Physical Car Dry Bench Test** | Wheels off ground: RTSP stream, `START` / `STOP`, `0.5s` feed-stall failsafe, and steering/throttle polarity | `python start.py --source car` |
| **6. Track Practice & Official Demo Races** | 1-minute autonomous laps on the classroom vinyl mat with full synchronized recording (`recordings/car_<ip>_<ts>/`) | Smartphone Web App (`START RACE`, `REC ON`) |

---

## 4. Exact Verification Commands

```bash
# 1. Full automated test suite (30 unit + integration tests)
python -m pytest -q

# 2. Automated simulator + video benchmark (writes recordings/benchmark_*/benchmark.md)
python -m tests.benchmark

# 3. Optional simulator parameter tuning (saves configs/sim_tuned.json)
python -m tests.benchmark --tune --trials 20 --track course_mat --seed 0

# 4. Gate 0 — Part 1: Real FPV video overlay & synchronized artifacts
python run_video.py --input videos/<your_mat_video>.mp4 --debug

# 5. Gate 0 — Part 2: Closed-loop simulator 60s race recording
python run_sim.py --track course_mat --duration 60

# 6. Launch Smartphone Web App (default: simulator; use --source car for physical car)
python start.py --source sim --track course_mat
```

---

## 5. Race-Day Classroom Checklist

1. **Charge & Inspect:** Fully charge the RC car battery and camera module; wipe the vinyl mat free of dust/glare spots if possible.
2. **Connect WiFi:** Join the RC car's WiFi hotspot (e.g. `FPV-XXXX`) on your laptop and verify `rtsp://172.16.11.1/live/ch00_1` in VLC if unsure.
3. **Launch Server:** Run `python start.py --source car` (keep laptop and phone on the same network, or open `http://127.0.0.1:8000` locally / `http://<LAN-IP>:8000` on phone).
4. **Confirm Live Video & Dry Check:** Confirm the yellow center line tracks the white dashes cleanly on the dashboard; ensure `REC ON` is active.
5. **Run Official 1-Minute Race:** Place the car straight on the start line, tap **START RACE**, keep hands off (`No Human in the Loop`), and let the 60-second countdown run to completion.
6. **Verify Saved Artifacts:** Confirm `original.mp4`, `overlay.mp4`, and `commands.csv` were saved in `recordings/` and log the lap count/time in `docs/results_summary.md`.

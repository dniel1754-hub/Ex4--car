# 🏎️ The Amazing Race: Autonomous FPV Mini RC Car

> **A complete, beginner-friendly, real-time autonomous driving system for a mini remote-controlled (RC) car — controlled entirely by a computer and operated right from your smartphone.**

---

## 🎥 The Real Car Driving (v2.5, 27.12.2026)

| From the car's camera (what the computer sees) | The same run from above (phone video) |
|---|---|
| [![FPV run with tracking overlay](docs/race_video/preview_fpv.gif)](docs/race_video/best_run_v2.5_overlay.mp4) | [![Top view of the car on the board](docs/race_video/preview_top.gif)](docs/race_video/best_run_top_view.mp4) |
| [▶ Full video (33 s)](docs/race_video/best_run_v2.5_overlay.mp4): yellow = the lane path the car follows | [▶ Full video (65 s)](docs/race_video/best_run_top_view.mp4) |

Our best run so far, filmed from both sides: the class pink board, no stops, about one lap every 8.8 s. The car's recording covers 33 s of it. More in [docs/race_video](docs/race_video/README.md).

---

## 🌟 What Is This Project? (Plain-English Overview)

Imagine placing a tiny live-streaming camera on the roof of a toy race car so you can see the track from the driver's seat. This is called **FPV (First-Person View)**.

Normally, a human holds a remote control and steers the car. In this project, we remove the human driver completely (**No Human in the Loop**). Instead, your computer watches the live video feed in real time, figures out where the road is, and automatically sends steering and speed commands back to the car.

- **🎯 Ultimate Goal:** Complete as many full laps around the track as possible in **1 minute** without ever leaving the lane.
- **✅ Minimum Passing Requirement:** Complete at least **1 full lap in under 1 minute** without going off-track — even if the track layout changes!
- **💡 Philosophy (KISS — Keep It Simple, Stupid):** Everything in this repository is designed to be easy to understand, fun to use, and operable by anyone — **no programming background required**.

---

## 🧠 How Does the Car "Think"?

Every fraction of a second (30+ times per second), the system runs a simple 4-step loop:

```text
┌───────────────────┐     ┌───────────────────────┐     ┌──────────────────────┐     ┌──────────────────┐
│  1. FPV Camera    │ ──▶ │  2. Hybrid Vision     │ ──▶ │  3. PID Controller   │ ──▶ │  4. RC Car / Sim │
│  (Live Video)     │     │  (Find Yellow Center) │     │  (Wheel% & Speed%)   │     │  (Drive + Record)│
└───────────────────┘     └───────────────────────┘     └──────────────────────┘     └──────────────────┘
                                                                   │
                                                                   ▼
                                                        ┌──────────────────────┐
                                                        │  📱 Smartphone App   │
                                                        │  Start/Stop + Tuning │
                                                        └──────────────────────┘
```

1. **See the Road (Hybrid Perception):** Using **OpenCV**, the computer looks at the bottom half of the video (ignoring chairs and room background), automatically detects whether the track is a **dark asphalt mat (white dashed line)** or a **bright pink/white foam board (black dashed line)**, suppresses outer curbs/borders, and draws a smooth **yellow center line** on the screen. If the dashed line disappears for a split second, a built-in **memory/smoothing mechanism** remembers where the road was.
2. **Decide How to Steer (PID Controller + Adaptive Speed):** The computer measures how far the car is from the yellow line and calculates two numbers:
   - **Wheel (`0%–100%`):** `50%` means straight ahead, above `50%` steers right (e.g., `55%` is slightly right), below `50%` steers left.
   - **Speed (`0%–100%`):** Automatically speeds up on straightaways and slows down before sharp turns. *(No reverse needed.)*
3. **Stay Safe (Automatic Failsafe):** If the video signal drops for more than `0.5` seconds or the road is completely lost, the car immediately stops (`Speed: 0%`) so it won't crash.
4. **Record Everything:** Every race automatically saves 3 synchronized files: the **original video**, the **overlay video** (with the yellow line and `Wheel`/`Speed` numbers), and a **CSV telemetry log**.

---

## ✨ Key Features

| Feature | What It Does |
| :--- | :--- |
| **👁️ Real-Time Lane Overlay** | Draws the detected lane center in yellow and displays live `Wheel %` and `Speed %` directly on the video feed. |
| **🎮 Custom FPV Simulator** | A lightweight, built-in simulator that mimics the real racing mat and FPV camera angle — test and practice without needing the physical car. |
| **📱 Smartphone Web App (KISS)** | Open a simple webpage on your phone to press **Start / Stop**, watch the live video, and track the 1-minute race timer. |
| **🎚️ Live Tuning Sliders** | Adjust steering sensitivity and max speed directly from your phone during testing — no code editing required! |
| **🛡️ Automatic Failsafe** | Instantly halts the car (`Speed: 0%`) if the camera feed freezes or the car loses sight of the track. |
| **📊 Complete Race Recording** | Automatically exports `original.mp4`, `overlay.mp4`, and `commands.csv` (`<time, frame, wheel, speed>`) at the original video FPS. |

---

## 🛠️ Technology Stack

- **Core Language:** Python 3
- **Computer Vision:** OpenCV & NumPy
- **Web Server & Mobile App:** FastAPI, MJPEG streaming, HTML5 / CSS / JavaScript
- **Simulation:** Custom lightweight FPV Simulator (OpenCV ground-plane homography + kinematic bicycle model)

---

## 📁 Project Structure

```text
├── docs/
│   ├── SOW.md                   # Statement of Work (Project plan, milestones & boundaries)
│   ├── SRS.md                   # Software Requirements Specification (FR-01..14, NFR-01..04)
│   ├── sim_review.md            # Short technical review of related FPV simulators
│   ├── testing_and_benchmark.md # Calibration, benchmark metrics & testing strategy
│   ├── results_summary.md       # Benchmark numbers & official race log template
│   └── images/                  # Sim-vs-real camera & overlay visual comparisons
├── src/
│   ├── config.py                # Shared live-tunable parameters (PID, HSV, ROI, Failsafe)
│   ├── perception.py            # Hybrid lane detection (OpenCV + EMA memory) & overlay
│   ├── controller.py            # PID steering, adaptive speed & Failsafe logic
│   ├── recorder.py              # Synchronized original.mp4, overlay.mp4 & commands.csv
│   ├── car_interface.py         # Pluggable sources: VideoFileSource, SimSource, RealRCCarSource
│   ├── race_engine.py           # Real-time background control loop & 60s race timer
│   ├── simulator/               # Custom lightweight FPV simulator (track, car_model, camera, sim)
│   └── web_app/                 # FastAPI server & mobile-friendly Live Tuning UI
├── tests/                       # Pytest unit/integration suite & automated benchmark
├── recordings/                  # Saved race outputs (original.mp4, overlay.mp4, commands.csv)
├── videos/                      # Input FPV videos for offline testing & benchmarking
├── launch_app.bat               # Windows 1-click launcher: Web App + opens browser
├── launch_car.bat               # Windows 1-click launcher: Real WiFi RC Car dashboard
├── launch_sim.bat               # Windows 1-click launcher: Live FPV Simulator window
├── launch_video.bat             # Windows 1-click launcher: Real course mat video overlay
├── start.py                     # One-command Smartphone Web App launcher
├── run_video.py                 # CLI runner for recorded FPV videos (Gate 0 — Part 1)
├── run_sim.py                   # CLI runner for closed-loop FPV simulator (Gate 0 — Part 2)
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start (3 Simple Steps)

> [!TIP]
> You don't need to be a programmer to run the car! Just follow these three steps.

### 1. Install Requirements
```bash
pip install -r requirements.txt
```

### 2. Launch the Smartphone Web App
- **Windows (1-Click — No Terminal Needed):**
  - Double-click **`launch_app.bat`** to open the full Simulator / Video / Car dashboard in your browser (`http://127.0.0.1:8000`).
  - Double-click **`launch_car.bat`** when connected to the physical RC car's WiFi (`172.16.11.1`).
  - *(You can also double-click `launch_sim.bat` for a direct OpenCV simulator window or `launch_video.bat` for the real mat video.)*
- **Command Line:**
```bash
python start.py
```
*(Or run directly with uvicorn: `uvicorn src.web_app.main:app --host 0.0.0.0 --port 8000`.)*

### 3. Control from Your Smartphone
1. Make sure your phone and computer are on the **same Wi-Fi network** (or open `http://127.0.0.1:8000` on your PC).
2. Open your phone's browser and go to the **`http://<LAN-IP>:8000`** address printed in the terminal.
3. Tap **START RACE** to begin autonomous driving (60-second timer starts automatically), leave **REC ON** enabled to save synchronized race files, and expand **Live Tuning** if you want to adjust `Kp`, `Kd`, `Max Speed`, or HSV/ROI sliders on the fly.

---

## 🎮 Gate 0 Demos & CLI Tools

### Real FPV Video Overlay (Gate 0 — Part 1)
Drop any `.mp4` FPV video into `videos/` and run:
```bash
python run_video.py --input videos/<your_video>.mp4 --show --realtime
```
Add `--debug` to inspect the ROI horizon line, horizontal slice centroids, and HSV white mask.

### Closed-Loop FPV Simulator (Gate 0 — Part 2)
Run 60 seconds of autonomous driving across **8 built-in track layouts** — including **3 exact physical classroom tracks** (`course_mat`, `pink_board`, `white_board`) plus `double_hairpin`, `s_chicane`, `grand_prix`, `oval`, and `wavy`, and `--mirror` reversed direction (= 16 layouts):
```bash
python run_sim.py --track course_mat --duration 60 --show --realtime
python run_sim.py --track pink_board --duration 60 --show --realtime
python run_sim.py --track white_board --duration 60 --show --realtime
```

![Simulator Track Presets Overview](docs/images/sim_tracks_overview.png)
*All 8 built-in simulator track presets — including the 3 physical classroom tracks (`course_mat`, `pink_board`, and `white_board #1`) plus 5 additional layouts.*

#### Sim-to-Real Camera FOV & Board Overlays
![Custom FPV Simulator vs Real RC Car Camera](docs/images/sim_vs_real.png)
*Left: Custom FPV simulator calibrated to the physical mini RC roof camera (`108°` wide-angle FOV, `4.8 cm` height, `-1.5°` pitch, gentle barrel distortion, horizon at `~53%`). Right: Real classroom FPV frame from `videos/2026110811251900.mp4`.*

![Pink and White Foam Board Autonomous Overlays](docs/images/pink_white_boards_overlay.png)
*Autonomous dark-line detection (`line_mode="auto"`) driving the pink foam board and white foam board `#1` cleanly through straights and sharp 180° hairpins with zero lane departures.*

![Real Classroom Racing-Mat Overlay](docs/images/real_overlay.png)
*Calibrated real-time overlay on `videos/2026110811251900.mp4` (98.2% fresh detection, 0.0% failsafe, 12.1 ms mean CPU latency): straightaway (`Wheel: 54%`, `Speed: 70%`) and sharp 90° corner (`Wheel: 66%`, `Speed: 66%`).*

![Simulator Autonomous Overlay](docs/images/sim_overlay.png)
*Closed-loop autonomous driving in the simulator showing the yellow lane-center curve and live `Wheel %` / `Speed %` overlay.*

---

## 🚗 Connecting the Physical WiFi RC Car

Built on the UDP + RTSP protocol from the course starter repository ([`naomital/my-car-control`](https://github.com/naomital/my-car-control)):

1. Power on the mini RC car (the roof camera module broadcasts its WiFi hotspot).
2. Connect your laptop to the car's WiFi network. Default car settings (`RealCarConfig` in `src/car_interface.py`):
   - **Car IP:** `172.16.11.1`
   - **Control Port:** `23458` (16-byte UDP heartbeat @ 20 Hz with XOR checksum)
   - **Video Stream:** `rtsp://172.16.11.1/live/ch00_1`
3. *(Optional sanity check)* Open `rtsp://172.16.11.1/live/ch00_1` in **VLC Media Player** (`Media > Open Network Stream`) to verify live video before running Python.
4. **Bench safety check (wheels off the ground — directly in the Web App):** Double-click **`launch_car.bat`** (or run `python start.py --source car`), open the **Real RC Car** tab, tap **Left / Center / Right / Pulse Motor** in the Safe Bench Test box to verify polarity (toggle **Invert Steering / Invert Throttle** right in the browser if needed — zero code edits!), then place the car on the track and press **START RACE**!

---

## 📊 Recordings, Testing & Benchmarks

- **Race Recordings (`recordings/<session>_<timestamp>/`):** Every recorded run automatically exports three frame-synchronized files at the original video FPS:
  1. `original.mp4` — Unmodified raw video
  2. `overlay.mp4` — Processed video with yellow lane center, `Wheel %`, `Speed %`, and status/failsafe banner
  3. `commands.csv` — Exact columns: `time,frame,wheel,speed`
- **Run Unit & Integration Tests:**
  ```bash
  python -m pytest -q
  ```
- **Run Full Simulator & Video Benchmark:**
  ```bash
  python -m tests.benchmark
  ```
- **Auto-Tune Simulator PID & Lookahead Parameters:**
  ```bash
  python -m tests.benchmark --tune --trials 20 --track course_mat --seed 0
  ```



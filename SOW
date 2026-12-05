# 📄 Statement of Work (SOW)
## Project: The Amazing Race — Real-Time Autonomous Control of FPV Mini RC Cars

---

## 1. Executive Summary & Project Objective

The objective of this project is to design, build, test, and demonstrate a complete, **real-time, end-to-end autonomous driving framework** for a mini RC car equipped with an FPV (First-Person View) camera.

This assignment is structured as a **"need-to-work" engineering challenge**: the final system must operate reliably in a live classroom demonstration with **zero human intervention** (`No Human in the Loop`).

- **Minimum Success Criterion:** Complete **1 full lap** around the track in **under 1 minute** without leaving the lane, even if the track layout changes.
- **Optimization Goal:** Maximize the total number of clean, full laps completed within **1 minute**.
- **Accessibility Goal (KISS):** The software and smartphone web interface must be simple, intuitive, and enjoyable for non-technical users and students outside Computer Science.

---

## 2. Project Milestones & Deliverables

| Milestone | Phase Name | Key Deliverables |
| :--- | :--- | :--- |
| **Phase 1** | Architecture & Documentation | GitHub Repository, `README.md`, `SOW.md`, `SRS.md`, and a short technical review of related FPV driving simulators (`sim_review.md`). |
| **Phase 2 (Gate 0)** | **Preliminary Requirements** *(Required to receive the physical RC car)* | 1. **Real-Time FPV Overlay:** Process real RC car FPV videos to draw the lane center (yellow) and display live `Wheel %` and `Speed %` commands.<br>2. **Custom FPV Simulation:** Build a lightweight FPV simulator closely matching the real mat/camera and demonstrate autonomous driving inside it. |
| **Phase 3** | Control, Mobile UI & Recording | Full Python pipeline integrating Hybrid OpenCV Perception, PID + Adaptive Speed Control, Failsafe protection, FastAPI Smartphone Web App (with Live Tuning), and automatic Race Recorder. |
| **Phase 4** | Training, Benchmarking & Testing | Defined calibration/benchmark metrics (lap time, lane departures, CTE, FPS) and a complete testing strategy covering unit tests, simulation runs, and real FPV video replays. |
| **Phase 5** | Races, Live Demo & Wrap-Up | Recorded race sessions (Original Video + Overlay Video + CSV at original FPS), a well-recorded live classroom demo, and a final results summary report. |

---

## 3. Scope Boundaries

### ✅ In Scope (What We Will Build)
- **Fully Autonomous Forward Driving:** Real-time calculation and transmission of `Wheel` (`0%–100%`) and `Speed` (`0%–100%`) commands without human steering.
- **Track Flexibility:** Classic hybrid computer vision (OpenCV + memory/smoothing) capable of adapting to changed track layouts without retraining.
- **Custom Lightweight FPV Simulator:** A fast, zero-bloat simulator visually aligned with the physical track (dark asphalt, white dashed center line, red-and-white curbs).
- **Smartphone Web Application:** A clean, mobile-responsive web interface featuring Start/Stop controls, live video + overlay, a 1-minute race timer, and **Live Tuning** sliders (`Kp`, `Kd`, `Max Speed`).
- **Safety Failsafe:** Automatic emergency stop (`Speed: 0%`) if video drops for over `0.5s` or the lane is lost continuously.
- **Automated Data Logging:** Every race produces three synchronized files: `original.mp4`, `overlay.mp4`, and `commands.csv` (`<time, frame, wheel, speed>`).

### ❌ Out of Scope (What We Will NOT Build)
- **Reverse Driving:** Not required by the assignment; the car only drives forward or stops.
- **Dynamic Obstacle Avoidance:** The car is not designed to dodge other cars, pedestrians, or unexpected objects placed on the track.
- **Extreme Lighting Conditions:** The system targets standard indoor classroom/lab lighting and is not designed for pitch darkness or severe direct glare.
- **On-Board Car Processing:** All video processing and decision-making occur on the host PC, which transmits commands to the RC car.

---

## 4. Acceptance Criteria (Definition of Done)

The project is considered complete when:
1. Both **Gate 0** prerequisites (FPV video overlay and working simulation control loop) are successfully demonstrated.
2. The physical RC car completes at least **one full autonomous lap in under 60 seconds** without leaving the lane during the live class demo.
3. Every official race run generates all three required, frame-synchronized artifacts (`original.mp4`, `overlay.mp4`, and `commands.csv`).
4. A non-CS student can operate the system smoothly using the smartphone web app.

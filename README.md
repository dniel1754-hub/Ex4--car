# 🏎️ The Amazing Race: Autonomous FPV Mini RC Car

> **A complete, beginner-friendly, real-time autonomous driving system for a mini remote-controlled (RC) car — controlled entirely by a computer and operated right from your smartphone.**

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

1. **See the Road (Hybrid Perception):** Using **OpenCV**, the computer looks at the bottom half of the video (ignoring chairs and room background), spots the white dashed center line and red-and-white curbs, and draws a smooth **yellow center line** on the screen. If the dashed line disappears for a split second, a built-in **memory/smoothing mechanism** remembers where the road was.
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
- **Web Server & Mobile App:** FastAPI, WebSockets / MJPEG streaming, HTML5 / CSS / JavaScript
- **Simulation:** Custom lightweight FPV Simulator (Python / Pygame or WebGL / Three.js)

---

## 📁 Project Structure

```text
├── docs/
│   ├── SOW.md                # Statement of Work (Project plan, milestones & boundaries)
│   ├── SRS.md                # Software Requirements Specification (Detailed technical rules)
│   └── sim_review.md         # Short technical review of related FPV simulators
├── src/
│   ├── perception.py         # Hybrid lane detection (OpenCV + memory/smoothing) & overlay
│   ├── controller.py         # PID steering, adaptive speed & Failsafe logic
│   ├── recorder.py           # Synchronized video (raw + overlay) and CSV logger
│   ├── simulator/            # Custom lightweight FPV simulator
│   └── web_app/              # FastAPI server & mobile-friendly Live Tuning UI
├── tests/                    # Unit tests, simulation tests & benchmark scripts
├── recordings/               # Saved race outputs (original.mp4, overlay.mp4, commands.csv)
├── requirements.txt          # Python dependencies
└── README.md                 # You are here!
```

---

## 🚀 Quick Start (3 Simple Steps)

> [!TIP]
> You don't need to be a programmer to run the car! Just follow these three steps.

### 1. Install Requirements
Open your terminal in the project folder and run:
```bash
pip install -r requirements.txt
```

### 2. Start the System
Launch the web server:
```bash
uvicorn src.web_app.main:app --host 0.0.0.0 --port 8000
```

### 3. Control from Your Smartphone
1. Make sure your phone and computer are on the **same Wi-Fi network**.
2. Open your phone's browser and go to `http://<your-pc-ip>:8000`.
3. Press **Start** to begin autonomous driving, toggle **Record Race** to save `original.mp4`, `overlay.mp4`, and `commands.csv`, and open **Live Tuning** if you want to adjust `Kp`, `Kd`, or `Max Speed` on the fly.

### Quick Test on a Recorded FPV Video (Step 1 / Gate 0)
```bash
python run_video.py --input path/to/fpv_video.mp4
```
This saves synchronized `original.mp4`, `overlay.mp4` (yellow lane center + `Wheel %` + `Speed %`), and `commands.csv` (`time,frame,wheel,speed`) inside `recordings/<timestamp>/`.


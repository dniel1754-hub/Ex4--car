# 📋 Software Requirements Specification (SRS)
## Project: The Amazing Race — Autonomous FPV Mini RC Car

---

## 1. Introduction

### 1.1 Purpose
This document defines the exact **functional** (what the system does) and **non-functional** (how fast, safe, and easy to use it must be) requirements for the Autonomous FPV Mini RC Car framework. It is written in clear, plain language so both engineers and non-technical stakeholders can understand how the system operates.

### 1.2 System Overview
The system is a real-time closed-loop control application written in **Python**. It ingests an FPV video stream (from a physical RC car, a recorded video file, or a custom simulator), computes the lane center using hybrid computer vision, calculates steering and speed via a PID controller, streams a live dashboard to a smartphone browser, and records complete telemetry for every race.

---

## 2. Functional Requirements (What the System Must Do)

### 2.1 Perception & Visual Overlay (Hybrid OpenCV)
| ID | Requirement Description |
| :--- | :--- |
| **FR-01** | **Video Input:** The system shall accept live or pre-recorded FPV video streams from three interchangeable sources: the physical RC car, recorded video files, and the custom simulator. |
| **FR-02** | **Region of Interest (ROI):** The system shall crop each incoming frame to focus on the lower road area, ignoring irrelevant background clutter (tables, chairs, walls). |
| **FR-03** | **Lane Center Detection:** The system shall use OpenCV color filtering (HSV space) and curve fitting to detect the track's center line and draw it clearly in **yellow** on the output frame. |
| **FR-04** | **Memory & Smoothing Fallback:** To handle gaps between dashed lines or momentary glare, the system shall apply Exponential Moving Average (EMA) smoothing and retain the last valid lane estimate during brief single-frame or multi-frame dropouts. |
| **FR-05** | **Telemetry Overlay:** The system shall render the current control values (`Wheel: XX%` and `Speed: XX%`) and system status (e.g., `RUNNING` / `FAILSAFE`) directly onto the overlay video. |

### 2.2 Autonomous Control & Safety (PID + Failsafe)
| ID | Requirement Description |
| :--- | :--- |
| **FR-06** | **Full Autonomy:** Once started, the system shall compute and transmit all steering and speed commands without any human input (`No Human in the Loop`). |
| **FR-07** | **Steering Control (`Wheel`):** The system shall use a **PID (or PD) controller** based on the car's horizontal distance from the yellow center line (Cross-Track Error) to output a `Wheel` percentage between `0%` (full left) and `100%` (full right), where `50%` is straight ahead. |
| **FR-08** | **Adaptive Speed Control (`Speed`):** The system shall dynamically adjust `Speed` (`0%–100%`, forward only — no reverse) based on steering error/turn sharpness: accelerating on straight segments and decelerating on sharp turns. |
| **FR-09** | **Automatic Failsafe:** If the video feed stalls for more than **`0.5` seconds** OR the lane cannot be detected for more than **`N` consecutive frames** (default: `15`), the system shall immediately override controls to **`Speed = 0%`, `Wheel = 50%`** and display a clear `FAILSAFE ACTIVE` warning. |

### 2.3 Custom FPV Simulation
| ID | Requirement Description |
| :--- | :--- |
| **FR-10** | **Visual & Control Fidelity:** The system shall include a lightweight custom FPV simulator closely matching the real RC car's low camera angle, track appearance (white dashed center line, red-and-white borders), and `Wheel`/`Speed` control behavior. |
| **FR-11** | **Unified Pipeline:** The exact same perception (`perception.py`) and control (`controller.py`) modules shall run seamlessly on both the simulator and the real RC car without changing core logic. |

### 2.4 Smartphone Web App (KISS + Live Tuning)
| ID | Requirement Description |
| :--- | :--- |
| **FR-12** | **Mobile Dashboard:** The FastAPI backend shall serve a mobile-friendly web page displaying the live overlay video feed, a **Start / Stop** toggle button, live `Wheel`/`Speed` gauges, and a **60-second race countdown timer**. |
| **FR-13** | **Live Tuning Controls:** The web app shall provide a collapsible settings panel with real-time sliders to adjust `Kp`, `Kd`, and `Max Speed` on the fly without restarting the server or editing code. |

### 2.5 Race Recording & Telemetry Logging
| ID | Requirement Description |
| :--- | :--- |
| **FR-14** | **Synchronized Race Artifacts:** For every recorded race, the system shall automatically save three synchronized files at the **original video frame rate (FPS)**:<br>1. `original.mp4` — Unmodified raw FPV video.<br>2. `overlay.mp4` — Processed video with the yellow center line and `Wheel`/`Speed` overlay.<br>3. `commands.csv` — Tabular telemetry log with the exact columns: `time,frame,wheel,speed`. |

---

## 3. Non-Functional Requirements (Quality & Performance)

| ID | Category | Requirement Description |
| :--- | :--- | :--- |
| **NFR-01** | **Real-Time Latency** | Total per-frame processing time (perception + control + overlay) shall remain under **`33 ms`** to sustain at least **`30 FPS`** on a standard laptop CPU. |
| **NFR-02** | **Adaptability** | The vision and control pipeline shall work on modified or newly arranged track layouts without requiring model retraining. |
| **NFR-03** | **Usability (KISS)** | Installation and daily operation shall be documented in plain English so non-CS students can launch and run a race in under 3 minutes. |
| **NFR-04** | **Reliability** | The system shall run continuously for at least **60 consecutive seconds** during a live demo without crashes, memory leaks, or frozen video streams. |

---

## 4. Verification & Benchmarking Metrics

To validate the system before the live classroom race, performance is measured across both simulation and real FPV videos using:
1. **Lap Completion Time (seconds):** Must be `< 60s` for a single full lap.
2. **Lane Departures (count):** Must be `0` off-track events per valid lap.
3. **Mean Cross-Track Error (CTE):** Average pixel/normalized distance between the car and the yellow lane center.
4. **Throughput (FPS) & Latency (ms):** Verified under `33 ms` per frame.

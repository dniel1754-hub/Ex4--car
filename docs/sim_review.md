# 🎮 Technical Review: Related FPV Autonomous Car Simulators

**Project:** Ex4 — The Amazing Race: Real-Time Autonomous Control of FPV Mini RC Cars  
**Document Purpose:** Evaluate candidate simulation environments for **Gate 0 (Preliminary Requirement #2)** and justify the optimal simulator matching the physical mini RC car, low-angle FPV camera, racing mat appearance, and `Wheel`/`Speed` control interface.

---

## 1. Evaluation Criteria

Per the assignment guidelines and Software Requirements Specification (`docs/SRS.md`), the ideal simulator must satisfy:

1. **Visual Fidelity (`FR-10`):** Dark charcoal/blue-grey vinyl racing mat, crisp **white dashed center line**, **red-and-white inner/outer curbs**, white outer border lines, subtle grey lane chevrons, checkered start/finish line, yellow crossing strips, and a realistic room horizon clutter above the mat.
2. **Low-Angle FPV Camera (`FR-10`):** Roof-mounted micro-camera geometry (~1:64–1:76 scale car, camera ~4–6 cm above the track, wide-angle FOV, horizon at ~45–55% frame height).
3. **Control Alignment (`FR-07`, `FR-08`):** Direct mapping to `Wheel ∈ [0%, 100%]` (`50%` = straight, `>50%` = right, `<50%` = left) and `Speed ∈ [0%, 100%]` (forward only, no reverse), with realistic latency/response dynamics.
4. **Unified Codebase (`FR-11`):** Feeds standard OpenCV BGR frames directly into the **exact same** `src/perception.py` and `src/controller.py` modules used for real videos and the physical RC car.
5. **Fast Layout Switching (`NFR-02`):** Easily modify track shape (oval, S-curves, exact course mat, reversed direction, perturbed lighting) to prove robustness without retraining.
6. **Real-Time CPU Performance (`NFR-01`):** Runs smoothly at `>= 30 FPS` (`< 33 ms/frame` total loop time) on a standard student laptop without a dedicated GPU.
7. **KISS & Accessibility (`NFR-03`):** Installs via `pip install -r requirements.txt` in minutes, runnable by non-CS students with a single command.

---

## 2. Candidate Simulators Compared

| Criterion | DonkeyCar Sim (`gym-donkeycar` / Unity) | Webots (Cyberbotics) | CARLA (Unreal Engine) | **Custom Lightweight FPV Sim (Selected)** |
| :--- | :--- | :--- | :--- | :--- |
| **Visual Match to Course Mat** | Medium (generic outdoor/warehouse tracks; custom mat requires Unity Editor rebuild) | High (supports custom textured `.wbt` floor mats) | Low (full-size urban streets, traffic lights, pedestrians — wrong domain) | **Very High** (exact course mat geometry, white dashed center line, red-and-white curbs, chevrons, room horizon) |
| **Low-Angle Mini-RC FPV** | Good (1:10 scale RC car camera) | High (fully configurable camera pose/FOV) | Low (full-size sedan mount) | **Exact** (tunable height, pitch, FOV, distortion & horizon ratio) |
| **Install Size & Setup (KISS)** | ~1–2 GB binary + TCP bridge + Python gym wrapper | ~1.5–2 GB desktop app + external controller process | ~20–30 GB + dedicated NVIDIA GPU (6+ GB VRAM) | **< 1 MB code** (pure Python, OpenCV & NumPy — zero extra installers) |
| **Laptop CPU Speed (no GPU)** | 20–40 FPS (Unity overhead, variable on laptops) | 25–60 FPS (moderate CPU/RAM usage) | Unusable (< 5 FPS without GPU) | **60–150+ FPS** (headless or streamed to web app) |
| **Customizing Track Layouts** | Hard (requires Unity project & re-export) | Moderate (edit floor texture + `.wbt` world file) | Very Hard (OpenDRIVE / Unreal Editor) | **Trivial** (switch preset or edit 2D spline waypoints in Python) |
| **Integration with FastAPI Web App** | Awkward (separate desktop window + TCP socket) | Awkward (separate simulator GUI process) | Very complex (client-server RPC) | **Native** (in-process `SimSource` yielding NumPy BGR frames directly to the web app & CLI) |
| **Automated Benchmarking / CI** | Difficult (needs display/Unity binary) | Possible (headless mode, slow startup) | Impractical on student laptops | **Instant** (deterministic headless runs measuring exact lap time, CTE, and off-track count) |

---

## 3. Individual Simulator Summaries

### 3.1 DonkeyCar Simulator (Unity / `gym-donkeycar`)
- **Overview:** Popular open-source simulator for 1:10 scale RC cars (DonkeyCar community), built in Unity and controlled from Python over a local TCP/JSON socket (`steering`, `throttle`).
- **Pros:** Already models RC-scale steering/throttle loops; includes several built-in curved tracks with lane markings; familiar to university robotics projects.
- **Cons:** Pre-built tracks use yellow double lines or outdoor mountain roads rather than our indoor dark-asphalt racing mat with **white dashed center lines and red-and-white curbs**. Matching the course mat requires installing Unity Editor, authoring a custom scene, and shipping a multi-hundred-MB binary per OS (violates KISS for non-CS students).

### 3.2 Webots (Cyberbotics)
- **Overview:** Mature, open-source 3D robotics simulator with accurate physics (ODE), Ackermann steering prototypes, and Python controller APIs.
- **Pros:** Strong physics fidelity; allows importing a top-down photo of the physical mat as a floor texture and placing a roof-mounted camera at exact scale.
- **Cons:** Heavy ~2 GB standalone application; nontrivial setup for non-technical users (managing world files, controller paths, and streaming frames out of the Webots process into our FastAPI smartphone app).

### 3.3 CARLA (Unreal Engine)
- **Overview:** Industry-standard open-source simulator for full-size autonomous vehicles.
- **Pros:** Photorealistic rendering, rich sensor suite, standard urban scenarios.
- **Cons:** Massive over-engineering for a 1:64 mini RC car on a vinyl classroom mat. Demands a high-end discrete GPU and tens of gigabytes of disk space; fails both the visual domain match and the KISS requirement.

### 3.4 Custom Lightweight FPV Simulator *(Selected)*
- **Overview:** A dedicated, self-contained Python simulator built directly on **OpenCV + NumPy** using real-time **ground-plane perspective warping (homography / camera projection)** from a high-resolution 2D racing-mat canvas into a low-angle FPV camera frame, paired with an Ackermann **kinematic bicycle model** (`Wheel`, `Speed`).
- **Pros:**
  - **Pixel-accurate domain match:** Renders the exact visual challenges observed in the real course FPV footage: dark blue-grey asphalt tint, crisp white dashed center line with gaps, bright **red-and-white corner curbs** (which naive white-pixel trackers accidentally lock onto), subtle grey directional chevrons, yellow striped speed-bump crossings, checkered start/finish line, and cluttered indoor lab background above the horizon.
  - **Realistic sim-to-real perturbations:** Supports configurable camera pitch/height/FOV, motion blur, lighting/glare gradients, sensor noise, steering response lag (first-order low-pass filter), and control latency so PID gains transfer meaningfully to the real car.
  - **Exact ground-truth telemetry:** Because the simulator knows the car's true `(x, y, yaw)` relative to the track spline, `tests/benchmark.py` can compute **exact lap count, lap time, off-track departures, and true vs. perceived Cross-Track Error (CTE)**.
  - **Zero-bloat KISS setup:** Zero external binaries, zero GPU requirements, cross-platform (Windows/macOS/Linux), headless-capable, and integrates seamlessly into the FastAPI smartphone dashboard via `src/car_interface.py`.
- **Cons / Trade-offs:** Does not simulate 3D rigid-body tire slip, suspension roll, or wall collisions in full physics. *Mitigation:* On a smooth indoor vinyl mat driven at controlled autonomous speeds, a kinematic bicycle model with steering rate limiting, response delay, and optional yaw drift noise captures the dominant real-world dynamics accurately enough for lane-keeping controller design and tuning.

---

## 4. Final Decision & Architecture Summary

We select the **Custom Lightweight FPV Simulator** (`src/simulator/`) because it maximizes **visual similarity to the real course mat**, guarantees **zero-friction setup (KISS)** for non-CS students, runs **well above 30 FPS on any laptop CPU**, supports **instant layout changes** (preset tracks including a replica of the physical course mat, a fast oval, and tight S-curves), and plugs directly into the exact same `src/perception.py`, `src/controller.py`, and `src/recorder.py` pipeline used for real FPV videos and the physical RC car.

### Key Fidelity Parameters (Implemented in `src/simulator/`)
- **Track Layouts:** 8 built-in presets including **3 physical classroom replicas** — `course_mat` (1:1 serpentine vinyl mat with sand infields, blue river, tire barriers, and parking lot), `pink_board` (pink foam board with black solid borders, black dashed center line, and red arrow emblem on grey tiled floor), and `white_board` (white foam board `#1` with black solid borders, shorter black dashes, and blue start line on alternating dark charcoal/grey floor tiles) — plus `double_hairpin`, `s_chicane`, `grand_prix`, `oval`, and `wavy`, and `--mirror` reversed variants (16 total test layouts).
- **Camera Geometry:** Low roof mount (`cam_height_m = 0.048 m` / `4.8 cm`), slight upward tilt (`cam_pitch_deg = -1.5°`), wide-angle horizontal FOV (`hfov_deg = 108.0°`), gentle wide-angle barrel lens distortion (`lens_distortion = 0.10`), subtle corner vignette, and `640x360` resolution placing the horizon near `y ≈ 53%` of frame height — closely matching the physical mini RC car's roof camera in `videos/2026110811251900.mp4`.
- **Control Dynamics:** Direct `Wheel (0–100%)` and `Speed (0–100%)` input with kinematic bicycle steering (`wheelbase_m = 0.10 m`, `max_steer_deg = 30°`, `max_speed_mps = 1.2 m/s`), first-order actuator lag (`steer_tau_s = 0.08 s`, `speed_tau_s = 0.25 s`), and 1-frame command latency.

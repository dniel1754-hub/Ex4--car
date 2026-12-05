🏎️ The Amazing Race: Autonomous FPV Mini RC Car

A complete, beginner-friendly, real-time autonomous driving system for a mini remote-controlled (RC) car—controlled entirely by your computer and operated right from your smartphone.

🌟 What Is This Project? (Plain English Explanation)

Imagine putting a tiny live-streaming camera on the roof of a toy race car so you can see the track from the driver's seat. This is called FPV (First-Person View).

Normally, a human uses a remote control to steer the car. In this project, we remove the human driver completely. Instead, a computer watches the live video feed, figures out where the road is in real time, and sends steering and speed commands back to the car automatically.

The Goal: Complete as many full laps around a racing mat as possible in 1 minute without ever leaving the lane.

The Minimum Passing Bar: Complete at least 1 full lap in under 1 minute without going off-track—even if the track layout changes!

The Philosophy (KISS — Keep It Simple, Stupid): Everything in this repository is designed to be easy to understand, fun to use, and operable by any student—even with zero programming background.

🧠 How Does the Car "Think"?

Our system works in a continuous, lightning-fast loop (30+ times every second), just like a real human driver:

  [ 📷 FPV Camera ] 
         │  (1. Sees the road)
         ▼
  [ 👁️ Hybrid Perception ] ──► Finds the center of the lane & draws a Yellow Line
         │  (2. Measures how far off-center the car is)
         ▼
  [ 🧠 Smart Controller ]  ──► Calculates Wheel (%) and Speed (%) + Checks Safety
         │  (3. Sends commands automatically)
         ▼
  [ 🏎️ Mini RC Car ]       ──► Steers and drives itself! (No human touching the controls)


Seeing the Road (Hybrid Perception): Using computer vision (OpenCV), the computer looks at the bottom half of the video (ignoring chairs and people in the room), finds the white dashed center line and track edges, and draws a bright yellow center line on the screen. If the dashed line disappears for a split second, a built-in memory & smoothing system remembers where the road was so the car doesn't panic.

Deciding How to Drive (PID Controller + Adaptive Speed):

Steering (Wheel): Measured from 0% (full left) to 100% (full right), where 50% means driving straight ahead. The controller smoothly steers the car back toward the yellow line.

Speed (Speed): Measured from 0% (stop) to 100% (full throttle). The car automatically speeds up on straightaways and slows down for sharp turns so it stays safely inside the lane. (No reverse gear is needed!)

Automatic Safety Net (Failsafe): If the camera signal freezes for more than 0.5 seconds or the car completely loses sight of the track, the system automatically hits the brakes (Speed: 0%) to prevent crashes.

📱 Smartphone Web App (With Live Tuning!)

You don't need to touch a single line of code to run a race. The project includes a simple web app that opens right in your smartphone's browser:

Live Video Feed: Watch what the car sees in real time, complete with the yellow center line and live Wheel / Speed percentages.

One-Tap Control: Big, friendly Start / Stop buttons and a 1-Minute Race Timer.

Live Tuning Sliders: Need to adjust how aggressively the car steers or its top speed because the classroom lighting or floor grip changed? Just slide a bar on your phone—no restarting required!

Automatic Race Recorder: Every race automatically saves 3 synchronized files:

original.mp4 — The raw video from the car's camera.

overlay.mp4 — The video with the yellow center line and Wheel/Speed numbers drawn on top.

commands.csv — A spreadsheet recording <time, frame, wheel, speed> for every single video frame.

🎮 Custom FPV Simulator

Before putting the real physical car on the track, we test and perfect our driving brain inside a custom, lightweight FPV simulator. It mimics the exact low-angle camera view, dashed white lines, and red-and-white curbs of our physical racing mat—allowing us to test new track layouts safely and rapidly.

📁 Repository Structure

├── docs/
│   ├── SOW.md                  # Statement of Work (Project plan, milestones & boundaries)
│   ├── SRS.md                  # Software Requirements Specification (Detailed technical rules)
│   └── sim_review.md           # Technical review of FPV simulators
├── src/
│   ├── perception.py           # Road detection, memory fallback & yellow line overlay
│   ├── controller.py           # PID steering, adaptive speed & Failsafe logic
│   ├── recorder.py             # Saves original video, overlay video & CSV logs
│   ├── simulator/              # Custom lightweight FPV car simulator
│   └── web_app/                # FastAPI server & smartphone web interface (Live Tuning)
├── tests/                      # Automated tests & performance benchmarks
├── recordings/                 # Saved race videos and CSV data
├── requirements.txt            # List of required Python packages
└── README.md                   # You are here!


🚀 Quick Start Guide (For Anyone!)

Step 1: Install Prerequisites

Make sure you have Python 3.10+ installed on your computer. Open your terminal (or Command Prompt) inside the project folder and run:

pip install -r requirements.txt


Step 2: Launch the System

Start the web server by running:

uvicorn src.web_app.main:app --host 0.0.0.0 --port 8000


Step 3: Connect Your Smartphone

Make sure your phone and computer are on the same Wi-Fi network.

Open your phone's browser (Safari / Chrome) and type: http://<YOUR_COMPUTER_IP>:8000

Press Start Autonomous Race and watch the car drive itself!

📚 Project Documentation

📋 Statement of Work (SOW) — What we are building, our step-by-step milestones, and what is in/out of scope.

📐 Software Requirements Specification (SRS) — Exact functional, safety, and performance requirements.

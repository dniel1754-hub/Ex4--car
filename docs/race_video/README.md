# Best real-car run (v2.5, 27.12.2026)

[![FPV run](preview_fpv.gif)](best_run_v2.5_overlay.mp4) [![Top view](preview_top.gif)](best_run_top_view.mp4)

Click a preview for the full video. Both show the same run: left from the car's camera, right
filmed from above with a phone.

`best_run_v2.5_overlay.mp4`: the car's own FPV camera with the tracker overlay (yellow: the lane
path it follows; top right: processing time, FPS and software version). Recording
`car_172_16_11_1_20261227_174017`.

- 33 s driving on the class pink board, no failsafe stop and no backup needed.
- About one lap every 8.8 s (the same corridor view returns every ~265 frames), so roughly
  3.7 laps in the run.
- `best_run_v2.5_commands.csv`: the command sent for every frame (time, frame, wheel %, speed %;
  wheel 50 = straight, speed below 0 = reverse).

Settings: `start-car-reverse.cmd` (backup 0.35 s at 80 % reverse), centre line (wide entry 0),
max speed raised from the slider during the run (up to 97 %).

`best_run_top_view.mp4`: the same run filmed from above with a phone (65 s, 27.12.2026).

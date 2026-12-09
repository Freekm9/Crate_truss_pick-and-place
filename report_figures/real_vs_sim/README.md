# Real vs simulated paths page

Side-camera video of the real robot next to a 3D twin following the logged MoveIt plan, on one clock, with the
measured arm overlaid, the gripper distance over time and per-move numbers.

Published at https://claude.ai/artifact/GKQxcijmVFMeQX7ZBLC17m (private; share from the page).

The twin replays the logged plan: it is not a physics simulation. The measured arm comes from the joint encoders
through the same kinematic model, so link or finger bending and calibration errors only show in the video.

Rebuild, in this order, from `experiments/trajectories` and `experiments/planning_metrics/videos`:

    python3 sync.py        # places each move in its video (log timestamps have 1 s resolution) -> sync.json
    python3 calib.py OUT.jpg   # side-camera pose from hand-picked image points -> camera.json + overlay check image
    python3 metrics.py     # planned vs measured per move -> metrics.json
    gcc -O2 h264_transcode.c -o h264_transcode $(pkg-config --cflags --libs libavformat libavcodec libavutil libswscale)
    python3 transcode_all.py ./h264_transcode   # browser-playable copies -> site/clips (git-ignored)
    ./run_replans.sh       # about 1 h: other planners on each real pre-grasp move, in an isolated sim (ROS master 11313),
                           # nothing executed -> experiments/real_vs_sim_replans/plans.jsonl (resumes when restarted)
    python3 build.py       # -> site/data (git-ignored); moves without all 50 plans yet are left out

The 6 Nov planner crates (trajectory tags `planners crateN name`, run ids 100+N; crate 1 left out because the camera was turned during it) are
stitched with `python3 stitch_planner_runs.py ./h264_transcode`: one video per crate in `experiments/planning_metrics/videos_full_runs` and
`site/clips/crateN.mp4`, with clip offsets in `stitch.json`. `calib_nov6.py` + `calib_nov6_points.json` give their camera (`camera_nov6.json`), and the
E4 summary and planner statistics stay E4-only. `run_replans.sh` needs the robot stack to be down.

Open locally: `cd site && python3 -m http.server`, then browse to http://localhost:8000.

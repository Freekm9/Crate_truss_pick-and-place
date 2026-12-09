# Live planner feedback

Choose a pick point in a recorded crate scan and see how each MoveIt planner would move from the capture pose to the
pre-grasp pose. Plans only, in a simulator on ROS master 11316. Nothing can be sent to the robot, and the server refuses
to start on the robot's master (11311).

    ./run_live.sh            # starts with 10 cm fingers; ./run_live.sh 0.05 for 5 cm; Ctrl-C stops the simulator and the server
    LIVE_NICE=19 ./run_live.sh   # lower priority while the robot is in use

Then open http://localhost:8765. In VS Code, the Ports panel forwards this port if the browser runs outside the container.
The page loads three.js from a CDN, so the browser needs internet access. Don't run it during a benchmark: it changes the
benchmark's planning times.

The server uses the benchmark's own functions, so results compare with the 10 cm and 5 cm experiments: orientation choice
(test_crate_reachability, as simple_pick_point), crate contents carved as in the benchmark (`gripper`), nearest-IK joint
goal with the 180-degree roll, `plan_query` and `path_metrics`. Scans come from `experiments/hard_points/points_low.json`
(low edge and packed layouts) and the October points file.

Pick controls: click the map to choose a point (snap off makes a free point anywhere), then adjust it with the left-right,
near-far, height and stem direction sliders. Moving it with the position sliders keeps height and yaw and makes it a free point.

Remove scan points above the rim (on by default): the low scans hold about 23 cm tall phantom columns in the same place across layouts. With them, PTP, LIN and CHOMP fail on low picks; without them they all succeed on the 30 tested picks. Untick it to see the effect. The benchmark in `quality_low_*` ran with those columns.

Limits: only the capture to pre-grasp move, from saved scans, not the live camera. RRT* keeps its fixed 1 s and 5 s budgets
(the planning time setting applies to the other planners). A plan that has started can't be stopped, so a new request waits
for it. Finger length (0, 5 or 10 cm) is switched on the page: the server exits with code 3 and run_live.sh restarts the simulator
with the new robot model (about 30-40 s); the page waits, keeps its pick point and plans it again. Only works when started with
run_live.sh (server.py alone shows the length but can't switch).

Start pose: capture pose (default, the robot's), MoveIt's ready pose, the place pose (as if picking right after a drop-off,
without going back to scan), or a custom straight-down gripper position (x, y, height, yaw in the robot base frame; its joints
are the IK solution nearest the capture pose, checked against the crate and floor but not the crate contents). The pre-grasp goal
is the IK solution nearest the chosen start, as on the robot. The benchmark only used the capture pose.

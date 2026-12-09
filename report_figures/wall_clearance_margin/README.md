# Wall clearance and safety margin (blocked starts, 10 cm fingers)

Scripts behind the 0 / 1 / 2 cm safety-margin comparison in the thesis (Tables on margin and place moves).

- `run_margin.sh` – runs the blocked-start planner benchmark with a given robot link padding.
- `set_padding.py` – sets MoveIt link padding on the running move_group.
- `post_metrics.py` – exact-mesh wall clearance (fingers at pre-grasp opening, 12.5 mm),
  TOTG execution time at 100 % velocity scaling, and executed time at 30 %.
- `compare_margin.py`, `compare3.py`, `bestof3.py` – compare 0/1/2 cm on the pairs feasible at 2 cm.
- `place_analysis.py`, `straight_totg.py`, `robot_time.py` – place-start moves and time bounds.
- `clearance_check.py`, `where_check.py`, `goal_clear.py`, `goal_contacts.py` – locate wall clipping
  between MoveIt's discrete collision checks (longest_valid_segment_fraction 0.005).
- `*.csv` – resulting tables.

Raw run outputs live in `experiments/` (gitignored, too large).

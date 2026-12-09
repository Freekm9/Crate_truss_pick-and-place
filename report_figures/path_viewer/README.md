# Planner path replay page

Interactive 3D replay (three.js) of the saved planner-quality benchmark paths: time slider over the
retimed execution time, per grasp point all planners side by side, gripper pose now / at the goal /
at the grasp, arm of the followed planner, progress chart and per-planner metrics table.

Published at https://claude.ai/artifact/2wJ2a8cC9wL5r3GtjzWowg (private; share from the page).

- `build.py` reads five runs in `experiments/planner_benchmark` (simplified + raw variants): whole crate
  `quality_20261020` (10 cm fingers) and `quality_finger5cm`, low in the crate `quality_low_10cm` and
  `quality_low_5cm` (both contaminated by floating scan blobs, kept for comparison, 24 goals per file) and `quality_low_filtered_{0,5,10}cm`
  (blobs removed; 0 = stock fingers). `python3 build.py lowf0 lowf10` builds those runs into the existing index.
  The published artifact holds at most 511 files, hence 12 goals per file for the filtered runs (434 files in total, 8 Nov). It writes `site/data/` (index.json with per-goal stats and a per-move summary, one file per
  6 goals, truss clouds per scan; ~87 MB, git-ignored, regenerate with `python3 build.py`).
- `site/index.html` is the page; it loads `data/index.json` and then only the selected goal's file.
- Open locally: `cd site && python3 -m http.server` and browse to http://localhost:8000.

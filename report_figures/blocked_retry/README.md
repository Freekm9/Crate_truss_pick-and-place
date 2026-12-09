# Retry variant on the blocked starts (run of 11 Nov 2026)

RRT-Connect and BiTRRT replanned until joint path ratio <= 1.5 or <= 1.3 (max 20 tries,
shortest kept, planning time summed). The raw results CSV of this run is NOT on this machine;
the only copy found is the data of the path-replay page
(https://claude.ai/artifact/2wJ2a8cC9wL5r3GtjzWowg, files data/index.json and data/fblk10_*.json).

    python3 pool_retry.py <folder containing data/index.json and data/fblk10_*.json>

pools all 360 start/goal pairs x 5 repeats. Check: plain BiTRRT/RRT-Connect from the same files
reproduce report table tab_pq_blocked exactly. Output used for report table tab_pq_retry.tex.

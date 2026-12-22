#!/usr/bin/env python3
"""Box side: time a `serve` plan (decode / head graphs) with zero inputs: loop_bench.py PLAN MARK1 MARK2 [N].
Prints mean / min / max microseconds of `run MARK1 MARK2` over N runs (after 3 warm-ups)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loop_box as lb  # noqa: E402

plan, a, b = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 30
lb.OUT.mkdir(parents=True, exist_ok=True)
d = lb.Daemon(Path(plan), lb.OUT / "daemon_bench.log")
ts = []
for i in range(N + 3):
    t0 = time.time()
    us = d.run(a, b)
    if i >= 3:
        ts.append(us)
print(f"BENCH {plan} {a}->{b}: mean {np.mean(ts) / 1e3:.2f} ms  min {np.min(ts) / 1e3:.2f}  max {np.max(ts) / 1e3:.2f} "
      f"p50 {np.median(ts) / 1e3:.2f}  p10 {np.percentile(ts, 10) / 1e3:.2f}  p90 {np.percentile(ts, 90) / 1e3:.2f} (n={N})", flush=True)
d.close()

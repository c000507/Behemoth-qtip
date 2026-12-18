#!/usr/bin/env python3
"""Where does the daemon RSS growth of the soak come from? (box side) loop_rss.py PLAN
Starts the serve plan WITHOUT weights (buffers uninitialised; the graphs run on whatever is there, only the host-side behaviour matters)
and measures the RSS of the neffchain daemon around N repetitions of: run d0->h1 only / write SI only / read tokens only / all three."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loop_box as lb  # noqa: E402
import loop_soak as sk  # noqa: E402

plan = Path(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
d = lb.Daemon(plan, lb.OUT / "daemon_rss.log")
pid = d.p.pid
si = {k: v for k, v in __import__("json").loads((plan.parent / "si.json").read_text()).items()}
nbytes = si["bytes"]
blob = np.zeros(nbytes, np.uint8)


def rss():
    return sk.rss_kb(pid) / 1024


def phase(name, fn):
    r0 = rss()
    t0 = time.time()
    for _ in range(N):
        fn()
    print(f"{name:28s} {N} reps  {(time.time() - t0) / N * 1e3:7.3f} ms/rep  RSS {r0:8.1f} -> {rss():8.1f} MB  ({(rss() - r0) / N * 1e3:+.2f} KB/rep)", flush=True)


print("start RSS", rss(), flush=True)
phase("run d0->h1", lambda: d.run("d0", "h1"))
phase("run d0->h1 (again)", lambda: d.run("d0", "h1"))
phase("write SI x2 cores", lambda: d.wmany([(f"SI_r{r}", blob, 0) for r in range(2)]))
phase("read HRES x2", lambda: d.rmany([(f"HRES_r{r}", 0, 64) for r in range(2)]))
phase("all (w, run, r)", lambda: (d.wmany([(f"SI_r{r}", blob, 0) for r in range(2)]), d.run("d0", "h1"), d.rmany([(f"HRES_r{r}", 0, 64) for r in range(2)])))
d.close()

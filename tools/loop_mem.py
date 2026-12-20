#!/usr/bin/env python3
"""Box side: host-memory growth of the neffchain daemon per decode step, split by the allocator's own counters.

    loop_mem.py PLAN [N] [MARK1 MARK2]

Runs `run MARK1 MARK2` (default d0 h1) N times on a plan WITHOUT weights (host behaviour only) in 4 equal phases and prints, per
phase, the growth per repetition of VmRSS, glibc in-use bytes (mallinfo2 uordblks), mmap'd bytes and the arena size (the daemon's
`mem` command), then the effect of malloc_trim(0). Reading: in-use growing = live allocations inside libnrt (a leak or an
unbounded log / trace); arena growing with flat in-use = fragmentation; RSS falling after trim = free-list memory.
Plan variants with `env NAME VALUE` lines in front test runtime knobs (docs/neuron-loop.md section 17)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loop_box as lb  # noqa: E402

plan = Path(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
a, b = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("d0", "h1")
d = lb.Daemon(plan, lb.OUT / f"daemon_mem_{plan.stem}.log")


def mem(opt=""):
    r = d.cmd(f"mem {opt}".strip())
    return {k: int(v) for k, v in (x.split("=") for x in r.split()[1:])}


for _ in range(20):
    d.run(a, b)
m0 = mem()
print(f"MEM {plan.stem}: start rss {m0['rss_kb'] / 1024:.1f} MB inuse {m0['inuse'] / 1e6:.1f} MB mmap {m0['mmap'] / 1e6:.1f} MB arena {m0['arena'] / 1e6:.1f} MB", flush=True)
first = m0
PH = int(__import__("os").environ.get("MEM_PHASES", "4"))
for ph in range(PH):
    t0 = time.time()
    for _ in range(N // PH):
        d.run(a, b)
    m1 = mem()
    n_ = N // PH
    print(f"MEM {plan.stem}: phase {ph} rss {m1['rss_kb'] / 1024:.1f} MB; {n_} reps {(time.time() - t0) / n_ * 1e3:6.2f} ms/rep  per rep: rss {(m1['rss_kb'] - m0['rss_kb']) / n_:+.3f} KB  "
          f"inuse {(m1['inuse'] - m0['inuse']) / n_ / 1024:+.3f} KB  mmap {(m1['mmap'] - m0['mmap']) / n_ / 1024:+.3f} KB  "
          f"arena {(m1['arena'] - m0['arena']) / n_ / 1024:+.3f} KB", flush=True)
    m0 = m1
mt = mem("trim")
print(f"MEM {plan.stem}: TOTAL {N} reps per rep: rss {(m0['rss_kb'] - first['rss_kb']) / N:+.3f} KB inuse {(m0['inuse'] - first['inuse']) / N / 1024:+.3f} KB; "
      f"after malloc_trim: rss {m0['rss_kb'] / 1024:.1f} -> {mt['rss_kb'] / 1024:.1f} MB", flush=True)
d.close()

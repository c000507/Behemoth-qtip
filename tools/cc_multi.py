#!/usr/bin/env python3
"""Isolate the multi-collective-NEFF failure (docs/neuron-collectives.md 4):
build cc_synth graphs with chosen knobs, run tools/neurond/ccmulti on the
trn1 box for a list of experiments (each its own process, 120 s timeout).

    python3 tools/cc_multi.py WORKDIR

Graphs: NAME = (cc_synth VARIANTS key, overrides). Experiments: (MODE,
[NAME, ...]); see ccmulti.cpp for MODEs. Results -> WORKDIR/out/post.log.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cc_synth  # noqa: E402
import neffchain_run  # noqa: E402

GRAPHS = {
    "A1": ("ours", {}),                                   # 1 all-reduce, sem 40, offsets 0 / 20480
    "B8": ("b8", {}),                                     # 8 chained, sem 40
    "B8off": ("b8", {"voff": 1 << 20}),                   # B8 with its virtual windows 1 MiB higher
    "B8sem": ("b8", {"cc_sem": 48}),                      # B8 on its own completion semaphore
    "B8offsem": ("b8", {"voff": 1 << 20, "cc_sem": 48}),
    "B8ch1": ("b8", {"channel": 1}),
    "A1b": ("ours", {"voff": 1 << 20, "cc_sem": 48}),     # a second single all-reduce graph, disjoint
}

EXPS = [
    ("all", ["A1", "B8"]),          # the failing pair
    ("all", ["B8", "A1"]),
    ("onlylast", ["A1", "B8"]),     # load-time or execute-time?
    ("rev", ["A1", "B8"]),
    ("unload", ["A1", "B8"]),       # unload before loading the next
    ("reload", ["A1", "B8"]),
    ("all", ["A1", "B8off"]),       # disjoint virtual windows
    ("all", ["A1", "B8sem"]),       # disjoint completion semaphores
    ("all", ["A1", "B8offsem"]),
    ("all", ["A1", "A1b"]),         # two different single-all-reduce graphs
    ("all", ["A1", "B8ch1"]),       # another channel id
]

PRE = r'''set -u
g++ -std=c++20 -O2 -I/opt/aws/neuron/include -o ccmulti ccmulti.cpp -L/opt/aws/neuron/lib -lnrt -pthread \
    -Wl,-rpath,/opt/aws/neuron/lib 2>&1 | tail -3
: > results.txt
'''


def main(work: Path, exps=EXPS, graphs=GRAPHS):
    plan = work / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    for r in range(2):
        rng.standard_normal(5120).astype(np.float32).tofile(plan / f"x{r}.bin")
    used = sorted({g for _, gs in exps for g in gs})
    for g in used:
        base, ov = graphs[g]
        kw = dict(cc_synth.VARIANTS[base])
        kw.update(ov)
        p = cc_synth.emit_allreduce(work / f"e_{g}", name=g, **kw)
        (plan / f"{g}.neff").write_bytes(p.read_bytes())
    reps = {g: dict(cc_synth.VARIANTS[graphs[g][0]], **graphs[g][1]).get("reps", 1) for g in used}
    (plan / "ccmulti.cpp").write_text((Path(__file__).resolve().parent / "neurond" / "ccmulti.cpp").read_text())
    pre = PRE
    for mode, gs in exps:
        args = " ".join(f"{g}.neff:{reps[g]}" for g in gs)
        pre += (f'echo "=== {mode} {" ".join(gs)}" >> results.txt\n'
                f'timeout 120 ./ccmulti {mode} x0.bin x1.bin {args} 2>/dev/null | grep -v "CCOM WARN" >> results.txt; '
                f'echo "rc=$?" >> results.txt\n')
    (plan / "pre.sh").write_text(pre)
    (plan / "post.sh").write_text("cat results.txt\n")
    (plan / "plan.txt").write_text("iters 1\n")
    neffchain_run.run(plan, work / "out", timeout=300, pre_timeout=120 * len(exps) + 120)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

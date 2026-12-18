#!/usr/bin/env python3
"""Prefill -> decode handoff on the direct path: decode of position 2047 from the fp8 cache that the fp8 prefill
(tools/prefill8_tp.py chain 40 16 5 /home/ubuntu/work/handoff8) wrote for positions 0..2046, B = 2 rows (both the
same prompt), S = 2048, POS = 2047. Checked against the f64 forward of the 2176-token prompt (row 2047).

usage: python3 tools/handoff_tp.py WORKDIR [L=40] [K=5]
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_stream as bt  # noqa: E402
import neffchain_run  # noqa: E402
import real_layer as rl  # noqa: E402
from direct_plan import ChainPlan  # noqa: E402

HAND = os.environ.get("PF_HAND", "/home/ubuntu/work/handoff8")
PREF = os.environ.get("PF_CACHE", "/home/ubuntu/work/prefref")
ENVX = f"export PF_SEED={os.environ.get('PF_SEED', 4000)} PF_POSH={int(os.environ.get('PF_S', 2048)) - 1}\n"
BREF = "/home/ubuntu/work/batchref"
PY = "/opt/aws_neuronx_venv_jax_0_9/bin/python"


def main(work: Path, L=40, K=5, B=2, S=int(os.environ.get('PF_S', 2048))):
    c = bt.Cfg(B, kv8=True, CH=512, H=5120, NQ=16, NKV=4, S=S, I=16384, POS=S - 1, eps=1e-5, theta=1e9)
    p = ChainPlan(work / "plan")
    for m in rl.MODULES + ("batch_stream.py", "batch_prep.py", "prefill_prep.py"):
        shutil.copy(rl.TOOLS / m, p.root / m)
    gsz = [K] * (L // K)
    neffs = {K: p.neffs._get(f"hd{B}k{K}", lambda d: bt.emit(d, c, name=f"hd{B}k{K}", layers=K))}
    sh = bt.in_shapes(c)
    sizes = {}
    RB = 4 * B * c.H
    p.lines.append("ccload 2")
    for l in range(L):
        for r in range(2):
            p.lines.append(f"core {r}")
            for i, s_ in enumerate(sh):
                if i == 0 and l > 0:
                    continue
                nm = f"L{l}_r{r}_{i}"
                nb = 4 * int(np.prod(s_))
                sizes[nm] = nb
                p.lines.append(f"buf {nm} {nb} {nm}.bin")
            p.buf(f"Y{l}_{r}", RB)
    (p.root / "sizes.json").write_text(json.dumps(sizes))
    l0 = 0
    for g, kg in enumerate(gsz):
        p.lines.append("par on")
        for r in range(2):
            p.lines.append(f"core {r}")
            ins = [f"L0_r{r}_0" if g == 0 else f"Y{l0 - 1}_{r}"] + \
                [f"L{l}_r{r}_{i}" for l in range(l0, l0 + kg) for i in range(1, len(sh))]
            p.step(neffs[kg], [f"input{i}={nm}" for i, nm in enumerate(ins)], [f"output0=Y{l0 + kg - 1}_{r}"])
        p.lines.append("par off")
        l0 += kg
    for r in range(2):
        p.lines.append(f"core {r}")
        p.view(f"Y{r}", f"Y{L - 1}_{r}", 0, RB)
        p.out(f"Y{r}")
    (p.root / "pre.sh").write_text(f"{ENVX}set -e\n{PY} batch_prep.py ref {BREF} 1 {L}\n"
                                   f"{PY} batch_prep.py prep . {BREF} {B} {L} 1 1 {S} 512 {HAND}\n")
    (p.root / "post.sh").write_text(f"{ENVX}{PY} batch_prep.py posthand \"$1\" {B} {L} {HAND} {PREF}\nrm -f ./*.bin\n")
    p.write(iters=10, bench=0)
    out = work / "out"
    so = neffchain_run.run(p.root, out, timeout=600, pre_timeout=5400)
    chain = [x for x in so.splitlines() if x.startswith("chain")]
    if chain:
        tok = float(chain[0].split("avg")[1].split()[0])
        print(f"RESULT decode B={B} S={S}: step {tok / 1000:.2f} ms")
    if (out / "post.log").exists():
        print((out / "post.log").read_text())


if __name__ == "__main__":
    a = sys.argv[1:]
    main(Path(a[0]), int(a[1]) if len(a) > 1 else 40, int(a[2]) if len(a) > 2 else 5)

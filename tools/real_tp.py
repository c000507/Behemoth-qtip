#!/usr/bin/env python3
"""Full Devstral (40 real fp8 layers) tensor-parallel over the trn1's two
NeuronCores, the way the serving engine splits it (TP=2): rank r holds the
engine's rank-r shards - q/k/v (16 q heads / 4 kv heads), gate/up output
columns, o/down input rows - its own KV-cache heads and replicated norms.

Per layer, both cores run concurrently (neffchain 'par'):
  A_r = attention half (block_stream attn-only):   x + o_partial_r
  host all-reduce  h1 = A_0 + A_1 - x              (hlin, into both cores)
  B_r = MLP half (block_stream mlp-only, input h1): h1 + down_partial_r
  host all-reduce  y  = B_0 + B_1 - h1             (= next layer's x)
4 launches + 2 host exchanges per layer. Inputs built box-side
(real_prep.py tp-prep); logits vs the f64 full-model reference box-side.

usage: python3 tools/real_tp.py WORKDIR [L=40]
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import block_stream as b  # noqa: E402
import neffchain_run  # noqa: E402
import real_layer as rl  # noqa: E402
from direct_plan import ChainPlan  # noqa: E402

PRE = r'''set -e
PY=/opt/aws_neuronx_venv_jax_0_9/bin/python
t0=$(date +%s)
$PY real_prep.py tp-prep . {L}
echo "prep seconds: $(( $(date +%s) - t0 ))"
'''
POST = r'''/opt/aws_neuronx_venv_jax_0_9/bin/python real_prep.py stack-post . "$1"
rm -f ./*.bin
'''


def main(work: Path, L: int = 40, combine=False, cc=False, K=1):
    if combine:
        return main_combine(work, L)
    if cc:
        return main_cc(work, L, K)
    c = b.Cfg(H=5120, NQ=16, NKV=4, S=128, I=16384, POS=127, eps=1e-5, theta=1e9)
    p = ChainPlan(work / "plan")
    for mname in rl.MODULES:
        shutil.copy(rl.TOOLS / mname, p.root / mname)
    sizes = {}
    sh = b.in_shapes(c, fp8=True, gdev=True)
    nA = p.neffs._get("tpA", lambda d: b.emit(d, c, name="tpA", fp8=True, gdev=True, mlp=False))
    nB = p.neffs._get("tpB", lambda d: b.emit(d, c, name="tpB", fp8=True, gdev=True, attn=False))
    RB = c.H * 4                                     # one hidden row
    for l in range(L):
        for r in range(2):
            p.lines.append(f"core {r}")
            for i, s in enumerate(sh):
                nm = f"L{l}_r{r}_{i}"
                nb = 4 * int(np.prod(s))
                sizes[nm] = nb
                init = (i != 0 or l == 0)
                p.lines.append(f"buf {nm} {nb}" + (f" {nm}.bin" if init else ""))
                p.sizes[nm] = nb
            p.buf(f"A{l}_{r}", 2 * RB); p.buf(f"B{l}_{r}", 2 * RB); p.buf(f"H{l}_{r}", 2 * RB)
            p.buf(f"KA{l}_{r}", 2 * 2 * c.NKV * 128 * 4); p.buf(f"KB{l}_{r}", 2 * 2 * c.NKV * 128 * 4)
            for nm in (f"A{l}_{r}", f"B{l}_{r}", f"H{l}_{r}", f"L{l}_r{r}_0"):
                p.view(nm + "row", nm, 0, RB)
    p.lines.append("core 0")
    p.buf("YTPB", 2 * RB)
    p.view("YTP", "YTPB", 0, RB)
    (p.root / "sizes.json").write_text(json.dumps(sizes))
    for l in range(L):
        p.lines.append("par on")
        for r in range(2):
            p.lines.append(f"core {r}")
            p.step(nA, [f"input{i}=L{l}_r{r}_{i}" for i in range(len(sh))], [f"output0=A{l}_{r}", f"output1=KA{l}_{r}"])
        p.lines.append("par off")
        p.lines.append(f"hlin H{l}_0row,H{l}_1row 1*A{l}_0row,1*A{l}_1row,-1*L{l}_r0_0row")
        p.lines.append("par on")
        for r in range(2):
            p.lines.append(f"core {r}")
            p.step(nB, [f"input{i}={(f'H{l}_{r}' if i == 0 else f'L{l}_r{r}_{i}')}" for i in range(len(sh))],
                   [f"output0=B{l}_{r}", f"output1=KB{l}_{r}"])
        p.lines.append("par off")
        dst = f"L{l + 1}_r0_0row,L{l + 1}_r1_0row" if l + 1 < L else "YTP"
        p.lines.append(f"hlin {dst} 1*B{l}_0row,1*B{l}_1row,-1*H{l}_0row")
    p.out("YTP")
    (p.root / "pre.sh").write_text(PRE.format(L=L))
    (p.root / "post.sh").write_text(POST)
    p.write(iters=5, bench=0)
    out = work / "out"
    neffchain_run.run(p.root, out, timeout=5400)
    t = (out / "timing.txt").read_text().splitlines() if (out / "timing.txt").exists() else []
    av = lambda key: [float(x.split("avg")[1].split()[0]) for x in t if x.startswith("step") and key in x]
    a, bb, h = av("tpA.neff"), av("tpB.neff"), av("hlin")
    chain = [x for x in t if x.startswith("chain")]
    if a:
        tok = float(chain[0].split("avg")[1].split()[0]) if chain else float("nan")
        print(f"L={L} TP=2: per token {tok / 1000:.2f} ms -> {1e6 / tok:.1f} tokens/s (layers only, batch 1)")
        print(f"  per layer: attention half {np.mean(a):.1f} us (per core, concurrent), MLP half {np.mean(bb):.1f} us, "
              f"2 host exchanges {np.mean(h) * 2:.1f} us; sum {np.mean(a) / 1 + np.mean(bb) + 2 * np.mean(h):.1f} us "
              f"(attention/MLP averaged over both cores' threads)")
        print("  ", chain[0] if chain else "")
    if (out / "post.log").exists():
        print((out / "post.log").read_text())


def main_combine(work: Path, L: int):
    """Exchange inside the graphs: every graph writes its row output into a
    host-placement tensor (NRT_TENSOR_PLACEMENT_HOST) and the next graphs on
    BOTH cores DMA both partial rows in and combine them on the PE
    (block_stream combine=True: x = -state + P0 + P1). The host only queues
    launches: 2 concurrent launch pairs per layer, no host exchange."""
    c = b.Cfg(H=5120, NQ=16, NKV=4, S=128, I=16384, POS=127, eps=1e-5, theta=1e9)
    p = ChainPlan(work / "plan")
    for mname in rl.MODULES:
        shutil.copy(rl.TOOLS / mname, p.root / mname)
    sizes = {}
    sh = b.in_shapes(c, fp8=True, gdev=True)          # the 22 base inputs (combine adds 3)
    nA = p.neffs._get("tpcA", lambda d: b.emit(d, c, name="tpcA", fp8=True, gdev=True, mlp=False, combine=True))
    nB = p.neffs._get("tpcB", lambda d: b.emit(d, c, name="tpcB", fp8=True, gdev=True, attn=False, combine=True))
    RB = 2 * c.H * 4
    KV = 2 * 2 * c.NKV * 128 * 4
    cmb = np.zeros((6, 2), np.float32)
    cmb[0, 0] = cmb[1, 1] = -1
    cmb[2, 0] = cmb[3, 1] = cmb[4, 0] = cmb[5, 1] = 1
    cmb.tofile(p.root / "cmb.bin")
    np.zeros((2, c.H), np.float32).tofile(p.root / "zrow.bin")
    for r in range(2):
        p.lines.append(f"core {r}")
        p.lines.append(f"buf CMB{r} {cmb.nbytes} cmb.bin")
        p.lines.append(f"buf Z{r} {RB} zrow.bin")
        p.sizes[f"Z{r}"] = RB
    p.lines.append(f"hostbuf X0 {RB} L0_r0_0.bin")
    p.lines.append(f"hostbuf XZ {RB} zrow.bin")
    for l in range(L):
        for r in range(2):
            p.lines.append(f"core {r}")
            for i, s_ in enumerate(sh):
                if i == 0:
                    continue
                nm = f"L{l}_r{r}_{i}"
                nb = 4 * int(np.prod(s_))
                sizes[nm] = nb
                p.lines.append(f"buf {nm} {nb} {nm}.bin")
            for nm in (f"KA{l}_{r}", f"KB{l}_{r}"):
                p.lines.append(f"buf {nm} {KV}")
            for nm in (f"S{l}_{r}", f"H{l}_{r}"):
                p.lines.append(f"buf {nm} {RB}")
                p.sizes[nm] = RB
            for nm in (f"HA{l}_{r}", f"HB{l}_{r}"):
                p.lines.append(f"hostbuf {nm} {RB}")
                p.sizes[nm] = RB
    sizes["L0_r0_0"] = RB
    sizes["L0_r1_0"] = RB
    (p.root / "sizes.json").write_text(json.dumps(sizes))
    NI = len(sh)
    for l in range(L):
        base = (lambda r: f"Z{r}") if l == 0 else (lambda r: f"H{l - 1}_{r}")
        P0, P1 = ("X0", "XZ") if l == 0 else (f"HB{l - 1}_0", f"HB{l - 1}_1")
        p.lines.append("par on")
        for r in range(2):
            p.lines.append(f"core {r}")
            ins = [base(r)] + [f"L{l}_r{r}_{i}" for i in range(1, NI)] + [P0, P1, f"CMB{r}"]
            p.step(nA, [f"input{i}={nm}" for i, nm in enumerate(ins)],
                   [f"output0=HA{l}_{r}", f"output1=KA{l}_{r}", f"output2=S{l}_{r}"])
        p.lines.append("par off")
        p.lines.append("par on")
        for r in range(2):
            p.lines.append(f"core {r}")
            ins = [f"S{l}_{r}"] + [f"L{l}_r{r}_{i}" for i in range(1, NI)] + [f"HA{l}_0", f"HA{l}_1", f"CMB{r}"]
            p.step(nB, [f"input{i}={nm}" for i, nm in enumerate(ins)],
                   [f"output0=HB{l}_{r}", f"output1=KB{l}_{r}", f"output2=H{l}_{r}"])
        p.lines.append("par off")
    p.lines.append("core 0")
    p.buf("YTPB", RB)
    p.view("YTP", "YTPB", 0, c.H * 4)
    for nm in (f"HB{L - 1}_0", f"HB{L - 1}_1", f"H{L - 1}_0"):
        p.view(nm + "row", nm, 0, c.H * 4)
    p.lines.append(f"hlin YTP 1*HB{L - 1}_0row,1*HB{L - 1}_1row,-1*H{L - 1}_0row")
    p.out("YTP")
    (p.root / "pre.sh").write_text(PRE.format(L=L))
    (p.root / "post.sh").write_text(POST)
    p.write(iters=5, bench=0)
    out = work / "out"
    neffchain_run.run(p.root, out, timeout=5400)
    t = (out / "timing.txt").read_text().splitlines() if (out / "timing.txt").exists() else []
    av = lambda key: [float(x.split("avg")[1].split()[0]) for x in t if x.startswith("step") and key in x]
    a, bb, h = av("tpcA.neff"), av("tpcB.neff"), av("hlin")
    chain = [x for x in t if x.startswith("chain")]
    if a:
        tok = float(chain[0].split("avg")[1].split()[0]) - sum(h)
        pa = [max(a[i], a[i + 1]) for i in range(0, len(a), 2)]
        pb = [max(bb[i], bb[i + 1]) for i in range(0, len(bb), 2)]
        print(f"L={L} TP=2 in-graph exchange: per token {tok / 1000:.2f} ms -> {1e6 / tok:.1f} tokens/s "
              f"(layers only, batch 1; final host sum {sum(h):.1f} us excluded)")
        print(f"  per layer: attention launch {np.mean(pa):.1f} us, MLP launch {np.mean(pb):.1f} us (slower core each), "
              f"sum {np.mean(pa) + np.mean(pb):.1f} us, measured {tok / L:.1f} us")
        print("  ", chain[0] if chain else "")
    if (out / "post.log").exists():
        print((out / "post.log").read_text())


def main_cc(work: Path, L: int, K: int = 1, first: int = 0):
    """K consecutive layers per graph per core with both all-reduces of every
    layer inside it (block_stream tp_cc=True, layers=K: runtime collectives,
    docs/neuron-collectives.md). The graph is layer-agnostic (weights, caches
    and scales are inputs); graph g runs the layer slice
    [first + g*K, first + (g+1)*K). Its input row is graph g-1's output on the
    same core (device resident); the host queues one launch pair per graph."""
    # L % K != 0: a tail graph of L % K layers = a second collective NEFF per core
    # (needs neffchain's lockstep collective loads, docs/neuron-collectives.md 4)
    gsz = [K] * (L // K) + ([L % K] if L % K else [])
    assert first == 0, "tp-prep writes inputs from layer 0"
    c = b.Cfg(H=5120, NQ=16, NKV=4, S=128, I=16384, POS=127, eps=1e-5, theta=1e9)
    p = ChainPlan(work / "plan")
    for mname in rl.MODULES:
        shutil.copy(rl.TOOLS / mname, p.root / mname)
    sizes = {}
    sh = b.in_shapes(c, fp8=True, gdev=True)
    nm_ = "tpcc" if K == 1 else f"tpcc{K}"
    neffs = {}
    for k_ in sorted(set(gsz), reverse=True):
        nk = "tpcc" if k_ == 1 else f"tpcc{k_}"
        neffs[k_] = p.neffs._get(nk, lambda d, k_=k_, nk=nk: b.emit(d, c, name=nk, fp8=True, gdev=True, tp_cc=True,
                                                                     layers=k_))
    RB = 2 * c.H * 4                                     # [M, H] rows
    KV = 2 * 2 * c.NKV * 128 * 4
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
            p.buf(f"KV{l}_{r}", KV)
    (p.root / "sizes.json").write_text(json.dumps(sizes))
    l0 = first
    for g, kg in enumerate(gsz):
        p.lines.append("par on")
        for r in range(2):
            p.lines.append(f"core {r}")
            ins = [f"L0_r{r}_0" if g == 0 else f"Y{l0 - 1}_{r}"] + \
                [f"L{l}_r{r}_{i}" for l in range(l0, l0 + kg) for i in range(1, len(sh))]
            p.step(neffs[kg], [f"input{i}={nm}" for i, nm in enumerate(ins)],
                   [f"output0=Y{l0 + kg - 1}_{r}"] + [f"output{1 + j}=KV{l0 + j}_{r}" for j in range(kg)])
        l0 += kg
        p.lines.append("par off")
    for r, nm in ((0, "YTP"), (1, "YTP1")):
        p.lines.append(f"core {r}")
        p.view(nm, f"Y{first + L - 1}_{r}", 0, c.H * 4)
        p.out(nm)
    (p.root / "pre.sh").write_text(PRE.format(L=L))
    (p.root / "post.sh").write_text(POST.replace("stack-post . \"$1\"",
                                                 "stack-post . \"$1\"\ncmp \"$1/YTP\" \"$1/YTP1\" && echo RANKS_IDENTICAL"))
    p.write(iters=20, bench=0)
    out = work / "out"
    neffchain_run.run(p.root, out, timeout=300, pre_timeout=5400)
    t = (out / "timing.txt").read_text().splitlines() if (out / "timing.txt").exists() else []
    st = [float(x.split("avg")[1].split()[0]) for x in t if x.startswith("step") and "tpcc" in x]
    chain = [x for x in t if x.startswith("chain")]
    if st and chain:
        tok = float(chain[0].split("avg")[1].split()[0])
        pl = [max(st[i], st[i + 1]) for i in range(0, len(st), 2)]
        print(f"L={L} TP=2 K={K} layers per graph per core, 2 in-graph all-reduces per layer: per token "
              f"{tok / 1000:.2f} ms -> {1e6 / tok:.1f} tokens/s (layers only, batch 1)")
        print(f"  per graph launch pair {np.mean(pl):.1f} us (slower core), measured {tok / L:.1f} us/layer")
        print("  ", chain[0])
    if (out / "post.log").exists():
        print((out / "post.log").read_text())


if __name__ == "__main__":
    a_ = [x for x in sys.argv[1:] if not x.startswith("--")]
    kk = [int(x.split("=")[1]) for x in sys.argv if x.startswith("--K=")]
    main(Path(a_[0]), int(a_[1]) if len(a_) > 1 else 40, "--combine" in sys.argv, "--cc" in sys.argv,
         kk[0] if kk else 1)

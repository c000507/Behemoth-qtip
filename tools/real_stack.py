#!/usr/bin/env python3
"""L consecutive REAL Devstral layers (0..L-1, fp8 checkpoint codes) chained
on trn1 with device-resident hand-offs (neffchain copy of the 20 KB hidden
row between layers, no host round trip), vs an f64 numpy reference of the
same truncated model and vs a neuronx-cc stack (one cc NEFF per layer
shape, same chaining).

One NEFF serves every layer (same shapes; weights/caches are per-layer input
buffers, like the serving engine's per-layer tensor sets). Inputs are built
box-side by real_prep.py stack-prep (f64 causal forward over the 128-token
context gives each layer's KV cache and the reference); logits through the
real final norm + lm_head are compared box-side (stack-post).

usage: python3 tools/real_stack.py WORKDIR L [CORES]
  CORES=2: layers 0..L/2-1 on NeuronCore 0, the rest on core 1 (serial
  pipeline, hidden row handed over through host memory)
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
source /home/ubuntu/work/nenv.sh
export PATH=/opt/aws_neuronx_venv_jax_0_9/bin:/usr/local/bin:/opt/aws/neuron/bin:$PATH
PY=/opt/aws_neuronx_venv_jax_0_9/bin/python
t0=$(date +%s)
$PY real_prep.py stack-prep . {L}
echo "prep seconds: $(( $(date +%s) - t0 ))"
mkdir -p cc8 && cd cc8 && $PY ../cc8_gen.py && neuronx-cc compile graph.mlirbc --framework XLA --target trn1 \
  --output cc8.neff 2>&1 | tail -1 && cp cc8.neff ../cc8.neff
'''
POST = r'''/opt/aws_neuronx_venv_jax_0_9/bin/python real_prep.py stack-post . "$1"
rm -f ./*.bin
'''


def main(work: Path, L: int, cores: int = 1):
    c = b.Cfg(H=5120, NQ=32, NKV=8, S=128, I=32768, POS=127, eps=1e-5, theta=1e9)
    p = ChainPlan(work / "plan")
    for mname in rl.MODULES:
        shutil.copy(rl.TOOLS / mname, p.root / mname)
    sizes = {}

    def buf(name, shape, init=True, file=None):
        nbytes = 4 * int(np.prod(shape))
        if file is None:
            sizes[name] = nbytes
        p.lines.append(f"buf {name} {nbytes}" + (f" {file or name}.bin" if init else ""))
        p.sizes[name] = nbytes

    sh8 = b.in_shapes(c, fp8=True, gdev=True)
    NC = (c.NQ + 2 * c.NKV) * 128
    neff = p.neffs._get("stack8", lambda d: b.emit(d, c, name="stack8", fp8=True, gdev=True, rows=True))
    core_of = lambda l: (l * cores) // L          # contiguous halves: core 0 = layers 0..L/2-1
    for k in range(cores):
        p.lines.append(f"core {k}")
        buf(f"c_c{k}", (64,), file="c_c"); buf(f"c_s{k}", (64,), file="c_s")
    for l in range(L):
        p.lines.append(f"core {core_of(l)}")
        for i, s in enumerate(sh8):
            buf(f"L{l}_p8_{i}", s, init=(i != 0 or l == 0))
        for name, s in (("c_g1", (c.H,)), ("c_g2", (c.H,)), ("c_kc", (c.NKV, c.POS, 128)),
                        ("c_vc", (c.NKV, c.POS, 128)), ("c_wsq", (NC,)), ("c_wso", (c.H,)), ("c_wsg", (c.I,)),
                        ("c_wsu", (c.I,)), ("c_wsd", (c.H,))):
            buf(f"L{l}_{name}", s)
        buf(f"L{l}_c_x", (c.H,), init=(l == 0))
        p.buf(f"L{l}_y", 2 * c.H * 4)
        p.buf(f"L{l}_kv", 2 * 2 * c.NKV * 128 * 4)
        p.buf(f"L{l}_cy", c.H * 4)
    (p.root / "sizes.json").write_text(json.dumps(sizes))
    # ours: layer l -> copy row 0 of its output into layer l+1's x
    # hand-off between NeuronCores: nrt_tensor_copy across cores fails
    # (status 2), so the 20 KB row goes through host memory (hcopy, ~16 us)
    hand = lambda l: "hcopy" if core_of(l) != core_of(l + 1) else "copy"
    for l in range(L):
        p.lines.append(f"core {core_of(l)}")
        p.step(neff, [f"input{i}=L{l}_p8_{i}" for i in range(len(sh8))], [f"output0=L{l}_y", f"output1=L{l}_kv"])
        if l + 1 < L:
            p.view(f"L{l}_yrow", f"L{l}_y", 0, c.H * 4)
            p.view(f"L{l + 1}_xrow", f"L{l + 1}_p8_0", 0, c.H * 4)
            p.lines.append(f"{hand(l)} L{l}_yrow L{l + 1}_xrow")
    p.view("YS", f"L{L - 1}_y", 0, c.H * 4)
    p.out("YS")
    # neuronx-cc stack (same scheme, jax e4m3), same chaining
    fmt = dict(H=c.H, NQ=c.NQ, NKV=c.NKV, POS=c.POS, I=c.I, eps=c.eps)
    (p.root / "cc8_gen.py").write_text(rl.CC_GEN_FP8G.format(**fmt))
    for l in range(L):
        order = [f"L{l}_c_x", f"L{l}_c_g1", f"L{l}_c_g2", f"L{l}_p8_1", f"L{l}_c_wsq", f"L{l}_p8_5", f"L{l}_c_wso",
                 f"L{l}_p8_6", f"L{l}_c_wsg", f"L{l}_p8_7", f"L{l}_c_wsu", f"L{l}_p8_8", f"L{l}_c_wsd",
                 f"L{l}_c_kc", f"L{l}_c_vc", f"c_c{core_of(l)}", f"c_s{core_of(l)}"]
        p.lines.append(f"core {core_of(l)}")
        p.lines.append("step cc8.neff " + ",".join(f"input{i}={nm}" for i, nm in enumerate(order))
                       + f" output0=L{l}_cy")
        if l + 1 < L:
            p.lines.append(f"{hand(l)} L{l}_cy L{l + 1}_c_x")
    p.view("CYS", f"L{L - 1}_cy", 0, c.H * 4)
    p.out("CYS")
    (p.root / "pre.sh").write_text(PRE.format(L=L))
    (p.root / "post.sh").write_text(POST)
    p.write(iters=3, bench=10 if L <= 4 else 0)
    out = work / "out"
    neffchain_run.run(p.root, out, timeout=5400)
    t = (out / "timing.txt").read_text().splitlines() if (out / "timing.txt").exists() else []
    ours = [float(x.split("avg")[1].split()[0]) for x in t if "stack8.neff" in x and x.startswith("step")]
    cc = [float(x.split("avg")[1].split()[0]) for x in t if "cc8.neff" in x and x.startswith("step")]
    cp = [float(x.split("avg")[1].split()[0]) for x in t if "copy" in x and x.startswith("step")]
    if ours:
        n_c = len(cp) // 2
        o_tot, c_tot = sum(ours) + sum(cp[:n_c]), sum(cc) + sum(cp[n_c:])
        print(f"L={L}: ours per layer avg {np.mean(ours):.1f} us (min {min(ours):.1f}, max {max(ours):.1f}), "
              f"stack {o_tot:.1f} us incl. {n_c} hand-off copies; projected 40 layers "
              f"{np.mean(ours) * 40 / 1000:.2f} ms -> {1e6 / (np.mean(ours) * 40):.1f} tokens/s (layers only)")
        print(f"L={L}: neuronx-cc per layer avg {np.mean(cc):.1f} us, stack {c_tot:.1f} us; projected 40 layers "
              f"{np.mean(cc) * 40 / 1000:.2f} ms -> {1e6 / (np.mean(cc) * 40):.1f} tokens/s")
    for x in t:
        if x.startswith("bench") or x.startswith("chain"):
            print(" ", x)
    if (out / "post.log").exists():
        print((out / "post.log").read_text())


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1)

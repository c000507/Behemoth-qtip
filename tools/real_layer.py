#!/usr/bin/env python3
"""One REAL transformer layer on trn1: Devstral (Mistral-arch, H=5120, 32 q /
8 kv heads, head dim 128, I=32768, rope theta 1e9, eps 1e-5) layer 0, from
the fp8 shard file the serving engine prepared on the box (no download).

Executes in one device session, same inputs:
  BY8   block_stream, native fp8 (checkpoint E4M3 codes untouched, per-column
        scales, on-device activation quantization), g on device; 2 graphs
        (attention half + MLP half: the whole layer would need 69206 PE
        instructions in one stream)
  cy8   neuronx-cc of the same fp8 scheme (jax float8_e4m3)
  cy32  neuronx-cc of the f32 layer
vs an f64 numpy reference with the dequantised checkpoint weights; logits
through the real final norm + lm_head (1-layer truncated model) are compared
box-side (real_prep.py post). Inputs are built box-side (real_prep.py prep);
only NEFFs and scripts travel.

usage: python3 tools/real_layer.py WORKDIR
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import block_one_device as bod  # noqa: E402
import block_stream as b  # noqa: E402
import neffchain_run  # noqa: E402
from direct_plan import ChainPlan  # noqa: E402

TOOLS = Path(__file__).resolve().parent
MODULES = ("block_stream.py", "block_synth.py", "nisa.py", "glm_synth.py", "qkv_rope_synth.py",
           "rope_synth.py", "hip_frontend.py", "real_prep.py")

CC_GEN_FP8G = bod.CC_GEN_FP8.replace(
    "def f(x, wcat, wsq, wo, wso, wg, wsg, wu, wsu, wd, wsd, kc, vc, c, s):",
    "def f(x, g1, g2, wcat, wsq, wo, wso, wg, wsg, wu, wsu, wd, wsd, kc, vc, c, s):").replace(
    "    P = qdot(rms(x), wcat, wsq)", "    P = qdot(rms(x) * g1, wcat, wsq)").replace(
    "    hn = rms(h1)", "    hn = rms(h1) * g2").replace(
    "lowered = jax.jit(f).lower(z(H), z8(H, NC),", "lowered = jax.jit(f).lower(z(H), z(H), z(H), z8(H, NC),")

PRE = r'''set -e
source /home/ubuntu/work/nenv.sh
export PATH=/opt/aws_neuronx_venv_jax_0_9/bin:/usr/local/bin:/opt/aws/neuron/bin:$PATH
PY=/opt/aws_neuronx_venv_jax_0_9/bin/python
t0=$(date +%s)
$PY real_prep.py prep .
echo "prep seconds: $(( $(date +%s) - t0 ))"
for v in cc8 cc32; do
  mkdir -p $v && cd $v
  $PY ../${v}_gen.py
  t0=$(date +%s)
  neuronx-cc compile graph.mlirbc --framework XLA --target trn1 --output $v.neff 2>&1 | tail -2
  echo "$v neuronx-cc compile seconds: $(( $(date +%s) - t0 ))"
  cp $v.neff ../$v.neff
  cd ..
done
'''

POST = r'''export PATH=/opt/aws_neuronx_venv_jax_0_9/bin:$PATH
/opt/aws_neuronx_venv_jax_0_9/bin/python real_prep.py post . "$1"
rm -f ./*.bin            # the multi-GB input files this run created
'''


def main(work: Path):
    c = b.Cfg(H=5120, NQ=32, NKV=8, S=128, I=32768, POS=127, eps=1e-5, theta=1e9)
    p = ChainPlan(work / "plan")
    for mname in MODULES:
        shutil.copy(TOOLS / mname, p.root / mname)
    sizes = {}

    def buf(name, shape):
        nbytes = 4 * int(np.prod(shape))
        sizes[name] = nbytes
        p.lines.append(f"buf {name} {nbytes} {name}.bin")
        p.sizes[name] = nbytes

    sh8 = b.in_shapes(c, fp8=True, gdev=True)
    sh32 = b.in_shapes(c, fp8=False, gdev=True)
    for i, s in enumerate(sh8):
        buf(f"p8_{i}", s)
    shared = {5: "p32_wo", 6: "p32_wg", 7: "p32_wu", 8: "p32_wd"}
    for i, s in enumerate(sh32):
        buf(shared.get(i, f"p32_{i}"), s)
    NC = (c.NQ + 2 * c.NKV) * 128
    for name, s in (("c_x", (c.H,)), ("c_g1", (c.H,)), ("c_g2", (c.H,)), ("c_kc", (c.NKV, c.POS, 128)),
                    ("c_vc", (c.NKV, c.POS, 128)), ("c_c", (64,)), ("c_s", (64,)),
                    ("c_wq", (c.H, c.NQ * 128)), ("c_wk", (c.H, c.NKV * 128)), ("c_wv", (c.H, c.NKV * 128)),
                    ("c_wsq", (NC,)), ("c_wso", (c.H,)), ("c_wsg", (c.I,)), ("c_wsu", (c.I,)), ("c_wsd", (c.H,))):
        buf(name, s)
    (p.root / "sizes.json").write_text(json.dumps(sizes))

    # fp8 layer = 2 graphs (attention half, MLP half): the whole-layer program
    # has 69206 PE instructions, above the 65536 a stream index can address
    # (emit() refuses; untested on device)
    na = p.neffs._get("rl8_attn", lambda d: b.emit(d, c, name="rl8a", fp8=True, gdev=True, mlp=False))
    nm8 = p.neffs._get("rl8_mlp", lambda d: b.emit(d, c, name="rl8m", fp8=True, gdev=True, attn=False))
    p.buf("H8", 2 * c.H * 4)
    p.buf("BKV8", 2 * 2 * c.NKV * 128 * 4)
    p.buf("BY8", 2 * c.H * 4)
    p.buf("KVX", 2 * 2 * c.NKV * 128 * 4)
    p.step(na, [f"input{i}=p8_{i}" for i in range(len(sh8))], ["output0=H8", "output1=BKV8"])
    p.step(nm8, [f"input{i}={'H8' if i == 0 else f'p8_{i}'}" for i in range(len(sh8))],
           ["output0=BY8", "output1=KVX"])
    p.out("BY8"); p.out("BKV8")
    # the whole layer as ONE graph: MLP in the weights-moving orientation
    # (19127 PE instructions instead of 69286)
    n1 = p.neffs._get("rl8_one_rows", lambda d: b.emit(d, c, name="rl8r", fp8=True, gdev=True, rows=True))
    p.buf("BY8R", 2 * c.H * 4)
    p.buf("BKV8R", 2 * 2 * c.NKV * 128 * 4)
    p.step(n1, [f"input{i}=p8_{i}" for i in range(len(sh8))], ["output0=BY8R", "output1=BKV8R"])
    p.out("BY8R"); p.out("BKV8R")
    fmt = dict(H=c.H, NQ=c.NQ, NKV=c.NKV, POS=c.POS, I=c.I, eps=c.eps)
    (p.root / "cc8_gen.py").write_text(CC_GEN_FP8G.format(**fmt))
    (p.root / "cc32_gen.py").write_text(bod.CC_GEN.format(**fmt))
    order8 = ["c_x", "c_g1", "c_g2", "p8_1", "c_wsq", "p8_5", "c_wso", "p8_6", "c_wsg", "p8_7", "c_wsu",
              "p8_8", "c_wsd", "c_kc", "c_vc", "c_c", "c_s"]
    order32 = ["c_x", "c_g1", "c_g2", "c_wq", "c_wk", "c_wv", "p32_wo", "p32_wg", "p32_wu", "p32_wd",
               "c_kc", "c_vc", "c_c", "c_s"]
    for tag, order in (("8", order8), ("32", order32)):
        p.buf(f"cy{tag}", c.H * 4)
        p.lines.append(f"step cc{tag}.neff " + ",".join(f"input{i}={nm}" for i, nm in enumerate(order))
                       + f" output0=cy{tag}")
        p.out(f"cy{tag}")
    (p.root / "pre.sh").write_text(PRE)
    (p.root / "post.sh").write_text(POST)
    p.write(iters=3, bench=20)
    out = work / "out"
    neffchain_run.run(p.root, out, timeout=3600)
    print((out / "timing.txt").read_text() if (out / "timing.txt").exists() else "no timing")
    if (out / "post.log").exists():
        print((out / "post.log").read_text())


if __name__ == "__main__":
    main(Path(sys.argv[1]))

#!/usr/bin/env python3
"""One-graph decode block (tools/block_synth.py) on trn1 vs f64 numpy and vs
neuronx-cc compiling the same layer from jax, in one device session.

usage: python3 tools/block_one_device.py WORKDIR [small|large|h2048] [--no-cc] [--stream]
  --stream: tools/block_stream.py (weights streamed through an SB ring)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import block_synth as b  # noqa: E402
import neffchain_run  # noqa: E402
import rope_synth  # noqa: E402
from direct_plan import ChainPlan, read_out  # noqa: E402

CC_GEN = r'''
import io
import jax, jax.numpy as jnp
H, NQ, NKV, D, POS, I, EPS = {H}, {NQ}, {NKV}, 128, {POS}, {I}, {eps!r}
G = NQ // NKV
def f(x, g1, g2, wq, wk, wv, wo, wg, wu, wd, kc, vc, c, s):
    def rms(v, g):
        return v * g * (1.0 / jnp.sqrt(jnp.mean(v * v) + EPS))
    def rope(t):
        a, b = t[:, :D // 2], t[:, D // 2:]
        return jnp.concatenate([a * c - b * s, b * c + a * s], -1)
    xn = rms(x, g1)
    q = rope((xn @ wq).reshape(NQ, D))
    k = rope((xn @ wk).reshape(NKV, D))
    v = (xn @ wv).reshape(NKV, D)
    K = jnp.concatenate([kc, k[:, None]], 1)          # [NKV, POS+1, D]
    V = jnp.concatenate([vc, v[:, None]], 1)
    Kr = jnp.repeat(K, G, 0)
    Vr = jnp.repeat(V, G, 0)
    sc = jnp.einsum('hd,hsd->hs', q, Kr) * (1.0 / D ** 0.5)
    pr = jax.nn.softmax(sc, -1)
    a = jnp.einsum('hs,hsd->hd', pr, Vr).reshape(NQ * D)
    h1 = x + a @ wo
    hn = rms(h1, g2)
    return h1 + (jax.nn.silu(hn @ wg) * (hn @ wu)) @ wd
z = lambda *s: jnp.zeros(s, jnp.float32)
lowered = jax.jit(f).lower(z(H), z(H), z(H), z(H, NQ * D), z(H, NKV * D), z(H, NKV * D),
                           z(NQ * D, H), z(H, I), z(H, I), z(I, H), z(NKV, POS, D), z(NKV, POS, D),
                           z(D // 2), z(D // 2))
buf = io.BytesIO()
lowered.compiler_ir().operation.write_bytecode(buf)
open('graph.mlirbc', 'wb').write(buf.getvalue())
print('gen ok')
'''

CC_PRE = r'''set -e
source /home/ubuntu/work/nenv.sh
export PATH=/opt/aws_neuronx_venv_jax_0_9/bin:/usr/local/bin:/opt/aws/neuron/bin:$PATH
mkdir -p cc && cd cc
/opt/aws_neuronx_venv_jax_0_9/bin/python ../cc_gen.py
t0=$(date +%s)
neuronx-cc compile graph.mlirbc --framework XLA --target trn1 --output cc.neff 2>&1 | tail -3
echo "neuronx-cc compile seconds: $(( $(date +%s) - t0 ))"
cp cc.neff ../cc.neff
'''


CFGS = {"small": b.SMALL, "large": b.LARGE,
        "h2048": dict(H=2048, NQ=16, NKV=8, S=128, I=6144, POS=127)}


def main(work: Path, which="small", with_cc=True, stream=False):
    c = b.Cfg(**CFGS[which])
    m = b.make_model(c)
    ref = b.reference(c, m)
    p = ChainPlan(work / "plan")
    names = [f"b{i}" for i in range(13)]
    for nm, a in zip(names, b.pack_inputs(c, m)):
        p.buf(nm, init=a)
    p.buf("BY", 2 * c.H * 4)
    p.buf("BKV", 2 * 2 * c.NKV * 128 * 4)
    if stream:
        import block_stream
        neff = p.neffs._get(f"blockstream_{c.key()}", lambda d: block_stream.emit(d, c, name="blockstream"))
    else:
        neff = p.neffs.block(c)
    p.step(neff, [f"input{i}={nm}" for i, nm in enumerate(names)],
           ["output0=BY", "output1=BKV"])
    p.out("BY"); p.out("BKV")
    if with_cc:
        (p.root / "cc_gen.py").write_text(CC_GEN.format(H=c.H, NQ=c.NQ, NKV=c.NKV, POS=c.POS, I=c.I,
                                                        eps=c.eps))
        (p.root / "pre.sh").write_text(CC_PRE)
        ang = c.POS * rope_synth.inv_freq(c.theta)
        args = [m["x0"], m["g1"], m["g2"], m["Wq"], m["Wk"], m["Wv"], m["Wo"], m["Wg"], m["Wu"],
                m["Wd"], m["Kc"], m["Vc"], np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)]
        for i, a in enumerate(args):
            p.buf(f"c{i}", init=np.ascontiguousarray(a, np.float32))
        p.buf("cy", c.H * 4)
        p.lines.append("step cc.neff " + ",".join(f"input{i}=c{i}" for i in range(len(args)))
                       + " output0=cy")
        p.out("cy")
    p.write(iters=20, bench=200)
    out = work / "out"
    neffchain_run.run(p.root, out, timeout=1800)

    def rep(name, got, want):
        got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
        d = np.abs(got - want).max()
        rel = d / np.abs(want).max()
        print(f"  {name:22s} maxabs {d:.3e}  rel(max) {rel:.2e}")
        return rel
    print(f"config {which}: H={c.H} NQ={c.NQ} NKV={c.NKV} S={c.S} I={c.I} POS={c.POS}")
    kv = read_out(out, "BKV", (2, -1))[0]
    rep("k new rows (rope)", kv[:c.NKV * 128], ref["k"].ravel())
    rep("v new rows", kv[c.NKV * 128:], ref["v"].ravel())
    rel = rep("y one-graph", read_out(out, "BY")[:c.H], ref["y"])
    if with_cc and (out / "cy").exists():
        rep("y neuronx-cc", read_out(out, "cy"), ref["y"])
    for l in (out / "timing.txt").read_text().splitlines():
        if l.startswith("bench"):
            print(" ", l)
    ok = rel < 1e-4
    print("BLOCK ONE-GRAPH PASS" if ok else "BLOCK ONE-GRAPH FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    sys.exit(main(Path(a[0]), a[1] if len(a) > 1 else "small", "--no-cc" not in sys.argv,
                  "--stream" in sys.argv))

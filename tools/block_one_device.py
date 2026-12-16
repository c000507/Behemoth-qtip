#!/usr/bin/env python3
"""One-graph decode block (tools/block_synth.py) on trn1 vs f64 numpy and vs
neuronx-cc compiling the same layer from jax, in one device session.

usage: python3 tools/block_one_device.py WORKDIR [small|large|h2048] [--no-cc] [--stream]
  --stream: tools/block_stream.py (weights streamed through an SB ring)
  --rows / --no-rows: with --fp8 force the weights-moving orientation on all /
            no projections (default: auto, block_stream.rows_select)
  --fp8:    block_stream fp8 path (E4M3 weights + per-column scales, on-device
            activation quantization); cc compiles the same fp8 scheme in jax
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
z = lambda *s: jax.ShapeDtypeStruct(s, jnp.float32)
lowered = jax.jit(f).lower(z(H), z(H), z(H), z(H, NQ * D), z(H, NKV * D), z(H, NKV * D),
                           z(NQ * D, H), z(H, I), z(H, I), z(I, H), z(NKV, POS, D), z(NKV, POS, D),
                           z(D // 2), z(D // 2))
buf = io.BytesIO()
lowered.compiler_ir().operation.write_bytecode(buf)
open('graph.mlirbc', 'wb').write(buf.getvalue())
print('gen ok')
'''

CC_GEN_FP8 = r'''
import io
import jax, jax.numpy as jnp
H, NQ, NKV, D, POS, I, EPS = {H}, {NQ}, {NKV}, 128, {POS}, {I}, {eps!r}
G = NQ // NKV
F8 = jnp.float8_e4m3          # IEEE-style E4M3 (max 240): what trn1 supports (not e4m3fn)
def f(x, wcat, wsq, wo, wso, wg, wsg, wu, wsu, wd, wsd, kc, vc, c, s):
    def rms(v):
        return v * (1.0 / jnp.sqrt(jnp.mean(v * v) + EPS))
    def qdot(v, w8, ws):                      # same scheme as block_stream fp8
        sc = jnp.maximum(jnp.max(jnp.abs(v)) / 232.0, 2.0 ** -126)
        q8 = (v * (1.0 / sc)).astype(F8)
        return jnp.dot(q8, w8, preferred_element_type=jnp.float32) * sc * ws
    def rope(t):
        a, b = t[:, :D // 2], t[:, D // 2:]
        return jnp.concatenate([a * c - b * s, b * c + a * s], -1)
    P = qdot(rms(x), wcat, wsq)
    q = rope(P[:NQ * D].reshape(NQ, D))
    k = rope(P[NQ * D:(NQ + NKV) * D].reshape(NKV, D))
    v = P[(NQ + NKV) * D:].reshape(NKV, D)
    K = jnp.repeat(jnp.concatenate([kc, k[:, None]], 1), G, 0)
    V = jnp.repeat(jnp.concatenate([vc, v[:, None]], 1), G, 0)
    pr = jax.nn.softmax(jnp.einsum('hd,hsd->hs', q, K), -1)
    a = jnp.einsum('hs,hsd->hd', pr, V).reshape(NQ * D)
    h1 = x + qdot(a, wo, wso)
    hn = rms(h1)
    g, u = qdot(hn, wg, wsg), qdot(hn, wu, wsu)
    return h1 + qdot(jax.nn.silu(g) * u, wd, wsd)
z = lambda *s: jax.ShapeDtypeStruct(s, jnp.float32)
z8 = lambda *s: jax.ShapeDtypeStruct(s, F8)
NC = (NQ + 2 * NKV) * D
lowered = jax.jit(f).lower(z(H), z8(H, NC), z(NC), z8(NQ * D, H), z(H), z8(H, I), z(I), z8(H, I), z(I),
                           z8(I, H), z(H), z(NKV, POS, D), z(NKV, POS, D), z(D // 2), z(D // 2))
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


def main(work: Path, which="small", with_cc=True, stream=False, fp8=False, rows="auto"):
    import block_stream
    c = b.Cfg(**CFGS[which])
    m = b.make_model(c)
    ref = b.reference(c, m)
    p = ChainPlan(work / "plan")
    if fp8:
        stream = True
        packed, q8 = block_stream.pack_inputs_fp8(c, m)
        emu = block_stream.emulate_fp8(c, m, q8)
    else:
        packed = b.pack_inputs(c, m)
    names = [f"b{i}" for i in range(len(packed))]
    for nm, a in zip(names, packed):
        p.buf(nm, init=a)
    p.buf("BY", 2 * c.H * 4)
    p.buf("BKV", 2 * 2 * c.NKV * 128 * 4)
    if stream:
        tag = ("fp8" if fp8 else "f32") + {True: "rows", False: "", "auto": "auto"}[rows]
        neff = p.neffs._get(f"blockstream_{tag}_{c.key()}",
                            lambda d: block_stream.emit(d, c, name="blockstream", fp8=fp8, rows=rows))
    else:
        neff = p.neffs.block(c)
    p.step(neff, [f"input{i}={nm}" for i, nm in enumerate(names)],
           ["output0=BY", "output1=BKV"])
    p.out("BY"); p.out("BKV")
    if with_cc and fp8:
        (p.root / "cc_gen.py").write_text(CC_GEN_FP8.format(H=c.H, NQ=c.NQ, NKV=c.NKV, POS=c.POS, I=c.I,
                                                            eps=c.eps))
        (p.root / "pre.sh").write_text(CC_PRE)
        ang = c.POS * rope_synth.inv_freq(c.theta)
        # weights: the same code buffers as the one-graph block; scales as plain vectors
        vec = {"wsq": q8["wcat"][1], "wso": q8["wo"][1], "wsg": q8["wg"][1], "wsu": q8["wu"][1],
               "wsd": q8["wd"][1]}
        for k2, v2 in vec.items():
            p.buf(f"c_{k2}", init=v2)
        p.buf("c_x", init=m["x0"]); p.buf("c_kc", init=m["Kc"]); p.buf("c_vc", init=m["Vc"])
        p.buf("c_c", init=np.cos(ang).astype(np.float32)); p.buf("c_s", init=np.sin(ang).astype(np.float32))
        order = ["c_x", "b1", "c_wsq", "b5", "c_wso", "b6", "c_wsg", "b7", "c_wsu", "b8", "c_wsd",
                 "c_kc", "c_vc", "c_c", "c_s"]
        p.buf("cy", c.H * 4)
        p.lines.append("step cc.neff " + ",".join(f"input{i}={nm}" for i, nm in enumerate(order))
                       + " output0=cy")
        p.out("cy")
    elif with_cc:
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
        l2 = np.linalg.norm(got - want) / np.linalg.norm(want)
        print(f"  {name:26s} maxabs {d:.3e}  rel(max) {rel:.2e}  rel-L2 {l2:.2e}")
        return l2 if fp8 else rel
    print(f"config {which}: H={c.H} NQ={c.NQ} NKV={c.NKV} S={c.S} I={c.I} POS={c.POS}")
    kv = read_out(out, "BKV", (2, -1))[0]
    rep("k new rows (rope)", kv[:c.NKV * 128], ref["k"].ravel())
    rep("v new rows", kv[c.NKV * 128:], ref["v"].ravel())
    if fp8:
        rep("k new rows vs fp8 emul", kv[:c.NKV * 128], emu["k"].ravel())
        rep("v new rows vs fp8 emul", kv[c.NKV * 128:], emu["v"].ravel())
    rel = rep("y one-graph vs f64", read_out(out, "BY")[:c.H], ref["y"])
    if fp8:
        # fp8 codes flip on 1-ulp f32 differences, so the device is judged by its
        # error vs the exact f64 layer, next to the numpy emulation's and cc's
        rep("y one-graph vs fp8 emul", read_out(out, "BY")[:c.H], emu["y"])
        emu_err = rep("fp8 emulation vs f64", emu["y"], ref["y"])
    if with_cc and (out / "cy").exists():
        rep("y neuronx-cc vs f64", read_out(out, "cy"), ref["y"])
        if fp8:
            rep("y neuronx-cc vs fp8 emul", read_out(out, "cy"), emu["y"])
            rep("y one-graph vs neuronx-cc", read_out(out, "BY")[:c.H], read_out(out, "cy"))
    for l in (out / "timing.txt").read_text().splitlines():
        if l.startswith("bench"):
            print(" ", l)
    ok = rel < 1.5 * emu_err if fp8 else rel < 1e-4
    print("BLOCK ONE-GRAPH PASS" if ok else "BLOCK ONE-GRAPH FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    sys.exit(main(Path(a[0]), a[1] if len(a) > 1 else "small", "--no-cc" not in sys.argv,
                  "--stream" in sys.argv, "--fp8" in sys.argv,
                  True if "--rows" in sys.argv else (False if "--no-rows" in sys.argv else "auto")))

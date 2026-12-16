#!/usr/bin/env python3
"""Phase 5: one transformer decode block on trn1 through the direct path.

    x -> rms*g1 -> q/k/v proj -> rope(q,k) -> sdpa (KV cache) -> o proj
      -> +x -> rms*g2 -> gate/up proj -> silu(gate)*up -> down proj -> +h1

Every device step is a class-A container (lift_hip / rope_synth emitters,
no neuronx-cc); the chain runs device-resident through neffchain (no host
round trip between steps). The same block is also compiled by neuronx-cc
from jax (offline reference, on the box) and timed in the same session.

Config (decode, one token at position POS with a POS-long KV cache):
    H=512 hidden, NQ=4 q heads, NKV=1 kv head (GQA 4:1), D=128 head dim
    (Qwen-style rotate-half rope, theta 1e6), S=128 keys, I=1024 MLP,
    rms eps 1e-6, SwiGLU, pre-norm. Synthetic weights: E4M3 per-column-scaled
    codes dequantized host-side to f32 (the planned fp8-weight fallback).
Why these sizes: every container must sit inside a device-validated emitter
domain: rmsg (128,512), matmul (64,512,128), elementwise/add/silu n=8192,
sdpa (1,128,128,128). M=1 decode is padded (rms M=128, matmul M=64); the 4
q heads of the GQA group are stacked as sdpa query rows (M=128, 124 pad).

Layout tricks (all device-side, no copies):
  * row 0 of a [64,128] tile lands at float offset j*128 of a row-major
    [*, 128*J] buffer if tile j is written into a slice starting there;
    tiles are written in ascending j, so tile j's padded rows (garbage/zero)
    only overwrite later floats, never earlier tiles' row 0. Used for the
    q-head stack (sdpa rows), o-proj/down-proj column tiles and the silu
    output -> down-proj LHS.
  * new k/v rows are written straight into the KV-cache buffers at row POS.
Padded rows carry finite junk that never mixes into row 0 (every op is
row-independent except sdpa, whose K/V views only see rows < S).

usage: python3 tools/direct_block.py WORKDIR [--no-cc] [--fuse-mlp]
  --fuse-mlp: MLP half as 2 fused glm_synth SwiGLU graphs (F=512 slices) +
              2 adds instead of 36 per-op containers.
  --fuse-qkv: q/k/v projection + rope as ONE graph (qkv_rope_synth) + 2
              device copies of the new k/v rows, instead of 26 containers.
  --fuse-o:   o-proj + residual as ONE graph (proj_res_synth) instead of 5.
  --fuse:     all three.
  --one:      the whole block as ONE graph (block_synth) + 2 k/v cache copies.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neffchain_run  # noqa: E402
import qkv_rope_synth  # noqa: E402
import rope_synth  # noqa: E402
from direct_plan import ChainPlan, read_out  # noqa: E402
from hip_frontend import decode_e4m3, encode_e4m3  # noqa: E402

H, NQ, NKV, D, S, I = 512, 4, 1, 128, 128, 1024
POS = S - 1
EPS, THETA = 1e-6, 1e6
F = 4
TILE = 64 * 128          # floats in one [64,128] tile = n of the ew containers


def fp8_weight(rng, shape, std):
    """Synthetic weight via the fp8 path: per-column E4M3 codes + f32 scale,
    dequantized on the host (fallback for the fp8-weight matmul)."""
    w = rng.standard_normal(shape) * std
    s = np.abs(w).max(axis=0) / 448.0
    q = encode_e4m3((w / s).astype(np.float32))
    return (decode_e4m3(q).astype(np.float64) * s).astype(np.float32)


def make_model(seed=7):
    rng = np.random.default_rng(seed)
    m = {
        "g1": (1 + 0.1 * rng.standard_normal(H)).astype(np.float32),
        "g2": (1 + 0.1 * rng.standard_normal(H)).astype(np.float32),
        "Wq": fp8_weight(rng, (H, NQ * D), H ** -0.5),
        "Wk": fp8_weight(rng, (H, NKV * D), H ** -0.5),
        "Wv": fp8_weight(rng, (H, NKV * D), H ** -0.5),
        "Wo": fp8_weight(rng, (NQ * D, H), (NQ * D) ** -0.5),
        "Wg": fp8_weight(rng, (H, I), H ** -0.5),
        "Wu": fp8_weight(rng, (H, I), H ** -0.5),
        "Wd": fp8_weight(rng, (I, H), I ** -0.5),
    }
    xs = rng.standard_normal((S, H))          # token S-1 = the decoded one
    m["x0"] = xs[POS].astype(np.float32)
    # KV cache of the S-1 earlier tokens (what earlier decode steps wrote)
    xp = xs[:POS]
    xn = rms(xp) * m["g1"]
    m["Kc"] = rope_synth.rope_ref(xn @ m["Wk"], np.arange(POS), THETA).astype(np.float32)
    m["Vc"] = (xn @ m["Wv"]).astype(np.float32)
    return m


def rms(x):
    x = np.asarray(x, np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)


def reference(m):
    """f64 decode step for token POS (GQA, rotate-half rope)."""
    f = {k: np.asarray(v, np.float64) for k, v in m.items()}
    x = f["x0"][None]
    xn = rms(x) * f["g1"]
    q = rope_synth.rope_ref(xn @ f["Wq"], [POS], THETA).reshape(NQ, D)
    k = rope_synth.rope_ref(xn @ f["Wk"], [POS], THETA).reshape(NKV, D)
    v = (xn @ f["Wv"]).reshape(NKV, D)
    K = np.concatenate([f["Kc"], k], 0)
    V = np.concatenate([f["Vc"], v], 0)
    sc = q @ K.T / np.sqrt(D)
    p = np.exp(sc - sc.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    a = (p @ V).reshape(1, NQ * D)
    h1 = x + a @ f["Wo"]
    hn = rms(h1) * f["g2"]
    g, u = hn @ f["Wg"], hn @ f["Wu"]
    y = h1 + (g / (1 + np.exp(-g)) * u) @ f["Wd"]
    return {"y": y[0], "h1": h1[0], "q": q, "k": k[0], "v": v[0], "a": a[0]}


def build_direct(p: ChainPlan, m, fuse_mlp=False, fuse_qkv=False, fuse_o=False):
    nc = p.neffs
    mm = nc.matmul(64, 512, 128)
    mul, add, silu = nc.mul(TILE), nc.add(TILE), nc.silu(TILE)
    rmsg = nc.rmsg(128, 512, EPS)
    sdpa = nc.sdpa(1, 128, S, D)
    T = TILE * F                                   # bytes of one tile

    X = np.zeros((128, H), np.float32); X[0] = m["x0"]
    p.buf("X", init=X); p.view("X16", "X", 0, T)
    p.buf("G1", init=m["g1"]); p.buf("G2", init=m["g2"])
    p.buf("XN0", 128 * H * F); p.buf("XN", 128 * H * F); p.view("XN64", "XN", 0, 64 * H * F)
    C, Sn = rope_synth.rope_tables([POS], THETA, heads=1, rows=64)
    p.buf("C", init=C); p.buf("S", init=Sn)
    for n in ("Q", "QR", "T1", "T2"):
        p.buf(n, T)
    Wqr = rope_synth.fold_rot_weights(m["Wq"])
    Wkr = rope_synth.fold_rot_weights(m["Wk"])
    for h in range(NQ):
        cs = slice(h * D, (h + 1) * D)
        p.buf(f"Wq{h}", init=np.ascontiguousarray(m["Wq"][:, cs]))
        p.buf(f"Wqr{h}", init=np.ascontiguousarray(Wqr[:, cs]))
    p.buf("Wk", init=m["Wk"]); p.buf("Wkr", init=Wkr); p.buf("Wv", init=m["Wv"])
    # q stack: rows 0..NQ-1 = rope'd heads, sdpa view = first 128 rows
    p.buf("QB", (128 + 64) * D * F)
    p.view("QV", "QB", 0, 128 * D * F)
    # KV cache with the new row written at POS
    KB = np.zeros((POS + 64, D), np.float32); KB[:POS] = m["Kc"]
    VB = np.zeros((POS + 64, D), np.float32); VB[:POS] = m["Vc"]
    p.buf("KB", init=KB); p.view("KV", "KB", 0, S * D * F); p.view("KO", "KB", POS * D * F, T)
    p.buf("VB", init=VB); p.view("VV", "VB", 0, S * D * F); p.view("VO", "VB", POS * D * F, T)
    p.buf("AB", 64 * H * F); p.view("AS", "AB", 0, 128 * D * F)
    for j in range(H // 128):
        p.buf(f"Wo{j}", init=np.ascontiguousarray(m["Wo"][:, j * 128:(j + 1) * 128]))
    p.buf("OB", (3 * 128 + TILE) * F); p.view("O16", "OB", 0, T)
    p.buf("H1", 128 * H * F); p.view("H116", "H1", 0, T)
    p.buf("HN0", 128 * H * F); p.buf("HN", 128 * H * F); p.view("HN64", "HN", 0, 64 * H * F)
    for j in range(I // 128):
        p.buf(f"Wg{j}", init=np.ascontiguousarray(m["Wg"][:, j * 128:(j + 1) * 128]))
        p.buf(f"Wu{j}", init=np.ascontiguousarray(m["Wu"][:, j * 128:(j + 1) * 128]))
    p.buf("GT", T); p.buf("UT", T)
    KP = I // 512                                   # down-proj K parts
    for kp in range(KP):
        p.buf(f"DB{kp}", 64 * 512 * F)
        for j in range(H // 128):
            p.buf(f"Wd{j}_{kp}", init=np.ascontiguousarray(
                m["Wd"][kp * 512:(kp + 1) * 512, j * 128:(j + 1) * 128]))
    p.buf("P0", T); p.buf("P1", T)
    p.buf("DOB", (3 * 128 + TILE) * F); p.view("DO16", "DOB", 0, T)
    p.buf("Y", T)

    # ---- attention half
    p.step(rmsg, ["X", "G1"], ["XN0", "XN"])
    if fuse_qkv:
        # one graph: [rope(q) | rope(k) | v] for 2 rows (row 1 = pad), written
        # at the start of a [128,128] buffer whose rows 0..NQ-1 are then the
        # stacked q heads for sdpa; k/v rows copied into the cache at POS.
        Wcat, RT, VT = qkv_rope_synth.pack_weights(m["Wq"], m["Wk"], m["Wv"])
        p.buf("Wcat", init=Wcat)
        p.buf("CS", init=qkv_rope_synth.pack_tables([POS], THETA, 2, RT))
        p.view("XN2", "XN", 0, 2 * H * F)
        p.buf("QF", 128 * D * F)
        p.view("QFO", "QF", 0, 2 * (RT + VT) * 128 * F)
        p.step(nc.qkvrope(2, H, RT, VT), ["XN2", "Wcat", "CS"], ["QFO"])
        p.view("QFK", "QF", NQ * D * F, D * F)
        p.view("QFV", "QF", (NQ + NKV) * D * F, D * F)
        p.view("KR", "KB", POS * D * F, D * F)
        p.view("VR", "VB", POS * D * F, D * F)
        p.copy("QFK", "KR")
        p.copy("QFV", "VR")
        qv = "QF"
    else:
        for h in range(NQ):
            p.view(f"QO{h}", "QB", h * D * F, T)
            p.step(mm, ["XN64", f"Wq{h}"], ["Q"])
            p.step(mm, ["XN64", f"Wqr{h}"], ["QR"])
            p.step(mul, ["Q", "C"], ["T1"])
            p.step(mul, ["QR", "S"], ["T2"])
            p.step(add, ["T1", "T2"], [f"QO{h}"])
        p.step(mm, ["XN64", "Wk"], ["Q"])
        p.step(mm, ["XN64", "Wkr"], ["QR"])
        p.step(mul, ["Q", "C"], ["T1"])
        p.step(mul, ["QR", "S"], ["T2"])
        p.step(add, ["T1", "T2"], ["KO"])
        p.step(mm, ["XN64", "Wv"], ["VO"])
        qv = "QV"
    p.step(sdpa, [qv, "KV", "VV"], ["AS"])
    p.view("H12", "H1", 0, 2 * H * F)
    if fuse_o:
        # one graph: h1 = x + attn @ Wo (rows 0..1; row 0 = the token)
        p.buf("Wo", init=m["Wo"])
        p.view("AB2", "AB", 0, 2 * H * F)
        p.view("X2", "X", 0, 2 * H * F)
        p.step(nc.projres(2, NQ * D, H), ["AB2", "Wo", "X2"], ["H12"])
    else:
        for j in range(H // 128):
            p.view(f"OO{j}", "OB", j * 128 * F, T)
            p.step(mm, ["AB", f"Wo{j}"], [f"OO{j}"])
        p.step(add, ["X16", "O16"], ["H116"])
    # ---- MLP half
    p.step(rmsg, ["H1", "G2"], ["HN0", "HN"])
    if fuse_mlp:
        # glm_synth fused SwiGLU graph per 512-wide slice of I (F <= 512 PSUM
        # bank limit), M=2 rows (PE num_active_rows=1 is degenerate).
        mlp = nc.mlp(2, H, 512)
        add1k = nc.add(1024)
        p.view("HN2", "HN", 0, 2 * H * F)
        for kp in range(I // 512):
            cs = slice(kp * 512, (kp + 1) * 512)
            p.buf(f"Fg{kp}", init=np.ascontiguousarray(m["Wg"][:, cs]))
            p.buf(f"Fu{kp}", init=np.ascontiguousarray(m["Wu"][:, cs]))
            p.buf(f"Fd{kp}", init=np.ascontiguousarray(m["Wd"][cs, :]))
            p.buf(f"MP{kp}", 2 * H * F)
            p.step(mlp, ["HN2", f"Fg{kp}", f"Fu{kp}", f"Fd{kp}"], [f"MP{kp}"])
        p.buf("MS", 2 * H * F)
        p.step(add1k, ["MP0", "MP1"], ["MS"])
        p.view("Y2", "Y", 0, 2 * H * F)
        p.step(add1k, ["H12", "MS"], ["Y2"])
    else:
        for j in range(I // 128):
            kp, qj = divmod(j, 4)
            p.view(f"DA{j}", f"DB{kp}", qj * 128 * F, T)
            p.step(mm, ["HN64", f"Wg{j}"], ["GT"])
            p.step(mm, ["HN64", f"Wu{j}"], ["UT"])
            p.step(silu, ["GT", "UT"], [f"DA{j}"])
        for j in range(H // 128):
            p.view(f"DO{j}", "DOB", j * 128 * F, T)
            p.step(mm, [f"DB0", f"Wd{j}_0"], ["P0"])
            p.step(mm, [f"DB1", f"Wd{j}_1"], ["P1"])
            p.step(add, ["P0", "P1"], [f"DO{j}"])
        p.step(add, ["H116", "DO16"], ["Y"])
    for o in ("Y", "H1", qv if fuse_qkv else "QB", "KB", "VB", "AB"):
        p.out(o)


def build_one(p: ChainPlan, m):
    """The whole block as ONE graph + 2 device copies of the new k/v rows into
    next-step cache buffers (the in-graph caches keep row POS empty)."""
    import block_synth
    c = block_synth.Cfg(H=H, NQ=NQ, NKV=NKV, S=S, I=I, POS=POS, eps=EPS, theta=THETA)
    mm = dict(m, Kc=m["Kc"][None], Vc=m["Vc"][None])
    names = ["bx", "bwcat", "bcs", "bkc", "bvc", "bwo", "bwg", "bwu", "bwd", "bones", "bsel", "brot", "bmask"]
    for nm, a in zip(names, block_synth.pack_inputs(c, mm)):
        p.buf(nm, init=a)
    p.buf("BY", 2 * H * F)
    p.buf("BKV", 2 * 256 * F)
    p.step(p.neffs.block(c), [f"input{i}={nm}" for i, nm in enumerate(names)],
           ["output0=BY", "output1=BKV"])
    KN = np.zeros((S, D), np.float32); KN[:POS] = m["Kc"]
    VN = np.zeros((S, D), np.float32); VN[:POS] = m["Vc"]
    p.buf("KN", init=KN); p.buf("VN", init=VN)
    p.view("BK", "BKV", 0, D * F); p.view("BV", "BKV", D * F, D * F)
    p.view("KNr", "KN", POS * D * F, D * F); p.view("VNr", "VN", POS * D * F, D * F)
    p.copy("BK", "KNr")
    p.copy("BV", "VNr")
    for o in ("BY", "BKV", "KN", "VN"):
        p.out(o)


CC_GEN = r'''
import io, os, sys
import jax, jax.numpy as jnp
H, NQ, NKV, D, S, I, EPS = {H}, {NQ}, {NKV}, {D}, {S}, {I}, {EPS!r}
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
    K = jnp.concatenate([kc, k], 0)
    V = jnp.concatenate([vc, v], 0)
    sc = (q @ K.T) * (1.0 / D ** 0.5)
    pr = jax.nn.softmax(sc, -1)
    a = (pr @ V).reshape(NQ * D)
    h1 = x + a @ wo
    hn = rms(h1, g2)
    return h1 + (jax.nn.silu(hn @ wg) * (hn @ wu)) @ wd
z = lambda *s: jnp.zeros(s, jnp.float32)
lowered = jax.jit(f).lower(z(H), z(H), z(H), z(H, NQ * D), z(H, NKV * D), z(H, NKV * D),
                           z(NQ * D, H), z(H, I), z(H, I), z(I, H), z(S - 1, D), z(S - 1, D),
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


def build_cc(p: ChainPlan, m):
    (p.root / "cc_gen.py").write_text(CC_GEN.format(H=H, NQ=NQ, NKV=NKV, D=D, S=S, I=I, EPS=EPS))
    (p.root / "pre.sh").write_text(CC_PRE)
    ang = POS * rope_synth.inv_freq(THETA)
    args = [("cx", m["x0"]), ("cg1", m["g1"]), ("cg2", m["g2"]), ("cwq", m["Wq"]),
            ("cwk", m["Wk"]), ("cwv", m["Wv"]), ("cwo", m["Wo"]), ("cwg", m["Wg"]),
            ("cwu", m["Wu"]), ("cwd", m["Wd"]), ("ckc", m["Kc"]), ("cvc", m["Vc"]),
            ("cc", np.cos(ang).astype(np.float32)), ("cs", np.sin(ang).astype(np.float32))]
    for n, a in args:
        p.buf(n, init=a)
    p.buf("cy", H * F)
    p.lines.append("step cc.neff " + ",".join(f"input{i}={n}" for i, (n, _) in enumerate(args))
                   + " output0=cy")
    p.out("cy")


def main(work: Path, with_cc=True, iters=20, fuse_mlp=False, fuse_qkv=False, fuse_o=False,
         one=False):
    m = make_model()
    ref = reference(m)
    p = ChainPlan(work / "plan")
    if one:
        build_one(p, m)
    else:
        build_direct(p, m, fuse_mlp=fuse_mlp, fuse_qkv=fuse_qkv, fuse_o=fuse_o)
    n_direct = p.nsteps()
    if with_cc:
        build_cc(p, m)
    p.write(iters=iters, bench=200)
    print(f"plan: {n_direct} direct steps, {len(p.neffs.paths)} distinct direct NEFFs"
          + (" + 1 neuronx-cc NEFF" if with_cc else ""))
    out = work / "out"
    neffchain_run.run(p.root, out, timeout=1500)

    def rep(name, got, want):
        got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
        d = np.abs(got - want).max()
        rel = d / np.abs(want).max()
        print(f"  {name:26s} maxabs {d:.3e}  rel(max) {rel:.2e}")
        return d, rel

    print("direct path vs f64 reference:")
    if one:
        BKV = read_out(out, "BKV", (2, 256))
        rep("k new row (rope)", BKV[0, :D], ref["k"])
        rep("v new row", BKV[0, D:], ref["v"])
        rep("k row in next cache", read_out(out, "KN", (S, D))[POS], ref["k"])
        d, rel = rep("y = block output", read_out(out, "BY")[:H], ref["y"])
    else:
        QB = read_out(out, "QF" if fuse_qkv else "QB", (-1, D))
        KB = read_out(out, "KB", (-1, D))
        VB = read_out(out, "VB", (-1, D))
        rep("q (rope, 4 heads)", QB[:NQ], ref["q"])
        rep("k new row (rope)", KB[POS], ref["k"])
        rep("v new row", VB[POS], ref["v"])
        rep("attn out (sdpa rows 0-3)", read_out(out, "AB")[:NQ * D], ref["a"])
        rep("h1 = x + o", read_out(out, "H1")[:H], ref["h1"])
        d, rel = rep("y = block output", read_out(out, "Y")[:H], ref["y"])
    ok = rel < 1e-4
    if with_cc and (out / "cy").exists():
        print("neuronx-cc path vs f64 reference:")
        rep("y (cc)", read_out(out, "cy"), ref["y"])
        rep("y direct vs cc", read_out(out, "BY" if one else "Y")[:H], read_out(out, "cy"))
    alllines = (out / "timing.txt").read_text().splitlines()
    lines = [l for l in alllines if not l.startswith("bench")]
    for l in alllines:
        if l.startswith("bench"):
            print(" ", l)
    tot = sum(float(l.split("avg")[1].split()[0]) for l in lines[:n_direct])
    print(f"direct chain: {n_direct} executes, sum of step avgs {tot:.1f} us")
    for l in lines[n_direct:]:
        print(" ", l)
    chain = float(lines[-1].split("avg")[1].split()[0])
    if len(lines) > n_direct + 1:
        cc = float(lines[n_direct].split("avg")[1].split()[0])
        print(f"direct chain wall ~ {chain - cc:.1f} us  vs  neuronx-cc single NEFF {cc:.1f} us")
    else:
        print(f"direct chain wall {chain:.1f} us")
    print("BLOCK DIRECT PASS" if ok else "BLOCK DIRECT FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), with_cc="--no-cc" not in sys.argv,
                  fuse_mlp="--fuse-mlp" in sys.argv or "--fuse" in sys.argv,
                  fuse_qkv="--fuse-qkv" in sys.argv or "--fuse" in sys.argv,
                  fuse_o="--fuse-o" in sys.argv or "--fuse" in sys.argv,
                  one="--one" in sys.argv))

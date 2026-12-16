#!/usr/bin/env python3
"""Step-2 device checks for the direct path (one neffchain run on trn1).

  rope   : x[64,512] (R real rows, rest zero = GEMV-by-padding) @ W, @ W_rot
           (rope_synth fold) -> x*C + xr*S  vs HIP rope math on x@W
  gemv   : the same projection outputs vs numpy for R in {1..16} real rows
  sdpa   : (1,128,128,128) 4 real q rows (GQA group stacked in M) vs numpy
  rmsg   : (128,512) y1 = x*g*rsqrt(mean x^2 + eps) vs numpy
  splitk : K=1024 down-proj = 2 x mm(64,512,128) + device add vs numpy

usage: python3 tools/direct_ops_device.py WORKDIR
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neffchain_run  # noqa: E402
import rope_synth  # noqa: E402
from direct_plan import ChainPlan, read_out  # noqa: E402

THETA = 1e6
EPS = 1e-6


def main(work: Path):
    rng = np.random.default_rng(1234)
    p = ChainPlan(work / "plan")
    nc = p.neffs
    mm = nc.matmul(64, 512, 128)
    mul, add = nc.mul(8192), nc.add(8192)

    # rope + gemv
    R = 16
    x = np.zeros((64, 512), np.float32)
    x[:R] = rng.standard_normal((R, 512)).astype(np.float32)
    W = (rng.standard_normal((512, 128)) / np.sqrt(512)).astype(np.float32)
    Wr = rope_synth.fold_rot_weights(W)
    pos = np.array([0, 1, 2, 7, 31, 100, 127, 128, 1000, 4095, 4096, 8191,
                    32767, 65535, 100000, 131071][:R])
    C, S = rope_synth.rope_tables(pos, THETA, heads=1, rows=64)
    for n, a in (("x", x), ("W", W), ("Wr", Wr), ("C", C), ("S", S)):
        p.buf(n, init=a)
    for n in ("Q", "QR", "T1", "T2", "Y"):
        p.buf(n, 64 * 128 * 4)
    p.step(mm, ["x", "W"], ["Q"])
    p.step(mm, ["x", "Wr"], ["QR"])
    p.step(mul, ["Q", "C"], ["T1"])
    p.step(mul, ["QR", "S"], ["T2"])
    p.step(add, ["T1", "T2"], ["Y"])
    p.out("Q"); p.out("Y")

    # sdpa d=128
    q = np.zeros((128, 128), np.float32)
    q[:4] = rng.standard_normal((4, 128))
    k = rng.standard_normal((128, 128)).astype(np.float32)
    v = rng.standard_normal((128, 128)).astype(np.float32)
    p.buf("sq", init=q); p.buf("sk", init=k); p.buf("sv", init=v)
    p.buf("so", 128 * 128 * 4)
    p.step(nc.sdpa(1, 128, 128, 128), ["sq", "sk", "sv"], ["so"])
    p.out("so")

    # rmsg 128x512
    xr = rng.standard_normal((128, 512)).astype(np.float32) * 3
    g = (1 + 0.1 * rng.standard_normal(512)).astype(np.float32)
    p.buf("rx", init=xr); p.buf("rg", init=g)
    p.buf("ry0", 128 * 512 * 4); p.buf("ry1", 128 * 512 * 4)
    p.step(nc.rmsg(128, 512, EPS), ["rx", "rg"], ["ry0", "ry1"])
    p.out("ry0"); p.out("ry1")

    # split-K down proj K=1024
    h = np.zeros((64, 1024), np.float32)
    h[:4] = rng.standard_normal((4, 1024))
    Wd = (rng.standard_normal((1024, 128)) / 32).astype(np.float32)
    p.buf("h0", init=np.ascontiguousarray(h[:, :512]))
    p.buf("h1", init=np.ascontiguousarray(h[:, 512:]))
    p.buf("wd0", init=Wd[:512]); p.buf("wd1", init=Wd[512:])
    for n in ("d0", "d1", "dy"):
        p.buf(n, 64 * 128 * 4)
    p.step(mm, ["h0", "wd0"], ["d0"])
    p.step(mm, ["h1", "wd1"], ["d1"])
    p.step(add, ["d0", "d1"], ["dy"])
    p.out("dy")

    p.write(iters=20)
    out = work / "out"
    neffchain_run.run(p.root, out)

    ok = True

    def rep(name, got, ref, tol):
        nonlocal ok
        d = np.abs(got.astype(np.float64) - ref).max()
        rel = d / max(np.abs(ref).max(), 1e-30)
        good = d < tol
        ok &= good
        print(f"{name:28s} maxabs {d:.3e} rel {rel:.2e} (tol {tol:g}) {'PASS' if good else 'FAIL'}")

    Q = read_out(out, "Q", (64, 128))
    Y = read_out(out, "Y", (64, 128))
    q_ref = x.astype(np.float64) @ W
    rep("gemv mm(64,512,128) R=16", Q, q_ref, 1e-4)
    rep("gemv padded rows == 0", Q[R:], np.zeros_like(Q[R:]), 1e-30 + 1e-12)
    y_ref = np.zeros((64, 128))
    y_ref[:R] = rope_synth.rope_ref(q_ref[:R], pos, THETA)
    rep("rope (fold+tables) vs HIP", Y, y_ref, 1e-4)
    so = read_out(out, "so", (128, 128)).astype(np.float64)
    s = q.astype(np.float64) @ k.T / np.sqrt(128)
    pr = np.exp(s - s.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
    rep("sdpa(1,128,128,128)", so, pr @ v, 1e-4)
    x64 = xr.astype(np.float64)
    r = 1 / np.sqrt((x64 ** 2).mean(1, keepdims=True) + EPS)
    rep("rmsg(128,512) y0", read_out(out, "ry0", (128, 512)), x64 * r, 1e-4)
    rep("rmsg(128,512) y1", read_out(out, "ry1", (128, 512)), x64 * r * g, 1e-4)
    rep("split-K K=1024 + add", read_out(out, "dy", (64, 128)), h.astype(np.float64) @ Wd, 1e-4)
    print((out / "timing.txt").read_text())
    print("DIRECT OPS DEVICE PASS" if ok else "DIRECT OPS DEVICE FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))

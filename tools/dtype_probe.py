#!/usr/bin/env python3
"""Accuracy probe for KV-cache / activation / attention-probability dtypes on the
direct-path decode numerics (box-side numpy emulation, no device).

Emulates the 40-layer decode of the token at POS for the NP cached prompts
(tools/batch_prep.py reference cache: x0, per-layer K/V of the POS earlier tokens,
f64 rows) exactly as the device computes it: fp8 E4M3 weights with per-column
scales, per-row activation scale max/232, rope, softmax, f32 elsewhere. Variants
switch one thing at a time:

  base       device numerics (f32 KV, f32 activations, f32 probabilities)
  kv8        K and V cache in fp8 E4M3, scale per (token, head) = max|.|/224;
             q also fp8 per head (fp8 q x fp8 K scores, trick #4 / P8); new k/v too
  kvbf16     K and V cache rounded to bf16
  act16      hidden state and every activation tile stored in bf16 (PSUM f32)
  p8         attention probabilities to fp8 (scale per head = max p / 224) before PV
  res8       negative control: the residual stream itself in fp8 (per-row scale)

usage (box): python dtype_probe.py CACHE NP L
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_prep as rp  # noqa: E402
from hip_frontend import decode_e4m3, encode_e4m3  # noqa: E402

POS = rp.POS
f64 = np.float64


def e4(v, lim):
    """per-vector fp8 round trip with scale max|v| / lim (vector = last axis)."""
    v = np.asarray(v, np.float32)
    s = np.maximum(np.abs(v).max(-1, keepdims=True) / np.float32(lim), np.float32(2.0 ** -126))
    return decode_e4m3(encode_e4m3(v / s)).astype(f64) * s.astype(f64)


def bf16(v):
    u = np.asarray(v, np.float32).view(np.uint32).astype(np.uint64)
    return ((((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32)).view(np.float32).astype(f64)


def layer(x, K, V, W, g1, g2, var):
    """one decode layer for one row. W: {name: (deq weights f32 [K, N])}; K, V [NKV, POS, D]."""
    act = bf16 if var == "act16" else (lambda v: np.asarray(v, f64))
    qmm = lambda v, w: (e4(v, 232.0).astype(np.float32) @ W[w]).astype(f64)     # per-row act scale; f32 accumulate
    xn = act(rp.rms(x[None], g1)[0])
    q = qmm(xn, "q").reshape(rp.NQ, rp.D)
    k = qmm(xn, "k").reshape(rp.NKV, rp.D)
    v = qmm(xn, "v").reshape(rp.NKV, rp.D)
    q = rp.rope(q[None], [POS])[0]
    k = rp.rope(k[None], [POS])[0]
    q, k, v = act(q), act(k), act(v)
    Kc, Vc = np.concatenate([K, k[:, None]], 1), np.concatenate([V, v[:, None]], 1)
    if var == "kv8":
        Kc, Vc, q = e4(Kc, 224.0), e4(Vc, 224.0), e4(q, 224.0)
    elif var == "kvbf16":
        Kc, Vc = bf16(Kc), bf16(Vc)
    G = rp.NQ // rp.NKV
    o = np.zeros((rp.NQ, rp.D))
    for h in range(rp.NQ):
        j = h // G
        sc = Kc[j] @ q[h] / np.sqrt(rp.D)
        p = np.exp(sc - sc.max())
        p = p / p.sum()
        if var == "p8":
            p = e4(p, 224.0)
        o[h] = p @ Vc[j]
    h1 = act(x + qmm(act(o.reshape(-1)), "o"))
    if var == "res8":
        h1 = e4(h1, 232.0)
    hn = act(rp.rms(h1[None], g2)[0])
    g, u = act(qmm(hn, "g")), act(qmm(hn, "u"))
    a = act(g / (1 + np.exp(-g)) * u)
    y = act(h1 + qmm(a, "d"))
    if var == "res8":
        y = e4(y, 232.0)
    return y, (Kc, Vc)


def main(cache: Path, NP: int, L: int, variants=("base", "kv8", "kvbf16", "act16", "p8", "res8")):
    import time
    xs = {(v, p): np.load(cache / f"p{p}" / "x0.npy").astype(f64) for v in variants for p in range(NP)}
    kverr = {v: [] for v in variants}
    for l in range(L):
        t0 = time.time()
        codes, g1, g2 = rp.layer_codes(l)
        W = {k: rp.deq(cd, sc) for k, (cd, sc) in codes.items()}
        for p in range(NP):
            K = np.load(cache / f"p{p}" / f"K{l}.npy").astype(f64)
            V = np.load(cache / f"p{p}" / f"V{l}.npy").astype(f64)
            for v in variants:
                xs[(v, p)], (Kc, Vc) = layer(xs[(v, p)], K, V, W, g1, g2, v)
                if p == 0 and l in (0, L - 1):
                    kverr[v].append((l, np.linalg.norm(Kc[:, :POS] - K) / np.linalg.norm(K),
                                     np.linalg.norm(Vc[:, :POS] - V) / np.linalg.norm(V)))
        print(f"layer {l}: {time.time() - t0:.1f} s", flush=True)
    normf = rp.bf16_rows(rp.safetensor("model.norm.weight"))
    head = rp.safetensor("lm_head.weight")

    def logits(y):
        h = rp.rms(np.asarray(y, f64)[None], normf)[0].astype(np.float32)
        o = np.empty(head.shape[0], np.float32)
        for i in range(0, head.shape[0], 8192):
            o[i:i + 8192] = rp.bf16_rows(head[i:i + 8192]) @ h
        return o
    for p in range(NP):
        yr = np.load(cache / f"p{p}" / f"y{L - 1}.npy")
        Lr = logits(yr)
        tr = np.argsort(-Lr)[:10]
        for v in variants:
            y = xs[(v, p)]
            Lg = logits(y)
            top = np.argsort(-Lg)[:10]
            print(f"prompt {p} {v:7s}: y rel-L2 {np.linalg.norm(y - yr) / np.linalg.norm(yr):.3e} | logits rel-L2 "
                  f"{np.linalg.norm(Lg - Lr) / np.linalg.norm(Lr):.3e} | top1 {'==' if top[0] == tr[0] else '!='} "
                  f"top5 {len(set(top[:5]) & set(tr[:5]))}/5 top10 {len(set(top) & set(tr))}/10")
    for v in variants:
        print(f"KV-cache rel error (prompt 0) {v:7s}: " +
              ", ".join(f"layer {l}: K {ek:.2e} V {ev:.2e}" for l, ek, ev in kverr[v]))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))

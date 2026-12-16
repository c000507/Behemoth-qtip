#!/usr/bin/env python3
"""Box-side preparation / checking for the real-weights layer run
(tools/real_layer.py). Runs on the trn1 box next to the data.

  prep  : read Devstral layer 0 from the engine's prepared shard file
          (/home/ubuntu/work/b18/prepared/model-layer-00000.bin: TP=2 ranks,
          E4M3 codes [in][out] + per-out-column f32 scales, MLP in the
          nki_mlp.tile_weight layout), real token embeddings, the layer-0
          KV cache of POS earlier real tokens, the f64 reference, and every
          input file of the plan (one-graph fp8 + f32, neuronx-cc fp8 + f32).
  post  : logits through the real final norm + lm_head (a 1-layer truncated
          model) for every device output vs the reference.

usage: python real_prep.py prep PLANDIR | post PLANDIR OUTDIR
"""
import json
import struct
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

B18 = "/home/ubuntu/work/b18"
H, D, NQ, NKV, I, TP = 5120, 128, 32, 8, 32768, 2
EPS, THETA = 1e-5, 1e9
POS, S = 127, 128
E4 = ml_dtypes.float8_e4m3fn


def cfg():
    import block_stream as b
    return b.Cfg(H=H, NQ=NQ, NKV=NKV, S=S, I=I, POS=POS, eps=EPS, theta=THETA)


def load_prepared(layer=0):
    w = {}
    with open(f"{B18}/prepared/model-layer-{layer:05d}.bin", "rb") as f:
        assert f.read(8) == b"BSHD0001"
        n = struct.unpack("<I", f.read(4))[0]
        entries = [struct.unpack("<IIQ", f.read(16)) for _ in range(n)]
        for rank, slot, nbytes in entries:
            w[(rank, slot)] = np.frombuffer(f.read(nbytes), np.uint8)
    return w


def untile(t, K, N):
    """inverse of nki_mlp.tile_weight ([K, N] -> blocks (kb, nb) of 128 x 4 x 1024)."""
    return t.reshape(K // 512, N // 1024, 128, 4, 1024).transpose(0, 3, 2, 1, 4).reshape(K, N)


def layer_codes(layer=0):
    """-> {name: (codes uint8 [K, N], scale f32 [N])}, g1, g2 (full layer, TP ranks joined)."""
    w = load_prepared(layer)
    f32 = lambda b: b.view(np.float32)
    out = {}
    q = [(w[(r, 0)].reshape(H, -1), f32(w[(r, 1)])) for r in range(TP)]
    k = [(w[(r, 4)].reshape(H, -1), f32(w[(r, 5)])) for r in range(TP)]
    v = [(w[(r, 6)].reshape(H, -1), f32(w[(r, 7)])) for r in range(TP)]
    for name, parts in (("q", q), ("k", k), ("v", v)):
        out[name] = (np.concatenate([p[0] for p in parts], 1), np.concatenate([p[1] for p in parts]))
    o = [w[(r, 2)].reshape(-1, H) for r in range(TP)]
    out["o"] = (np.concatenate(o, 0), f32(w[(0, 3)]))
    FFl = I // TP
    for name, slot in (("g", 8), ("u", 10)):
        parts = [untile(w[(r, slot)], H, FFl) for r in range(TP)]
        out[name] = (np.concatenate(parts, 1), np.concatenate([f32(w[(r, slot + 1)]) for r in range(TP)]))
    d = [untile(w[(r, 12)], FFl, H) for r in range(TP)]
    out["d"] = (np.concatenate(d, 0), f32(w[(0, 13)]))
    for kk, (cd, sc) in out.items():
        assert cd.shape[1] == sc.shape[0], (kk, cd.shape, sc.shape)
    return out, f32(w[(0, 100)]).copy(), f32(w[(0, 101)]).copy()


def deq(codes, scale):
    return codes.view(E4).astype(np.float32) * scale[None, :]


def safetensor(name):
    path = f"{B18}/model/model-embed.safetensors"
    with open(path, "rb") as f:
        hn = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hn))
    e = hdr[name]
    off = e["data_offsets"][0]
    return np.memmap(path, dtype=np.uint16, mode="r", offset=8 + hn + off, shape=tuple(e["shape"]))


def bf16_rows(a):
    return (np.asarray(a, dtype=np.uint32) << 16).view(np.float32)


def rms(x, g):
    x = np.asarray(x, np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * g


def rope(z, pos):
    inv = THETA ** (-np.arange(0, D, 2, dtype=np.float64) / D)
    ang = np.asarray(pos, np.float64)[:, None] * inv[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    a, b = z[..., :D // 2], z[..., D // 2:]
    return np.concatenate([a * c - b * s, b * c + a * s], -1)


def prep(plan: Path):
    import block_stream as b
    c = cfg()
    W8, g1, g2 = layer_codes()
    for k_, (cd, _) in W8.items():
        print(k_, cd.shape, "max code", int((cd & 0x7F).max()), flush=True)
    Wf = {k_: deq(cd, sc) for k_, (cd, sc) in W8.items()}
    rng = np.random.default_rng(2026)
    tokens = rng.integers(1000, 131072, POS + 1)
    emb = bf16_rows(safetensor("model.embed_tokens.weight")[tokens])           # [POS+1, H]
    hn = rms(emb[:POS], g1)
    Kc = rope((hn @ Wf["k"]).reshape(POS, NKV, D), np.arange(POS)).transpose(1, 0, 2)
    Vc = (hn @ Wf["v"]).reshape(POS, NKV, D).transpose(1, 0, 2)
    Kc, Vc = Kc.astype(np.float32), Vc.astype(np.float32)
    x0 = emb[POS]
    # f64 reference (dequantised checkpoint weights)
    x = x0.astype(np.float64)[None]
    xn = rms(x, g1)
    q = rope((xn @ Wf["q"]).reshape(1, NQ, D), [POS])[0]
    kk = rope((xn @ Wf["k"]).reshape(1, NKV, D), [POS])[0]
    vv = (xn @ Wf["v"]).reshape(NKV, D)
    G = NQ // NKV
    a = np.zeros((NQ, D))
    for h in range(NQ):
        j = h // G
        K = np.concatenate([Kc[j], kk[j:j + 1]], 0)
        V = np.concatenate([Vc[j], vv[j:j + 1]], 0)
        sc = K @ q[h] / np.sqrt(D)
        p = np.exp(sc - sc.max())
        a[h] = (p / p.sum()) @ V
    h1 = x + a.reshape(1, -1) @ Wf["o"]
    hn2 = rms(h1, g2)
    gg, uu = hn2 @ Wf["g"], hn2 @ Wf["u"]
    y = h1 + (gg / (1 + np.exp(-gg)) * uu) @ Wf["d"]
    np.save(plan / "y_ref.npy", y[0])
    np.save(plan / "kv_ref.npy", np.concatenate([kk.ravel(), vv.ravel()]))
    print("reference done |y|max", np.abs(y).max(), flush=True)

    def write(name, arr):
        arr = np.ascontiguousarray(arr)
        arr.tofile(plan / f"{name}.bin")
        want = json.loads((plan / "sizes.json").read_text())[name]
        assert arr.nbytes == want, (name, arr.nbytes, want)

    f8 = b.assemble(c, x0, Kc, Vc, W8, g1, g2, fp8=True, gdev=True)
    for i, a_ in enumerate(f8):
        write(f"p8_{i}", a_)
    f32 = b.assemble(c, x0, Kc, Vc, Wf, g1, g2, fp8=False, gdev=True)
    shared = {5: "p32_wo", 6: "p32_wg", 7: "p32_wu", 8: "p32_wd"}
    for i, a_ in enumerate(f32):
        write(shared.get(i, f"p32_{i}"), a_)
    del f32
    ang = POS * THETA ** (-np.arange(0, D, 2, dtype=np.float64) / D)
    cc_common = {"c_x": x0, "c_g1": g1, "c_g2": g2, "c_kc": Kc, "c_vc": Vc,
                 "c_c": np.cos(ang).astype(np.float32), "c_s": np.sin(ang).astype(np.float32),
                 "c_wq": Wf["q"], "c_wk": Wf["k"], "c_wv": Wf["v"],
                 "c_wsq": np.concatenate([W8["q"][1] / np.sqrt(D), W8["k"][1], W8["v"][1]]).astype(np.float32),
                 "c_wso": W8["o"][1], "c_wsg": W8["g"][1], "c_wsu": W8["u"][1], "c_wsd": W8["d"][1]}
    for k_, v_ in cc_common.items():
        write(k_, np.asarray(v_, np.float32))
    print("inputs written", flush=True)


def post(plan: Path, out: Path):
    y_ref = np.load(plan / "y_ref.npy")
    kv_ref = np.load(plan / "kv_ref.npy")
    normf = bf16_rows(safetensor("model.norm.weight"))
    head = safetensor("lm_head.weight")

    def logits(y):
        h = rms(np.asarray(y, np.float64)[None], normf)[0].astype(np.float32)
        out_ = np.empty(head.shape[0], np.float32)
        for i in range(0, head.shape[0], 8192):
            out_[i:i + 8192] = bf16_rows(head[i:i + 8192]) @ h
        return out_
    L_ref = logits(y_ref)
    top_ref = np.argsort(-L_ref)[:10]
    print(f"reference: top-5 tokens {top_ref[:5].tolist()}  logit range [{L_ref.min():.2f}, {L_ref.max():.2f}]")
    for name in [f.name for f in sorted(out.glob("BY*"))] + ["cy8", "cy32"]:
        p_ = out / name
        if not p_.exists():
            print(f"{name}: missing")
            continue
        y = np.fromfile(p_, np.float32)[:H]
        if not np.isfinite(y).all():
            print(f"{name}: non-finite output")
            continue
        L = logits(y)
        top = np.argsort(-L)[:10]
        rl2 = np.linalg.norm(y - y_ref) / np.linalg.norm(y_ref)
        lrl2 = np.linalg.norm(L - L_ref) / np.linalg.norm(L_ref)
        print(f"{name:5s} y rel-L2 {rl2:.3e} maxabs {np.abs(y - y_ref).max():.3e} | logits rel-L2 {lrl2:.3e} "
              f"maxabs {np.abs(L - L_ref).max():.3e} | top1 {'==' if top[0] == top_ref[0] else '!='} "
              f"top5 overlap {len(set(top[:5]) & set(top_ref[:5]))}/5 top10 overlap "
              f"{len(set(top) & set(top_ref))}/10")
    for name in [f.name for f in sorted(out.glob("BKV*"))]:
        p_ = out / name
        if p_.exists():
            kv = np.fromfile(p_, np.float32).reshape(2, -1)[0]
            print(f"{name}: new k/v rows rel-L2 {np.linalg.norm(kv - kv_ref) / np.linalg.norm(kv_ref):.3e}")


def forward_seq(Hs, Wf, g1, g2):
    """f64 causal forward of one layer over all T tokens -> (out [T, H], k, v [NKV, T, D])."""
    T = Hs.shape[0]
    xn = rms(Hs, g1)
    q = rope((xn @ Wf["q"]).reshape(T, NQ, D), np.arange(T))
    k = rope((xn @ Wf["k"]).reshape(T, NKV, D), np.arange(T))
    v = (xn @ Wf["v"]).reshape(T, NKV, D)
    G = NQ // NKV
    a = np.zeros((T, NQ, D))
    causal = np.tril(np.ones((T, T), bool))
    for h in range(NQ):
        j = h // G
        sc = q[:, h] @ k[:, j].T / np.sqrt(D)
        sc = np.where(causal, sc, -np.inf)
        p = np.exp(sc - sc.max(1, keepdims=True))
        a[:, h] = (p / p.sum(1, keepdims=True)) @ v[:, j]
    h1 = Hs + a.reshape(T, -1) @ Wf["o"]
    hn = rms(h1, g2)
    gg, uu = hn @ Wf["g"], hn @ Wf["u"]
    return h1 + (gg / (1 + np.exp(-gg)) * uu) @ Wf["d"], k.transpose(1, 0, 2), v.transpose(1, 0, 2)


def stack_prep(plan: Path, L: int):
    """Inputs of L consecutive real layers + the f64 reference of the decode
    token after L layers (context caches = reference k/v of tokens 0..POS-1)."""
    import time
    import block_stream as b
    c = cfg()
    rng = np.random.default_rng(2026)
    tokens = rng.integers(1000, 131072, POS + 1)
    Hs = bf16_rows(safetensor("model.embed_tokens.weight")[tokens]).astype(np.float64)   # [T, H]
    sizes = json.loads((plan / "sizes.json").read_text())
    ang = POS * THETA ** (-np.arange(0, D, 2, dtype=np.float64) / D)
    for l in range(L):
        t0 = time.time()
        W8, g1, g2 = layer_codes(l)
        assert max(int((cd & 0x7F).max()) for cd, _ in W8.values()) < 0x78
        Wf = {k_: deq(cd, sc) for k_, (cd, sc) in W8.items()}
        out, K, V = forward_seq(Hs, Wf, g1, g2)
        Kc, Vc = K[:, :POS].astype(np.float32), V[:, :POS].astype(np.float32)
        x0 = Hs[POS].astype(np.float32)
        for i, a_ in enumerate(b.assemble(c, x0, Kc, Vc, W8, g1, g2, fp8=True, gdev=True)):
            if l > 0 and i == 0:
                continue                                    # layer input comes from the device chain
            name = f"L{l}_p8_{i}"
            a_ = np.ascontiguousarray(a_)
            assert a_.nbytes == sizes[name], (name, a_.nbytes, sizes[name])
            a_.tofile(plan / f"{name}.bin")
        extra = {"c_g1": g1, "c_g2": g2, "c_kc": Kc, "c_vc": Vc,
                 "c_wsq": np.concatenate([W8["q"][1] / np.sqrt(D), W8["k"][1], W8["v"][1]]),
                 "c_wso": W8["o"][1], "c_wsg": W8["g"][1], "c_wsu": W8["u"][1], "c_wsd": W8["d"][1]}
        if l == 0:
            extra["c_x"] = x0
        for k_, v_ in extra.items():
            v_ = np.ascontiguousarray(np.asarray(v_, np.float32))
            name = f"L{l}_{k_}"
            assert v_.nbytes == sizes[name], (name, v_.nbytes, sizes[name])
            v_.tofile(plan / f"{name}.bin")
        Hs = out
        del Wf, W8
        print(f"layer {l}: inputs + reference {time.time() - t0:.1f} s, |h|max {np.abs(Hs[POS]).max():.3f}",
              flush=True)
    for nm, v_ in (("c_c", np.cos(ang)), ("c_s", np.sin(ang))):
        np.asarray(v_, np.float32).tofile(plan / f"{nm}.bin")
    np.save(plan / "y_ref.npy", Hs[POS])


def tp_prep(plan: Path, L: int):
    """Tensor-parallel (TP=2) inputs: rank r gets the engine's own rank-r
    shards (q/k/v/gate/up output columns, o/down input rows), its 4 KV heads'
    caches, replicated norms; plus the same f64 full-model reference."""
    import time
    import block_stream as b
    TPc = b.Cfg(H=H, NQ=NQ // TP, NKV=NKV // TP, S=S, I=I // TP, POS=POS, eps=EPS, theta=THETA)
    rng = np.random.default_rng(2026)
    tokens = rng.integers(1000, 131072, POS + 1)
    Hs = bf16_rows(safetensor("model.embed_tokens.weight")[tokens]).astype(np.float64)
    sizes = json.loads((plan / "sizes.json").read_text())
    FFl = I // TP
    for l in range(L):
        t0 = time.time()
        w = load_prepared(l)
        f32v = lambda bb: bb.view(np.float32)
        Wfull, g1, g2 = layer_codes(l)
        Wf = {k_: deq(cd, sc) for k_, (cd, sc) in Wfull.items()}
        out, K, V = forward_seq(Hs, Wf, g1, g2)
        x0 = Hs[POS].astype(np.float32)
        for r in range(TP):
            Wr = {"q": (w[(r, 0)].reshape(H, -1), f32v(w[(r, 1)])), "k": (w[(r, 4)].reshape(H, -1), f32v(w[(r, 5)])),
                  "v": (w[(r, 6)].reshape(H, -1), f32v(w[(r, 7)])), "o": (w[(r, 2)].reshape(-1, H), f32v(w[(r, 3)])),
                  "g": (untile(w[(r, 8)], H, FFl), f32v(w[(r, 9)])), "u": (untile(w[(r, 10)], H, FFl), f32v(w[(r, 11)])),
                  "d": (untile(w[(r, 12)], FFl, H), f32v(w[(r, 13)]))}
            hk = slice(r * NKV // TP, (r + 1) * NKV // TP)
            Kc = K[hk, :POS].astype(np.float32)
            Vc = V[hk, :POS].astype(np.float32)
            for i, a_ in enumerate(b.assemble(TPc, x0, Kc, Vc, Wr, g1, g2, fp8=True, gdev=True)):
                if i == 0 and l > 0:
                    continue
                name = f"L{l}_r{r}_{i}"
                a_ = np.ascontiguousarray(a_)
                assert a_.nbytes == sizes[name], (name, a_.nbytes, sizes[name])
                a_.tofile(plan / f"{name}.bin")
        Hs = out
        del Wf, Wfull, w
        print(f"layer {l}: {time.time() - t0:.1f} s", flush=True)
    np.save(plan / "y_ref.npy", Hs[POS])


def stack_post(plan: Path, out: Path):
    y_ref = np.load(plan / "y_ref.npy")
    normf = bf16_rows(safetensor("model.norm.weight"))
    head = safetensor("lm_head.weight")

    def logits(y):
        h = rms(np.asarray(y, np.float64)[None], normf)[0].astype(np.float32)
        o = np.empty(head.shape[0], np.float32)
        for i in range(0, head.shape[0], 8192):
            o[i:i + 8192] = bf16_rows(head[i:i + 8192]) @ h
        return o
    Lr = logits(y_ref)
    top_ref = np.argsort(-Lr)[:10]
    print(f"reference after the stack: top-5 {top_ref[:5].tolist()}, |y|max {np.abs(y_ref).max():.3f}")
    for name in ("YS", "CYS", "YTP"):
        p_ = out / name
        if not p_.exists():
            print(name, "missing"); continue
        y = np.fromfile(p_, np.float32)[:H]
        if not np.isfinite(y).all():
            print(name, "non-finite"); continue
        Lg = logits(y)
        top = np.argsort(-Lg)[:10]
        print(f"{name:4s} y rel-L2 {np.linalg.norm(y - y_ref) / np.linalg.norm(y_ref):.3e} | logits rel-L2 "
              f"{np.linalg.norm(Lg - Lr) / np.linalg.norm(Lr):.3e} maxabs {np.abs(Lg - Lr).max():.3e} | top1 "
              f"{'==' if top[0] == top_ref[0] else '!='} top5 {len(set(top[:5]) & set(top_ref[:5]))}/5 "
              f"top10 {len(set(top) & set(top_ref))}/10")
    if (out / "YS").exists() and (out / "CYS").exists():
        a_, c_ = np.fromfile(out / "YS", np.float32)[:H], np.fromfile(out / "CYS", np.float32)
        print(f"ours vs neuronx-cc stack: y rel-L2 {np.linalg.norm(a_ - c_) / np.linalg.norm(c_):.3e}")


if __name__ == "__main__":
    if sys.argv[1] == "stack-prep":
        stack_prep(Path(sys.argv[2]), int(sys.argv[3]))
        sys.exit(0)
    if sys.argv[1] == "tp-prep":
        tp_prep(Path(sys.argv[2]), int(sys.argv[3]))
        sys.exit(0)
    if sys.argv[1] == "stack-post":
        stack_post(Path(sys.argv[2]), Path(sys.argv[3]))
        sys.exit(0)
    if sys.argv[1] == "prep":
        prep(Path(sys.argv[2]))
    else:
        post(Path(sys.argv[2]), Path(sys.argv[3]))

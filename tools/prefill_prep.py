#!/usr/bin/env python3
"""Box-side inputs / f64 references / checks for prefill (tools/prefill_tp.py).

  ref  CACHE L                f64 causal forward of one 2176-token prompt through L
                              layers; per layer: K, V [8, 2176, 128] f32, rows
                              [0:128] and [2048:2176] of the layer input and output.
  prep PLAN CACHE L T0        prefill_stream inputs for the 128-row block at T0
                              (KV cache of [0, T0) from the f64 reference)
  post PLAN OUT CACHE L T0    block rows / last-row logits vs f64; new K/V vs f64
"""
import os
import sys
from pathlib import Path

import time  # noqa: F401

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_prep as rp  # noqa: E402

T = 2176
BLOCKS = (0, 2048)


def tokens():
    return np.random.default_rng(int(os.environ.get("PF_SEED", 4000))).integers(1000, 131072, T)


def ref(cache: Path, L: int):
    import time
    cache.mkdir(parents=True, exist_ok=True)
    Hs = rp.bf16_rows(rp.safetensor("model.embed_tokens.weight")[tokens()]).astype(np.float64)
    start = 0
    while start < L and (cache / f"out{start}.npy").exists():
        start += 1
    if start:
        if start >= L:
            return
        Hs = np.load(cache / f"H{start - 1}.npy")
    else:
        np.save(cache / "in0.npy", np.stack([Hs[b:b + 128] for b in BLOCKS]).astype(np.float32))
    for l in range(start, L):
        t0 = time.time()
        Wfull, g1, g2 = rp.layer_codes(l)
        Wf = {k: rp.deq(cd, sc) for k, (cd, sc) in Wfull.items()}
        out, K, V = rp.forward_seq(Hs, Wf, g1, g2)
        np.save(cache / f"K{l}.npy", K.astype(np.float32))
        np.save(cache / f"V{l}.npy", V.astype(np.float32))
        np.save(cache / f"out{l}.npy", np.stack([out[b:b + 128] for b in BLOCKS]).astype(np.float64))
        np.save(cache / f"H{l}.npy", out)
        if l > 0 and (cache / f"H{l - 1}.npy").exists():
            (cache / f"H{l - 1}.npy").unlink()
        Hs = out
        del Wf, Wfull
        print(f"ref layer {l}: {time.time() - t0:.1f} s", flush=True)


def rank_w(w, r):
    f32v = lambda bb: bb.view(np.float32)
    FF = rp.I // rp.TP
    return {"q": (w[(r, 0)].reshape(rp.H, -1), f32v(w[(r, 1)])), "k": (w[(r, 4)].reshape(rp.H, -1), f32v(w[(r, 5)])),
            "v": (w[(r, 6)].reshape(rp.H, -1), f32v(w[(r, 7)])), "o": (w[(r, 2)].reshape(-1, rp.H), f32v(w[(r, 3)])),
            "g": (rp.untile(w[(r, 8)], rp.H, FF), f32v(w[(r, 9)])), "u": (rp.untile(w[(r, 10)], rp.H, FF), f32v(w[(r, 11)])),
            "d": (rp.untile(w[(r, 12)], FF, rp.H), f32v(w[(r, 13)]))}


def cfg(T0):
    import prefill_stream as ps
    return ps.Cfg(H=rp.H, NQ=rp.NQ // rp.TP, NKV=rp.NKV // rp.TP, I=rp.I // rp.TP, T0=T0, eps=rp.EPS,
                  theta=rp.THETA)


def prep(plan: Path, cache: Path, L: int, T0: int):
    import json
    import time
    import prefill_stream as ps
    c = cfg(T0)
    sizes = json.loads((plan / "sizes.json").read_text())
    x0 = np.load(cache / "in0.npy")[BLOCKS.index(T0)]
    for l in range(L):
        t0 = time.time()
        w = rp.load_prepared(l)
        _, g1, g2 = rp.layer_codes(l)
        K = np.load(cache / f"K{l}.npy", mmap_mode="r")
        V = np.load(cache / f"V{l}.npy", mmap_mode="r")
        for r in range(rp.TP):
            W = rank_w(w, r)
            hk = slice(r * rp.NKV // rp.TP, (r + 1) * rp.NKV // rp.TP)
            A = ps.assemble_attn(c, x0, W, g1, np.asarray(K[hk, :T0]), np.asarray(V[hk, :T0]))
            Mi = ps.assemble_mlp(c, np.zeros((128, rp.H), np.float32), W, g2)
            for tag, ins in (("A", A), ("M", Mi)):
                for i, a_ in enumerate(ins):
                    if i == 0 and (tag == "M" or l > 0):
                        continue
                    name = f"{tag}{l}_r{r}_{i}"
                    a_ = np.ascontiguousarray(a_)
                    assert a_.nbytes == sizes[name], (name, a_.nbytes, sizes[name])
                    a_.tofile(plan / f"{name}.bin")
        print(f"prep layer {l}: {time.time() - t0:.1f} s", flush=True)


def post(plan: Path, out: Path, cache: Path, L: int, T0: int):
    bi = BLOCKS.index(T0)
    Y = [np.fromfile(out / f"Y{r}", np.float32).reshape(128, rp.H) for r in range(2)]
    print(f"ranks bit-identical: {np.array_equal(Y[0], Y[1])}")
    y, yr = Y[0].astype(np.float64), np.load(cache / f"out{L - 1}.npy")[bi]
    if not np.isfinite(y).all():
        print("NON-FINITE rows:", np.nonzero(~np.isfinite(y).all(1))[0][:10])
        return
    e = np.linalg.norm(y - yr, axis=1) / np.linalg.norm(yr, axis=1)
    print(f"block rows y rel-L2: mean {e.mean():.3e} max {e.max():.3e} (row {e.argmax()}) min {e.min():.3e}")
    normf = rp.bf16_rows(rp.safetensor("model.norm.weight"))
    head = rp.safetensor("lm_head.weight")

    def logits(v):
        h = rp.rms(np.asarray(v, np.float64)[None], normf)[0].astype(np.float32)
        o = np.empty(head.shape[0], np.float32)
        for i in range(0, head.shape[0], 8192):
            o[i:i + 8192] = rp.bf16_rows(head[i:i + 8192]) @ h
        return o
    for row in (127, 64, 0):
        Lg, Lr = logits(y[row]), logits(yr[row])
        top, tr = np.argsort(-Lg)[:10], np.argsort(-Lr)[:10]
        print(f"row {row:3d} (pos {T0 + row}): logits rel-L2 {np.linalg.norm(Lg - Lr) / np.linalg.norm(Lr):.3e} top1 "
              f"{'==' if top[0] == tr[0] else '!='} top5 {len(set(top[:5]) & set(tr[:5]))}/5 "
              f"top10 {len(set(top) & set(tr))}/10")
    for l in sorted({0, L - 1}):
        K = np.load(cache / f"K{l}.npy", mmap_mode="r")
        V = np.load(cache / f"V{l}.npy", mmap_mode="r")
        for r in range(2):
            kn = np.fromfile(out / f"KN{l}_{r}", np.float32).reshape(128, 4, 128)     # [d, j, s]
            vn = np.fromfile(out / f"VN{l}_{r}", np.float32).reshape(128, 4, 128)     # [s, j, d]
            kr = np.asarray(K[4 * r:4 * r + 4, T0:T0 + 128])                           # [j, s, d]
            vr = np.asarray(V[4 * r:4 * r + 4, T0:T0 + 128])
            ek = np.linalg.norm(kn.transpose(1, 2, 0) - kr) / np.linalg.norm(kr)
            ev = np.linalg.norm(vn.transpose(1, 0, 2) - vr) / np.linalg.norm(vr)
            print(f"layer {l} rank {r}: new K rel-L2 {ek:.3e}, new V rel-L2 {ev:.3e}")


def dbg(plan: Path, out: Path, T0: int):
    """stage-local checks of a 1-layer debug run (T0 = 0): attention output from the
    device's own q/k/v; MLP down partial and y from the device's own h1 rows."""
    from hip_frontend import decode_e4m3, encode_e4m3
    import prefill_stream as ps
    c = cfg(T0)
    M, KT, NQ, NKV, RT, G = 128, c.KT, c.NQ, c.NKV, c.RT, c.G
    NTq = RT + c.VT
    _, shA = ps.attn_inputs(c)
    _, shM = ps.mlp_inputs(c)
    f64 = np.float64
    rel = lambda a, b: np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)
    for r in range(2):
        DA = np.fromfile(out / f"DA{r}", np.float32).reshape(128, -1).astype(f64)
        PT, o = DA[:, :NTq * M], DA[:, NTq * M:]
        e_o = []
        for h in range(NQ):
            j = h // G
            q = PT[:, h * M:(h + 1) * M]                       # [d, q]
            k = PT[:, (NQ + j) * M:(NQ + j + 1) * M]           # [d, s]
            v = PT[:, (RT + j) * M:(RT + j + 1) * M]           # [d, s]
            sc = k.T @ q                                       # [s, q]
            sc = np.where(np.arange(M)[:, None] <= np.arange(M)[None, :], sc, -np.inf)
            p = np.exp(sc - sc.max(0)); p /= p.sum(0)
            exp_o = v @ p                                      # [d, q]
            e_o.append(rel(o[:, h * M:(h + 1) * M], exp_o))
        print(f"rank {r} attention o vs numpy(device q,k,v): per head max {max(e_o):.3e} min {min(e_o):.3e}"
              f"  max|scores| {max(np.abs(PT[:, h * M:(h + 1) * M].T @ PT[:, (NQ + h // G) * M:(NQ + h // G + 1) * M]).max() for h in range(NQ)):.1f}")
    H1 = [np.fromfile(out / f"H10_{r}", np.float32).reshape(M, c.H).astype(f64) for r in range(2)]
    print(f"h1 rows identical on both ranks: {np.array_equal(H1[0], H1[1])}")
    for r in range(2):
        I_ = [np.fromfile(plan / f"M0_r{r}_{i}.bin", np.float32).reshape(s_) for i, s_ in enumerate(shM) if i > 0]
        I_ = [None] + I_
        vec = lambda t_: np.asarray(t_).T.reshape(-1)
        Wc = lambda i, K_: np.ascontiguousarray(I_[i]).view(np.uint8).reshape(K_, -1)
        h = H1[r]
        hn = h / np.sqrt((h ** 2).mean(1, keepdims=True) + rp.EPS) * vec(I_[8])

        def q8(A):
            s = np.maximum(np.abs(A.astype(np.float32)).max(1) / np.float32(232.0), np.float32(2.0 ** -126))
            return decode_e4m3(encode_e4m3((A / s[:, None]).astype(np.float32))).astype(f64), s.astype(f64)
        hq, hs = q8(hn)
        Wg, Wu, Wd = Wc(1, c.H), Wc(2, c.H), Wc(3, c.I)
        dn = np.zeros((M, c.H))
        for g0 in range(0, c.I, ps.GC):
            sl = slice(g0, min(c.I, g0 + ps.GC))
            g = (hq @ decode_e4m3(Wg[:, sl]).astype(f64)) * hs[:, None] * vec(I_[5])[sl]
            u = (hq @ decode_e4m3(Wu[:, sl]).astype(f64)) * hs[:, None] * vec(I_[6])[sl]
            a = (np.tanh(g * 0.5) + 1) * 0.5 * g * u
            aq, as_ = q8(a)
            dn += (aq @ decode_e4m3(Wd[sl]).astype(f64)) * as_[:, None]
        DM = np.fromfile(out / f"DM{r}", np.float32).reshape(128, -1).astype(f64)[:, :c.H]
        print(f"rank {r} MLP down partial (before wsd) vs numpy(device h1): rel {rel(DM, dn):.3e}")


def prepchain(plan: Path, cache: Path, L: int, NB: int):
    """inputs for NB chained 128-row blocks (block b at T0 = 128 b, cache = the earlier
    blocks' own device outputs): weight files per layer (as prep at T0 = 0), plus the
    block rows X{b} and rope tables CS{b}."""
    import prefill_stream as ps
    prep(plan, cache, L, 0)
    emb = rp.bf16_rows(rp.safetensor("model.embed_tokens.weight")[tokens()[:128 * NB]]).astype(np.float32)
    for b in range(NB):
        np.ascontiguousarray(emb[128 * b:128 * b + 128]).tofile(plan / f"X{b}.bin")
        ps.rope_cs(cfg(128 * b)).tofile(plan / f"CS{b}.bin")


def postchain(plan: Path, out: Path, cache: Path, L: int, NB: int):
    Hf = np.load(cache / f"H{L - 1}.npy", mmap_mode="r")
    for b in range(NB):
        Y = [np.fromfile(out / f"YB{b}_{r}", np.float32).reshape(128, rp.H) for r in range(2)]
        yr = np.asarray(Hf[128 * b:128 * b + 128])
        e = np.linalg.norm(Y[0] - yr, axis=1) / np.linalg.norm(yr, axis=1)
        line = f"block {b} (T0={128 * b}): ranks identical {np.array_equal(Y[0], Y[1])}, y rel-L2 mean {e.mean():.3e} max {e.max():.3e}"
        for l in sorted({0, L - 1}):
            K = np.load(cache / f"K{l}.npy", mmap_mode="r")
            V = np.load(cache / f"V{l}.npy", mmap_mode="r")
            kn = np.fromfile(out / f"KN{l}_{b}_0", np.float32).reshape(128, 4, 128).transpose(1, 2, 0)
            vn = np.fromfile(out / f"VN{l}_{b}_0", np.float32).reshape(128, 4, 128).transpose(1, 0, 2)
            kr = np.asarray(K[0:4, 128 * b:128 * b + 128])
            vr = np.asarray(V[0:4, 128 * b:128 * b + 128])
            line += f" | L{l} K {np.linalg.norm(kn - kr) / np.linalg.norm(kr):.2e} V {np.linalg.norm(vn - vr) / np.linalg.norm(vr):.2e}"
        print(line)
    np.save(cache / f"chain_{NB}.npy", np.stack([np.fromfile(out / f"YB{b}_0", np.float32) for b in range(NB)]))


# ------------------------------------------------------------------------------------------ kv8 (fp8 KV cache) prefill
KV_DIV = 224.0


def kv8_q(x):
    """x [..., D] -> (E4M3 codes u8, scale f32 [...]) per (token, head); the device's convention."""
    from hip_frontend import encode_e4m3
    x = np.asarray(x, np.float32)
    s = np.maximum(np.abs(x).max(-1) * np.float32(1.0 / KV_DIV), np.float32(2.0 ** -126)).astype(np.float32)
    return encode_e4m3((x * (np.float32(1.0) / s)[..., None]).astype(np.float32)).astype(np.uint8), s


def kv8_arrays(K, V, S, T0, MR=1, nkv=4, D=128):
    """K, V [nkv, P, D] (any P >= T0; positions < T0 are stored) -> the four cache tensors of prefill_stream
    (Cfg(kv8=True)) as float32 views: kc8 [MR*nkv*D, S/4], vc8 [MR*S, nkv*D/4], sk8 [MR*nkv, S], sv8 [MR*S, nkv]."""
    CHL = min(512, S)
    nb, ntl = S // CHL, CHL // 128
    K8 = np.zeros((nkv, D, S), np.uint8)
    V8 = np.zeros((S, nkv, D), np.uint8)
    SK = np.zeros((nkv, S), np.float32)
    SV = np.zeros((S, nkv), np.float32)
    if T0:
        kc, ks = kv8_q(np.asarray(K[:, :T0], np.float32))
        vc, vs = kv8_q(np.asarray(V[:, :T0], np.float32))
        K8[:, :, :T0] = kc.transpose(0, 2, 1)
        SK[:, :T0] = -ks
        V8[:T0] = vc.transpose(1, 0, 2)
        SV[:T0] = vs.T
    K8 = np.ascontiguousarray(K8.reshape(nkv, D, nb, CHL).transpose(2, 1, 0, 3))              # [nb][D][nkv][CHL]
    V8 = np.ascontiguousarray(V8.reshape(nb, ntl, 128, nkv, D).transpose(0, 2, 1, 3, 4))      # [nb][128][ntl][nkv][D]
    SVb = np.ascontiguousarray(SV.reshape(nb, ntl, 128, nkv).transpose(0, 2, 1, 3))           # [nb][128][ntl][nkv]
    b8 = lambda a, rows: np.frombuffer(np.tile(np.ascontiguousarray(a).reshape(-1), MR).tobytes(),
                                       np.float32).reshape(rows, -1)
    return (b8(K8, MR * nkv * D), b8(V8, MR * S), np.tile(SK, (MR, 1)).astype(np.float32),
            np.tile(SVb.reshape(S, nkv), (MR, 1)).astype(np.float32))


def kv8_read(kc, vc, sk, sv, S, T1, nkv=4, D=128):
    """inverse of kv8_arrays for row 0: dequantised K, V [nkv, T1, D] (positions < T1)."""
    from hip_frontend import decode_e4m3
    CHL = min(512, S)
    nb, ntl = S // CHL, CHL // 128
    K8 = np.frombuffer(np.ascontiguousarray(kc).tobytes(), np.uint8)[:nkv * D * S].reshape(nb, D, nkv, CHL)
    K8 = K8.transpose(2, 1, 0, 3).reshape(nkv, D, S)[:, :, :T1]                                # [nkv][D][T1]
    V8 = np.frombuffer(np.ascontiguousarray(vc).tobytes(), np.uint8)[:S * nkv * D].reshape(nb, 128, ntl, nkv, D)
    V8 = V8.transpose(0, 2, 1, 3, 4).reshape(S, nkv, D)[:T1]                                   # [T1][nkv][D]
    SKr = np.asarray(sk, np.float32).reshape(-1, S)[:nkv, :T1]
    SVr = np.asarray(sv, np.float32)[:S * nkv].reshape(nb, 128, ntl, nkv).transpose(0, 2, 1, 3).reshape(S, nkv)[:T1]
    Kd = decode_e4m3(K8).astype(np.float32).transpose(0, 2, 1) * (-SKr)[:, :, None]            # [nkv][T1][D]
    Vd = decode_e4m3(V8).astype(np.float32).transpose(1, 0, 2) * SVr.T[:, :, None]
    return Kd, Vd, K8, V8


def prep8(plan: Path, cache: Path, L: int, T0: int, S: int, MR: int = 1, share: bool = False, mlp: bool = True):
    """inputs of Cfg(kv8=True) layer graphs for one block at T0. Weights per layer as `prep` (share: layer 0's
    files for every layer = timing only); cs / mask / sel8 for the kv8 graph; cache = the f64 reference K/V
    (position p -> reference position p % 2176) quantised to the device layout."""
    import os
    import prefill_kv8 as k8m
    import prefill_stream as ps
    c = cfg(T0)
    c0 = ps.Cfg(H=rp.H, NQ=rp.NQ // rp.TP, NKV=rp.NKV // rp.TP, I=rp.I // rp.TP, T0=0, eps=rp.EPS, theta=rp.THETA)
    bi = BLOCKS.index(T0) if T0 in BLOCKS else 1
    x0 = np.load(cache / "in0.npy")[bi]
    cs = ps.rope_cs(c)
    pos = np.arange(T0) % T
    for l in range(L):
        t0 = time.time() if False else None
        if share and l:
            for r in range(rp.TP):
                for tag, nin in (("A", 10), ("M", 9)):
                    for i in range(nin):
                        if i == 0 and (tag == "M" or l > 0):
                            continue
                        src = plan / f"{tag}0_r{r}_{i}.bin"
                        if src.exists() and not (tag == "A" and i in (2, 6)):
                            os.symlink(src, plan / f"{tag}{l}_r{r}_{i}.bin")
                for i in (2, 6) + tuple(range(10, 15)):
                    src = plan / f"A0_r{r}_{i}.bin"
                    os.symlink(src, plan / f"A{l}_r{r}_{i}.bin")
            continue
        w = rp.load_prepared(l)
        _, g1, g2 = rp.layer_codes(l)
        K = np.load(cache / f"K{l}.npy", mmap_mode="r")
        V = np.load(cache / f"V{l}.npy", mmap_mode="r")
        for r in range(rp.TP):
            W = rank_w(w, r)
            hk = slice(r * rp.NKV // rp.TP, (r + 1) * rp.NKV // rp.TP)
            A = ps.assemble_attn(c0, x0, W, g1)
            A[2] = cs
            A[6] = k8m.causal_mask_q()
            A += [k8m.sel8_const(c.NKV)] + list(kv8_arrays(np.asarray(K[hk])[:, pos] if T0 else None,
                                                           np.asarray(V[hk])[:, pos] if T0 else None, S, T0, MR))
            Mi = ps.assemble_mlp(c, np.zeros((128, rp.H), np.float32), W, g2)
            for tag, ins in (("A", A), ("M", Mi if mlp else Mi[:1])):
                for i, a_ in enumerate(ins):
                    if i == 0 and (tag == "M" or l > 0):
                        continue
                    a_ = np.ascontiguousarray(a_)
                    a_.tofile(plan / f"{tag}{l}_r{r}_{i}.bin")
        print(f"prep8 layer {l}", flush=True)


def post8attn(plan: Path, out: Path, T0: int, S: int):
    """attention-only 1-layer check: device o (dbg) vs numpy from the device's own q and the cache it holds."""
    import prefill_stream as ps
    c = cfg(T0)
    M, NQ, NKV, RT, G = 128, c.NQ, c.NKV, c.RT, c.G
    NTq = RT + c.VT
    f64 = np.float64
    for r in range(2):
        DA = np.fromfile(out / f"DA{r}", np.float32).reshape(128, -1).astype(f64)
        PT, o = DA[:, :NTq * M], DA[:, NTq * M:]
        kc, vc = np.fromfile(out / f"KC0_{r}", np.uint8), np.fromfile(out / f"VC0_{r}", np.uint8)
        sk, sv = np.fromfile(out / f"SK0_{r}", np.float32), np.fromfile(out / f"SV0_{r}", np.float32)
        Kd, Vd, K8, V8 = kv8_read(kc, vc, sk, sv, S, T0 + 128)
        e_o, e_k, e_v = [], [], []
        # new keys vs the device's own f32 k / v
        for j in range(NKV):
            kf = PT[:, (NQ + j) * M:(NQ + j + 1) * M].T                    # [s, d]
            vf = PT[:, (RT + j) * M:(RT + j + 1) * M].T
            e_k.append(np.linalg.norm(Kd[j, T0:] - kf) / np.linalg.norm(kf))
            e_v.append(np.linalg.norm(Vd[j, T0:] - vf) / np.linalg.norm(vf))
        for h in range(NQ):
            j = h // G
            q = PT[:, h * M:(h + 1) * M]                                   # [d, q]
            sc = Kd[j].astype(f64) @ q                                      # [T1, q]
            kp = np.arange(T0 + 128)[:, None]
            qp = T0 + np.arange(M)[None, :]
            sc = np.where(kp <= qp, sc, -np.inf)
            p = np.exp(sc - sc.max(0))
            p /= p.sum(0)
            exp_o = Vd[j].astype(f64).T @ p                                 # [d, q]
            ob = o[:, h * M:(h + 1) * M]
            e_o.append(np.linalg.norm(ob - exp_o) / np.linalg.norm(exp_o))
            if r == 0 and T0:
                sc2 = np.where(kp <= qp, Kd[j].astype(f64) @ q, -np.inf)[T0:]
                p2 = np.exp(sc2 - sc2.max(0)); p2 /= p2.sum(0)
                cur_o = Vd[j][T0:].astype(f64).T @ p2
                e_cur = np.linalg.norm(ob - cur_o) / np.linalg.norm(cur_o)
                wc = np.exp(sc - sc.max(0))[:T0].sum(0) / np.exp(sc - sc.max(0)).sum(0)   # cache weight per query
                print(f"  h{h:2d} err {e_o[-1]:.3e} vs cur-only {e_cur:.3e}  cache weight mean {wc.mean():.3f}")
        print(f"T0={T0} rank {r}: attention o rel err per head max {max(e_o):.3e} mean {np.mean(e_o):.3e} min {min(e_o):.3e}"
              f" | new K vs f32 {max(e_k):.3e} V {max(e_v):.3e} | o finite {np.isfinite(o).all()}")


def prepchain8(plan: Path, cache: Path, L: int, NB: int, S: int):
    """chained blocks with the fp8 cache: weight / const / empty-cache files as prep8 at T0 = 0, plus X{b}, CS{b}."""
    import prefill_stream as ps
    prep8(plan, cache, L, 0, S, 1, False, True)
    emb = rp.bf16_rows(rp.safetensor("model.embed_tokens.weight")[tokens()[:128 * NB]]).astype(np.float32)
    for b in range(NB):
        np.ascontiguousarray(emb[128 * b:128 * b + 128]).tofile(plan / f"X{b}.bin")
        ps.rope_cs(cfg(128 * b)).tofile(plan / f"CS{b}.bin")


def postchain8(plan: Path, out: Path, cache: Path, L: int, NB: int, S: int, save: str = ""):
    Hf = np.load(cache / f"H{L - 1}.npy", mmap_mode="r")
    normf = rp.bf16_rows(rp.safetensor("model.norm.weight"))
    head = rp.safetensor("lm_head.weight")

    def logits(v):
        h = rp.rms(np.asarray(v, np.float64)[None], normf)[0].astype(np.float32)
        o = np.empty(head.shape[0], np.float32)
        for i in range(0, head.shape[0], 8192):
            o[i:i + 8192] = rp.bf16_rows(head[i:i + 8192]) @ h
        return o
    for b in range(NB):
        Y = [np.fromfile(out / f"YB{b}_{r}", np.float32).reshape(128, rp.H) for r in range(2)]
        yr = np.asarray(Hf[128 * b:128 * b + 128])
        e = np.linalg.norm(Y[0] - yr, axis=1) / np.linalg.norm(yr, axis=1)
        line = f"block {b} (T0={128 * b}): ranks identical {np.array_equal(Y[0], Y[1])}, y rel-L2 mean {e.mean():.3e} max {e.max():.3e}"
        if b in (0, NB - 1):
            for row in (127, 64):
                Lg, Lr = logits(Y[0][row]), logits(yr[row])
                t_, tr = np.argsort(-Lg)[:10], np.argsort(-Lr)[:10]
                line += (f"\n    row {row} (pos {128 * b + row}): logits rel-L2 {np.linalg.norm(Lg - Lr) / np.linalg.norm(Lr):.3e} "
                         f"top1 {'==' if t_[0] == tr[0] else '!='} top5 {len(set(t_[:5]) & set(tr[:5]))}/5 top10 {len(set(t_) & set(tr))}/10")
        print(line, flush=True)
    for l in sorted({0, L - 1}):
        K = np.load(cache / f"K{l}.npy", mmap_mode="r")
        V = np.load(cache / f"V{l}.npy", mmap_mode="r")
        for r in range(2):
            Kd, Vd, _, _ = kv8_read(np.fromfile(out / f"KC{l}_{r}", np.uint8), np.fromfile(out / f"VC{l}_{r}", np.uint8),
                                    np.fromfile(out / f"SK{l}_{r}", np.float32), np.fromfile(out / f"SV{l}_{r}", np.float32),
                                    S, 128 * NB)
            kr = np.asarray(K[4 * r:4 * r + 4, :128 * NB])
            vr = np.asarray(V[4 * r:4 * r + 4, :128 * NB])
            print(f"layer {l} rank {r}: cache K rel-L2 {np.linalg.norm(Kd - kr) / np.linalg.norm(kr):.3e} "
                  f"V {np.linalg.norm(Vd - vr) / np.linalg.norm(vr):.3e}")
    if save:
        import os
        os.makedirs(save, exist_ok=True)
        for l in range(L):
            for r in range(2):
                for nm in ("KC", "VC", "SK", "SV"):
                    os.replace(out / f"{nm}{l}_{r}", Path(save) / f"{nm}{l}_{r}")
        np.fromfile(out / f"YB{NB - 1}_0", np.float32).reshape(128, rp.H)[127].tofile(Path(save) / "y_prefill")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "ref":
        ref(Path(a[1]), int(a[2]))
    elif a[0] == "prep":
        prep(Path(a[1]), Path(a[2]), int(a[3]), int(a[4]))
    elif a[0] == "post":
        post(Path(a[1]), Path(a[2]), Path(a[3]), int(a[4]), int(a[5]))
    elif a[0] == "prepchain":
        prepchain(Path(a[1]), Path(a[2]), int(a[3]), int(a[4]))
    elif a[0] == "postchain":
        postchain(Path(a[1]), Path(a[2]), Path(a[3]), int(a[4]), int(a[5]))
    elif a[0] == "dbg":
        dbg(Path(a[1]), Path(a[2]), int(a[3]))
    elif a[0] == "prep8":
        prep8(Path(a[1]), Path(a[2]), int(a[3]), int(a[4]), int(a[5]), int(a[6]), a[7] == "1", a[8] == "1")
    elif a[0] == "prepchain8":
        prepchain8(Path(a[1]), Path(a[2]), int(a[3]), int(a[4]), int(a[5]))
    elif a[0] == "postchain8":
        postchain8(Path(a[1]), Path(a[2]), Path(a[3]), int(a[4]), int(a[5]), int(a[6]), a[7] if len(a) > 7 else "")
    elif a[0] == "post8attn":
        post8attn(Path(a[1]), Path(a[2]), int(a[3]), int(a[4]))

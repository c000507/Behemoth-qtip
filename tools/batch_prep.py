#!/usr/bin/env python3
"""Box-side inputs / checks for batched Devstral TP decode (tools/batch_tp.py).

  ref  CACHE NP L        f64 forward of NP prompts (128 real tokens each; prompt 0
                         = the real_tp.py prompt) through L layers; caches per
                         prompt: x0, per layer K/V (all heads, POS rows) and the
                         row after the layer. Skips what is cached.
  prep PLAN CACHE B L NP batch_stream inputs for B rows (row b = prompt b % NP),
                         every layer, both TP ranks -> PLAN/L{l}_r{r}_{i}.bin
  post PLAN OUT CACHE B L NP TAG
                         per-row y and logits vs its prompt's f64 reference;
                         rows with the same prompt compared bitwise; rows saved
                         to CACHE/runs/TAG.npy and compared with every earlier
                         run of the same L (batch invariance across B).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_prep as rp  # noqa: E402

POS = rp.POS
POS_H = int(__import__("os").environ.get("PF_POSH", 2047))          # handoff: the decode token's position (prefill covers 0..2046, S = 2048)


def tokens(p):
    rng = np.random.default_rng(2026 + p)
    return rng.integers(1000, 131072, POS + 1)


def ref(cache: Path, NP: int, L: int):
    import time
    cache.mkdir(parents=True, exist_ok=True)
    emb = rp.safetensor("model.embed_tokens.weight")
    Hs = {}
    for p in range(NP):
        d = cache / f"p{p}"
        d.mkdir(exist_ok=True)
        Hs[p] = rp.bf16_rows(emb[tokens(p)]).astype(np.float64)
        np.save(d / "x0.npy", Hs[p][POS].astype(np.float32))
    for l in range(L):
        need = [p for p in range(NP) if not (cache / f"p{p}" / f"y{l}.npy").exists()]
        if not need:
            for p in range(NP):
                Hs[p] = np.load(cache / f"p{p}" / f"H{l}.npy") if (cache / f"p{p}" / f"H{l}.npy").exists() else None
            continue
        t0 = time.time()
        Wfull, g1, g2 = rp.layer_codes(l)
        Wf = {k: rp.deq(cd, sc) for k, (cd, sc) in Wfull.items()}
        for p in range(NP):
            if Hs[p] is None:
                raise RuntimeError(f"prompt {p}: layer {l} input not cached")
            out, K, V = rp.forward_seq(Hs[p], Wf, g1, g2)
            d = cache / f"p{p}"
            np.save(d / f"K{l}.npy", K[:, :POS].astype(np.float32))
            np.save(d / f"V{l}.npy", V[:, :POS].astype(np.float32))
            np.save(d / f"y{l}.npy", out[POS])
            np.save(d / f"H{l}.npy", out)            # next layer's input (all tokens, f64)
            if l > 0 and (d / f"H{l - 1}.npy").exists():
                (d / f"H{l - 1}.npy").unlink()
            Hs[p] = out
        print(f"ref layer {l}: {time.time() - t0:.1f} s", flush=True)


def prep(plan: Path, cache: Path, B: int, L: int, NP: int, kv8=False, ctx=0, CH=512, hand=None):
    import json
    import time
    import batch_stream as bt
    TPn = rp.TP
    S_ = ctx or rp.S
    c = bt.Cfg(B, kv8=kv8, CH=CH, H=rp.H, NQ=rp.NQ // TPn, NKV=rp.NKV // TPn, S=S_, I=rp.I // TPn, POS=S_ - 1,
               eps=rp.EPS, theta=rp.THETA)
    SHR = (3, 4, 12, 20) if ctx and not hand else ()
    sizes = json.loads((plan / "sizes.json").read_text())
    FFl = rp.I // TPn
    x0 = np.stack([np.load(cache / f"p{b % NP}" / "x0.npy") for b in range(B)])
    if hand:      # prefill -> decode handoff: x = the embedding of prompt token POS, cache = the prefill's fp8 cache
        import prefill_prep as pp
        emb = rp.bf16_rows(rp.safetensor("model.embed_tokens.weight")[pp.tokens()[POS_H:POS_H + 1]]).astype(np.float32)
        x0 = np.repeat(emb, B, 0)
    for l in range(L):
        t0 = time.time()
        w = rp.load_prepared(l)
        _, g1, g2 = rp.layer_codes(l)
        f32v = lambda bb: bb.view(np.float32)
        if hand:
            Ks = Vs = [np.zeros((rp.NKV, 0, 128), np.float32)] * NP
        else:
            Ks = [np.load(cache / f"p{p}" / f"K{l}.npy") for p in range(NP)]
            Vs = [np.load(cache / f"p{p}" / f"V{l}.npy") for p in range(NP)]
        if ctx and not hand:      # tile the real 127-token cache to POS = ctx - 1 tokens
            Ks = [np.concatenate([k_] * (-(-c.POS // k_.shape[1])), 1)[:, :c.POS] for k_ in Ks]
            Vs = [np.concatenate([v_] * (-(-c.POS // v_.shape[1])), 1)[:, :c.POS] for v_ in Vs]
            if l > 0:        # the cache tensors are shared by all layers (written once, from layer 0)
                Ks, Vs = [k_[:, :0] for k_ in Ks], [v_[:, :0] for v_ in Vs]
        for r in range(TPn):
            Wr = {"q": (w[(r, 0)].reshape(rp.H, -1), f32v(w[(r, 1)])),
                  "k": (w[(r, 4)].reshape(rp.H, -1), f32v(w[(r, 5)])),
                  "v": (w[(r, 6)].reshape(rp.H, -1), f32v(w[(r, 7)])),
                  "o": (w[(r, 2)].reshape(-1, rp.H), f32v(w[(r, 3)])),
                  "g": (rp.untile(w[(r, 8)], rp.H, FFl), f32v(w[(r, 9)])),
                  "u": (rp.untile(w[(r, 10)], rp.H, FFl), f32v(w[(r, 11)])),
                  "d": (rp.untile(w[(r, 12)], FFl, rp.H), f32v(w[(r, 13)]))}
            hk = slice(r * rp.NKV // TPn, (r + 1) * rp.NKV // TPn)
            ins = bt.assemble(c, x0, [Ks[b % NP][hk] for b in range(B)], [Vs[b % NP][hk] for b in range(B)],
                              Wr, g1, g2)
            if hand:
                for i, nm_, dt_ in ((3, "KC", np.uint8), (4, "VC", np.uint8), (12, "SK", np.float32), (20, "SV", np.float32)):
                    a_ = np.fromfile(Path(hand) / f"{nm_}{l}_{r}", dt_)
                    ins[i] = np.tile(a_, B).view(np.float32).reshape(ins[i].shape)
            for i, a_ in enumerate(ins):
                if (i == 0 or i in SHR) and l > 0:
                    continue
                name = f"C_r{r}_{i}" if i in SHR else f"L{l}_r{r}_{i}"
                a_ = np.ascontiguousarray(a_)
                assert a_.nbytes == sizes[name], (name, a_.nbytes, sizes[name])
                a_.tofile(plan / f"{name}.bin")
        print(f"prep layer {l}: {time.time() - t0:.1f} s", flush=True)


def post(plan: Path, out: Path, cache: Path, B: int, L: int, NP: int, tag: str):
    normf = rp.bf16_rows(rp.safetensor("model.norm.weight"))
    head = rp.safetensor("lm_head.weight")

    def logits(y):
        h = rp.rms(np.asarray(y, np.float64)[None], normf)[0].astype(np.float32)
        o = np.empty(head.shape[0], np.float32)
        for i in range(0, head.shape[0], 8192):
            o[i:i + 8192] = rp.bf16_rows(head[i:i + 8192]) @ h
        return o
    Y = [np.fromfile(out / f"Y{r}", np.float32).reshape(B, rp.H) for r in range(2)]
    print(f"ranks bit-identical: {np.array_equal(Y[0], Y[1])}")
    Y = Y[0]
    refs = {p: np.load(cache / f"p{p}" / f"y{L - 1}.npy") for p in range(NP)}
    Lr = {p: logits(refs[p]) for p in range(NP)}
    for b in range(B):
        p = b % NP
        y, yr = Y[b], refs[p]
        if not np.isfinite(y).all():
            print(f"row {b:2d} (prompt {p}): non-finite")
            continue
        if b < NP or b == B - 1:
            Lg = logits(y)
            top, tr = np.argsort(-Lg)[:10], np.argsort(-Lr[p])[:10]
            print(f"row {b:2d} (prompt {p}): y rel-L2 {np.linalg.norm(y - yr) / np.linalg.norm(yr):.3e} | logits "
                  f"rel-L2 {np.linalg.norm(Lg - Lr[p]) / np.linalg.norm(Lr[p]):.3e} | top1 "
                  f"{'==' if top[0] == tr[0] else '!='} top5 {len(set(top[:5]) & set(tr[:5]))}/5 "
                  f"top10 {len(set(top) & set(tr))}/10 | ref gap top1-top2 {Lr[p][tr[0]] - Lr[p][tr[1]]:.3f}, "
                  f"ours {Lg[top[0]] - Lg[top[1]]:.3f}")
    same = [(b, b % NP) for b in range(NP, B)]
    if same:
        bad = [b for b, p in same if not np.array_equal(Y[b], Y[p])]
        print(f"within the batch: {len(same) - len(bad)}/{len(same)} rows bitwise equal to the row with the same "
              f"prompt" + (f"; differ: {bad[:8]}" if bad else ""))
    runs = cache / "runs"
    runs.mkdir(exist_ok=True)
    np.save(runs / f"{tag}.npy", Y)
    for f in sorted(runs.glob(f"*_L{L}_*.npy")):
        if f.stem == tag:
            continue
        Z = np.load(f)
        k = min(NP, Z.shape[0], B)
        eq = [bool(np.array_equal(Z[b], Y[b])) for b in range(k)]
        md = max(float(np.abs(Z[b] - Y[b]).max()) for b in range(k))
        print(f"vs run {f.stem}: rows 0..{k - 1} bitwise equal {eq}, max|d| {md:.3e}")


def posthand(out: Path, B: int, L: int, hand: Path, prefcache: Path):
    """decode rows after the prefill handoff vs the f64 forward of the 2176-token prompt (row POS_H) and vs the
    prefill's own output for that position."""
    import prefill_prep as pp
    normf = rp.bf16_rows(rp.safetensor("model.norm.weight"))
    head = rp.safetensor("lm_head.weight")

    def logits(y):
        h = rp.rms(np.asarray(y, np.float64)[None], normf)[0].astype(np.float32)
        o = np.empty(head.shape[0], np.float32)
        for i in range(0, head.shape[0], 8192):
            o[i:i + 8192] = rp.bf16_rows(head[i:i + 8192]) @ h
        return o
    Y = [np.fromfile(out / f"Y{r}", np.float32).reshape(B, rp.H) for r in range(2)]
    print(f"ranks bit-identical: {np.array_equal(Y[0], Y[1])}; rows identical: {np.array_equal(Y[0][0], Y[0][1])}")
    yr = np.asarray(np.load(prefcache / f"H{L - 1}.npy", mmap_mode="r")[POS_H])
    yp = np.fromfile(hand / "y_prefill", np.float32)
    Lr, Lp = logits(yr), logits(yp)
    tr = np.argsort(-Lr)[:10]
    for name, y in (("decode after prefill", Y[0][0]), ("prefill row (same position)", yp)):
        Lg = logits(y)
        top = np.argsort(-Lg)[:10]
        print(f"{name:28s}: y rel-L2 {np.linalg.norm(y - yr) / np.linalg.norm(yr):.3e} | logits rel-L2 "
              f"{np.linalg.norm(Lg - Lr) / np.linalg.norm(Lr):.3e} | top1 {'==' if top[0] == tr[0] else '!='} "
              f"top5 {len(set(top[:5]) & set(tr[:5]))}/5 top10 {len(set(top) & set(tr))}/10 | gap ref "
              f"{Lr[tr[0]] - Lr[tr[1]]:.3f} ours {Lg[top[0]] - Lg[top[1]]:.3f}")
    print(f"decode vs prefill rows: y rel-L2 {np.linalg.norm(Y[0][0] - yp) / np.linalg.norm(yp):.3e}, logits rel-L2 "
          f"{np.linalg.norm(logits(Y[0][0]) - Lp) / np.linalg.norm(Lp):.3e}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "ref":
        ref(Path(a[1]), int(a[2]), int(a[3]))
    elif a[0] == "prep":
        prep(Path(a[1]), Path(a[2]), int(a[3]), int(a[4]), int(a[5]), len(a) > 6 and a[6] == "1",
             int(a[7]) if len(a) > 7 else 0, int(a[8]) if len(a) > 8 else 512, a[9] if len(a) > 9 else None)
    elif a[0] == "posthand":
        posthand(Path(a[1]), int(a[2]), int(a[3]), Path(a[4]), Path(a[5]))
    elif a[0] == "post":
        post(Path(a[1]), Path(a[2]), Path(a[3]), int(a[4]), int(a[5]), int(a[6]), a[7])


def dbg(plan: Path, out: Path, B: int, kv8=False, S=None, POS_=None):
    """Stage-local check of a 1-layer debug run: every dumped stage vs numpy
    computed from the device's own previous stage (so a bug shows up at the
    first stage that is wrong). Prints per-stage max rel error over rows."""
    import batch_stream as bt
    from hip_frontend import decode_e4m3, encode_e4m3
    S = S or rp.S
    POS = POS_ if POS_ is not None else globals()["POS"]
    c = bt.Cfg(B, kv8=kv8, H=rp.H, NQ=rp.NQ // rp.TP, NKV=rp.NKV // rp.TP, S=S, I=rp.I // rp.TP, POS=POS,
               eps=rp.EPS, theta=rp.THETA)
    M, KT, FT, NQ, NKV, RT, G, D_ = B, c.KT, c.FT, c.NQ, c.NKV, c.RT, c.G, 128
    NTq = RT + c.VT
    sh = bt.in_shapes(c)
    regs = bt.dbg_regions(c)
    rows = lambda T_, NT: T_.reshape(128, NT, M).transpose(2, 1, 0).reshape(M, NT * 128)     # tiles -> [M, N]
    vec = lambda t_: np.asarray(t_).T.reshape(-1)                                         # [128, NT] -> [NT*128]
    st = {}
    ins = {}
    for r in range(2):
        d = np.fromfile(out / f"DBG{r}", np.float32).reshape(128, -1)
        o_ = 0
        st[r] = {}
        for name, nf in regs:
            st[r][name] = d[:, o_:o_ + nf].astype(np.float64)
            o_ += nf
        fn = lambda i: plan / (f"L0_r{r}_{i}.bin" if (plan / f"L0_r{r}_{i}.bin").exists() else f"C_r{r}_{i}.bin")
        ins[r] = [np.fromfile(fn(i), np.float32).reshape(s_) for i, s_ in enumerate(sh)]
    f64 = np.float64

    def qmm(A_rows, codes):
        s = np.maximum(np.abs(A_rows.astype(np.float32)).max(1) / np.float32(232.0), np.float32(2.0 ** -126))
        q = decode_e4m3(encode_e4m3((A_rows / s[:, None]).astype(np.float32))).astype(f64)
        return (q @ decode_e4m3(codes).astype(f64)) * s[:, None].astype(f64)

    def rmsr(A_rows, g):
        return A_rows / np.sqrt((A_rows ** 2).mean(1, keepdims=True) + rp.EPS) * g

    def cmp(name, dev_rows, exp_rows, r):
        bad = ~np.isfinite(dev_rows).all(1)
        e = [np.linalg.norm(dev_rows[m] - exp_rows[m]) / max(np.linalg.norm(exp_rows[m]), 1e-30) for m in range(M)]
        print(f"rank {r} {name:3s}: rel err per row " + " ".join(f"{v:.1e}" for v in e)
              + (f"  NON-FINITE rows {list(np.nonzero(bad)[0])}" if bad.any() else ""))

    for r in range(2):
        I_, S_ = ins[r], st[r]
        x = I_[0].astype(f64)
        cmp("xT", rows(S_["xT"], KT), x, r)
        xn = rmsr(rows(S_["xT"], KT), vec(I_[18]))
        cmp("xn", rows(S_["xn"], KT), xn, r)
        W = lambda i, K_: np.ascontiguousarray(I_[i]).view(np.uint8).reshape(K_, -1)
        P_ = qmm(rows(S_["xn"], KT), W(1, c.H)) * vec(I_[13])
        cmp("PT", rows(S_["PT"], NTq), P_, r)
        PT = S_["PT"]
        CS = I_[2]
        rq = np.zeros((128, RT * M))
        for t in range(RT):
            blk_ = PT[:, t * M:(t + 1) * M]
            rq[:, t * M:(t + 1) * M] = blk_ * CS[:, t * M:(t + 1) * M] + \
                (I_[11].astype(f64).T @ blk_) * CS[:, c.TP + t * M:c.TP + (t + 1) * M]
        cmp("rq", rows(S_["rq"], RT), rows(rq, RT), r)
        RQ = S_["rq"]
        if kv8:
            u8 = lambda a_: np.ascontiguousarray(a_).view(np.uint8)
            SK = -I_[12].reshape(M, NKV, c.S).astype(f64)        # stored negated
            CHL = min(c.CH, c.S)
            nb_, ntl = c.S // CHL, CHL // 128
            K8 = u8(I_[3]).reshape(M, nb_, D_, NKV, CHL).transpose(0, 3, 2, 1, 4).reshape(M, NKV, D_, c.S)
            V8 = u8(I_[4]).reshape(M, nb_, 128, ntl, NKV, D_).transpose(0, 1, 3, 2, 4, 5).reshape(M, c.S, NKV, D_)
            SV = I_[20].reshape(M, nb_, 128, ntl, NKV).transpose(0, 1, 3, 2, 4).reshape(M, c.S, NKV).astype(f64)
            KC = decode_e4m3(K8).astype(f64).transpose(0, 1, 3, 2) * SK[..., None]
            VC = decode_e4m3(V8).astype(f64) * SV[..., None]
            VC = VC.transpose(0, 2, 1, 3)
            dq8 = lambda v_: (lambda cs: decode_e4m3(cs[0]).astype(f64) * cs[1].astype(f64)[..., None])(
                bt.kv8_quant(v_.astype(np.float32)))
        else:
            KC = I_[3].reshape(M, NKV, c.S, D_).astype(f64)
            VC = I_[4].reshape(M, NKV, c.S, D_).astype(f64)
        o = np.zeros((128, NQ * M))
        for b in range(M):
            for h in range(NQ):
                j = h // G
                q = RQ[:, h * M + b]
                K = KC[b, j].copy(); K[POS] = RQ[:, (NQ + j) * M + b]
                V = VC[b, j].copy(); V[POS] = PT[:, (RT + j) * M + b]
                if kv8:
                    K[POS], V[POS] = dq8(K[POS]), dq8(V[POS])
                sc = K[:POS + 1] @ q
                p = np.exp(sc - sc.max()); p /= p.sum()
                o[:, h * M + b] = p @ V[:POS + 1]
        cmp("o", rows(S_["o"], NQ), rows(o, NQ), r)
        Po = qmm(rows(S_["o"], NQ), W(5, NQ * D_)) * vec(I_[14])
        cmp("Po", rows(S_["Po"], KT), Po, r)
    h1 = rows(st[0]["xT"], KT) + rows(st[0]["Po"], KT) + rows(st[1]["Po"], KT)
    for r in range(2):
        I_, S_ = ins[r], st[r]
        W = lambda i, K_: np.ascontiguousarray(I_[i]).view(np.uint8).reshape(K_, -1)
        cmp("h1", rows(S_["h1"], KT), h1, r)
        hn = rmsr(rows(S_["h1"], KT), vec(I_[19]))
        cmp("hn", rows(S_["hn"], KT), hn, r)
        print(f"rank {r} qs0..3 rows: " + " | ".join(" ".join(f"{v:.3e}" for v in S_[f"qs{i}"][:M, 0]) for i in range(4)))
        print(f"rank {r} bcs row0: {S_['bcs'][0, :M]}  max|hn| per row: {np.abs(rows(S_['hn'], KT)).max(1)}")
        hn = rows(S_["hn"], KT)
        g = qmm(hn, W(6, c.H)) * vec(I_[15])
        u = qmm(hn, W(7, c.H)) * vec(I_[16])
        cmp("g", rows(S_["g"], FT), g, r)
        cmp("u", rows(S_["u"], FT), u, r)
        gd, ud = rows(S_["g"], FT), rows(S_["u"], FT)
        a = (np.tanh(gd * 0.5) + 1) * 0.5 * gd * ud
        cmp("a", rows(S_["th"], FT), a, r)
        dn = qmm(rows(S_["th"], FT), W(8, c.I)) * vec(I_[17])
        st[r]["dn_exp"] = dn
        cmp("dn", rows(S_["dn"], KT), dn, r)
    y = rows(st[0]["h1"], KT) + rows(st[0]["dn"], KT) + rows(st[1]["dn"], KT)
    for r in range(2):
        cmp("y", rows(st[r]["y"], KT), y, r)


if __name__ == "__main__" and sys.argv[1] == "dbg":
    a_ = sys.argv
    dbg(Path(a_[2]), Path(a_[3]), int(a_[4]), len(a_) > 5 and a_[5] == "1", int(a_[6]) if len(a_) > 6 else None,
        int(a_[7]) if len(a_) > 7 else None)

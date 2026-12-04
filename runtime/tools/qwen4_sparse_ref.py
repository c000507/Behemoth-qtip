#!/usr/bin/env python3
"""Reference data for the Qwen4 QSA sparse-attention kernels (runtime/tests/qwen4_sparse_tests.cpp).

Semantics are those of qwen4_ref.py (Qwen4Ref.indexer_select / attention, docs/QWEN4_MODEL_MATH.md section 8), evaluated for a
subset of "check rows" so that long contexts (100k+) stay cheap:
  indexer q = rope(bf16(RMSNorm(q_raw; 1 + q_ln)));  group key = rope_at_first_pos(bf16(RMSNorm(mean_4(k_raw); 1 + k_ln)))
  score[t][g] = sum_h relu(q[t][h] . K[g]) / sqrt(128), visible g < (t + 1) // 4, top-512, tail (t + 1) // 4 * 4 .. t always attended.
  attention over the selected tokens (fp32, bf16 q, fp8 e4m3 K / V dequantised with the per-(row, head) scale), o * sigmoid(gate).
Modes:  random  : random qk / q / k / v (any T, e.g. 8k .. 200k)
        real    : real checkpoint weights + the hidden stream dump of a long text (ref_long0.pt): layer input -> hyper-connection
                  read -> q/k/v/gate projections of QSA layer --layer, T = len(ids)
Output dir: meta.json, qk.bf16 [T][640], qln.bf16, kln.bf16, k8/v8 u8 [T][nkv][256], ks/vs f32 [T][nkv], q.bf16 / gate.bf16 [R][nq][256],
ref_qidx.bf16 [R][4][128], ref_kg.f32 [G][128], ref_scores.f32 [R][G] (-inf above the visible range), ref_sel.i32 [R][512] (-1 padded),
ref_out.f32 [R][nq * 256], rows.i32 [R] (positions of the check rows).
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4_ref as Q  # noqa: E402

FP8 = torch.float8_e4m3fn
BUDGET = 512
RATIO = 4


def bf(x):
    return x.bfloat16().float()


def wbf(path, t):
    t.contiguous().bfloat16().view(torch.int16).numpy().tofile(path)


def quant_rows(x):  # x [T, nkv, hd] float -> (bytes, scale f32 [T, nkv], dequantised)
    am = x.abs().amax(-1, keepdim=True)
    sc = (am / 448.0).clamp_min(1e-30)
    q = (x / sc).clamp(-448, 448).to(FP8)
    return q.view(torch.uint8), sc[..., 0].contiguous(), q.float() * sc


def indexer_q(qraw, q_ln, pos, theta, eps):  # qraw [R, 4, 128]
    q = bf(Q.rms1p(qraw, q_ln, eps))
    cos, sin = Q.rope_cos_sin(pos, 64, theta)
    return bf(Q.apply_rope(q, cos, sin))


def indexer_keys(kraw, k_ln, theta, eps):  # kraw [T, 128] -> compressed [G, 128]
    T = kraw.shape[0]
    G = T // RATIO
    kg = kraw[: G * RATIO].reshape(G, RATIO, -1)
    m = (((kg[:, 0] + kg[:, 1]) + kg[:, 2]) + kg[:, 3]) * 0.25
    y = bf(Q.rms1p(m, k_ln, eps))
    cos, sin = Q.rope_cos_sin(torch.arange(G) * RATIO, 64, theta)
    return bf(Q.apply_rope(y[:, None, :], cos, sin)[:, 0, :])


def ref_select(scores_row, V):  # scores_row [G] float; top-512 of the first V, ties -> lower index; returns sorted ascending indices
    if V <= BUDGET:
        return np.arange(V)
    s = scores_row[:V].numpy()
    order = np.lexsort((np.arange(V), -s))[:BUDGET]
    return np.sort(order)


def check_rows_default(T, n):
    edge = [p for p in (0, 1, 2, 3, 4, 100, 2046, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055, 2056, 2057) if p < T]
    rng = np.random.RandomState(7)
    body = list(rng.randint(2058, T, size=max(0, n - len(edge) - 8))) if T > 2058 else []
    last = list(range(max(0, T - 8), T))
    return sorted(set(int(p) for p in edge + body + last))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["random", "real"], default="random")
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--nq", type=int, default=16)
    ap.add_argument("--nkv", type=int, default=2)
    ap.add_argument("--rows", type=int, default=96, help="number of check rows")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default="/mnt/nvme/models/Qwen4-35B-A3B-FP8")
    ap.add_argument("--dump", default="/mnt/nvme/q4/ref_long0.pt")
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--structured", action="store_true", help="random mode: smooth correlated keys (more realistic score distribution, near ties)")
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    g = torch.Generator().manual_seed(a.seed)
    nq, nkv, hd = a.nq, a.nkv, 256
    theta, eps = 1e7, 1e-6
    if a.mode == "real":
        m = Q.Qwen4Ref(a.model, round_bf16=True)
        d = torch.load(a.dump)
        T = d["ids"].shape[0]
        i = a.layer
        res = d[f"L{i - 1}.res_out"]
        m._pre = f"{Q.PFX}layers.{i}."
        x, _ = m.hc_mix(res, "attn_hyper_connection.")
        L = lambda n: m.L(i, "self_attn." + n)
        qk = bf(x @ L("indexer.index_qk_proj.weight").T)
        q_ln, k_ln = bf(L("indexer.q_layernorm.weight")), bf(L("indexer.k_layernorm.weight"))
        qg = bf(x @ L("q_proj.weight").T).reshape(T, nq, 2 * hd)
        qa, gate = qg[..., :hd], qg[..., hd:]
        k = bf(x @ L("k_proj.weight").T).reshape(T, nkv, hd)
        v = bf(x @ L("v_proj.weight").T).reshape(T, nkv, hd)
        qa = bf(Q.rms1p(qa, L("q_norm.weight"), eps))
        k = bf(Q.rms1p(k, L("k_norm.weight"), eps))
        cos, sin = Q.rope_cos_sin(torch.arange(T), 64, theta)
        qa, k = bf(Q.apply_rope(qa, cos, sin)), bf(Q.apply_rope(k, cos, sin))
    else:
        T = a.T
        if a.structured:  # AR(1)-correlated rows: neighbouring groups similar, realistic-ish score structure
            def ar(n, dim, rho, sc):
                e = torch.randn(n, dim, generator=g) * sc
                out = torch.empty(n, dim)
                out[0] = e[0]
                for s in range(1, n, 4096):  # block recurrence (cheap approximation of AR(1))
                    out[s:s + 4096] = e[s:s + 4096]
                base = torch.randn(max(1, n // 64) + 1, dim, generator=g) * sc
                return bf(out * math.sqrt(1 - rho * rho) + rho * base[torch.arange(n) // 64])
            qk = torch.cat([ar(T, 512, 0.5, 2.0), ar(T, 128, 0.7, 3.0)], 1)
        else:
            qk = bf(torch.randn(T, 640, generator=g) * 2.0)
        q_ln, k_ln = bf(torch.randn(128, generator=g) * 0.2), bf(torch.randn(128, generator=g) * 0.2)
        qa = bf(torch.randn(T, nq, hd, generator=g) * 1.5) if T <= 16384 else None
        gate = bf(torch.randn(T, nq, hd, generator=g)) if T <= 16384 else None
        k = bf(torch.randn(T, nkv, hd, generator=g) * 1.5)
        v = bf(torch.randn(T, nkv, hd, generator=g))
    print(f"mode {a.mode} T {T}")
    rows = check_rows_default(T, a.rows)
    R_ = len(rows)
    pos = torch.tensor(rows)
    if qa is None:  # big random: draw q / gate for the check rows only
        qa = torch.zeros(T, 1, 1)
        qrows = bf(torch.randn(R_, nq, hd, generator=g) * 1.5)
        grows = bf(torch.randn(R_, nq, hd, generator=g))
    else:
        qrows, grows = qa[pos], gate[pos]
    # fp8 KV
    kb, ks, kd = quant_rows(k)
    vb, vs, vd = quant_rows(v)
    # indexer
    kg = indexer_keys(qk[:, 512:], k_ln, theta, eps)
    G = kg.shape[0]
    qidx = indexer_q(qk[pos, :512].reshape(R_, 4, 128), q_ln, pos, theta, eps)
    sc = torch.einsum("rhd,gd->rhg", qidx, kg).relu().sum(1) / math.sqrt(128)
    Vv = (pos + 1) // RATIO
    gi = torch.arange(G)[None, :]
    sc = sc.masked_fill(gi >= Vv[:, None], float("-inf"))
    sel = -np.ones((R_, BUDGET), dtype=np.int32)
    out = torch.zeros(R_, nq * hd)
    rep = nq // nkv
    margin = []
    for r in range(R_):
        p = int(pos[r])
        V = int(Vv[r])
        gsel = ref_select(sc[r], V)
        if V > BUDGET:
            sel[r, :] = gsel
            ss = np.sort(sc[r, :V].numpy())[::-1]
            margin.append(float(ss[BUDGET - 1] - ss[BUDGET]))
        toks = np.concatenate([(gsel[:, None] * RATIO + np.arange(RATIO)[None, :]).reshape(-1), np.arange(V * RATIO, p + 1)]).astype(np.int64)
        kk = kd[toks].repeat_interleave(rep, 1)  # [L, nq, hd]
        vv = vd[toks].repeat_interleave(rep, 1)
        s = torch.einsum("hd,lhd->hl", qrows[r].float(), kk) / 16.0
        pr = torch.softmax(s, -1)
        o = torch.einsum("hl,lhd->hd", pr, vv)
        out[r] = (o * torch.sigmoid(grows[r].float())).reshape(-1)
    d_ = a.out
    wbf(f"{d_}/qk.bf16", qk)
    wbf(f"{d_}/qln.bf16", q_ln)
    wbf(f"{d_}/kln.bf16", k_ln)
    kb.numpy().tofile(f"{d_}/k8.u8")
    vb.numpy().tofile(f"{d_}/v8.u8")
    ks.numpy().astype(np.float32).tofile(f"{d_}/ks.f32")
    vs.numpy().astype(np.float32).tofile(f"{d_}/vs.f32")
    wbf(f"{d_}/q.bf16", qrows)
    wbf(f"{d_}/gate.bf16", grows)
    wbf(f"{d_}/ref_qidx.bf16", qidx)
    kg.numpy().astype(np.float32).tofile(f"{d_}/ref_kg.f32")
    sc.numpy().astype(np.float32).tofile(f"{d_}/ref_scores.f32")
    sel.tofile(f"{d_}/ref_sel.i32")
    out.numpy().astype(np.float32).tofile(f"{d_}/ref_out.f32")
    np.array(rows, dtype=np.int32).tofile(f"{d_}/rows.i32")
    json.dump({"T": T, "G": G, "R": R_, "nq": nq, "nkv": nkv, "hd": hd, "theta": theta, "eps": eps, "mode": a.mode,
               "min_margin": min(margin) if margin else None}, open(f"{d_}/meta.json", "w"))
    print(f"wrote {d_}: T {T} G {G} rows {R_}  min kth-margin {min(margin) if margin else None}")


if __name__ == "__main__":
    main()

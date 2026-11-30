#!/usr/bin/env python3
"""GPTQ for the NVFP4 sidecar (CPU, torch fp32; no GPU math).

For every quantisable linear of the chosen layers: H = sum x x^T of the bf16 inputs the runtime feeds the linear (captured by
qwen_nvfp4_sweep --hess), Cholesky of the damped inverse, column-by-column error compensation on the native NVFP4 grid:
e2m1 values, e4m3 block scale per 16 columns along K (fit with an MSE search on the CURRENT, error-compensated weights when
the 16-column group is reached), fp32 tensor scale fixed from the original tensor (+5 % margin). No act-order (K order is the
runtime's activation order). Output: the same tensors as qwen_nvfp4_quant.py sidecar, one file per layer, into --dst (a
sidecar dir that the caller pre-populates with hard links of the RTN layers; files written here are unlinked first).

usage: qwen_nvfp4_gptq.py --src FP8DIR --hess DIR --dst DIR --layers a-b [--percdamp 0.01] [--keep-h]
"""
import argparse, json, os, sys, time
import torch
from safetensors.torch import save_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen_nvfp4_quant as Q

SLOT = {"q": 0, "k": 0, "v": 0, "qkv": 0, "z": 0, "o": 1, "out": 1, "gate": 2, "up": 2, "down": 3}


def fit_scale(blk, gs, nb=2):
    """blk [M,16] -> best e4m3 block scale per row ([M,1], fp32) by squared error of RTN onto the e2m1 grid"""
    bmax = blk.abs().amax(-1, keepdim=True)
    s6 = Q.e4m3(bmax / (6.0 * gs))
    code = s6.clamp(min=0).to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int32)
    best, best_e = s6, None
    for d in range(-nb, nb + 1):
        c = s6 if d == 0 else (code + d).clamp(0, 126).to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
        e, _ = Q.block_err(blk, c, gs)
        if best_e is None:
            best_e, best = e, c
        else:
            m = e < best_e
            best_e = torch.where(m, e, best_e)
            best = torch.where(m.unsqueeze(-1), c, best)
    return best


def quant_col(w, s, gs):
    """w [M], s [M,1] block scale -> (dequantised value [M], code 0..15 uint8)"""
    sc = (s * gs).squeeze(-1)
    safe = torch.where(sc > 0, sc, torch.ones_like(sc))
    x = w / safe
    idx = Q.rtn_idx(x.abs().clamp(max=6.0))
    neg = (x < 0) & (idx > 0)
    q = Q.LEVELS[idx] * torch.where(neg, -1.0, 1.0) * sc
    code = idx.to(torch.uint8) | (neg.to(torch.uint8) * 8)
    z = sc <= 0
    return torch.where(z, torch.zeros_like(q), q), torch.where(z, torch.zeros_like(code), code)


def gptq_nvfp4(W, H, percdamp=0.01, bs=128, margin=1.05, amax=None):
    M, K = W.shape
    amax = W.abs().max().item() if amax is None else amax
    gs = amax * margin / 2688.0
    W = W.clone()
    H = H.clone()
    diag = torch.diagonal(H)
    dead = diag <= 0
    H[dead, dead] = 1.0
    W[:, dead] = 0
    damp = percdamp * torch.mean(torch.diagonal(H)).item()
    H.diagonal().add_(damp)
    for tries in range(6):
        try:
            L = torch.linalg.cholesky(H)
            break
        except Exception:
            H.diagonal().add_(damp * 10 ** tries)
    Hinv = torch.cholesky_inverse(L)
    del L
    U = torch.linalg.cholesky(Hinv, upper=True)
    del Hinv, H
    Qd = torch.zeros_like(W)
    codes = torch.zeros(M, K, dtype=torch.uint8)
    scales = torch.zeros(M, K // 16)
    for i1 in range(0, K, bs):
        i2 = min(i1 + bs, K)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        s = None
        for i in range(i2 - i1):
            if i % 16 == 0:
                s = fit_scale(W1[:, i:i + 16], gs)
                scales[:, (i1 + i) // 16] = s.squeeze(-1)
            w = W1[:, i]
            d = U1[i, i]
            q, c = quant_col(w, s, gs)
            Qd[:, i1 + i] = q
            codes[:, i1 + i] = c
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) * U1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        if i2 < K:
            W[:, i2:] -= Err1 @ U[i1:i2, i2:]
    c2 = codes.reshape(M, K // 2, 2)
    packed = (c2[..., 0] | (c2[..., 1] << 4)).contiguous()
    scale_u8 = scales.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    return packed, scale_u8, gs, Qd


def h_loss(W, Qd, H, rows=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(W.shape[0], generator=g)[:rows]
    E = (W[idx] - Qd[idx])
    return ((E @ H) * E).sum().item() / rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--hess", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--percdamp", type=float, default=0.01)
    ap.add_argument("--keep-h", action="store_true")
    a = ap.parse_args()
    ck = Q.Ckpt(a.src)
    cfg = json.load(open(os.path.join(a.src, "config.json")))["text_config"]
    full = [t == "full_attention" for t in cfg["layer_types"]]
    l0, l1 = (int(x) for x in a.layers.split("-"))
    os.makedirs(a.dst, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("GPTQ_THREADS", "28")))
    for L in range(l0, l1 + 1):
        t0 = time.time()
        Hs = {}
        out, stats = {}, {}
        for l, base in Q.linear_bases(len(full), full):
            if l != L:
                continue
            kind = base.split(".")[-1]
            kind = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o", "in_proj_qkv": "qkv", "in_proj_z": "z",
                    "out_proj": "out", "gate_proj": "gate", "up_proj": "up", "down_proj": "down"}[kind]
            sl = SLOT[kind]
            def load_h(fn):
                with open(fn, "rb") as f:
                    K, ntok = torch.frombuffer(bytearray(f.read(16)), dtype=torch.int64).tolist()
                    H = torch.frombuffer(bytearray(f.read()), dtype=torch.float32).reshape(K, K)
                return H / max(ntok, 1), ntok, fn
            if sl not in Hs:
                # slots 0 / 2: one full Hessian (rank 0); slots 1 / 3: one per TP rank (block-diagonal over the K shards)
                fns = [os.path.join(a.hess, f"h_L{L}_{sl}_r{r}.bin") for r in ((0,) if sl in (0, 2) else (0, 1))]
                Hs[sl] = [load_h(fn) for fn in fns]
            hl = Hs[sl]
            W = Q.load_dequant(ck, base)
            ntok = hl[0][1]
            Ksh = sum(h[0].shape[0] for h in hl)
            assert W.shape[1] == Ksh, (base, W.shape, Ksh)
            gs = None
            packs, scs, qds = [], [], []
            Wfull = W
            amax = W.abs().max().item()
            col = 0
            for h in hl:
                Kr = h[0].shape[0]
                p_, s_, g_, q_ = gptq_nvfp4(W[:, col:col + Kr], h[0], a.percdamp, amax=amax)
                packs.append(p_); scs.append(s_); qds.append(q_); gs = g_
                col += Kr
            packed = torch.cat(packs, 1); sc = torch.cat(scs, 1); Qd = torch.cat(qds, 1)
            _, _, _, Qr = Q.nvfp4_quantize(W, "mse")
            lg = sum(h_loss(W[:, c0:c0 + h[0].shape[0]], Qd[:, c0:c0 + h[0].shape[0]], h[0]) for h, c0 in zip(hl, [0] + [x[0].shape[0] for x in hl][:-1]))
            lr = sum(h_loss(W[:, c0:c0 + h[0].shape[0]], Qr[:, c0:c0 + h[0].shape[0]], h[0]) for h, c0 in zip(hl, [0] + [x[0].shape[0] for x in hl][:-1]))
            stats[base] = dict(m=W.shape[0], n=W.shape[1], gptq_hloss=lg, rtn_hloss=lr, ratio=lg / max(lr, 1e-30),
                               rel_mse=((W - Qd) ** 2).sum().item() / (W ** 2).sum().item(), tokens=ntok)
            out[base + ".weight_packed"] = packed
            out[base + ".weight_scale"] = sc.view(torch.float8_e4m3fn)
            out[base + ".weight_global_scale"] = torch.tensor(gs, dtype=torch.float32)
            print(f"  {base.split('layers.')[1]:36s} H-loss gptq/rtn {lg / max(lr, 1e-30):.3f}  relMSE {stats[base]['rel_mse']:.4f}", flush=True)
        fp = os.path.join(a.dst, f"nvfp4-layer-{L}.safetensors")
        if os.path.lexists(fp):
            os.remove(fp)  # unlink first: the pre-populated file may be a hard link of the RTN sidecar
        save_file(out, fp)
        json.dump(stats, open(os.path.join(a.dst, f"gptq_stats_{L}.json"), "w"))
        if not a.keep_h:
            for sl, lst in Hs.items():
                for _, _, fn in lst:
                    os.remove(fn)  # only the Hessian files this script read
        print(f"layer {L} done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""bf16-checkpoint reference for the loop evaluation (host side, CPU torch, layer-streamed; runs on a big-RAM host, e.g. .229).

Weights: the Devstral-Small-2507 bf16 safetensors (HF layout, e.g. unsloth/Devstral-Small-2507). Compute is fp32 everywhere
(activations, attention probabilities, KV): this is the highest-fidelity forward of the CHECKPOINT; an HF bf16 forward adds its
own bf16 activation rounding on top, which is noise, not signal. Two weight variants run in the same pass (weights loaded once
per layer, two independent activation streams):
  bf16 : the checkpoint weights as they are
  fp8  : the weights re-quantised exactly like the engine's prepared shards (verified on the box against
         /home/ubuntu/work/b18/prepared layer 0: per output channel scale = bf16(max|w| / 224), codes = E4M3FN(bf16(w / scale)),
         99.98 % of the codes equal, the rest ties), dequantised back to fp32.
  fp8+aqx / aqo / aqh / aqt : one activation site only (xn, attention output, hn, silu(g)*u)
  fp8+aqg : all four sites with a scale per 128 columns (finer scales)
  fp8+aq, fp8+aq+kv, fp8+aq+kv+pb : emulation of the direct path's by-design approximations on top of the fp8 weights, switched
         on cumulatively: aq = per-token fp8 quantisation of the GEMM inputs (xn, hn full row; attention output and the MLP
         product per TP rank half; scale max|a| / 232, E4M3FN round-nearest-even), kv = K / V quantised per (token, kv head)
         with scale max|x| / 224 and q rounded to bf16, pb = attention probabilities rounded to bf16 before PV (unnormalised
         exp, normalised afterwards in f32). If the device error equals the full emulation, it is all by design.
  => (bf16 vs fp8) = the weight-quantisation floor; (fp8 vs device) = what our kernels add on top (fp8 activations, fp8 KV, ...).

usage: loop_ref16.py MODELDIR JOB.json OUTDIR [--L 40] [--threads 32] [--variants bf16,fp8]
  JOB.json: {"prompts": {name: [ids]}, "conts": {name: {label: [63 ids]}}}
  for every (prompt, label) the sequence prompt + cont[:63] is run with teacher forcing and the FINAL-NORMED hidden states of the
  64 positions n-1 .. n+62 (the ones that predict cont[0..63]... i.e. position j predicts the token after prompt + cont[:j])
  are saved to OUTDIR/<variant>/<name>__<label>.npy ([64, 5120] f32). Logits = hidden @ lm_head^T (loop_eval_ana.py).
"""
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

H, NQ, NKV, D, EPS, THETA = 5120, 32, 8, 128, 1e-5, 1e9
G = NQ // NKV


class Ckpt:
    def __init__(self, d):
        self.d = Path(d)
        self.idx = json.loads((self.d / "model.safetensors.index.json").read_text())["weight_map"]
        self.hdr = {}
        self.mm = {}

    def _open(self, shard):
        if shard not in self.hdr:
            p = self.d / shard
            while True:                                   # a shard still being downloaded: wait until it is complete
                try:
                    with open(p, "rb") as f:
                        n = struct.unpack("<Q", f.read(8))[0]
                        hd = json.loads(f.read(n))
                    need = 8 + n + max(v["data_offsets"][1] for k, v in hd.items() if k != "__metadata__")
                    if p.stat().st_size >= need:
                        break
                except (OSError, struct.error, json.JSONDecodeError):
                    pass
                time.sleep(20)
            self.hdr[shard] = (hd, 8 + n)
            self.mm[shard] = np.memmap(p, dtype=np.uint8, mode="r")
        return self.hdr[shard]

    def get(self, name):
        shard = self.idx[name]
        hdr, base = self._open(shard)
        e = hdr[name]
        a, b = e["data_offsets"]
        assert e["dtype"] == "BF16", e["dtype"]
        u = np.frombuffer(self.mm[shard][base + a:base + b], dtype=np.int16).reshape(e["shape"])
        return torch.from_numpy(u.copy()).view(torch.bfloat16).to(torch.float32)


def rms(x, g):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS) * g


def rope_tab(pos):
    inv = 1.0 / (THETA ** (torch.arange(0, D, 2, dtype=torch.float64) / D))
    ang = torch.as_tensor(pos, dtype=torch.float64)[:, None] * inv[None, :]
    c, s = torch.cos(ang).float(), torch.sin(ang).float()
    return torch.cat([c, c], -1), torch.cat([s, s], -1)


def rot(x, cs):                                      # x [T, heads, D] (HF rotate_half convention)
    c, s = cs
    x1, x2 = x[..., :D // 2], x[..., D // 2:]
    return x * c[:, None, :] + torch.cat([-x2, x1], -1) * s[:, None, :]


def bf(t):
    return t.to(torch.bfloat16).to(torch.float32)


def aqf(x, cols=None, div=232.0):
    """per-row fp8 quantise + dequantise; cols = number of columns per TP rank slice (scale per slice)."""
    sh = x.shape
    if cols:
        x = x.reshape(sh[0], -1, cols)
    s = torch.clamp(x.abs().amax(-1, keepdim=True) / div, min=2.0 ** -126)
    q = bf(x / s).to(torch.float8_e4m3fn).to(torch.float32) * s
    return q.reshape(sh)


def kvq(x):                                         # x [T, heads, D]: scale per (token, head)
    s = torch.clamp(x.abs().amax(-1, keepdim=True) / 224.0, min=2.0 ** -126)
    return (x / s).to(torch.float8_e4m3fn).to(torch.float32) * s


def quant8(w):                                      # w [out, in] fp32 -> fp8-quantised, dequantised fp32
    bf = lambda t: t.to(torch.bfloat16).to(torch.float32)
    s = bf(w.abs().amax(1) / 224.0)
    q = bf(w / s[:, None]).to(torch.float8_e4m3fn).to(torch.float32)
    return q * s[:, None]


def attend(q, k, v, qpos0, pb=False):
    """q [Tq, NQ, D], k / v [Tk, NKV, D] (keys at positions 0..Tk-1), queries at qpos0..; causal; fp32."""
    Tq, Tk = q.shape[0], k.shape[0]
    kk = k.repeat_interleave(G, 1).permute(1, 0, 2)
    vv = v.repeat_interleave(G, 1).permute(1, 0, 2)
    m = torch.arange(Tk)[None, :] <= (qpos0 + torch.arange(Tq))[:, None]
    if not pb:
        o = F.scaled_dot_product_attention(q.permute(1, 0, 2), kk, vv, attn_mask=m)
        return o.permute(1, 0, 2).reshape(Tq, NQ * D)
    qq = q.permute(1, 0, 2)
    out = torch.empty(NQ, Tq, D)
    for h0 in range(0, NQ, 8):                       # chunks of heads (memory)
        sc = (qq[h0:h0 + 8] @ kk[h0:h0 + 8].transpose(1, 2)) * (D ** -0.5)
        sc = sc.masked_fill(~m[None], float("-inf"))
        e = torch.exp(sc - sc.amax(-1, keepdim=True))
        l = e.sum(-1, keepdim=True)
        out[h0:h0 + 8] = (bf(e) @ vv[h0:h0 + 8]) / l
    return out.permute(1, 0, 2).reshape(Tq, NQ * D)


def layer(W, Hp, Hcs, fl=()):
    aq, kv, pb = "aq" in fl, "kv" in fl, "pb" in fl
    # single-site activation quantisation (attribution): aqx = xn (qkv input), aqo = attention output (o-proj input),
    # aqh = hn (gate / up input), aqt = silu(g) * u (down-proj input); "aq" = all four
    qg = "aqg" in fl                       # aqg: all four sites with a scale per 128 columns instead of per row (what finer scales would buy)
    qx, qo, qh, qt = (aq or qg or "aqx" in fl), (aq or qg or "aqo" in fl), (aq or qg or "aqh" in fl), (aq or qg or "aqt" in fl)
    gs_ = 128 if qg else None

    def qkv(x, pos):
        xn = rms(x, W["g1"])
        if qx:
            xn = aqf(xn, gs_)
        cs = rope_tab(pos)
        q, k, v = (rot((xn @ W["q"].T).view(-1, NQ, D), cs), rot((xn @ W["k"].T).view(-1, NKV, D), cs),
                   (xn @ W["v"].T).view(-1, NKV, D))
        if kv:
            q, k, v = bf(q), kvq(k), kvq(v)
        return q, k, v

    def fin(x, a):
        if qo:
            a = aqf(a, gs_ or NQ * D // 2)
        h1 = x + a @ W["o"].T
        hn = rms(h1, W["g2"])
        if qh:
            hn = aqf(hn, gs_)
        th = F.silu(hn @ W["g"].T) * (hn @ W["u"].T)
        if qt:
            th = aqf(th, gs_ or th.shape[1] // 2)
        return h1 + th @ W["d"].T

    n = Hp.shape[0]
    q, k, v = qkv(Hp, torch.arange(n))
    outp = fin(Hp, attend(q, k, v, 0, pb))
    outc = []
    for Hc in Hcs:
        m = Hc.shape[0]
        qc, kc, vc = qkv(Hc, n + torch.arange(m))
        outc.append(fin(Hc, attend(qc, torch.cat([k, kc]), torch.cat([v, vc]), n, pb)))
    return outp, outc


def main():
    a = [x for x in sys.argv[1:] if x != "--no-norm"]
    L, thr, variants, save_layers = 40, 32, ["bf16", "fp8"], 0
    for opt in ("--L", "--threads", "--variants", "--save-layers"):
        if opt in a:
            i = a.index(opt)
            val = a[i + 1]
            del a[i:i + 2]
            if opt == "--L":
                L = int(val)
            elif opt == "--threads":
                thr = int(val)
            elif opt == "--save-layers":
                save_layers = int(val)
            else:
                variants = val.split(",")
    torch.set_num_threads(thr)
    ck = Ckpt(a[0])
    job = json.loads(Path(a[1]).read_text())
    out = Path(a[2])
    emb = ck.get("model.embed_tokens.weight")
    st = {}
    for v in variants:
        (out / v).mkdir(parents=True, exist_ok=True)
        for nm, ids in job["prompts"].items():
            labs = list(job["conts"][nm])
            st[(v, nm)] = (emb[torch.as_tensor(ids)], {lb: emb[torch.as_tensor(job["conts"][nm][lb])] for lb in labs})
    del emb
    t00 = time.time()
    for l in range(L):
        t0 = time.time()
        P = f"model.layers.{l}."
        raw = {k: ck.get(P + n_) for k, n_ in (("q", "self_attn.q_proj.weight"), ("k", "self_attn.k_proj.weight"),
                                                ("v", "self_attn.v_proj.weight"), ("o", "self_attn.o_proj.weight"),
                                                ("g", "mlp.gate_proj.weight"), ("u", "mlp.up_proj.weight"),
                                                ("d", "mlp.down_proj.weight"))}
        g1, g2 = ck.get(P + "input_layernorm.weight"), ck.get(P + "post_attention_layernorm.weight")
        for v in variants:
            W = {k: (quant8(t) if v.startswith("fp8") else t) for k, t in raw.items()}
            W["g1"], W["g2"] = g1, g2
            with torch.no_grad():
                for nm in job["prompts"]:
                    Hp, hc = st[(v, nm)]
                    labs = list(hc)
                    op, oc = layer(W, Hp, [hc[lb] for lb in labs], v.split("+")[1:])
                    st[(v, nm)] = (op, dict(zip(labs, oc)))
            del W
        del raw
        if save_layers and (l + 1) % save_layers == 0:          # raw residual stream at the end of every `save_layers`-th layer
            for (v, nm), (Hp, hc) in st.items():
                for lb, Hcx in hc.items():
                    np.save(out / v / f"{nm}__{lb}__L{l}.npy", torch.cat([Hp[-1:], Hcx]).numpy())
        print(f"layer {l}: {time.time() - t0:.1f} s (total {time.time() - t00:.0f} s)", flush=True)
    normf = torch.ones(H) if "--no-norm" in sys.argv else ck.get("model.norm.weight")       # --no-norm: smoke tests before the last shard is there
    for (v, nm), (Hp, hc) in st.items():
        for lb, Hcx in hc.items():
            rows = torch.cat([Hp[-1:], Hcx])                  # 64 rows: after prompt + cont[:j], j = 0..63
            np.save(out / v / f"{nm}__{lb}.npy", rms(rows, normf).numpy())
    print(f"done {time.time() - t00:.0f} s", flush=True)


if __name__ == "__main__":
    main()

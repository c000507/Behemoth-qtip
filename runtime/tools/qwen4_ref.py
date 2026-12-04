#!/usr/bin/env python3
"""Qwen4-35B-A3B (qwen4_moe) CPU reference.

An independent, readable re-implementation of the math in docs/QWEN4_MODEL_MATH.md (derived from transformers
`models/qwen4_moe`, vLLM `models/qwen4_exp`, SGLang `qwen4_exp`, llama.cpp `qwen4exp`).  It is NOT the HF module
graph: it reads the checkpoint directly (FP8 128x128 block experts and the FP8 n-gram table are dequantised on the fly,
everything else is bf16), runs the whole sequence layer by layer in fp32 and can dump per-layer activations and
logits.  Used as the gold reference for the Behemoth runtime (KLD / top-1) and cross-checked against the HF modules in
qwen4_ref_check.py.

  python qwen4_ref.py --model DIR --ids prompt.i32 --out ref.pt [--mtp] [--layers N]
  python qwen4_ref.py --model DIR --text "The capital of France is" --out ref.pt

All math is float32 with bf16-rounded weights (as stored).  --round-bf16 additionally rounds linear / norm / residual
outputs to bf16 like a bf16 execution would (differences to the exact path are the quantisation noise floor).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

FP8 = torch.float8_e4m3fn
PFX = "model.language_model."


# ----------------------------------------------------------------------------------------------- checkpoint access
class Ckpt:
    """Lazy reader over (sharded) safetensors with FP8 block dequantisation."""

    def __init__(self, path):
        self.path = path
        ix = os.path.join(path, "model.safetensors.index.json")
        self.files = {}
        if os.path.exists(ix):
            self.map = json.load(open(ix))["weight_map"]
        else:
            fn = "model.safetensors"
            with safe_open(os.path.join(path, fn), "pt") as f:
                self.map = {k: fn for k in f.keys()}

    def _f(self, fn):
        if fn not in self.files:
            self.files[fn] = safe_open(os.path.join(self.path, fn), "pt")
        return self.files[fn]

    def has(self, n):
        return n in self.map

    def raw(self, n):
        return self._f(self.map[n]).get_tensor(n)

    def shape(self, n):
        return list(self._f(self.map[n]).get_slice(n).get_shape())

    def get(self, n):
        """float32 tensor; FP8 tensors are multiplied by their per-block `<name>_scale_inv`."""
        t = self.raw(n)
        if t.dtype == FP8:
            s = self.raw(n + "_scale_inv").float()
            r, c = t.shape
            sc = s.repeat_interleave(128, 0)[:r].repeat_interleave(128, 1)[:, :c]
            return t.float() * sc
        return t.float()


class NgramTable:
    """The hashed n-gram embedding table (rows of ple_embed_dim / n_heads floats), FP8 shards + one global scale."""

    def __init__(self, ck, prefix):
        self.ck = ck
        self.base = prefix + "ple.ple_embedding.ngram_embedding."
        self.scale = None
        if ck.has(self.base + "weight_scale"):
            self.scale = float(ck.raw(self.base + "weight_scale").float().reshape(-1)[0])
        self.single = ck.has(self.base + "weight")
        if not self.single:
            self.shards = sorted(int(k.split("shard_")[1].split(".")[0]) for k in ck.map if k.startswith(self.base + "shard_"))
            self.rows_per_shard = ck.shape(self.base + "shard_0.weight")[0]

    def rows(self, idx):
        """idx: int64 tensor [N] of global row ids -> float32 [N, D]"""
        flat = idx.reshape(-1)
        if self.single:
            out = self.ck.raw(self.base + "weight")[flat].float()
        else:
            out = None
            u, inv = torch.unique(flat, return_inverse=True)
            vals = None
            for s in torch.unique(u // self.rows_per_shard).tolist():
                sel = (u // self.rows_per_shard) == s
                sl = self.ck._f(self.ck.map[self.base + "shard_%d.weight" % s]).get_slice(self.base + "shard_%d.weight" % s)
                local = (u[sel] - s * self.rows_per_shard).tolist()
                rows = torch.cat([sl[r:r + 1] for r in local], 0).float()
                if vals is None:
                    vals = torch.zeros(u.shape[0], rows.shape[1])
                vals[sel] = rows
            out = vals[inv]
        if self.scale is not None:
            out = out * self.scale
        return out.reshape(*idx.shape, -1)


# ------------------------------------------------------------------------------------------------------- primitives
def rms1p(x, w, eps, group=None):
    """Qwen4 RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w), optionally per group of `group` features."""
    xf = x.float()
    if group is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group)
    o = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group is not None:
        o = o.flatten(-2)
    return o * (1.0 + w.float())


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def silu(x):
    return F.silu(x)


def rope_cos_sin(pos, rot_dim, theta):
    inv = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
    fr = pos.float()[:, None] * inv[None, :]
    return torch.cat([fr.cos(), fr.cos()], -1), torch.cat([fr.sin(), fr.sin()], -1)  # [T, rot_dim]


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], -1)


def apply_rope(x, cos, sin):
    """x [T, nh, D]; rotates the first cos.shape[-1] dims (NeoX style), passes the rest through."""
    rd = cos.shape[-1]
    c, s = cos[:, None, :], sin[:, None, :]
    xr, xp = x[..., :rd], x[..., rd:]
    return torch.cat([xr * c + rotate_half(xr) * s, xp], -1)


def causal_dwconv(x, w, dil=1):
    """x [T, C]; w [C, K] (k=0 oldest tap); out[t] = sum_k w[:,k] * x[t - (K-1-k)*dil] (zero history)."""
    T, C = x.shape
    K = w.shape[1]
    out = torch.zeros_like(x)
    for k in range(K):
        sh = (K - 1 - k) * dil
        if sh >= T:
            continue
        out[sh:] += x[: T - sh] * w[:, k][None, :]
    return out


# ------------------------------------------------------------------------------------------------------------ model
class Qwen4Ref:
    def __init__(self, path, round_bf16=False, max_layers=None):
        self.path = path
        cfgj = json.load(open(os.path.join(path, "config.json")))
        c = cfgj.get("text_config", cfgj)
        self.c = c
        self.ck = Ckpt(path)
        self.H = c["hidden_size"]
        self.NL = c["num_hidden_layers"] if max_layers is None else max_layers
        self.hc = c["hc_count"]
        self.eps = c["rms_norm_eps"]
        self.layer_types = c["layer_types"]
        rp = c.get("rope_parameters", {})
        self.rope_theta = rp.get("rope_theta", c.get("rope_theta", 10000000))
        self.rot_dim = int(c["head_dim"] * rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 0.25)))
        self.eos = c["eos_token_id"][0] if isinstance(c["eos_token_id"], list) else c["eos_token_id"]
        self.gate_act = c.get("output_gate_type") or c.get("hidden_act", "silu")
        self.ple_layers = [i - 1 for i in c.get("ple_layer_ids", [])]  # 0-based layer index of each PLE
        if os.environ.get("QWEN4_NO_PLE"):  # engine bring-up: compare before the n-gram injection exists
            self.ple_layers = []
        self.R = (lambda x: x.bfloat16().float()) if round_bf16 else (lambda x: x)
        self.cap = {}
        self.embed_w = None

    # -- weights
    def W(self, n):
        return self.ck.get(n)

    def L(self, i, n):
        return self.ck.get(f"{PFX}layers.{i}.{n}")

    # -- hyper connections
    def hc_mix(self, res, p, with_inject=True):
        """res [T, hc*H] -> (mixed [T,H], inject [T,hc] or None).  p = prefix of the GatedResidual module."""
        T = res.shape[0]
        H, hc = self.H, self.hc
        xn = self.R(rms1p(res, self.pw(p + "hc_norm.weight"), self.eps, H))  # [T, hc*H]
        lo = silu(self.R(xn @ self.pw(p + "input_mix_weight_down.weight").T) / hc)
        gate = torch.sigmoid(self.R(lo @ self.pw(p + "input_mix_weight_up.weight").T))  # [T, hc*H]
        mixed = (gate.reshape(T, hc, H) * xn.reshape(T, hc, H)).mean(1)
        inject = None
        if with_inject:
            inject = 2 * torch.sigmoid(self.R(xn @ self.pw(p + "block_inject_weight.weight").T) / hc)
        return self.R(mixed), inject

    def pw(self, n):  # weight by suffix under the active module prefix self._pre (set by the caller)
        return self.ck.get(self._pre + n)

    def hc_combine(self, res, block_out, inject):
        T = res.shape[0]
        return self.R(res + (block_out[:, None, :] * inject[:, :, None]).reshape(T, -1))

    # -- token mixers
    def deltanet(self, x, i):
        c = self.c
        nk, nv, dk, dv = c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"], c["linear_value_head_dim"]
        T = x.shape[0]
        qkv = self.R(x @ self.L(i, "linear_attn.in_proj_qkv.weight").T)
        z = self.R(x @ self.L(i, "linear_attn.in_proj_z.weight").T).reshape(T, nv, dv)
        b = self.R(x @ self.L(i, "linear_attn.in_proj_b.weight").T)
        a = self.R(x @ self.L(i, "linear_attn.in_proj_a.weight").T)
        cw = self.L(i, "linear_attn.conv1d.weight")[:, 0, :]  # [C, K]
        qkv = self.R(silu(causal_dwconv(qkv, cw)))
        q, k, v = qkv.split([nk * dk, nk * dk, nv * dv], -1)
        q, k, v = q.reshape(T, nk, dk), k.reshape(T, nk, dk), v.reshape(T, nv, dv)
        rep = nv // nk
        q, k = q.repeat_interleave(rep, 1), k.repeat_interleave(rep, 1)
        beta = torch.sigmoid(b)
        g = -self.L(i, "linear_attn.A_log").exp() * F.softplus(a + self.L(i, "linear_attn.dt_bias"))  # [T, nv]
        q, k = l2norm(q) * dk ** -0.5, l2norm(k)
        S = torch.zeros(nv, dk, dv)
        out = torch.zeros(T, nv, dv)
        for t in range(T):
            S = S * g[t].exp()[:, None, None]
            kv = (S * k[t][:, :, None]).sum(1)
            d = (v[t] - kv) * beta[t][:, None]
            S = S + k[t][:, :, None] * d[:, None, :]
            out[t] = (S * q[t][:, :, None]).sum(1)
        nw = self.L(i, "linear_attn.norm.weight")
        o = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + self.eps) * nw
        act = torch.sigmoid if self.gate_act == "sigmoid" else silu
        o = self.R(o * act(z))
        return self.R(o.reshape(T, -1) @ self.L(i, "linear_attn.out_proj.weight").T)

    def indexer_select(self, x, i, cos, sin, pre="self_attn."):
        """Returns the boolean token mask [T, T] (query, key) of QSA and the group scores (for dumps)."""
        c = self.c
        nh, hd, ratio = c["indexer_n_heads"], c["indexer_head_dim"], c["indexer_compress_ratio"]
        budget = c["indexer_budget"]
        T = x.shape[0]
        qk = self.R(x @ self.L(i, pre + "indexer.index_qk_proj.weight").T)
        q, k = qk[:, : nh * hd].reshape(T, nh, hd), qk[:, nh * hd:]  # k: [T, hd] (1 kv head)
        q = self.R(rms1p(q, self.L(i, pre + "indexer.q_layernorm.weight"), self.eps))
        q = apply_rope(q, cos, sin)
        G = T // ratio  # complete groups
        mask = torch.zeros(T, T, dtype=torch.bool)
        scores = None
        if G > 0:
            kg = k[: G * ratio].reshape(G, ratio, hd).mean(1)  # raw mean, then norm, then rope at the group's first token
            kg = rms1p(kg, self.L(i, pre + "indexer.k_layernorm.weight"), self.eps)
            kg = apply_rope(kg[:, None, :], cos[::ratio][:G], sin[::ratio][:G])[:, 0, :]
            scores = torch.einsum("thd,gd->thg", q, kg).relu().sum(1) / math.sqrt(hd)  # [T, G]
            complete = (torch.arange(T) + 1) // ratio  # groups visible to query t
            invalid = torch.arange(G)[None, :] >= complete[:, None]
            scores = scores.masked_fill(invalid, float("-inf"))
            kb = min(budget // ratio, G)
            tv, ti = scores.topk(kb, dim=-1)
            gm = torch.zeros(T, G, dtype=torch.bool)
            gm.scatter_(1, ti, tv != float("-inf"))
            mask[:, : G * ratio] = gm.repeat_interleave(ratio, 1)
        # tail: the incomplete group [ (t+1)//ratio*ratio , t ] is always visible
        qpos = torch.arange(T)
        tail0 = (qpos + 1) // ratio * ratio
        kpos = torch.arange(T)
        mask |= (kpos[None, :] >= tail0[:, None]) & (kpos[None, :] <= qpos[:, None])
        return mask, scores

    def attention(self, x, i, cos, sin, pre="self_attn."):
        c = self.c
        nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        T = x.shape[0]
        qg = self.R(x @ self.L(i, pre + "q_proj.weight").T).reshape(T, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(T, nh * hd)
        k = self.R(x @ self.L(i, pre + "k_proj.weight").T).reshape(T, nkv, hd)
        v = self.R(x @ self.L(i, pre + "v_proj.weight").T).reshape(T, nkv, hd)
        q = self.R(rms1p(q, self.L(i, pre + "q_norm.weight"), self.eps))
        k = self.R(rms1p(k, self.L(i, pre + "k_norm.weight"), self.eps))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        mask, scores = self.indexer_select(x, i, cos, sin, pre)
        rep = nh // nkv
        kk, vv = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)  # [T, nh, hd]
        s = torch.einsum("qhd,khd->hqk", q, kk) * hd ** -0.5
        s = s.masked_fill(~mask[None], float("-inf"))
        p = torch.softmax(s, -1)
        o = torch.einsum("hqk,khd->qhd", p, vv).reshape(T, nh * hd)
        o = self.R(o * torch.sigmoid(gate))
        self.cap_last_mask = mask
        return self.R(o @ self.L(i, pre + "o_proj.weight").T)

    # -- MoE
    def moe(self, x, i, pre="mlp."):
        c = self.c
        E, K = c["num_experts"], c["num_experts_per_tok"]
        T = x.shape[0]
        logits = x @ self.L(i, pre + "gate.weight").T
        probs = torch.softmax(logits.float(), -1)
        tv, ti = probs.topk(K, -1)
        if c.get("norm_topk_prob", True):
            tv = tv / tv.sum(-1, keepdim=True)
        out = torch.zeros(T, self.H)
        for e in torch.unique(ti).tolist():
            rows, slot = torch.where(ti == e)
            xe = x[rows]
            base = f"{pre}experts.{e}."
            g = self.R(xe @ self.L(i, base + "gate_proj.weight").T)
            u = self.R(xe @ self.L(i, base + "up_proj.weight").T)
            y = self.R((silu(g) * u) @ self.L(i, base + "down_proj.weight").T)
            out.index_add_(0, rows, y * tv[rows, slot][:, None])
        sg = self.R(x @ self.L(i, pre + "shared_expert.gate_proj.weight").T)
        su = self.R(x @ self.L(i, pre + "shared_expert.up_proj.weight").T)
        sh = self.R((silu(sg) * su) @ self.L(i, pre + "shared_expert.down_proj.weight").T)
        sh = sh * torch.sigmoid(x @ self.L(i, pre + "shared_expert_gate.weight").T)
        return self.R(out + sh), logits, ti, tv

    # -- PLE (n-gram embedding injected before the layer's attention hyper-connection)
    def ngram_ids(self, ids, i):
        c = self.c
        ng, hpn = c["ngram_size"], c["heads_per_ngram"]
        nheads = (ng - 1) * hpn
        base = f"{PFX}layers.{i}.ple.ple_embedding."
        mult = self.ck.raw(base + "layer_multipliers").long()
        vs = self.ck.raw(base + "ngram_heads_vocab_sizes").long()
        off = self.ck.raw(base + "ngram_heads_offsets").long()
        T = ids.shape[0]
        eos = self.eos
        hist = torch.cat([torch.full((ng - 1,), eos, dtype=torch.long), ids.long()])  # eos-prefilled context
        n = hist.shape[0]
        pos = torch.arange(n)
        eos_pos = torch.where(hist == eos, pos, torch.full_like(pos, -1))
        prev_eos_incl = torch.cummax(eos_pos, 0).values
        prev_eos = torch.cat([torch.full((1,), -1), prev_eos_incl[:-1]])  # strictly before p
        seg_start = prev_eos + 1
        in_seg = pos - seg_start
        shifted = []
        for s in range(ng):
            src = pos - s
            g = hist[src.clamp_min(0)]
            valid = (in_seg >= s) & (src >= 0)
            shifted.append(torch.where(valid, g, torch.full_like(g, eos)) if s > 0 else hist)
        blocks = []
        for g in range(2, ng + 1):
            mixed = shifted[0] * mult[0]
            for j in range(1, g):
                mixed = torch.bitwise_xor(mixed, shifted[j] * mult[j])
            a, b = (g - 2) * hpn, (g - 1) * hpn
            blocks.append(torch.remainder(mixed[:, None], vs[None, a:b]) + off[None, a:b])
        return torch.cat(blocks, -1)[-T:]  # [T, nheads]

    def ple(self, res, ids, i):
        c = self.c
        H, hc = self.H, self.hc
        T = res.shape[0]
        ng = c["ngram_size"]
        if not hasattr(self, "_ngt"):
            self._ngt = NgramTable(self.ck, f"{PFX}layers.{i}.")
        gid = self.ngram_ids(ids, i)
        emb = self._ngt.rows(gid).reshape(T, -1)  # [T, 16*128] heads outer
        key = self.R(emb @ self.L(i, "ple.key_proj.weight").T)
        val = self.R(emb @ self.L(i, "ple.value_proj.weight").T)
        kn = rms1p(key, self.L(i, "ple.norm_key.weight"), self.eps, H).reshape(T, hc, H)
        qn = rms1p(res, self.L(i, "ple.norm_query.weight"), self.eps, H).reshape(T, hc, H)
        gate = (kn * qn).sum(-1, keepdim=True) / math.sqrt(H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = torch.sigmoid(gate) * val[:, None, :]  # [T, hc, H]
        gvn = rms1p(gv.flatten(-2), self.L(i, "ple.norm_conv.weight"), self.eps, H)
        cw = self.L(i, "ple.conv1d.weight")[:, 0, :]
        conv = silu(causal_dwconv(gvn, cw, dil=ng))
        return self.R(gv.flatten(-2) + conv)

    # -- one decoder layer on hc-wide residual
    def layer(self, res, ids, i, cos, sin, capture):
        if i in self.ple_layers:
            res = self.R(res + self.ple(res, ids, i))
            capture[f"L{i}.after_ple"] = res
        self._pre = f"{PFX}layers.{i}."
        mixed, inj = self.hc_mix(res, "attn_hyper_connection.")
        if self.layer_types[i] == "linear_attention":
            out = self.deltanet(mixed, i)
        else:
            out = self.attention(mixed, i, cos, sin)
            capture[f"L{i}.qsa_mask_frac"] = self.cap_last_mask.float().sum(-1) / (torch.arange(res.shape[0]) + 1)
        capture[f"L{i}.mixer_out"] = out
        res = self.hc_combine(res, out, inj)
        capture[f"L{i}.res_mid"] = res
        self._pre = f"{PFX}layers.{i}."
        mixed2, inj2 = self.hc_mix(res, "mlp_hyper_connection.")
        y, rl, ti, tv = self.moe(mixed2, i)
        capture[f"L{i}.router_idx"], capture[f"L{i}.router_w"] = ti, tv
        res = self.hc_combine(res, y, inj2)
        capture[f"L{i}.res_out"] = res
        return res

    def _mixer(self, res, prefix):
        T = res.shape[0]
        H, hc = self.H, self.hc
        xn = self.R(rms1p(res, self.ck.get(prefix + "hc_norm.weight"), self.eps, H))
        lo = silu(self.R(xn @ self.ck.get(prefix + "input_mix_weight_down.weight").T) / hc)
        gate = torch.sigmoid(self.R(lo @ self.ck.get(prefix + "input_mix_weight_up.weight").T))
        return self.R((gate.reshape(T, hc, H) * xn.reshape(T, hc, H)).mean(1)), None

    def embed(self, ids):
        if self.embed_w is None:
            self.embed_w = self.W(PFX + "embed_tokens.weight")
        return self.embed_w[ids]

    def forward(self, ids, want_logits=0, mtp=False, verbose=True):
        """ids: LongTensor [T].  Returns capture dict (see keys) and logits for the last `want_logits` positions."""
        T = ids.shape[0]
        cap = {}
        cos, sin = rope_cos_sin(torch.arange(T), self.rot_dim, self.rope_theta)
        e = self.embed(ids)
        cap["embed"] = e
        res = e.repeat(1, self.hc)  # [T, hc*H]: hc identical copies
        t0 = time.time()
        for i in range(self.NL):
            res = self.layer(res, ids, i, cos, sin, cap)
            if verbose:
                print(f"layer {i:2d} {self.layer_types[i][:6]} done  {time.time()-t0:7.1f}s  |res|rms {res.pow(2).mean().sqrt():.3f}", flush=True)
        cap["res_final"] = res
        if self.NL == self.c["num_hidden_layers"]:
            final, _ = self._mixer(res, PFX + "hyper_connection_mixer.")
            cap["final_hidden"] = final
            lm = self.W("lm_head.weight")
            n = T if want_logits <= 0 else min(want_logits, T)
            cap["logits"] = final[T - n:] @ lm.T
            cap["logits_pos0"] = T - n
            if mtp:
                self.mtp_forward(res, ids, cap, lm)
        return cap

    # -- MTP head (one hybrid layer): draft for position p+2 from (trunk hidden at p, token p+1)
    def mtp_forward(self, res_final, ids, cap, lm):
        T = ids.shape[0]
        H, hc = self.H, self.hc
        p = "mtp."
        e = rms1p(self.embed(ids[1:]), self.ck.get(p + "pre_fc_norm_embedding.weight"), self.eps)
        e = self.R(e @ self.ck.get(p + "fc_embedding.weight").T)  # [T-1, H]
        h = rms1p(res_final[:-1], self.ck.get(p + "pre_fc_norm_hidden.weight"), self.eps, H).reshape(T - 1, hc, H)
        h = self.R(h @ self.ck.get(p + "fc_hidden.weight").T)  # [T-1, hc, H]
        res = (e[:, None, :] + h).flatten(1)  # same embedding added to every stream
        cos, sin = rope_cos_sin(torch.arange(T - 1), self.rot_dim, self.rope_theta)
        base = p + "layers.0."
        self._pre = base
        mixed, inj = self.hc_mix(res, "attn_hyper_connection.")
        out = self._attn_named(mixed, base, cos, sin)
        res = self.hc_combine(res, out, inj)
        mixed2, inj2 = self.hc_mix(res, "mlp_hyper_connection.")
        y, _, ti, tv = self._moe_named(mixed2, base)
        res = self.hc_combine(res, y, inj2)
        cap["mtp.res"] = res
        final, _ = self._mixer(res, p + "hyper_connection_mixer.")
        cap["mtp.logits"] = final @ lm.T  # row p predicts token p+2

    # the MTP layer lives at "mtp.layers.0." instead of "model.language_model.layers.N."; reuse the layer code
    def _attn_named(self, x, base, cos, sin):
        old = self.L
        self.L = lambda i, n: self.ck.get(base + n)
        try:
            return self.attention(x, 0, cos, sin)
        finally:
            self.L = old

    def _moe_named(self, x, base):
        old = self.L
        self.L = lambda i, n: self.ck.get(base + n)
        try:
            return self.moe(x, 0)
        finally:
            self.L = old


# ------------------------------------------------------------------------------------------------------------- CLI
def tokenize(path, text):
    from tokenizers import Tokenizer
    for cand in ("tokenizer-compat/tokenizer.json", "tokenizer.json"):
        fp = os.path.join(path, cand)
        if os.path.exists(fp):
            return Tokenizer.from_file(fp).encode(text).ids
    raise SystemExit("no tokenizer.json found next to the model; pass --ids")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids")
    ap.add_argument("--text")
    ap.add_argument("--tok", help="dir with tokenizer-compat/tokenizer.json (default: --model)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--logits", type=int, default=0, help="keep logits of the last N positions (0 = all)")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--round-bf16", action="store_true")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--save-layers", default="res_out", help="comma list of per-layer keys to keep (res_out,res_mid,mixer_out,router_idx,router_w,after_ple) or 'all'")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.ids:
        ids = np.fromfile(a.ids, dtype=np.int32).astype(np.int64)
    else:
        ids = np.array(tokenize(a.tok or a.model, a.text), dtype=np.int64)
    ids_t = torch.from_numpy(ids)
    print("tokens:", len(ids), ids[:16].tolist())
    m = Qwen4Ref(a.model, round_bf16=a.round_bf16, max_layers=a.layers)
    cap = m.forward(ids_t, want_logits=a.logits, mtp=a.mtp)
    keep = None if a.save_layers == "all" else set(a.save_layers.split(","))
    out = {"ids": ids_t}
    for k, v in cap.items():
        if k.startswith("L") and keep is not None and k.split(".", 1)[1] not in keep:
            continue
        out[k] = v if not torch.is_tensor(v) else v.clone()
    torch.save(out, a.out)
    if "logits" in cap:
        lg = cap["logits"]
        p0 = cap["logits_pos0"]
        top = lg.argmax(-1)
        print("top-1 of last positions:", top[-8:].tolist())
        if p0 == 0 and len(ids) > 1:
            lp = torch.log_softmax(lg[:-1], -1)
            nll = -lp.gather(1, torch.from_numpy(ids[1:])[:, None]).mean()
            print(f"teacher-forced NLL {nll:.4f}  ppl {nll.exp():.3f}  top1-acc {(top[:-1] == torch.from_numpy(ids[1:])).float().mean():.3f}")
            if "mtp.logits" in cap:
                d = cap["mtp.logits"].argmax(-1)  # row p predicts token p+2
                acc = (d == top[1:]).float().mean()  # trunk's own argmax at position p+1 is its choice for token p+2
                real = (d[:-1] == torch.from_numpy(ids[2:])).float().mean() if len(d) > 1 else float("nan")
                print(f"MTP: agreement with trunk argmax (= draft acceptance, greedy) {acc:.3f}   top-1 vs true token {real:.3f}")


if __name__ == "__main__":
    main()

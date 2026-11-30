#!/usr/bin/env python3
"""NVFP4 quantiser for the Qwen3.8-27B FP8 checkpoint (CPU, torch).

Source: the checkpoint's F8_E4M3 weight + 128x128 fp32 `weight_scale_inv` blocks, dequantised to fp32
(there is no bf16 original; this is "NVFP4 of the dequantised FP8 weights").

Format (same as src/nvfp4.cpp / glm53 weights.cpp, one tensor = one linear [m][n]):
  <base>.weight_packed       U8   [m][n/2]   two e2m1 codes per byte, element 2i in the LOW nibble
                                             (code = sign<<3 | magnitude index into {0,.5,1,1.5,2,3,4,6})
  <base>.weight_scale        F8_E4M3 [m][n/16]  per 16-element block (along K)
  <base>.weight_global_scale F32  []         per-tensor multiplier: w ~= level * e4m3 scale * global
global = amax(W) / (448 * 6), so every block scale amax_b / (6 * global) fits e4m3.

Scale selection (--scale-mode):
  rtn   scale = e4m3(amax_b / (6 global))                         (standard NVFP4)
  46    "four over six": also try the block scale mapping amax_b to 4 (rather than 6); keep the one
        with the lower squared error
  mse   search the e4m3 neighbours (+-NB codes) of the rtn scale for the minimum block squared error
Usage:
  qwen_nvfp4_quant.py sidecar --src DIR --dst DIR [--scale-mode rtn|46|mse] [--layers a-b]
  qwen_nvfp4_quant.py merge --src DIR --sidecar DIR --dst DIR --manifest plan.json
"""
import argparse, json, os, sys, time, struct, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

LEVELS = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
THR = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)  # midpoints; a tie at THR[i] goes to the even one of (i, i+1)


def rtn_idx(a):
    """magnitude index of the nearest e2m1 level, ties to the even index (matches src/nvfp4.cpp)."""
    idx = (a.unsqueeze(-1) > THR).sum(-1)
    eq = (a.unsqueeze(-1) == THR)
    # tie at THR[i] between idx i and i+1: pick the even one -> up when (i+1) even
    up = (eq & (torch.arange(7) % 2 == 1)).sum(-1)
    return idx + up


def dequant_fp8(w8, ws):
    m, n = w8.shape
    bo, bi = ws.shape
    w = w8.to(torch.float32).reshape(bo, 128, bi, 128) * ws.to(torch.float32).reshape(bo, 1, bi, 1)
    return w.reshape(m, n)


def e4m3(x):  # fp32 -> e4m3 (saturating, RN) -> fp32
    return x.clamp(max=448.0).to(torch.float8_e4m3fn).to(torch.float32)


def block_err(wb, s, gs):  # wb [B,16], s [B,1] e4m3-rounded scale (fp32), returns err [B], idx
    sc = s * gs
    safe = torch.where(sc > 0, sc, torch.ones_like(sc))
    x = wb / safe
    idx = rtn_idx(x.abs().clamp(max=6.0))
    q = LEVELS[idx] * torch.sign(x) * sc
    q = torch.where(sc > 0, q, torch.zeros_like(q))
    return ((wb - q) ** 2).sum(-1), idx


def nvfp4_quantize(W, mode="rtn", nb=2):
    """W fp32 [m][n], n % 16 == 0 -> packed u8 [m][n/2], scale e4m3 [m][n/16] (uint8 view), global float, dequant fp32"""
    m, n = W.shape
    assert n % 16 == 0
    amax = W.abs().max().item()
    gs = amax / (448.0 * 6.0) if amax > 0 else 1.0
    wb = W.reshape(-1, 16)
    bmax = wb.abs().amax(-1, keepdim=True)
    s6 = e4m3(bmax / (6.0 * gs))
    best_s, best_err = s6, None
    cands = [s6]
    if mode == "46":
        cands.append(e4m3(bmax / (4.0 * gs)))
    elif mode == "mse":
        code = s6.clamp(min=0).to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int32)
        for d in range(-nb, nb + 1):
            if d == 0:
                continue
            c = (code + d).clamp(0, 126).to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
            cands.append(c)
    errs, idxs = [], []
    for c in cands:
        e, i = block_err(wb, c, gs)
        errs.append(e)
        idxs.append(i)
    if len(cands) > 1:
        E = torch.stack(errs, 0)
        k = E.argmin(0)
        best_s = torch.stack(cands, 0).gather(0, k.view(1, -1, 1)).squeeze(0)
    s = best_s
    sc = s * gs
    safe = torch.where(sc > 0, sc, torch.ones_like(sc))
    x = wb / safe
    idx = rtn_idx(x.abs().clamp(max=6.0))
    code = idx.to(torch.uint8) | ((x < 0) & (idx > 0)).to(torch.uint8) * 8
    code = torch.where(sc > 0, code, torch.zeros_like(code))
    c2 = code.reshape(m, n // 2, 2)
    packed = (c2[..., 0] | (c2[..., 1] << 4)).contiguous()
    deq = (LEVELS[(code & 7).long()] * torch.where((code & 8) > 0, -1.0, 1.0) * sc).reshape(m, n)
    scale_u8 = s.to(torch.float8_e4m3fn).view(torch.uint8).reshape(m, n // 16).contiguous()
    return packed, scale_u8, gs, deq


def linear_bases(cfg_layers, full):
    for L in range(cfg_layers):
        p = f"model.language_model.layers.{L}."
        if full[L]:
            for t in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
                yield L, p + t
        else:
            for t in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"):
                yield L, p + t
        for t in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            yield L, p + t


class Ckpt:
    def __init__(self, d):
        self.d = d
        self.idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.files = {}

    def get(self, name):
        f = self.idx[name]
        if f not in self.files:
            self.files[f] = safe_open(os.path.join(self.d, f), "pt", device="cpu")
        return self.files[f].get_tensor(name)


def load_dequant(ck, base):
    return dequant_fp8(ck.get(base + ".weight"), ck.get(base + ".weight_scale_inv"))


def cmd_sidecar(a):
    ck = Ckpt(a.src)
    cfg = json.load(open(os.path.join(a.src, "config.json")))["text_config"]
    full = [t == "full_attention" for t in cfg["layer_types"]]
    L0, L1 = (int(x) for x in a.layers.split("-")) if a.layers else (0, len(full) - 1)
    os.makedirs(a.dst, exist_ok=True)
    stats = {}
    t0 = time.time()
    for L in range(L0, L1 + 1):
        out = {}
        for l, base in linear_bases(len(full), full):
            if l != L:
                continue
            W = load_dequant(ck, base)
            packed, sc, gs, deq = nvfp4_quantize(W, a.scale_mode)
            err = ((W - deq) ** 2).sum().item()
            stats[base] = dict(m=W.shape[0], n=W.shape[1], rel_mse=err / (W ** 2).sum().item(), gs=gs)
            out[base + ".weight_packed"] = packed
            out[base + ".weight_scale"] = sc.view(torch.float8_e4m3fn)
            out[base + ".weight_global_scale"] = torch.tensor(gs, dtype=torch.float32)
        save_file(out, os.path.join(a.dst, f"nvfp4-layer-{L}.safetensors"))
        print(f"layer {L} done {time.time() - t0:.0f}s", flush=True)
    json.dump(stats, open(os.path.join(a.dst, f"stats_{L0}-{L1}.json"), "w"))


def cmd_index(a):
    wm = {}
    for f in sorted(os.listdir(a.dst)):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(a.dst, f), "pt", device="cpu") as sf:
                for k in sf.keys():
                    wm[k] = f
    json.dump({"metadata": {}, "weight_map": wm}, open(os.path.join(a.dst, "model.safetensors.index.json"), "w"))
    print(len(wm), "tensors indexed")


KIND_NAME = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
             "qkv": "linear_attn.in_proj_qkv", "z": "linear_attn.in_proj_z", "out": "linear_attn.out_proj",
             "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def cmd_merge(a):
    """new checkpoint = the FP8 checkpoint with the plan's groups replaced by the sidecar's NVFP4 tensors.
    Unchanged files are hard links (the source is never written)."""
    plan = json.load(open(a.plan))
    groups = plan["groups"] if isinstance(plan, dict) else plan
    rep = {}
    for g in groups:
        L, k = g[1:].split(".")
        rep[f"model.language_model.layers.{L}.{KIND_NAME[k]}"] = (int(L), k)
    src_idx = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))
    side = Ckpt(a.sidecar)
    os.makedirs(a.dst, exist_ok=True)
    wm = dict(src_idx["weight_map"])
    wm0 = dict(wm)
    touched = {}
    for b in rep:
        for suf in (".weight", ".weight_scale_inv"):
            touched.setdefault(wm[b + suf], []).append(b + suf)
    for f in sorted(set(os.listdir(a.src))):
        if f.endswith(".safetensors") and f in touched:
            continue
        dst = os.path.join(a.dst, f)
        if os.path.isdir(os.path.join(a.src, f)):
            continue
        if os.path.lexists(dst):
            os.remove(dst)  # unlink only: never write through a hard link (it would modify the source)
        if f.endswith(".safetensors"):
            os.link(os.path.join(a.src, f), dst)
        else:
            shutil.copy2(os.path.join(a.src, f), dst)  # small metadata files are copies, never links
    for f, names in touched.items():
        out = {}
        with safe_open(os.path.join(a.src, f), "pt", device="cpu") as sf:
            for k in sf.keys():
                if k in names:
                    continue
                out[k] = sf.get_tensor(k)
        for b in rep:
            if wm0[b + ".weight"] == f:
                for suf in (".weight_packed", ".weight_scale", ".weight_global_scale"):
                    out[b + suf] = side.get(b + suf)
                    wm[b + suf] = f
        for n in names:
            wm.pop(n)
        dp = os.path.join(a.dst, f)
        if os.path.lexists(dp):
            os.remove(dp)
        save_file(out, dp, metadata={"format": "pt"})
        print("wrote", f, flush=True)
    ip = os.path.join(a.dst, "model.safetensors.index.json")
    if os.path.lexists(ip):
        os.remove(ip)
    json.dump({"metadata": src_idx.get("metadata", {}), "weight_map": wm}, open(ip, "w"))
    json.dump({"groups": groups, "source": a.src, "sidecar": a.sidecar,
               "note": "NVFP4 tensors quantised from the dequantised FP8 weights (no bf16 original); format in qwen_nvfp4_quant.py"},
              open(os.path.join(a.dst, "nvfp4_manifest.json"), "w"), indent=1)
    print("merged", len(rep), "tensors")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("sidecar")
    s.add_argument("--src", required=True)
    s.add_argument("--dst", required=True)
    s.add_argument("--scale-mode", default="rtn")
    s.add_argument("--layers", default=None)
    m = sp.add_parser("merge")
    m.add_argument("--src", required=True)
    m.add_argument("--sidecar", required=True)
    m.add_argument("--dst", required=True)
    m.add_argument("--plan", required=True)
    i = sp.add_parser("index")
    i.add_argument("--dst", required=True)
    a = ap.parse_args()
    if a.cmd == "merge":
        cmd_merge(a)
    if a.cmd == "index":
        cmd_index(a)
    if a.cmd == "sidecar":
        cmd_sidecar(a)


if __name__ == "__main__":
    main()

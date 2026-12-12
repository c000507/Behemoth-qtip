#!/usr/bin/env python3
"""NVFP4 quantiser for the Qwen4-35B-A3B FP8 checkpoint (qwen4_moe; CPU, torch, shard by shard).

Source: HF-layout FP8 checkpoint. Routed experts are F8_E4M3 `<base>.weight` + fp32 128x128 block scales
`<base>.weight_scale_inv`; everything else is bf16, except the n-gram table (F8_E4M3 shards + one bf16 scale).
There is no bf16 original: this is "NVFP4 of the dequantised FP8 weights".

Output tensor format = the Behemoth runtime convention (tools/qwen_nvfp4_quant.py, src/qwen_model.cpp load_fp4;
the Qwen3.8-27B-NVFP4-* checkpoints), one linear [m][n] per tensor triple:
  <base>.weight_packed       U8      [m][n/2]   two e2m1 codes per byte, element 2i in the LOW nibble
                                                (code = sign<<3 | index into {0,.5,1,1.5,2,3,4,6})
  <base>.weight_scale        F8_E4M3 [m][n/16]  one scale per 16 consecutive input elements of a row
  <base>.weight_global_scale F32     []         w ~= level * e4m3(scale) * global;  global = amax(W) / (448 * 6)
`<base>.weight` and `<base>.weight_scale_inv` are removed for converted tensors. 4.5 bit / weight.

Families (--families, comma list):
  experts      model.language_model.layers.*.mlp.experts.*.{gate,up,down}_proj      (default)
  mtp_experts  mtp.layers.*.mlp.experts.*.{gate,up,down}_proj
Scale selection (--scale-mode): rtn | 46 | mse (see nvfp4_quantize).

  qwen4_nvfp4_quant.py quantize --src DIR --dst DIR [--families experts] [--scale-mode mse] [--workers 8] [--reuse DIR]
  qwen4_nvfp4_quant.py check    --src DIR --dst DIR [--workers 8]        (independent numpy dequant, format + error table)
  qwen4_nvfp4_quant.py crc      --dst DIR

The source directory is never written. Shards without converted tensors become symlinks to the source file
(resolved path). --reuse DIR: a shard whose resolved source file is the same as the one DIR/<shard> was converted from
(recorded in DIR/nvfp4_work/<shard>.json, same families / scale mode) becomes a symlink to DIR/<shard>.
Resumable: a shard with nvfp4_work/<shard>.json is skipped.
"""
import argparse, json, os, re, struct, sys, time, zlib, shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8 = torch.float8_e4m3fn
LEVELS = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
THR = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)

FAMILY_RE = {
    "experts": re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$"),
    "mtp_experts": re.compile(r"^mtp\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$"),
}


def rtn_idx(a):
    """index of the nearest e2m1 magnitude; a tie at THR[i] goes to the even one of (i, i+1) (as qwen_nvfp4_quant.py)."""
    idx = torch.bucketize(a, THR, right=False)  # number of thresholds strictly below a
    tie = (idx < 7) & (a == THR[idx.clamp(max=6)]) & (idx % 2 == 1)
    return idx + tie.to(idx.dtype)


def dequant_fp8(w8, ws):
    m, n = w8.shape
    bo, bi = ws.shape
    assert m == bo * 128 and n == bi * 128, (w8.shape, ws.shape)
    w = w8.to(torch.float32).reshape(bo, 128, bi, 128) * ws.to(torch.float32).reshape(bo, 1, bi, 1)
    return w.reshape(m, n)


def e4m3(x):
    return x.clamp(max=448.0).to(FP8).to(torch.float32)


def block_err(wb, s, gs):
    sc = s * gs
    safe = torch.where(sc > 0, sc, torch.ones_like(sc))
    x = wb / safe
    idx = rtn_idx(x.abs().clamp(max=6.0))
    q = LEVELS[idx] * torch.sign(x) * sc
    q = torch.where(sc > 0, q, torch.zeros_like(q))
    return ((wb - q) ** 2).sum(-1)


def nvfp4_quantize(W, mode="mse", nb=2):
    """W fp32 [m][n] -> packed u8 [m][n/2], scale u8 (e4m3 bits) [m][n/16], global scale, dequantised fp32 [m][n].
    rtn: scale = e4m3(amax_b / (6 global)); 46: also the scale that maps amax_b to 4; mse: the +-nb e4m3 neighbours of
    the rtn scale, minimum block squared error."""
    m, n = W.shape
    assert n % 16 == 0
    amax = W.abs().max().item()
    gs = amax / (448.0 * 6.0) if amax > 0 else 1.0
    wb = W.reshape(-1, 16)
    bmax = wb.abs().amax(-1, keepdim=True)
    s6 = e4m3(bmax / (6.0 * gs))
    cands = [s6]
    if mode == "46":
        cands.append(e4m3(bmax / (4.0 * gs)))
    elif mode == "mse":
        code = s6.to(FP8).view(torch.uint8).to(torch.int32)
        for d in range(-nb, nb + 1):
            if d:
                cands.append((code + d).clamp(0, 126).to(torch.uint8).view(FP8).to(torch.float32))
    elif mode != "rtn":
        raise ValueError(mode)
    s = s6
    if len(cands) > 1:
        E = torch.stack([block_err(wb, c, gs) for c in cands], 0)
        k = E.argmin(0)
        s = torch.stack(cands, 0).gather(0, k.view(1, -1, 1)).squeeze(0)
    sc = s * gs
    safe = torch.where(sc > 0, sc, torch.ones_like(sc))
    x = wb / safe
    idx = rtn_idx(x.abs().clamp(max=6.0))
    code = idx.to(torch.uint8) | (((x < 0) & (idx > 0)).to(torch.uint8) << 3)
    code = torch.where(sc > 0, code, torch.zeros_like(code))
    c2 = code.reshape(m, n // 2, 2)
    packed = (c2[..., 0] | (c2[..., 1] << 4)).contiguous()
    deq = (LEVELS[(code & 7).long()] * torch.where((code & 8) > 0, -1.0, 1.0) * sc).reshape(m, n)
    scale_u8 = s.to(FP8).view(torch.uint8).reshape(m, n // 16).contiguous()
    return packed, scale_u8, gs, deq


_E2M1_16 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
_BYTE_LUT = np.stack([_E2M1_16[np.arange(256) & 15], _E2M1_16[np.arange(256) >> 4]], -1)  # byte -> (element 2i, element 2i+1)


def nvfp4_dequant(packed, scale, gs):
    """dequant of the on-disk triple -> fp32 [m][n] (scale: F8_E4M3 or its uint8 bits); byte LUT, no index temporaries."""
    m, h = packed.shape
    v = torch.from_numpy(_BYTE_LUT[packed.numpy()]).reshape(m, h // 8, 16)
    s = scale.view(FP8) if scale.dtype == torch.uint8 else scale
    return (v * (s.to(torch.float32) * float(gs)).unsqueeze(-1)).reshape(m, h * 2)


def st_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n))


def match_family(name, fams):
    for f in fams:
        mm = FAMILY_RE[f].match(name)
        if mm:
            return f, int(mm.group(1)), int(mm.group(2)), mm.group(3)
    return None


def shard_job(a):
    src, dst, fn, fams, mode, threads = a
    torch.set_num_threads(threads)
    t0 = time.time()
    sp = os.path.join(src, fn)
    out, stats = {}, {}
    with safe_open(sp, "pt", device="cpu") as sf:
        keys = list(sf.keys())
        conv = [k for k in keys if match_family(k, fams)]
        drop = set(conv) | {k + "_scale_inv" for k in conv}
        for k in keys:
            if k not in drop:
                out[k] = sf.get_tensor(k)
        for k in conv:
            fam, L, e, kind = match_family(k, fams)
            w8 = sf.get_tensor(k)
            if w8.dtype != FP8:
                raise RuntimeError("expected F8_E4M3 for " + k)
            W = dequant_fp8(w8, sf.get_tensor(k + "_scale_inv"))
            packed, sc, gs, deq = nvfp4_quantize(W, mode)
            base = k[: -len(".weight")]
            out[base + ".weight_packed"] = packed
            out[base + ".weight_scale"] = sc.view(FP8)
            out[base + ".weight_global_scale"] = torch.tensor(gs, dtype=torch.float32)
            d = W - deq
            stats[base] = dict(fam=fam, layer=L, expert=e, kind=kind, m=W.shape[0], n=W.shape[1],
                               rel_rmse=float((d.pow(2).sum() / W.pow(2).sum().clamp_min(1e-30)).sqrt()),
                               max_err=float(d.abs().max()), amax=float(W.abs().max()), rms=float(W.pow(2).mean().sqrt()), gs=gs)
    tmp = os.path.join(dst, fn + ".tmp")
    save_file(out, tmp, metadata={"format": "pt"})
    os.replace(tmp, os.path.join(dst, fn))
    rec = dict(shard=fn, source=os.path.realpath(sp), families=sorted(fams), scale_mode=mode, tensors=stats,
               names=sorted(out.keys()), seconds=time.time() - t0)
    wd = os.path.join(dst, "nvfp4_work")
    with open(os.path.join(wd, fn + ".json.tmp"), "w") as fh:
        json.dump(rec, fh)
    os.replace(os.path.join(wd, fn + ".json.tmp"), os.path.join(wd, fn + ".json"))
    return fn, len(stats), time.time() - t0


def free_gb(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 1e9


def cmd_quantize(a):
    fams = [f for f in a.families.split(",") if f]
    for f in fams:
        if f not in FAMILY_RE:
            sys.exit("unknown family " + f)
    src, dst = a.src, a.dst
    if os.path.realpath(src) == os.path.realpath(dst):
        sys.exit("src == dst")
    os.makedirs(os.path.join(dst, "nvfp4_work"), exist_ok=True)
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    shards = sorted(set(idx["weight_map"].values()))
    todo, wm = [], {}
    for fn in shards:
        sp = os.path.join(src, fn)
        h = st_header(sp)
        names = [k for k in h if k != "__metadata__"]
        conv = [k for k in names if match_family(k, fams)]
        dp = os.path.join(dst, fn)
        rj = os.path.join(dst, "nvfp4_work", fn + ".json")
        if not conv:
            if os.path.lexists(dp):
                os.remove(dp)
            os.symlink(os.path.realpath(sp), dp)
            for k in names:
                wm[k] = fn
            continue
        if a.reuse:
            oj = os.path.join(a.reuse, "nvfp4_work", fn + ".json")
            if os.path.exists(oj):
                o = json.load(open(oj))
                if o["source"] == os.path.realpath(sp) and o["families"] == sorted(fams) and o["scale_mode"] == a.scale_mode:
                    if os.path.lexists(dp):
                        os.remove(dp)
                    os.symlink(os.path.realpath(os.path.join(a.reuse, fn)), dp)
                    shutil.copy2(oj, rj)
                    continue
        if os.path.exists(rj) and os.path.exists(dp) and not os.path.islink(dp):
            continue
        todo.append(fn)
    need = sum(os.path.getsize(os.path.join(src, f)) for f in todo) / 1e9
    print(f"{len(shards)} shards, {len(todo)} to convert (source {need:.1f} GB), free {free_gb(dst):.0f} GB", flush=True)
    if free_gb(dst) - need < a.min_free_gb:
        sys.exit("not enough free space")
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for fn, n, dt in ex.map(shard_job, [(src, dst, fn, fams, a.scale_mode, a.threads) for fn in todo]):
            print(f"{fn}: {n} tensors, {dt:.0f}s (elapsed {time.time() - t0:.0f}s, free {free_gb(dst):.0f} GB)", flush=True)
    # index + stats
    allstats = {}
    for fn in shards:
        rj = os.path.join(dst, "nvfp4_work", fn + ".json")
        if os.path.exists(rj):
            r = json.load(open(rj))
            for k in r["names"]:
                wm[k] = fn
            allstats.update(r["tensors"])
    meta = dict(idx.get("metadata", {}))
    json.dump({"metadata": meta, "weight_map": dict(sorted(wm.items()))}, open(os.path.join(dst, "model.safetensors.index.json"), "w"))
    json.dump(allstats, open(os.path.join(dst, "nvfp4_stats.json"), "w"))
    # side files: config.json rewritten, everything else small is a symlink to the source's resolved file
    for f in sorted(os.listdir(src)):
        sp = os.path.join(src, f)
        if f.endswith(".safetensors") or f in ("model.safetensors.index.json", "config.json") or os.path.isdir(sp) or f.startswith("."):
            continue
        dp = os.path.join(dst, f)
        if os.path.lexists(dp):
            os.remove(dp)
        os.symlink(os.path.realpath(sp), dp)
    if os.path.isdir(os.path.join(src, "tokenizer-compat")):
        dp = os.path.join(dst, "tokenizer-compat")
        if not os.path.lexists(dp):
            os.symlink(os.path.realpath(os.path.join(src, "tokenizer-compat")), dp)
    cfg = json.load(open(os.path.join(src, "config.json")))
    desc = dict(
        format="nvfp4", families=sorted(fams), scale_mode=a.scale_mode, block=16, bits_per_weight=4.5,
        tensors=dict(weight_packed="U8 [m][n/2], two e2m1 codes per byte, element 2i in the low nibble",
                     weight_scale="F8_E4M3 [m][n/16]", weight_global_scale="F32 [] = amax / (448*6)"),
        patterns=[FAMILY_RE[f].pattern.replace(r"\.weight$", "") for f in sorted(fams)],
        source="NVFP4 of the dequantised FP8 (e4m3, 128x128 block scale) weights; no bf16 original",
        source_dir=os.path.realpath(src), converted_tensors=len(allstats))
    q = cfg.setdefault("quantization_config", {})
    q["nvfp4"] = desc  # quant_method stays "fp8": the remaining FP8 tensors (n-gram table, unconverted experts) keep their format
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
    json.dump(dict(quantization=dict(quant_algo="NVFP4", kv_cache_quant_algo=None, group_size=16,
                                     note="mixed: NVFP4 routed experts, FP8 n-gram table, bf16 elsewhere", **desc)),
              open(os.path.join(dst, "hf_quant_config.json"), "w"), indent=2)
    json.dump(desc, open(os.path.join(dst, "nvfp4_manifest.json"), "w"), indent=1)
    print("done:", len(allstats), "tensors converted")


# ------------------------------------------------------------------------------------------------ independent check
E2M1_NP = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0.0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def e4m3_lut():
    t = np.zeros(256, dtype=np.float64)
    for c in range(256):
        s = -1.0 if c & 0x80 else 1.0
        e = (c >> 3) & 15
        mnt = c & 7
        if e == 15 and mnt == 7:
            t[c] = np.nan
        elif e == 0:
            t[c] = s * mnt / 8.0 * 2.0 ** -6
        else:
            t[c] = s * (1 + mnt / 8.0) * 2.0 ** (e - 7)
    return t


def check_job(a):
    src, dst, fn, fams = a
    lut = e4m3_lut()
    res, bad = {}, []
    hs, hd = st_header(os.path.join(src, fn)), st_header(os.path.join(dst, fn))
    sk = {k for k in hs if k != "__metadata__"}
    dk = {k for k in hd if k != "__metadata__"}
    conv = [k for k in sk if match_family(k, fams)]
    keep = sk - set(conv) - {c + "_scale_inv" for c in conv}
    for k in keep:
        if k not in dk:
            bad.append("missing passthrough " + k)
        elif hd[k]["dtype"] != hs[k]["dtype"] or hd[k]["shape"] != hs[k]["shape"]:
            bad.append("passthrough changed " + k)
    extra = dk - keep - {c[:-7] + suf for c in conv for suf in (".weight_packed", ".weight_scale", ".weight_global_scale")}
    if extra:
        bad.append("unexpected tensors %d e.g. %s" % (len(extra), sorted(extra)[0]))
    for k in conv:
        base = k[:-7]
        m, n = hs[k]["shape"]
        t = [hd.get(base + suf) for suf in (".weight_packed", ".weight_scale", ".weight_global_scale")]
        if None in t:
            bad.append(base + ": missing nvfp4 tensors")
            continue
        if t[0]["dtype"] != "U8" or t[0]["shape"] != [m, n // 2]:
            bad.append(f"{base}: packed {t[0]['dtype']} {t[0]['shape']}")
            continue
        if t[1]["dtype"] != "F8_E4M3" or t[1]["shape"] != [m, n // 16]:
            bad.append(f"{base}: scale {t[1]['dtype']} {t[1]['shape']}")
            continue
        if t[2]["dtype"] != "F32" or t[2]["shape"] != []:
            bad.append(f"{base}: global scale {t[2]['dtype']} {t[2]['shape']}")
            continue
        if k in dk or k + "_scale_inv" in dk:
            bad.append(f"{base}: stale fp8 tensors kept")
        res[base] = (m, n)
    # passthrough tensors: byte-identical payload
    with open(os.path.join(src, fn), "rb") as fs, open(os.path.join(dst, fn), "rb") as fd:
        os_ = 8 + struct.unpack("<Q", fs.read(8))[0]
        od_ = 8 + struct.unpack("<Q", fd.read(8))[0]
        for k in keep & dk:
            a0, a1 = hs[k]["data_offsets"]
            b0, b1 = hd[k]["data_offsets"]
            fs.seek(os_ + a0)
            fd.seek(od_ + b0)
            if a1 - a0 != b1 - b0 or fs.read(a1 - a0) != fd.read(b1 - b0):
                bad.append("passthrough bytes differ " + k)
    # value check through raw uint8 views (torch only for the byte view, the arithmetic is the numpy LUT)
    stats = {}
    with safe_open(os.path.join(src, fn), "pt") as s, safe_open(os.path.join(dst, fn), "pt") as d:
        for base, (m, n) in res.items():
            w8 = s.get_tensor(base + ".weight").view(torch.uint8).numpy()
            ws = s.get_tensor(base + ".weight_scale_inv").numpy().astype(np.float64)
            W = lut[w8].reshape(m // 128, 128, n // 128, 128) * ws.reshape(m // 128, 1, n // 128, 1)
            W = W.reshape(m, n)
            p = d.get_tensor(base + ".weight_packed").numpy()
            sc = lut[d.get_tensor(base + ".weight_scale").view(torch.uint8).numpy()]
            g = float(d.get_tensor(base + ".weight_global_scale"))
            code = np.empty((m, n), dtype=np.uint8)
            code[:, 0::2] = p & 15
            code[:, 1::2] = p >> 4
            if not (np.isfinite(g) and g > 0):
                bad.append(base + ": bad global scale")
            if (code == 8).any():
                bad.append(base + ": negative zero code")
            if not np.isfinite(sc).all() or (sc < 0).any():
                bad.append(base + ": bad block scale")
            Q = E2M1_NP[code].astype(np.float64) * np.repeat(sc, 16, axis=1) * g
            dd = W - Q
            stats[base] = dict(rel_rmse=float(np.sqrt((dd ** 2).sum() / max((W ** 2).sum(), 1e-30))), max_err=float(np.abs(dd).max()),
                               amax=float(np.abs(W).max()), sat=float((np.abs(W) > np.repeat(sc, 16, axis=1) * g * 6.0 * 1.0001).mean()),
                               zero_blocks=float((sc == 0).mean()))
    return fn, stats, bad


def cmd_check(a):
    man = json.load(open(os.path.join(a.dst, "nvfp4_manifest.json")))
    fams = man["families"]
    idx = json.load(open(os.path.join(a.dst, "model.safetensors.index.json")))["weight_map"]
    shards = sorted(set(idx.values()))
    jobs, bad = [], []
    for fn in shards:
        dp = os.path.join(a.dst, fn)
        if not os.path.exists(dp):
            bad.append("missing shard " + fn)
            continue
        h = st_header(dp)
        for k in h:
            if k != "__metadata__" and idx.get(k) != fn:
                bad.append(f"index mismatch {k}")
        if os.path.realpath(dp) == os.path.realpath(os.path.join(a.src, fn)):
            if any(match_family(k, fams) for k in h):
                bad.append("unconverted shard " + fn)
            continue
        jobs.append((a.src, a.dst, fn, fams))
    hdr_names = set()
    for fn in shards:
        hdr_names |= {k for k in st_header(os.path.join(a.dst, fn)) if k != "__metadata__"}
    if hdr_names != set(idx):
        bad.append("index names != shard names (%d vs %d)" % (len(idx), len(hdr_names)))
    stats = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for fn, st, b in ex.map(check_job, jobs):
            stats.update(st)
            bad += b
            print(fn, len(st), "tensors checked", len(b), "problems", flush=True)
    json.dump(stats, open(os.path.join(a.dst, "nvfp4_check.json"), "w"))
    # compare with the quantiser's own stats
    qs = json.load(open(os.path.join(a.dst, "nvfp4_stats.json")))
    if set(qs) != set(stats):
        bad.append("checked tensor set != quantiser stats set (%d vs %d)" % (len(stats), len(qs)))
    dmax = max((abs(qs[k]["rel_rmse"] - stats[k]["rel_rmse"]) for k in stats if k in qs), default=0.0)
    print(f"checked {len(stats)} tensors; max |rel_rmse(check) - rel_rmse(quantiser)| = {dmax:.3g}")
    if dmax > 1e-4:
        bad.append("independent dequant disagrees with quantiser stats")
    print("PROBLEMS:" if bad else "OK", *bad[:40], sep="\n  " if bad else " ")
    sys.exit(1 if bad else 0)


def cmd_crc(a):
    lines = []
    for f in sorted(os.listdir(a.dst)):
        p = os.path.join(a.dst, f)
        if os.path.isdir(p) or f == "crc32.txt":
            continue
        c = 0
        with open(p, "rb") as fh:
            while True:
                b = fh.read(1 << 24)
                if not b:
                    break
                c = zlib.crc32(b, c)
        lines.append("%08x  %s" % (c, f))
        print(lines[-1], flush=True)
    open(os.path.join(a.dst, "crc32.txt"), "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("quantize")
    q.add_argument("--src", required=True)
    q.add_argument("--dst", required=True)
    q.add_argument("--families", default="experts")
    q.add_argument("--scale-mode", default="mse")
    q.add_argument("--workers", type=int, default=8)
    q.add_argument("--threads", type=int, default=4)
    q.add_argument("--reuse")
    q.add_argument("--min-free-gb", type=float, default=80.0)
    c = sp.add_parser("check")
    c.add_argument("--src", required=True)
    c.add_argument("--dst", required=True)
    c.add_argument("--workers", type=int, default=8)
    r = sp.add_parser("crc")
    r.add_argument("--dst", required=True)
    a = ap.parse_args()
    {"quantize": cmd_quantize, "check": cmd_check, "crc": cmd_crc}[a.cmd](a)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reference dumps for tests/qwen4_nvfp4_tests.cpp (--ref DIR, --ckpt DIR).

Dequantises NVFP4 tensors with the reference implementation nmoe-tp/tools/nvfp4_ref.py (dequant: code value * (e4m3 scale * s2),
fp32) and writes name.packed / name.scale / name.global / name.ref + list.txt. Sources (all optional, read-only):
  --q4 DIR     Qwen4-35B-A3B NVFP4 checkpoint (Behemoth naming weight_packed / weight_scale / weight_global_scale): experts of --layer
  --q27 DIR    Qwen3.8-27B NVFP4 checkpoint: slices of an NVFP4 MLP layer
  synthetic    random matrices quantised by nvfp4_ref.rtn (always)
Mini checkpoints for the loader test: OUT/ckpt_behemoth (4 real experts copied from --q4) and OUT/ckpt_modelopt (4 synthetic experts,
nvfp4_ref naming: .weight U8 / .weight_scale / .weight_scale_2 / .input_scale).
"""
import argparse, glob, importlib.util, json, os, struct
import numpy as np
import torch


def headers(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        try:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
        except Exception:
            continue  # shard still being written
        for k, v in h.items():
            if k != "__metadata__":
                out[k] = (f, 8 + n, v)
    return out


def raw(hd, name):
    f, off, v = hd[name]
    with open(f, "rb") as fh:
        fh.seek(off + v["data_offsets"][0])
        return fh.read(v["data_offsets"][1] - v["data_offsets"][0]), v


def write_st(path, tensors):  # {name: (dtype, shape, bytes)}
    hdr, off = {}, 0
    for k, (dt, shp, b) in tensors.items():
        hdr[k] = {"dtype": dt, "shape": list(shp), "data_offsets": [off, off + len(b)]}
        off += len(b)
    hb = json.dumps(hdr).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for _, (_, _, b) in tensors.items():
            fh.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvfp4-ref", required=True, help="path of nmoe-tp/tools/nvfp4_ref.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--q4")
    ap.add_argument("--q27")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--q27-layer", type=int, default=41)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("nvfp4_ref", a.nvfp4_ref)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    os.makedirs(a.out, exist_ok=True)
    lst = []

    def dump(name, packed, scale, g):  # packed uint8 [m][n/2], scale uint8 [m][n/16], g float
        m, n = packed.shape[0], packed.shape[1] * 2
        deq = ref.dequant(torch.from_numpy(packed.copy()), torch.from_numpy(scale.copy()), float(g))
        packed.tofile(os.path.join(a.out, name + ".packed"))
        scale.tofile(os.path.join(a.out, name + ".scale"))
        np.float32(g).tofile(os.path.join(a.out, name + ".global"))
        deq.numpy().astype(np.float32).tofile(os.path.join(a.out, name + ".ref"))
        lst.append(f"{name} {m} {n}")

    torch.manual_seed(7)
    for nm, m, n in (("syn_gate", 512, 2048), ("syn_down", 2048, 512), ("syn_small", 48, 384)):
        W = torch.randn(m, n) * 0.02 * torch.exp(0.8 * torch.randn(m, 1))
        W[3] = 0
        W[5, 16:64] = 0
        W[7, 0] = 3.0  # outlier: its window saturates the block scale at 448
        s2 = ref.global_scale(W.abs().max())
        pk, sc = ref.rtn(W, s2)
        dump(nm, pk.numpy(), sc.numpy(), s2)
    if a.q4:
        hd = headers(a.q4)
        P = f"model.language_model.layers.{a.layer}.mlp.experts."
        mini = {}
        for e in (0, 1, 2, 3, 7, 200):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                b = P + f"{e}.{proj}"
                if b + ".weight_packed" not in hd:
                    continue
                pb, pv = raw(hd, b + ".weight_packed")
                sb, sv = raw(hd, b + ".weight_scale")
                gb, gv = raw(hd, b + ".weight_global_scale")
                if e in (0, 7, 200):
                    dump(f"q4_L{a.layer}_e{e}_{proj}", np.frombuffer(pb, np.uint8).reshape(pv["shape"]), np.frombuffer(sb, np.uint8).reshape(sv["shape"]),
                         np.frombuffer(gb, np.float32)[0])
                if e < 4:
                    mini[b + ".weight_packed"] = ("U8", pv["shape"], pb)
                    mini[b + ".weight_scale"] = ("F8_E4M3", sv["shape"], sb)
                    mini[b + ".weight_global_scale"] = ("F32", gv["shape"], gb)
        if mini:
            os.makedirs(os.path.join(a.out, "ckpt_behemoth"), exist_ok=True)
            write_st(os.path.join(a.out, "ckpt_behemoth", "model.safetensors"), mini)
    if a.q27:
        hd = headers(a.q27)
        P = f"model.language_model.layers.{a.q27_layer}.mlp."
        for proj, rows, cols in (("down_proj", 2048, 2048), ("gate_proj", 512, 5120)):
            b = P + proj
            if b + ".weight_packed" not in hd:
                continue
            pb, pv = raw(hd, b + ".weight_packed")
            sb, sv = raw(hd, b + ".weight_scale")
            gb, _ = raw(hd, b + ".weight_global_scale")
            pk = np.frombuffer(pb, np.uint8).reshape(pv["shape"])[:rows, : cols // 2]
            sc = np.frombuffer(sb, np.uint8).reshape(sv["shape"])[:rows, : cols // 16]
            dump(f"q27_L{a.q27_layer}_{proj}", np.ascontiguousarray(pk), np.ascontiguousarray(sc), np.frombuffer(gb, np.float32)[0])
    mini = {}
    for e in range(4):
        for proj, m, n in (("gate_proj", 512, 2048), ("up_proj", 512, 2048), ("down_proj", 2048, 512)):
            W = torch.randn(m, n) * 0.02
            s2 = ref.global_scale(W.abs().max())
            pk, sc = ref.rtn(W, s2)
            b = f"model.language_model.layers.0.mlp.experts.{e}.{proj}"
            mini[b + ".weight"] = ("U8", pk.shape, pk.numpy().tobytes())
            mini[b + ".weight_scale"] = ("F8_E4M3", sc.shape, sc.numpy().tobytes())
            mini[b + ".weight_scale_2"] = ("F32", [], np.float32(s2).tobytes())
            mini[b + ".input_scale"] = ("F32", [], np.float32(1.0 / 2688.0).tobytes())
    os.makedirs(os.path.join(a.out, "ckpt_modelopt"), exist_ok=True)
    write_st(os.path.join(a.out, "ckpt_modelopt", "model.safetensors"), mini)
    open(os.path.join(a.out, "list.txt"), "w").write("\n".join(lst) + "\n")
    print("\n".join(lst))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Vision tower vs the transformers reference (Qwen4MoeVisionModel + Qwen2VLImageProcessorPil), fp32 on CPU.
usage: vision_ref_test.py MODEL_DIR [image ...]   (no images: synthetic ones)"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import torch
import qwen4_vision as qv
from PIL import Image
md = sys.argv[1]
imgs = []
for p in sys.argv[2:]:
    imgs.append(open(p, "rb").read())
if not imgs:
    import io
    rng = np.random.default_rng(0)
    for (w, h) in [(300, 200), (512, 512), (1000, 700)]:
        yy, xx = np.mgrid[0:h, 0:w]
        a = np.stack([(xx * 255 // w), (yy * 255 // h), ((xx + yy) * 255 // (w + h))], -1).astype(np.uint8)
        a = np.clip(a.astype(int) + rng.integers(-20, 20, a.shape), 0, 255).astype(np.uint8)
        a[h // 4: h // 2, w // 4: w // 2] = [255, 0, 0]
        b = io.BytesIO(); Image.fromarray(a).save(b, "PNG"); imgs.append(b.getvalue())
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
torch.set_num_threads(16)
cfg = AutoConfig.from_pretrained(md, trust_remote_code=True)
ref = Qwen4MoeVisionModel(cfg.vision_config).eval()
tower = qv.VisionTower(md, threads=16)
sd = {k[len("model.visual."):]: v for k, v in tower.w.items()} if False else {k: v for k, v in tower.w.items()}
print(ref.load_state_dict(sd, strict=False))
ref = ref.float()
proc = Qwen2VLImageProcessorPil(size={"shortest_edge": 65536, "longest_edge": 16777216}, patch_size=16, temporal_patch_size=2, merge_size=2,
                                image_mean=[0.5] * 3, image_std=[0.5] * 3)
print("rope theta ours", tower.theta, "ref inv_freq max abs diff", (ref.rotary_emb.inv_freq - tower.inv_freq).abs().max().item())
bad = 0
for raw in imgs:
    img = Image.open(__import__("io").BytesIO(raw)).convert("RGB")
    out = proc(images=img, return_tensors="pt")
    rp, rg = out["pixel_values"], out["image_grid_thw"]
    pix, grid, _ = qv.preprocess(raw)
    pd = np.abs(pix - rp.numpy()).max()
    print(f"image {img.size}: grid ours {grid} ref {rg.tolist()} pixel max err {pd:.2e}")
    with torch.inference_mode():
        t0 = time.time(); o = ref(rp.float(), grid_thw=rg); tr = time.time() - t0
        t0 = time.time(); mine = tower.forward(pix, grid); tm = time.time() - t0
    pe_ref = ref.patch_embed(rp.float()); 
    refm = o.pooler_output
    a, b = mine, refm
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    print(f"  merged {tuple(a.shape)}: max abs err {(a - b).abs().max():.3e} (ref max {b.abs().max():.2f}), min cos {cos.min():.6f}, mean cos {cos.mean():.6f}; ours {tm:.2f}s ref {tr:.2f}s")
    ok = pd < 1e-5 and cos.min() > 0.9999
    bad += not ok; print("  PASS" if ok else "  FAIL")
# M-RoPE positions vs transformers get_rope_index (text, image, text, image, text)
import types
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeModel
stub = types.SimpleNamespace(config=cfg)
stub.get_vision_position_ids = lambda *a, **k: Qwen4MoeModel.get_vision_position_ids(stub, *a, **k)
for grids, layout in [([(1, 4, 6), (1, 10, 4)], [7, "i", 5, "i", 9]), ([(1, 8, 8)], ["i", 3]), ([], [11])]:
    toks = []; types_ = []; gi = 0
    for el in layout:
        if el == "i":
            t, h, w = grids[gi]; gi += 1; n = h * w // 4; toks += [1] * n; types_ += [1] * n
        else:
            toks += [2] * el; types_ += [0] * el
    ids = torch.tensor([toks]); mt = torch.tensor([types_], dtype=torch.int32)
    pos, deltas = Qwen4MoeModel.get_rope_index(stub, ids, mt, image_grid_thw=torch.tensor(grids) if grids else None)
    mine, d = qv.mrope_positions(types_, grids)
    ok = (pos[:, 0].numpy() == mine).all() and int(deltas[0, 0]) == d
    print("mrope positions", layout, "PASS" if ok else f"FAIL (delta ref {int(deltas[0,0])} ours {d})"); bad += not ok
sys.exit(1 if bad else 0)

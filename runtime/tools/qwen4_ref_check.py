#!/usr/bin/env python3
"""Cross-check qwen4_ref.py against the HF transformers `Qwen4MoeForCausalLM` on a tiny random-weight model.

The tiny model is exported in the REAL checkpoint layout (model.language_model.* names, per-expert FP8 128x128 block
experts with `weight_scale_inv`, FP8 n-gram shards + global `weight_scale`, hash constants, MTP tensors), so the
checkpoint reader, the FP8 dequantisation, the n-gram hashing, PLE, QSA selection (budget small enough that the sparse
path is exercised), hyper-connections, DeltaNet, MoE and the final mixer are all compared to the HF modules layer by
layer.  The MTP layer is checked by running the HF decoder layer + HF mixer on the MTP input stream.

  python qwen4_ref_check.py [--dir /tmp/q4tiny] [--T 70]
Needs: torch, safetensors, transformers with qwen4_moe (main).
"""
import argparse
import json
import math
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4_ref as R  # noqa: E402

FP8 = torch.float8_e4m3fn
torch.manual_seed(0)


def tiny_cfg():
    return dict(
        vocab_size=512, hidden_size=256, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        linear_conv_kernel_dim=4, linear_key_head_dim=32, linear_value_head_dim=32, linear_num_key_heads=2,
        linear_num_value_heads=4, moe_intermediate_size=128, shared_expert_intermediate_size=128, num_experts_per_tok=3,
        num_experts=8, layer_types=["linear_attention"] * 3 + ["full_attention"], eos_token_id=3, hc_count=4,
        hc_lowrank=32, ple_layer_ids=[2], ple_embed_dim=256, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2,
        ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=128, seed=1234, split_ngram_parts=4,
        indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=16, indexer_compress_ratio=4,
        output_gate_type="sigmoid", norm_topk_prob=True, rms_norm_eps=1e-6, max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [3, 3, 2], "mrope_interleaved": True},
        mtp_num_hidden_layers=1,
    )


def quant_fp8_blocks(w):
    """w [r,c] -> (fp8 [r,c], scale_inv [ceil(r/128), ceil(c/128)] fp32) with scale_inv = block amax / 448."""
    r, c = w.shape
    br, bc = math.ceil(r / 128), math.ceil(c / 128)
    sc = torch.zeros(br, bc)
    q = torch.zeros(r, c, dtype=FP8)
    for i in range(br):
        for j in range(bc):
            blk = w[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128]
            s = blk.abs().max().clamp_min(1e-8) / 448.0
            sc[i, j] = s
            q[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128] = (blk / s).to(FP8)
    return q, sc


def dequant_blocks(q, sc):
    r, c = q.shape
    return q.float() * sc.repeat_interleave(128, 0)[:r].repeat_interleave(128, 1)[:, :c]


def randomise(model):
    """Overwrite HF params with scale-aware random values (HF default init is near-degenerate)."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.dim() == 2 and "embed_tokens" not in n and "lm_head" not in n and "ngram_embedding" not in n:
                std = (1.0 / math.sqrt(p.shape[1])) * (3.0 if n.endswith("mlp.gate.weight") else 1.0)
                p.copy_(torch.randn(p.shape, generator=g) * std)
            elif "experts.gate_up_proj" in n or "experts.down_proj" in n:
                p.copy_(torch.randn(p.shape, generator=g) * (1.0 / math.sqrt(p.shape[-1])))
            elif "conv1d.weight" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.4)
            elif n.endswith("linear_attn.norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            elif n.endswith("A_log"):
                p.copy_(torch.log(torch.empty(p.shape).uniform_(0.2, 4.0, generator=g)))
            elif n.endswith("dt_bias"):
                p.copy_(torch.randn(p.shape, generator=g) - 1.0)
            elif "norm" in n or "layernorm" in n:
                p.copy_(0.2 * torch.randn(p.shape, generator=g))
            elif "embed_tokens" in n or "lm_head" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)
            elif "ngram_embedding" in n:
                p.copy_(torch.randn(p.shape, generator=g))


def export_ckpt(model, cfg, d, fp8_experts=True, fp8_table=True):
    """Write the HF model weights in the real Qwen4-35B-A3B-FP8 checkpoint layout; returns the dequantised state dict that
    HF should run with (so both sides see the same values)."""
    os.makedirs(d, exist_ok=True)
    out = {}
    hf_sd = {}
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    E, I, H = cfg["num_experts"], cfg["moe_intermediate_size"], cfg["hidden_size"]
    for k, v in sd.items():
        if ".mlp.experts." in k:
            continue
        if "ngram_embedding.weight" in k:
            continue
        name = "lm_head.weight" if k == "lm_head.weight" else "model.language_model." + k[len("model."):]
        out[name] = v.to(torch.bfloat16) if v.is_floating_point() else v
        hf_sd[k] = out[name].float() if v.is_floating_point() else v
    for k, v in sd.items():
        if not k.endswith("mlp.experts.gate_up_proj"):
            continue
        L = k.split(".")[2]
        gu, dn = v, sd[k.replace("gate_up_proj", "down_proj")]
        gu_q, dn_q = torch.empty_like(gu), torch.empty_like(dn)
        for e in range(E):
            for nm, w in (("gate_proj", gu[e, :I]), ("up_proj", gu[e, I:]), ("down_proj", dn[e])):
                base = f"model.language_model.layers.{L}.mlp.experts.{e}.{nm}.weight"
                if fp8_experts:
                    q, sc = quant_fp8_blocks(w)
                    out[base], out[base + "_scale_inv"] = q, sc
                    wd = dequant_blocks(q, sc)
                else:
                    wd = w.to(torch.bfloat16).float()
                    out[base] = w.to(torch.bfloat16)
                if nm == "down_proj":
                    dn_q[e] = wd
                else:
                    (gu_q[e, :I] if nm == "gate_proj" else gu_q[e, I:]).copy_(wd)
        hf_sd[k], hf_sd[k.replace("gate_up_proj", "down_proj")] = gu_q, dn_q
    # n-gram table -> 4 shards (+ global scale)
    for k, v in sd.items():
        if "ngram_embedding.weight" not in k:
            continue
        L = k.split(".")[2]
        base = f"model.language_model.layers.{L}.ple.ple_embedding.ngram_embedding."
        scale = 0.01
        parts = cfg["split_ngram_parts"]
        rows = v.shape[0]
        assert rows % parts == 0
        if fp8_table:
            q = (v / scale).to(FP8)
            for s in range(parts):
                out[base + f"shard_{s}.weight"] = q[s * rows // parts:(s + 1) * rows // parts].contiguous()
            out[base + "weight_scale"] = torch.tensor([scale], dtype=torch.bfloat16)
            hf_sd[k] = q.float() * float(torch.tensor(scale, dtype=torch.bfloat16))
        else:
            for s in range(parts):
                out[base + f"shard_{s}.weight"] = v[s * rows // parts:(s + 1) * rows // parts].to(torch.bfloat16)
            hf_sd[k] = v.to(torch.bfloat16).float()
    # MTP tensors (not in HF): random, same scale rules
    g = torch.Generator().manual_seed(5)
    lay = {k[len("model.layers.3."):]: v for k, v in sd.items() if k.startswith("model.layers.3.")}
    mtp = {}
    for k, v in lay.items():
        if "mlp.experts." in k:
            continue
        mtp["mtp.layers.0." + k] = (v * 0 + torch.randn(v.shape, generator=g) * (v.float().std() if v.dim() > 1 else 0.2)).to(torch.bfloat16)
    for e in range(E):
        for nm, shp in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
            w = torch.randn(shp, generator=g) / math.sqrt(shp[1])
            q, sc = quant_fp8_blocks(w)
            mtp[f"mtp.layers.0.mlp.experts.{e}.{nm}.weight"], mtp[f"mtp.layers.0.mlp.experts.{e}.{nm}.weight_scale_inv"] = q, sc
    hc = cfg["hc_count"]
    mtp["mtp.fc_embedding.weight"] = (torch.randn(H, H, generator=g) / math.sqrt(H)).to(torch.bfloat16)
    mtp["mtp.fc_hidden.weight"] = (torch.randn(H, H, generator=g) / math.sqrt(H)).to(torch.bfloat16)
    mtp["mtp.pre_fc_norm_embedding.weight"] = (0.2 * torch.randn(H, generator=g)).to(torch.bfloat16)
    mtp["mtp.pre_fc_norm_hidden.weight"] = (0.2 * torch.randn(hc * H, generator=g)).to(torch.bfloat16)
    for k, v in sd.items():
        if k.startswith("model.hyper_connection_mixer."):
            mtp["mtp.hyper_connection_mixer." + k[len("model.hyper_connection_mixer."):]] = (torch.randn(v.shape, generator=g) * (v.float().std() + 1e-3)).to(torch.bfloat16)
    out.update(mtp)
    # layer tensors that are NOT per-expert must be contiguous
    out = {k: v.contiguous() for k, v in out.items()}
    names = list(out)
    save_file(out, os.path.join(d, "model.safetensors"))
    cj = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
          "text_config": {**cfg, "model_type": "qwen4_moe_text"}}
    json.dump(cj, open(os.path.join(d, "config.json"), "w"), indent=1)
    return hf_sd, mtp


def cmp(name, a, b, tol):
    a, b = a.float(), b.float()
    err = (a - b).abs().max().item()
    ref = b.abs().max().item() + 1e-12
    rel = err / ref
    ok = rel < tol
    print(f"  {'OK ' if ok else 'BAD'} {name:28s} maxabs {err:.3e}  rel {rel:.3e}  (|ref|max {ref:.3g})")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/tmp/q4tiny")
    ap.add_argument("--T", type=int, default=70)
    ap.add_argument("--bf16-weights-exp", action="store_true", help="bf16 experts instead of FP8 blocks")
    a = ap.parse_args()
    import transformers
    from transformers import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    torch.set_num_threads(16)
    cfg = tiny_cfg()
    hfcfg = Qwen4MoeTextConfig(**cfg)
    hfcfg._attn_implementation = "eager"
    model = M.Qwen4MoeForCausalLM(hfcfg).float().eval()
    randomise(model)
    print("transformers", transformers.__version__, "| params", sum(p.numel() for p in model.parameters()))
    hf_sd, mtp = export_ckpt(model, cfg, a.dir, fp8_experts=not a.bf16_weights_exp)
    missing = model.load_state_dict(hf_sd, strict=False)
    print("load into HF: missing", missing.missing_keys[:5], "unexpected", missing.unexpected_keys[:5])

    T = a.T
    g = torch.Generator().manual_seed(2)
    ids = torch.randint(0, cfg["vocab_size"], (T,), generator=g)
    for p in (5, 6, 30, 31, 55):  # eos tokens: exercise the n-gram context cut
        ids[p] = cfg["eos_token_id"]
    ids[40:44] = ids[10:14]  # repeated n-grams
    caps = {}
    hooks = []
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(lambda m, inp, out, i=i: caps.__setitem__(f"L{i}.res_out", out[0].detach() if isinstance(out, tuple) else out.detach())))
    hooks.append(model.model.hyper_connection_mixer.register_forward_hook(lambda m, inp, out: caps.__setitem__("final_hidden", out.detach())))
    routers = {}
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.gate.register_forward_hook(lambda m, inp, out, i=i: routers.__setitem__(i, (out[2].detach(), out[1].detach()))))
    with torch.no_grad():
        o = model(input_ids=ids[None], use_cache=False)
    logits_hf = o.logits[0]
    for h in hooks:
        h.remove()

    ref = R.Qwen4Ref(a.dir)
    mut = os.environ.get("QWEN4_MUTATE", "")  # sensitivity check: deliberately break one component, the check must FAIL
    if mut == "ple":
        ref.ple = lambda res, ids_, i: torch.zeros_like(res)
    elif mut in ("dense", "notail"):
        orig = ref.indexer_select

        def broken(x, i, cos, sin, pre="self_attn."):
            m, sc = orig(x, i, cos, sin, pre)
            if mut == "dense":
                return torch.tril(torch.ones_like(m)), sc
            t = torch.arange(m.shape[0])
            tail0 = (t + 1) // 4 * 4
            tailm = (t[None, :] >= tail0[:, None]) & (t[None, :] <= t[:, None])
            return m & ~tailm, sc
        ref.indexer_select = broken
    elif mut == "eos":
        ref.eos = 0
    cap = ref.forward(ids, want_logits=0, mtp=True, verbose=False)

    ok = True
    print("per-layer residual stream (HF vs reference):")
    for i in range(cfg["num_hidden_layers"]):
        ok &= cmp(f"L{i}.res_out", cap[f"L{i}.res_out"], caps[f"L{i}.res_out"].reshape(T, -1), 2e-4)
        same = (cap[f"L{i}.router_idx"].sort(-1).values == routers[i][0].sort(-1).values).float().mean().item()
        print(f"      router top-k set agreement {same:.4f}")
        ok &= same > 0.995
    ok &= cmp("final_hidden", cap["final_hidden"], caps["final_hidden"].reshape(T, -1), 2e-4)
    ok &= cmp("logits", cap["logits"], logits_hf, 2e-4)
    print("QSA visible-fraction per query (layer 3), min over last queries:", cap["L3.qsa_mask_frac"][-8:].tolist())
    assert cap["L3.qsa_mask_frac"][-1] < 0.9, "sparse path not exercised"

    # MTP: run HF layer 3 modules (weights replaced by mtp.layers.0) on my MTP input stream
    print("MTP layer (HF decoder layer + HF mixer on the reference MTP input stream):")
    msd = {k[len("mtp.layers.0."):]: v for k, v in mtp.items() if k.startswith("mtp.layers.0.") and ".experts." not in k}
    layer = model.model.layers[3]
    # reload non-expert + expert weights of the MTP layer into the HF layer
    sd3 = {k: v.float() for k, v in msd.items()}
    E, I = cfg["num_experts"], cfg["moe_intermediate_size"]
    gu = torch.zeros(E, 2 * I, cfg["hidden_size"])
    dn = torch.zeros(E, cfg["hidden_size"], I)
    ck = R.Ckpt(a.dir)
    for e in range(E):
        gu[e, :I] = ck.get(f"mtp.layers.0.mlp.experts.{e}.gate_proj.weight")
        gu[e, I:] = ck.get(f"mtp.layers.0.mlp.experts.{e}.up_proj.weight")
        dn[e] = ck.get(f"mtp.layers.0.mlp.experts.{e}.down_proj.weight")
    sd3["mlp.experts.gate_up_proj"], sd3["mlp.experts.down_proj"] = gu, dn
    layer.load_state_dict(sd3, strict=False)
    mixer = model.model.hyper_connection_mixer
    for k in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"):
        dict(mixer.named_parameters())[k].data.copy_(ck.get("mtp.hyper_connection_mixer." + k))
    # my MTP input stream
    H, hc = cfg["hidden_size"], cfg["hc_count"]
    p = "mtp."
    e_ = R.rms1p(ref.embed(ids[1:]), ck.get(p + "pre_fc_norm_embedding.weight"), 1e-6) @ ck.get(p + "fc_embedding.weight").T
    h_ = R.rms1p(cap["res_final"][:-1], ck.get(p + "pre_fc_norm_hidden.weight"), 1e-6, H).reshape(T - 1, hc, H) @ ck.get(p + "fc_hidden.weight").T
    res0 = (e_[:, None, :] + h_).flatten(1)
    with torch.no_grad():
        pos = torch.arange(T - 1)[None]
        cos, sin = model.model.rotary_emb(res0[None], pos)
        cm = M.create_compression_mask(config=hfcfg, inputs_embeds=res0[None], attention_mask=None, cache=None)
        out_hf = layer(res0[None], position_embeddings=(cos, sin), attention_mask=cm, conv_mask=None, cache=None, ple_input_ids=None)
        out_hf = out_hf[0] if isinstance(out_hf, tuple) else out_hf
        fin_hf = mixer(out_hf)
    ok &= cmp("mtp.res (after layer)", cap["mtp.res"], out_hf.reshape(T - 1, -1), 2e-4)
    lm = ref.W("lm_head.weight")
    ok &= cmp("mtp.logits", cap["mtp.logits"], fin_hf[0] @ lm.T, 2e-4)

    # PLE n-gram ids vs HF module
    ng = model.model.layers[1].ple.ple_embedding
    with torch.no_grad():
        # HF forward of the id hashing: reproduce through its internal path
        hist = torch.cat([ids.new_full((cfg["ngram_size"] - 1,), cfg["eos_token_id"]), ids])[None]
        shifted = [ng._shift_right_ignore_eos(hist, s) for s in range(cfg["ngram_size"])]
        blocks = []
        for n_ in range(2, cfg["ngram_size"] + 1):
            s0 = (n_ - 2) * cfg["heads_per_ngram"]
            e0 = s0 + cfg["heads_per_ngram"]
            mixed = shifted[0] * ng.layer_multipliers[0]
            for q in range(1, n_):
                mixed = torch.bitwise_xor(mixed, shifted[q] * ng.layer_multipliers[q])
            blocks.append(torch.remainder(mixed.unsqueeze(-1), ng.ngram_heads_vocab_sizes[s0:e0].view(1, 1, -1)) + ng.ngram_heads_offsets[s0:e0].view(1, 1, -1))
        hf_ids = torch.cat(blocks, -1)[0, -T:]
    mine = ref.ngram_ids(ids, 1)
    same = bool((mine == hf_ids).all())
    print(f"  {'OK ' if same else 'BAD'} n-gram row ids identical to HF ({mine.numel()} ids)")
    ok &= same
    print("ALL OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

# Qwen3.8-Flash-Next (`qwen4_exp`) on inf2.48xlarge: Stage 0 design

Target: `Qwen/Qwen3.8-Flash-Next-FP8` (text path; vision tower skipped) on one inf2.48xlarge: 12 Inferentia2 chips =
24 NeuronCore-v2, 32 GB HBM per chip = **16 GiB per core** (the same per-core budget as trn1), 192 vCPU, 768 GiB host
RAM, chips on a NeuronLink ring. Region ap-southeast-2 (spot, AZ 2b).

Sources read for this note: the checkpoint's `config.json`, `model.safetensors.index.json` and every safetensors header
(HTTP range requests, both the FP8 and the bf16 repos); transformers 5.24 `models/qwen4_exp/modeling_qwen4_exp.py`
(class-by-class AST diff against the `qwen4_moe` module used for the in-tree Qwen4-35B-A3B work);
`docs/QWEN4_MODEL_MATH.md` and `runtime/tools/qwen4_ref.py` on `main`; the nmoe gap analysis on .229
(`docs/qwen38_flash_next_support.md`); this branch's Neuron docs (qwen35-moe, qwen397, inkling, GLM53, build pinning).

## 1. What the model is

`qwen4_exp` is the **same architecture as `qwen4_moe` (Qwen4-35B-A3B), scaled up**. Every math-bearing HF class
(`GatedResidual`, `PLELayer`, `NGramEmbedding`, `TopKRouter`, `SparseMoeBlock`, `RMSNorm`, `RMSNormGated`,
`DecoderLayer`) is identical after renaming; `GatedDeltaNet`, `QSAIndexer` and `Attention` differ only in the cache /
mask plumbing of two transformers versions (rewritten selection helpers, no change in the formulas). So
`docs/QWEN4_MODEL_MATH.md` (main) is the math spec for this model too, with the dimensions below, and
`runtime/tools/qwen4_ref.py` (main, lazy FP8 reader, config-driven) is the starting point of the CPU reference. The
equivalence of the rewritten indexer selection is to be checked numerically in Stage 2 (tiny random `qwen4_exp`
model vs `qwen4_ref.py`, as `qwen4_ref_check.py` did for `qwen4_moe`).

Correction to the brief: routing is **top-10 of 512** (config `num_experts_per_tok: 10`), not top-8.

### 1.1 Config delta (text_config; every other field equal)

| field | qwen4_moe (35B-A3B) | **qwen4_exp (Flash-Next)** |
|---|---|---|
| hidden_size | 2048 | **2560** (HC residual 4 x 2560 = 10240) |
| layers | 40 = 10 x (3 DeltaNet + 1 QSA) | **48 = 12 x (3 + 1)**: 36 DeltaNet, 12 QSA (layers 3, 7, ..., 47) |
| num_attention_heads / kv / head_dim | 16 / 2 / 256 | **24** / 2 / 256 (q_proj [12288, 2560] = 24 x (256 q + 256 gate)) |
| linear_num_value_heads (key heads 16, dim 128) | 32 | **48** (3 V heads per key head) |
| num_experts / top-k | 256 / 8 | **512 / 10** |
| moe / shared intermediate | 512 / 512 | **640 / 640** (5 FP8 blocks of 128) |
| hc_lowrank | 256 | **320** |
| ple_embed_dim | 2048 (16 heads x 128) | **2560 (16 heads x 160)** |
| ngram_vocab_size_base / divisor | 10 M / 512 | **20 M / 128** -> 16 heads x ~20 M primes = 320,001,536 rows |
| max_position_embeddings | 1,048,576 | 262,144 |
| unchanged | indexer 4 q heads / 1 k head / dim 128 / ratio 4 / budget 2048; rotary 64 of 256, theta 1e7, mrope [11,11,10] interleaved; DeltaNet conv 4, sigmoid output gate, ssm fp32; PLE at `ple_layer_ids=[2]` (1-based -> layer index 1), conv k=4 dilation 3; MTP 1 hybrid QSA+MoE layer, shared embed/lm_head; vocab 248320; eos 248044; no `model.norm` (final HC mixer) |

### 1.2 Checkpoint (FP8 repo, 131 files, 185.5 GB)

Only routed experts and the n-gram table are FP8; everything else bf16 (same policy as the 35B).

| group | dtype / shape | bytes |
|---|---|---|
| routed experts (48 x 512) | gate/up F8_E4M3 [640, 2560], down [2560, 640]; `weight_scale_inv` **BF16** [5, 20] / [20, 5] (35B: F32) - 128x128 blocks, multiply | 120.8 GB |
| n-gram table (layer 1) | 128 shards F8_E4M3 [2,500,012, 160], one global BF16 `weight_scale` | 51.2 GB |
| DeltaNet x36 | `in_proj_qkv` [10240, 2560] (q 2048, k 2048, v 6144), `in_proj_z` [6144, 2560], `in_proj_a/b` [48, 2560], `conv1d` [10240, 1, 4], `out_proj` [2560, 6144], `A_log`/`dt_bias` [48], `norm` [128] | 4.17 GB bf16 |
| QSA x12 | `q_proj` [12288, 2560], `k/v_proj` [512, 2560], `o_proj` [2560, 6144], `q/k_norm` [256], `indexer.index_qk_proj` [640, 2560], `q/k_layernorm` [128] | 1.23 GB |
| HC x96 + final mixer | `hc_norm` [10240], `input_mix_weight_down` [320, 10240], `up` [10240, 320], `block_inject_weight` [4, 10240] | 1.27 GB |
| MoE non-expert | router `mlp.gate` [512, 2560], shared expert 640, `shared_expert_gate` [1, 2560] | 0.60 GB |
| PLE layer | `key_proj` [10240, 2560], `value_proj` [2560, 2560], `norm_{key,query,conv}` [10240], `conv1d` [10240, 1, 4] | 0.07 GB |
| embed / lm_head | bf16 [248320, 2560] each, untied | 1.27 GB each |
| MTP (`mtp.*`) | one QSA layer + 512 FP8 experts + HC + `fc_embedding`/`fc_hidden` [2560, 2560] | 2.7 GB |
| vision (`model.visual.*`) | skipped | 0.9 GB |

Parameter check: experts 48 x 512 x 3 x 640 x 2560 = 120.8 B, rest ~4.7 B -> 125 B "main"; table 320 M x 160 = 51.2 B.

## 2. Delta vs the existing Neuron Qwen3.5-MoE path (`qwen35_graphs.py`, `qwen35_model.cpp`)

| area | Qwen3.5-MoE on Neuron (35B / 397B) | qwen4_exp | consequence |
|---|---|---|---|
| residual | 1 stream, pre-RMSNorm per sub-block, final `model.norm` | **4 streams (10240 wide), HC mix before and HC combine after every sub-block, final HC mixer** | every sub-block graph gets a new prologue (norm 10240 + GEMV 10240->320 + silu + GEMV 320->10240 + sigmoid + stream mean + inject 10240->4) and epilogue (`res += y * inj`); the residual buffer on device becomes [T, 10240] |
| DeltaNet | 16 K / 32 or 64 V heads, **silu** gate | 16 K / 48 V (3 per K head), **sigmoid** gate, all bf16 | head-mapping generalisation (V heads per rank not a multiple of the K grouping at TP=24) + gate activation flag |
| full attention | dense GQA with output gate | same projections + **QSA indexer** (4 x 128 q, 1 x 128 k, groups of 4 tokens, top-512 groups = 2048-token budget) | dense below 2051 tokens = existing GQA graph (with 24 heads); sparse path new |
| MoE | 128/512 experts top-8/10, softmax renorm, shared expert sigmoid gate | 512 top-10, inter 640, same routing math | same graph family; inter 640 does not split by 24 (pad to 648, 27 rows/rank) |
| quantisation | weights requantised from bf16 to per-row FP8 by `qwen35_prepare` | experts are **already FP8 (OCP e4m3fn, max 448) with 128x128 bf16 block scales** | dequant per block -> requant per row with the trn 240 rule (224 convention, `glm_repack.py --fp8-scale`); dense parts stay bf16 (checkpoint is bf16) or optional per-row FP8 |
| embedding | host table | host table **+ PLE n-gram table (51.2 GB FP8, host)**: hash + 16-row gather on host, device gets [T, 2560] | new host stage + a PLE graph (key/value proj, gate, dilated conv with 9-row state) at layer 1 |
| MTP | 1 dense-attn + MoE layer (397B/REAP MTP work) | 1 hybrid QSA + MoE layer on the 4-stream state | reuse MTP plumbing; draft graph is a trunk QSA layer + mixer |
| state | DeltaNet conv/rec state, KV pages | + PLE conv window (9 x 10240) and 2 token ids, + indexer compressed keys (128 per 4 tokens) and open-group raw keys | new state tensors |

## 3. Memory plan for inf2.48xlarge (TP = 24, one rank per NeuronCore)

**Decision: TP = 24, experts split along the intermediate axis (ETP = 24, EP = 1)**, as for the 397B on trn1 (see
docs/neuron-qwen397.md section 2 for why ETP over EP on Neuron: one static NEFF for every rank, no data-dependent load,
only all-reduces). Mapping:

* **QSA**: 24 Q heads -> exactly 1 per rank (q + its gate rows, 512 x 2560). KV heads (2) replicated: rank r holds KV
  head `r // 12` and its own paged K|V cache. The indexer (640 x 2560, 4 q heads + 1 k head) is replicated and computed
  redundantly on every rank from the replicated residual, so every rank selects the same groups without a collective
  (requires bit-identical indexer math on all ranks: same NEFF, same inputs, deterministic top-k - to verify).
* **DeltaNet**: 48 V heads -> 2 per rank; V heads 3k..3k+2 share key head k, so a rank's two V heads can straddle two key
  heads (rank 1: V 2, 3 -> K 0, 1). Uniform shape: every rank carries one q/k pair per V head (hk = 2, duplicated where
  both V heads share a key head): qkv rows 2 x 256 + 256 = 768, z 256, out_proj [2560, 256]. Recurrent state 2 x 128 x
  128 fp32 per layer per sequence.
* **MoE**: router [512, 2560] replicated (top-10 identical on all ranks). 640 does not divide by 24, and no EP degree
  that 24 allows divides 512, so the routed intermediate is padded with zero rows (exact): **640 -> 768 = 32 rows per
  rank**, which is the per-rank width (EIl = 32) the existing NKI dynamic-MoE kernels were written for (397B, TP=32),
  at +20 % expert bytes; 648 (27 rows) is the minimum pad if the XLA `moe_routed` path is used instead. Shared expert
  padded the same way. `down` row-parallel + one all-reduce.
* **HC**: residual [T, 10240] replicated on all ranks; HC weights replicated (section 5.1 for the cost).
* `out_proj` / `o_proj` / expert down / shared down are row-parallel: **2 all-reduces of [T, 2560] per layer = 96 per
  token** (the PLE layer is replicated, no collective).
* `lm_head` by vocab rows: 248320 / 24 = 10346.7 -> 10347 rows per rank (pad 8 rows), host concatenates.
* Embedding table and n-gram table: host RAM.

Per core (computed from the safetensors shapes; to be replaced by `qwen35_budget.py`-style exact numbers in Stage 3):

| item | per core |
|---|---|
| routed experts, 48 layers (fp8 codes + f32 row scales, 512 x 3 x 32 x 2560; pad 768) | 126.0 MB/layer, **6.05 GB** (5.10 GB at pad 648) |
| HC, 96 + final mixer (bf16, replicated) | 26.4 MB/layer, **1.28 GB** |
| DeltaNet x36 (bf16) | 6.6 MB/layer, 0.24 GB |
| QSA x12 (bf16, incl. indexer replica) | 9.8 MB/layer, 0.12 GB |
| routers (bf16) + shared experts | 0.14 GB |
| lm_head shard (bf16) + PLE projections (replicated) | 0.05 + 0.07 GB |
| **weights total** | **7.40 GiB** (6.52 at pad 648; +0.2 GiB MTP) |
| KV: 1 KV head x (K+V) bf16 x 12 layers = 12.3 KB/token, + indexer keys 0.8 KB/token | 64k ctx 0.80 GiB, **256k ctx 3.19 GiB** |
| DeltaNet state per sequence (2 V heads x 36 layers) | 5.1 MB |
| **total, 1 x 256k sequence** | **~10.6 GiB of 16** (leaves ~5 GiB for NEFF scratch/IO and more sequences / MTP) |

Host: n-gram table 51.2 GB + embeddings 1.3 GB in RAM (768 GiB available); expert repack output ~123 GB on the root
EBS (1 TB). Per-token PLE gather: 16 rows x 160 B = 2.5 KB/token (a 2048-token prefill: 5 MB H2D) - negligible.

Fallback if TP=24 collectives on the inf2 ring turn out expensive: TP=12 on 12 of the 24 cores (a rank is one
NeuronCore to libnrt): experts at pad 648 = 10.2 GB + HC 1.28 + rest ~0.8 = ~12.3 GB/core, fits only with a short KV
pool and wastes half the chip compute. TP=8 does not fit (15.3 GB of experts). **TP=24 is the design point.**

## 4. Op inventory (what this branch already has on Neuron)

Model graphs here are torch-neuronx/XLA traces compiled by neuronx-cc (+ a few NKI kernels). The repo's own NEFF
generator (`tools/tile_ir.py`, `lift_hip.py`, `neff_emit.py`, docs/neff-codegen.md) only emits the matmul path and some
synthesised streams; vector-engine lowering and attention are not done, and no model graph uses it. **This port goes
through the `qwen35_graphs.py` / `qwen35_prepare.py` / `qwen35_model.cpp` path** (Qwen3.5 35B at TP=2, 397B at TP=32),
with pieces lifted from the GLM-5.3 path (`glm_graphs.py`: mHC, sparse-MLA indexer, sigmoid-gated KDA norm).

| op | existing (file: symbol) | gap for qwen4_exp | effort |
|---|---|---|---|
| DeltaNet decode / prefill | `qwen35_graphs.gdn_block`, `gdn_chunks2` (chunk 128; validated 35B, 397B) | `Geo.set_parallel` rejects 48 V / 16 K at TP=24 (3 V per K, a rank's 2 V heads straddle K heads): duplicate q/k rows per V head at prepare time (hk = hl = 2); re-validate chunked form with new counts | S-M |
| DeltaNet gated norm | `gdn_block` uses `z * sigmoid(z)` (silu) | config switch to `sigmoid(z)` (`glm_graphs.kda_block` already does sigmoid) | S |
| conv1d k=4 + state, l2norm, fp32 state | `gdn_block` (unrolled taps, `cstate`) | none | - |
| gated GQA (q + gate, q/k norm, rotary 64/256, theta 1e7, paged bf16 or fp8 KV) | `gqa_block`, `gqa_fp8` | 24 heads -> hq = 1 per rank, KV head replicated x12 (`kv_of`) - fits as is; norm is `(1+w)` form (check the qwen35 convention matches) | S |
| QSA indexer + top-512-group selection + sparse attention | partial precedent `glm_graphs.mla_block` + `topk_mask` (selection as a mask over all keys, no gather, pooled LayerNorm keys, no RoPE on indexer) | **new**: mean-pooled groups of 4 indexer keys + `(1+w)` RMSNorm + RoPE at group start, ReLU-sum score, top-512 groups by rank (device `torch.topk` gives non-finite rows on trn1, 397B 8.4 -> use the rank/tournament selection already used for routing), open-tail quirk, then masked attention (first) or gathered-page attention (later). Dense is exact below 2051 tokens | L |
| hyper-connections (4 streams) | `glm_graphs.hyper_pre/hyper_post` (Sinkhorn mHC - a different formula); `qwen35_model.cpp` has a `streams` field fixed at 1 | **new** prologue/epilogue in the qwen35 `sublayer` (section 2 formulas; no Sinkhorn), residual [T, 10240] on device, final mixer in the head graph | M |
| MoE router softmax top-10 renorm | `qwen35_graphs.route` (`ROUTE=rank` avoids device topk), E=512 k=10 built for 397B | none | - |
| shared expert + sigmoid gate | `moe_block` | pad 640 -> 768 | S |
| FP8 routed experts | `moe_routed` (XLA), NKI `nki_moe_dyn.moe_dyn9/moe_row9`, `nki_moe` | NKI kernels hard-code H = 4096 (`nki_moe_dyn.py:29`) -> generalise to 2560 (20 x 128 K tiles); per-rank 32 rows matches | M |
| FP8 block -> per-row requant, trn max 240 | `glm_repack` (`block_scales`, `--fp8-scale`, 224 max code), `tools_patch_fp8_hlo.py`, `UNSAFE_FP8FNCAST` | source is e4m3fn (max 448) x bf16 block scale: dequant -> per-row requant at 224; measure the extra error (GLM: ~+2.6 % rel) and keep bf16 experts as a fallback check | S |
| host embedding | `qwen35_model.cpp map_embedding/fill_token` | none | - |
| PLE: n-gram hash + gather | none on Neuron; exact CPU formulas in `qwen4_ref.py` (main) and `runtime/qwen4/tests/qwen4_ngram_ref_check.py` | **new** host stage in the backend (hash of last 2 tokens, 16 rows x 160 B from the mmap'd table, one scale) | S-M |
| PLE layer (key/value proj, gate, dilated causal conv k4 d3, 9-row state) | no dilated conv anywhere | **new** small graph or prologue of layer 1; conv state = new per-sequence state | M |
| MTP (1 QSA + MoE layer on 4 streams) | `mtp_block`, `mtp_chain_block`, `qwen35_prepare --mtp`, `BEHEMOTH_NEURON_MTP_DIR` | remap to QSA + HC; k = 1 only (k >= 2 lost on the 35B) | S-M |
| multi-core TP | in-graph `xm.all_reduce` (`AR_BF16`), 2 per layer, TP=2 and TP=32 on trn1 | **never run on inf2**; compile target hard-coded `--target trn1` (`qwen35_graphs.py:1688`, `trace_model.py:743`) -> make it a flag; 24-core ring latency unmeasured | S + measure |
| serving | `neuron_server` (`runtime/src/server.cpp` + `neuron/cpp/neuron_engine.cpp`), `Backend` in `neuron_model.hpp`, chosen by prepared-dir detection (`neuron_model.cpp`) | extend `qwen35_model.cpp` (streams, PLE state + host gather, indexer cache) or a new `qwen4x_model.cpp` beside it | M-L |

SDK pin (`neuron/requirements-neuron-build.txt`, docs/neuron-build-pinning.md): neuronx-cc 2.26.6360.0, torch-neuronx
2.9.0.2.15, torch-xla 2.9.0, torch 2.9.1, nki 0.5.0, neuronx-distributed 0.19, runtime/collectives 2.33.10.0, dkms
2.29.0.0. The newest Sydney Neuron DLAMI is `ami-0fac1ab96d92cae78` (Ubuntu 24.04, 20260126); the 397B run used
`ami-0231f8b9dcafcd361` (Ubuntu 22.04, 20260115) and installed the pinned set over the AMI's older stack - do the same.

## 5. Feasibility, risks, effort

**Verdict: feasible on one inf2.48xlarge at TP=24, FP8 routed experts, bf16 everything else, full 256k context, with
~5 GiB/core headroom.** The math is already pinned down and reference-checked for the 35B sibling, and the Neuron
Qwen3.5 path covers most of the per-layer compute (DeltaNet, gated GQA, 512-expert top-10 MoE, MTP, TP=32 sharding).
New work is the 4-stream HC wrapping, the QSA indexer/sparse path, PLE (host gather + dilated conv graph), the
geometry generalisations (3 V heads per K head, intermediate 640, H = 2560 in the NKI MoE kernels), and the inf2 target.

Risks, in order:

1. **AWS quota (blocks Stage 1)**: ap-southeast-2 "All Inf Spot Instance Requests" (L-B5D1601B) is **32 vCPU**;
   inf2.48xlarge needs **192**. "Running On-Demand Inf instances" is 8 vCPU. A spot launch will fail with
   MaxSpotInstanceCountExceeded until the spot quota is raised to >= 192 (adjustable; a request went through at 32 on
   2026-11-08). Spot price in 2b: $4.17-4.31/h over the last day (2a: $16.88).
2. **inf2 never used by this repo**: compile target, FP8 (IEEE e4m3 max 240 like trn1 - to confirm on inf2), NEFF
   portability trn1 <-> inf2, and 24-core collective latency on the ring (397B on the trn1 torus: 10 us per 16 KiB
   all-reduce over 32 cores in nccom-test, 44-76 us in-graph). Stage 1 measures all of these.
3. **HC weights are replicated and read every token**: 1.27 GB/core/token in bf16, ~2/3 of decode bytes. Correct
   first; later levers: FP8 HC weights (quality to be measured) or column-sharding the 4 streams with one small extra
   reduction.
4. **Indexer top-k on device**: top-512 of up to 65k groups; device `torch.topk` is unreliable on trn1 (397B 8.4), so
   selection must use the rank/threshold formulation; and all 24 ranks must select bit-identically (replicated compute).
5. Requantising the FP8 experts to the 240 range adds error on top of the checkpoint's own FP8 (GLM: +2.6 % rel L2);
   validate per layer against the bf16-dequantised reference.
6. Weights are 185 GB, so the CPU reference (Stage 2) runs on the instance itself (local disk has 49 GB free, .229 15 GB);
   `qwen4_ref.py`'s lazy reader only touches the selected experts, and the instance has 768 GiB RAM.

Effort (agent wall time, excluding queueing for capacity):

| stage | work | estimate | instance hours |
|---|---|---|---|
| 1 | spot launch, pinned SDK, build `neuron_server`, run an existing small path (e.g. Qwen3.5-0.8B / 35B-REAP graphs recompiled with `--target inf2`), nccom-test 2..24 cores, FP8 probe | 0.5 day | 2-4 h |
| 2 | adapt `qwen4_ref.py` (dims, BF16 block scales), random-weight check vs HF `qwen4_exp`, real-weight per-layer dump on the instance CPU | 1 day | 3-5 h (incl. 185 GB download) |
| 3 | prepare (requant/shard/pad), graphs: MoE+shared, DeltaNet, HC, QSA dense then sparse, PLE; backend; coherent text | 6-10 days | 20-40 h |
| 4 | MTP k=1, long context, serving on `--host 0.0.0.0 --port 1337`, segment NEFFs, throughput | 3-5 days | 10-20 h |

Throughput guess (not a promise): the 397B on trn1 TP=32 reached 28.6 ms/token with 4-layer segment NEFFs at ~1 GB/token
/core; this model reads ~2 GB/token/core (HC-heavy) over 48 layers -> 30-50 ms/token single stream before HC levers.

## 6. Status log

**Stage 0, 2026-12-12**: config, index and all safetensors headers read (FP8 and bf16 repos); HF `qwen4_exp` vs
`qwen4_moe` class diff; memory plan and op inventory above. No instance launched. Blocker for Stage 1: Inf spot vCPU
quota 32 < 192 in ap-southeast-2.

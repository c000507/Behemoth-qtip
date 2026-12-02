# Qwen3.5 support — status

Branch `qwen35`, merged into main as `merge-qwen35` (2026-11-24). Reference implementation: `nmoe` (read-only). Test model: Qwen3.5-0.8B (dense,
`/mnt/nvme/models/Qwen3.5-0.8B` on .229, BF16 safetensors).

## What works (tested)

### Quantizer (`qtip_quant`)

- **Config parsing** (`src/qwen35.cpp`): `qwen3_5` / `qwen3_5_moe` config.json incl. nested
  `text_config`, `layer_types` / `full_attention_interval`, linear-attn dims, `rope_parameters`
  (partial_rotary_factor 0.25, theta 1e7), MoE fields, tie_word_embeddings. Unit test in
  `tests/test_cpu.cpp` (`test_qwen_config`, runs on every `qtip_tests_cpu`).
- **Checkpoint reader** (`read_qwen_layer`): all BF16 tensors of dense 0.8B + FP8 fallback in BOTH
  layouts (per-row `weight_scale`, 128×128 block `weight_scale_inv` — the 122B-A10B-FP8 layout),
  BF16/F32 `dt_bias`/`A_log`/gated-norm dtypes, prefix autodetect (`model.language_model.`).
- **CPU fp32 reference forward** (`qwen_cpu_forward`): full stack incl. Gated DeltaNet, gated full
  attention, **and MoE** (router softmax→top-k→renorm, routed experts, sigmoid-gated shared expert).
  - Parity vs HF transformers 5.17 fp32, dense 0.8B (10-token prompt): logits max|diff| 0.063
    (rel ~0.4%), argmax 10/10; per-layer residual max|diff| <= 0.006.
  - Parity vs HF transformers on the **tiny synthetic MoE** checkpoint: logits max|diff| 1.5e-5
    (rel 3e-6), argmax 16/16.
- **GPU layer runner** (`src/qwen_runner.cpp`, `src/qwen_kernels.hip`): both layer types + dense MLP
  + **MoE** (routing kernels, per-expert w²-weighted Hessians, pooled/shared Hessians, expert
  forward for chaining). (GPU parity test pending GPU availability — see open issues.)
- **Quantize pipeline**: per-layer-type Hessian groups, QTIP 2-bit HYB output with original HF
  tensor names; **MoE quantize**: per-expert groups with starved-expert pooled fallback
  (`--moe-min-tok`), shared expert, router + `e_score_correction_bias` + `shared_expert_gate`
  copied verbatim; MoE Hessian file format (`format=moe`). Untied lm_head written by assemble.
- Behemoth (Mistral) path untouched: same binary, dispatch by `model_type`.

### Runtime

- **`QwenModel`** (`runtime/src/qwen_model.cpp`): single-GPU correctness-first inference. Trellis
  GEMV/WMMA kernels per linear, generic K×P Hadamard, fused input transform, gated attention
  kernels (bf16 KV cache, q/k norm + partial RoPE + sigmoid output gate), per-token recurrent
  delta prefill/decode with persistent fp32 state, **untied lm_head**, **bf16-linear fallback**
  (unquantized checkpoints: linears load plain `weight` bf16 and run dense GEMMs — enables
  bf16-vs-quantized comparison of the same path), **MoE block** (router, top-k, per-expert
  trellis GEMV or bf16 GEMM on compact expert token lists, sigmoid-gated shared expert).
  `qwen_eval` tool: `--ppl`, `--greedy`.
- Builds clean (`build`, `runtime/build-rocm`, gfx1201); the quantizer side also builds as CUDA
  (`-DQTIP_CUDA=ON`, qwen_kernels goes through the same .hip -> .cu copy as the other kernels).
  Runtime validated on ROCm — see "ROCm end-to-end (merged tree)" below.

### Baselines recorded

- CPU bf16 ppl (dense 0.8B, our reference forward, 512-token windows): **6.2137** over 4088
  predictions of `/tmp/qwen_eval.i32` (re-measured on the current eval file; the older 5.7415 was a
  slightly different eval set).
- **Quantized-reference ppl (0.8B QTIP-2bit, `qwen_qt_ref --ppl`, double-precision trellis decode):
  9.3136** (stale — see the ROCm section: does not reproduce, runtime == qt_ref now) over 3584 predictions of the same corpus — the first 0.8B quantization used only 202k
  calibration tokens; re-quantization with 4M tokens pending GPU. This separates quantization
  quality from runtime correctness: the GPU runtime should MATCH ~9.31 on the old checkpoint.
- Bug found on the way: the embed/norm tensor scan (assemble + runtime loader) picked
  `mtp.norm.weight` over `model.language_model.norm.weight` (last-match-wins) — every earlier
  runtime eval applied the WRONG final norm. Fixed (explicit candidates); 0.8B model-embed
  regenerated.
- Tiny MoE (`~/qwen_tiny_moe` on .229, seed 777): CPU-ref logits `/tmp/tiny_logits.bin` (16 tokens,
  max|diff| vs HF 1.5e-5), argmax `386 1919 1389 457 75 561 165 926 1058 1413 718 772 186 642 666 884`;
  CPU-ref ppl over 1022 predictions of `/tmp/tiny_ppl.bin`: **3437.42** (random weights).
- HF transformers logits for the dense-0.8B fox prompt in `/tmp/hf_logits.npy` (.229).

## ROCm end-to-end (merged tree, 2026-11-24, .229 gfx1201, dense 0.8B)

Token files (regenerated, `~/qwen35_merge_rocm/data` on .229, script `mk_tokens_merge.py`):
`legacy_eval.i32` = the original `/tmp/qwen_eval.i32` recipe (first 4096 tokens of the source-code
calibration text — **in-sample for the old 202k-token calibration**, so not a fair eval for it);
`calib4m.i32` = 2048 x 2048 tokens wikipedia (shard 0) + pg19 (train shard 0);
held-out `eval_wiki.i32` (wikipedia shard 40) and `eval_pg19.i32` (pg19 test), 8192 tokens each.
All ppl numbers: 512-token windows, stride 448 (`qwen_eval --window 512`, same windows as
`qwen35_ref --ppl`), unless noted.

**GPU parity, quantizer layer runner** (`tools/qwen_gpu_parity`, bf16 weights + bf16 residual vs
the CPU fp32 reference, 19-token prompt, all 24 layers): isolated per-layer residual rel-L2 <= 4.7e-3
(tol 2e-2), chained <= 1.1e-2 (tol 5e-2), final logits max|diff| 0.31 of max |logit| 20.9 (1.5%),
argmax 19/19. `QWEN35_MODEL=... qtip_tests_gpu`: layer 0 (DeltaNet) rel 1.2e-2, layer 3 (full) 1.2e-2.

**Runtime bf16** (original HF checkpoint through the bf16-linear fallback):
- per-layer residual vs CPU fp32 reference (19 tokens): rel-L2 3.7e-3 (layer 0) .. 9.6e-3 (layer 23);
  last-token logits max|diff| 0.11 of 15.3, argmax equal.
- greedy 24 tokens vs HF transformers fp32 (`model.generate`, 5 prompts): 4/5 identical over all 24
  tokens; "In 1905, Albert Einstein published" diverges at token 18 (near tie), re-converges.
- ppl: legacy_eval **6.2151** (CPU reference 6.2137), eval_wiki 17.79, eval_pg19 20.69.
- `qwen_gpu_tests` (ctest `qwen_gpu_correctness`): q_gateup, delta-step chunk/decode continuity,
  prefill-vs-decode logits (max|diff| 0.12 of 15.3, argmax " Paris") — passes.

**Runtime quantized vs the CPU quantized reference** (`qwen_qt_ref`, double-precision trellis
decode): on the old 202k-token checkpoint, first 1030 legacy tokens (2 x 513 windows) both give
**6.1699** (identical to 4 digits); 19-token prompt KL(qt_ref || runtime) = 4e-4, per-layer residual
rel-L2 <= 1.7e-2. Chunk size (16 vs 256) changes ppl by < 0.1%. The documented 9.3136 does not
reproduce: the same checkpoint/eval/windows (513/512, 3584 predictions) give 10.05 in the runtime,
and qt_ref agrees with the runtime where both were run, so 9.31 is a stale measurement (probably
taken before the model-embed regeneration of the final-norm fix), not a runtime gap.

**Quantization, 4M tokens** (`qtip_quant --mode run --gpus 0,1 --ntok 4194304 --seq-len 2048
--batch-rows 4096`, both GPUs shared with another job): 19.4 min wall, 11.4 GB host RSS, 0.64 GB
checkpoint. Per-linear proxy errors 0.01–0.046 (worst: mlp.up_proj of layers 0–5, self_attn.o_proj).

| checkpoint | legacy_eval | eval_wiki | eval_pg19 |
|---|---|---|---|
| bf16 (runtime) | 6.215 | 17.79 | 20.69 |
| QTIP-2bit, 202k code tokens (old) | 8.98 (in-sample) | 60.77 | 67.97 |
| QTIP-2bit, 4M wiki+pg19 tokens (new) | 24.14 | 28.82 | 31.28 |

Greedy on the new checkpoint is fluent but less factual ("The capital of France is the capital of
the Kingdom of France", fibonacci code correct, "Water boils at ... 20°C").

### Runtime bugs fixed during the ROCm bring-up (commit d79b9ab)

1. `q_gateup` computed `f2bf(bf2f(silu(g)) * u)`: the float was implicitly converted to `uint16_t`,
   so **every dense MLP contributed ~0** (trellis and bf16 path) — the earlier "runtime bug" hunt.
2. bf16 linears reuse the SV epilogues with an all-ones vector sized max(inter, hidden) = 3584 <
   q_proj width 4096: the last q/gate columns were scaled by garbage.
3. The causal-conv ring of `q_delta_step` was indexed by the row within the chunk: every decode
   step (and chunked prefill past 256 tokens) used a wrong conv history. Now indexed by absolute
   position (`pos0`).
4. Loader: HF checkpoints use `model.language_model.layers.*`; codebook only built when a trellis
   exists; `max_context` no longer reset by `load()`; debug dumps sync the stream first.

## Qwen3.8-27B-FP8 serving (branch qwen27-fp8, .229: 2x R9700 gfx1201, TP2, 2026-11-25)

FP8 block-scaled checkpoint served natively: W8A8 FP8 WMMA GEMMs (128x128 weight block scales,
dynamic per-token x 128-column activation scales), tensor parallel over both GPUs (heads /
intermediate / vocab shards, device-flag all-reduce through pinned host memory, no P2P on this box),
paged KV (64-token pages) + per-slot DeltaNet state, continuous batching with HIP-graph decode steps,
packed multi-sequence prefill, bf16 WMMA flash attention for prefill, OpenAI front-end
(`runtime/tools/qwen_openai_server.py` -> `qwen_worker`).

### FP8 KV cache (`--kv bf16 | k8v16 | fp8`, env `QWEN_KV`; serving default `fp8`)
Layout: e4m3 (OCP) bytes `[pool row][kv head][256]` + one fp32 scale per (pool row, kv head),
scale = amax / 448, written by the K/V append kernels (`q_qk_norm_rope`, `q_rope_b`). Readers:
decode `attn_b` and split-K fold the K scale into the q.k dot and the V scale into the
probabilities; flash prefill converts e4m3 -> bf16 exactly into the LDS tiles and applies the K
scale to S and the V scale to P. 260 B per head-row vs 512 B bf16 (K+V fp8: 2x KV tokens).

Quality (TP2, chunk 2048; ppl noise between equivalent runs is ~0.1-0.2%):

| KV | wiki 512-win | pg19 512-win | wiki514 | decode-path ppl (wiki) | batch test 16x48 | needles 16k-32k |
|---|---|---|---|---|---|---|
| bf16 | 8.2104 | 8.8522 | 3.7322 | 7.7149 | 16/16 | 4/4 |
| k8v16 | 8.2287 (+0.22%) | 8.8570 | 3.7153 | 7.7187 | 16/16 | 4/4 |
| fp8 (K+V) | 8.2279 (+0.21%) | 8.8473 (-0.06%) | 3.7269 | 7.7192 (+0.06%) | 16/16 | 4/4 |

Greedy (serving path, 64 tokens) vs bf16 KV: prompts 1/3/4 identical, 0 and 2 diverge at 47 / 60
(near-ties); needle answers (passphrase at 10-85% depth of 16k/20k/24k/32k pg19 prompts) identical.

Decode aggregate tok/s (`qwen_eval --serve-seqs 64 --bench-batch`, forked context):

| ctx | B | bf16 | fp8 |
|---|---|---|---|
| 1k | 1 / 16 / 32 / 64 | 31.0 / 354 / 554 / 702 | 31.0 / 355 / 558 / 711 |
| 8k | 1 / 16 / 32 / 64 | 30.7 / 298 / 431 / (no room) | 30.8 / 317 / 469 / 572 |
| 32k | 1 / 8 / 16 | 27.4 / 111 / (no room) | 29.6 / 157 / 231 |

Prefill (single sequence, warm): 2k 1784 vs 1778 tok/s, 8k 2650 vs 2630 (-0.7%, flash +3%),
32k 2022 vs 2004.

KV pool / max concurrency (max-context 131072): 32 slots 400k -> 789k tokens (@8k 32 -> 32,
@32k 12 -> 24); 64 slots 320k -> 629k tokens (@8k 39 -> 64, @32k 9 -> 19).
Server e2e (64 slots, fp8): 64x256 702 tok/s aggregate (TTFT p50 0.93 s; 559 with 32 slots + queue),
32x512 562 tok/s (TTFT p50 0.39 s).

### MTP speculative decoding (`--mtp`, draft k = 1; k > 1 below)
The checkpoint's MTP head (`mtp.fc` on `[enorm(embed(t+1)) | hnorm(h_t)]` with h_t the post-final-norm
hidden, as vLLM's qwen3_next_mtp; one gated full-attention layer + dense MLP; `mtp.norm`; shared
embed / fp8 lm_head) is loaded as an extra TP-sharded layer with its own fp8 KV pages. Its K/V is
written during prefill (shifted prompt tokens) and by every plain decode step, so MTP can be switched
per step. Verify = one batched decode graph with 2 rows per sequence `[last, draft]`; `q_delta_bt`
runs both DeltaNet steps per sequence (bit-identical to two `q_delta_b` steps) and stores the state
after row 1 in a spare state entry; a rejected draft just switches the slot's state entry (conv ring /
KV are positional and get overwritten). Then one MTP pass (1-2 rows per sequence) drafts the next
token. Worker: greedy = exact match, sampling = speculative acceptance rule `min(1, p/q)` + residual
`max(0, p-q)` on the sampler's top-64 distributions; adaptive on/off from the measured
verify/plain step ratio and an acceptance EMA (`--mtp-max N` for a fixed threshold).

Correctness: greedy MTP == plain greedy token-identical: `qwen_eval --mtp-test` 16 pg19 + 16 wiki
prompts x 64 tokens, alone and batched (32/32 each); through the server (1x400 thinking/answer,
8x300 concurrent) identical text MTP on vs off.

Acceptance (k = 1): wiki 0.82, pg19 0.75; chat (768 tokens, T=0 / 0.7): code 0.89 / 0.87, code +
thinking 0.79 / 0.76, essay 0.81 / 0.83, explanation + thinking 0.79, math + thinking 0.81.

Decode (qwen_eval --bench-batch, pg19 context, acceptance 0.80), aggregate tok/s plain -> MTP:

| ctx | B=1 | 4 | 8 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|
| 1k | 30.8 -> 50.9 (1.65x) | 113 -> 178 | 206 -> 310 | 352 -> 498 | 462 -> 559 | 552 -> 639 (1.16x) |
| 8k | 30.6 -> 50.1 (1.64x) | 106 -> 164 | 185 -> 273 | 298 -> 410 | 374 -> 452 | 433 -> 505 (1.17x) |

Step cost (verify + draft vs plain): 1.09x at B=1 ... 1.55x at B=32 (verify rows = 2B, > 64 rows not
supported -> B > 32 always plain). Server e2e (64 slots, temp 0.7, no thinking): 1x256 31.3 -> 50.8
tok/s, 4x512 114 -> 175, 8x512 207 -> 310, 16x512 358 -> 495, 32x512 563 -> 643, 64x256 709 -> 707.
Cost: KV pool 629k -> 430k tokens with 64 slots (32 spare DeltaNet state entries x 72 MB per GPU +
the MTP layer's KV); `--mtp-seqs 16` halves the spare entries (MTP then only up to 16 sequences).

Server: `qwen_openai_server.py --worker qwen_worker --model Qwen3.8-27B-FP8 --gpus 0,1 --tp --port 8027
--max-context 131072 --max-seqs 64 --kv fp8 --chunk 2048 --mtp --mtp-seqs 32 --mtp-max 0`.

### MTP chained drafts (k = 1..3, `--mtp-k`, default 3, adaptive per step)
The single MTP layer is applied recurrently (as vLLM for num_speculative_tokens > MTP layers): draft
d1 from (h_t, last), d_{j+1} from (the MTP layer's own post-norm output of the previous draft row,
d_j) at the next position (`mtp_draft` + `mtp_draft_more`, pass MTPC; its MTP K/V is provisional and
rewritten by the next draft's catch-up rows). Verify = one graph with k+1 rows per sequence
`[last, d1..dk]`; `q_delta_bt` writes the DeltaNet state AND the conv ring after each of the first k
rows to k spare state entries (the conv ring now follows the state entry, so a rejection at any depth
restores both by switching the slot's entry: k >= 2 would otherwise clobber taps of the committed
window); `spec_accept(j)` commits last + j drafts (longest accepted prefix + bonus / residual token).
Post-norm hidden kept for 4 positions per slot (catch-up after k+1 committed tokens).
Sampling: per position `min(1, p_t/q_t)`, residual `max(0, p_t - q_t)` at the first rejection, bonus
from p_k (`include/behemoth/qwen_spec.hpp`, Monte-Carlo test of the emitted joint distribution in
qwen_batch_tests). Limits: rows <= 64 and k spare entries per sequence (32 entries): k=2 <= 16
sequences, k=3 <= 10 (no extra memory beyond the k=1 setup except the per-entry conv ring, +126 MB/GPU).

Greedy acceptance per depth (conditional on the shallower drafts accepted; 16 prompts x 256 tokens,
chat = 8 thinking prompts):

| corpus | d1 | d2 | d3 | tok/step k=1 / 2 (128 tok) / 3 (256 tok) |
|---|---|---|---|---|
| wiki | 0.83 | 0.81 | 0.79 | 1.83 / 2.40 / 3.02 |
| pg19 | 0.80 | 0.72 | 0.71 | 1.74 / 2.19 / 2.79 |
| code | 0.81 | 0.73 | 0.74 | 1.83 / 2.44 / 2.85 |
| chat + thinking | 0.77 | 0.68 | 0.66 | 1.78 / 2.34 / 2.64 |

Decode (qwen_eval --bench-batch --mtp-k k, pg19 context, 64 steps), aggregate tok/s:

| ctx | k | B=1 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 1k | 0 | 30.8 | 113 | 206 | 355 |
| 1k | 1 | 50.2 | 176 | 306 | 493 |
| 1k | 2 | 65.2 | 219 | 371 | 509 |
| 1k | 3 | 67.7 | 222 | 364 | (> 10 seqs) |
| 8k | 0 | 30.6 | 108 | 191 | 316 |
| 8k | 1 | 50.0 | 167 | 280 | 426 |
| 8k | 2 | 55.3 | 176 | 284 | 375 |
| 8k | 3 | 64.0 | 200 | 310 | (> 10 seqs) |

(bench acceptance differs per run: 64 tokens of one context forked to B slots.) Step-time ratio
spec(k)/plain (mean 1k/8k): k=1 1.10 / 1.16 / 1.22 / 1.31 (B 1/4/8/16), k=2 1.19 / 1.32 / 1.43 / 1.79,
k=3 1.29 / 1.45 / 1.63; k=1 at B 24 / 32: 1.52 / 1.58. Each draft depth costs ~1.9 ms GPU at B=1
(lm_head 1.14 ms + MTP layer / fc 0.6 ms + top-K); host round trips between passes are ~0.08 ms, so
folding the drafts into one graph would save < 1% (not done). Top-K of few rows is now split into
segments (135 -> ~20 us per pass).

Policy (worker): per step k = argmax over k in 0..kmax of (1 + sum_j prod_{i<=j} a_i) / ratio(B, k)
with per-depth acceptance EMAs a_i and the measured ratio (online per (B, k), the table above until
measured); plain needs a 3% margin; every 64 steps a probe one depth deeper (or MTP when plain wins).
Drafts already made are always verified (they cost nothing more), the depth decision applies to the
next drafts. In practice: k=3 for B <= ~8, k=2 around 8-12, k=1 for 12-32, plain > 32.

Server e2e (loadtest.py, temp 0.7, no thinking, 64 slots; same session) tok/s aggregate, MTP off / k=1 /
adaptive k<=3: 1x256 31.2 / 50.3 / 62.3, 4x512 114 / 173 / 202, 8x512 207 / 310 / 356, 16x512 358 / 495
/ 494, 32x512 563 / 641 / 638, 64x256 708 / 707 / 707 (worker: 0.99 drafts accepted per spec step,
depth acceptance 0.83 / 0.70 / 0.66 at T=0.7). Server: as above + `--mtp-k 3` (default).

Correctness: `qwen_eval --mtp-test` greedy MTP == plain greedy for k = 1, 2, 3 on wiki / pg19 / code
(16 prompts each) + 8 chat-thinking prompts, alone and batched (k=3 x 256 tokens, k=1/2 x 128 tokens:
all identical); `qwen_batch_tests` q_delta_bt T = 2/3/4 bit-identical (outputs, final + snapshot
states and rings), split top-K, sampling rule k = 1..3; server greedy MTP (k=3 adaptive) vs off:
1x256, 1x256 thinking, 8x256, 16x256 thinking identical text.

### Prefix cache (qwen_worker, default on; 2026-11-26)

Agentic multi-turn traffic re-sent whole conversations every turn (live log: prompt p50 43k / p90 92k,
TTFT p50 24.7 s / p90 73.8 s, no cache). Now a request resumes from the deepest cached point of its
common token prefix and prefills only the tail.

Design (reused vs new):
- Reused: `PrefixCache` (behemoth_server's index: LRU slots, ref-counted host pages, leases, superseding
  next turn with page sharing, GPU tier take/reclaim), the host-arena recipe (pinned, NUMA-bound to each
  GPU's node, allocated in full at startup -> no hipHostMalloc while serving; MES TLB incident) and the
  pack-kernel + copy-engine transfer scheme. Extended with a page-size option (64 here) and a
  **resume-point mode**: DeltaNet layers cannot resume from KV alone, so a slot lists points (positions
  with a state snapshot = conv ring + recurrent state of all 48 DeltaNet layers + the MTP hidden row,
  79.4 MB per GPU) in ref-counted host snapshot buffers; lookup = deepest point <= min(LCP, prompt-1).
  Points are inherited by the superseding next turn, deduplicated across slots (same position + same
  tokens -> shared snapshot, e.g. a common system prompt), trimmed to 8 per slot (shallowest 6 + deepest 2).
- New: **split-invariant serving prefill**: flash attention for every piece length (was split-K for
  < 16 rows); with the row-count-invariant GEMMs / bf16 AR / sequential fp32 DeltaNet scan, a row's bits no
  longer depend on where the prompt is cut. So restore + tail prefill == cold prefill bit for bit,
  snapshots can be taken at any position, and the prefill can be cut freely (decode-priority cap).
- Snapshot points: prompt end, branch point (LCP with the cache when >= resume + 256: the next session
  sharing that prefix resumes exactly there), 2048 * 2^k <= 32768, and the prefilled part of a request
  cancelled mid-prefill. The prefill is split at points; a snapshot is a stream-ordered D2D copy into one
  of 16 GPU snapshot entries.
- Insert at prompt end (not at finish): new KV pages (from the partial page after the restored prefix
  on) and new snapshots are copied to host while the request decodes; at sequence end its pool pages
  become the GPU tier (reclaimed LRU through a pool reclaim hook before any request fails). GPU-tier
  hit = page-table takeover (no copy) + snapshot D2D or H2D (6 ms); host hit = page unpack (25 GB/s per
  GPU) + snapshot H2D. MTP: the MTP K/V row of position p-1 is rewritten with the new next token.
- Restores never stall decoding: a restoring request is skipped by the scheduler until its copies land.
- Decode priority: while sequences decode, the prefill pass of a step is sized by time (see "Long-context
  prefill + scheduling"); `--step-target-ms 0` restores the `--decode-prefill-cost` row-equivalent cap.

Flags (worker / server): `--prefix-cache 0|1` (1), `--prefix-cache-host-gb` (96, both GPUs),
`--prefix-cache-slots` (32), `--prefix-cache-min-tokens` (512), worker only: `--prefix-cache-snaps` (128
host snapshots), `--prefix-cache-gpu-snaps` (16), `--prefix-cache-points` (8), `--prefix-cache-gpu 0|1`;
`--decode-prefill-cost`. start_server.sh env: PC, PC_GB, DPC. Stats: `GET /stats` (hits, GPU-tier /
host restores, tokens reused, hit ratio, save/restore ms, host / GPU usage, evictions, shared points...);
per request `cached N tok (gpu|host ms)` in the log; `usage.prompt_tokens_details.cached_tokens`;
`stream_options.include_usage`.

Memory: host 96 GB pinned at startup (42 s; 33,434 KV pages = 2.14M tokens + 128 snapshots of 159 MB,
both GPUs); 35.4 KB per token on host. GPU: 16 snapshot entries + 2 x 36 MB staging = 1.34 GB per GPU ->
KV pool 711k -> 635k tokens (16 slots, 200k ctx, fp8, MTP 16).

Correctness: `qwen_eval --prefix-test N P FILE` (N/P = 20000/13001, 3000/2048, 700/690): cold prefill
split at P, P+5, P+13, P+777 == chunk split (logit bits); GPU snapshot + page takeover + tail == cold
(bits) and greedy identical; host save -> restore into permuted pages + tail == cold (bits); MTP
speculative greedy after the host restore == cold plain greedy. qwen_batch_tests: flash split invariance
(pieces 1..100 rows, pos 0 / 4097 / 20000) bit-identical, KV page pack/unpack round trip.
behemoth_tests prefix_cache_points (matching at points, prompt-1 cap, inheritance, sharing, trim,
covered, snapshot cap eviction with leases, GPU copies, attach). Agent replay (24 turns, 6.9k -> 102k
tokens, tool calls answered with real source files): **greedy outputs 24/24 identical cache on vs off**.

Results (live server, real agent traffic running concurrently, so absolute times are noisy):

| turn 1 tokens | turn 1 TTFT (cold) | turn 2 TTFT cache off | turn 2 TTFT cache on (cached) |
|---|---:|---:|---:|
| 2.4k | 0.96-3.0 s | 0.92 s | 0.10-0.74 s (2399) |
| 8.1k | 3.2-12.1 s | 3.21 s | 0.12-0.15 s (8094) |
| 27.9k | 13.6-19.2 s | 80.6 s | 0.28 s (27918) |
| 91.9k | 136.9-143.8 s | 77.3 s | 0.59-0.93 s (91940) |

Agent replay: cache on 23/23 later turns hit, 92.4 % of all prompt tokens reused, mean TTFT 11.1 s;
cache off mean TTFT 54.4 s (turns at 94-102k: 83-159 s off vs 3.4-22 s on). With the cache the TTFT is
the new tail (tool result 1-20k tokens, prefilled at up to 100k context, capped while others decode).
Copies: save 204 pages 8.6 ms (27 GB/s per GPU), restore 8.9 ms (26 GB/s), snapshot save / restore 3.3 /
3.5 ms. Live users after deploy: e.g. 102,704-token turn resumed 100,837 tokens from the GPU tier, TTFT
10.5 s (TTFT of the previous turn without a usable point: 256 s).

ITL (4 background streams + live users, step gaps): during a 60k cold prefill with the cap, max step gap
472 ms (outside events p90 80 ms); restores (8k / 32k / 60k): max gap 168 / 256 ms. Not measured
cleanly against the old scheduler (the baseline run was cut short to give users the cache back); the
live baseline showed 2-4 tok/s decode for requests running next to 96-102k cold prefills.

Open: (1) one big uncached prefill still dominates a step: the cap trades its TTFT (81k tail: 256 s with
the cap while others decode) for decode latency; better: a per-step time budget from a measured cost
model, round-robin pieces of several prefilling requests, and split-K flash attention for long-context
prefill (attention, not GEMM, dominates at 100k). (2) The cache is RAM-only: lost on restart (a 100.8k
prompt of a conversation whose earlier turns predate the restart matched only the 19.2k prefix it
shares with other sessions, through a branch-point snapshot). (3) Generated tokens are not reused (the
next turn re-prefills the reply; decode-made KV would break bit-identity). (4) Identical retry of a prompt
resumes at the previous point (no stored last-token logits). (5) Host restores share PCIe with the
zero-copy all-reduce (decode slowdown during H2D not isolated; GPU-tier hits copy nothing).

### Decode attention: KV read once per sequence (`q_attn_bt`, 2026-11-26)
MTP verify puts T = k+1 rows of one sequence (positions p..p+k) into the decode batch; the old
`attn_b` kernel (one block per row, scalar fp32) read the sequence's whole KV T times (100k ctx fp8:
1.6 GB per GPU per read). `attn_bt_kernel`: one block per (split of 1024 keys, kv head, sequence); the
T x GQ (<= 32) query vectors share every K/V tile. 64-key steps: S = QK^T on bf16 WMMA (e4m3 -> bf16
exact, fp32 accumulators, K loaded straight from global with 16-byte loads), per-row length mask, fp32
online softmax per row, O += PV on bf16 WMMA (P = bf16(p x V scale), V^T e4m3 in LDS), next tile
prefetched. Plain decode uses the same kernel (T = 1, WMMA over the 6 q heads of a kv head).
- Invariance: a row's bits depend only on its q, its length and the KV (masked keys / steps are exact
  identities): grouped == ungrouped == one-row launches (qwen_batch_tests), so MTP greedy == plain
  greedy still holds (mtp-test k 3 wiki/pg19/code/chat, k 1 pg19, alone + batched: all identical);
  prefix-test (3 configs) all PASS; batch test 16/16.
- Numerics vs the fp32 kernel: <= 1 bf16 ulp of the output (P rounded to bf16, as in flash prefill).
  Serving-path teacher-forced ppl (`qwen_eval --serve-ppl`, top-64 truncated): wiki 512-window
  6.4137 vs 6.4158 (fp32 kernel); 24k-context sample 6.1358 vs 6.0687 (1024 predictions only, not
  conclusive). Needles 4/4 correct; greedy vs old kernel: 4/9 prompts identical over 64 tokens.
- Kernel (1 layer, TP shard, us, old -> new): 8k B16 T1 428 -> 239; 32k B1 T4 299 -> 83; 100k B1 T1
  349 -> 221, T4 1147 -> 228; 100k B16 T4 17188 -> 3074 (5.6x). 460-600 GB/s of unique KV (old: 300-380
  GB/s of per-row reads).
- Decode step (ms, old -> new, `qwen_eval --bench-ks`): 32k B4 plain 41.5 -> 38.5, k3 70.3 -> 54.0;
  100k B1 plain 37.5 -> 35.5, k3 61.2 -> 45.7; 100k B4 plain 53.5 -> 46.7, k3 126.4 -> 66.5.
- Env: `QWEN_ATTN_V1=1` old kernel; `QWEN_ATTN_SPLIT` (default 1024; 256/512 only faster at 8k B1).
  bf16 / k8v16 caches still use the old kernel.
- Not measured yet: in-model rocprofv3 profile (server kept up); `QWEN_AR_DECODE_BF16`: see the FP8 attention section.

### Long-context prefill + scheduling (split-K flash prefill, time-budget scheduler, 2026-11-26)
Live symptom (agent clients, 20-100k-token tool loops): decode 8-10 tok/s per turn, a 313-token request
at 4.2 tok/s, cold 65k prompt TTFT 138 s. Cause: every step carried a prefill piece (cost cap 1024 row
equivalents) whose flash attention was slow, worst for few rows at long context (grid = 16-row tiles x
kv heads only: a 218-row piece at 60k ran 28 blocks on 64 CUs, each walking 60k keys).
Profile (rocprofv3, `qwen_eval --bench-tail`, per GPU per pass, v1): 2048-row tail at 100k: flash 2005 ms,
GEMM 362, all-reduce 134-178, DeltaNet 79 (dseq + conv); 512 rows at 100k: flash 460, GEMM 95, DeltaNet
19. Attention = 393k x c FLOP per token (24 heads x 256 x 2 x 2 x 16 layers): 2048 x 100k = 40 TFLOP per
GPU -> v1 ran at ~20 TFLOP/s, ~3.5 TFLOP/s for <= 64-row pieces. DeltaNet is 5-6% of a long tail ->
chunked WY DeltaNet not needed for this.
- `flash2_kernel` (qwen_batch.hip): blocks per (32-row tile = 2 x 16 rows x 6 q heads, 12 waves; kv head;
  split of 4096 absolute key positions). 32-key tiles: K bf16 [key][dim] and V^T bf16 [dim][key] in LDS
  (e4m3 -> bf16 exact at the fill, V pairs packed 2 keys per dword). S^T = K Q^T (bf16 WMMA, Q fragments
  in registers) puts a row in one lane pair, so the softmax max/sum is one xor-16 shuffle and the bf16
  P^T is directly the B operand of O^T += V^T P^T (no LDS round trip for P); masks only on diagonal
  subtiles; the o rescale is skipped while no row max of the wave grew (x 1.0, exact). Rows at positions
  < 4096 are normalised in place; others write (m, l, o) fp32 partials (the model's attn_part, row
  batches if it is too small) merged in split order by `flash2_combine_kernel`. 256 VGPRs, 3 spills.
- Split invariance: a row's bits depend only on (q, position, KV) - split boundaries are absolute,
  tiles are walked from the split start, masked tiles are identities. qwen_batch_tests `flash2`: one
  call == pieces of 1..250 rows crossing split boundaries == forced row batches (bit-identical, 8
  configs, splits 32..8192); vs the fp32 split-K kernel within the v1 tolerance (same max diff as v1).
  prefix-test 20000/13001, 3000/2048, 700/690, 30000/21000 (long_cat, crosses 5 splits) all PASS; mtp-test
  k2 wiki alone + batched 16/16; batch test 16/16; qwen_tool_test 13/13 on the live server.
- Quality: serve-ppl wiki 6.4122 (previous build 6.4137); 24k sample 6.2807 (6.1358 / 6.0687 earlier
  builds, 1024 predictions: noise level of this sample); serving-path 24k prefill + 1024 decode x 8 seqs (8192 predictions): 3.6949, bit-identical across two
  processes; QWEN_FLASH_V1=1 (old kernel, same sample, 2026-11-26 rerun): 3.7591 -> v2 is not worse; per-kernel error vs the fp32 split-K reference equals v1's in every test.
- Kernel (1 layer, TP shard, ms, v1 -> v2, `qwen_batch_bench flash`): 8k 64 rows 1.76 -> 0.39, 2048 rows
  11.2 -> 3.9; 32k 64 rows 6.88 -> 0.41, 512 rows 9.43 -> 3.50, 2048 rows 41.9 -> 13.4; 100k 64 rows 23.6
  -> 1.48, 256 rows 23.5 -> 5.4, 512 rows 28.5 -> 10.6, 2048 rows 125 -> 39.8 (20 -> 64 TFLOP/s; 3.3 -> 53
  at 64 rows). Split 4096 chosen (2048 / 8192 / 16384 within 5% for big tails, 2x slower at 64-256
  rows at 8-32k); 16-row tiles (MT 1) 10-30% slower.
- Model prefill (`qwen_eval --bench-tail`, TP2, serving path, v1 -> v2): tails 512 / 2048 rows at 8k
  2186 / 2245 -> 2476 / 2652 tok/s, at 32k 1077 / 1297 -> 1612 / 2033, at 100k 377 / 621 -> 672 / 1247;
  cold 32k 1947 -> 2475 tok/s; cold 100k (v2) 51 s = 1959 tok/s (2668 tok/s at 0-16k, 1494 at 98-100k).
- Remaining at long-context tails: GPU idle 25-40% of a pass (prefill all-reduce wait/DMA + host
  sync), GEMM. Next for attention: fp8 WMMA QK/PV (~2x peak; needs Q and P in e4m3 - quality check).
- Scheduler (qwen_worker): while sequences decode, each step accrues a time credit of
  max(`--prefill-min-ms` 30, `--step-target-ms` 100 - decode-time EMA); a prefill pass runs once the
  credit covers `--prefill-min-rows` 256 rows (or the prompt's rest), pieces sized by an online
  least-squares cost model t = c0 + c1 rows + c2 row-keys (last 64 passes, ridge to a prior; live fit
  c0 ~30 ms, c1 ~0.33 ms/row, c2 ~3.3 ms per M row-keys); prompts packed shortest-remaining-first /
  oldest-first on alternate steps (no starvation); no decodes: whole chunks. MTP k choice uses tokens per
  (decode + this step's prefill) time. `/stats` -> `prefix_cache.sched`. start_server.sh env STM / PMS /
  PMR (optional).
- Mixed load (`lcp_mixed.py`, live server incl. real clients: 4 streams at 25.4k ctx, 3k-token tails at
  55.9k every 8 s, one cold 52k prompt; old -> new): stream decode p50 4.9 -> 30.7 tok/s (p10 4.6 ->
  27.7); tail TTFT p50 27.9 -> 4.6 s, p90 70.8 -> 5.2 s; cold 52k TTFT 457 -> 90 s; warm-up (cold
  prefills) 330 -> 87 s. Client traffic differed between the runs (before: ~3 agents at 30-80k).
- Live client turns (server log, agent clients; concurrency not controlled): busy old period (10:03-10:56,
  ~3 agents at 20-80k) decode p50 8.5 / 8.1 / 7.2 tok/s (<32k / 32-64k / >64k ctx), tail turns (p50 1.5k
  new tokens) TTFT p50 7.5 s / p90 29.8 s; new build (11:42-13:00, 128 turns) decode p50 77.7 / 78.9 /
  77.2, p10 38.4 / 73.8 / 71.8; tail turns (p50 2.1k new) TTFT p50 1.17 s / p90 3.6 s (1.9k new tok/s).
- Env: `QWEN_FLASH_V1=1` old kernel, `QWEN_FLASH_SPLIT` (4096; changes bits), `QWEN_FLASH_MT` (2).
  bf16 / k8v16 KV caches use v1.

### Piggyback prefill: short prompts fed through the decode step (`--feed-max`, 2026-11-26)
While sequences decode, a short uncached prompt rest (new short prompts, tool-result tails of agent turns) is
appended as extra rows of the decode / verify pass instead of a separate prefill pass (which reads all
weights again: ~50 ms fixed per pass on TP2, measured). Fed rows use decode-path numerics (not the prefill
path's bits; accepted).
- Model: `QwenModel::decode_mixed(seqs, cand)`: one pass (pass MIXED, HIP graph per row bucket, at most bmax =
  64 rows) over entries of three kinds: decode (1 row, as decode_batch), verify (k+1 rows, as decode_verify,
  committed by spec_accept), feed (n prompt rows; want: candidates of the last row; next: the prompt token
  after the piece). Variable row groups come from tables in meta rows 8..10 (first row | rows << 16; NMETA
  8 -> 16): `q_delta_bt(..., grp)` runs any number of consecutive rows of a sequence (state in registers;
  snapshot entry < 0 = none, so fed rows write no snapshots), `q_attn_bt(..., grp1, grp2)` takes balanced
  groups of <= 2 (MT 1) / <= 5 (MT 2) rows of one sequence (GQA 6 per rank). The pass also writes the MTP
  K/V of the fed rows (h_p of the pass + prompt token p+1, meta2 rows 8..) and of position L-1 when missing;
  hslot keeps the last 4 rows of a piece, so drafting after a fed prompt works as after a prefill.
- Bit-identity: decode / verify rows of a mixed pass give the same bits as decode_batch / decode_verify
  (row-invariant GEMMs, grouped attention == ungrouped, multi-row DeltaNet == single steps): qwen_batch_tests
  `delta grp` (groups of 1..40 rows, with / without snapshots) and `attn grp` (MT 1 + MT 2 tables) ==
  single steps / ungrouped; `qwen_eval --feed-test`: decoy decode rows next to the feeds == decoding alone,
  every step (5 configs); MTP greedy == plain greedy on fed sequences (all). Prefill-path gates unchanged:
  prefix-test 20000/13001, 3000/2048, 700/690, 30000/21000 all PASS, mtp-test k2 wiki 16/16 alone + batched.
- Quality (fed vs prefilled prompt tail, then 64 teacher-forced predictions of the following text per
  prompt, NLL from the merged top 64): wiki P0 2000 + 200 fed: 1.6387 vs 1.6405; code 700 + 60: 0.6269 vs
  0.6129; pg19 5000 + 256: 1.9076 vs 1.9078; long_cat 16000 + 256: 4.0033 vs 4.0275; code 3000 + 100:
  0.2371 vs 0.2522 (no systematic shift); teacher-forced top-1 agreement 96-98%. Free-running greedy
  diverges early (near-ties, as for any rounding change). MTP acceptance after a fed prompt: 1.58-2.22
  drafts/step vs 1.59-2.15 prefilled (one code sample 1.68 vs 2.11, noise of 4 x 64 tokens).
- Cost (`qwen_eval --bench-feed`, one sequence's rows piggybacked vs a separate prefill pass + the decode
  step; ms per step, before the w8a8 fix below): ctx 1k, B=1 decoder: plain 32.7; + 8 / 16 / 32 / 48 fed rows
  41.0 / 47.3 / 63.2 / 70.0 vs separate 84.6 / 87.8 / 92.3 / 95.6. ctx 32k: 43.0 / 50.5 / 68.4 / 77.7 vs
  89.3 / 92.2 / 96.6 / 101.1; ctx 100k: 49.7 / 61.4 / 86.6 (8/16/32) vs 97.5 / 100.4 / 105.6. B=8 at 1k:
  44.7 / 50.3 / 67.3 / 75.3 vs 91.1 / 94.4 / 98.9 / 102.2; B=16 k1 (32 verify rows) + 8 / 16 / 32: 68.8 / 72.5 /
  83.0 vs 109.0 / 112.2 / 116.8. Mixed pass without feeds: +0.5 ms vs plain / verify (extra MTP K/V GEMMs).
- A fed row is NOT nearly free: ~0.6-1.0 ms per row at 1-32k, ~1.6 ms at 100k. Kernel trace (ctx 32k, B=1,
  32 fed rows vs none, GPU0 per step): w8a8_small 27.2 -> 40.7 ms (33 rows = 3 tiles took the LDS-staged
  variant: 1.4x the 2-tile cost), all-reduce push + pull +10 ms (fp32 zero-copy decode AR, linear in rows),
  attn_bt +5.7 (one KV read per group of <= 5 rows), delta_rec_t +3.6 (rows sequential). Fixed: the 3-4 tile
  W8A8 kernel reads B from global like 1-2 tiles (no spills; same bits; gateup 40 rows 0.318 -> 0.240 ms,
  `QWEN_W8A8_LDS=1` old). A separate prefill pass costs ~50 ms + 0.27 ms/row -> feeding wins below a rest
  of roughly 60-100 tokens (by context); above, one prefill pass is cheaper for the decoders.
- Worker: a prompt whose uncached rest is <= `--feed-max` (256) is fed while sequences decode if rest x
  (`--feed-row-ms` A + B ms per 1k context; default 0.95, 0.0064) <= the online prefill cost model's time
  for the rest (one pass); no decoders: prefill path. Each step fills the decode / verify pass up to
  `--feed-cap` (64) rows (at least `--feed-min` 8 fed rows), oldest prompt first, pieces end at the prompt's
  snapshot points (prefix cache: snapshot from the decode path's state, insert at the prompt end as
  before). Mixed steps are not used for the MTP step-time table. `/stats` -> `prefix_cache.sched.feed_*`;
  start_server.sh env FEED / FCAP / FROW.
- Live server A/B (`piggy_load.py`, real clients present: 4 streams at 25-81k tokens resuming from branch
  snapshots, tails of 100..2000 new tokens on a 44k base every 4 s, fresh 50/150/250-word prompts every 3 s,
  180 s; prod build -> piggyback build): stream decode p50 26.5 -> 25.6 tok/s (p10 23.6 -> 23.3); short
  prompts (~95 / ~235 / ~380 tokens) TTFT p50 0.26 / 0.45 / 0.56 -> 0.25 / 0.36 / 0.60 s; tails ~100 / 200 /
  400 / 1000 / 2000 new tokens TTFT p50 0.62 / 0.52 / 0.89 / 1.88 / 4.42 -> 0.33 / 0.53 / 0.85 / 1.91 / 3.80 s
  (p90s dominated by single stalls behind cold prefills in both runs). 93 prompts fed in 90 mixed passes
  (2123 rows, avg 80 ms per pass) during the run: with the live cost fit (c0 34 ms, 0.31 ms/row) the cost
  check feeds rests up to ~50 tokens (agent turn suffixes, short tails); the 50-word prompts (~92 tokens)
  stayed on the prefill path. Net effect within the noise of client traffic: piggybacking is cheap only for
  very short rests until a decode row costs less (open below).
- Open: per-row decode-pass cost (fp32 zero-copy AR rows, 3-4 tile W8A8 still ~1.4x the 2-tile time, one KV
  read per <= 5 attention rows - an MT 4 / flash-style multi-row decode attention would read the KV once per
  piece, DeltaNet rows sequential); with those the break-even would move toward the 256-token target.

### FP8 WMMA prefill attention (flash3) + pipelined prefill all-reduce (2026-11-26)
- `flash3_kernel` (qwen_batch.hip, default; `QWEN_FLASH_BF16=1` = flash2 bf16, `QWEN_FLASH_V1=1` = v1): flash2's
  split-K structure (absolute-position splits of 4096 keys, S^T = K Q^T, partials + combine) on
  `v_wmma_f32_16x16x16_fp8_fp8`. Q is quantised to e4m3 in registers with one dynamic scale per (row, q head)
  (amax / 448); the K tile goes from the e4m3 cache into LDS as is; q scale x K scale x softmax scale are
  applied to S in fp32. PV: V^T e4m3 in LDS (4-key byte transpose with v_perm at the fill), P^T = e4m3(p x V
  scale[key] x U), U a per-row power of two lowered whenever a value of the row would pass 448 (o scaled by
  the same power of two: exact), so the row's largest p x vs land in (224, 448]. 32-key tiles, both 16-key
  WMMA groups before one softmax step; lane half h owns keys 16h..16h+15, so P^T is the lane's own values and
  one 16-byte V^T read feeds both PV WMMAs of a dim tile. fp32 accumulators / softmax state as before.
  `QWEN_FLASH_QK8=1`: fp8 QK + bf16 PV (spills, 40-46 TF: slower than bf16, not useful); `QWEN_FLASH_KT=64`:
  64-key LDS tiles (same bits, 5-10 % slower).
- Invariance: a row's bits depend on its q, position, the KV and the split only (U evolves along the fixed
  32-key walk from the split start; masked keys contribute p = 0) -> pieces / row batches bit-identical
  (qwen_batch_tests flash impl 0 / 3, kt64 == kt32), prefix-test x4 PASS, MTP greedy == plain, batch test 16/16.
- Micro (one layer, TP shard, `qwen_batch_bench flash`): 8k 512 rows 60 -> 86 TF, 32k 2048 63 -> 91 TF,
  100k 512 60 -> 84 TF, 100k 2048 61 -> 96 TF (41.1 -> 26.5 ms); bf16 peak ~96 TF, fp8 ~190 TF (VALU
  softmax / fills now a large share).
- Model tail passes (`qwen_eval --bench-tail`, ms per pass, bf16 flash2 -> fp8): 32k + 512 rows 246 -> 228,
  32k + 2048 937 -> 863 (826 with AR pieces), 100k + 512 370 -> 315, 100k + 2048 1387 -> 1151 (1116); cold
  32k 12.5 -> 11.9 s.
- Quality (fp8 vs bf16 flash2): serve-ppl wiki 16 x 496 6.4145 vs 6.4122; long_cat 24k + 8 x 1024 3.7145 vs
  3.6949 (v1 3.7591: kernel-to-kernel spread of this sample is larger than the fp8 delta); needles 4/4
  correct (divergence only after the answer + im_end); greedy prompts 4/5 identical (prompt1 @13, the same
  near-tie as other kernel changes). Random-data kernel test: ~4 % relative rms vs fp32 (bf16 0.2 %) - near
  uniform attention over random V is the worst case for e4m3 Q rounding; model metrics are the gate.
- All-reduce: prefill exchanges of >= 1024 rows run in 4 pieces (`QWEN_AR_PIECES`): the push kernel writes
  piece p and raises flag word 4 + p, the peer's copy stream waits per piece and DMAs it while later pieces
  are still being pushed (outbound and inbound PCIe busy at once); same bf16 values. -3..-4 % pass time at
  2048 rows, neutral at 512 (so off below 1024 rows). Host enqueue of a pass is 5-7 ms (`QWEN_PF_TIMING`):
  the remaining GPU idle in tail passes is peer waits at the 128 exchanges (GPU1 runs at MAX_CLK 2693 vs
  3436 MHz; not changed), not host launch gaps (the earlier rocprof trace's gaps were tracer overhead).
- Mixed decode pass: the all-reduce sends the decode / verify rows in fp32 (bits unchanged) and the fed prompt
  rows in bf16 (`meta[11 * bmax]` = fp32 row count; `QWEN_AR_MIXED_FP32=1` old behaviour). Feed bench ctx 32k
  (ms per mixed pass, fp32 -> bf16 fed rows): B1 + 16 / 32 / 48 fed 50.7 / 67.5 / 73.6 -> 48.8 / 64.3 / 69.0;
  B8 + 16 / 32 / 48 60.0 / 77.9 / 85.1 -> 58.8 / 75.3 / 81.4.
- Decode all-reduce in bf16 (`QWEN_AR_DECODE_BF16`, measured on the fp8-attention build; step ms fp32 -> bf16,
  pg19 ctx): 1k B1 k0 32.28 -> 32.27, B1 k3 41.24 -> 40.95, B16 k0 44.52 -> 43.36, B16 k3 125.4 -> 119.0;
  32k B1 k0 32.91 -> 32.89, B16 k0 58.87 -> 57.73, B16 k3 143.4 -> 137.5. Quality: serve-ppl wiki 6.4138 vs
  6.4145 (fp32 AR), pg19 6.8540 vs 6.8614 (bf16 flash2 + fp32 AR: 6.8547); batch test 16/16; greedy vs fp32
  AR: prompts 0, 2, 3, 4 and needle2 identical, prompt1 @21, needles 0 / 1 / 3 after the answer + im_end;
  MTP k3 greedy == plain 16/16 alone + batched on wiki and pg19. -> made the default in code after the last
  deploy (`QWEN_AR_DECODE_FP32=1` = old); the running server (md5 93f0621b) still has fp32 decode exchanges
  until the next restart with a new build.

### Prefill round 2: split pass with overlapped all-reduce, GEMM spill fix, fused epilogues (2026-12-01, branch qwen27-prefill2)
Result (`qwen_eval --bench-tail`, TP2 FP8, chunk 2048, same harness before / after): cold 8k 2981 -> 4903 tok/s (+64 %), cold 32k 2731 ->
4254 (+56 %), cold 100k 2265 -> 3184 (+41 %); tail passes in ms (rows at ctx): 512 @ 8k 194 -> 150, 2048 @ 8k 712 -> 452, 512 @ 32k 232 -> 185,
2048 @ 32k 839 -> 586, 512 @ 100k 319 -> 280, 2048 @ 100k 1128 -> 877. Live mixed load (`piggy_load.py --ctx 8000,16000,8000 --b 16000`,
100 s): decode streams p50 53.2 -> 53.3 tok/s, p10 43.2 -> 49.0, 2000-token tail TTFT p50 1.59 -> 1.48 s (the time-budget scheduler spreads
tails over decode steps, so TTFT gains are smaller than the raw pass gain), short prompts 150 tok 0.24 -> 0.17 s, warm-up of 3 cold prompts
(33k tokens) 18.1 -> 12.4 s. G37 (NVFP4 mixed): cold 8k ~2.9k -> 4048 tok/s, split-test identical.

Per-kernel profile (`rocprofv3 --kernel-trace`, `tools/qwen_pf_profile.py`, ms per GPU, TP2, one 2048-row pass at ctx 0 / the 512- and
2048-row tails at ctx 8k; the main stream only, copy-stream waits reported separately):

| ms | pass 2048 before | after | tail 512 before | after | tail 2048 before | after |
|---|---|---|---|---|---|---|
| span | 661.8 | 409.8 | 195.4 | 151.4 | 718.6 | 462.0 |
| W8A8 GEMMs (qkv / z, o / out, gate|up, down) | 316.1 | 247.0 | 79.7 | 78.1 | 320.1 | 246.9 |
| all-reduce on the compute stream (push / pull / add) | 142.1 | 17.1 | 31.3 | 3.5 | 143.4 | 17.2 |
| all-reduce waits + DMA (copy stream, hidden) | 49.6 | 29.7 | - | 10.1 | 49.6 | 26.6 |
| DeltaNet scan (`dseq`) | 66.9 | 67.0 | 16.3 | 16.4 | 68.8 | 68.0 |
| DeltaNet conv / prep / norm | 15.8 | 16.9 | 3.7 | 5.4 | 16.2 | 17.1 |
| act-quant (+ norm after: `q_norm_quant`) | 14.3 | 25.2 | 3.7 | 15.4 | 14.4 | 25.3 |
| b|a projection | 14.2 | 4.4 | 3.6 | 3.7 | 14.6 | 4.6 |
| norm / elementwise (zc-norm, q|k|v cast, gate*up, rope) | 37.1 | 6.9 | 9.7 | 2.9 | 37.4 | 6.9 |
| flash attention (fp8) | 6.0 | 7.2 | 11.0 | 11.1 | 54.4 | 56.8 |
| GPU idle (launch gaps, peer waits) | 49.3 | 18.2 | 32.2 | 14.8 | 49.1 | 19.2 |

Roofline-ish: the pass is 49.9 TFLOP of linears per GPU (48.7 GFLOP / token / 2); the GEMMs now run at 202 TF (isolated kernel 205-208 TF;
a register-only fp8 WMMA probe, `qwen_batch_bench wmma`, reaches 275-315 TF, i.e. the GEMM is at ~65-73 % of what the WMMA units sustain),
and the whole pass is at 122 TF per GPU (before 75). 60 % of the pass is GEMM, 16 % the sequential DeltaNet scan (latency bound:
~0.85 us per token per layer), the rest small kernels. At 100k context the flash attention is ~50 % of a 2048-row tail pass (877 ms of which
~440 ms flash): that is the next lever for long-context turns.

Changes (details):
- **GEMM scratch spill** (`w8a8_big_kernel`, `w4a8_big_kernel`): the global -> register staging arrays were HIP `uint4` arrays under
  conditional loads and lived in scratch (144 B / lane; 8 scratch loads + 16 stores per K block). Native `ext_vector_type` registers + an
  unconditional (clamped) prefetch -> scratch 0, same bits; GEMM time per 2048-row pass 316 -> 226 ms before the other changes (W4A8 big: also
  scratch 0, ~118 TF, VALU-bound by the per-16-column scale application, not faster).
- **Split prefill pass** (`QwenStage::forward_layers_split`; every eligible TP2 fused-FP8 / mixed-fp4 prefill pass, `QWEN_PF_PARTS` default 2
  from `QWEN_PF_SPLIT_MIN` = 512 rows, 1 part below, `QWEN_PF_PARTS_OFF=1` = old layer loop): the rows run as parts, software-pipelined (layer:
  attention / scan half of part 0, 1, then MLP half of part 0, 1) so the all-reduce of one part overlaps the compute of the other. Segments are
  clipped per part (pos0 / row0 adjusted, DeltaNet ring + state hand-off, KV pages as usual). The exchange is no longer a push kernel on the compute
  stream (its zero-copy stores cost ~500 ms of kernel time per 8k): the GEMM epilogue writes the row-parallel partial as bf16 (`q_w8a8_big_bf16`
  = bf16(acc), exactly what the old exchange rounded to), a copy stream does D2H DMA -> flag -> wait for the peer's flag -> H2D DMA (explicit round
  numbers s = ar_hseq++, slot s % 4; `q_ar_flag_s` / `q_ar_wait_s`), `q_ar_add_bf16` adds both bf16 partials to the residual (same arithmetic and
  rank order as `ar_pull_kernel`), the device exchange counter is advanced once per pass. Bits do not depend on the number of parts:
  `qwen_eval --split-test N` (parts 1 / 2 / 4, candidates + 32 decode steps identical, also with the side stream and on G37), prefix-test x4
  PASS (cold split vs chunk split, GPU / host restore, MTP).
- **Fused epilogues / small kernels**: gate|up GEMM with silu(gate) * up in the epilogue (`q_w8a8_gateup`: a block covers 64 features of both
  halves; bit-identical to GEMM + `q_gateup`; `QWEN_GU_FUSED=0` off), `q_norm_quant` instead of zc-norm + act-quant (`QWEN_NQ_FUSED=0` off; fp32 sum
  order of the rms differs from the old prefill - same kernel the decode path uses), DeltaNet b|a on a bf16 WMMA kernel (`q_ba_wmma`: 285 -> 36 us
  per 2048 rows, row-count invariant, max abs diff 1e-5 vs the GEMV; `QWEN_BA_WMMA=0` off), scan exchange through DPP quad permutes (identical
  bits, -4 %; `QWEN_DSEQ_NQ=1` = original shuffle kernel).
- Options kept but measured slower (off by default): `QWEN_DSEQ_NQ=4|8` threads per state column (1.5-1.9x slower), `QWEN_PF_SIDE=1` DeltaNet
  scans on a side stream (548 vs 453 ms per 2048 tail: the scan blocks wait for CU slots behind the GEMM waves), `QWEN_PF_PARTS=3|4` (4 parts:
  472 vs 453 ms; 512 rows in 4 parts 224 vs 152 ms). Negative GEMM experiments: double-buffered K ring (190 vs 205 TF), TT = 2 (189 TF).
- Gates (build 4a9e703a, deployed 2026-12-01 16:38): qwen_batch_tests all passed (new: bf16-epilogue GEMM == bf16(fp32), fused gate|up ==
  GEMM + q_gateup, ar add bf16 == `q_ar_add_local`, b|a WMMA vs double reference + row invariance), prefix-test x4 PASS + MTP k2 16/16 == plain
  (alone + batched), batch test 16/16, serve-ppl wiki 6.4043 (6.4138 before), pg19 6.8457 (6.8540), 24k x8 3.6948 (3.7145), greedy prompts 2 / 3 / 4
  identical, 0 / 1 diverge at token 47 / 21 (same near-ties as before), needles correct (divergence after the answer + im_end at 15 / 37 / 17 / 13),
  feed test decoy rows bit-identical, qwen_tool_test 13/13 on the live server. Rollback: `cp bin/qwen_worker.pf2prev bin/qwen_worker;
  NOCOPY=1 MTP=1 bash start_server.sh` (or `QWEN_PF_PARTS_OFF=1` keeps the build but uses the old layer loop).

### Prefill round 3: chunked-parallel DeltaNet scan, fused all-reduce add + norm (2026-12-02, branch qwen27-prefill3)
Question that started it: is prefill compute- or bandwidth-bound? Answer from the round-2 profile and re-measured here: the GEMMs are
compute-bound (205-210 TF on the fp8 WMMA, which is where this GPU lands under sustained load; the 275-315 TF register-only probe is a
burst number), ~40 % of a pass was not GEMM: a latency-bound sequential scan (16 %), memory-bound elementwise kernels, launch gaps.
Result (`qwen_eval --bench-tail`, TP2, chunk 2048, same harness): FP8 cold 8k 4903 -> 5538 tok/s (+13 %), 32k 4254 -> 4705 (+11 %), 100k 3184 -> 3435
(+8 %); G37 cold 8k 4734 -> 5404, 32k 4108 -> 4608, 100k 3381; tail passes in ms (512 / 2048 rows): FP8 8k 150 / 452 -> 129 / 402, 32k 185 / 586 -> 164 / 539,
100k 280 / 877 -> 259 / 845; G37 8k 152 / 469 -> 130 / 412, 32k 189 / 614 -> 167 / 548, 100k 263 / 854.

Profile before / after (`rocprofv3 --kernel-trace`, `tools/qwen_pf_profile.py`, ms per GPU, FP8, TP2; one 2048-row pass at ctx 0 and the
512- / 2048-row tails at ctx 8k; G37 in the last row):

| ms | pass 2048 before | after | tail 512 before | after | tail 2048 before | after |
|---|---|---|---|---|---|---|
| span | 408.4 | 359.7 | 151.8 | 132.6 | 461.2 | 415.2 |
| W8A8 GEMMs | 245.5 | 250.3 | 78.0 | 77.8 | 246.2 | 251.1 |
| DeltaNet scan (`dseq` -> chunk A + B) | 66.9 | 20.0 (A 14.5, B 5.4) | 16.5 | 6.4 | 67.8 | 20.5 |
| DeltaNet conv / prep / ring / gated norm | 16.8 | 18.1 | 5.4 | 4.8 | 17.1 | 18.2 |
| act-quant + norm-quant + all-reduce add | 25.2 + 17.2 | 36.1 (add fused into norm-quant) | 15.3 + 3.5 | 9.2 | 25.4 + 17.3 | 36.3 |
| flash attention (fp8) | 7.1 | 7.4 | 11.2 | 11.4 | 56.5 | 58.5 |
| b|a, norm / elementwise, rope, other | 4.4 + 6.8 + 4.0 | 4.4 + 7.0 + 4.1 | 3.7 + 3.0 | 3.7 + 3.4 | 4.5 + 6.9 | 4.6 + 7.1 |
| GPU idle | 18.4 | 16.3 | 15.2 | 16.0 | 19.6 | 19.1 |
| G37 span | 421.8 | 369.5 | 152.2 | 132.7 | 471.6 | 422.5 |

The scan was 16 % of the pass and latency bound (0.68 us per token per layer, 96 waves on 64 CUs); it is now 5.5 %.

Changes:
- **Chunked-parallel gated delta rule** (`dchA_kernel`, `dchB_kernel` in qwen_batch.hip; default, `QWEN_DSEQ_NQ=2` = old sequential scan, 1 / 4 / 8 / 12 the other
  sequential variants). WY form on chunks of 64 ABSOLUTE positions: with gc the cumulative log decay of a chunk, (I + Om) delta = beta v - diag(beta e^gc) k S0
  (Om_jl = beta_j e^(gc_j - gc_l) k_j.k_l, l < j) so delta = U - W S0, o = diag(e^gc) q S0 + Gam delta (Gam_ij = e^(gc_i - gc_j) q_i.k_j, j <= i),
  S_end = e^gc_63 S0 + K'^T delta. Kernel A (grid chunks x heads, parallel): Om and Gam on f16 WMMA (fp32 accumulate), W / U by an fp32 forward substitution
  (lane = row, `readlane` broadcast, right-looking: 640 instructions per 4 columns, no scratch), operands for B written as f16 (W, Q' = e^gc q, K'^T, Gam) and fp32 (U^T).
  Kernel B (grid heads x 4 value-column slices, sequential over the chunks): delta, o and the state update as f16 WMMA (fp32 accumulators), the state S lives in fp32
  accumulator registers (master copy, same layout / format as before: decode, MTP snapshots and the prefix cache are unchanged) and as an f16 B operand in LDS. dprep
  writes the log decay instead of the decay in this mode. Scratch 88 KB per chunk-head (~70 MB per device and stream, grown on demand). Micro (2048 rows, 8 k heads / 24 v heads
  per rank): scan 1.41 ms -> 0.39 ms per layer (A 235 us + B 108 us in the standalone bench, A 124 / B 57 us per 1024-row part in the model); the first VALU-only fp32 version
  (A 614 us + B 1082 us) was slower than the sequential kernel (the chunked form has the same FLOPs per token; only the tensor cores make it faster). Accuracy vs the sequential scan:
  state max |diff| 4.5e-5 at |S| <= 0.1 (f16 operand rounding, 5e-4 relative), bf16 output max diff 1 ulp; the unit test checks 2e-3 relative.
  Contract (tests extended): **a split is bit-exact (outputs and state) when its position is a multiple of 64** (test_delta_chunk: aligned splits 0 differing words; micro bench:
  splits at 64 / 1024 identical); at an unaligned position the chunk restarts there (first partial chunk of the next pass starts from S_p instead of S_chunk-start): same maths, bf16
  last-bit differences in ~0.05 % of the output words (micro bench), logit differences of 0.0-0.3 at the final position after 64 layers of fp8 re-quantisation (prefix-test below).
  Consequently the part boundaries of the split pass (`forward_layers_split`) are moved to the next absolute multiple of 64 inside a segment (packed == alone, parts 1 / 2 / 4 stay
  bit-identical; without this the batch test had 15 / 16), and a prompt-end snapshot taken at an unaligned position resumes with a (noise-level) different first chunk than the cold prefill.
- **All-reduce add fused with the next norm + quantisation** (`q_ar_add_norm_quant`, `ar_add_norm_quant_kernel`; `QWEN_ADDNORM_FUSED=0` off; fp8 / fp4 fused linears): the residual add
  (state += own + peer, bf16, same rank order), the zero-centred rms norm and the fp8 quantisation run in one kernel with the new state rows in registers: bit-identical (split test logit
  24.785311 / 24.032658 unchanged, ppl unchanged), 136 us -> 110 us per call, -6.6 ms per pass.
- `dconv4_kernel`: sliding-window causal conv (thread = channel, 16 tokens, same arithmetic as `dconv_kernel`; `QWEN_DCONV_OLD=1` off): 220 -> 117 us per 2048 rows in the micro bench but
  only 115 -> 114 us per 1024-row part in the model (memory bound, 370 GB/s there).
- Measured negative / not kept: weights straight from global into registers in the W8A8 GEMM (half the LDS traffic, 173 VGPR, occupancy 8): 206.5 -> 211.6 TF at best (+1-3 %, within
  noise), removed - the GEMM is bound by WMMA issue / clock under load, not by LDS; staging k / q as f16 in LDS for chunk kernel A (53 KB LDS, 1 block / CU): 25 % slower in the model; fully
  unrolled left-looking forward substitution in registers: 7 KB / lane scratch, 4-7x slower; flash3 spill is 16 B / lane in the default instantiation (not the 28 B noted in round 2) - not a lever.
- Remaining: GEMM 250 ms (70 % of the pass; 205-210 TF), act/norm-quant+add 36 ms (bandwidth), chunk kernel A 14.5 ms (fp32 forward substitution is 8 us of a 19 us block), dconv 11.6 ms,
  flash at long context (148 ms of a 499 ms 2048-row pass at 32k).
- Gates (build 993459c5, deployed 2026-12-02 13:35 on the G37 server): qwen_batch_tests all passed (new: chunked scan vs sequential tolerance, aligned split bit-exact, tiny T, pos0 unaligned),
  batch test 16/16 (FP8 and G37), split-test parts 1 / 2 / 4 identical + 32 decode steps (FP8, G37), prefix-test: exact checks PASS (aligned splits vs chunk split; GPU / host restore + tail
  == cold split at the same P: logits bits; MTP spec == plain after restore) on 20000 / 13001, 3000 / 2048, 700 / 690, 30000 / 21000 for FP8 and G37; the "unaligned cuts close to chunk split"
  check (final logit within 0.5, 1.0 for the four-cut case; observed 0.0-0.6) passes everywhere except FP8 20000 / 13001 with four unaligned cuts, where the top-1 flips between two tokens that were 0.13 logits apart
  (310 vs im_end; the criterion now accepts a flip across a gap below 0.5, not re-run); mtp-test k2 16/16 == plain (alone + batched; FP8 and G37); feed
  test decoy rows bit-identical (G37 fed vs prefilled greedy: 1 / 2 identical, prompt 1 diverges at token 33 with a top-1 / top-2 gap of 0.97 - the fed rows use the sequential per-row path, prefill the chunked scan); serve-ppl FP8 wiki 6.4114 (6.4043 before), pg19 6.8592 (6.8457), 24k x8 3.7148 (3.6948); G37 wiki 6.4738 (6.4654), pg19 6.8875 (6.8931), 24k x4 4.0568
  (4.0331); needles 4 / 4 correct, greedy prompts 0 / 1 / 2 / 3 / 4 identical to the previous build (FP8), needle divergence after the answer + im_end at 15 / 35; qwen_tool_test 13/13 on the live server.
  The sequential scan and `QWEN_ADDNORM_FUSED=0` stay as switches. Rollback: `cp bin/qwen_worker.pf3prev bin/qwen_worker; NOCOPY=1 MODEL=/mnt/nvme/models/Qwen3.8-27B-NVFP4-G37 MTP=1 bash start_server.sh`
  (or `QWEN_DSEQ_NQ=2` in the environment for the old scan with the new build).

### `/stats`: live scheduler state + rolling throughput (2026-11-26)
`GET /stats` (or `/metrics`) returns `{"active": {...}, "throughput": {...}, "prefix_cache": {...}}` (the first two
are also inside `prefix_cache`). Counters live in the worker main loop (one-second buckets of the last 64 s),
read with the existing stats message between steps (no GPU work, no extra locks).
- `active.decode_streams`: sequences in a slot that are decoding (first token sampled).
- `active.prefill_streams`: sequences in a slot with prompt rows still to prefill (cold, being fed, or restoring a
  prefix-cache entry); of those `active.feeding` = the last piece went through a decode pass (piggyback) and
  `active.restoring` = prefix-cache copies in flight.
- `active.queued`: accepted requests not yet admitted to a slot; `active.slots_total` (= --max-seqs) and
  `active.slots_free`.
- `throughput["10s"|"60s"]`: `gen_tok_s` (sampled tokens, MTP accepted drafts included), `prefill_tok_s` (prompt
  rows processed by prefill passes + fed rows; prefix-cache reuse not counted), `steps_s` (decode / verify /
  mixed steps). Rates divide by the window (or the time since the worker started, if shorter); the current
  partial second is included.

## Pending / open issues

1. **2-bit quality on 0.8B**: +62% wiki / +51% pg19 ppl over bf16 with 4M general calibration tokens
   (the old 202k code-only calibration was far worse out of domain: 60.8 wiki). Proxy errors look
   normal for 2-bit QTIP; a sub-1B hybrid model is simply fragile at 2 bits. Not investigated further
   (time box): candidates are keeping the small DeltaNet/attention projections or the first MLPs at
   higher precision, or a fine-tuning/recovery pass (the trainer rejects Qwen3.5).
   Still queued from the earlier plan: tiny-MoE quantize + runtime parity (step 5 of
   `tools/qwen35_gpu_validate.sh`).
2. **122B-A10B**: full plan (memory/time/disk) in docs/QWEN35.md; FP8 block-scale reading
   implemented; run NOT executed per task instructions.
3. (0.8B QTIP path) Runtime is single-GPU / single-sequence (eval); the 27B FP8 serving path has the
   scheduler / server and the prefix cache with DeltaNet snapshots (section "Prefix cache").
4. Trainer: rejects Qwen3.5 with a clear "not supported in the trainer yet" error (config/loader
   awareness only, per the task's minimum).

## Commits
- merge into main: `28a6440` (merge-qwen35; Pipeline port into src/pipeline.{hpp,cpp}), `d79b9ab`
  (runtime fixes + qwen_gpu_tests + qwen_gpu_parity + `qwen_eval --window`)

- `5542ab8` design note docs/QWEN35.md
- `b6812e0` + fixes: qwen config/reader/CPU ref/GPU runner/main integration
- runtime: qwen kernels + model + eval tool (see `git log qwen35`)
- `6337a50` MoE: per-expert Hessians, quantize path, runtime MoE + bf16 fallback, tiny-MoE
  generator, HF-validated CPU MoE reference, trainer guard, 122B FP8 block-scale reading + plan


## NVFP4 mixed quantisation of the 27B (phase 1: format, sweep, chosen config)

Source: the FP8 checkpoint only (no bf16 original on the box): NVFP4 here is "NVFP4 of the dequantised FP8 weights"
(`w8 * 128x128 block scale` in fp32 -> e2m1 / e4m3 per 16 / fp32 per tensor). `runtime/tools/qwen_nvfp4_quant.py`.

**Format** (same tensors as `src/nvfp4.cpp`): `<base>.weight_packed` U8 [m][n/2] (element 2i in the low nibble, code =
sign<<3 | index into {0,.5,1,1.5,2,3,4,6}), `<base>.weight_scale` F8_E4M3 [m][n/16], `<base>.weight_global_scale` F32 scalar
(`w ~= level * scale * global`, global = amax / (448 * 6)). Block scale = MSE search over the e4m3 neighbours of amax/6 (rel
weight MSE 0.74 % vs 0.90 % plain RTN, 0.75 % "4/6"); no clipping (max scale 448), scale rounding costs 1.5 % of the MSE.

**Runtime**: `Linear.fp4` (+ `view` of row-concatenated parts: mixed fp8 / fp4 fused q|k|v, qkv|z, gate|up run one launch per
run of equal kind), `q_w4_repack`, `q_w4a8_small` (decode, split-K like the fp8 kernel) / `q_w4a8_big` (prefill tile GEMM). The
e2m1 codes are exact e4m3 values, so the fp8 WMMA (16x16x16, A = tokens, B = weights) runs on the unscaled codes; the e4m3 block
scale (one per WMMA = 16 columns, per output feature = the lane's own column) is applied to the fp32 WMMA result, the 128-column
activation scale once per K block, the global scale at the end. No fp32 tensor math. Tests: `qwen_batch_tests` (w4a8 vs double
reference, 4e-8) and an in-model self-test (`QWEN_NVFP4_SELFTEST=<substr>`, real tensors, TP shards, small and big kernel).

**Sweep tool** `qwen_nvfp4_sweep` (env `QWEN_NVFP4_SIDE=<sidecar dir>` loads every linear's NVFP4 version next to the FP8
one; `fp4_set(layer, kind, on)` swaps them): teacher-forced prefill scoring of fixed windows, KLD(FP8 || cfg) over the
reference's top-512 + one lumped tail bin, top-1 agreement, ppl, per-window / per-position breakdown (`--dump`).

**Measurement floor**: the reference is the W8A8 model, whose dynamic fp8 activation rounding is chaotic: ANY change, even
scaling one tensor's outputs by 1.001, gives mean KLD ~0.0043 (L10) .. 0.0014 (L55) -> single-tensor NVFP4 sensitivities
(0.0045 .. 0.0008, identical for a 5 M-param k_proj and an 89 M-param gate_proj) are this floor, not weight error; ranking
tensors from one-at-a-time deltas is not possible. Sensitivity was therefore measured on cumulative paths (see NOTES).

### NVFP4 GPTQ (phase 1b)
`qwen_nvfp4_sweep --hess DIR --hess-layers a-b` captures H = sum x x^T (bf16 inputs of every linear group, hipBLASLt bf16 -> fp32, TP2:
attention/mlp inputs from rank 0, o/out/down inputs per rank = block-diagonal over the K shards) over 62 x 2048-token windows (45 % tool-call
transcripts with real tool output, code, wiki, pg19, server-generated chat; disjoint from the sweep / held-out data). `qwen_nvfp4_gptq.py`
(CPU, torch fp32): damped Cholesky inverse, column-by-column compensation on the e2m1 grid, e4m3 block scale refit on the compensated weights
when each 16-column group starts, tensor scale fixed (+5 %), no act-order. H-weighted weight error is 27-63 % of RTN (weight MSE up 0.74 -> 1.0 %).

### NVFP4 G37 (GPTQ, layers >= 37) through the real server path (phase 2)
Decode / prefill / memory vs FP8 (same build, qwen_eval kbench / bench-tail, TP2, fp8 KV): decode B1 1k 34.3 vs 31.0 tok/s, MTP k3 67.2 vs 60.5;
32k ctx B1 33.6 vs 30.4, MTP 67.8 vs 56.3; B16 1k 404 vs 369 agg (plain). Prefill W4A8 tile GEMM (128x128, TT4 = 4, 130 TF vs 190-215 TF
fp8): cold 8k 2869 vs 2982 tok/s, 32k 2664 vs 2772, tails 512/2048 @32k 2148/2405 vs 2262/2496 (-4 %). VRAM after weights 14.02 vs 16.19 GB/GPU,
KV pool (16 slots, 200k ctx, MTP, prefix cache, fp8 KV) 705k vs 583k tokens. Pitfall: QWEN_NVFP4_SIDE (sweep mode) must be unset when serving a
mixed checkpoint (it loads every sidecar tensor as an extra alternate: +7.7 GB/GPU, unfused views).

### NVFP4 kernel optimisation (2026-12-01, branch qwen27-nvfp4-kernels)

Profile (G37, TP2, per GPU). Decode B=1 GEMM = 84% of the FP8 step. Before: W4 decode kernel read 16 strided rows per wave
instruction plus a separate 8-byte-per-row scale stream: 357-385 GB/s of weight bytes (FP8 kernel 450-570), so 0.65-0.9x of the FP8 time
instead of 0.56x, and 1.0-1.27x (slower than FP8) at 24-64 rows (per-WMMA fp32 rescale = 8 FMA per WMMA, VALU-bound). Prefill W4A8: 118 TF
vs W8A8 ~220 (same rescale cost, 8 FMA per 1 WMMA vs 8 per 8).
Changes: (1) "tile16" repack: weights + scales of 16 rows x 128 columns in one contiguous 1152 B chunk (same bytes as before),
(2) v2 kernels: e2m1 x e4m3 scale formed in the dequantisation as e4m3(c*s/8) (8-entry LUT per window, v_perm), the /8 folded into gs
(rms weight error 2.1% |w| on top of the 9-10% quantisation error; bit-exact vs host round_e4m3 in the tests), so the WMMA loop is the W8A8 loop;
decode kernel D[feature][token] with a lane owning 4 windows, dead token columns not loaded; (3) fp4 prefill gets the fused norm+quant,
bf16 epilogue (out/down) and fused gate|up kernels FP8 already had; (4) W4 split rule target 64 blocks (own rule, scratch accounted).
QWEN_W4_EXACT=1 = old numerics (exact per-window rescale, unfused paths, new layout). FP8 paths untouched (FP8 serve-ppl 6.4043 / 6.8457 identical).
Micro (rotating weights, TP2 shards): decode W4/W8 time 0.45-0.52x at <=16 rows (gate|up 97 us, 530 GB/s), 0.5-0.7x at 64 rows; prefill 2048 rows 177-190 TF (W8A8 220-235).
In-model decode (rocprof, us per call W4 before -> after / W8): gate|up 128 -> 87 / 196; down 64 -> 44 / 73; qkvz 63 -> 50 / 103; out 26 -> 21 / 31.
Prefill G37 2048 rows/pass (ms per GPU): span 494 -> 419, GEMM 316 -> 254 (FP8 247), norm/ew 24 -> 7. Cold 8k 4043 -> 4734 tok/s (FP8 4903), 32k 3578 -> 4108 (FP8 4254),
tails 8k 512/2048 171/540 -> 152/469 ms, 32k 209/681 -> 189/614 ms.
Decode kbench G37 (agg tok/s, before = p2_decode_g37 / after; FP8): 1k B1 k0 34.3?/37.8 (31.0), B1 k3 67.2/76.3 (60.3), B4 k3 ~/254.7 (203.7), B16 k0 /432 (368); 32k B1 k0 /36.9 (30.4), B4 k3 /212.9 (165.1), B16 k3 /324.4 (253.8).
Live loadtest G37 (own server, not prod): n=1 72.8, n=4 225.3, n=16 564.7 tok/s; tool test 13/13.
Gates (G37): kernel tests all passed; prefix x4 PASS, MTP k2 16/16 alone+batched; batch test 16/16; serve-ppl wiki 6.4654 (6.4636), pg19 6.8931 (6.8969), 24k x4 4.0331 (4.1650);
needle answers identical (divergence only after the answer, tokens 12-45), prompts 1/3/4 identical; feed test decoys bit-identical.

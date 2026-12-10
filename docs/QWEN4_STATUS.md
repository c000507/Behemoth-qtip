# Qwen4-35B-A3B status (branch qwen4-moe, worktree Behemoth-qtip-q4)

## Stage 0: reference + math (done)
- docs/QWEN4_MODEL_MATH.md: exact math, checkpoint layout, 27B delta checklist.
- runtime/tools/qwen4_ref.py: CPU fp32 reference reading the real checkpoint (FP8 expert / n-gram dequant on the fly), per-layer dump, MTP.
- runtime/tools/qwen4_ref_check.py: tiny random-weight HF `Qwen4MoeForCausalLM` vs reference, real checkpoint layout, sparse QSA active.
  Agreement ~1e-6 relative (layers, routers, final hidden, logits, n-gram ids); MTP layer vs HF layer 4e-8. Mutation tests (PLE, tail, dense, EOS) fail as they should.
- Real weights (Qwen4-35B-A3B-FP8, 179-token prose passage from the model README, all 40 layers, 13 s on 48 CPU threads):
  teacher-forced NLL 2.298 (ppl 9.96), top-1 accuracy 0.528; MTP draft acceptance vs trunk argmax 0.697 (top-1 vs true token 0.435).
  Plausible for a short technical passage; MTP acceptance in the expected range, so fc order / pre-mixer hidden / position convention look right.
  Dump: .229 /mnt/nvme/q4/ref_prose0.pt (res_out per layer, logits, mtp.logits); venv /mnt/nvme/q4/venv; sources /mnt/nvme/q4/ref.
- Caveat: one short passage; no HF run on real weights (random-weight HF check covers the math). Longer-text ppl and >2051-token (sparse) runs still to do.

## Stage 1: loader, config, tensor mapping, memory plan, TP vs EP (done; engine builds, first GPU run blocked by the HC kernel)
- Integration point: in place in `QwenStage` (runtime/src/qwen_model.cpp, new code in runtime/src/qwen4_stage.inc), so paged KV, slots,
  TP threads, graphs, prefix cache and MTP plumbing are reused. `QwenRuntimeConfig::read` accepts `qwen4_moe` (hc, indexer, PLE layer,
  sigmoid DeltaNet gate). `QwenStage::load_q4` consumes the host agent's `q4::Config / Checkpoint / expected_tensors / extract /
  pack_experts` (TP slices and expert packing are theirs) and uploads per rank: bf16 attention / DeltaNet / router (+ shared-gate row) /
  HC / indexer tensors, one packed FP8 expert blob per layer, the shared expert re-quantised to FP8 128x128 at load (kernel layout),
  embed (replicated), lm_head vocab shard, final HC mixer. `forward_chunk_q4`: embed -> `q4_hc_expand` -> per layer `q4_hc_read` ->
  DeltaNet (`q_delta_chunk2`, sigmoid gate) or dense QSA (flash prefill) -> bf16 partial -> host-staged exchange -> `q4_hc_write`; MoE via
  `q4_moe_forward`; final mixer into `state`, bf16 lm_head. Guard: positions > 2050 throw (sparse selection is stage 4; QWEN4_ALLOW_DENSE=1
  runs dense anyway). Builds on .229 (build dir /mnt/nvme/q4/src_tree/runtime/build-rocm).
- Measured VRAM after weights: 20.21 GB per GPU (plan 20.3), so ~11 GB per GPU remain for KV / states / activations.
- TP vs expert parallel, decided from real routing (reference dump of a 4262-token text, router choices of all 40 layers, random decode
  batches): expert weight bytes read per GPU per layer, TP (half-width experts, every touched expert) vs EP (full experts, only the local
  half, step time = max of the two GPUs):

  | B | touched experts | TP MiB/GPU | EP MiB/GPU (max) | EP/TP |
  |---|---|---|---|---|
  | 1 | 8.0 | 12.0 | 15.4 | 1.29 |
  | 4 | 26.8 | 40.2 | 46.1 | 1.15 |
  | 16 | 73.0 | 109.6 | 118.0 | 1.08 |
  | 32 | 105.7 | 158.6 | 168.1 | 1.06 |
  | 64 | 145.8 | 218.6 | 228.8 | 1.05 |

  TP reads 5-29% fewer bytes on the critical GPU at every batch size, merges routed + shared into the single per-layer all-reduce, and EP
  would need a host all-to-all (no P2P). Decision: **TP-sharded experts** (intermediate 512 -> 256, as the host/kernel agents built).
  Expert traffic at B=32 is only ~41% of the experts (routing is concentrated), ~6.3 GB/GPU per step for 40 layers (~10 ms at 650 GB/s).
  Still to confirm with kernel timings once the grouped GEMM is GPU-validated (kernel agent).
- Finding for stage 3: the reference WITHOUT PLE gets ppl 62.6 on the 179-token passage versus 9.96 with PLE: PLE is essential for quality.
- First GPU window (w1, 15:01-15:05, prod restarted): the engine loaded both ranks (20.21 GB each) and faulted in `q4_hc_mix_kernel`
  (memory fault, first layer) of the kernel agent's committed `qwen4_hc.hip` (commit message says untested on GPU). Their working tree has
  a large uncommitted refactor of qwen4_hc/qwen4_moe (new slots / expert-parallel API), so I did not overlay it.

## Stage 2: dense-attention text path on real weights (done, no PLE, positions <= 2050)
- Merged qwen4-kernels 15aaf6b (GPU-validated HC v2 / MoE kernels); engine adapted to the v2 HC API (xn buffer, gain_next).
- Run (window w2, TP2 on .229, 179-token prose passage, `qwen_eval --ppl`, load 27.6 s): **ppl 63.57** vs CPU reference (fp32, no PLE) 62.62
  and the reference executed in plain bf16 (`--round-bf16`) 64.20: the engine is inside the bf16 noise band (+1.5% vs fp32).
- Per-layer residual stream relative error vs the fp32 reference (engine / bf16-emulated reference): L0 1.7% / 0.4%, L8 3.9% / 1.4%,
  L16 8.0% / 4.4%, L24 16% / 11.5%, L39 15.7% / 11.3%; activation rms matches to 0.2% at every layer. The error grows like noise through
  the 40 layers (and top-k router flips), it is not a localised fault. The engine is ~3-4x the bf16 noise early on (fp8 expert activations
  per token x 128, fp8 shared expert), which is the expected cost of the W8A8 MoE path.
- Throughput of this first (unoptimised, host-staged exchange, no graphs) path: 197 tok/s prefill on 179 tokens.
- Tooling: /mnt/nvme/q4/win.sh (flock gpu_window2.lock; fixed: prod server must not inherit the lock fd), cmp_layers.py, ref_prose0_nople*.pt.

## Stage 3: PLE (n-gram) injection (done)
- New: runtime/src/qwen4_ple.hip + include/behemoth/qwen4_ple.hpp (fp8 row dequant, key/value gate + normed rows, dilated k4 causal conv with a 9-row
  history, residual add), host staging through the host agent's `NgramHost::stage` on the calling thread into a pinned buffer (one 20 GB table
  shared by both ranks, PLE computed redundantly on both ranks), key/value projections as bf16 GEMMs, `q4_hc_norm` after the injection.
  Per-sequence state today: `PleSeqState` (2 token ids) + `ple_hist` (9 rows x 8192 bf16, copied to the front after every chunk), reset with the slot.
  QWEN4_NO_PLE=1 disables it (stage-2 comparisons).
- Window w3 (TP2, same 179-token passage, `qwen_eval --ppl`): **ppl 10.10** vs CPU fp32 reference 9.955 (+1.4%, the same offset as stage 2 without PLE: 63.57 vs
  62.62), 204 tok/s (unoptimised path). Without PLE the model is at ppl 63.6, so the n-gram path is carrying the quality as expected.
- Open for serving: per-slot PLE state (hash ids + 9-row history per slot / snapshot entry / MTP verify row), chunk-boundary correctness of the history (chunked prefill
  copies the last 9 rows; to be gated by a split-vs-single-chunk test in stage 5).

## Stage 5 (MVP): batched serving on port 8031 (no MTP, no prefix cache yet, context <= 2048 until the sparse selection lands)
- Serving pieces: `decode_enqueue_q4` (batched decode pass: bf16 GEMV decode linears, `q_rope_b` + `q_attn_bt` over the paged fp8 KV, `q_delta_b`, HC / MoE kernels,
  final mixer + bf16 lm_head + top-k), HIP-graph captured per bucket by the existing `decode_launch`; prefill passes carry packed segments (attention / DeltaNet / PLE per
  segment); PLE per slot (host hash state + device 9-row history ring; decode kernel `q4_ple_decode`); the host-barrier exchange is replaced by a device-flag
  exchange of bf16 partials (`q_ar_push_b16` / `q_ar_pull_copy`, graph capturable). Server: the 27B OpenAI server with the host branch's `--chat-format qwen4`
  (auto-detected), script /mnt/nvme/q4/srv.sh start|stop|log (port 8031, worker bin/q4_worker, 16 slots, fp8 KV, chunk 512).
- Correctness: serving-path ppl (prefill 16 + 160 teacher-forced batched decode steps, top-64 truncated) 8.62 vs CPU reference 8.84 over the same predictions;
  `qwen_tool_test` 13/13 on 8031 (single / typed / parallel / multi-turn / streaming / tool_choice), coherent code generation.
- Speed (first serving numbers, 2 x R9700, TP2, fp8 KV, plain decode, no MTP):

  | batch | decode step | per-seq tok/s | aggregate tok/s (`--bench-ks 0`, ctx 512 / 1536) | end-to-end server (`loadtest.py`, 256 tokens) |
  |---|---|---|---|---|
  | 1 | 9.95 / 10.06 ms | 100 | 100 | 99.6 |
  | 4 | 13.5 / 13.6 ms | 74 | 297 / 294 | 245.8 |
  | 16 | 16.4 / 16.5 ms | 61 | 975 / 967 | 670.2 (TTFT p50 0.22 s) |

## Sparse attention + MTP (merged qwen4-sparse 590177b; MTP head implemented)
- Sparse (stage 4) integrated in prefill (per segment) and decode (index_append -> select -> gathered e4m3 attention; compressed-key pool 4 KB / KV page, 2 KB raw-key ring / slot / layer). 2050 guard removed.
  Gates: serve ppl 4007-token prefill + 254 teacher-forced decode steps 2.0918 vs CPU reference 2.0739 (positions 4006..4259, top-64 truncated); short 8.488 (ref 8.84).
  Long context on 8031 (`needle.py`, README filler, chat API, temperature 0): needle 9/9 at 16k / 32k / 53k tokens, depths 0.1 / 0.5 / 0.9; prompt processing ~6.3k tok/s;
  `qwen_tool_test` 13/13.
- MTP head (hybrid layer on the 4-stream residual): pre-mixer hc rows kept per slot (`hslot`, 4 rows x 8192), MTP K/V + indexer keys written for every prompt row and
  every plain decode step, draft passes (MTP / chained MTPC), verify passes with T = k+1 rows per sequence (DeltaNet `q_delta_bt` with snapshot entries, PLE verify kernel with
  uncommitted pending rows + `q4_ple_commit` on accept, hash state advanced by the accepted count).
  Greedy MTP == plain greedy for a single sequence (4/4 identical, k = 1 and k = 3); acceptance (alone) k=1 0.845, k=3 d1/d2/d3 0.756 / 0.382 / 0.308.
  Step times, ctx 1024, TP2, fp8 KV (`--bench-ks`): 

  | B | k=0 | k=1 | k=2 | k=3 |
  |---|---|---|---|---|
  | 1 | 10.35 ms, 96.6 tok/s | 14.31 ms, 131.1 | 17.62 ms, 149.6 | 19.60 ms, 164.4 |
  | 4 (agg) | 13.88 ms, 288 | 17.29 ms, 434 | 19.01 ms, 555 | 23.25 ms, 554 |
  | 16 (agg) | 17.17 ms, 932 | 29.28 ms, 1025 | 49.5 ms, 852 | 83.4 ms, 618 |

  At B=16 the verify rows (B x (k+1) up to 64) are GEMV-pass bound (8 rows per pass re-read the bf16 weights), so only k<=1 pays; the bf16 skinny GEMM of the kernel brief fixes this.
- Open: batched MTP greedy diverges from plain-alone for 3 of 4 prompts (see below).

## Batch invariance and the intermittent fault (investigation log)
- Plain batched decode vs decode alone (`--batch-test`) diverged; MTP batched greedy diverged likewise. Bisected with `qwen_eval --rowcheck` / `--packcheck` / `BATCHTEST_SEQ_PREFILL`:
  * batched DECODE is bit-exact: B = 2 / 3 / 4 / 8 identical rows == B = 1; distinct-content rows (each row vs its own B = 1 run, 40 steps, B = 2 and 4, PLE on and off) 0 mismatches; with graphs, without graphs, launch-blocking.
  * `--batch-test` with each prompt prefilled separately (not packed): 4/4 identical, twice. Packed multi-prompt prefill: diverges.
  * packcheck (N identical prompts in one packed pass): segments differ from each other and from a separate prefill with the default bf16 projections (per-layer dump: segment 1 vs segment 0 already differs at layer 0, 10 rows, 6.5e-4, then spreads through the DeltaNet recurrence / 40 layers). With `QWEN4_FP8_LIN=all` (row-invariant fp8 prefill GEMMs) the segments are bit-identical to each other and to a separate prefill (0 / 36 decode row-steps differing, cand logit diff 0, PLE on and off).
  * Cause: the hipBLASLt bf16 GEMM used for the prefill projections is not invariant to the row's position / the pass's row count (the 27B serving path avoids it for this reason). Fix direction: fp8 (or a row-invariant bf16) prefill linears by default. Quality gate for fp8 linears still open (see below).
- Intermittent fault, separate from the above: identical runs differ (prose0 ppl 10.006 .. 10.312 over 12 identical runs; long0 ppl default 3.2366 / 3.2231 / 3.2274, fp8 linears 3.2778 / 3.2764 / 3.2433; fp8 serve-ppl 2.019 vs 2.205 (reference 2.074)) and ~1 in 12 (kernel agent: ~20%) short runs end in NaN.
  `QWEN4_NANCHK=1` (per-stage NaN scan of the prefill pass) located the first bad stage of a NaN run at **rank 1, layer 0, MoE output** (5808 non-finite of 179 x 2048), everything checked before it (attention hc mixed, out-proj, exchange, residual) finite. Handed to the kernel agent (MoE / hc kernels) with the repro; extra checks on the MLP hc read were added to separate hc from MoE.

## Determinism fix, row-invariant prefill, MTP + prefix-cache verification, server run (2026-12-04/05)
- Root cause of the run-to-run variation and the intermittent NaN: `q4::Checkpoint::map_file` was not thread safe (pack_experts runs 8 threads per rank, both ranks load concurrently; the pointer was
  published before `data_off`): ~10% of the packed expert blobs per process read from the safetensors header instead of the tensor. Fixed (mutex + publish last, commit b109b86, kernel agent).
  After the fix identical processes are bit-identical (prose ppl 10.0945 x8, long0 3.2274 x3 bf16 / 3.2724 x3 fp8-linears, serve-ppl 2.0566 x2).
- Batched == alone: prefill projections now use the row-invariant `q4_gemm_bf16` (64-row blocks) instead of hipBLASLt, whose result depended on the row's position / the pass's row count (packed prefill of identical
  prompts differed per segment from layer 0, 6.5e-4, amplified through DeltaNet + 40 layers). packcheck 4 x 100: 0 segments differ, equal to a separate prefill; `--batch-test` 4/4 and 8/8 identical; distinct-row rowcheck
  B=4 40 steps 0 mismatches. (`QWEN4_HIPBLASLT_PREFILL=1` restores the old path for benchmarking.)
- Prefix cache tests (w24, N/P = 900/320, 1500/700, 3000/2100, 4200/3000, without and with the MTP head): GPU snapshot + pages + tail == cold split at P (bits), host tier restore into permuted pages (bits),
  greedy tokens identical, MTP greedy after restore == plain, 64-aligned split invariance (bits): all PASS in all 4 configs (below and above 2050). The tolerance checks for UNALIGNED cold splits vs an unsplit prefill
  failed in 5 of 12 cases at default (logit shifts 1 to 3.5: DeltaNet 64-grid chunk restart + this network's noise amplification) and passed at N=1500/3000 under FULL; they are not a cache-correctness property.
- MTP (alone and batched, distinct prompts, vs plain greedy): B=2 k=1 2/2, B=4 k=2 4/4, B=8 k=3 8/8; prompts > 2050 tokens (2262 to 3300 tokens): B=4 k=2 4/4, B=8 k=3 8/8; acceptance d1 0.73 to 0.87, d2 0.37 to 0.47, d3 0.28 to 0.29.
- fp8 switches: all 12 switch combinations run (an fp8 + MTP fault was my bug: MTP decode code used bf16 weights that FP8_LIN does not upload). Decode step ms B=1/4/16 (ctx 1024, MTP head loaded, k=0):
  defaults 9.29/10.05/13.00; FP8_LIN=lm,idx 8.88/9.58/12.46; FP8_LIN=all 8.17/8.80/11.59; FULL 6.88/7.80/10.88 (145 tok/s plain B=1); FULL + MTP k=1 8.83 ms, 2.00 tok/step, 226 tok/s B=1, 770 agg B=4, 1503 agg B=16.
- Quality gate (ppl, TP2; CPU fp32 reference 9.955 / 2.0739): default short 10.2089, long0 3.2168, serve 4007+254 2.1616, serve 16+1500 4.5318; lm,idx 10.3142 / 3.2389 / 2.1272 / -; FULL 10.3774 / 3.2724 / 2.1795 / 4.6280
  (FULL vs default +1.7% short, +1.7% long, +0.8% 254-step, +2.1% 1500-step). Under FULL: greedy MTP == plain (B=4 k=2 4/4), prefix tests PASS.
- Server run (port 8031): FULL env + MTP k=1 + prefix cache (host tier 64 GB, 128 snapshots) + max-context 200000 (script /mnt/nvme/q4/srv_full.sh): KV pool 1,421,056 tokens (7 sequences at 200k, 44 at 32k, 16 slots at 8k).
  qwen_tool_test 13/13; needle 9/9 (35k, 107k, 192k tokens, depths 0.1/0.5/0.9); cold prefill ~6.5 to 7.0k tok/s; agent replay (23 turns to 64k): hits 22/22, cached/prompt 0.926, mean TTFT 0.56 s;
  turn-2 restore TTFT 0.04 / 0.04 / 0.06 / 0.11 s at 2k / 8k / 28k / 96k vs cold 0.31 / 1.3 / 4.45 / 15.0 s; loadtest 182 tok/s (1 stream), 488 agg (4), 911 agg (16), 921 agg (32, 16 slots).

## Structured outputs (response_format) on the Qwen4 server (2026-12-05)

OpenAI `response_format` `{"type":"json_object"}` and `{"type":"json_schema","json_schema":{"name","strict","schema"}}` on
`/v1/chat/completions` (stream and non-stream). Reused from the Behemoth grammar core: `json_schema.cpp` (JSON schema -> GBNF,
exact integer ranges, enum/const, anyOf/oneOf, $ref/$defs, minItems/maxItems, ...; unsupported keywords throw) and the
`gbnf.cpp` pushdown matcher (memoized state transitions). New: `runtime/src/qwen_constraint.cpp` (+ header): byte-level
constraint over the real tiktoken vocabulary (`tiktoken.model` read by the worker: ids < 248320 map to raw bytes, specials to
none; a codepoint may be split across tokens, partial UTF-8 is carried). The old 32768-id `Vocabulary`/bitset is not used.

Mask application. Only the top-64 candidates of a row reach the host (GPU `q_topk`), so no full-vocabulary mask is built:
the sampler sees the candidates the grammar accepts (per-candidate byte stepping, ~8 us/step on the CPU, memoized in the
matcher). Greedy = the highest-logit allowed candidate = exactly the masked argmax whenever one is in the top 64. Sampling
renormalises over the allowed candidates of the top 64 (temperature/top-p/top-k apply to them). If none of the 64 is allowed,
the lowest-id allowed token is forced (vocabulary scan; in practice a structural token such as `"`, `}`, `,`). Approximation:
a long-tail allowed token below rank 64 is never sampled (a mask before `q_topk` would remove it; not done: it needs a
per-row mask upload into the HIP-graph decode).
End: when the root value is complete only the stop ids are allowed (no trailing whitespace); stop ids are rejected before.

MTP. Constrained sequences speculate. The verify pass is judged under the grammar state advanced over the drafts: row t's
candidates are filtered by the state after drafts 0..t-1, and the filtered distributions go through the unchanged
`spec_verify` (greedy exact match / min(1,p/q) with residual resampling), so an unmasked draft can never be accepted (its
filtered probability is 0). Drafts are drawn from the MTP distribution filtered by the grammar state after the earlier drafts
(better acceptance, valid proposal). The real constraint advances only on accepted tokens (`accept()`), grammar state is
per request and never cached; the prefix cache stores KV/snapshots only, so hits are unaffected. Batching: the filter is per
row/request, mixed constrained and free sequences share the same steps and graphs (nothing in the GPU path changed).

Thinking. If the prompt ends inside `<think>` (default adaptive thinking) the request is gated: tokens are unconstrained until
the `</think>` id, then only the answer is constrained (up to 8 whitespace bytes allowed before it). With thinking off the
constraint starts at the first token. A reasoning budget that ends before `</think>` returns finish_reason "length" with no
content. `tool_choice` required / forced function is NOT constrained (arguments are Qwen4 XML `<parameter=..>` blocks, not
JSON; not cheap).

Validation. The server sends `{"check":id,"response_format":..}` to the worker (compiled in its reader thread, cached by
text, 16 grammars): schema errors answer HTTP 400 `invalid_request_error` before any generation. The worker also reports
`invalid response_format` as a request error.

Tests (`runtime/tools/qwen_constraint_fuzz.cpp` CPU fuzz: 7 schemas x 300 random-candidate walks, all completed answers valid
under jsonschema; `so_test.py` against 8031, scratchpad copy in /mnt/nvme/q4/so): see the run results in the report.

## Streaming tool calls and SSE keep-alive (2026-12-05)

Cause of the client's "idle timeout 10s": the stream parser emitted one tool_calls delta per COMPLETED `<tool_call>` block, so a
big file-write call was silent for its whole generation. Fix (python only, `qwen4_chat.py`, `qwen_openai_server.py`):
- `ToolStreamer`: first delta `{index,id,type,function:{name,arguments:""}}` as soon as `<function=NAME>` is parsed, then argument
  fragments. String parameters stream live as JSON-escaped fragments (an end-marker hold-back keeps `\n</parameter>` out of the
  value); typed parameters (int/bool/array/object) and parameters without a declared type are buffered until their
  `</parameter>` and emitted converted. The fragments concatenate to exactly `json.dumps(args, ensure_ascii=False)` of the
  non-stream parse (unit-checked against `parse_call_text` with random chunking); call ids are the ones sent first. Non-stream
  results are unchanged. A call cut by max_tokens leaves its streamed arguments unterminated with finish_reason "length".
- Keep-alive: a thread writes `: keep-alive\n\n` (SSE comment, ignored by openai-python / AI-SDK parsers; `--keepalive-mode delta`
  sends an empty content delta instead) whenever nothing was written for 3 s (`--keepalive-s`), from the moment the headers go
  out, so queueing and long prefill are covered. A failed keep-alive write cancels the request.
- Tests (`runtime/tests/qwen4_structured/tool_stream_test.py`, on 8031): 4891-token write_file call streamed in 26 s, max SSE
  gap 0.09 s, arguments string-equal to non-stream; cold 144k-token prompt (20.4 s prefill): max gap 3.00 s with 6 keep-alives;
  openai-python stream parallel calls == non-stream; 3 parallel calls with unique ids; tool call after thinking; structured
  output stream unaffected; qwen_tool_test --openai 16/16. The generic (non-qwen4) server path is unchanged.

## Vision (images) on the Qwen4 server: CPU-only tower (2026-12-05)

Scope: OpenAI chat `image_url` parts (data: base64 URLs; http(s) fetch, `--vision-http 0` disables). Video / audio parts: HTTP 400.
Enabled with `--vision-threads N` (0 = off, default); the worker then runs with `--mm` (QWEN4_MM).

Tower (`runtime/tools/qwen4_vision.py`, torch CPU fp32 in the server process, no VRAM / GPU kernels / graph changes): preprocessing
= transformers' Qwen2VL math (smart_resize factor 32, min 65536 px, bicubic, mean = std = 0.5, merge-block patch order), 27-layer
ViT (Conv3d patch embed as a matmul, learned 48x48 position table bilinear-interpolated align_corners, axial 2D rope theta 1e4,
full attention per image, gelu-tanh MLP, 2x2 merger -> 2048-d tokens; no deepstack in this checkpoint). Weights are the
checkpoint's bf16 `model.visual.*` upcast to fp32 (1.6 GB host RAM). Runs on one dedicated thread: capped OpenMP team, nice 10,
optional `--vision-cpus` pin list. Encodes are serialised; embeddings are cached by image hash (bf16, LRU `--vision-cache-mb`).
Limits: `--max-images` (8), `--max-image-pixels` (2,359,296; larger images are downscaled like the HF processor does), 32 MiB
per image, aspect < 200, prompt incl. image tokens < max_context; all violations are HTTP 400 `invalid_request_error`.

Reference check (`tests/qwen4_structured/vision_ref_test.py`, transformers Qwen4MoeVisionModel + Qwen2VLImageProcessorPil, fp32,
same weights): pixel values max err 1.2e-7, merged tokens max abs err 7e-6 .. 3.6e-5 (values up to 1.4), min cosine 1.000000 on
300x200, 512x512, 1000x700; M-RoPE position indices and delta equal get_rope_index on 3 layouts (text/image/text/image/text...).

Text path. The image tokens are `<|vision_start|> <|image_pad|> x N <|vision_end|>` (N = merged grid tokens). The worker's
request carries per image {start, n, gh, gw, hash, file}: the bf16 embeddings in a /dev/shm file (read and deleted by the worker)
and the int32 [N][3] M-RoPE positions + delta computed by the server (`mrope_positions`).
- Embeddings: forward_chunk_q4 overwrites the gathered rows of the image spans (prefill; feeding through decode steps is disabled
  for such prompts). PLE keeps hashing the placeholder ids (as HF's `ple_input_ids`).
- Positions: image tokens (t, h, w) = (s, s + row, s + col), text one running index, an image advances it by max(gh, gw); the
  tokens after the prompt use cache index + delta. The 3 rope axes are interleaved over the 32 rotary frequency pairs (pair j
  takes axis j % 3, mrope_section [11, 11, 10]). DeltaNet layers have no positions. New `QRopeMap` (per-slot table + delta, passed
  by value) in the main-attention rope kernels (`q_qk_norm_rope`, `rope_b_kernel`) and the indexer kernels (`idx_q`: query rope;
  `idx_key`: group-start rope looked up by absolute position, so any chunk / resume boundary is exact). Text-only slots: map
  empty (len 0, delta 0) = the old identity path; HIP graphs unchanged (the map is read from device memory).
- Prefix cache: the cache key replaces every image-pad id by an id derived from (image hash, index in image), so identical text
  with a different image never hits and the same image hits; KV / DeltaNet / indexer snapshots restore normally (the rope table is
  per request, not cached). MTP: drafts of image prompts use plain pad embeddings for MTP K/V rows of image positions (draft
  quality only; verification is exact). Constrained decoding is independent of the input path.

Results on 8031 (FULL + MTP k=1 + prefix cache, 24 tower threads niced; `mm_test.py`, `mm_extra.py`): single image colors + text read;
two images (sum 42, order respected); image in chat history answered with a prefix-cache hit (657 of 758 tokens cached); same text
with a different image gives a different answer and no cache hit, the same image again is bit-identical with a hit; image +
json_schema OK; image + forced tool call OK; streamed fresh 1792x1280 image: max SSE gap 3.2 s (keep-alives during the encode);
qwen_tool_test --openai 16/16; structured-output and text-only requests unchanged.
CPU encode latency (24 threads, 2 sockets, avx512 fp32, no AMX): 512x512 (256 tokens) 0.56 s, 1024x768 (768) 2.3 s, 1536x1152
(1728) 6.7 s, 2048x1536 (capped to ~1792x1312 by the default pixel limit) ~12 s; the same 2048x1536 uncapped (3072 tokens): 18 s
at 24 threads, 38 s at 8 pinned cores. TTFT of a cold image request = encode + prefill (0.63 s / 2.4 s / 7.0 s for the three
sizes above); a repeated image costs 0.06-0.3 s. Decode while images encode back to back: 185 -> 177 tok/s (-4%) at 24 niced
threads (baseline 186). Attention is quadratic (a 12k-patch image is 2/3 attention); a GPU tower would be much faster but is out
of scope by request.

## Decode speed (2026-12-10, branch qwen4-speed)

### Roofline (measured, per GPU, TP2, FULL stack)
- R9700 HBM: 640 GB/s streaming read (1 GB, = nominal), copy 550 GB/s r+w; hot re-read from the 64 MB MALL 1.55-1.7 TB/s (16-32 MB);
  one HIP graph node costs 2.35 us even for an empty kernel; a graph of 4 MB read kernels reaches 470 GB/s per kernel. GPU clocks under decode
  (auto DPM): sclk ~3.35 GHz, mclk 1258 MHz; forcing `high` is slower (sclk capped at 2.3 GHz) - leave auto. (`/mnt/nvme/q4speed/bw.hip`)
- Bytes per decode token per GPU at B=1: DeltaNet layer 42.7 MB (qkvz 12.6, out 4.2, fp32 state 2 MB r+w, MoE 15.2 = router 1 + 8 experts
  x 1.57 + shared 1.6, two HC modules 8.5), QSA layer ~39 MB; 40 layers 1.67 GB + lm_head vocab shard (fp8) 254 MB + PLE 21 + MTP K/V-only 23
  = ~1.98 GB = 3.09 ms at 640 GB/s. Measured 6.84 ms -> 45 % of the roofline. B=4 (distinct rows, ~27 experts touched per layer):
  ~3.4 GB = 5.3 ms vs 9.57 (55 %); B=16 (~73 experts): ~7.1 GB = 11.1 ms vs 16.6 (67 %, expert bytes dominate, MoE GEMMs at ~640 GB/s).
- So B=1 is latency-bound (614 graph nodes, each a 3-20 us latency chain: load -> quant -> WMMA -> reduce -> store), B=16 is close to
  bandwidth-bound. NOTE: earlier B=4/16 numbers in this file forked identical rows (all rows route to the same 8 experts); `QBENCH_DISTINCT=64`
  (qwen_eval --bench-ks) gives every row its own tail. Old vs distinct: B=4 7.77 vs 9.57 ms, B=16 10.87 vs 16.61 ms.

### Per-kernel profile, B=1 (rocprofv3, rank 1, us per token; profiled step 8.1 ms vs 6.84 ms unprofiled)
| kernel class | us/token | count | achieved |
|---|---|---|---|
| fp8 qkvz / qkv GEMV | 837 | 40 | 565 GB/s |
| MoE gate/up (8 experts + shared) | 767 | 40 | 494 GB/s |
| HC mix (fp8 up, act fused) | 705 | 80 | 240 GB/s (16 blocks) |
| exchange + residual write (hc_write) | 662-1114 | 80 | latency |
| HC down (fp8) | 565 | 80 | 300 GB/s |
| lm_head + PLE + MTP fc | 512 | 7 | ~600 GB/s (lm_head) |
| router (fused route/plan) | 431 | 40 | ~100 GB/s (latency) |
| MoE down | 409 | 40 | 461 GB/s |
| attn / DeltaNet out-proj | 403 | 40 | 420 GB/s |
| DeltaNet recurrence | 197 | 30 | 320 GB/s (fp32 state) |
| attention + indexer + rope | ~250 | | |
| launch gaps | ~800 | 614 nodes | |
B=16: MoE gate/up 4727 + down 2591 (near peak), exchange 2117, DeltaNet state 1483 (~680 GB/s), HC 1160 us.
Exchange trace (`QWEN4_ARTRACE=1`, s_memrealtime stamps in the exchange kernel): B=1 per exchange 1.1 / 3.5 us before the poll (attn / MoE:
mirror + flag), 1.1-1.5 us poll, 3.5-4 us after (peer read over PCIe + residual/norm); B=16 4-6 / 4-10 / 12-13 us.
MTP draft pass: 63 % of it was a bf16 lm_head GEMV (806 us).

### Changes (all bit-identical in the verified path unless noted; switches default off in the library, on in srv_full.sh)
1. Drafts use the fp8 lm_head (default when lm8 exists; `QWEN4_DRAFT_LM_BF16=1` restores bf16): draft pass 1.29 -> ~0.85 ms. Draft bits only.
2. `QWEN4_AR_LL=1`: LL (flag-in-data) exchange words - every 8-byte word is {2 bf16, round+1}, written with one 64-bit system-scope store by
   the producer (GEMM epilogue mirror / MoE combine), the peer polls the words themselves: no separate flag, fence, push counter or second
   PCIe read. Separate host slots (`ar_ll`, 4 x 512 KB, reader's NUMA node). Exchange B=1 7.3 -> 4.1 us; B=16 ~29 -> ~13 us.
3. top-k (`q_topk`): per-wave radix histograms + lane-parallel bin search (the single LDS histogram serialised on atomics; same selection).
4. `QWEN4_DRAFT_VOCAB=61440`: drafts over the vocabulary prefix [0, 122880) (99.9 % of tokens in our data; ids are BPE-merge ordered), half per
   rank (rank 1 holds a 126 MB fp8 copy of rows [61440, 122880) of rank 0's shard). Draft lm_head 254 -> 126 MB per rank. Draft bits only;
   acceptance unchanged within noise (32768 lost acceptance, not used).
5. `QWEN4_QKVZ_BA=1`: DeltaNet in_proj_qkvz (fp8) and in_proj_b|a (bf16) in one launch (B <= 16).
6. HC mix / exchange kernels load their independent operands (xn row, up scales, norm gain) before the barriers / the exchange wait.
Tried, no gain (kept default off or dropped): L2/MALL prefetch blocks inside the exchange kernel (`QWEN4_PF`, the HC/GEMV kernels are latency
not bandwidth bound: hot weights did not shorten them), one-launch HC read with a device-counter handoff (`QWEN4_HC_ONE`, 17.4 vs 15.9 us),
router + route/plan inside the MLP HC mix (bit-exact, dropped: the work moved, the chain did not shrink), DPM `high`.

### Results (deployed to 8031 2026-12-10; prod config: FULL + QWEN4_AR_LL + QWEN4_DRAFT_VOCAB=61440 + QWEN4_QKVZ_BA, mtp2 weights; qwen_eval --bench-ks with QBENCH_DISTINCT=64)
Step ms before (prod binary b6c5cca0) -> after:

| ctx | B | k=0 | k=1 | k=2 |
|---|---|---|---|---|
| 1k | 1 | 6.84 -> 6.56 | 8.96 -> 7.99 | 11.12 -> 9.33 |
| 1k | 4 | 9.57 -> 9.19 | 12.81 -> 11.50 | 15.64 -> 13.30 |
| 1k | 16 | 16.61 -> 15.52 | 26.96 -> 22.59 | 39.35 -> 32.83 |
| 32k | 1 | 7.01 -> 6.70 | 9.17 -> 8.19 | 11.41 -> 9.61 |
| 32k | 4 | 9.78 -> 9.37 | 13.25 -> 11.91 | 16.73 -> 14.16 |
| 32k | 16 | 16.81 -> 15.71 | 28.06 -> 23.63 | 44.61 -> 37.23 |

Plain decode -4 % (B=1) to -7 % (B=16); MTP steps -11 % to -17 % (the draft passes). Prefill unchanged (32k cold 4.66 s both).
End to end on 8031 (prod flags, MTP k=2, vision on): single-stream `decode_rate.py` 175 -> 209 tok/s (+19 %); `loadtest.py` 256 tokens
n=1 183 -> 215, n=4 470 -> 548, n=16 885 -> 1039 tok/s aggregate (+17 %); TTFT unchanged.
Quality: serve ppl identical to the old binary (short 8.5090, 4007+254 2.1795, 16+1500 4.6280: the trunk is bit-identical); MTP greedy ==
plain (k=1, k=2, alone: 8/8 lp, 3/3 agent, 3/3 code; batched k=2 lp 1/8 identical = same as the old binary, pre-existing); prefix tests
1500/700 and 3000/2100 with MTP all PASS; batch test 8/8; qwen4_kernel_tests pass; server: tools 16/16, tool_stream FAILS 0, vision mm_test
FAILS 0, structured outputs 167/168 + 168/168 (the miss is a temperature-0.8 "person" name running to max_tokens; the old binary does the same:
finish=length 7/192 old, 4/192 new, 8/192 new without the draft vocab).

### What is left (honest)
- B=1 is a latency problem, not a bandwidth one: ~600 kernels x (2-4 us launch + DRAM-latency chain). Prefetching weights into L2/MALL did not
  help (kernels already finish one-shot loads quickly; the chain is load -> quantise -> WMMA -> reduce -> store), node fusion that only moves
  work (router into the HC mix) did not help either. The remaining lever is a persistent / megakernel decode layer (cross-kernel overlap of the
  weight loads with the previous op's tail), weeks of work.
- HC read (down + mix) is ~1.2 ms/token at B=1 for 336 MB; the mix kernel has only 16 blocks (the 128-feature fp8 activation scale) - a
  split with a cross-block amax could double its parallelism.
- B=16: MoE experts already stream at ~640 GB/s; the DeltaNet fp32 state (33 MB r+w per layer at B=16, 1.5 ms/step) would halve in bf16
  (numerics change, needs a long-context quality gate).
- Batched MTP k=2 greedy differs from plain for some prompts (pre-existing, also with the old binary).

## Round 2: test harness, batched-MTP identity fix, prefill / decode (2026-12-11, branch qwen4-round2)

### Harness
`runtime/tests/qwen4_bench/run.sh OUT [phase ...]` (one entry point; phases gpuinfo prefill profile decode accept mtpid quality kld server
e2e policy soak; results in OUT/*.log + OUT/results.md via summarize.py; data from make_data.py; env Q4B_STACK=full|safe, Q4B_EXTRA_ENV for
A/B switches, Q4B_REPS, Q4B_SRV_CHUNK, Q4B_COOL). e2e_load.py: code-agent load (shared ~8k-token prefix + short tail) at N streams, TTFT /
ITL p50/p95/p99, cold-prefix and mixed prefill+decode scenarios. soak.py: mixed load incl. cancels, json_schema, tools, images, /stats + RSS
monitor, probe identity before/after. kld.py / ref_dump.py: KLD / top-1 vs a CPU fp32 reference (qwen4_ref.py) per position bucket.

### Batched MTP greedy != plain greedy (root cause, fix)
Decode-shaped kernels used a different fp32 reduction order above 16 rows: the fused router (QWEN4_MOE_FUSE, T <= 16: 16 K-split waves
summed in wave order) vs the T > 16 router GEMM (4 waves, pairwise), and Q4_GU16 (16-wave gate/up only for mt == 1, 8 waves for mt 2/4).
An MTP verify pass of B x (k+1) > 16 rows therefore routed / computed gate-up with bits different from the same row decoded alone (plain
decode B <= 16), and greedy outputs diverged after a few tokens. Fix: `QWEN4_ROWINV=1` - the 16-wave router arithmetic (shared device
function) for every T and the 16-wave gate/up for mt 2/4. Baseline FULL (mtpid phase, 16 distinct 1.5k-6k prompts, 96 tokens): batched
MTP == plain k=1 B=16 1/16, k=2 B=8 0/8, B=16 1/16, k=3 B=8 3/8, B=16 1/16; plain batch B=24 0/24. FULL + ROWINV: every group identical
(k=1/2/3 x B=2/4/8/16), plain B=24 23/24 (the remaining prompt: a packed prefill pass above 1024 rows uses the big MoE kernel, alone the
small one - known noise-level prefill difference, as unaligned cuts).
ROWINV cost (w4, 250 W cap): for every T it cost 1-3 % prefill (16-wave router at 2048 rows, 16-wave gate/up at 512-row tails), so
`QWEN4_ROWINV=1` now covers decode-shaped passes only (T <= 64), `=2` every T. Decode with ROWINV: B=16 plain 15.54 -> 15.78 ms, B=16 k=1
23.26 -> 20.97, k=2 35.78 -> 30.91, B=8 k=3 28.22 -> 25.47 (the 16-wave gate/up is faster at 2 / 4 token tiles).

### Quality baseline (FULL vs safe stack vs CPU fp32 reference, KLD on the reference's top-64, `kld` phase)
| text (tokens) | FULL vs safe KLD / top-1 | safe vs fp32 KLD / top-1 | FULL vs fp32 KLD / top-1 | ppl safe / FULL |
|---|---|---|---|---|
| prose0 (179) | 0.064 / 0.871 | 0.058 / 0.888 | 0.075 / 0.893 | 10.209 / 10.377 (fp32 9.955) |
| wiki (16k; fp32 first 2k) | 0.033 / 0.921 | 0.025 / 0.946 | 0.030 / 0.931 | 7.673 / 7.708 |
| code (16k; fp32 2k) | 0.019 / 0.964 | 0.012 / 0.972 | 0.021 / 0.966 | 1.813 / 1.818 |
| pg19 (41k; fp32 4k) | 0.036 / 0.913 | 0.029 / 0.934 | 0.041 / 0.908 | 7.449 / 7.469 |
FULL vs safe by position (pg19): 0-2k 0.044, 2-8k 0.043, 8-16k 0.038, 16-32k 0.034, 32-41k 0.033: no growth with context. FULL costs
+0.3 % (code) to +0.5 % (wiki) ppl on long text, +1.6 % on the short passage.

### Negative / no-gain this round (kept default off)
- `QWEN4_PF_AR2` (two copy streams, exchange cut in pieces): 2048-row tail 202 -> 307 ms (much slower; the slot-reuse waits throttle the
  pipelined rounds with 4 host slots). `QWEN4_PF_AR_PIECES=4` worse still.
- `QWEN4_HC_MIXS=2|4` (decode HC mix over 32 / 64 blocks, last-block quantisation, bit-identical): B=1 6.55 -> 6.48 ms, B=4 equal, B=16 +2.5 %.

### Prefill (round 2)
Profile, one 2048-row pass at ctx 0 (rocprofv3, rank 0, span ~216 ms profiled / ~201-213 ms unprofiled):
| class | ms | share | bound |
|---|---|---|---|
| GPU idle (exposed PCIe exchange, host-staged DMA) | 48.4 | 22 % | PCIe (8 MB / exchange, D2H + H2D serial) |
| MoE gate/up (q4_big<4,true>, 256 MB weights / call) | 17.0 | 8 % | HBM, ~600 GB/s (at roofline) |
| MoE down (q4_big<4,false>, 128 MB weights + 75 MB y write) | 18.7 | 9 % | ~440 GB/s incl. the y round trip |
| MoE combine + router + top-k/plan | 9.8 | 5 % | combine reads y (75 MB) at ~500 GB/s |
| HC down / mix / write / act | 15.4 / 12.2 / 13.9 / 1.4 | 20 % | down + mix L2-bound (xn / up re-read per tile), write ~HBM |
| fp8 linears (w8a8_big: qkvz, out, qkv, o, idx) | 15.3 | 7 % | compute (small share) |
| attention (dense at ctx 0) | 14.1 | 6.5 % | 28 ms at 32k (sparse 2051 keys + indexer) |
| DeltaNet (chunk A/B, norm, conv, prep, b|a) | 17.8 | 8 % | latency / compute |
| act-quant, casts, rope, PLE, idx, flags | ~10 | 5 % | |
Cold prefill (qwen_eval --bench-tail, pg19, MTP head loaded; 300 W before the cap): chunk 512 5.7-6.0k tok/s at 1k-131k, chunk 2048
8.2k (1k) / 10.5k (4k) / 10.2k (8k) / 10.0k (32k) / 9.7k (131k), chunk 4096 8.2k / 11.9k / 11.6k / 11.3k / 10.9k. Tails: 512 rows 73-85 ms,
2048 rows 201-231 ms (1k..131k): long context costs only ~+15 % per pass at 131k (sparse attention).
Changes (default off in the library, bits identical, verified by wiki16k QWEN_DUMP_TOP md5 + split-test parts 1/2/4 + 32 decode steps):
- `QWEN4_PF_PIPE=1`: per-part MoE exchange rounds (the next layer's part 0 waits only for its own rows) + per-part hc_read in phase B.
  250 W cap: 2048-row tail 213 -> 202 ms (8k) / 228 -> 206 ms (32k); cold 32k 9.6k -> 10.2k tok/s (chunk 2048), 10.8k -> 10.6k (chunk 4096).
- `QWEN4_HC_PF=1|2`: prefill HC down with 2 feature tiles per block (xn read once per 2 tiles), =2 also 8 token tiles per mix block: ~1 %.
- MoE down / combine (y round trip of 75 MB per 2048 rows) and the PCIe exchange are the remaining structural costs; a deterministic fused
  combine needs a sorted / atomic-free reduction (not done).
Prefix-cache contract at chunk >= 1024 (found this round, prod build): passes of >= 1024 rows use the big grouped MoE GEMM, smaller passes the
small kernel (different fp32 order), so "cold split at 64-aligned points == chunk split" is no longer bit-exact at --chunk 2048 (3000/2100 and
20000/13000 FAIL; chunk 512 PASS). GPU / host restore + tail == cold split at P (bits) and MTP-after-restore == plain still PASS. A cache hit vs a
cold prefill can differ at noise level (same class as unaligned cuts). `Q4_MOE_BIG_MIN=4097` (small kernel up to 4096 rows) would restore it at
some prefill cost - not measured (window lost to a host reset).

### Decode (round 2)
Baseline step ms (FULL, QBENCH_DISTINCT=64, 5 process reps, spread < 1 %, 300 W): see the round-2 table in the NOTES / bench results; ctx 8k:
B=1 6.69 / 8.22 / 9.72 / 11.16 (k 0..3), B=2 7.70 / 9.68 / 11.44 / 13.15, B=4 9.39 / 11.99 / 14.64 / 17.15, B=8 12.04 / 16.13 / 21.88 / 29.86,
B=16 16.34 / 25.20 / 39.26 / 60.68. ctx 1k..100k within ~5 % (B=1 6.58 -> 6.89). Plain decode marginal cost is ~0.45-0.55 ms per distinct
row at B >= 8 (expert bytes): verify passes of 48-64 rows are bandwidth bound, so k >= 2 does not pay at B=16.
MTP acceptance per draft depth (greedy, k=3, conditional): code 0.82 / 0.79 / 0.75, prose 0.70 / 0.54 / 0.45, JSON 0.93 / 0.89 / 0.90,
tool / agent 0.72 / 0.78 / 0.81, 32k chat 0.56 / 0.78 / 0.58. Expected tok/s (bench steps x acceptance): best k = 3 at B <= 4 for code / JSON /
tools, 2 for prose / long chat; B=8 k=1-2; B=16 k=1. Adaptive-k now starts from a Qwen4 step table (qwen_worker, selected for qwen4 model dirs;
QWEN_STEP_TABLE=27b|q4 forces one) instead of the 27B table (which picked k=2 at B=8 / 16). Server policy comparison not run (host reset).
Decode profile B=1 (584 graph nodes, gaps 26 % of the span): gate/up 20.3 us x 40, qkvz+ba 22 us x 30 (~90 % of HBM), HC mix 8.7 + down 7.0 us
x 80, exchange 6-12 us x 80, router 10.6 us x 40, lm_head 72 us.

### Host resets during the round
.229 hard-reset three times (00:20, 00:52, 03:04), every time within seconds of both GPUs stepping from idle to full load together (profiler
start, split-test start, first load-test burst on a fresh server); the third with the 250 W cap (1 s sampler: 211-289 W per GPU, junction
91 C). No kernel log / pstore / SEL. Not thermal. GPU work stopped after the third (lead's instruction); prod restored each time.

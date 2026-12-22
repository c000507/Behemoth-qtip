# Autoregressive loop on the direct NEFF path (Devstral 24B fp8, trn1.2xlarge, TP2)

Branch `neff-loop` (off `neff-prefill256b` a110a88), sections 1-7; branch `neff-devloop` (off `neff-loop`), sections 8-13
(the host is gone from the per-token path: device KV append, device head, one process for prefill + decode + head).
Branch `neff-soak` (off `neff-devloop`), sections 14-15 (accuracy against a bf16 checkpoint reference, soak).
Branch `neff-kernels`, sections 16-18 (static safety net, decode profile, bf16 GEMM inputs); branch `neff-prefill2`, section 19
(prefill speed round 2, bf16 GEMM inputs as the default on both sides, streamed-attention schedule; session 2026-12-21);
branch `neff-rowgroup` (off `neff-prefill2`), section 20 (row-group decode attention),
branch `neff-head`, section 21 (the device head's token flips: decomposition, candidate head with host rescoring as the default).
Session 2026-12-18, box i-0adbefb8af607c610. Every number below is tagged MEASURED (device or box CPU, this session) or
ESTIMATED. Raw logs live only on the box (`/home/ubuntu/work/loopdata`, `/home/ubuntu/work/loop/<run>/`); the metrics files
are copied into this doc. Sections 4 and 6 describe the loop AS BUILT on `neff-loop` (host head + host append); section 13
says what of section 6 is now closed.

## 1. What was built

| piece | file | what it does |
|---|---|---|
| position is data | `tools/batch_stream.py` `Cfg.pmask` | kv8 decode graph takes one more input per layer, a key mask `[M, S]` f32 (0 valid, 1e9 masked) added to the scaled scores of every key chunk (one DVE add per chunk, mask DMA'd per chunk into the row-buffer alias). The graph stays built for `POS = S - 1`: the new token is always appended at the last slot. The 512-alignment restriction on POS is gone: a row's length is the mask. Rope tables were already data (`CS`), per row. Default path (pmask off) is byte-identical (stream hashes). |
| host append | `tools/loop_box.py` `Rows.append` | after each step the host moves the slot S-1 k / v / scales to slot `n_past` of each row (read-modify-write of the 262 KB K block, direct 512 B / 16 B moves for V / SV, one SK tensor). This is a stand-in for an on-device indexed append, see section 6. |
| persistent device session | `tools/neurond/neffchain.cpp` `serve` / `mark` | plan loads NEFFs and buffers once; stdin commands `w` / `r` / `z` / `run MARK MARK`. |
| driver | `tools/loop_tp.py` (plan builders, S3 + SSM launcher), `tools/loop_box.py` (selftest, prefill, decode, host head) | |
| reference | `tools/loop_ref.py` | f32 forward on the box CPU over the SAME fp8 weights (dequantised), teacher forced, prompt shared between continuations |
| metrics | `tools/loop_ana.py`, `tools/loop_dq.py` | |
| regression guards | `tools/stream_hashes.py` (+ `.json`), `tools/ve_raw_check.py` | section 7 |

Position handling in one paragraph: one decode NEFF per `(B, S, K)` (here B=2, S=2048, K=5), one prefill NEFF per 128-row
block offset (16 for S = 2048). A row of length n uses keys 0..n-1 (valid), n..S-2 (masked), S-1 (the token being
computed). Rows can have different lengths and different prompts (per-row rope table + per-row mask).

## 2. Setup of the measurement

- Prompts (real text, Devstral tokenizer `tekken`/`tokenizer.json`, BOS first, raw text, no chat template):
  `wiki_a` 224 tokens (Wikipedia, wikitext-2 test), `wiki_b` 704 (Wikipedia), `code_py` 1312 (CPython `argparse.py`),
  `code_cpp` 1952 (llama.cpp `llama-context.cpp`). 64 greedy tokens each. S = 2048.
- Device path: prefill (chained 128-row blocks, last block padded with a repeated token, pad keys masked in decode) ->
  decode with tokens fed back each step. Embedding lookup, final norm, lm_head (f32 matvec, 131072 x 5120) and argmax on the
  host CPU (8 vCPU), timed separately. B = 2 rows: either the same prompt twice ("dup") or two different prompts of different
  lengths ("mix").
- Engine reference: the on-box `neuron_engine_cli` (same prepared fp8 weights, NKI kernels, fp8 paged KV), greedy,
  `BEHEMOTH_NEURON_SPEC_TOKENS=0`, one request at a time.
- Numerical reference: `loop_ref.py`, f32 activations / KV / softmax over the dequantised fp8 weights of the same prepared
  shards. **There is no bf16 HF reference**: the bf16 checkpoint is not on the box or on the dev machine (only embed / norm /
  lm_head safetensors + prepared fp8 shards), and CPU HF of a 24B bf16 model does not fit the 32 GB box. So "reference" =
  same weights, no activation / KV quantisation; weight-quantisation error is not measured by anything here (it is, from section 14 on: a bf16 checkpoint reference).

## 3. Milestone 1 results (MEASURED)

Selftest first (2 layers, S = 512, 127 real keys + 384 masked, f64 reference of the batchref prompts, B = 2): y rel-L2
2.77e-2 / 3.39e-2, logits rel-L2 2.7e-2 / 2.7e-2, top-1 equal, ranks bitwise equal, second run bitwise equal
(`neuron-loop-data/selftest.json`). Then the full 40-layer loop.

Generated text is coherent. Greedy 40-token prefixes:

- wiki_a dev: "..., which was performed at the Royal Court Theatre. He was directed by Jeremy Herrin and starred alongside actors Tom Hiddleston, Tom Wisdom, and Tom Beard. In 200" (engine: "... Tom Hiddleston, Peter Sullivan, and Tom Beard.")
- code_py dev == engine, 64 of 64 tokens (`width = _os.get_terminal_size().columns ... self._indent_increment = indent`).
- wiki_b / code_cpp diverge from the engine early (wiki_b step 2, code_cpp step 14), both still fluent / plausible code.

Per prompt, 64 greedy tokens (`neuron-loop-data/ana.txt`, `ana.json`). D = device free run, E = engine (spec off), R = f32 reference
(same fp8 weights) teacher forced on the named sequence:

| metric | wiki_a (224) | wiki_b (704) | code_py (1312) | code_cpp (1952) |
|---|---|---|---|---|
| exact-match prefix D vs E (of 64) | 27 | 2 | 64 | 14 |
| exact-match prefix D vs R free run | 27 | 4 | 64 | 14 |
| exact-match prefix E vs R free run | 64 | 2 | 64 | 64 |
| tokens equal D vs E (any position) | 62 | 2 | 64 | 16 |
| per-step top-1 dev vs R, own context | 0.984 | 0.891 | 1.000 | 0.953 |
| per-step top-1 dev vs E, teacher forced on E | 0.984 | 0.844 | 1.000 | 0.984 |
| per-step top-1 R vs E (engine vs reference) | 1.000 | 0.953 | 1.000 | 1.000 |
| logits rel-L2 dev vs R, mean / max (own context) | 0.098 / 0.385 | 0.122 / 0.471 | 0.128 / 0.456 | 0.168 / 1.081 |
| logits rel-L2 dev vs R, teacher forced on E, mean / step 0 | 0.090 / 0.031 | 0.107 / 0.067 | 0.128 / 0.144 | 0.148 / 0.407 |
| ppl of E under device logits / under reference | 2.019 / 1.936 | 3.209 / 2.881 | 1.086 / 1.067 | 1.271 / 1.255 |
| ppl of D under device logits / under reference | 2.004 / 1.964 | 2.331 / 2.258 | 1.086 / 1.067 | 1.369 / 1.376 |

Reading (honest):
- The loop works: the first-ever autoregressive generation of the direct path, 64 tokens x 4 real prompts, one of them
  identical to the engine for all 64 tokens.
- Where device and reference top-1 disagree the reference margin is small (wiki_a step 27 gap 0.34; wiki_b gaps 0.01-0.27 at 8 steps;
  code_cpp step 14 gap 0.13), so the divergences are near-tie flips, but wiki_b has 8 of 64 and ppl(E) 11 % worse than the
  reference, which is more than noise: fp8 activations + fp8 KV cost something measurable on real text.
- The engine agrees with the f32 reference almost everywhere (R vs E top-1 0.95-1.00, ppl within 1-3 %), so the reference is
  credible and the engine is closer to it than the direct path.
- The old random-token logits errors (5-10e-2) were optimistic: mean logits rel-L2 on real text is 0.09-0.17, with single
  steps 0.4-1.1 (code_cpp step 0 = the prefill row, 0.41). Cannot say from this data whether the per-step spikes come from the
  prefill K/V (long prompt, 15 blocks) or from decode.
- Not measured: a bf16 HF reference, more than 4 prompts, sampling, tool-call text. 4 prompts x 64 tokens is a smoke
  test of the loop, not an accuracy study.
- Rows are independent: two different prompts of different lengths in one batch (`mix_ac`, `mix_bd`: per-row positions, per-row
  masks) produced token-for-token the same 64 tokens as the duplicated-prompt runs (4 of 4), and dup rows were bitwise equal.

### Handoff prompt D, PF_DQ bisect (MEASURED)

Prefill-row logits (position n-1) vs the reference, `PF_DQ=1` (current) vs `PF_DQ=0` (plain kv8 attention), same weights,
`neuron-loop-data/dq.txt`:

| prompt | n | PF_DQ=1 rel-L2 | PF_DQ=0 rel-L2 | top-1 (both) |
|---|---|---|---|---|
| wiki_a | 224 | 3.1e-2 | 8.3e-2 | == |
| wiki_b | 704 | 6.7e-2 | 5.5e-2 | == |
| code_py | 1312 | 1.44e-1 | 2.58e-1 | == |
| code_cpp | 1952 | 4.07e-1 | 9.6e-2 | == |
| random seed 4002, n = 1535 (handoff D analogue) | 1535 | 1.51e-1 / 1.51e-1 (rerun) | 1.33e-1 | == (top-5 5/5 vs 4/5) |

PF_DQ=1 is better on 3 of 4 real prompts and 4x worse on code_cpp; neither build is uniformly better, so the single "D" number
(29e-2 vs 9e-2) was not a systematic PF_DQ regression. The 29e-2 was NOT reproduced: the D analogue here (same seed, prefill row)
is 15e-2 / 13e-2. Caveats: this is the prefill row at S = 2048 against an f32 reference, the original was decode at S = 1536
against the f64 reference. The code_cpp 0.41 (PF_DQ=1) is a new unexplained outlier of the same kind; its cause is not
isolated (candidates: dequantised-attention path at 15 prior blocks, attention sinks / outlier activations in code).
Next step would be per-layer K/V of that prompt against the reference (the `post8attn` machinery on real text).

## 4. Milestone 2: end-to-end timing (MEASURED, single run each, no soak)

Per decode step, B = 2 rows (two streams), means over 63 steps (`neuron-loop-data/device_runs.json`):

| part | ms | on host / device |
|---|---|---|
| embedding rows + x / rope / mask writes | 1.2 | host + 6 small transfers |
| 8 graph launches (40 layers, K = 5, both cores) | 52.4-53.3 | device |
| read Y | 0.2 | |
| final norm + lm_head (f32 matvec, 131072 x 5120, B = 2) + argmax | 195-199 | host CPU (8 vCPU) |
| cache append (host read-modify-write, 160 x ~0.8 MB) | 252-297 | host <-> device |
| step total | ~0.55 s | |

So today's tokens/s of the loop as built is 2 streams / 0.55 s = 3.6 tok/s aggregate, 1.8 per stream; the device part alone is
52.6 ms per step for 2 streams (38 tok/s aggregate, 19 per stream) at context <= 2k.

Apples-to-apples against the engine (same prompts, greedy, B = 1, speculation off; engine = prefill through its paged NKI
graphs + device head + host sampling; numbers from the engine's own timers):

| | engine | direct loop as built | direct, device part only |
|---|---|---|---|
| decode ms per generated token per stream | 56.1-57.0 (layers 38.7 + head 14.5 + host/launch ~3) | 546 (host head 197 + host append 295) | 53 for 2 streams = 26 per stream-equivalent if rows are used |
| tokens/s per stream | 17.6-17.8 | 1.8 | 19 (2 streams in one 53 ms step) |
| TTFT for 224 / 704 / 1312 / 1952 tokens (ms) | 171 / 363 / 726 / 969 | prefill device 221 / 442 / 792 / 1145 + 0.2 s host head | same prefill figure |

What each includes: engine = full e2e (device head, sampling, scheduler). Ours = device layers + all host work listed above.
Prefill: the 128-row blocks are padded (224 -> 256 etc.), so tok/s on real tokens is 1.0k-1.7k vs the engine's 1.3k-2.0k: the
direct prefill is 0.8-0.9x of the engine at these lengths, consistent with the earlier review. Decode: device-side the direct
step (53 ms for B = 2) is the same step time as the engine's B = 1 layers+head (56 ms), i.e. the batch-2 row is nearly free,
as the earlier batched numbers said; but the head (14 ms in the engine) and the append are not on the device in our loop.

ESTIMATED (not measured): a device head (embed gather + fp8 head + argmax, 2.4-3.4 ms in the engine's ehs work) would bring a
2-stream step to ~56-60 ms; a device-side append is 4 + NKV tiny DMAs per layer (the in-graph append already exists for slot
S-1), cost ~negligible, but needs address-from-data (see 6).

## 5. What failed / was wrong on the way

- /dev/shm filled (temp files not deleted): first full run died in weight streaming; fixed (unlink after use). No device effect.
- First engine invocation used speculative decoding (default on, 7 drafts); tokens are kept in the repo notes only as a
  sanity check (the prefix with the spec-off run matched in the first run, 14 / 4 / 64 / 1 vs spec off 27 / 2 / 64 / 14 shows
  the spec-on engine is NOT token-identical to spec-off on near-ties; all reported comparisons use spec off).
- Reference run (CPU, 1176 s for 9 sequences) is the f32 re-implementation of `real_prep.forward_seq`; it was cross-checked
  only through the independent engine (R vs E top-1 0.95-1.00), not against HF.

## 6. Still missing for serving (as of branch neff-loop; items 1-3 are closed on neff-devloop, see section 13)

1. Device-side append (or indexed DMA) instead of the host read-modify-write: 0.3 s/step today. Position-as-data was solved by
   masking, but the append address is still an immediate in the NEFF; the host copy is the stand-in.
2. Device head (final norm + lm_head + argmax or top-k) next to the layer NEFFs; sampling beyond greedy; logits readback sizes.
3. Prefill and decode weights do not coexist in HBM (two layouts, 11 GB per core each): this loop needs a process restart
   (~2 min weight streaming) between prefill and decode. A serving loop needs a common weight layout or shared buffers.
4. Prefill rows are padded to 128; the S capacity is fixed per NEFF (S = 2048 here; each S needs its own NEFF set; every decode
   step costs the full-S attention, 52 ms regardless of the prompt length).
5. Accuracy: 4 prompts; real-text logits error 0.09-0.17 mean, 0.4-1.1 spikes, wiki_b ppl 11 % over reference; need hundreds of
   prompts, bf16 HF reference, the code_cpp prefill outlier explained.
6. No soak (10^5 steps), no failure handling, B > 2 not run in the loop (the graph supports it), no paged KV / prefix cache.
7. Not integrated with the engine scheduler (review recommendation: a `Backend` behind `neuron_engine.cpp`).

## 7. Regression guards (offline, no device)

- `python3 tools/stream_hashes.py`: sha256 of the five engine streams of 13 fixed configs of `batch_stream` (kv8 / f32,
  B 2-16, pmask on / off), `prefill_stream` (kv8, T0 0 / 1920 / 2048) and `block_stream`; committed in `tools/stream_hashes.json`.
  Exit 1 on any change; `--update` in the same commit as an intended change. The pmask edit was verified byte-identical for the
  default path by these hashes.
- `python3 tools/ve_raw_check.py` now also scans `batch_stream` (kv8, kv8+pmask, f32, B16 alias) and `prefill_stream` kv8 with
  (a) the DVE read-after-write rule followed through the other engines' single-owner semaphores (0 unguarded pairs; the strict
  DVE-only rule flagged 63 in batch kv8 and 3616 in prefill, all ordered transitively), (b) an ACT adjacent-instruction RAW rule
  (the scale_ptr bug class of AGENTS item 72; ops two apart were never seen to race and are not flagged), (c) a mutation
  self-test (an ACT use moved right behind its producer must be detected). Not covered: PE/ACT -> DVE data hazards, PSUM banks,
  DMA semaphores, the `vdir` direct waits' correctness beyond DVE-order (dropping a vdir wait is mostly NOT detected, 3 of 40
  mutations in decode, 0 of 40 in prefill, because those waits order cross-engine data, not DVE order).


## 8. Device KV append (branch neff-devloop) - MEASURED

**Mechanism.** The destination of a `PSEUDO_DMA_DIRECT2D` can be "table entry + byte offset in a Pool register"
(destination marker byte `0x28` = ADDR_TBL | OFFSET_REG; low 32 bits = register number, bits 32.. = table index). The register is loaded by
Pool `op206` (PSEUDO_TENSOR_LOAD: register <- the u32 at an SB address, partition 0). Found by compiling jax `dynamic_update_slice`
(row write and a strided 1-byte column write) with neuronx-cc on the box (offline oracle only; the emitter is ours) and decoding
the Pool stream; reproduced and device-verified with `tools/dynappend_probe.py` (K^T column at a data-dependent `tt`, 512 B V row
at `tok * 512` through a register ALU op `op168`; exact, rest of the tensor untouched, at three different positions).
In `batch_stream` (`Cfg.dapp`, needs `pmask`) the per-step input `aoff` ([1, 4 * B] u32 byte offsets: K | V | SK | SV per row, computed by
the host in microseconds) is DMA'd to SB once per layer, and per row and layer 4 DMAs (K^T column over the 4 kv heads, V row,
SK, SV) write the new token's fp8 codes / scales at the row's real slot `n_past` (one Pool register reload before each). The mask is
now valid for keys `0..n_past`; the "always append at slot S-1" special case and the 295 ms host read-modify-write are gone.
The default (non-`dapp`) streams are byte-identical (stream hashes).

Device rules found:
- no bound check (byte 39 of the DMA = 0): an out-of-range offset is an out-of-bounds write, so the host must keep `n_past < S`.
  With the oracle's bound-check byte (`0x80 | reg`) our container fails to load ("Failed to add dst bound check for pseudo dma
  direct 2d (scalar DGE)"); not pursued. The `op218` extension the compiler emits after the DMA is not needed when the check is off.
- an `op218` slot is 64 bytes in the stream (32 B instruction + 32 B pad); writing it as 32 B shifts every later Pool instruction
  and gives `NRT_EXEC_HW_ERR_DMA_ABORT` (1203) or 1004 (my first two failed runs).
- registers 60..63 work; the register value is consumed in Pool program order, so one register per array is reloaded before each DMA.
- cost: one K = 5 graph, zero weights, 30 runs: 6.51 ms (host-append graph) vs 6.40 ms (device append) - no measurable cost.

Verification against the host-append path (2 rows, 4 real prompts, positions 224 / 704 / 1312 / 1952; step 1 of each job):

| compared | result |
|---|---|
| the new token's K column, V row, SK, SV at slot `n_past`, layer 0, both ranks | **bitwise equal** (all 4 arrays x 2 ranks x 2 jobs) |
| same at layer 1 | equal for the wiki_b / code_cpp job, differs (36-234 of 1024 bytes) for wiki_a / code_py |
| same at layers 20 / 39 | differ (20-50 % of the bytes) |
| tokens, mix_ac (wiki_a + code_py rows), 24 steps | 24 / 24 equal, both rows |
| tokens, 4 prompts x 64 (dapp + host head vs the old host-append + host head) | exact-match prefix 64 / 9 / 64 / 14 (wiki_a / wiki_b / code_py / code_cpp) |

Reading: the address arithmetic is exact (layer 0 depends only on the embedding, so its cache entry must be bitwise equal and is). From
layer 1 on, the attention sums the same keys in a different order (the new token sits in its natural chunk position instead of the
last slot), which changes f32 rounding at the 1e-7 level; fp8 requantisation of activations then amplifies it (a flipped code is 6 % of
a value), so deeper-layer cache entries and then logits differ at the 1e-2 level (same size as the host-vs-device noise measured in
section 3). The two token streams are therefore NOT bitwise comparable; the divergences (wiki_b step 9, code_cpp step 14) are the same
near-tie prompts that already diverged from the engine in section 3 (their reference gaps are 0.01-0.3). Bitwise equal streams are only
expected when `n_past = S - 1` (same address, same order). Rows stay independent: B = 2 / 4 / 8 give the same tokens for every row (section 10).

## 9. Device head (branch neff-devloop) - MEASURED

`Cfg.head` (`tools/batch_stream.py`, `emit_head`): a separate graph per core, fed with the last layer's output `Y` (the all-reduced
hidden state, identical on both cores): final rms norm (gain tile) -> fp8 quantisation -> lm_head shard (65,536 vocab rows of this core,
fp8 `[5120, 65536]` = 335.5 MB/core + 0.26 MB column scales, weights-moving through the same SB ring, 22 column groups of 3072) ->
logits `acc * act_scale * ws[col]` with the rows on partitions -> per group max and the index of the maximum, combined over the groups
on the DVE. Argmax without a compare ALU op (IS_EQ & co. are stubs on the DVE): `max(1 + 2^30 * (y - max), 0)` is exactly 1 at the
maximum and 0 one f32 ulp below, times the 1-based column index, max-reduced (ties: highest index). Output per core: (max logit,
1-based shard index) per row; the host compares the two cores' maxima (2 reads of 16 B) and adds the vocab offset. The embedding lookup of
the returned token stays on the host. lm_head weights: bf16 from the engine's safetensors quantised on the box
(`tools/loop_head.py prep`, per vocab row scale max|w| / 224, E4M3 codes, 10 s).

Accuracy against the host f32 head over the bf16 weights (`loop_head.py test`, `generate_dev(verify=)`):

| test | result |
|---|---|
| 4 real last-prompt hidden states + 6 scaled / noised variants (20 row-cases), full logits read back | device argmax == host argmax == argmax of the read-back device logits, 20 / 20; logits rel-L2 vs host 1.6e-2 .. 5.0e-2 |
| free-running generation, 4 prompts x 64 steps (+ first token), host head applied to the SAME device hidden state at every step (rows are duplicates, counted once) | 1 flip in 260 decisions: wiki_b step 7, host top-2 gap 0.013 logits (device picked the runner-up); 0 flips for wiki_a / code_py / code_cpp |
| free-running generation, 192 / 192 / 192 / 90 steps (wiki_a / wiki_b / code_py / code_cpp; the same check on the device hidden state at every step; 666 decisions, 2 duplicate rows counted once) | **4 flips in 666 decisions (0.6 %)**: wiki_b steps 7 and 118, code_py step 165, code_cpp step 68; host top-2 gaps 0.013 / 0.027 / 0.0085 / 0.0105 logits (in each flip the device picked the host's runner-up). 0 flips in the 657 decisions with a host gap >= 0.027; of the 9 decisions with gap < 0.05, 4 flipped |

So a flip needs a near-tie below 0.03 logits (fp8 weights and activations: the logits error of the head is ~2-5 % of the norm, sections above).
(CORRECTION, section 19.3: on other token streams the same head flips at host gaps up to 0.18 logits, 2-5 flips per 360 decisions;
"below 0.03" was the sample, not a bound. Section 20: decomposition of the flips and the candidate head that removes them;
what this section describes is now `LOOP_HEAD=fp8`.) After a flip the
stream continues from the device's token (a different, equally plausible continuation); the greedy stream of the device head is therefore NOT guaranteed
token-identical to a host f32 head on long generations, but identical in 99.4 % of decisions and always where the model is not within ~0.03 logits of a tie.

Timing (device only, 35 runs per session, B = 2 / 4 / 8): head 1.42 / 1.46 / 1.43 ms (weights stream 335 MB per core in ~1.3 ms; launch ~0.1 ms). The
old host head was 197 ms per step.

## 10. End-to-end step and comparison with the engine (MEASURED, same box session, no soak)

Setup: S = 2048 capacity per NEFF (every step attends all 2048 slots, masked), prompts 224 / 704 / 1312 / 1952 tokens, 64 greedy tokens, caches
produced by the device prefill in the same process (section 11). One `run d0 h1` = 8 launches of K = 5 layers (both cores in parallel,
in-graph all-reduce, device append) + 1 head launch. "step" = wall time of one decode step as seen by the host: write the step inputs
(embedding rows, rope tables, key masks, append offsets: ONE 108 KB buffer per core, 2 transfers), run, read the two 16 B results.

| B (streams) | host in | layers (d0->d1) | head | run d0->h1 | read | **step** | per stream | tokens/s per stream | aggregate tokens/s |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.90 ms | 51.24 ms | 1.42 ms | 52.84 ms | 0.20 ms | **54.0 ms** | 27.0 ms | 18.5 | 37.0 |
| 4 | 1.52 ms | 54.55 ms | 1.46 ms | 56.28 ms | 0.26 ms | **58.1 ms** | 14.5 ms | 17.2 | 68.8 |
| 8 | 2.76 ms | 60.98 ms | 1.43 ms | 62.67 ms | 0.21 ms | **65.7 ms** | 8.2 ms | 15.2 | 121.8 |

Engine, same session, same prompts, `BEHEMOTH_NEURON_SPEC_TOKENS=0`, greedy (its own timers; includes its device head, sampling, scheduler):

| | B = 1 (sequential) | 4 requests concurrent |
|---|---|---|
| decode step | itl p50 56.9 ms (p95 57.6), layers 39.3 + head 14.5 (13.3 of it = queued layer drain) | itl p50 69.5 ms (p95 191 ms, prefill interleaved) |
| tokens/s per stream | 17.6 | ~14.4 (4 / 69.5 ms) |
| aggregate | 17.6 | ~57.6 |
| TTFT (224 / 704 / 1312 / 1952) | 172 / 361 / 723 / 965 ms | 271 / 1078 / 2338 / 2749 ms |
| direct path TTFT, prefill device only | 132 / 400 / 741 / 1090 ms (+ 11 ms cache copy + 32-253 ms host embedding/transfer of the prompt) | |

So per stream the direct path at B = 2 runs 18.5 tokens/s vs the engine's 17.6 at B = 1 (1.05x), and at B = 4 17.2 vs the engine's ~14.4 with 4 concurrent
requests (58.1 ms vs 69.5 ms per step of 4 streams; aggregate 68.8 vs ~57.6 tokens/s, 1.2x); at B = 8 there is no engine number. What each includes:
ours = device layers + device append + device head + all host work of a step (embedding gather on the host, 2 writes, 1 run, 2 reads); greedy only,
no scheduler, fixed S = 2048 context, no EOS / stop handling. The engine = everything (paged KV, sampling, scheduler, speculation off). The honest
comparison is therefore "same device work, no serving logic"; the engine's B = 1 step has a 13.3 ms head drain (engine `head_read_ms` 13.3 of `head_ms` 14.5 = draining the queued layer launches, AGENTS item 53).
Not measured: B = 1 on the direct path (the B = 2 graph is nearly the same speed: 52.9 vs engine 56.9 ms/step), B = 16, a context other than 2048.

Batch invariance (MEASURED): every row of the B = 4 (4 different prompts) and B = 8 (the same 4 prompts twice) runs produced the same 64 tokens as
the corresponding duplicated-prompt B = 2 run (12 of 12 rows).

Where the time goes at B = 2 (MEASURED): device 52.84 (layers 51.24 incl. the device append + head 1.42 + a few us of launch gap) + host 1.1 = 54.0. The host part is
2 `w` commands (file round trip through /dev/shm, 0.9 ms) + 2 `r` commands (0.2 ms); it grows with B because the key mask is `B x 2048` f32.

## 11. One process for prefill + decode + head - MEASURED

Why the earlier flow needed a restart: the prefill and decode graphs were launched from two plans, each with its own buffers for the weights
(11.1 GB per core: per layer wcat 15.7 + wo 10.5 + wg/wu/wd 3 x 83.9 MB = 277.9 MB, x 40), and 2 x 11.1 GB does not fit a NeuronCore's 16 GB HBM.
But the two graph families take byte-identical weight tensors (plain row-major fp8 [K, N] + [128, n] f32 scale tiles; wcat, wo, wg, wu, wd,
wsq, wso, wsg, wsu, wsd, gw1, gw2, ones, rope rotation), so there was never a reason for two copies. `loop_tp.py --serve` builds ONE plan:
the decode buffers `L{l}_r{r}_{i}` are the only weight storage and the prefill inputs are `view`s of them; own buffers exist only for the
prefill block activations (16 x 2.6 MB), the one-row prefill cache (2.1 MB/layer), the causal mask and the sel8 constant. A prompt is prefilled
(chained 128-row blocks, 16 prefill NEFFs, K = 5), its fp8 cache is copied device -> device into row b of the decode cache (`copy` steps over
views, 160 x 4 small copies, **11 ms per row**), the first token comes from the device head (the hidden state of the last prompt token is
written to the head's input), then all rows decode with the device head. 16 prefill + 1 decode + 1 head NEFFs coexist (collective NEFFs load
in lockstep, the head is a plain NEFF after `ccload off`). Weight streaming into the single copy: 113 s, once per process (same as before).

| prompt (tokens) | prefill device (steady state, ms) | first call in the process (ms) | engine TTFT (ms) | cache copy |
|---|---|---|---|---|
| 224 | 132 | 195 | 172 | 11 ms |
| 704 | 400 | 427 | 361 | 11 ms |
| 1312 | 741 | 777 | 723 | 11 ms |
| 1952 | 1090 | 1141 | 965 | 11-12 ms |

Prefill rows are padded to 128. Device prefill time / engine TTFT = 0.77 / 1.11 / 1.02 / 1.13 at the steady-state numbers (the engine's TTFT includes its own host
work, ours does not: add 32 / 96 / 176 / 252 ms for the host embedding + transfer of the padded prompt, which goes through /dev/shm files and was not optimised,
and ~11 ms for the cache copy). The first request of a process is slower (the first executions of each of the 16 NEFFs).

## 12. What failed / was wrong in this stage

- First `dynappend_probe` runs: DMA_ABORT / 1004 from a 32-byte `op218` slot (alignment, above), then a load failure from the oracle's bound-check byte (left off).
- The first device-append timing looked 10 ms slower per step (62.9 vs 52.6 ms) with a 52-77 ms jitter: host-side contention (numpy / OpenBLAS threads of the 197 ms
  host head keep spinning into the next `run`, which the old 0.3 s host append used to hide); gone once the head is on the device (zero-weight bench: no cost; end-to-end B = 2: 52.9 ms).
- `generate_dev` first used `Y39_r0` instead of `Y39_0` (plan buffer names) and died at the first head read: fixed.
- Not solved: bitwise comparison of token streams between the host-append and device-append paths (reordered attention sums; section 8), the bound-checked DMA form.

## 13. What still stands between this and serving (updated from section 6)

Closed: (1) device append, (2) device head for greedy decoding, (3) prefill/decode restart (one process, one weight copy).
Open:
1. Sampling beyond greedy (top-k / top-p / temperature need logits or a device top-k; the head graph has the logits in SB per 3072-column group).
   The `dbglog` build writes the full logits (B x 65,536 x 4 B per core = 512 KB at B = 2) for checks, not for production.
2. Prefill and decode are sequential: a prefill blocks all decoding (100-1100 ms). Chunked / interleaved prefill, request admission and eviction (`mark` /
   `run` granularity is a graph, the rows of a decode batch are fixed per NEFF: B is a build parameter; a finished row has to be refilled by a prefill + cache copy).
3. S = 2048 is a NEFF constant: every step attends all 2048 slots (the cost is small at 2k: the earlier kv8 measurements give 50.69 ms at S = 128 vs 52.06 ms
   at S = 2048, B = 2), longer contexts need other NEFF sets (each S its own build; earlier measurements 8k 57.5, 16k 64.7 ms at B = 2); the weights are shared,
   so only NEFFs and caches multiply.
4. Host path: embedding gather and the per-step input writes still go through files (0.9-2.8 ms per step, 1.7 % - 4 %); an on-device embedding
   (jnp.take-style pool-indirect gather exists in `gather_synth.py`) plus a persistent position counter on the device would make the loop device-resident.
5. Accuracy: measured against a bf16 checkpoint on 24 prompts and soaked for 1.4 x 10^4 steps (sections 14, 15); open: hundreds of prompts, 10^5 steps, lower activation error (14.4).
   The DMA has no bound check: a wrong `n_past` writes outside the row (closed on neff-kernels: host check + device clamp, section 16.4).
6. Not integrated with the engine scheduler (a `Backend` behind `neuron_engine.cpp`).

## 14. Accuracy against a bf16 checkpoint reference (branch neff-soak) - MEASURED

**What was missing** (section 2): a reference that is not our own forward over the same fp8 weights. Now there is one, and the fp8-weight
quantisation error is separated from what our kernels add.

Reference (`tools/loop_ref16.py`, host CPU torch, layer-streamed, on the 64-core / 377 GB host .229; the checkpoint is
`unsloth/Devstral-Small-2507` = Devstral-Small-2507 in bf16, 10 safetensors shards, 47.1 GB, downloaded to that host, nothing on the dev
machine or the box; the box has 20 GB disk / 30 GB RAM and could not hold it). All arithmetic fp32 (activations, softmax, KV; a bf16
HF forward would add its own activation rounding). 3 variants (bf16, fp8, emu) x 24 prompts x 3 continuations: 52 s per layer, 2,555 s in total:
- `ref16` = the bf16 weights as they are.
- `ref8` = the same weights re-quantised exactly like the engine's prepared shards. Verified against `/home/ubuntu/work/b18/prepared` layer 0
  (q, k, v, o, gate; box CPU): scale per output channel = bf16(max|w| / 224) (k and o: equal for 100 % of the channels), codes = E4M3FN(bf16(w / scale))
  (99.98 % of the codes equal; the 0.02 % are ties); torch's float8_e4m3fn conversion equals ml_dtypes' (RNE, checked on 2 M values).
- `emu` = `ref8` plus the by-design approximations of the direct path switched on one by one (per-token fp8 quantisation of the GEMM inputs with
  scale max / 232 and per TP rank for the two row-parallel inputs, K / V quantised per (token, kv head) with scale max / 224, q rounded to bf16,
  attention probabilities rounded to bf16). It is NOT the kernel; it is what the kernel is supposed to compute.

Prompts: 24 real texts, 200 .. 1950 tokens (BOS + raw text, no chat template, sliced from the middle of the documents for the Wikipedia
ones): English prose (thermodynamics, Roman Empire, Mount Everest, Python), German (Berlin), French (Revolution), Spanish (Don Quijote article),
Russian (Moscow), Chinese (Beijing), Japanese (Tokyo), Italian (Rome), Portuguese (Brazil) = 12 Wikipedia articles in 9 languages; code:
Python x3 (heapq, json decoder, difflib), Go, JavaScript, C (ggml-alloc.c), CUDA, Rust, SQL, shell; a LaTeX paper; a markdown design doc.
Each has 3 teacher-forced 64-token continuations (position j of the 64 predicts token j):
- C = the natural continuation (the next 64 tokens of the text),
- D = the device's own greedy free run (device head), E = the engine's greedy free run (`neuron_engine_cli`, spec off; 1 of 24 stopped at EOS after 35 tokens, its E rows beyond that are masked).
The device runs are B = 8 batches of the combined plan (section 11; three batches of eight prompts, mixed lengths), the engine ran sequentially.
For every (prompt, continuation) the last-layer hidden state of the device at the 64 positions was read back (`tools/loop_serve.py`, `ylog`),
then final rms norm + bf16 lm_head in fp32 on the host (so the device HEAD is not in these logits; its flips are counted separately below).
Metrics (`tools/loop_eval_ana.py`): logits rel-L2 |a - b| / |b| per step, top-1 agreement, KL(b || a), perplexity of the target tokens.
24 prompts x 64 steps = 1,536 steps per continuation (E: 1,507).

Raw summaries: `docs/neuron-loop-data/soak/` (`accuracy_summary.json`, `per_depth.json`, `soak.json`, the device and engine token streams); the prompt token files and the per-step arrays stay on the box / .229.

### 14.1 Result: floor (fp8 weights) vs ours (everything else), vs the bf16 reference

| continuation | pair | rel-L2 mean / p50 / p95 / max | KL mean (nats) | top-1 equal to ref16 | ppl (geo-mean of 24) |
|---|---|---|---|---|---|
| C natural | **floor** ref8 vs ref16 | 0.059 / 0.049 / 0.124 / 0.60 | 0.0051 | 97.7 % | ref16 3.113, ref8 3.124 (+0.4 %) |
| | **device** vs ref16 | 0.126 / 0.100 / 0.302 / 1.33 | 0.0170 | 95.8 % | device 3.138 (**+0.8 %**) |
| | device vs ref8 (what the kernels add on the same weights) | 0.111 / 0.086 / 0.266 / 1.28 | 0.0121 | 95.6 % | |
| | emulation (fp8 w + act + KV + bf16 q, p) vs ref16 | 0.145 / 0.112 / 0.342 / 1.59 | 0.0214 | 93.9 % | emu 3.141 (+0.9 %) |
| D device greedy | floor | 0.062 / 0.050 / 0.144 / 0.63 | 0.0087 | 96.9 % | ref16 1.609, ref8 1.589, device 1.618 (+0.5 %) |
| | device vs ref16 | 0.126 / 0.100 / 0.305 / 1.11 | 0.0210 | 94.7 % | |
| E engine greedy | floor | 0.064 / 0.051 / 0.157 / 0.66 | 0.0065 | 97.5 % | ref16 1.564, ref8 1.557, device 1.603 (**+2.5 %**), emu 1.623 |
| | device vs ref16 | 0.127 / 0.101 / 0.311 / 1.11 | 0.0185 | 95.0 % | |

Error against the bf16 reference is NOT a function of the step (rel-L2 of the device vs ref16 by step bucket: step 0 = the prefill row 0.122,
steps 1-7 0.133, 8-23 0.123, 24-63 0.126; floor 0.054 / 0.062 / 0.059 / 0.058) nor of the prompt length (corr(rel, n) = -0.06); code 0.139 vs other text 0.117.
Per-prompt perplexity change of the device vs ref16 on C: mean +0.84 %, median +1.1 %, range -5.3 % .. +7.6 %; ref8: +0.4 % (-1.6 .. +3.0 %).
On the device's own greedy tokens D +0.6 % (median +1.3 %, -10.9 % .. +4.9 %), on the engine's tokens E +2.5 % (median +2.2 %, -1.9 % .. +8.6 %).

Reading: of the 0.126 rel-L2 against the bf16 checkpoint, 0.059 is fp8 WEIGHT quantisation (the floor, shared by the engine) and sqrt(0.126^2 - 0.059^2) = 0.111
is added on top (activations, KV, softmax, accumulation order). In KL terms the floor is 0.005 nats per token and the device 0.017 (3.3x). The
top-1 of the device differs from the bf16 reference in 4.2 % of the natural-text steps (5.3 % on D, 5.0 % on E) vs 2.3 % (3.1 %, 2.5 %) for the fp8 weights
alone; the disagreements are near-ties: of the 65 / 82 / 76 disagreements 25 / 27 / 30 have a reference top1 - top2 gap below 0.1 logits, 43 / 57 / 55 below
0.3, only 4 / 7 / 2 above 1.0. The net quality cost on natural text is small (+0.8 % perplexity of the natural continuation, of which half is the
weights), the logits are visibly noisier (0.126 rel-L2) than the weights alone.

Greedy agreement (exact-match prefix of 64): the device's free run D follows the bf16 reference's argmax (teacher-forced on D) for a mean of
26.0 steps (median 18.5; 5 of 24 prompts the full 64); the same check against ref8 gives 27.5 (5/24), so this is not the weights. The engine's tokens E follow ref16 for
34.2 steps (median 22.5, 10/24 full) and ref8 for 33.4. The device and engine free runs match each other for a mean of 28.2 steps (median 23, 4 of 24 for all 64;
691 of 1,507 token positions equal): both are greedy runs through near-ties of a noisy model, they end up on different, equally plausible continuations.

**The old wiki_b perplexity gap (3.21 vs 2.88 = +11 %, section 3) is not a defect.** It was one 64-token engine sequence scored under the device logits
and an f32 reference; per prompt the +/-% spread of perplexity is -5 .. +8 % here (E: -2 .. +8.6 %), the pooled bias over 24 prompts is +0.8 % (C) to +2.5 % (E).
The two wiki-like prompts here with the largest gap (en_roman C +7.6 %, md_doc +4 %) sit inside that spread. The aggregate bias is what
the emulation predicts (+0.9 % C, +3.8 % E).

**Device head** (fp8 lm_head, fp8 normed activation, 24 prompts x 64 free-run steps, host f32 head over the same hidden state; 1,536 decisions):
**28 flips = 1.8 %**. Flips by host top1 - top2 gap: < 0.01 3 of 8, 0.01-0.03 4 of 14, 0.03-0.05 4 of 11, 0.05-0.1 9 of 27, 0.1-0.3 8 of 117, >= 0.3 0 of 1,359
(largest flipped gap 0.23). Section 9's "a flip needs a gap < 0.03" was an artefact of 4 prompts: a flip needs a gap below ~0.25 logits and is common below 0.1.
That is about a third of the device's top-1 disagreement with the bf16 reference (5.3 % on D). Not fixed (needs an emitter change; see 14.4). (Fixed on neff-head, section 20: 0 flips on the same prompts.)

### 14.2 Where the error comes from: depth, emulation, bisect

Raw residual stream rel-L2 vs ref16 at the layer-group boundaries (every 5th layer; 8 prompts, C continuation, 64 positions; "prefill" = the row of the last prompt
token produced by the prefill graphs, "decode" = the 63 following rows; `tools/loop_layer_ana.py`, `ylayers` in `loop_serve.py`):

| layer (0-based) | 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39 |
|---|---|---|---|---|---|---|---|---|
| ref8 (fp8 weights only) | 0.029 | 0.041 | 0.055 | 0.056 | 0.054 | 0.057 | 0.065 | 0.075 |
| + fp8 activations (aq) | 0.051 | 0.066 | 0.089 | 0.095 | 0.098 | 0.110 | 0.125 | 0.144 |
| + fp8 KV, bf16 q (kv) | 0.057 | 0.074 | 0.097 | 0.103 | 0.104 | 0.113 | 0.126 | 0.149 |
| + bf16 probabilities (pb) = emu | 0.057 | 0.073 | 0.097 | 0.103 | 0.104 | 0.113 | 0.127 | 0.147 |
| **device, prefill row** | 0.053 | 0.070 | 0.094 | 0.092 | 0.091 | 0.098 | 0.110 | 0.147 |
| **device, decode rows** | 0.055 | 0.072 | 0.094 | 0.094 | 0.092 | 0.099 | 0.110 | 0.129 |
| device (PF_DQ=0 build) prefill row / decode rows | 0.054 / 0.055 | 0.068 / 0.073 | 0.090 / 0.096 | 0.088 / 0.099 | 0.090 / 0.097 | 0.096 / 0.105 | 0.109 / 0.118 | 0.143 / 0.136 |

1. **The device error is what the emulation of its own design predicts.** At every depth the device is at or 3-13 % BELOW the emulated W8A8-KV8 forward (0.147 vs 0.147 at layer 39 for the prefill row,
   0.129 for decode rows; the end-to-end logits numbers of 14.1 agree: 0.126 device vs 0.145 emulation). Nothing is left to attribute to a bug in the kernels; both the wiki_b gap and
   the next item are this noise.
2. **The dominant source is the per-token fp8 quantisation of the GEMM inputs**: it takes the residual-stream error at layer 39 from 0.075 (weights alone) to 0.144;
   KV fp8 adds 0.149 (in quadrature 0.04), bf16 probabilities nothing (0.147). The weights alone are the smaller part (0.075).
   (Per-site attribution of the activation quantisation: 14.3.)
3. **The code_cpp PF_DQ=1 outlier (section 3 / AGENTS 72: 0.41 vs 0.096, "4x worse") is per-prompt noise of the prefill row, not a defect of the DQ attention.** On 24 new
   prompts the logits rel-L2 of the prefill row ranges 0.05 .. 0.34 (DQ=1: mean 0.122, median 0.103, p95 0.20, max 0.34; DQ=0: mean 0.137, median 0.130, p95 0.29, max 0.29);
   DQ=1 is the better build on 13 of 24 prompts for that row and on 16 of 24 for the mean over 64 steps (0.126 vs 0.131), the ratio between the two builds on one prompt reaches 3.7x in EITHER direction
   (code_c 0.060 DQ=1 vs 0.196 DQ=0; code_sql 0.201 vs 0.152), and at every depth the two builds have the same residual error (table, last row; layer 39 prefill row 0.147 vs 0.143). A single 1,952-token prompt
   landing on a bad draw (the one that was observed) explains it. No change recommended; DQ=1 stays the default (it is also the fast path).
4. **bf16 transients (`LOOP_B16=gu,rms,o`, the `--b16` knob of section 70/71) cost nothing measurable in accuracy**: logits rel-L2 vs ref16 0.1265 vs 0.1258, top-1 95.2 % vs 95.8 %, KL 0.0177 vs 0.0170,
   perplexity +0.7 % vs +0.8 % (24 prompts, C continuation). Step time is the same (65.6 ms). They can be switched on whenever SB room is needed.
5. `PF_VQACT=0` produced bit-identical results to the default (the knob has no effect in the DQ=1 path).

### 14.3 Attribution of the activation quantisation (emulation, MEASURED on the CPU reference; 8 prompts, C continuation, 64 steps each)

Final normed hidden state / logits rel-L2 against ref16 (KL in nats, top-1 equal to ref16), one fp8 activation site at a time on top of the fp8 weights:

| emulated forward | hidden rel | logits rel | KL | top-1 |
|---|---|---|---|---|
| fp8 weights only (the floor) | 0.066 | 0.058 | 0.0046 | 98.2 % |
| + fp8 xn (q / k / v input) | 0.074 | 0.066 | 0.0057 | 97.5 % |
| + fp8 attention output (o-proj input) | 0.070 | 0.061 | 0.0048 | 98.0 % |
| + fp8 hn (gate / up input) | 0.080 | 0.072 | 0.0080 | 97.3 % |
| + fp8 silu(g) * u (down-proj input) | **0.094** | **0.099** | **0.0093** | 95.5 % |
| all four sites | 0.122 | 0.136 | 0.0185 | 94.9 % |
| all four + fp8 KV / bf16 q | 0.127 | 0.138 | 0.0200 | 94.9 % |
| all four + KV + bf16 probabilities (= emu) | 0.125 | 0.137 | 0.0220 | 94.7 % |
| **fp8 weights + fp8 KV + bf16 q and probabilities, activations NOT quantised** | 0.075 | 0.069 | 0.0061 | 96.7 % |
| (side test) all four sites with a scale per 128 columns instead of per row | 0.226 | 0.291 | 0.066 | 92.2 % |

The MLP product silu(g) * u (down-projection input, 16,384 columns per rank, heavy tailed) is the single largest activation error (in quadrature 0.067 of the final hidden
state, vs hn 0.044, xn 0.033, attention output 0.023; all four 0.103), and the whole activation quantisation is the largest part of the device's
excess over the floor. Finer scales do not help: a scale per 128 columns is 2x WORSE than the per-row scale (fp8 is a floating-point format,
the scale only fixes the range; the reason for the worse result in the GEMM outputs, per-row 0.87 % vs per-128 2.3 % on the layer-0 q projection, was not chased).

### 14.4 What this says to do (not done here)

- Nothing in the data needs a kernel bug fix: the device matches its own design. Accuracy is limited by the design choice of fp8 activations.
- The cheap-to-estimate lever is to keep the GEMM inputs of the DECODE graph in bf16 (weights stay fp8): the table says rel-L2 0.137 -> 0.069, KL 0.022 -> 0.006, top-1 agreement 94.7 -> 96.7 %
  (about the floor 0.058 / 0.0046). Whether it is cheap on the device is a hypothesis, not a measurement: the PE takes a bf16 stationary with an fp8 moving operand
  (AGENTS 70, used for q x K^T), and the decode GEMMs stream the weights (moving), so the activations could stay bf16 without the quantise chain (~72 us DVE per rms + quantise per
  instance, AGENTS 72) - but the PE rate for that mixed pair on every GEMM shape, the SB room for bf16 [128, FT*M] tiles at B = 8..16 and the all-reduce payloads were not measured.
  If only one site is done, the down-projection input is the one (0.099 -> ~0.11 logits rel-L2 expected from the quadrature of the table).
  The prefill (activations moving there) would stay fp8.
- Device head flips (1.8 % of decisions, about a third of the top-1 disagreement with the bf16 reference): fp8 weight + fp8 normed activation; the same lever applies (a bf16 / hi+lo activation into
  the fp8 lm_head matmul). Not built.
- Not measured and still open: longer contexts than 2048 (no device graph), the engine's logits under teacher forcing (the engine CLI returns tokens only: engine numbers above are its free-run tokens scored by
  the references), the HF bf16-activation forward (our reference is the higher-fidelity fp32 compute over the bf16 checkpoint), prompts beyond 24 and 64 generated tokens, chat-template inputs.

## 15. Soak (branch neff-soak) - MEASURED, one session 2026-12-18, B = 8, S = 2048

Driver `tools/loop_soak.py` on the combined plan (section 11): continuous batching in ONE process / one weight copy. A stream of random
requests (prompt = slice of the real-text token files of section 14, 1..1588 tokens, 46 of 222 with a block-boundary length 1 / 2 /
127 / 128 / 129 / 255-257 / 511-513 / 1023-1025 / 1535-1537; generation 8..2034 tokens, 41 requests ending exactly on the last fed
position S - 1 = 2047, 114 requests crossing a 512-key chunk boundary during decode). Whenever a row finishes, the next request is
prefilled (chained 128-row blocks), its cache copied into that row, its first token taken from the device head, while the other 7 rows
keep their state (idle rows are fed token 1 at position 0). Every 25th request is a fixed canary (the same 200-token prompt, 100 tokens);
the last-layer hidden state of its row is hashed at every step. Greedy, device head, device append, no host work except the embedding
gather and the two input writes (section 10). EOS is ignored.

| soak | |
|---|---|
| requests / generated tokens / decode steps | 222 / 104,034 / 13,938 (rows busy 7.45 of 8 on average), 1,009 s wall, 103 tokens/s overall including 222 prefills |
| failures: hangs, DMA aborts (1203 / 1004), daemon errors, NaN-driven garbage | **none** (job rc 0; the daemon log has only the 2 `Failed to find model` lines of the shutdown after `q`) |
| step time, 12,853 steps without a prefill or hidden-state read in the iteration | p50 65.58 ms, p90 65.82, p99 66.82, p99.9 67.90, **max 70.89**, min 65.21 (device part p50 62.62, max 68.04) |
| drift (p50 per window of 1,000 steps, 7 windows) | 65.59 / 65.52 / 65.64 / 65.64 / 65.58 / 65.55 / 65.54 ms: **none** (p99 per window 66.1-67.4) |
| prefill inside the soak (222) | device 65-890 ms (p50 265, mean 322), host-seen 98-1,122 ms (p50 349) |
| canary (9 instances, rows 0 1 2 4 7, different neighbours and times) | tokens equal 9 / 9, per-step hidden-state hashes equal 9 / 9: **bitwise** |
| replay: 6 soak requests (2 reaching position 2047: 1,803 and 1,849 tokens; 2 of 765 / 869; 2 short) run again ALONE in another row | 6 / 6 token streams bitwise equal |
| replay: the same 6 together in shuffled rows | 6 / 6 equal |
| long single stream (200-token prompt, 1,849 tokens, last fed position 2047) | completes; step p50 65.50 ms, max 68.29; first 200 steps p50 65.72, last 200 steps p50 65.42 (no growth with context: all 2048 slots are attended every step); 108 distinct tokens in the last 200 (no collapse into one repeated token) |
| memory | device memory (neuron sysfs `device_mem/total`, both cores): 12,584,525,824 B at step 250, 12,585,508,864 B (+0.94 MiB, one step) from step ~750 to the end: flat. /dev/shm 0 MB throughout |
| host memory | daemon RSS 1,394 -> 1,464 MB over 13,750 steps (**+5.3 MB per 1,000 steps**). Isolated afterwards with `tools/loop_rss.py` (serve plan without weights, 4,000 repetitions per phase): `run d0->h1` alone +6.8 / +4.4 KB per repetition (two consecutive phases; one repetition = 18 `nrt_execute` calls = ~0.25-0.4 KB per call), input writes (2 x 108 KB) 0.00, result reads 0.00. So the growth is inside `nrt_execute` (libnrt; `neffchain.cpp` only allocates two small vectors per group, freed), it does NOT fade over 12,000 repetitions. At 4.4 KB per step: 10^6 steps (~18 h at B = 8) would add ~4.4 GB of the box's 30 GB: harmless for a soak, a real leak for a server that runs for days (restart policy or a libnrt fix needed; not investigated further - RESOLVED in section 17.4: it is the runtime's bounded 64 MiB debug memory log, off by default in neffchain now). The python driver fluctuates 187-486 MB (per-step records kept for the statistics) |
Reading: the loop is stable at the scale tried (14k steps, 104k tokens, 222 request lifecycles, position 0 to 2047 in every row, every
row used 21-31 times). The step time is a flat 65.6 ms at B = 8 (section 10 measured 65.7 in a 64-step run). Rows are independent AND the result of a
request does not depend on which row it occupies, on its neighbours or on when it ran: the bitwise equality holds for hidden states
(canary, 9 x 100 steps x 5120 floats hashed), and for token streams up to 1,849 tokens. What the soak does NOT show: 10^5 steps
(this is 1.4 x 10^4), host memory flatness (+4-7 KB per step inside libnrt, see above), EOS / stop handling, sampling,
concurrent use with the other agent's process on the same cores (the lock serialises runs).

## 16. Static safety net for the hand-scheduled streams (branch neff-kernels) - MEASURED (CPU), findings device-checked

**What it is.** `tools/stream_check.py` decodes the emitted engine streams (bytes only, nothing of the builder) and proves a
happens-before order for every pair of instructions that touch the same bytes. `tools/ve_raw_check.py` runs it over ~30 configs
(`batch_stream` kv8 / f32 / pmask / dapp / alias / B = 2..32 / K = 1..8 / S up to 8192, `prefill_stream` + `prefill_kv8` at
T0 = 0 / 640 / 1920 / 2048 / 8064, PF_DQ = 0 and 1, the head graph, the new gin16 and append-guard builds), `tools/guards.py` is the
one command that runs everything (section 16.5).

Model (the device rules of AGENTS items 62-72 as code):
- threads: PE, ACT, DVE, Pool in stream order, plus one queue thread per asynchronous completion semaphore (every
  `PSEUDO_DMA_DIRECT2D`, every collective, the identity load).
- own order: PE and the synchronous Pool ops are serial; an ACT instruction can overtake only the instruction right before it
  (the 2026-12-17 scale_ptr bug); the DVE has no implicit order at all. Completion is in order within a thread.
- clocks: per instruction and thread "how many leading ops of that thread are known complete when this one starts", built from the
  waits. A wait on PE / ACT / DVE / Pool progress (+1 per signalling op) gives everything that op knew. A wait `(q, 16 k)` on a
  DMA queue semaphore gives "the first k DMAs of q are complete" **only if DMA k + 1 of that queue is causally after some
  instruction that waits for exactly 16 k** - otherwise the 16 separate +1s of an in-flight DMA can satisfy the wait early (the
  KV-slot bug of AGENTS item 66); such a wait is reported (`dma-accounting`) and gives nothing.
- memory: SB as per-partition byte ranges (access patterns expanded exactly, strides and broadcasts included), PSUM, the HBM tables
  that some DMA of the graph writes (in-place KV caches, outputs; a register-addressed append counts as "anywhere in the table"),
  collective scratch.

Rules: `race` (read/write or write/write of the same bytes on two threads with no order proven either way: PE/ACT -> DVE,
DVE -> PE, engine <-> DMA, KV append <-> KV chunk load, layer l+1's input DMAs <-> layer l's readers), `psum-bank` (the same at
bank granularity for PE writes: status 1004 even when the bytes differ), `dve-raw` / `act-raw`, `dma-accounting` (also wait values
that are not a multiple of 16), `deadlock` (a wait for a count the semaphore never reaches, or a wait cycle: the launch would hang),
`caps` (65,536 instructions per stream, DIRECT2D count0 x count1 <= 8,192, semaphores shared between a queue and an engine).
Pure ordering carriers (an op whose only effect is a write of <= 8 bytes that nothing but other carriers reads: VeChain's `ext`
word, the head's `hz` self-copies) are recognised automatically; their operand values are don't-care.
A whole K = 5, 40-layer-equivalent graph (52k PE + 3.5k DVE + 3.3k ACT + 1.1k Pool instructions) checks in 1.3 s.
`tools/stream_check_test.py`: 26 hand-made streams, every rule fires on its bug pattern and is silent on the fix.

### 16.1 Mutation test: drop one cross-engine wait at a time

| | waits dropped | redundant (another wait already implies it: every instruction's clock is unchanged) | detected | not detected |
|---|---|---|---|---|
| old checker (section 7) | 40 + 40 sampled | - | **3 / 40 decode, 0 / 40 prefill** | 77 |
| decode kv8 B = 2 S = 512 K = 2 pmask (ALL waits) | 1,043 | 268 | **774 / 775** | 1 |
| decode kv8 B = 8 S = 512 K = 2 pmask dapp (ALL) | 1,493 | 380 | **1,112 / 1,113** | 1 |
| head B = 2 (ALL) | 589 | 125 | **443 / 464** | 21 |
| prefill kv8 T0 = 640 K = 1 (ALL) | 1,892 | 582 | **1,309 / 1,310** | 1 |
| prefill kv8 T0 = 0 K = 1 (ALL) | 1,458 | 389 | **1,068 / 1,069** | 1 |
| **total** | **6,475** | 1,744 (27 %) | **4,706 / 4,731 = 99.5 %** | 25 |

The 25 undetected ones are "slack": the clocks change, but no two instructions that share bytes become unordered. 20 are the head
graph's "all consumers of the row buffer are done" waits (ACT carrier before each PSUM -> rowbuf copy): they wait for the whole
group's DVE chain (10 ops) where exactly one op reads the row buffer, and that op is also ordered through the PE. The other 5 are one
wait each that orders more than any data dependency needs (e.g. the first DVE carrier of the head behind the constant DMAs, whose
readers also wait through the PE). None hides a race in the model. Known limit: a wait that guards something outside the model is
"slack" too - `KV8_WAIT_FIRST` (status 1204 without it, cause unknown, section 2.2 of the review) is the example; the checker cannot
say such a wait is unnecessary. The default run samples 40 waits per config (30 s) and fails below 90 % detection;
`python3 tools/ve_raw_check.py --mutate-all` reproduces the table (16 min).

### 16.2 What the checker found in the committed builders

| finding | where | status |
|---|---|---|
| **KV chunk reload not ordered behind the V dequant** (real, latent): in the dequantised prefill attention (PF_DQ = 1, the serving default) the next chunk load into a slot waited only for the DVE's K dequant; the ACT's V dequant ops of the last kv head (4 ops, 128 partitions x 128 codes each, reading the slot's `vs` / `svs`) were not waited for. The V and SV DMAs of the reload could overwrite codes the ACT still reads. Only prompts beyond 2 HBM chunks (T0 >= 1,536 at S = 2048) reach it; safe so far by timing (the K DMA, 262 KB, goes first on the same queue) | `prefill_kv8.py` `prep_dq` | fixed: a Pool wait slot (op164) on the last V dequant before the reload (`LOAD_AFTER_VQ`); Pool stream of T0 > 0 graphs changed (2 golden hashes), device result bitwise equal (section 16.3) |
| PE reads the first chunk's K codes without waiting for the DVE that writes them | `prefill_kv8.py` non-default `PF_DQ=0` path | fixed (one `pe_wait`); PF_DQ = 0 is a bisect build, not re-run on the device |
| unordered write/write on the head's dummy word `hz` (ACT and DVE carriers) | head graph | benign by construction (values never read): recognised as carriers, stream unchanged |
| decode (`batch_stream`), all variants | | **no finding**: every one of 1,043 + 1,493 waits is either needed (dropping it is flagged) or implied by another |

### 16.3 Instruction cap, DMA element cap

- Every emitter now raises `stream_check.StreamCapError` with the numbers (`batch_stream ldd2k10s2048: engine stream over the
  65536-instruction cap: PE0.bin 76336 (+10800); all streams: {...}`) instead of a bare assert; `NEFF_ALLOW_OVER_CAP=1` lets a
  graph through for experiments.
- **Over the cap on the device (MEASURED): the 65,536 limit is not real.** Decode B = 2, S = 2048: K = 10 = 76,336 PE
  instructions and K = 20 = 152,671 load without a warning and run. K = 10 on real weights (B = 8, 90,262 PE instructions, serve
  plan, 8 rows x 64 teacher-forced steps): the last-layer hidden states are **bitwise equal** to the K = 5 build (sha256 of
  [8, 64, 5120] f32 identical). Timing, zero-weight bench, 2 x 60 runs (p10 ms per 40 layers): K = 4 51.4-51.6 (10 launches),
  K = 5 51.14 / 51.19 (8), K = 8 50.93-50.99 (5), K = 10 50.79 / 50.84 (4), K = 20 50.53 / 50.65 (2): about 0.09 ms per saved
  launch, **-1.1 % at K = 20**. (A first 10-run sample of K = 10 right after the load measured 59.8 ms; the first executions of a
  big graph are slow, it does not persist.) The build error stays the default because only K = 10 has a real-weight bitwise
  check and nothing above 152,671 instructions was tried; `NEFF_ALLOW_OVER_CAP=1` is the switch. Consequence for the review's
  item 9 ("context beyond ~32k does not build"): the per-stream cap was our own assert, the device takes at least 2.3x more.
- DIRECT2D descriptors: the ring planner's 8,192-element limit (16,384 = sequencer BAD_OPCODE, AGENTS item 63) is checked on every
  Pool DMA of every config (`caps`), and `tools/guards.py` checks that the ring DMAs cover every weight tensor exactly once.

### 16.4 Device append: host check, device clamp, fuzz (MEASURED on device)

The append DMA (section 8) writes at `table + Pool register`; a wrong offset used to be an unchecked write. Three layers now:

1. **Host**: `loop_box.append_offsets` refuses `n_past` outside `[0, S)` and `check_append_offsets` verifies that every one of the
   4 x B offsets keeps its write span inside the row's region (`tools/guards.py` also proves, from the emitted streams, that the
   host offsets address exactly the bytes the static (non-dapp) graph writes at the same position).
2. **Device clamp (new default, `Cfg.dapp_guard = "clamp"`)**: two Pool register ALU ops (op168) per append DMA,
   `reg = min(max(reg, first byte of row b), last offset whose write still ends inside row b)`. Register ALU codes
   device-probed with `tools/dynappend_probe.py` (`REG_EXTRA`): 6 = mul (the compiler's), **4 = add, 8 = max, 9 = min** all work.
   Whatever the host sends, row b's append can only hit row b's own cache.
3. **Runtime bound check (`dapp_guard = "check"`, optional)**: why the oracle's bound byte "failed to load" (section 8): byte 39
   of the DMA is `0x80 | R` where R is a register that RECEIVES the largest valid offset, and the op218 extension's u32 @16 is
   the size the write must stay below. The earlier probe had put 1024 there (-> `calculate_max_reg_offset: OOB access detected in
   NEFF ... Access size: 261633, Variable size: 1024`, a LOAD error) and later named the offset register itself as R (then every
   write lands at the last valid position: the runtime overwrites the offset with the bound). With R != the offset register and
   size = the end of row b, an offset past the row's end fails the execution: `scatter/gather (indirect memory copy via scalar
   DGE) out-of-bound access`, NRT status 1006. It bounds only the END (an offset below the row start is not caught).

Fuzz (`tools/fuzz_dapp.py`, zero-weight decode plan L = 10 layers, B = 4, S = 2048: all 80 K / V / SK / SV cache tensors filled with
0xA5, one step, every byte read back; 172 MB of canaries per case):

| build | in-range: n_past = 0, 1, 127, 128, 511, 512, 513, 1023, 1024, 1535, 1536, 2046, 2047 on all rows, 2 mixed, 5 random | out-of-range in one row (host check bypassed): n_past = S, S + 1, 2 S, 10^6, -1 in row 0 and row 3; offsets 0xFFFFFFFF, 0x7FFFFFFF, another row's offsets |
|---|---|---|
| no guard | 20 / 20: the changed bytes are exactly the slot of every row (21,120 bytes per layer and core, 100 % covered), nothing else | not run (it would write outside) |
| **clamp (default)** | 20 / 20 exact | **13 / 13: every changed byte stays inside the bad row's own region, the other rows' appends are exact** |
| check | 20 / 20 exact | 11 runs fail with status 1006 before anything outside the rows is written, and the SAME daemon runs the next in-range step exactly (11 / 11 recoveries); the 2 cases whose offset is below the row (n_past = -1 in row 3, row 0's offsets in row 3) are not detected and write into the earlier row |

Cost of the clamp, 40 layers, zero-weight bench, 2 x 60 runs each (p10 / p50 ms): B = 2 none 51.18 / 51.25 and 51.19 / 51.31,
clamp 51.23 / 51.40 and 51.40 / 51.49 (+0.05 .. +0.2 ms); B = 8 none 60.91 / 60.99 and 60.99 / 61.03, clamp 60.99 / 61.04 and
60.95 / 61.01 (0); check B = 2 51.16 / 51.75 and 51.44 / 52.15, B = 8 60.95 / 61.03. The clamp is inside the run-to-run spread
(0.1-0.2 ms), so it is on by default; `LOOP_DAPP_GUARD=none|check` selects the others.

### 16.5 Runtime safety (neffchain, MEASURED)

- **Timed iterations are checked**: chain-mode directive `check` reads the `out` views after every timed iteration (outside the
  timed window) and compares their fnv1a-64 with the warm run's; mismatches are counted and fail the run (`CHAIN MISMATCH`, exit 3).
  Device test: 25 iterations of the append probe, `CHECK iters=25 outs=2 mismatches=0`.
- **Per-step canary**: serve command `hash VIEW OFF BYTES` (device read + fnv1a-64 in the daemon, no file round trip):
  0.08 ms for a 40 KB hidden state. `SOAK_DEV_HASH=1` makes `loop_soak.py` hash the canary rows this way.
- **Watchdog**: `wd MS` (set by `loop_box.Daemon` from `LOOP_WD_MS`, default 30 s): a `run` that takes longer prints
  `ERR watchdog ...` and the daemon exits with code 3. Device test: fired on a 5 ms limit (`run exceeded 5 ms (7 ms so far)`,
  exit code 3), a fresh daemon on the same cores was ready 11.3 s later and ran clean (plus the weight streaming, 113 s, in a real
  deployment: the weights live in the daemon's device buffers).
- **Errors**: a failed `run` now replies `ERR exec status=N step=K`. Default: the daemon exits (code 2) - the supervisor restarts
  it, the safe choice after 1203 / 1004. `keep 1` keeps it serving: verified for status 1006 (11 induced bound-check failures,
  each followed by an exact step in the same process). 1203 / 1004 were not induced on purpose (no known way to trigger them
  without a racy graph); AGENTS item 49's "dirty device needs instance stop/start" case is not covered by any of this.
- **Host memory**: section 17.4.

### 16.6 One command

`python3 tools/guards.py` (CPU only, ~1.5 min; `--quick` 25 s without the mutation sample): golden stream hashes, the
happens-before check of ~30 configs + mutation sample, the checker's unit tests, emitter numerics against numpy (append offsets ==
the static graph's append bytes and the clamp immediates == the row bounds; the weight ring covers every weight tensor exactly
once; the head's argmax indicator is exact in f32 incl. ties and one-ulp neighbours), and the older class-A gates. Exit 0 = nothing
changed silently and nothing is provably racy.

## 17. Decode speed: where the 51 ms go, what the levers gave (branch neff-kernels) - MEASURED, one session 2026-12-21

All decode timings: `loop_bench.py` on a serve plan without weights (zero buffers: the same bytes are streamed, the numbers agree
with the real-weight benches of the same session: B = 8 60.96 vs 60.9), 60 back-to-back runs after 3 warm-ups, device time of
`run d0 d1` (8 launches of K = 5 layers on both cores). Back-to-back benches have a heavy tail in about half of the runs (p90
70-90 ms, max 110 ms: the power-throttle / slow mode of `docs/neuron-prefill.md` section 3; the soak of section 15, with 3 ms of
host work between steps, does not show it), so **p10 / p50 / min** are compared, never the mean.

### 17.1 Profile of one K = 5 graph (neuron-profile, 2-rank capture, rank 0; B = 2, S = 2048, pmask + dapp)

6,294.9 us for 5 layers = 1,259 us per layer (x 40 = 50.4 ms; the loop measures 51.1: 0.09 ms per launch).

| per layer (mean of 5) | wall us | DMA MB | DMA active us | PE active | DVE | ACT | all-reduce | nothing busy |
|---|---|---|---|---|---|---|---|---|
| attention half: residual, rms1, q/k/v projection, rope, k/v quantise + append, 8 KV chunks, o projection, all-reduce | 247 | 33.7 | 162 | 128 | 55 | 14 | 4.3 | 24 |
| MLP half: residual, rms2, gate + up, silu, down, all-reduce | 1,009 | 250.3 | 971 | 876 | 15 | 34 | 8.2 | 11 |

- The weight stream runs on all 16 DMA engines of the software-dynamic queue at **251.8 GB/s while active (259 GB/s inside the
  MLP half)**: there is no idle queue to add. The "multi-queue ring sweep" lever (review section 4, est. 6-12 %) does not exist:
  the ring already saturates the DMA engines; a slot count / size sweep would move nothing but the prefetch depth.
- The MLP half is DMA-bound: 1,009 us against 973 us for its 252.2 MB at 259 GB/s (96 %). The quantise chains in front of gate / up
  and down are hidden: while the PE waits for them the DMA fills the 4 ring slots (16 MB = 62 us of streaming), and the PE (288 GB/s
  equivalent) then catches up.
- The attention half is a dependency chain: 247 us of wall for 26.2 MB of weights that need 101 us of DMA. Timeline of one layer
  (us after the previous all-reduce): 0-35 residual add + rms1 + quantise xn (PE and DMA idle: the ring is full); 35-97 q/k/v
  projection at PE speed (the ring refills with o-proj and the first gate chunks); 97-113 tiles, column scales, rope, k/v quantise,
  the 8 append DMAs; 113-125 the first 3 KV chunk loads (they wait for the appends); then one chunk every 6.7 us (8 chunks);
  o quantise; o projection; all-reduce at 243. About 85 us per layer with no DMA at all = **6.7 % of the step that only a shorter
  attention chain or a larger SB prefetch buffer can recover** (the SB holds 24.6 MB, the ring 16.4 MB of it).
- Bound if the DMA never idled: 1,133 us per layer = 45.3 ms; today 50.4 ms (90 %).
- All-reduce: median 4.1 us, 10 per graph, 12.5 us per layer including the trigger; overlapping it with anything is worth < 1 %.

### 17.2 Levers (B = 2 and B = 8, S = 2048, 40 layers)

| lever | B = 2 ms (p10 / p50) | B = 8 ms | gain | accuracy | risk / status |
|---|---|---|---|---|---|
| baseline (K = 5, fp8 GEMM inputs) | 51.14 / 51.24 | 60.91 / 60.99 | | section 14 | |
| K = 8 / 10 / 20 layers per graph | 50.93 / 50.79 / 50.53 | K = 10 (real weights): 60.60 vs 60.96 | -0.4 % / -0.7 % / **-1.1 %** | bitwise equal (K = 10 checked on real weights) | above our 65,536-instruction assert (section 16.3); opt-in |
| bf16 transients only (`LOOP_B16=gu,rms,o`) | 51.13 / 51.20 | - | 0 | section 14.2 item 4: none | - |
| **bf16 GEMM input, down-proj only** (`LOOP_G16=d`) | 50.99 / 51.2 | 60.44-60.52 / 60.68 | -0.3 % / -0.7 % | better: section 18 | new numerics, opt-in |
| bf16 GEMM inputs down + gate/up (`d,h`) | 50.74-51.02 / 50.85-51.11 | - | -0.5 % | - | |
| **bf16 GEMM inputs at all four sites** (`LOOP_G16=q,o,h,d`) | **50.31-50.40 / 50.38-50.78** | **59.65 / 59.76** (real weights 59.88 vs 60.96) | **-1.6 % / -2.0 %** | better: section 18 | new numerics, opt-in, recommended |
| device append clamp (safety, default on) | +0.05 .. +0.2 | 0 | noise | bitwise | section 16.4 |
| multi-queue weight ring | - | - | none available | - | see 17.1 |
| all-reduce overlap, DMA queue balance | - | - | < 1 % possible | - | not built |

The gin16 gain is the two quantise chains of the attention half (xn, o: on the critical chain); the two of the MLP half were
already hidden behind the ring. K = 20 and gin16 are independent: together about 49.8 ms at B = 2 (-2.7 %), not measured in one build.

### 17.3 Not done in this round (Part A items 2 and 3)

- (Resolved on neff-prefill2, section 19: the prefill chains, the B >= 4 question and the per-chunk schedule.)
- Prefill PE-idle (~190 us per layer), all-reduce overlap in the prefill, 256-row weight pass: not touched. The profile method
  (17.1) and `tools/stream_check.py` (which now makes reordering the prefill chains much less risky) are the starting points.
- Long-context B >= 4 KV streaming, row-group attention: not built. From 17.1 the per-chunk cost is chain latency (one 512-key
  chunk per row every 6.7 us; about 10 serialised DVE ops per chunk: 4.4 us of DVE), not DMA rate: B = 8 costs +245 us per layer
  for its 24 extra chunks (10 us each). The levers that follow from that: fewer, larger chunks (CH = 1024: the cache layout changes
  with it), the per-chunk rescale `o *= alpha` on the ACT instead of the DVE (the prefill does this), the new token as its own SB
  chunk so the chunk loads stop waiting for the appends (-10..15 us per layer at every B). Estimates, not measurements.

### 17.4 The host-memory "leak" of section 15 is the runtime's debug memory log - MEASURED

`tools/loop_mem.py` (daemon command `mem`: VmRSS + glibc mallinfo2), zero-weight plan L = 10 + head (6 `nrt_execute` per rep),
4,000 reps per variant:

| runtime knob (plan `env` line) | RSS per rep | malloc in-use per rep | mmap'd total |
|---|---|---|---|
| none (default) | **+1.50 KB** (0.25 KB per `nrt_execute`, the section 15 number) | +0.001 KB | 259.7 MB |
| `NEURON_RT_TRACE_NUM_ENTRIES=0`, `NEURON_RT_IO_RING_CACHE_SIZE=0`, `NEURON_RT_ENABLE_MEMORY_METRICS=0`, `NEURON_RT_LOG_LEVEL=ERROR`, `NEURON_RT_LOG_COALESCING_ENABLED=0`, `NEURON_RT_INSPECT_ENABLE=0` | +1.50 KB each | ~0 | 259.7 MB |
| **`NEURON_RT_DEBUG_MEMLOG_MAX_SIZE=0`** | **+0.000 KB** | +0.001 KB | **192.6 MB** |

The malloc heap never grows (in-use flat, `malloc_trim` only returns the same 12 MB in every variant): the growth is first-touch
of a 67 MB mmap'd buffer, libnrt's debug memory log, written at ~0.25 KB per execute. It is a bounded buffer, not a leak in the
allocator sense; with the log size set to 0 the buffer does not exist and the RSS is flat. `neffchain` now sets
`NEURON_RT_DEBUG_MEMLOG_MAX_SIZE=0` before `nrt_init` (unless the variable is set or `NEFFCHAIN_KEEP_MEMLOG=1`). No restart cadence
is needed for memory. Confirmation on the full plan and the plateau of the default: section 17.5.

## 18. bf16 GEMM inputs in the decode graph (`Cfg.gin16`, branch neff-kernels) - MEASURED, one session 2026-12-21

Section 14.4's hypothesis, built: at each projection the stationary operand of the weights-moving GEMM is the bf16 activation
tile itself (`LW bf16 [128 k, M]` x `MM fp8 weights`, the operand pair the attention already uses for q x K^T and p x V) instead of
per-row fp8 codes; the PSUM result needs only the column scale (no per-row activation scale on the ACT copy). The whole quantise
chain of the site disappears (2 abs ops, a max tree over the tiles, PE transpose + ACT, reduce, scale, reciprocal, ACT, PE, ACT,
multiply, ACT cast: 12 DVE + 2 PE groups + 4 ACT ops). Sites: `q` (xn -> q/k/v), `o` (attention output -> o-proj), `h` (hn -> gate /
up), `d` (silu(g) u -> down-proj), in the head graph `lm` (normed hidden state -> lm_head). `LOOP_G16=q,o,h,d[,lm]`; the matching bf16
transients (`b16` rms / o / gu) are switched on automatically. Opt-in: the default streams are byte-identical (golden hashes).
Static check: `stream_check` clean on B = 2 / 4 / 8 / 16-alias builds and the head.

Accuracy. The bf16 checkpoint and its per-step reference arrays are gone from .229, so the comparison is against the box's f32
teacher-forced reference over the SAME fp8 weights (`loop_ref.py`, section 2: what our kernels add on top of the weights =
"device vs ref8" of section 14.1, 0.111 there on 24 prompts). 4 prompts (wiki_a 224, wiki_b 704, code_py 1312, code_cpp 1952
tokens) x 2 continuations (engine greedy E, device greedy D) x 64 teacher-forced steps = 512 steps, B = 8 serve plan (device prefill
unchanged = fp8 activations, device append, K = 5), last-layer hidden state read back, bf16 lm_head in f32 on the host:

| decode build | logits rel-L2 mean / p50 / p95 / max | KL(ref || dev) nats | top-1 = ref | layers ms (B = 8, real weights) | step ms end to end |
|---|---|---|---|---|---|
| fp8 GEMM inputs (default) | 0.1297 / 0.0999 / 0.336 / 1.11 | 0.01196 | 96.9 % | 60.96 | 65.4-66.2 |
| gin16 = d (down-proj input only) | 0.1202 / 0.0927 / 0.311 / 0.84 | 0.00866 (-28 %) | 95.9 % | 60.66 | 65.3 |
| **gin16 = q, o, h, d** | **0.0997 / 0.0741 / 0.258 / 0.70** | **0.00766 (-36 %)** | **97.3 %** | **59.75-59.88 (-2.0 %)** | **64.4-64.5** |

Per prompt (rel-L2, default -> all four sites): wiki_a 0.095 -> 0.061, wiki_b 0.095 / 0.119 -> 0.088 / 0.095, code_py 0.159 -> 0.103,
code_cpp 0.155 / 0.160 -> 0.147 / 0.140. Top-1 moves by +-5 steps of 512 between builds (near-ties), KL is the stable metric.

Reading:
- It is free: the step gets 1.6 % (B = 2) to 2.0 % (B = 8) FASTER and the kernel-added error drops by a quarter (rel-L2) to a third
  (KL). The task's bound was "< 3 % step time for the down-proj input"; the cost is negative for every site.
- It does not reach the emulation's 0.069 (section 14.3, activations not quantised anywhere): the prompt's KV cache still comes
  from the prefill graphs, which quantise their GEMM inputs to fp8 (activations are the moving operand there), and the cache of a
  224-1,952-token prompt dominates what 64 decode steps attend to. The remaining lever is the prefill; not built.
  (Built on neff-prefill2: 0.0341 with bf16 GEMM inputs in the prefill too, section 19.3. In the prefill the activations are
  the STATIONARY operand, as in decode.)
- Head (`lm`): 2 flips in 360 decisions with the fp8 input and 2 in 360 with the bf16 input (host f32 head on the same hidden
  state, 4 prompts x 90 free-run steps; flipped gaps 0.010 / 0.013 and 0.016 / 0.114 logits): no measurable change at this sample
  size; head time 1.42-1.44 ms either way. The head's error is its fp8 weight rows, not the activation.
- Rows stay independent (there is no per-row scale left to get wrong): the 4 duplicated rows of the free run produced the same 90
  tokens as their twins in both builds, and the hidden-state hash of the 8 x 64 run reproduced bitwise in a second process
  (630ea8f53dd4f942 twice; default build 32df953bb6ad4784 three times, including the K = 10 and the old-prefill-stream builds).
- Soak of this build (gin16 = q, o, h, d + lm head, clamp, watchdog 30 s, `SOAK_DEV_HASH=1`; `loop_soak.py`, B = 8, S = 2048, one
  process, 2026-12-21): 82 requests / 33,033 tokens / 4,994 decode steps in 364 s, no error, no watchdog event; step p50 64.45 ms,
  p99 66.26, max 68.13 (device part p50 61.37; the fp8 build's soak of section 15: 65.58 / 66.82 / 70.89), per-window p50 flat;
  canary (10 instances in rows 0, 1, 2, 5, 6): tokens equal and per-step hidden-state hashes (daemon `hash`) equal = bitwise;
  3 requests replayed alone in other rows (730 / 841 / 144 tokens) and together in shuffled rows: 3 / 3 and 3 / 3 equal; long
  single stream 1,849 tokens to position 2047, p50 64.32 ms, max 67.60. Daemon RSS 1,388 MB at steps 250 and 500, 1,395 MB at step 750 (one jump)
  and exactly flat from there through the 4,250 remaining steps, the replays and the long stream (section 15: +5.3 MB per 1,000 steps); device memory flat.
- Not measured: the 24-prompt bf16-checkpoint metrics of section 14 for this build (reference gone), 10^5 steps, B = 16 / 32
  (build + static check only), long context.

### 17.5 Memory, confirmed on the full plan and to the plateau (MEASURED)

- Full step shape (B = 8, 40 layers + head, 18 `nrt_execute` per rep, zero weights), the new `neffchain` default (log off): RSS
  119.7 MB at every one of 4 checkpoints over 3,000 reps (**+0.000 KB per step**; section 15 had +4.4 .. +6.8 KB), 62.67 ms per rep
  (unchanged).
- The runtime default, head-only reps (2 executes each, `NEFFCHAIN_KEEP_MEMLOG=1`), 240,000 reps: RSS 107.5 MB -> +0.500 KB per rep
  for 131,000 reps -> **171.4 MB, then flat for the remaining 108,000 reps** (+63.9 MB = the 64 MiB log buffer). So even without
  the knob the growth is bounded at 64 MiB per process and reached after ~260,000 executes (~14,500 decode steps at B = 8): the
  soak of section 15 (13,938 steps, +73 MB including the Python-side buffers) stopped just as it levelled off.

### 17.6 Raw data

`docs/neuron-loop-data/kernels/`: `device_j1..j5.txt` (bench, probe, fuzz, watchdog, memory and accuracy lines of the five device
jobs), `gin16_accuracy_*.json` (per-prompt metrics and hidden-state hashes), `mutation_all.txt` (the full mutation run),
`profile_decode_b2_k5_s2048.txt` (the `ana.py` summary of the neuron-profile capture).

## 19. Kernel speed round 2: prefill, bf16 GEMM inputs as the default, streamed-attention schedule (branch neff-prefill2, off neff-kernels) - MEASURED, one session 2026-12-21

Starting point: prefill 1,962 / 1,822 / 1,510 / 1,221 tok/s at T0 = 0 / 2048 / 8192 / 16384 (128-row blocks, 40 layers, layers
only, docs/neuron-fp8kv.md section 10) with "PE idle ~190 us per layer in rms / quantise chains and the two all-reduces";
decode with bf16 GEMM inputs opt-in (section 18: 0.130 -> 0.100, "the remaining lever is the prefill"); long-context decode
"47-50 GB/s at B >= 4 against 99 at B = 2". Result (everything MEASURED in this session unless it says estimated; timings are
p10 of 40-run benches or one 10-iteration chain, never means: back-to-back benches throttle):

| | before | now (default) | where |
|---|---|---|---|
| prefill, 128-row block at T0 = 0 / 2048 / 8192 / 16384 (K = 5 / 5 / 4 / 2) | 65.3 / 70.3 / 84.8 / 105.1 ms = 1,961 / 1,820 / 1,509 / 1,218 tok/s | **56.71 / 61.74 / 76.03 / 96.32 ms = 2,257 / 2,073 / 1,684 / 1,329 tok/s** (+15 / +14 / +12 / +9 %) | 19.2 |
| the same with the opt-in bf16 all-reduce (`PF_AR16=1`) | | 54.5 / 59.6 / 73.8 / 94.5 ms = 2,350 / 2,149 / 1,734 / 1,354 tok/s (+20 / +18 / +15 / +11 %) | 19.2 |
| prefill of a real prompt, device time, 224 / 704 / 1312 / 1952 tokens (serve plan) | 132 / 399 / 741 / 1,090 ms | **115 / 348 / 646 / 952 ms** (-13 %); 110 / 335 / 624 / 917 with `PF_AR16=1` (-16 %) | 19.3 |
| logits rel-L2 vs the f32 reference over the same fp8 weights, 512 teacher-forced steps | 0.1297 (0.0997 with section 18's opt-in decode switch) | **0.0341** | 19.3 |
| KL(ref || dev) / top-1 = ref | 0.01196 nats / 96.9 % | **0.00161 nats / 98.8 %** | 19.3 |
| decode layers, B = 8, S = 2048, real weights (serve plan, mean of 35) | 61.06 ms (59.66-59.77 with bf16 inputs) | **57.81 ms** (-5.3 %; hidden states bitwise equal to the 59.66 ms graph) | 19.5 |
| decode step, B = 4, S = 32768, K = 2 (zero-weight plan, p10) | 119.6 ms with bf16 inputs (120.1-120.3 with fp8 inputs + bf16 transients) | **99.7 ms** (-17 %) | 19.5 |
| decode, B = 16 with device append | hangs (watchdog), never run before | runs: S = 2048 / K = 2 73.2 -> 68.6 ms, S = 16384 / K = 1 197.1 -> 158.6 ms (old -> new schedule, zero-weight plans) | 19.5 |

Switches (old streams byte-identical, golden hashes `... fp8in` and the unchanged decode hashes):
prefill `PF_G16=none PF_CSA=0 PF_ARSPLIT=0 PF_RMSA=0`, decode plans `LOOP_G16=none LOOP_KV=none`.

### 19.1 Where the prefill time was (profile, T0 = 0, K = 5, per layer = mean of 5, rank 0; `prefill8_tp.py time W 40 0 5 - --prof`)

| build | attention half: wall / PE / DVE / ACT / DMA active (us) | MLP half: wall / PE / DVE / ACT / DMA active | all-reduce op | in-chain per layer |
|---|---|---|---|---|
| before | 393 / 137 / 143 / 45 / 177 | 1,211 / 895 / 492 / 153 / 1,049 | 45-53 us | 1,631 us |
| bf16 GEMM inputs | 332 / 135 / 92 / 38 / 179 | 1,144 / 885 / 318 / 128 / 1,052 | 44-46 | 1,506 |
| + bf16 all-reduce | 305 / 135 / 92 / 38 / 151 | 1,115 / 885 / 318 / 128 / 1,022 | 23-28 | 1,448 |
| all switches incl. bf16 all-reduce | 263 / 134 / 58 / 43 / 150 | 1,076 / 884 / 225 / 136 / 1,016 | 23 (rank 1), 23-52 (rank 0) | 1,361 |
| the default (f32 all-reduce) | capture ran throttled (PE 1,291 us in the MLP half), unusable except: all-reduce op 42-43 us on both ranks | | 42-43 | 1,418 |

What the new `ana.py --ar` / `--dmasz` views showed (DMAs and engine activity around each all-reduce; DMA packets by size):
- **The MLP half is weight-stream bound**: 256 MB at 254 GB/s = 1,008 us of its 1,076 us. A DMA packet takes 57 ns per KB
  (4,608 B in 263 ns, 1,536 B in 89 ns, 20,480 B in 1,204 ns) on ~14 of 16 parallel streams whatever the descriptor size:
  nothing to gain from DMA shapes. What is left above the stream is the entry chain (residual add, norm) and the
  all-reduce at the end.
- **An all-reduce of 2.6 MB cost ~95 us of chain, not 45**: SB -> send buffer (~10 us), the collective itself 43 us (its
  transfer runs on 8 streams of 2 KB packets at 64 GB/s, so its time is its bytes: 21 us with a bf16 payload),
  receive buffer -> SB (~7 us), then the 9.4 us residual add, and before it the 9.4 us column-scale multiply. Two per layer.
- **The two cores do not reach the collective together**: with the bf16 payload rank 0's all-reduce op lasts 23-52 us in the
  MLP half because it waits 13-31 us for rank 1 (whose weight stream ran at 251 instead of 254 GB/s in that capture); rank
  1's lasts 22-24 us. This skew is outside the graph.
- DVE two-input ops over [128, 5120] f32 take 9.4 us (1.8 ns per element per SB input stream); a PSUM input is cheaper than
  an SB input (decode, 512 elements: PSUM x SB 0.64 us, SB + SB 1.11 us).

### 19.2 The prefill levers (T0 = 0, 40 layers, K = 5, ms per 128-row block; one 10-iteration chain per build; the old build re-measured three times: 65.23 / 65.28 / 65.50)

Measured cumulatively in this order (the bf16 all-reduce was then taken out of the default, 19.3):

| lever (cumulative) | switch | block ms | tok/s | gain | what it removes |
|---|---|---|---|---|---|
| before | | 65.23 | 1,962 | | |
| bf16 GEMM inputs at q, o, h, d | `PF_G16=q,o,h,d` | 60.24 | 2,125 | -7.6 % | the four quantise chains (2 abs, max tree, PE transposes, reciprocal, broadcast, multiply, ACT cast); the per-(row, 1536-column group) scale of the down-proj input is gone too |
| bf16 all-reduce payload (opt-in) | `PF_AR16=1` | 57.92 | 2,210 | -3.9 % | half the bytes of both collectives (the column-scale step writes bf16, the residual add widens it) |
| column scales on the ACT copy | `PF_CSA=1` | 57.10 | 2,242 | -1.4 % | the DVE column-scale multiplies of q/k/v, o-proj and down-proj: one ACT instruction per transposed tile with `scale_ptr` = the tile's column of the scale tile |
| split send DMA | `PF_ARSPLIT=1` | 56.73 | 2,256 | -0.6 % | the SB -> send-buffer DMA is issued per column part as soon as the part is final (o-proj: per 3072-column group; down-proj: per 1024-column pass of the last group), under the remaining matmuls |
| rms split | `PF_RMSA=1` | 54.56 | 2,346 | -3.8 % | see below |
| gate / up column scales on the ACT too | `PF_CSA=2` | 54.43 | 2,352 | -0.2 % (noise) | 22 DVE ops per layer (DVE 318 -> 225 us in the MLP half) |
| **the default: all of the above without the bf16 all-reduce** | | **56.71 / 56.73** | **2,257** | -13.1 % vs before | |

(`PF_G16 + PF_AR16 + PF_RMSA` alone: 55.74 ms.) Old against new at four context offsets, same session:

| T0 | K | before | default | with `PF_AR16=1` |
|---|---|---|---|---|
| 0 | 5 | 65.28 ms, 1,961 tok/s | 56.71 ms, 2,257 | 54.47 ms, 2,350 |
| 2,048 | 5 | 70.32, 1,820 | 61.74, 2,073 | 59.57, 2,149 |
| 8,192 | 4 | 84.83, 1,509 | 76.03, 1,684 | 73.83, 1,734 |
| 16,384 | 2 | 105.06, 1,218 | 96.32, 1,329 | 94.53, 1,354 |

Outputs finite in every build; the timing graphs share layer-0 weights, so only the serve runs of 19.3 say anything about
accuracy. The gain is a constant ~9-11 ms per block (the layer chains); the streamed attention over the cache (0.5 / 1.6 ms
per layer at 8k / 16k) is untouched, so the relative gain shrinks with T0.

**rms split** (`rms_b_pre` / `rms_b_scale`). The old chain between an all-reduce and the first matmul was residual add ->
square -> PE row sums -> ACT -> Pool rsqrt -> multiply by 1/rms -> multiply by the norm weight (4 DVE passes of 9.4 us and
80 PE instructions in a row). Now the ACT multiplies the residual tiles by the norm weight (one instruction per tile,
`scale_ptr`) straight into the bf16 GEMM input tiles, **unnormalised**; the PE starts the projection as soon as tile 0
exists (one PE wait per tile); the per-row 1/rms is applied where the per-row fp8 scale used to be: by the projection's
PSUM -> SB copy, whose partition is the row. The squares (DVE), the row sums (PE: stationary = the square tiles, moving =
one ones column, so the result is already [rows, 1]), mean + eps (ACT) and rsqrt (Pool) run behind the projection's
matmuls. A matmul is linear in the row, so this is the same arithmetic with one rounding less. Chain after the collective:
residual add (9.4 us) + one ACT instruction.

Not done / did not pay:
- 256 rows per weight pass: no cheap design appeared (bf16 activations need twice the SB of fp8 codes; the MLP half is at
  the stream bound for 128 rows, so 256 rows is the only lever beyond ~2,900 tok/s).
- Splitting the residual add so the first tiles are ready earlier (estimated -10 us per layer), K = 8 layers per graph
  (5 launches instead of 8, estimated -0.2 ms per block, above the 65,536 assert): not built.
- The attention half (263 us for 30.6 MB of weights = 120 us of stream) is a dependency chain: rope, new-block
  quantisation, 16 heads of streamed attention, o-proj, all-reduce. During it the ring (4 x 12 KB x 128 partitions = 6.1 MB
  = 24 us of stream) is full; only more SB for the ring or a shorter chain helps. Not attempted.
- Ceiling: 278 MB per layer at 254 GB/s = 1,094 us -> 2,925 tok/s. Default 1,418 us in chain (77 %), 1,361 with the bf16
  all-reduce (80 %).

### 19.3 Accuracy: bf16 GEMM inputs in the prefill were the missing piece (serve plan B = 8, S = 2048, K = 5, real weights)

Protocol of section 18: 4 prompts (wiki_a 224, wiki_b 704, code_py 1312, code_cpp 1952 tokens) x 2 continuations (engine
greedy E, device greedy D) x 64 teacher-forced steps = 512 steps; device prefill -> device cache copy -> decode; last-layer
hidden state read back, bf16 lm_head in f32 on the host, compared with the f32 teacher-forced reference over the SAME fp8
weights (`loop_ref.py`): what the kernels add on top of the weights. `tools/loop_acc.py`. Three serve sessions (j1, j2, j3).

| prefill | decode | logits rel-L2 mean / p50 / p95 / max | KL(ref || dev) nats | top-1 = ref | hidden-state sha256 | prefill device ms (224 / 704 / 1312 / 1952 tokens) |
|---|---|---|---|---|---|---|
| fp8 inputs (old) | fp8 inputs (old) | 0.1297 / 0.0999 / 0.336 / 1.11 | 0.01196 | 96.9 % | 32df953bb6ad4784 (= section 18, bitwise) | 132 / 399 / 741 / 1,090 |
| fp8 inputs (old) | bf16 inputs | 0.0997 / 0.0741 / 0.258 / 0.70 | 0.00766 | 97.3 % | 630ea8f53dd4f942 (= section 18, bitwise) | 132 / 399 / 740 / 1,088 |
| bf16 inputs only | bf16 inputs | 0.0341 / 0.0249 / 0.082 / 0.46 | 0.00170 | 98.8 % | e8ab798c0dfd9286 | 122 / 369 / 685 / 1,008 |
| **bf16 inputs + ACT scales + split send + rms split (the default)** | bf16 inputs | **0.0341 / 0.0250 / 0.096 / 0.38** | **0.00161** | **98.8 %** | 799264741bd8240b | **115 / 348 / 646 / 952** |
| the default + bf16 all-reduce (`PF_AR16=1`) | bf16 inputs | 0.0360 / 0.0259 / 0.093 / 0.64 | 0.00201 | 98.4 % | a6a88ab7acfecdfe (twice: j1 and j2, bitwise) | 110 / 335 / 624 / 917 |
| the default + bf16 all-reduce | bf16 inputs + `LOOP_KV=ord,mp,ra` | identical | identical | identical | **a6a88ab7acfecdfe** (bitwise equal: 19.5) | 110 / 335 / 622 / 917 |
| **the default** | **bf16 inputs + `LOOP_KV=ord,mp,ra` (the default)** | **0.0341 / 0.0250 / 0.096 / 0.38** | **0.00161** | **98.8 %** | **799264741bd8240b** (third session j3: bitwise equal to the row with the old schedule) | 115 / 348 / 650 / 953 |

Per prompt (rel-L2, old -> default): wiki_a 0.095 / 0.098 -> 0.020 / 0.021, wiki_b 0.095 / 0.119 -> 0.023 / 0.024, code_py
0.159 -> 0.043, code_cpp 0.155 / 0.160 -> 0.046 / 0.052.

Reading:
- Section 18's guess was right and the effect is larger than its emulation said (0.069): with fp8 activations at the four
  GEMM inputs of the PREFILL every cached key / value carried the 3-6 % quantisation steps of its inputs. With bf16 inputs on
  both sides the kernel-added error is **3.8x smaller than the old default** (KL 7x smaller); top-1 agreement with the f32
  reference goes from 496 to 506 of 512.
- ACT column scales, split send DMA and the rms split cost nothing measurable (0.0341 with and without them; different
  rounding, so a different hash).
- The bf16 all-reduce is the one switch that is not free: mean 0.0341 -> 0.0360, KL 0.0016 -> 0.0020, top-1 506 -> 504 of
  512, for -3.7 % prefill time. Per prompt it goes both ways (wiki_b 0.023 -> 0.020, code_cpp_E 0.046 -> 0.060), so 4
  prompts do not prove a loss - but they do not show "free" either, so it stays opt-in.
- What is left (0.02-0.05) is the fp8 KV cache (6 % steps per stored element) and the bf16 rounding of the GEMM inputs; not
  attributed further.
- **Device head, a correction to section 9.** Device head vs the host f32 head on the same hidden state, 90 free-run steps x
  4 prompts (duplicate rows produced identical tokens in every build):

  | build | head input | flips in 360 | host top-2 gaps of the flipped decisions |
  |---|---|---|---|
  | old prefill + old decode | fp8 | 2 | 0.013, 0.011 |
  | old prefill + bf16 decode | bf16 (`lm`) | 2 | 0.016, 0.114 |
  | bf16 prefill + bf16 decode | bf16 (`lm`) | 3 | 0.114, 0.111, 0.010 |
  | default + `PF_AR16=1` | bf16 (`lm`) | 4 | 0.082, 0.093, 0.075, 0.026 |
  | default + `PF_AR16=1` (with and without `LOOP_KV`) | fp8 | 2 | 0.082, 0.075 |
  | **default** (old and new decode schedule: the same 5) | fp8 | 5 | 0.112, 0.176, 0.010, 0.007, 0.060 |

  Section 9 concluded "a flip needs a near-tie below 0.03 logits" from 666 decisions. That was a sampling artefact: on the
  new streams the same head graph flips at gaps up to 0.18 (wiki_b steps 17 and 38: the device picks 2453 / 1044 where the
  f32 head picks 1294, in every build, fp8 or bf16 head input). The head's error is its fp8 lm_head rows (1.6-5 % of the
  logits norm, section 9), nothing in this branch touches it, and the `lm` switch does not change it - `lm` stays opt-in
  because it buys nothing. With the hidden state now at KL 0.0016 the head is the largest remaining source of token
  disagreement (0.6-1.4 % of greedy decisions).

### 19.4 Defaults

- `tools/loop_tp.py`: `LOOP_G16_DEFAULT = "q,o,h,d"`, `LOOP_KV_DEFAULT = "ord,mp,ra"` (decode plans; the head keeps fp8
  inputs). `LOOP_G16=none LOOP_KV=none` = the old graph.
- `tools/prefill_stream.py`: `PF_G16=q,o,h,d PF_CSA=2 PF_ARSPLIT=1 PF_RMSA=1`, `PF_AR16=0`; test builds without the
  pipelined MLP (attention-only, `PF_DH2=0`) fall back to the plain path. NEFF names carry the switch tags
  (`pf8c3k5s2048gdhoqc2sr`, `ldd8k5s2048vmorgdhoq`).
- `Cfg.dapp_batch = 8` (B = 16 fix, 19.5).
- Guards: 26 golden configs (the 3 default prefill hashes changed = intended; the old prefill path is pinned as
  `... fp8in` with the previous hashes; the two serving decode shapes with `kvopt` are new), the happens-before check
  covers the old path, every switch alone and all together up to T0 = 16,256 and the decode `kvopt` variants at
  B = 2 / 4 / 8 / 16; mutation samples on the new streams: 175 of 176 (prefill) and 116 of 117 (decode kvopt)
  non-redundant waits detected.
- Soak of the default pair (`loop_soak.py`, B = 8, S = 2048, one process, clamp, watchdog 30 s, `SOAK_DEV_HASH=1`): 82 requests / 33,033 tokens / 4,994 decode steps in 348 s, no error, no watchdog event; step p50 62.21 ms, p99 63.73, max 65.68 (device part p50 59.15; section 18's build 64.45 / 66.26 / 68.13, section 15's 65.58 / 66.82 / 70.89); per-1000-step windows p50 62.38 / 62.30 / 62.13 / 62.14; canary (10 instances in rows 0, 1, 2, 5, 6): tokens and per-step hidden-state hashes equal = bitwise; 3 requests replayed alone in other rows (730 / 841 / 144 tokens) and together in shuffled rows: 3 / 3 and 3 / 3 equal; long single stream 1,849 tokens to position 2047, p50 62.11 ms, max 66.67; daemon RSS 1,355 MB -> 1,362 MB (one step at sample 3, flat for the remaining 16 samples). Not measured: 10^5 steps, B = 16 / 32 on real weights, contexts beyond 2,048 on real weights.

### 19.5 Long-context decode: no B >= 4 penalty; the streamed attention was DVE bound; B = 16 hung

Zero-weight `share` plans (`dec_plan(share=True)`: every layer uses layer 0's buffers, so a 32k cache fits next to 40 layers;
timing only), serve-style graphs (pmask + device append + clamp, bf16 GEMM inputs), 2 x 40 runs, p10:

| B | S | K | old schedule (p10 of each 40-run bench, ms) | `ord` | `ord,mp` | `ord,mp,ra` (default) | change (best of the repeats) | per 512-key chunk |
|---|---|---|---|---|---|---|---|---|
| 2 | 2,048 | 5 | 50.29 / 50.36 | 49.99 / 50.12 | 49.93 / 50.14 | 49.90 / 49.89 | -0.8 % | |
| 8 | 2,048 | 5 | 59.66 / 59.74 | 58.28 / 58.17 | | 58.08 / 57.59 | -3.5 % (real weights 59.66 -> 57.81: -3.1 %) | |
| 16 | 2,048 | 2 | 73.23 / 73.29 | | | 68.61 / 68.73 | -6.3 % | |
| 4 | 32,768 | 2 | 119.64 / 119.72 | 107.77 / 107.93 | 103.83 / 103.79 | 99.69 / 99.68 | -16.7 % | 6.8 -> 4.7 us (80 -> 115 GB/s of cache per row) |
| 16 | 16,384 | 1 | 197.08 / 197.87 | | | 158.59 / 159.64 | -19.5 % | 6.8 -> 4.9 us |

Single switches on the old order, B = 4 / S = 32768: `mp` alone 123.63 / 123.82 ms (**slower**; probably its 4 extra PE instructions sitting in
front of the PV matmuls the DVE waits for - not profiled), `ra` alone 115.15 / 115.29. First bench job (old schedule): B = 4 / S = 2048
53.5 ms, B = 2 / S = 16384 / K = 2 66.7-67.1 ms (7.0 us per chunk). Per-chunk figures: step difference to the S = 2048 step of
the same B, minus 0.09 ms per extra launch, over the extra chunks.

- **The "47 GB/s at B = 4" of docs/neuron-fp8kv.md section 11 was an arithmetic slip** (the 16k byte count over the 32k
  time): 110.4 ms at B = 4 / 32k is 371 us per row-layer for 34.6 MB = 93 GB/s, like B = 2 (99) and B = 16 with 3 slots (92).
  Every B from 2 to 16 already gets 3 chunk slots. The serve graph is slower per chunk than those numbers (6.8-7.0 us
  instead of 5.3-5.9) because the key mask adds one DMA and a 1.1 us DVE op per chunk.
- **Profile** (B = 4, S = 32768, K = 1): attention interval 1,974 us for 240 chunks with **DVE 1,309 us busy (66 %)**, PE
  595, ACT 149, DMA active 1,192: the KV stream is far from the DMA rate, the chain is the DVE. Per chunk the DVE did 5.2 us
  of work in a 6.7 us period (y = scores x sk 0.64, + mask 1.11, sv x head mask 0.67, min-reduce 0.65, min 0.19, sum-reduce
  of p 0.56, two l updates 0.38, o rescale 0.41, p^T x svm 0.32, o += 0.29) and idled ~1.5 us behind the PE (the PV matmuls
  wait for `pm`, which sat behind the next chunk's score ops in the DVE queue; the next `y` waits for scores queued behind
  those PV matmuls).
- **Schedule switches** (`Cfg.kvopt`, `LOOP_KV`; same operations on the same operands): `ord` = per chunk the PE runs
  scores(i+1), p^T(i), PV(i) and the DVE runs [l, rescale, pm](i), [y, mask, max](i+1), o += (i), so neither waits for the
  other; `mp` = the PE broadcasts the mask row into PSUM (f32 ones column x mask row, 4 instructions) and the DVE adds it
  from there (one SB operand instead of two); `ra` = the o rescale on the ACT (in place, `scale_ptr`, as the prefill does).
  **Bitwise check**: the 8 x 64 teacher-forced hidden states of the `ord,mp,ra` serve run have the same sha256 as the
  default graph's (a6a88ab7acfecdfe), the 90-step free-run tokens and head flips are identical, and the real-weight layer
  time at B = 8 goes 59.66 -> 57.81 ms (free-run device step 66.08 -> 63.96 ms).
  Profile of the same B = 4 / 32k layer with the switches: attention interval 1,974 -> 1,463 us, period 6.7 -> 4.8 us per
  chunk, DVE 1,065 us busy (73 %; 4.4 us of work per chunk, the mask add 1.11 -> 0.67 us): it is still DVE bound. The
  next step would be to take work off the DVE (sv x head mask 0.67 us and p^T x svm 0.32 us as ACT copies with
  `scale_ptr`, estimated -1 us per chunk); not built.
- **B = 16 with the device append never ran before**: all three B = 16 serve graphs of the first bench job hung (watchdog)
  although `stream_check` is clean. Bisect on 2-layer graphs: 64 register-addressed append DMAs issued back to back hang,
  with or without the clamp; B = 12 (48) runs; static appends run; with a Pool wait for the append queue after every 8 (or
  4) rows B = 16 runs. `Cfg.dapp_batch = 8` is the fix (graphs with B <= 8 are byte-identical); the checker does not model
  the limit, the cause inside the DMA queue is unknown.
- Row-group attention (8 rows x 16 heads on 128 partitions): not built. With the DVE as the bound it is the next lever
  (one set of DVE ops for 8 rows instead of 8 sets), but it needs 8 chunk slots in flight (49 KB of SB at 512 keys; B = 16
  has 7.6 KB free next to a 12 KB ring) and a different PV; estimated, not measured.

### 19.6 Decode attention-half chain / prefetch across the layer boundary: not built, and why

The ring already prefetches across the layer boundary inside a K-layer graph (the chunk plan is one list over all layers:
when the last down-proj chunk is consumed, the next layer's q/k/v chunks are issued). What idles the DMA in the attention
half is that the ring (16.4 MB of the 24.6 MB SB at B = 2) is full of o-proj and gate chunks while the attention chain
runs; a larger ring needs SB that B >= 8 does not have, and at B = 2 a fifth slot (+4.1 MB = 16 us of stream per layer,
estimated -1.3 %) needs a 17th DMA queue semaphore (all 16 of the Pool's set are in use: x, const, y, append, 4 ring, 6 KV
slot, 2 collective). With bf16 GEMM inputs the two quantise chains of that half are gone (section 18's -1.6 %) and
`LOOP_KV` shortens the per-chunk part (B = 2, S = 2048: 50.29 -> 49.90 ms). Nothing else in that half is independent of the
attention result.

### 19.7 Raw data

`docs/neuron-loop-data/prefill2/`: `prefill_levers_t0.txt` (lever runs), `prefill_t0_sweep.txt` (old / default / + ar16 at
four offsets), `profile_prefill_t0_*.txt` (before, g16, g16 + ar16, all switches, default; with the `--ar` / `--dmasz`
views), `serve_j1.txt` + `acc_serve_j1.json`, `serve_j2.txt` + `acc_serve_j2.json`, `serve_j3.txt` + `acc_serve_j3.json` (accuracy,
flips and prefill times of the eight serve runs), `decode_bench_j1.txt`, `decode_bench_j2.txt`, `profile_decode_b4_s32768.txt` and
`window_decode_b4_s32768.txt` (before the schedule switches: the per-chunk instruction timeline),
`profile_decode_b4_s32768_kv.txt` and `window_decode_b4_s32768_kv.txt` (after), `profile_decode_b2_s16384.txt`, `b16_hang_bisect.txt`, `soak_default.txt`.

## 20. Row-group decode attention (branch neff-rowgroup, off neff-prefill2) - MEASURED, one session 2026-12-21

`Cfg.attn = "rowgroup"` (`LOOP_ATTN`; default of the decode plans from B = 4 on since this section; `LOOP_ATTN=row` = the
per-row path of section 19, byte-identical streams). Up to 8 rows x 16 q heads share the 128 partitions per group-chunk, the K^T / V blocks of
a group-chunk are ONE DMA each. The hidden states are **bit for bit those of the per-row path** (sha256 of 8 x 64
teacher-forced steps `799264741bd8240b` on both, 16 x 64 at B = 16 `60b043b3e2c1dd96` on both; every row's own hash is the
same at B = 4 / 6 / 8 / 12 / 16 whatever its position). Timings: `tools/rowgroup_job.py bench` = `loop_bench.py` on zero-weight `share` plans (as 19.5), serve-style graphs
(pmask + device append + clamp, bf16 GEMM inputs), 2 x 40 runs, p10 / p50 / min of each bench; "real" = the layer chain of the
serve run with real weights. The box was shared with two other agents' CPU jobs (load 14): p50 is noisy, p10 / min are not.

### 20.1 Result

| B | S | K | per-row path (section 19) p10 of the two benches / p50 / min, ms | row-group p10 / p50 / min, ms | change (p10) | real weights, layer chain (min / mean of 35 runs, ms) |
|---|---|---|---|---|---|---|
| 2 | 2,048 | 5 | 49.98, 49.82 / 49.88 / 49.74 | 50.79, 50.38 (50.08-50.11 in a third bench) / 50.18 / 50.00 | **+0.4 .. +1.6 % (slower)**: B < 4 keeps the per-row graph | |
| 4 | 2,048 | 5 | 52.38, 52.40 / 52.44 / 52.34 | 51.44, 51.43 / 51.70 / 51.31 | **-1.8 %** | row-group 51.27 / 51.42 |
| 8 | 2,048 | 5 | 57.41, 57.59 / 57.47 / 57.39 | 54.84, 54.82 / 54.89 / 54.79 | **-4.5 / -4.8 %** | 57.70 / 58.54 -> 54.77 / 54.87 (section 19: 57.81) |
| 16 | 2,048 | 2 | 70.54, 70.68 / 70.75 / 70.49 | 63.08, 62.86 / 63.22 / 62.79 | **-10.6 / -11.1 %** (ring 12 KB instead of 8 KB: 1.7 ms of it; row-group with an 8 KB ring 64.79) | K = 5: 69.14 / 69.39 -> 61.61 / 63.33 |
| 16 | 2,048 | 5 | (K = 2 above) | 62.06, 61.60 / 61.92 / 61.57 | | |
| 32 | 2,048 | 2 | does not build (SB overflow, also with `LOOP_ALIAS=1`) | 79.90, 80.03 / 80.07 / 79.84 (`LOOP_ALIAS=1`) | new shape: 400 row-steps / s (two per-row B = 16 steps: 227) | |
| 4 | 32,768 | 2 | 99.36, 99.70 / 99.94 / 99.30 | 78.10, 77.85 / 77.99 / 77.82 | **-21.4 / -21.9 %** | |
| 16 | 16,384 | 1 | 160.01, 160.08 / 160.25 / 159.99 | 115.78, 115.66 / 115.92 / 115.55 | **-27.7 %** | |
| 8 | 32,768 | 1 | 153.35 | 112.03 | -26.9 % (16-run benches of 20.4) | |

Other real-weight layer chains of the row-group build (min / mean): B = 6 52.97 / 53.24, B = 12 58.59 / 60.50. Teacher-forced
device step at B = 8: 56.55 ms (section 19: 59.46); long single stream of the soak: step p50 59.45 ms (62.11).
Section 19's own table had 49.9 / 57.8 / 68.6 / 99.7 / 158.6 for the per-row path: the same within the session-to-session
spread except B = 16 (68.6 then, 70.5-70.7 in three benches of this session).

- The gain is the chunk part of the attention half: per row-chunk (512 keys) about 5.0 us -> 2.9 us at long context (8 rows
  x 32,768: 153.35 -> 112.03 ms), i.e. the KV stream now runs at 205-214 GB/s (13.4 parallel DMA streams; the weight ring does
  250 GB/s at 14.9) where the per-row path ran at 125 GB/s. At S = 2,048 the chunk part of a B = 8 layer drops from about
  154 us (32 chunks x 4.8 us, section 19) to 101 us (profile, 18.4 MB of cache per layer).
- B = 2 does not gain (cause not profiled; a group of 2 rows batches little, and the row-group graph has fixed steps per
  layer: 3 units + 2 x 3 small DMAs issued before the first scores, the PE row broadcasts, the final o / l chain). Hence
  the default by batch size.
- B = 32 at S = 2,048 did not fit the SB in the per-row layout at all (it ran only at S = 128, section 8 of
  docs/neuron-fp8kv.md); the row-group layout sizes the fp8 quantise scratch by the GEMM input sites that still quantise
  (none with bf16 inputs: 42 KB at B = 32), so it builds (`LOOP_ALIAS=1`).
- What it does NOT fix: the append phase in front of the chunks (20.5), which is the same in both paths and is now the
  largest part of the attention half at B >= 8.

### 20.2 Design as built (`batch_stream.attn8_rg`)

Section 19.5 left the streamed attention DVE bound: every 512-key chunk of every row ran its own chain (about 10 DVE ops,
16 active partitions of 128). Now a GROUP of up to 8 rows is processed together, **partition = bl x 16 + h** (bl = row inside
the group, h = q head; 8 x 16 = 128). Unit of work = group-chunk (gc): the same 512-key block index of every row of the
group; B > 8 = several groups one after the other (12 = 8 + 4), a partial group uses the first 16 nb partitions.

What is shared between rows: **nothing of the cache** - every row has its own K^T / V / SK / SV blocks and key mask, the
stream is the same bytes as before (about 590 KB per row-chunk). The win is instruction batching (one DVE / ACT op for 8
rows) and, as it turned out, the shape of the DMAs (20.4). The HBM cache format is unchanged (prefill, device append, cache
copy untouched).

| step (per group-chunk) | engine | operands / layout | instructions for 8 rows | per-row path, 8 rows |
|---|---|---|---|---|
| scores | PE | rows DESCENDING; row bl: 4 x (LW bf16 = the 16 (bl + 1) elements ending at `qm[b][j]`; MM fp8 K^T_(b,j) [128 d, 512]) -> ONE PSUM tile [128 (bl,h), 512 keys] | 32 LW + 32 MM | 32 + 32 (+ 16 mask) |
| y = scores x (-sk), + key mask, min, running min | DVE | [128, 512] in the SK buffer | 4 | 32 |
| alpha = exp(m_old - m), p = exp(m - y) -> bf16; alpha tile | ACT | [128, 512]; ones x alpha (scale_ptr) -> [128, 128] | 3 | 16 |
| l = l x alpha + sum(p) | DVE | one f32 per partition | 3 | 24 |
| p^T per key tile | PE | LW bf16 p [128 (bl,h), 128 keys], MM bf16 identity [128, 128] -> PSUM [128 keys, 4 x 128 (bl,h)] | 4 + 4 | 32 + 32 |
| pm = p^T x sv | DVE | per key tile: PSUM p^T[kt] x sv [128 keys][bl][kt][j] (0-step pattern over the 4 heads of a kv head) -> bf16 | 4 | 16 |
| PV | PE | **V stationary**: per (bl, j, kt): LW fp8 V [128 keys, 128 d], MM bf16 pm[kt][:, 4 heads of (bl, j)] -> PSUM o^T [128 d, 4 columns], accumulated over the key tiles | 128 + 128 (4-column matmuls) | 128 + 128 |
| o^T x alpha, o^T += PV | PE + DVE | alpha is per COLUMN of o^T: f32 transpose of the alpha tile = the alpha row on every partition (PSUM); two DVE ops | 4 + 3 | 8 (ACT) + 8 |
| last chunk: o / l into the o tiles | DVE + ACT + PE | 1 / l, row broadcast as for alpha, one DVE multiply, then per row an ACT strided copy into the o tiles (column h x M + b, bf16) | 2 + 1 + 4 + 8 | 8 x 7 |

- **Scores without masks (the triangular trick).** The PE writes one PSUM partition per stationary column from partition 0,
  so a row's 16 heads cannot be addressed alone. Rows are scored in DESCENDING order; row bl's matmuls use 16 (bl + 1) active
  columns whose last 16 are `qm[b][j]` (row b's q masked to kv head j, the per-row operand) and whose first 16 bl are whatever
  precedes it in the `qm` region (other rows' q). They put garbage into the partitions of rows < bl, which those rows' own
  accumulate-START matmul overwrites afterwards; partitions of rows > bl are not touched. No extra q tiles, no zero
  contributions across rows, and a NaN cache in one row cannot reach another row (probed).
- **PV with V stationary.** The per-row form (probabilities stationary, masked per kv head) would need a masked [128 keys,
  128] tile per (key tile, row, kv head). With V as the stationary operand the moving operand is the 4 probability columns
  of (bl, j) and the result is o^T (d on partitions = the layout of the o tiles). The price: alpha and 1 / l are per column
  of o^T, hence the row broadcast through the PE (ACT ones x scale_ptr, f32 transpose through the identity).
- **Pipeline** (PE order): scores(0); then per gc i: p^T(i) + alpha row(i), scores(i + 1), PV(i). The chain y -> exp of gc
  i + 1 runs on DVE / ACT while the PE does PV(i); pm(i) while it does scores(i + 1). Online-softmax state (m, l per
  partition, o^T per column) per group in two parities; small operands in two parities.
- **KV stream**: the K^T (or V) blocks of all rows of a gc are ONE DMA with the **partition as the outer loop** (per
  partition the 8 rows' 2 KB blocks; `Cfg.rg_dma = "p1"`) into one of 3 group slots of 16 KB. Two slots alias the `x` and
  `yo` staging rows (20 KB each, used only by the first and the last instruction of a graph), the third is new. Consumption order K(0), K(1), V(0), K(2), V(1), ...; the load of unit
  u + 3 is issued when unit u is consumed. SK / SV / mask of a gc: 3 DMAs (SK and mask broadcast over the head partitions
  by a zero source stride, rows merged into one DMA dimension) into two parity buffers on the semaphore of the `x` input
  (idle after the first instruction): no new DMA semaphore.
- **Per-row positions, masks, padding**: unchanged semantics. Row b's mask lands on row b's 16 partitions, the device append
  is the per-row code of section 8. A group of nb < 8 rows uses nb x 16 partitions; no instruction addresses a row >= M.
- **SB / PSUM** (per partition): group slot 16 KB + SK 2 x 2 KB + SV 2 x 512 B = 21 KB at the top (per-row path: 3 x 6.2
  KB = 18.6 KB), bf16
  identity 256 B; in the row-buffer alias p 2 x 1 KB, pm 2 x 1 KB, mask 2 x 2 KB, o^T 2 x 512 B + 512 B, broadcast tiles
  3 x 512 B, `qm` 128 B x M. PSUM: banks 2 / 3 scores (full), 4 / 5 p^T (full), 6 / 7 o^T chunk result + alpha row + 1 / l
  row; banks 0 / 1 stay with rope / rms. Free SB at B = 8 / 16: 8.7 KB next to a 16 KB x 4 ring / 1.4 KB next to 12 KB x 4
  (per-row: 4.2 KB next to 16 KB x 4 / 7.4 KB next to 8 KB x 4).
- **Arithmetic**: the same products and sums in the same order as the per-row path (scores accumulated over the kv heads,
  exp, bf16 p, sv multiply, PV accumulated over the key tiles, rescale, 1 / l, f32 result cast to bf16 by the ACT).

### 20.3 Device probes and hardware facts (`tools/rowgroup_probe.py`, profiles)

| probe / fact | result |
|---|---|
| triangular group scores (descending rows, 16 (bl + 1) active columns, start flag on each row's first matmul) | every row BITWISE equal to the per-row scores |
| NaN codes in one row's K^T (probe A) / V (probe B) | that row NaN as in the reference, all other rows bitwise clean |
| V-stationary PV: LW **fp8** stationary [128, 128], MM **bf16** moving [128 keys, 4], PSUM column offset, 4 key tiles accumulated | BITWISE equal to bf16 stationary x fp8 moving (vs numpy 8e-8) |
| row broadcast (ACT ones x scale_ptr, f32 transpose through the identity) | bitwise; bf16 [128, 128] transpose exact |
| **accumulation groups interleaved in ONE PSUM bank** (one LW, 4 matmuls into 4 regions of a bank, each region accumulating over later LWs) | WRONG: every region but the last-started one loses its first matmul (a START in a bank drops what the unfinished groups of that bank had). One bank per region (as the weight projections do): bitwise equal. Sequential groups in one bank (the triangular scores) are fine |
| **a DMA instruction costs 0.6-0.8 us of Pool time** whatever its size (128 or 1,024 elements; a register-addressed append: 1.0 us = register load 0.24 + clamp + issue) | the per-row path issues 5 DMAs per row-chunk (about 3.9 us of Pool time per 4.8 us period), the row-group path 5 per 8 row-chunks |
| **DMA loop order**: 8 rows x 128 partitions x 2 KB as one DMA, partition = OUTER loop / row = outer loop | 257 ns per 4 KB packet at 13.4 parallel streams = 214 GB/s / 398 ns at 11.7 = 120 GB/s (8 x 32k step 112.0 vs 149.9 ms). The 16 parts of a DMA must cover different partitions (as the weight ring's do) |
| two such DMAs on two queues (partitions 0-63 / 64-127) instead of one | no gain (111.6 vs 112.0 ms; S = 2,048: 55.3 vs 54.9) |
| per-row 2 KB DMAs on 6 queues, row-group compute (first build) | 178 GB/s at 11.5 streams, but its small operands sat on one queue issued one gc ahead: 12 us PE stall per gc; slower than the per-row path except at 8 full rows |
| K^T column append = 512 ONE-BYTE descriptors per row | about 17 ns each, serial over ALL queues: 8 rows = 70 us whatever the order or the number of queues (K first, K on 6 queues: same completion time). 16 rows' K appends outstanding at once = watchdog (8,192 descriptors; 12 rows = 6,144 ran in section 19.5): the B = 16 hang is a descriptor backlog, `dapp_batch = 8` stays |

### 20.4 What was tried on the way (same session)

| build | B = 8, S = 2,048 (zero weights, p10 ms) | 8 rows x 32,768, K = 1 | B = 4, S = 32,768, K = 2 |
|---|---|---|---|
| per-row path (default of section 19) | 57.9 | 153.35 | 99.7 |
| row-group compute, per-row K / V DMAs on 6 queues, scores two gc ahead interleaved with PV per row | 59.9 (min; throttled bench) | 127.9 | 105.6 |
| + group slots, K / V as two DMAs per gc with the ROW as outer loop | 59.3 | (attention interval 3,003 us vs 2,096) | 182.3 |
| + one DMA per gc, PARTITION outer (`p1`, the default) | **54.9** | **112.0** | **77.95** |
| two partition-half DMAs (`p2`) | 55.3 | 111.6 | |
| one DMA, row outer (`r1`) | | 149.9 | |
| K-first append order on 6 queues (removed again) | 55.1-55.3 (no gain); B = 16 / 32 hang | | |

### 20.5 Where the attention half goes now (profile, B = 8, S = 2,048, K = 5, layer 0; us after graph start)

| phase | row-group | per-row (section 19) |
|---|---|---|
| residual, rms1, q/k/v projection, rope, k/v quantise | 0-110 | same |
| **append**: 32 register-addressed DMAs issued (1.0 us each, 34 us), then the wait for the 8 K^T columns (512 one-byte descriptors each) | 110-182 (**72 us**, nothing else runs: "idle" 61-72 us per layer in the profile) | same |
| first loads: 3 units (6.3 MB) + 2 x small operands in flight together | 182-214 | 3 chunk slots, 6 us |
| 4 group-chunks: PE bursts 6.6 us (scores) / 7.1 us (PV), DMA bound in between | 214-282 | 32 chunks x 4.8 us |
| o / l, scatter, then o-proj | 282-284 | |

Long context (8 x 32,768, K = 1): attention interval 1,742 us for 64 group-chunks: one gc every 22.9 us (2.87 us per
row-chunk, 4.7 MB = 205 GB/s), PE active 14 us of it (scores 7.2, PV 7.0), DVE 5.5, DMA active 92 %. The KV stream is the
bound; the PE and the DVE have slack.

### 20.6 Correctness

- **Bitwise vs the per-row path** (serve plan, real weights, B = 8, S = 2,048, K = 5, 8 x 64 teacher-forced steps): hidden
  states sha256 `799264741bd8240b` for `row`, `rowgroup` (`p1`) and the two experimental append orders = section 19's default
  build. Logits vs the f32 reference over the same fp8 weights: rel-L2 0.0341, KL 0.0016, top-1 98.8 % (unchanged by
  construction). Device head flips vs the host f32 head 10 / 720 in the 90-step free run (as before), duplicate rows
  identical.
- **Row independence** (`loop_acc.py` ROWSHA: sha256 of each row's 64 hidden states, keyed by (prompt, forced continuation)):

| B | groups | rows whose hash equals the B = 8 per-row-path hash of the same (prompt, continuation) | all-rows sha256 |
|---|---|---|---|
| 8 | 8 | 8 / 8 (row-group == per-row path row by row) | `799264741bd8240b` both |
| 4 | 4 | 4 / 4 (rows in another order) | |
| 6 | 6 | 6 / 6 (another order) | |
| 12 | 8 + 4 | 12 / 12 (another order; rows 8-11 repeat rows 0-3 in the second group) | |
| 16 | 8 + 8 | 16 / 16 | `60b043b3e2c1dd96` for row-group AND per-row path |
| 3, 5, 7, 9 .. 15, 32 | | all rows equal, both paths (20.11, fixed 2026-12-22) | |

  So a row's hidden states do not depend on the batch size, on its position in the group, on the group it is in or on the
  other rows. Logits vs the f32 reference over all rows of the B = 12 / 16 runs: rel-L2 0.0343 / 0.0341, top-1 98.7 / 98.8 %.
- **Odd batch sizes** were wrong before this branch (never run: B was 2 / 4 / 8 / 16 / 32) and are FIXED, see 20.11: ROOT CAUSE
  = the PE transposes of `to_tiles` (fp32, mode 2) wrote odd-count tiles at a stride of 4 M bytes. Found: rows 0, 2 right, 1, 3 (and
  the last row) wrong at B = 5 / 7 on both attention paths, per-row path NaN at B = 5 with bf16 GEMM inputs.

- **Soak** (`rowgroup_job.py soak`, B = 8, S = 2,048, one process, clamp, watchdog, `SOAK_DEV_HASH=1`):

  23 requests / 8,036 tokens / 2,067 decode steps in 146 s, no error, no watchdog event; step p50 63.20 ms (device part
  59.00; p90 76.6: the box CPU was shared with two other agents' jobs, section 19's soak had 62.21 / 59.15 on a quiet box);
  per-1000-step windows p50 62.81 / 63.67; canary (3 instances, row 0): tokens and per-step hidden-state hashes equal; 3
  requests replayed alone in other rows (rows 1 -> 4, 2 -> 5, 3 -> 6; 730 / 841 / 144 tokens) and together in shuffled rows:
  3 / 3 and 3 / 3 equal; long single stream 1,849 tokens to position 2047: step p50 59.45 ms (62.11), max 62.21; daemon RSS
  1,353 MB flat (8 samples), device memory counters constant. Shorter than section 19's soak (33k tokens) and with fewer
  canary instances; the ROWSHA runs above cover the other rows.

### 20.7 Guards

- `tools/guards.py` green. Golden hashes 26 -> 29 configs (the 26 old ones unchanged: the per-row path is byte-identical;
  new: row-group B = 2 / 8 at S = 2,048 K = 5 and B = 12 at S = 1,024 K = 2). Happens-before check on 10 more row-group shapes:
  partial groups (B = 2, 4, 9), two and four groups (16; 32 with the alias layout), S = 8,192 / 16,384, one chunk, no mask +
  static append, fp8 GEMM inputs, K = 5 at B = 16.
- The checker flagged two things on the way: the two-DMA `p2` load (two DMAs writing the same SB offsets on different
  partitions: the model has no partition dimension, so `p2` stays an experiment switch) and a real missing Pool wait in
  the (removed) K-first append order at B = 20.
- Mutation (drop one cross-engine wait): default sample of `guards.py` 76 / 76 on the two row-group configs; ALL waits of
  three row-group graphs (B = 2 / 8 at S = 2,048, B = 12 at S = 1,024, K = 1): 1,286 non-redundant of 1,734, **1,285
  detected**; the one miss is the Pool wait of `dapp_batch` at B = 12 (the hang guard of 19.5, outside the model).
- `tools/ve_raw_check.py` (legacy DVE read-after-write scan) sizes every DVE destination as f32: the bf16 pm tiles then seem
  to reach 256 B further; the layout puts an ACT-written tile behind them.

### 20.8 Defaults and switches

- `tools/loop_tp.py`: `attn_default(B)` = `"rowgroup"` for B >= 4 (`LOOP_ATTN_MIN_B`), `"row"` below; `LOOP_ATTN=row` /
  `rowgroup` forces one (`LOOP_KV` applies to the per-row graph only). NEFF names: `ldd8k5s2048rggdhoq` (per-row:
  `...vmorgdhoq`). `LOOP_RING=KB` forces the weight ring slot size (experiments). `LOOP_RG_DMA` = `p1` (default) / `p2` / `r1` / `r2` / `pr` (experiments
  of 20.4). `batch_stream.Cfg.attn` itself defaults to `"row"` (the non-serving tools and the golden configs of the old path).
- The row-group layout drops the fp8 quantise scratch of GEMM input sites that are bf16 (`absn`, `a8`, ...): B = 16 gets a
  12 KB x 4 ring (per-row: 8 KB x 4), B = 24 / 32 build at S = 2,048 with `LOOP_ALIAS=1`.

### 20.9 Not done, next levers (ESTIMATED unless marked)

- **The append phase** is now the largest single piece of the attention half at B >= 8: 72 us per layer at B = 8 = 2.9 ms
  per step (MEASURED), twice that at B = 16 (two `dapp_batch` batches), about 290 us per layer at B = 32. It is bound by the
  512 one-byte descriptors of a K^T column (the K^T layout [d][kv head][key] puts the 4 heads' bytes 512 B apart) and by
  1 us of Pool per register DMA. Levers: a K^T layout with the kv head innermost (one 4-byte descriptor per d: 4x fewer;
  changes the cache format: prefill, cache copy, host offsets), or attention over the old cache plus the new token's own
  key / value from the SB with the append overlapped with the MLP half (not bitwise equal to today's summation order).
- KV stream bytes: the key mask and SK are broadcast by the DMA (16 x / 4 x); broadcast through the PE instead (as `mp` did)
  would take 9 % off the stream (444 KB of 4.7 MB per group-chunk), 0.25 us per row-chunk.
- B < 8 groups: per gc the chain is DVE bound (about 5.7 us of DVE per gc whatever nb); B = 2 is not faster than the
  per-row path.
- Not measured: contexts beyond 2,048 with real weights (the long-context numbers are zero-weight timing plans, as in 19.5),
  10^5-step soak, B = 16 / 32 soak.

### 20.10 Raw data

`docs/neuron-loop-data/rowgroup/`: `probe_a.txt`, `probe_b.txt`, `bench_final.txt` (the table of 20.1), `bench_variants.txt`
(20.4, ring sizes), `acc.txt` (hashes, accuracy, ROWSHA of every serve run), `odd_b.txt` (the bug), `odd_b_fixed.txt` (20.11), `soak.txt`, `profile_b8_s2048_rowgroup.txt` + `window_b8_s2048_rowgroup.txt`,
`profile_b8_s32768_rowgroup.txt` + `window_b8_s32768_rowgroup.txt`, `window_b8_s2048_kfirst.txt` (the K-first append
experiment).

### 20.11 Odd batch sizes: root cause and fix (branch neff-oddb off neff-rowgroup, 2026-12-22) - MEASURED

**Root cause.** The PE transposes of `to_tiles` (row layout [M, 128 nt] -> [128, nt M] tiles: the x input, every projection output
that goes back to tile layout, i.e. q/k/v, o-proj, gate / up, down) are fp32 mode-2 matmuls with the identity as the moving
operand, writing M columns per tile into PSUM at a stride of 4 M bytes. With odd M the device loses columns of these writes. Found
by the stage check of `batch_tp.py WORK 5 1 1 --kv8 --dbg` (first wrong stage: `xT`, the x input transposed, rank 0 and 1
alike; rows 0, 2 exact, 1, 3, 4 off by 0.7 .. 1.2 rel-L2) and by comparing the dumped `xT` tile by tile with the B = 6 run of
the same prompts (bitwise equal count out of 20 tiles per column, B = 5):

| column (= row) | even tiles (byte offset 20 t = 0 mod 8) | odd tiles (4 mod 8) |
|---|---|---|
| 0 | 20 / 20 | 20 / 20 |
| 1 | 20 / 20 | **0 / 20** |
| 2 | 20 / 20 | 20 / 20 |
| 3 | 20 / 20 | **0 / 20** (reads back zero) |
| 4 (last, unpaired) | **0 / 20** | **0 / 20** (zero) |

So the bad rows (1, 3 and the last) came from the writes of a tile that do not start, or do not end, on an 8-byte PSUM word
(columns 1, 3 of odd tiles and the odd tail of every tile); everything downstream of `xT` was wrong for those rows (the attention, the append and the head
were only fed wrong data), and B = 4 / 6 / 8 / 16 never has odd tiles or an odd tail. Same-M evidence that this is specific to the transposes: the rope matmuls (fp32 mode 3, [128, M] tiles
at the same 4 M stride, odd tiles included), the rms ones-matmul ([128, M] at a bank start) and the quantise broadcast all write
odd-count PSUM tiles correctly (their stage checks `rq`, `xn`, `hn` are exact at B = 5), as do the probe-C Pool / ACT
element counts of 20.6 (not the cause). Also not the cause: the attention paths (both are right once their inputs are), the
append, the head, the row-group groups (NP = 16 nb is always even), the masks / positions.

**Fix** (`batch_stream.build.to_tiles`): the transposes write `Mp = M + (M & 1)` columns at a stride of 4 Mp bytes (the identity
supplies the extra zero column), and the ACT copy out of PSUM compacts [nt, Mp] -> [nt, M] with a 2-D access pattern (source steps
(1, Mp), counts (M, nt); destination steps (1, M)). Even M: Mp = M, the instruction bytes are the old ones (the 29 golden stream
hashes of 20.7 did not change). Cost: none measurable (one extra PE column per tile, one 2-D ACT pattern); a B = 5 layer takes
1.54 ms (2.13 before the fix: the broken graph was also slower; B = 4 / 6 take 1.36 ms, one-layer fp8-input plans, `neuron-batch-decode.md` section 2).

**Evidence** (`rowgroup_job.py acc --B n`, serve plan = prefill + decode + device head, real weights, S = 2,048, K = 5, 64
teacher-forced steps per row; `loop_acc.py` ROWSHA: sha256 of each row's 64 hidden states vs the B = 8 per-row-path hash of the
same (prompt, continuation); rows of one run are always in a different order than at B = 8, the `perm` runs rotate / reverse
them again; raw: `odd_b_fixed.txt`):

| B | attention | row order | rows equal to the B = 8 reference |
|---|---|---|---|
| 2 | per-row (default) | default | 2 / 2 |
| 3 | row-group and per-row | default | 3 / 3, 3 / 3 |
| 4, 6, 8, 10, 12, 14, 16 | default (row-group; B = 8 sha `799264741bd8240b` as before the fix) | default | 4 / 4, 6 / 6, 8 / 8, 10 / 10, 12 / 12, 14 / 14, 16 / 16 |
| 5 | row-group and per-row | default; rotated + reversed (perm 2) | 5 / 5 and 5 / 5 in both orders |
| 7 | row-group and per-row | default; perm 3 | 7 / 7 and 7 / 7 in both orders |
| 9, 11, 13 | row-group and per-row | default | all rows, both paths |
| 15 | row-group and per-row | default; perm 4 (row-group) | 15 / 15 in each |
| 6 | default | perm 2 | 6 / 6 |
| 32 | row-group, `LOOP_ALIAS=1` | default | 32 / 32 |

For the two paths the all-rows hidden-state sha256 is identical at every odd B (e.g. B = 7 `5c27a54bf5fd87a3`, B = 5
`e0ff62c02f7d74d9`). Logits vs the f32 reference over the same fp8 weights: rel-L2 0.0327 (B = 5, 7), top-1 98.1 / 98.7 %, as the
even B. Teacher-forced step (decode + head + host, ms): B = 3 54.1, 5 56.0, 7 58.4, 9 61.1, 11 63.3, 13 65.2, 15 67.6 (row-group;
per-row 54.3, 57.4, 60.7, 63.8, 67.0, 70.4, 74.6) vs B = 2 52.7, 4 54.8, 6 57.3, 8 59.6, 10 62.5, 12 64.3, 14 66.3, 16 68.7: an odd B
costs what its neighbours cost. The fp8-GEMM-input graph (`batch_tp.py WORK 5 1 1 --kv8`, f32 PSUM transposes at every site) was
re-run at B = 5 as well: rows bitwise equal to the B = 2 / 6 / 16 runs (before: rows 0, 2 only).

**B = 1** is still not a batched graph (`batch_stream` asserts 2 <= M; section 1 of neuron-batch-decode.md): `loop_tp.dec_plan` now
refuses it with a message ("serve one stream as B = 2 with an idle row"); an idle row is free. M = 1 was not tried.

**Safety**: `batch_stream.emit` calls `check_psum_transposes`: it scans the PE stream of every graph it writes and raises if a
mode-2 transpose has an odd element count or a PSUM address that is not 8-byte aligned (so a future emitter edit cannot bring the bug
back silently); `guards.py` runs the same check over 16 odd-M builds (B = 3, 5, 7, 9, 15, 31; per-row fp8 inputs, per-row bf16, row-group;
14,362 transposes; it fails on the pre-fix emitter, checked), 5 odd-M golden stream configs were added (29 -> 34, the 29 old ones
unchanged) and 4 odd-M shapes (B = 3, 7, 15, 31) to the happens-before check. The loop_tp odd-B warning is gone.

## 21. Device head: where the token flips come from, and a candidate head that removes them (branch neff-head, off neff-prefill2) - MEASURED, one session 2026-12-21

Starting point (sections 14.1, 19.3): the device head (final rms norm -> fp8 quantise -> fp8 lm_head shard -> argmax) picks
another token than the host f32 head on the SAME hidden state in 1-2 % of the greedy decisions, at host top-2 gaps up to
~0.25 logits; "it is the fp8 lm_head rows, the input does not matter" (section 18). Result of this section:

| | before | now (default) | where |
|---|---|---|---|
| greedy decisions that differ from the host f32 head, same hidden state, 24 prompts, 3,072 decisions (teacher-forced C + free run D) | 33 (1.07 %), flipped gaps up to 0.26 | **0** | 21.4 |
| the same on long free runs (24 prompts, 10,368 decisions) and on 24 truncated prompts (1,536) | (the host changed the device's own argmax 45 and 17 times) | **0 and 0** | 21.4 |
| head graph, device time (B = 8) | 1.43 ms | 1.47 ms | 21.4 |
| decode step end to end, B = 8, S = 2048, 394 timed steps (p50 / mean / p99) | 62.10 / 62.32 / 64.15 ms | 62.41 / 62.59 / 67.26 ms (**+0.3 ms = +0.4 %**) | 21.4 |

The fix is not a more precise device head but a two-stage one: the fp8 head only has to put the right token among a handful
of candidates (in 3,072 replayed decisions the true token was never further than 0.18 logits from the device's maximum), and the host
decides among those few with exact f32 logits of the bf16 rows. Switch: `LOOP_HEAD=fp8` = the old head (streams byte-identical).

### 21.1 Decomposition of the flips (`tools/loop_headana.py`, box CPU; `tools/loop_head.py replay`, device)

Data: the 24 prompts of section 14 (200 .. 1,950 tokens, 9 languages + 12 code / text types), B = 8 serve plan of the branch
tip (three batches), per prompt 64 teacher-forced steps on the natural continuation (C) and 64 free-run steps (D): 3,072
decisions, the device's last-layer hidden state logged behind every one. Reference decision = the host f32 head on that hidden
state (f64 rms norm -> f32 -> bf16 lm_head as f32 -> argmax). Every row changes ONE thing against that reference on the same
3,072 hidden states. "top-2 diff error" = error of (logit of the reference's top-1 - logit of its top-2), the quantity a flip
needs to exceed the gap; "margin" = the head's own maximum minus its logit of the reference token (0 unless it flips).

| what is changed | flips of 3,072 | largest flipped gap | logits rel-L2 mean / p95 | top-2 diff error rms / max | margin max |
|---|---|---|---|---|---|
| (b) fp8 lm_head rows (E4M3, scale per vocab row = max / 224), exact f32 input | 33 (1.07 %) | 0.241 | 0.0267 / 0.041 | 0.081 / 0.39 | 0.158 |
| (c) fp8 head input (per row, scale = max / 232), bf16 lm_head | 26 (0.85 %) | 0.185 | 0.0270 / 0.055 | 0.067 / 0.48 | 0.233 |
| the same fp8 input with the scale max / 224 (largest element exact), bf16 lm_head | 24 (0.78 %) | 0.167 | 0.0231 / 0.046 | 0.061 / 0.57 | 0.175 |
| bf16 head input, bf16 lm_head | 1 (0.03 %) | 0.001 | 0.0016 / 0.003 | 0.004 / 0.021 | 0.004 |
| (b) + (c): emulation of the old head's design | 33 (1.07 %) | 0.260 | 0.0384 / 0.067 | 0.106 / 0.55 | 0.300 |
| (b) + bf16 input: emulation of the `lm` head | 33 (1.07 %) | 0.241 | 0.0267 / 0.041 | 0.081 / 0.39 | 0.164 |
| fp8 rows with the row scale picked from 8 candidates (max / 224 x 2^(j/8)) for the least row error | 37 (1.20 %) | 0.211 | 0.0256 / 0.039 | 0.080 / 0.38 | 0.182 |
| **the old device head, measured** (serve run and head-only replay of the logged states: the same 33) | **33 (1.07 %)** | 0.260 | 0.0385 / 0.066 | | 0.266 |
| the `lm` device head (fp8 rows, bf16 input), measured | 30 (0.98 %) | 0.241 | 0.0268 / 0.041 | | 0.180 |
| a bf16 lm_head shard on the device (`LOOP_HEAD=w16`), measured | 2 (0.07 %) | 0.015 | 0.0022 / 0.004 | | 0.008 |

Old device head by host top-2 gap (flips of decisions): < 0.01 4 of 12, 0.01-0.03 9 of 21, 0.03-0.05 5 of 17, 0.05-0.1 11 of 56,
0.1-0.2 2 of 121, 0.2-0.3 2 of 98, >= 0.3 0 of 2,747 (per run: C 6 / 10 / 3, D 4 / 7 / 3 of 512).

- **(d) Accumulation order, the device's rms and the argmax rule contribute nothing.** The device's token differs from the
  f32 emulation of its design (fp8 rows x fp8 input) in 4 of 3,072 decisions (31 of the 33 flips are the same decisions); its
  logits equal the emulation's to 4e-7 (median rel-L2). The per-group max / index / second-max outputs of the device equal the same
  quantities computed from the device's own full logits in all 3,072 x 44 groups (`replay`, 0 mismatches).
- **(b) The fp8 lm_head rows alone give the whole flip rate** (33). Each row is off by 2.64 % of its norm (E4M3 has a 3-bit
  mantissa; mean over the 131,072 rows, the worst row 2.86 %), which is 0.08 logits rms on the difference of the two best
  logits. A finer or better row scale does not exist for this format: the best of 8 scales per row improves the row error by
  0.0 % (fp8 is a floating-point code, the scale only moves the range) and the flips stay (37). More scales per row (per
  128 input columns) cannot be applied on the device: the PE accumulates over the contraction dimension.
- **(c) The fp8 head input alone is nearly as bad** (26 flips, 0.067 logits rms) - section 18's "the head's error is its
  rows, not the activation" came from flip counts of 2-5, which cannot separate the two: with both errors (0.106 rms) there are
  33 flips, with the rows alone 33, on the device 33 -> 30. The two errors add in quadrature and the flip count follows the
  larger one within its noise (+-6), so removing the input error alone buys nothing visible; it does cut the margin the true
  token can fall behind by a third (0.27 -> 0.18 on the device), which is what the second stage pays for.
- **A quantiser detail found on the way**: the scale max / 232 puts the row's LARGEST element exactly on the rounding tie
  between the codes 224 and 240, so that element is always off by -3.4 % or +3.4 % (device check: in 35 of 320 rows the
  device rounds it to 240 where round-to-nearest-even gives 224, depending on the last bit of x * (1 / s); those rows are the
  ~1/8 of rows whose device logits differ from the emulation by 3-9 %). In the final normed state that one element carries
  40 % of the logits norm on average (median 33 %). It is a smaller part of the flips than that suggests, because a common
  component shifts both rival logits: with max / 224 (the element exact) the input-only error goes 0.0270 -> 0.0231 rel-L2,
  0.067 -> 0.061 logits rms and 26 -> 24 flips (31 instead of 33 together with the fp8 rows). Not changed: every fp8-input
  GEMM site shares `ACT_DIV`, none of them is in a default path any more (sections 18, 19), and the new head takes the bf16
  input.
- **(a) Upstream (not the head's fault): the hidden state the head is handed.** Host f32 head on the device's hidden state
  against the same host head on the f32 reference hidden state of the same step (`loop_ref.py save_h`: f32 forward over the
  SAME fp8 weights, teacher-forced; what the kernels add). The reference costs 0.25-0.5 s of box wall time per prompt token (the 24
  full prompts = 24,400 tokens = hours on the shared box), so the 24 prompts were cut to their first 256 tokens (3 short
  ones whole) with the next 63 tokens of the text as the continuation: 1,536 teacher-forced decisions, 3,684 s of reference.
  **13 of 1,536 argmax differences (0.85 %)**, logits rel-L2 mean 0.0321 / p50 0.0239 / p95 0.075 / max 0.73 (normed hidden
  state 0.033), reference top-2 gaps of the 13: 0.002 .. 0.37 (4 above 0.1). On the same 1,536 hidden states the head
  variants give: fp8 rows alone 17 flips (1.11 %, rel-L2 0.0269), fp8 input alone 10 (0.65 %), the old design 15 (0.98 %,
  0.0389), the new device head 0. On the 4 long prompts of section 19.3 (224-1,952 tokens, 512 steps, the same build) the
  upstream figure was 6 of 512 (1.2 %), rel-L2 0.0341. So the old head, a single matmul, changed as many greedy decisions as
  the whole 40-layer kernel error (prefill + decode + fp8 KV) and its logits error (0.038) was larger than the upstream's
  median; it roughly doubled the token-level disagreement with the f32 computation over the same weights.

### 21.2 Options (flip numbers: the 3,072 decisions above; times: head-only plan, B = 8, 590 runs each, twice, p10 / p50; step = 62 ms)

| option | flips of 3,072 | cost | verdict |
|---|---|---|---|
| old head (fp8 rows, fp8 input, device argmax) | 33 measured | device 1.43-1.45 / 1.44-1.53 ms, result read 0.17-0.19 ms | `LOOP_HEAD=fp8` |
| bf16 head input (`lm`) | 30 measured (33 emulated) | device 1.42-1.44 ms (section 18) | free, removes a third of the logit error, no fewer flips by itself; part of the new default (a third less margin for the second stage) |
| fp8 rows with finer / better scales | 37 emulated | 0 | no gain (21.1) |
| bf16 lm_head shard on the device (671 MB per core through the ring, bf16 x bf16 on the PE) | **2 measured** (1 emulated; gaps 0.001 - 0.015) | device **2.68 / 2.69 ms = +1.25 ms** (+2.0 % of a step), 2 x 671 MB of HBM | built as `LOOP_HEAD=w16` (`loop_head.py prep w16`), works at first run; what remains is the bf16 rounding of the input (0.2 % of the logits norm). The choice if the host must stay out of the decision |
| two-stage on the device: top-k of the fp8 logits, second pass over k gathered bf16 rows | k = 2: 1 (bf16 input) / 4 (fp8 input) emulated; k = 3: 0 (the reference token's rank in the fp8 logits was never above 2) | not built: needs the f32 index turned into a Pool register byte offset for a gather DMA (section 8's mechanism), a top-k (two more masked max passes per group) and a second small matmul; estimated +0.1-0.3 ms | the host version below reaches the same decisions for less work |
| **two-stage, host decision: per-group (max, index, second max) from the device, margin-triggered exact rescoring on the host** | **0 measured** at any margin >= 0.25 logits (bf16 input; 1 flip at 0.125), 0 at >= 0.5 with the fp8 input (1 at 0.25) | device 1.45 / 1.46 ms (+0.03), host read + decision 0.23 / 0.33 ms in the loop (old: 0.21 / 0.23), a whole-group rescoring of 3,072 rows (0.3-0.7 % of decisions) 4.7 ms | **the default** (`LOOP_HEAD=cand`, margin `LOOP_HEAD_DELTA=0.5`) |

Margin sweep of the default head on the device outputs (replay of the 3,072 logged states; "rescored" = the host had to compute
anything, "whole group" = a group's second value was inside the margin too):

| margin (logits) | 0.125 | 0.25 | 0.375 | **0.5** | 0.75 | 1.0 | 1.5 |
|---|---|---|---|---|---|---|---|
| flips of 3,072 | 1 (gap 0.015) | 0 | 0 | **0** | 0 | 0 | 0 |
| decisions rescored | 4.7 % | 8.9 % | 12.7 % | **15.8 %** | 21.5 % | 27.0 % | 35.0 % |
| of them with a whole group | 0.07 % | 0.20 % | 0.49 % | **0.68 %** | 1.11 % | 2.02 % | 4.62 % |
| rows rescored per decision (mean) | 2.1 | 6.2 | 14.6 | **21.7** | 34.9 | 70.1 | 169.5 |

The largest margin the true token needed was 0.180 logits (bf16 input; 0.266 with the fp8 input), so 0.5 has a factor 2.8.

### 21.3 The candidate head (`Cfg.hcand`, `tools/loop_head.py HeadCand`)

Device (the head graph of section 9 with three additions; old streams byte-identical, golden hashes):
- per 3,072-column group, next to the max and the index of the max: the group's SECOND largest logit. The exact indicator
  `ind = max(1 + 2^30 (y - max), 0)` already exists for the index; `max(y + ind * -1e9)` is the second value (y + -0.0 = y
  exactly everywhere else, every tie of the maximum is masked). 3 DVE ops per group (one tensor-scalar, one tensor-tensor,
  one reduce) into a second 12 KB row buffer.
- a second output `[B, 3 x 22]` per core: the 22 group maxima, their 1-based shard indices, the 22 second values (3 DMAs
  of 88 B per row behind the last DVE op; output 0, the combined (max, index), is unchanged and unused by the new host code).
- the bf16 normed state goes straight into the matmul (`gin16 = lm`, section 18): no quantise chain, no fp8 input error.

Data: the lm_head shards are written in a **seeded permutation of the vocabulary** (`loop_head.py prep perm` ->
`/home/ubuntu/work/loopdata/head_p`, `perm.bin` = position -> token id; the NEFF does not know). In token order the
candidates of a decision sit in the same group far too often - frequent tokens have low ids: with contiguous shards
7.1 % of the decisions have a second value inside a 0.5 margin and the group winners alone miss 15 of the 33 flips; permuted
0.5-0.7 % and 0.

Host, per row (`HeadCand.decide`): m = the largest of the 44 group maxima; candidates = the winners of all groups with
max >= m - margin. If that is one group and no group's second value is >= m - margin: its token, no arithmetic (84 % of the
decisions of 21.1, 93-95 % on long free runs and in the soak). Otherwise the row's hidden state is read back (20 KB), f64 rms norm -> f32, and the f32 logits of the candidate
rows of the bf16 lm_head decide (ties: lowest token id, like `np.argmax` over the full logits). A group whose second value
is inside the margin may hide a third candidate, so ALL its 3,072 rows are rescored: the host keeps the bf16 lm_head as f32 in
the device's position order (2.7 GB of RAM, built in a few seconds at start: 2.1 s from f32 rows), which makes a group one contiguous `[3072, 5120]`
block = one sgemv, 4.7 ms on one thread. So the decision equals the host f32 head's whenever the fp8 head ranks the true
token within the margin of its own maximum; nothing else is assumed (no bound on how many near-ties a group holds).

Two things that cost time before they were right:
- **OpenBLAS worker threads woken by the rescoring keep spinning into the next `run`** and slowed the device step by 2-3 ms
  (head p50 1.46 -> p90 3.7-4.7 ms in the first timing; the same effect as the old host head, section 12). The few-row
  products are now `np.einsum` (no BLAS), the whole-group product runs under `threadpoolctl` with one thread: device time in
  the loop is 59.21 ms (p50) with the new head against 59.19 with the old.
- the first version rescored a whole group by gathering its 3,072 rows from the token-ordered bf16 file: 70-80 ms.

### 21.4 End to end (serve plan B = 8, S = 2048, K = 5, branch-tip defaults; one session, both heads back to back)

| check | old head (`LOOP_HEAD=fp8`) | new head (default) |
|---|---|---|
| flips vs the host f32 head on the same hidden state, 24 prompts x (64 teacher-forced C + 64 free-run D) = 3,072 decisions | 33 (C 6 / 10 / 3, D 4 / 7 / 3; identical to the first run of the session) | **0** (rescored 461 = 15.0 %, whole group 20 = 0.65 %, the host changed the device's own argmax 31 times) |
| long free runs with the host check at every step: 16 prompts (200-1,300 tokens) x 600 tokens + 8 prompts (1,400-1,950) x 96 = 10,368 decisions | not run (the device's own argmax, which the old head returns apart from its input precision, was overruled 45 times = 0.43 %) | **0** (rescored 742 = 7.2 %, whole group 27 = 0.26 %; 162 decisions with a host gap < 0.1, 38 < 0.03, 14 < 0.01) |
| 24 prompts cut to their first 256 tokens (21.1 a), 64 teacher-forced steps = 1,536 decisions | not run (overruled 17 times) | **0** (rescored 240 = 15.6 %, whole group 8) |
| token streams | reproduces the first run of the session token for token (6 runs x 8 rows x 64) | teacher-forced C: differs from the old head's tokens at its 19 flips and nowhere else (the host argmax of every step is the same in both runs); free run D: 16 of 24 rows the same 64 tokens, in the other 8 the first difference is the old head's first flip (mean common prefix 49.6; after it the old head's stream is another continuation) |
| timed free run, 8 prompts (200-1,000 tokens), 400 tokens each, no host check: step p10 / p50 / p90 / p99 / mean | 61.91 / 62.10 / 63.05 / 64.15 / 62.32 ms | 62.13 / 62.41 / 62.90 / 67.26 / 62.59 ms |
| of it device (`run d0 h1`) p50 / host input / result read + decision p50, p99 | 59.19 / 2.63 / 0.23, 0.44 ms | 59.21 / 2.71 / 0.33, 5.25 ms (10 whole-group rescorings in 3,200 decisions; rescored 7.8 %) |
| device-only bench (35 runs): layers / head / layers + head | 57.55 / 1.43 / 59.34 ms | 57.65 / 1.47 / 59.16 ms |
| other batch sizes, head-only plans, 1,024 of the logged states replayed (rows grouped 2 / 16 at a time) | | B = 2 and B = 16: device group outputs == the device's own logits (0 mismatches), 0 flips at margins 0.25 / 0.5 / 1.0, the same rescoring counts and the same largest margin (0.1799) as at B = 8 (rows are independent); head 1.46 ms (B = 2), 1.43 ms (B = 16); host read + decision p50 0.30 ms (B = 2), 1.11 ms (B = 16) |

Soak of the new default (`loop_soak.py`, B = 8, S = 2048, one process, clamp, watchdog 30 s, `SOAK_DEV_HASH=1`, the request
stream of section 19.4): 82 requests / 33,033 tokens / 4,994 decode steps in 347 s, no error, no watchdog event; step p50
62.26 ms, p90 62.72, p99 66.97, max 68.32 (section 19.4, old head: 62.21 / - / 63.73 / 65.68; the p99 is now the whole-group
rescoring), device part p50 59.18 ms (p99 59.49); per-1000-step windows p50 62.36 / 62.32 / 62.25 / 62.11; result read +
decision p50 0.25 ms, p90 0.52, p99 5.02, max 5.64; head: 33,033 decisions, 1,494 rescored (4.5 %), 68 with a whole group
(0.21 %, 4.7 ms each), the host changed the device's argmax 90 times (0.27 %); canary (10 instances in rows 0, 1, 2, 5, 6):
tokens and per-step hidden-state hashes equal = bitwise; 3 requests replayed alone in other rows (730 / 841 / 144 tokens)
and together in shuffled rows: 3 / 3 and 3 / 3 equal (the host decision is a function of the row's device outputs only);
long single stream 1,849 tokens to position 2047, p50 62.14 ms, max 67.01; daemon RSS 1,394 -> 1,401 MB (one step at
sample 3, flat for the remaining 16), the Python driver 2.8-2.9 GB (the f32 lm_head).

### 21.5 Defaults, switches, guards

- `tools/loop_tp.py`: `LOOP_HEAD_DEFAULT = "cand"` (head NEFF `head8clm16`, one more plan buffer `HCAND_r{r}`);
  `LOOP_HEAD=fp8` = the old head (NEFF `head8`, contiguous shards in `loopdata/head`), `LOOP_HEAD=w16` = the bf16 shard
  (evaluation), `LOOP_HEAD_LM=0` = candidate head with the fp8 input (evaluation). The box side picks the class from the
  plan (`loop_head.make_head`: a plan with `HCAND` buffers gets `HeadCand`), margin `LOOP_HEAD_DELTA` (0.5).
  One-time data step on a new box: `loop_head.py prep perm` (14 s, 671 MB).
- Guards: 30 golden configs (the 26 old ones unchanged; new: `head B8 cand lm16` = the serving head, `head B8 cand`,
  `head B2 cand lm16 dbglog`, `head B8 w16`), the happens-before check covers the new head builds (B = 2 / 8 / 16) and a
  drop-one-wait mutation sample of the serving head; the emitter-numerics test proves the second-max expression exact in
  f32 (400 random rows, 100 with ties and one-ulp neighbours). `python3 tools/guards.py`: PASS.
- New tools: `tools/loop_headana.py` (the decomposition of 21.1 from logged hidden states; `--ref` = upstream part),
  `loop_head.py replay` (logged states through a head-only device plan: device outputs vs the device's own logits, margin
  sweep, emulation check) and `loop_head.py time`, `loop_tp.py build --headonly`, `loop_ref.py` `save_h`.

### 21.6 What this does not do

- The host is back in the decision for 8-16 % of the tokens (0.1 ms each, a hidden-state read) and needs the bf16 lm_head
  in RAM (2.7 GB as f32). It already embeds every token, so no new round trip is added; a device-resident loop would take the
  bf16 shard (`w16`: 2 flips in 3,072, +1.25 ms) or the on-device second stage.
- "0 flips" is a statement about 14,976 checked decisions on 24 prompts (3,072 + 10,368 + 1,536). The guarantee is conditional: the true token must be
  within 0.5 logits of the fp8 head's maximum (largest margin seen: 0.18). A larger margin costs host time only
  (1.0: 27 % rescored, 2 % whole groups).
- Greedy only, as before: the candidate lists are not a top-k of the distribution (one winner per group), sampling still needs
  logits (section 13, item 1).
- The device's top-1 against the bf16 CHECKPOINT (section 14.1: 4-5 % disagreement, measured with the host head on the
  device's hidden states) is untouched by this: that is the fp8 weights of the 40 layers and what is left of the kernel
  error. The head's flips came on top of it and are what is gone.
- Not measured: the full loop at B other than 8 with the new head (head-only at B = 2 / 16: see 21.4), contexts beyond
  2,048, more than 24 prompts, 10^5 checked decisions.

### 21.7 Raw data

`docs/neuron-loop-data/head/`: `headana_j1.json` (21.1: every variant, the two-stage simulation for both vocabulary orders),
`replay_fp8.json` / `replay_cand_fp8in.json` / `replay_cand.json` / `replay_w16.json` (device replays of the 3,072 states),
`serve_j1_old_head.txt`, `serve_j2_cand_vs_fp8.txt` (flips of both heads, one session), `timing_j3.txt` (timed runs, benches,
tie check, soak), `soak_cand.json`, `serve_j5_long_and_truncated.txt` (10,368 + 1,536 checked decisions), `head_only_timing.txt`, `replay_cand_margins.txt`, `replay_b2_b16.txt`, `headana_trunc.json` (upstream part).

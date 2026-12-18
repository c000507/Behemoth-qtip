# Autoregressive loop on the direct NEFF path (Devstral 24B fp8, trn1.2xlarge, TP2)

Branch `neff-loop` (off `neff-prefill256b` a110a88), sections 1-7; branch `neff-devloop` (off `neff-loop`), sections 8-13
(the host is gone from the per-token path: device KV append, device head, one process for prefill + decode + head).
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
  same weights, no activation / KV quantisation; weight-quantisation error is not measured by anything here.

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

So a flip needs a near-tie below 0.03 logits (fp8 weights and activations: the logits error of the head is ~2-5 % of the norm, sections above). After a flip the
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
5. Accuracy: the device head's single flip (gap 0.013 in 260 decisions) is inside the noise measured in section 3; a bf16 HF reference, hundreds of prompts, and a soak run (10^5 steps) are still missing.
   The DMA has no bound check: a wrong `n_past` writes outside the row.
6. Not integrated with the engine scheduler (a `Backend` behind `neuron_engine.cpp`).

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
| host memory | daemon RSS 1,394 -> 1,464 MB over 13,750 steps (**+5.3 MB per 1,000 steps**, not root-caused: no growth source found in `neffchain.cpp` by inspection; at this rate 10^6 steps would add ~0.5 GB); the python driver fluctuates 187-486 MB (+18 MB / 1,000 steps in a linear fit, but it also stores per-step records and 222 token lists, and drops at times) |

Reading: the loop is stable at the scale tried (14k steps, 104k tokens, 222 request lifecycles, position 0 to 2047 in every row, every
row used 21-31 times). The step time is a flat 65.6 ms at B = 8 (section 10 measured 65.7 in a 64-step run). Rows are independent AND the result of a
request does not depend on which row it occupies, on its neighbours or on when it ran: the bitwise equality holds for hidden states
(canary, 9 x 100 steps x 5120 floats hashed), and for token streams up to 1,849 tokens. What the soak does NOT show: 10^5 steps
(this is 1.4 x 10^4), host memory flatness (the +5 KB / step daemon growth is small but unexplained), EOS / stop handling, sampling,
concurrent use with the other agent's process on the same cores (the lock serialises runs).

# Autoregressive loop on the direct NEFF path (Devstral 24B fp8, trn1.2xlarge, TP2)

Branch `neff-loop` (off `neff-prefill256b` a110a88). Session 2026-12-18, box i-0adbefb8af607c610. Every number below is
tagged MEASURED (device or box CPU, this session) or ESTIMATED. Raw logs live only on the box
(`/home/ubuntu/work/loopdata`, `/home/ubuntu/work/loop/<run>/`); the metrics files are copied into this doc.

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

## 6. Still missing for serving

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

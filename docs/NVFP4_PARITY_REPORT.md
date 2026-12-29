# Qwen4-35B-A3B: NVFP4 vs FP8 parity test

Date 2026-12-13, .229 (2 x R9700 gfx1201). Independent re-measurement of the `nvfp4-q4` kernels and the NVFP4 checkpoint against the FP8
model that production serves.

**Verdict: not parity overall.**
- **At parity:** the task benchmarks (math, knowledge, code, instruction following) and perplexity on code, Wikipedia and general prose.
- **Worse in four places:**
  - Perplexity on long public-domain literature, which the model has largely memorised: +5 to +8 %.
  - Agent-transcript perplexity: +11 %, but with a wide CI.
  - Tool-choice behaviour: NVFP4 uses `bash` for writes and edits much more often.
  - Batch invariance: greedy output depends on how requests are batched; FP8 is batch-invariant.
- **Speed:**
  - Better: decode (+2 to +17 % tok/s without MTP); KV capacity (+87 % tokens at TP2); it fits on one card.
  - Worse: exact prefill (-12 to -14 %). Prescaled prefill is at speed parity (0 to -4 %) and costs no measurable quality over exact.

Recommendation: do not switch production yet. See the end of this report.

## What was tested

| item | value |
|---|---|
| binary | `qwen_worker` / `qwen_eval` built from `nvfp4-q4` 37d0c21 (git archive) in `/mnt/nvme/nvfp4_test`, Release, gfx1201. **The same binary ran both models.** `qwen_eval` carries a 31-line harness patch that dumps the serving decode path's per-step top-64 candidates (`scripts/qwen_eval_sppl_dump.patch`; nothing else touched) |
| FP8 | `/mnt/nvme/models/Qwen4-35B-A3B-FP8-mtp2` (the production checkpoint) |
| NVFP4 | `/mnt/nvme/models/Qwen4-35B-A3B-NVFP4-mtp2`: routed experts of the 40 trunk layers in NVFP4 (MSE scales); MTP experts, shared expert and the rest FP8 / bf16 |
| prefill mode | **exact** (default) unless marked *prescaled* (`QWEN4_NVFP4_PRE=1`). Decode is always exact |
| env | production stack: `NMOE_NO_GRAPH=1 QWEN4_AR_FUSED=1 QWEN4_HC_FUSE=1 QWEN4_MOE_FUSE=1 QWEN4_COMB_FUSE=1 Q4_GU16=1 QWEN4_FP8_LIN=all QWEN4_HC_QUANT=1 QWEN4_HC_FP8=1 QWEN4_DRAFT_VOCAB=61440 QWEN4_QKVZ_BA=1` (`Q4_GU16` has no NVFP4 variant: NVFP4 runs the 8-wave kernel) |
| server | `qwen_openai_server.py` from the same tree on 127.0.0.1:8041 / 8042. Flags: `--kv fp8 --chunk 2048 --max-context 200000 --max-seqs 16 --mtp --mtp-seqs 16 --mtp-max 0 --mtp-k 1 --prefix-cache 1 --decode-prefill-cost 1024 --feed-max 0`. The prefix-cache host tier was 32 GB, not 64 (capacity only) |
| GPUs | FP8 runs only at TP2 (both cards; two windows granted by main). NVFP4 ran at TP1 on card 1 (HIP device 1 = BDF cc:00.0) and at TP2 |
| box load | load average 1-2 throughout; no competing CPU jobs |

Production (`/mnt/nvme/q4`, :8031) was not touched.

### Limits on the comparisons

- FP8 cannot run at TP1, so most NVFP4-vs-FP8 rows compare NVFP4 TP1 with FP8 TP2.
- To separate TP effects from quantisation, NVFP4 was also run at TP2 for perplexity, decode-path perplexity, perf, GSM8K, HumanEval, tool calls and determinism.
- Those NVFP4 TP1-vs-TP2 runs (same weights) are the **floor**: the difference that rounding and reduction order alone produce.

## Verdict table

Deltas are NVFP4 - FP8. The 95 % CIs come from:
- perplexity: a block bootstrap (256-token blocks; 100-step blocks per sequence on the decode path);
- tasks: a paired bootstrap, plus an exact McNemar test.

### Quality

| metric | FP8 | NVFP4 | delta [95 % CI] | floor (NV TP1 vs TP2) | verdict |
|---|---:|---:|---:|---:|---|
| GSM8K, 1319 q, greedy, no thinking (NV TP1) | 96.74 % | 96.21 % | -0.53 pt [-1.44, +0.38], p=0.35 | +0.38 pt, 35 flips | parity |
| GSM8K (NV TP2) | 96.74 % | 96.59 % | -0.15 pt [-0.91, +0.61], p=0.85 | | parity |
| MMLU, 1500 random q, short reasoning | 86.67 % | 87.07 % | +0.40 pt [-1.07, +1.87], p=0.66 | | parity |
| ARC-Challenge, 1172 q | 97.18 % | 97.10 % | -0.09 pt [-0.85, +0.60], p=1.0 | | parity |
| HumanEval, 164, pass@1 greedy (NV TP1 / TP2) | 90.85 % | 95.12 / 93.90 % | +4.3 / +3.0 pt, p=0.04 / 0.13 | -1.2 pt | parity or better, see caveat 1 |
| IFEval subset, 510 prompts (prompt-level strict) | 78.04 % | 77.65 % | -0.39 pt [-3.5, +2.9], p=0.91 | | parity |
| tool calls: valid call with required args, 200 | 100 % | 100 % | 0 | | parity |
| tool calls: expected tool chosen, 200 (NV TP1 / TP2) | 68.0 % | 60.0 / 62.5 % | -8.0 pt [-13, -3], p=0.002 / -5.5 pt, p=0.04 | +2.5 pt, 25 changes | **worse** (behaviour shift, below) |
| needle retrieval, 8k / 32k / 64k, 5 depths x 2 | 10/10, 10/10, 10/10 | 10/10, 10/10, 10/10 (64k at concurrency 1) | 0 | | parity (n small; caveat 2) |
| sampled, T 0.7 top-p 0.95, 160 long answers: loops / malformed | 0 / 0 | 0 / 0 | distinct 4-grams 0.993 vs 0.991 | | parity |
| sampled with thinking, 40 x 3000 tok: loops / malformed / hit length | 0 / 0 / 11 | 0 / 0 / 13 | | | parity |
| greedy repeatability, same 64 prompts at concurrency 16 vs 5 | 64/64 identical | 33/64 (TP1), 28/64 (TP2) | | | **worse** (caveat 3) |
| prefix cache: same 10k-token prompt cold then warm, greedy text identical | no | no | | | same pre-existing behaviour in both (caveat 4) |
| MTP tokens/step, k=1, kbench | 1.27-1.83 | 1.33-2.00 | mixed sign | | inconclusive (caveat 5) |

### Perplexity

Teacher forced, full-vocabulary NLL. FP8 TP2 vs NVFP4 TP1 exact, prefill path, 200,525 positions. Per-file results are in `nvfp4_parity/results/cmp_ppl_fp8_nvtp1.json`.

| text group | positions | ppl delta | top-1 agree | KL mean (nat) | verdict |
|---|---:|---:|---:|---:|---|
| code (3 project snippets, 32k C++, 8k Python) | 44,666 | +0.34 % (cpp32k [+0.16, +0.75]; py8k [-0.73, +0.80]) | 0.955 | 0.027 | parity |
| Wikipedia (wikitext-2 test, 2 x 8k) | 16,382 | +0.98 % (files +1.17 [-0.01, +1.91], +0.80 [+0.14, +1.59]) | 0.899 | 0.056 | parity within ~1 % |
| prose / long prompts (lp0-7, long0; 2-4k each) | 25,815 | +0.16 % (every file's CI spans 0) | 0.876 | 0.174 | parity |
| agent transcripts (agent0-2, chat template + tool calls) | 7,169 | +11.1 % (files +15.7 [+0.6, +33.7], +3.5 [-4.0, +12.0], +15.5 [-2.1, +24.3]) | 0.775 | 0.485 | worse, low confidence (ppl about 70-100 on these texts) |
| Gutenberg literature (P&P 8k / 32k, Moby Dick 64k) | 106,493 | +5.94 % (pp8k +1.46 [+0.27, +2.65]; pp32k +4.74 [+3.6, +6.0]; moby64k +7.12 [+6.1, +8.1]) | 0.849 | 0.306 | **worse** |
| all | 200,525 | +3.68 % [+3.16, +4.25] | 0.878 | 0.213 | worse (driven by literature) |

Cross-checks on the same files:

| check | positions | ppl delta | verdict |
|---|---:|---:|---|
| prefill path, NVFP4 at TP2 (moby, pp32k, wiki_a8k, agent0, lp0, long0) | 115,682 | +5.88 % [+5.2, +6.6]; moby +7.75, pp32k +4.37 | confirms TP1 |
| floor, NVFP4 TP1 vs TP2, prefill path | 98,302 | -0.27 % [-0.73, +0.22] (KL 0.158, top-1 0.890) | the literature loss is quantisation, not TP |
| serving decode path (`--serve-ppl`, top-64 lower-bound NLL, 64k predictions; NV TP1 / TP2) | 64,000 | +3.84 % [+3.0, +4.8] / +3.87 % [+3.0, +4.8]; moby +7.7, pp32k +7.1, code +0.75, wiki -0.3 | the decode path behaves like prefill |
| floor, decode path | 64,000 | -0.02 % [-0.71, +0.63] (agent files swing up to ±5 %: noise) | |
| prescaled vs exact prefill, NVFP4 TP1 | 146,120 | +0.23 % [-0.12, +0.59] | parity: prescaled costs nothing measurable |

Reading the perplexity numbers:
- The loss is content-dependent, not context-length-dependent.
- On Moby Dick it is already +5.4 % in the first 4k positions, and it varies between +1 and +10 % across the book.
- The FP8 NLL on these books is very low (0.14 to 1.3 nat), so the texts are largely memorised. NVFP4 loses part of that verbatim recall.
- New text from public data (wikitext) moves about 1 %; the project's own code and prompts move about 0.3 %.
- KL is a weak metric for this model: same-weights TP1 vs TP2 already gives KL 0.16-0.19 and top-1 agreement of 0.87-0.93 on long prose, because the trajectories diverge. The NLL delta is the systematic signal.

### Performance

Same binary, `qwen_eval` kbench. Each value is the median of 3 runs, with [min-max] where it matters. Decode uses `QBENCH_DISTINCT=64` and real text context.

| metric | FP8 TP2 | NVFP4 TP2 exact | NVFP4 TP2 prescaled | NVFP4 TP1 (one card) | verdict TP2 |
|---|---:|---:|---:|---:|---|
| prefill 512 (tok/s) | 7563 [7502-7640] | 7288 | 7282 | 5987 | -4 %, worse |
| prefill 2048 | 11102 [11032-11144] | 9579 | 11026 | 6727 | exact -14 % worse; prescaled -0.7 % parity |
| prefill 8192 | 10394 | 9039 | 10304 | 6391 | exact -13 %; prescaled -0.9 % |
| prefill 32768 | 10092 | 8854 | 10050 | 6242 | exact -12 %; prescaled -0.4 % |
| TTFT for a 32k prompt (cold, derived) | 3.25 s | 3.70 s | 3.26 s | 5.25 s | prescaled parity |
| decode B1, ctx 1k, no MTP (tok/s) | 148.1 | 150.8-151.7 | | 117.5 | +2 %, parity |
| decode B4, ctx 1k | 429.6 | 455-462 | | 340.0 | +6-7 % better |
| decode B8, ctx 1k | 718.0 | 768-776 | | 560.2 | +7-8 % better |
| decode B16, ctx 1k | 1064 | 1147-1193 | | 862 | +8-12 % better |
| decode B16, ctx 8k | 1018.5 | 1175-1187 | | 832.5 | +15-17 % better |
| decode B1 / B16 with MTP k=1, ctx 1k (aggregate tok/s) | 227 / 1012 | 237-240 / 1167-1198 | | 156 / 895 | better, but acceptance is trajectory-dependent |
| KV pool at production flags (tokens) | 1,260,416 | 2,357,312 | | 111,168 | +87 %, better |
| model load (s) | 29.5-30.3 | 25.4-26.4 | | 22.9-23.8 | better |
| fits one 32 GB card | no | | | yes: 16 slots, 200k max context, 111k-token KV pool. Prefill-path NLL run with 70k context: 25.0 GB | better |

- The TP1 NVFP4 numbers are about 20 % below TP2. One card is viable for a light load, not a replacement for TP2 throughput.
- Power and temperature were logged (`logs/gpumon.log`, cap 250 W) but not analysed.

### Caveats

1. **HumanEval harness.** User namespaces are denied on .229, so the sandbox is rlimits + timeout + a temporary directory + an empty environment, with no network isolation.
   - The FP8 run used `prlimit --nproc=256`. RLIMIT_NPROC counts every thread the user owns, and the first NVFP4 run failed 164/164 on it.
   - It was rerun without the limit (95.1 %); the NVFP4 TP2 run also used the fixed harness.
   - The FP8 run may therefore have lost a few problems to fork failures. FP8's generated code was not saved, so this can't be checked. Read HumanEval as "no evidence of a regression".
2. **Needle at TP1.** The first NVFP4 TP1 needle run sent four 61k prompts at once, which is more than the 111k-token TP1 KV pool.
   - 7 of 10 64k requests came back with 0 completion tokens and no visible error.
   - Run one at a time, they scored 10/10.
   - This is a capacity behaviour of the one-card configuration, and a server-side gap: oversubscribed long prompts should queue or return an error, not empty completions. It is not a quality loss.
3. **Batch invariance.** The same 64 GSM8K prompts were run greedily twice, first at concurrency 16 and then at 5.
   - FP8 gives identical text 64/64. NVFP4 gives 33/64 at TP1 and 28/64 at TP2. Divergence starts between token 11 and token 370.
   - The likely cause is the NVFP4 decode GEMMs, whose arithmetic changes with tile size (16 / 32 / 64 rows by batch). The FP8 kernels are invariant here.
   - Answers are not worse on average (the GSM8K floor is ±0.4 pt), but greedy output depends on the other traffic in the batch.
4. **Prefix cache.** Cold and warm runs of the same prompt give different greedy text with **both** models (warm 1.2 s vs cold 2.5 s on NVFP4). It is not caused by NVFP4; it is worth a separate look.
5. **MTP acceptance.** kbench acceptance follows each model's own greedy trajectory over 64 steps, so its sign varies by configuration (B4 ctx 1k: 1.72 FP8 vs 1.51 NVFP4; B4 ctx 8k: 1.76 vs 1.82). It is not a controlled measurement. The CPU-reference eval found greedy draft acceptance unchanged (0.701 vs 0.704).
6. **Tool choice.** The tool test is 200 single-turn requests against the project's agent tool schema (bash / read / write / edit / grep), greedy.
   - Every call from both models is valid JSON with its required arguments.
   - Asked to create a file or replace text, NVFP4 uses `bash` 62/80 (TP1) and 56/80 (TP2) times; FP8 does so 26/80 times. FP8 mostly calls `write`, or `read` before `edit`.
   - The NVFP4 TP1-vs-TP2 floor agrees on 175/200 choices, so this is a real shift in behaviour, not noise.
   - Whether it hurts agents depends on the harness. It is consistent with the agent-transcript perplexity being the worst text group, as in the CPU eval.

## Unmeasured

- Thinking mode on scored tasks: only the sampled health check used thinking; every scored task ran with `reasoning_effort` off.
- Multi-turn agent sessions end to end. Vision.
- Real chat logs: none were used, by rule.
- MTP acceptance on identical trajectories, i.e. teacher-forced draft acceptance on the serving path.
- Server TTFT under concurrent load.
- Power per token.
- NVFP4 MTP experts: the checkpoint keeps them FP8; the CPU eval found NVFP4 MTP experts neutral.
- GPTQ or partial-layer variants.
- The `qwen4-round2` serving line: this binary is `nvfp4-q4` off `main`, without ROWINV / PF_PIPE.
- FP8 at TP1 is impossible, so a few rows mix TP; each has its floor next to it.

## Recommendation

- **Do not replace the FP8 production model with this NVFP4 build yet.**
  - Quality is at parity on everything task-shaped measured here (n = 164-1500, CIs ±1-3 pt).
  - It is clearly worse on memorised long-form text (+5-8 % perplexity).
  - It is probably worse on agent transcripts, and it changes tool-use style. That style is the production use case, so it matters most.
  - It loses batch invariance.
  - The speed gain at TP2 is moderate: +6-17 % decode tok/s, +87 % KV capacity.
- **If NVFP4 is served** (for example on one card, or for KV capacity), use **prescaled prefill** (`QWEN4_NVFP4_PRE=1`). It has FP8 prefill speed and is indistinguishable from exact in quality (+0.23 % [-0.12, +0.59]). Exact prefill is 12-14 % slower for no measurable benefit.
- **Before a re-test:**
  - Make the NVFP4 decode GEMMs batch-invariant: a fixed accumulation order independent of tile choice, or document that greedy output is batch-dependent.
  - Quantise with agent / tool-call calibration data and try GPTQ (`qwen_nvfp4_gptq.py`), aiming at the agent-transcript and literature losses (CPU-eval target: NLL < +0.5 %).
  - Optionally keep the most sensitive layers' experts FP8.
  - Merge `nvfp4-q4` into the serving line `qwen4-round2`: port Q4_GU16 / ROWINV for NVFP4 (the 5 launcher lines).
  - Make the server queue or reject oversubscribed long prompts instead of returning empty completions (caveat 2).
  - Re-run this harness (`docs/nvfp4_parity/scripts`, about 90 min with both cards).

## Files

- Scripts: `docs/nvfp4_parity/scripts/`
  - `eval_tasks.py`: task evals
  - `cmp_top.py`: prefill-path NLL / KL
  - `cmp_sppl.py`: decode-path comparison
  - `cmp_tasks.py`: paired task statistics
  - `parse_perf.py`: perf tables
  - `run_*.sh`, `chain_*.sh`: drivers
  - `qwen_eval_sppl_dump.patch`: the decode-path dump patch
- Summaries: `docs/nvfp4_parity/results/` (the JSON behind every table above).
- Raw data on .229: `/mnt/nvme/nvfp4_test/res/`
  - per-position dumps `ppl_*/*.top`, `sppl_*/*.sp`
  - per-item task JSONL `tasks_*`
  - perf logs `perf_*`
  - server logs `srv_*.log`
  - Tokenised texts are in `/mnt/nvme/nvfp4_test/tok/`, built from public Gutenberg / wikitext-2 data and project source; datasets are in `/mnt/nvme/nvfp4_test/ds/`.

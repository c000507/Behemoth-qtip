# Qwen4-35B-A3B prefill (branch qwen4-prefill, worktree Behemoth-qtip-q4p, .229 /mnt/nvme/q4p)

Tools: `runtime/tools/qwen4_pf_profile.py db [gap_ms] [min_span_ms] [group...]` (rocprofv3 rpd table of passes, per kernel), `qwen_eval --bench-tail ctxs rows`
(`QWEN_BENCH_NOFORK=1` for profiles), `qwen_eval --split-test N` (now also drives `QWEN4_PF_PARTS` 1/2/4).
Window wrapper: /mnt/nvme/q4p/win.sh TAG 'cmd' (gpu_window2.lock, stops 8031 if up and restarts it with the same --max-context; never touches prod).

## Profile (one 2048-row cold pass at ctx 0, rank 0, rocprofv3 kernel trace; before changes; span 205.7 ms, wall 157-200 ms unprofiled)
| kernel group | ms | share |
|---|---|---|
| MoE grouped GEMMs (q4_big, gate/up + down, 80 calls, 494 us) | 39.5 | 19 % |
| all-reduce (ar_push_b16 311 us + ar_pull_copy 355 us per exchange, 80 exchanges, on the compute stream) | 53.3 | 26 % |
| bf16 GEMMs (hipBLASLt: qkv / qkvz / o / out_proj, 82 calls) + MT64/MT32 small | 25.0 | 12 % |
| hyper-connection (hc_down 182 us, hc_write 151 us, hc_mix 134 us x 80, act 14 us) | 38.5 | 19 % |
| DeltaNet (dchA 8.2, dchB 3.0, dconv 3.3, dnorm 3.1, dprep 0.7) | 18.3 | 9 % |
| flash v1 prefill (10 QSA layers, ctx 0, group 8) | 8.3 | 4 % |
| MoE combine 6.1 + router GEMM 3.1 + topk/plan 1.2 | 10.4 | 5 % |
| b|a gemv 3.1, act_quant 1.7, f32->bf16 0.8, sv_cast 0.95, qk_norm_rope 1.1, PLE 1.2, misc | ~11 | 5 % |
| idle | 5.1 | 2 % |
Notes: (1) the first path number (200 tok/s) was the host-staged exchange; the current code is ~10k tok/s cold. (2) MoE prefill is weight-streaming bound: at 2048 rows every
expert gets ~64 rows, 256 experts x 1.5 MB = 384 MB per layer (floor 640 us at 600 GB/s vs 988 us measured), so a 512-row pass costs 160 us/row and a
2048-row pass 100 us/row (tails above: 512 rows 82 ms = 6.2k tok/s, 2048 rows 212 ms = 9.7k tok/s): the scheduler chunk matters more than any kernel.
(3) the all-reduce is PCIe-bound (8 MB up + 8 MB down per exchange), 53 ms in the trace, ~50 ms measured by ablation (QWEN4_ABL_NOAR: 10.1k -> 13.6k tok/s).
(4) the dense QSA attention is small (4 %); the sparse path (engine merge 7bd2000) replaces flash v1: tails are independent of the context (8k and 32k tails equal).

## Change 1: split prefill pass with overlapped all-reduce (qwen4_prefill.inc)
Rows run as parts (default 2 below 3072 rows, 4 above; env QWEN4_PF_PARTS, QWEN4_PF_MOE_GROUPS, QWEN4_PF_SPLIT_MIN default 1536, QWEN4_PF_OFF=1 old pass).
Phase A per part: hc_read -> attention / DeltaNet (indexer + sparse attention of the part's segments) -> o_proj partial -> exchange round (D2H DMA, flag, peer H2D DMA on the copy stream ar_cs,
as the 27B split pass, `q4_round_start`). Phase B per MoE group of consecutive parts (rows / 2048 groups: expert weights are streamed once per group): finish the attention rounds +
q4_hc_write -> hc_read -> MoE -> round; the MoE round is finished and written when the next layer's phase A reaches the group, so it overlaps the next layer's first parts.
PLE (layer 1) is applied on all rows after all pending rounds finished. Part boundaries: multiples of 128 rows moved to the next 64-position grid inside a segment (chunked DeltaNet scan).
All device buffers are row-indexed, so a part is the same kernels on a pointer offset.

## Results (same session, cold prefill of a looped real-text prompt, TP2, chunk = rows per pass; OFF = QWEN4_PF_OFF=1 old single pass)
| ctx | chunk 2048 OFF | chunk 2048 split | chunk 4096 split |
|---|---|---|---|
| 2k | 9840 tok/s | 10400 | 10381 (same: one 2048 pass) |
| 8k | 9316 | 9803 | 11079 |
| 32k | 8300 | 8558 | 9485 |
Tails (ms, 512 / 2048 rows after 2k and 8k ctx, sparse attention): OFF 82.0 / 221.8 and 78.2 / 221.5; split 82.0 / 212.1 and 78.1 / 211.2 (512 rows is below QWEN4_PF_SPLIT_MIN and unchanged);
32k tails not measured (--max-context too small in the run); sparse attention makes them context independent.
Pass sweeps (2048 rows, ctx 0, 2 reps): OFF 10.08k, parts 2 10.65k, parts 4 10.15k, parts 8 8.1k (per-part overhead: smaller bf16 GEMMs, more launches);
4096 rows: OFF 9.44k, parts 4 + 2 MoE groups 11.85k, parts 8 + 2 groups 10.7k, parts 4 + 1 group 11.39k; ablation without any exchange (QWEN4_ABL_NOAR, wrong output): 2048 OFF 13.6k (old), 4096 OFF 12.5k.
Absolute numbers drift +-25 % between sessions on this shared box (an earlier session measured OFF 13.0k at 2048): compare only within a run.
Conclusions: (a) the exchange is ~25 % of the pass; split overlap recovers about a third of it at 2048 rows and about 2/3 at 4096 rows; (b) the serving chunk is the biggest lever
(512 rows 6.2k tok/s, 2048 rows 9.7k, 4096 rows 11-12k): the MoE streams 384 MB of expert weights per layer per pass.

## Gates
- split-test (qwen_eval --split-test 2000, parts 1/2/4): top-1 id equal, top-64 logits differ by 0.7-2.1 -- NOT a bug indicator: the old path itself moves by +-0.6 in the top-1 logit
  when only the chunk size changes (chunk 2048 / 1024 / 512: 27.56 / 26.95 / 27.91). bf16 hipBLASLt algorithm choice by M and top-8 router flips make this model chaotic at the
  logit level; row independence is therefore judged by ppl.
- serve-ppl (this tree = qwen4-moe 9a03e72 + prefill, chunk 2048): 4007-token prefill + 254 decode: OFF 2.0477, split 2.0293; 16-token prefill + 160 decode: 8.8886 both (below the split threshold).
  (the engine's own binary reports 8.49 / 2.092; the committed qwen4-moe head here gives 8.89 / 2.048 with the old pass: its uncommitted changes differ.) Dense 1700 prefill + 100 decode x 2: OFF 2.868, parts 4 2.816, old chunk 1024 2.740.
- Debug: QWEN4_ABL_NOAR=1 skips the exchange (timing only).

## Open (by measured share, next)
1. MoE weight streaming (19-24 %): 988 us vs 640 us floor per layer at 2048 rows; needs the scheduler to use >= 2048-4096-row chunks, or a kernel with better L2 reuse across the shared-expert + routed tiles.
2. Remaining exchange exposure (~0.5-0.8 ms per layer): last part of the attention half and the first group of the MoE half; finer pieces need a second copy stream (see notes in qwen4_prefill.inc).
3. HC kernels (19 %): hc_down 182 us and hc_mix 134 us at 2048 rows are 2-3x their HBM floor (33 MB reads); hc_write is at bandwidth (100 MB).
4. bf16 GEMMs 12 %, DeltaNet 9 %.

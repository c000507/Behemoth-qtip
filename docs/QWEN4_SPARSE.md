# Qwen4 QSA sparse attention (stage 4, branch qwen4-sparse)

API: `runtime/include/behemoth/qwen4_sparse.hpp`; kernels `runtime/src/qwen4_sparse.hip`; tests `runtime/tests/qwen4_sparse_tests.cpp`;
bench `runtime/tools/qwen4_sparse_bench.cpp`; reference data generator `runtime/tools/qwen4_sparse_ref.py` (imports `qwen4_ref.py` from the
qwen4-moe branch: `PYTHONPATH=<dir with qwen4_ref.py>`). Semantics = docs/QWEN4_MODEL_MATH.md section 8.

## Pipeline per QSA layer (and the MTP layer)
1. `q4s_index_append(qk, ...)`: qk = x . index_qk_proj^T (bf16 [rows][640]). Kernel 1 writes the compressed key of every group completed by a row
   (pos % 4 == 3): mean of the 4 raw k (fp32, fixed order) -> RMSNorm(1 + k_ln) -> bf16 -> rope at the group's first position -> bf16, into the
   **compressed-key pool** (bf16 [n_pages * 16][128]; group g of slot s at row ptab[s][g/16] * 16 + g%16, i.e. 16 groups per 64-token KV page, same page
   table as the KV pages, 64 B/token/layer = 6% of the fp8 KV). Kernel 2 writes the indexer queries (norm, bf16, rope) `qidx` [rows][4][128] and the raw-key
   **ring** ([slot][8][128] bf16 = open-group state, 2 KB/slot/layer; 8 entries tolerate a 4-token speculative rollback; copy it for prefix snapshots).
   Raw keys of earlier rows come from the ring, rows inside the launch supply their own: any chunking gives the same bits.
2. `q4s_select`: `q4s_score` (bf16 WMMA, A = queries of 4 rows x 4 heads per 16-row tile, B = 16 group keys = one page, fp32 accumulators, relu + sum over
   the 4 heads in fixed order, / sqrt(128)) writes fp32 scores to a scratch; `q4s_topk` (one 1024-thread block per row, integer radix select on the fp32 bit
   pattern, ties -> lower group index) writes the 512 selected group indices **ascending**. Rows with pos <= 2050 (<= 512 visible groups) are skipped:
   attention is dense for them. Rows are processed in sub-batches that fit the scratch (same bits); `rows_per_group` T = rows of one slot scored against
   shared keys (decode 1 or the verify T <= 4; prefill 16 recommended).
3. `q4s_attn`: key list of a row = 4 tokens of every selected group, then the open tail (0..3 tokens); dense rows: tokens 0..pos. One block per
   (row, kv head, 256-key split), e4m3 paged KV (QKvCache), S = K Q^T bf16 WMMA, fp32 online softmax, P V bf16 WMMA, combine kernel applies sigmoid(gate).
   <= 2051 keys per row at any context: decode attention cost is independent of the context length.
Both TP ranks run the (replicated, 640x2048) indexer and get identical selections (deterministic kernels); no extra communication.

## Decisions
* Compressed keys **bf16** (not fp8): scoring is cheap (decode B=1 at 200k reads 12.8 MB), and selection stays within bf16 rounding of the reference
  (fp8 would flip near-threshold groups). fp8 would halve the B=16 long-context scoring traffic (the only part that scales with B x context): option if needed.
* No state beyond ring + pool; no per-row scratch kept between calls (selection `sel` [rows][512] is needed only between select and attn).
* Ties: score descending, lower index first (HF/vLLM leave it unspecified; the reference script uses the same rule so ties compare exactly).

## Correctness (GPU, .229; `qwen4_sparse_tests <dir>`; data from qwen4_sparse_ref.py)
| data | sparse rows | selection vs reference | attention rel rms (TP1 16Q/2KV, TP2 ranks) | keys / queries vs ref (max abs / max abs ref) |
|---|---|---|---|---|
| random T=8192 | 85 | 83 identical, 2 near-tie diffs, 0 violations | 0.0023 / 0.0025 / 0.0021 | 0.0156 / 5.6 |
| real layer 3, 4262 tok | 146 | 146 identical | 0.0019 | 0.0156 / 6.8 |
| real layer 39, 4262 tok | 146 | 145 identical, 1 near-tie | 0.0019 | 0.0156 / 5.9 |
| structured random T=131072 | 53 | 40 identical, 13 near-tie diffs (dense near-ties), 0 violations | 0.0023 | 0.031 / 6.1 |
Check rows include pos 0..4, 2046..2057 (dense/sparse edge, `(t+1)%4==0` quirk) and the last 8 rows. A "near-tie" = differing groups have |ref score - kth| <= 2%.
Bit-exact invariances (all datasets): keys + queries identical for 2048-row chunks vs ragged chunks + 300 single-row (decode style) appends; selection identical for
rows_per_group 1/4/16/32 and sub-batched scratch; selection of row p identical when the prompt ends at p (prefix-cache split); attention identical for sub-batched
launches and for the same rows on another slot (different physical pages). Top-k vs CPU stable sort: 60/60 exact (distinct, 12-level ties, 90% zeros, all equal, adjacent floats; V 513..50001).
Attention dense rows (pos <= 2050) max abs err 0.003-0.015 (|ref| up to 3.4) = fp8 K/V + bf16 P rounding.

## Performance (one QSA layer, one TP2 rank 8Q/1KV; us; `qwen4_sparse_bench`)
Decode (last w7 run; `x10 lyr` = 10 QSA layers per token, per GPU):
| ctx | B | append | score | topk | attn | total | x10 |
|---|---|---|---|---|---|---|---|
| 8192 | 1 | 8.8 | 7.9 | 13.1 | 17.0 | 46.8 | 0.47ms |
| 8192 | 4 | 8.0 | 7.6 | 13.0 | 21.2 | 49.9 | 0.50ms |
| 8192 | 16 | 8.0 | 9.1 | 13.1 | 37.5 | 67.7 | 0.68ms |
| 32768 | 1 | 8.2 | 7.6 | 13.8 | 16.8 | 46.4 | 0.46ms |
| 32768 | 4 | 8.1 | 9.1 | 14.0 | 21.0 | 52.2 | 0.52ms |
| 32768 | 16 | 8.1 | 22.7 | 14.4 | 37.8 | 83.0 | 0.83ms |
| 100000 | 1 | 8.2 | 8.3 | 18.3 | 16.9 | 51.7 | 0.52ms |
| 100000 | 4 | 8.0 | 18.3 | 40.4 | 21.0 | 87.8 | 0.88ms |
| 100000 | 16 | 8.2 | 202.9 | 18.7 | 34.4 | 264.2 | 2.64ms |
| 200000 | 1 | 7.9 | 10.9 | 41.3 | 15.2 | 75.2 | 0.75ms |
| 200000 | 4 | 7.7 | 32.7 | 40.1 | 19.0 | 99.5 | 1.00ms |
| 200000 | 16 | 7.9 | 351.4 | 42.2 | 33.4 | 434.8 | 4.35ms |
Dense (<= 2050) reference: append 8 + attn 15 / 20 / 37 us for B = 1 / 4 / 16 (total 24 / 28 / 45 us).
Notes: score at B=16 and ctx >= 100k is HBM-bound (16 sequences x distinct 6-13 MB key caches, ~500-580 GB/s); B=1 numbers are L2/MALL warm.
The top-k is latency-bound (one block per row): bins are taken relative to the row max (scores concentrate in a few octaves), the threshold bin is refined in LDS;
huge ties / cut in the lowest bin take a slower path (visible as the 40 us entries). Env Q4S_TOPK_PROBE (debug) truncates the top-k kernel for profiling.

Prefill chunk of 2048 rows (ms per layer; x10 layers):
| ctx | append | score T16 | score T32 | topk | attn | total | x10 layers |
|---|---|---|---|---|---|---|---|
| 2048 | 0.02 | 0.00 | 0.00 | 0.00 | 1.62 | 1.64 | 16.4 |
| 8192 | 0.02 | 0.06 | 0.08 | 0.45 | 2.79 | 3.32 | 33.2 |
| 32768 | 0.02 | 0.19 | 0.28 | 1.38 | 2.80 | 4.39 | 43.9 |
| 100000 | 0.02 | 0.60 | 0.87 | 1.47 | 2.81 | 4.90 | 49.0 |
| 200000 | 0.03 | 1.22 | 1.78 | 2.16 | 2.80 | 6.21 | 62.1 |
(topk column measured before the final key-0 histogram fix, w5; re-bench pending)
Score tile of 16 rows is faster than 32. The prefill attention is 1 MB of gathered KV per row (~0.75 TB/s effective with L2 reuse).

## Integration notes for the engine
* Per QSA layer allocate: kidx pool (4 KB per KV page), ring (2 KB per slot), qidx scratch [rows][512] bf16, sel [rows][512] int, score scratch
  (`q4s_select_scratch_bytes`, e.g. 256 rows at 200k = 51 MB) and attn partials scratch (`q4s_attn_scratch_bytes`).
* Order per layer: q/k/v + qk GEMMs -> `q4s_index_append` (before select; a row completes its own group when pos % 4 == 3) -> KV append (norm, rope, fp8) ->
  `q4s_select` -> `q4s_attn` -> o_proj. For rows with pos <= 2050 select/index scoring cost nothing (early exit); index_append must still run for every row.
* MTP rollback: rewinding by <= 4 positions needs nothing (ring of 8, keys of re-completed groups are overwritten). Prefix cache: snapshot ring slot (2 KB/layer);
  pool pages travel with the KV pages.
* MTP k >= 2 may reuse the previous step's `sel` (index_share): skip `q4s_select` for the later drafts (sel rows then must be per draft row; not implemented here).
* Not covered: bf16 K/V caches (q4s_attn requires e4m3 K and V), nq/nkv > 16 per kv head.

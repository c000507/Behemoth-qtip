# Prefill on the direct path (Devstral, TP=2, trn1.2xlarge)

Builder `tools/prefill_stream.py`, runner `tools/prefill_tp.py WORKDIR L T0
[--dbg]`, box-side f64 reference / inputs / checks `tools/prefill_prep.py`
(one 2176-token prompt; reference cached in /home/ubuntu/work/prefref).

## 1. What limits M (rows per graph) and what was built

| limit | value | consequence |
|---|---|---|
| row layout (weights-moving projections: PSUM result [M rows, 512] per bank, ACT copy partition = row) | M <= 128 | one graph = one 128-row block |
| SB with f32 activations in tile layout ([128, KT*M] = 20 KB per tensor at M = 128) | ~184 KB used at M = 128 (attention graph) | two row blocks per weight pass need bf16 activations or recomputation |
| decode builder (batch_stream) | rope PSUM M <= 25; per-row attention loop (each row against its own cache); gate/up for all of I resident | not a prefill: a new builder |
| PE stream (65,536) | 1.6k (attention, T0 = 0), 4.8k (T0 = 2048), 6.8k (MLP) per layer | not a limit: K layers per graph would fit |
| attention KV in SB (per kv head, f32) | T0 <= 2560 (CT <= 20 key tiles) | longer context: stream key tiles (not built) |

Per layer two graphs (both collective NEFFs, loaded in lockstep):

- **Attention half:** x rows -> x^T, rms1, per-row fp8 quant, qkv
  (weights-moving, one 3072-column group). Then rope: rot matmul plus C/S
  tables [128 d, 128 rows] broadcast over the tiles with a zero-stride
  pattern.
- **Causal attention per q head:** for each key tile of [KV cache T0 keys |
  this block], scores^T [128 keys, 128 queries] = LW(K^T tile) x q^T tile.
  The diagonal tile gets the additive causal mask. e = exp (no max
  subtraction, as in decode). The ones-matmul sums and PV accumulate over
  the key tiles in PSUM. o^T = PV / sums, which is already the o-proj input
  layout.
- **Rest of the attention half:** o-proj, all-reduce, h1 = x + o. Outputs:
  h1 rows and the block's new K^T / V rows (the cache append).
- **MLP half:** h1 rows -> rms2, quant. Then per 3072-column group of
  I: gate, up, silu*up, per-(row, group) fp8 quant, and the down partial
  (two 2560-column halves) accumulated in SB. Then all-reduce, y = h1 +
  down.

Approximations / differences from a full prefill:

1. **KV cache at T0 = 2048 comes from the f64 reference** (the same values a
   correct earlier prefill would hold), not from chaining our own 16 earlier
   blocks.
2. **MLP activation quant scale is per (row, 3072-column group)**, not per row:
   gate/up for all of I do not fit SB at 128 rows.
3. **Chunks larger than 128 rows are sequences of 128-row graphs** (one
   graph per block, T0 advancing by 128). Not built as single graphs (SB).
   Because a block's arithmetic depends only on its rows and the cache (key
   tiles in a fixed order), chunk 256 / 512 would be bit-identical to
   chunk 128 by construction. Not run: the chained-block KV append was not
   built.

## 2. Results (40 real layers, TP=2, 128-row block, 10 in-chain iterations)

| context offset T0 | 128-row block | tok/s (layers only) | per layer | attention graph | MLP graph |
|---|---|---|---|---|---|
| 0 | 98.5 / 100.4 ms (two runs) | **1,275-1,299** | 2.46-2.51 ms | 636-662 us | 1,826-1,848 us |
| 2048 | 107.1 ms | **1,195** | 2.68 ms | 844 us | 1,832 us |

Accuracy vs the f64 forward of the same 2176-token prompt:

| T0 | block rows y rel-L2 (mean / max) | last-row logits rel-L2 | top-1 / top-5 / top-10 (rows 127, 64, 0) | new K, V rel-L2 (layer 0 / layer 39) |
|---|---|---|---|---|
| 0 | 7.4e-2 / 0.40 (row 0 = position 0) | 3.5e-2 | ==,==,== / 5,4,3 / 9,10,9 | 0.9e-2, 1.7e-2 / 3.9e-2, 7.2e-2 |
| 2048 | 5.5e-2 / 9.7e-2 | 9.7e-2 | ==,==,== / 5,5,4 / 9,9,10 | 0.8e-2, 1.8e-2 / 2.9e-2, 5.6e-2 |

- **One layer:** y rel-L2 2.0e-2 (T0 = 0) and 1.75e-2 (T0 = 2048), logits
  top-10 10/10 at all three rows.
- **Stage-local check (`--dbg`):** the attention output equals numpy computed
  from the device's own q/k/v to <= 2.5e-6. The MLP down partial matches
  numpy from the device's h1 to 2e-2 (fp8 rounding ties).
- **Determinism:** ranks bit-identical; a re-run reproduces the 40-layer
  output bit for bit.
- **Row 0** (the first token, whose activations have the largest outliers)
  carries most of the T0 = 0 error. Its top-1 still matches.

## 3. Where the time goes (neuron-profile, 2-rank capture, rank 0)

| | attention graph (T0 = 0) | MLP graph |
|---|---|---|
| device exec time | 0.44 ms | 1.62 ms |
| measured in-chain | 0.66 ms | 1.85 ms |
| launch + host (difference) | ~0.22 ms | ~0.23 ms |
| PE (tensor engine) active | 0.148 ms | 0.920 ms (67.8 GFLOP -> 74 TFLOPS while active, 42 TFLOPS over the exec) |
| DMA active | 0.20 ms | 1.10 ms (257 MB HBM read -> 234 GB/s while active) |
| DVE / ACT active | 0.142 / 0.041 ms | 0.403 / 0.135 ms |
| all-reduce (2.6 MB f32) | 0.148 ms | 0.131 ms |
| power throttle | some | 12-19 % of the time at an 87.5 % utilisation limit |

Roofline per core per layer, 128 rows:
- **Weights:** 278 MB fp8 (Devstral 556 MB per layer over 2 cores).
- **Weight stream:** 278 MB at ~255 GB/s (the read ceiling) = 1.09 ms.
- **PE floor:** 71.2 GFLOP (2 x 128 x 278 M) at the profiler's peak of 91.75
  TFLOPS = 0.78 ms. The profiler's `peak_flops_bandwidth_ratio` of 223.8
  implies 91.75 TFLOPS against 410 GB/s.
- **Arithmetic intensity:** 2M FLOP per weight byte. The PE becomes the bound
  at M ~ 184 rows at the measured 255 GB/s (M ~ 112 at the nominal 410).
  At 128 rows per weight pass the layer is still weight-stream bound.

Measured device time is 2.06 ms (0.44 + 1.62) against a floor of
~1.1 ms. The losses:
- **PE idle between phases:** inside the MLP graph the PE is active only 57 %
  of the exec. It waits on the per-group silu / quant / down-accumulate
  chain (DVE 0.40 ms) and on weight chunks. Groups are not pipelined: gate
  and up of group g+1 could run while DVE finishes group g.
- **Two all-reduces of 2.6 MB:** 0.28 ms per layer, not overlapped.
- **Launch + host:** ~0.45 ms per layer for two graphs, i.e. 18 % of the
  in-chain 2.5 ms.
- **Attention graph:** small-op bound at 128 rows (rope, transposes,
  quant); the attention itself adds ~12 us per extra key tile (196 us for
  2048 keys).

## 4. Comparison with the serving engine (neuronx-cc + NKI, same model and cores)

From docs/neuron-nki-fusion.md 1b-1d:
- **Per layer:** 2.97 ms per 256-token chunk at short context (= 1.49 ms per
  128 rows; 48 TFLOPS per core). The MLP is 2.03-2.10 ms of it (61-64
  TFLOPS).
- **40 layers:** 112-172 ms per 256-token chunk, i.e. ~1.5-2.3k tok/s layers
  only. End to end: 1045-1538 tok/s prefill (TTFT 1.3-8.4 s for 1.4k-12k
  tokens), with 5-150 ms of host per chunk.
- **No other neuronx-cc prefill build** is in the repo; the engine's pre256
  buckets are the neuronx-cc prefill.

| | per layer per 128 rows | 40 layers, tok/s (layers only) |
|---|---|---|
| engine, short context | 1.49 ms | ~2,150-2,290 (112-119 ms per 256) |
| direct path, T0 = 0 | 2.46-2.51 ms | 1,275-1,299 |
| direct path, T0 = 2048 | 2.68 ms | 1,195 |

The engine is ~1.7x faster per token in prefill. It amortizes each weight
pass over 256 rows (compute-bound regime, MLP at 61-64 TFLOPS) and runs one
launch per layer. The direct path's decode advantage (one graph per K
layers, the in-graph collectives) is not yet applied here.

## 5. Next steps (estimated effect per 128 rows, 40 layers)

1. **One graph per layer, K layers per graph.** The instruction counts allow
   K ~ 7. This removes most of the ~0.45 ms/layer launch + host: ~ -18 ms per
   128-row block, toward ~1,550 tok/s.
2. **Pipeline the MLP groups** (gate/up of g+1 under the silu / quant /
   down-accumulate of g) and overlap the all-reduces with the next block's
   work. The PE is 57 % active.
3. **Two 128-row blocks per weight pass** (256 rows): the compute-bound
   regime, where the engine sits. Needs bf16 activations (SB) or
   block-interleaved projections.
4. **bf16 all-reduce** (exact on device): 2.6 -> 1.3 MB per all-reduce.
5. **Stream key tiles** for T0 > 2560; build the chained KV append (our
   own cache) and the chunk-size bit-consistency check.

## 6. Levers (measured after each; 40 layers, 128-row block, logits vs f64, bit-exact re-run)

| lever | T0 = 0 | T0 = 2048 | gain | notes |
|---|---|---|---|---|
| baseline: two graphs per layer | 98.5-100.4 ms, 1,275-1,299 tok/s | 107.1 ms, 1,195 tok/s | | |
| (1) one graph per layer, K = 5 layers per graph (`build_layers`, `prefill_tp.py --K=5`) | **76.5 ms, 1,673 tok/s** (1.91 ms/layer) | **85.1 ms, 1,505 tok/s** (2.13 ms/layer) | -22 ms (-23 %) / -22 ms (-21 %) | outputs bit-identical to the two-graph runs and across re-runs; same logits as section 2 |

(1) details:
- h1 never leaves SB: the MLP half reads the attention half's residual tiles,
  which removes one h1 rows transpose pair per layer, and layer l+1 reads y^T
  in place.
- The down-projection accumulator aliases the x-rows region, which is idle
  between the first input and the last output; that makes the merged layout
  fit (ring 12K x 4).
- PE instructions: 8.0k per layer at T0 = 0 and 11.3k at T0 = 2048, so
  K = 5 is 38.6k / 55.2k of the 65,536 stream.
- The two graphs per layer cost 2.52 ms at one layer; merged it is 2.04 ms,
  and 1.91 ms per layer at K = 5.
- Engine for reference: 1.49 ms per layer per 128 rows.
| (2) pipelined MLP (1536-column groups, double-buffered g/u/a8; g's tanh queued on ACT ahead of g+1's evacuations, g's quant transposes queued on PE behind g+1's matmuls) | **71.4 ms, 1,792 tok/s** (1.79 ms/layer) | **80.1 ms, 1,598 tok/s** (2.00 ms/layer) | -5.1 ms (-7 %) / -5.0 ms (-6 %) | re-run bit-exact. Quant granularity is finer (per row x 1536 columns), so numbers move by fp8 noise: mean y rel-L2 8.0e-2 (was 7.4e-2); row 127 top-1 flips (top-10 8/10), rows 0 / 64 keep top-1 |
| (3) two 128-row blocks per weight pass (256 rows) | not done | | | see below |
| (4) bf16 all-reduce | not done | | | see below |
| (5a) own KV append, chained blocks (`prefill_tp.py WORKDIR 40 0 --chain=4 --K=5`) | 512-token prompt (4 blocks at T0 = 0, 128, 256, 384) in **292 ms = 1,753 tok/s** | | no f64 cache | see below |
| (5b) key-tile streaming beyond T0 = 2560 | done with the fp8 cache: docs/neuron-fp8kv.md section 7 (T0 up to 16384; 1,768 / 1,548 / 1,130 / 827 tok/s at T0 0 / 2048 / 8192 / 16384) | | | see below |

Lever (2) notes:
- Ring size is not the bottleneck: at one layer, 8K x 4 / 8K x 6 / 12K x 4
  rings give 2.11 / 2.06 / 2.03 ms.
- The remaining PE idle is the per-group quantization tail. Its transposes,
  the reductions and the cast form a short PE -> ACT -> DVE -> ACT chain that
  the down projection of the same group must wait for.

Lever (5a): block b's attention reads blocks 0..b-1's new-K^T / new-V output
tensors as its cache, device resident (one DMA per cache tile per kv head).
- Accuracy per block vs f64 does not drift: y rel-L2 mean 8.0 / 7.5 / 7.0 /
  7.2e-2 for blocks 0..3; layer-39 K 3.4-4.1e-2 and V 6.0-7.2e-2;
  layer-0 K 0.8e-2 and V 1.7e-2.
- Ranks are identical. A re-run is bit-exact for every block's output and
  its K/V, and block 0 is bit-identical to the unchained T0 = 0 run.

The chunk-size check the lead asked for (128-row chunks vs 256-row passes
vs chunk-chained) needs (3), which does not exist. With only 128-row passes,
"chunk 256" is two chained 128-row blocks, i.e. (5a); it is deterministic
and bit-exact across runs.

Levers not done, and why:
- **(3) Two blocks per weight pass (256 rows).**
  - SB: the merged layout has 3.2 KB per partition free. A second block needs
    ~60-80 KB of additional working set (its x^T / residual, quant scratch,
    the fp8 activation tiles, its q/k/v and o tiles).
  - The fix is bf16 activations. Our DVE / ACT emitters have no verified
    bf16-input path yet (fp8 output casts only).
  - proj_rows also needs two stationary loads per weight chunk with 3-bank
    column groups.
  - Expected: the PE becomes the bound (71 GFLOP per 128 rows at the measured
    74 TFLOPS active rate = ~0.96 ms per block, against ~1.1 ms of weight
    stream per pass), so up to ~30 % per token. Multi-day.
- **(4) bf16 all-reduce.** The two 2.6 MB all-reduces take ~0.13-0.15 ms each
  per layer. bf16 halves the bytes: an estimated -0.13 ms/layer (~7 %).
  - It needs an f32 -> bf16 cast before (ACT output dtype, untested for
    bf16) and a bf16 -> f32 widening after (ACT/DVE input dtype or a
    dtype-converting DMA, both unverified).
  - It changes the numerics: the partials are rounded to bf16.
  - Deferred behind (3), which shares the bf16 path.
- **(5b) Key-tile streaming.** The per-kv-head cache region and the e tiles
  hold up to 20 key tiles (T0 <= 2560). Beyond that, the sums / PV PSUM
  accumulation must be split across chunks of key tiles (start / end flags
  per chunk) and e re-used per chunk. Not built.

Cumulative (40 layers, 128-row block, layers only):

| | T0 = 0 | T0 = 2048 |
|---|---|---|
| baseline (two graphs per layer) | 1,275-1,299 tok/s (2.46-2.51 ms/layer) | 1,195 tok/s (2.68) |
| + (1) merged, K = 5 | 1,673 (1.91) | 1,505 (2.13) |
| + (2) pipelined MLP | **1,792 (1.79)** | **1,598 (2.00)** |
| engine (neuronx-cc + NKI, 256-row chunks) | ~2,150-2,290 (1.49 ms per 128 rows) | |

## 7. Update (branch neff-prefill256): profile and speed round

The fp8-KV prefill (section 6 lever 5b, docs/neuron-fp8kv.md section 7) now runs 1,962 / 1,822 / 1,510 / 1,221 tok/s at T0 = 0 / 2048 /
8192 / 16384 (was 1,768 / 1,548 / 1,130 / 827). Profile of the 128-row layer (attention half 0.40 ms, MLP half 1.38 ms: PE 65 % active in the
MLP, weight DMA active 238 GB/s but idle ~25 % of the time), the dequantised-K/V attention with a 3-stage pipeline, the MLP stall fixes and
the reasons 256 rows per pass was not built: docs/neuron-fp8kv.md section 10.

## 8. Update (branch neff-prefill2): bf16 GEMM inputs, ACT column scales, split all-reduce send, rms split

Default prefill now 2,257 / 2,073 / 1,684 / 1,329 tok/s at T0 = 0 / 2048 / 8192 / 16384 (was 1,961 / 1,820 / 1,509 / 1,218 in the
same session; 2,350 / 2,149 / 1,734 / 1,354 with the opt-in bf16 all-reduce), and the logits error of prefill + decode against
the f32 reference over the same fp8 weights went from 0.130 to 0.034: docs/neuron-loop.md section 19 (profile, lever table,
accuracy, switches `PF_G16 / PF_AR16 / PF_CSA / PF_ARSPLIT / PF_RMSA`).

## 9. Update (branch neff-engine3): chunks of the engine's prompt are runs of the existing block graphs

The engine now runs a prompt as chunks of 128-512 tokens with a decode step in between (docs/neuron-engine-integration.md 3.4): a chunk is `run pb{b0} pb{b1}` of the serve plan, i.e. the same per-block NEFFs (T0 = 128 * block) reading the
earlier blocks' K / V from the one-row prefill cache (lever 5a above), so no graph changed. Measured on the device (whole prompt vs chunks of 1,024 / 512 / 256 / 128 tokens, prompts of 224-1,952 tokens): the last-token hidden state, the whole
KV cache after the hand-off and the following 17 tokens are bit-identical in all 20 runs, and the throughput is unchanged (1,386-1,574 tok/s including host input and the cache copy; 0.61 ms per token + ~14 ms per chunk).

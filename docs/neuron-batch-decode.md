# Batched decode on the direct path (Devstral, TP=2, trn1.2xlarge)

B independent sequences per decode step, both NeuronCores tensor parallel,
both all-reduces of every layer inside the graph, K layers per graph.
Builder `tools/batch_stream.py`, runner `tools/batch_tp.py WORKDIR B L K`,
box-side inputs / f64 references / checks `tools/batch_prep.py`. B = 1 is
the existing graph (`block_stream` tp_cc, M = 2 with a zero pad row).

## 1. What the batched graph does differently

| | B = 1 graph (block_stream) | batched graph (batch_stream, M = B rows) |
|---|---|---|
| projections | q/k/v and o transposed (weights stationary), MLP weights-moving | all weights-moving: activation [128 k, M] stationary, weights stream as the moving operand, PE work independent of M |
| PSUM | fixed per-projection regions (several hold [128, NT*M]; overflow above M ~ 3-4) | results in row layout [M, 512] per bank, transposed back to [128, M] tiles in waves through a staging bank; a bank tracker makes the PE wait for the last reader of a bank |
| fp8 activation scale | one scale (the pad row is zero) | one scale per row: pairwise max tree over tiles, transpose, free-axis max; 1/s_m broadcast with one zero-stride DVE op; dequant by s_m on the PSUM -> SB copy in row layout |
| attention | one sequence | per row: gather row b's q columns, K^T of row b's own cache (double-buffered SB slot, one DMA per row), scores / softmax / PV, scatter row b's output columns |
| weight / rms scales | [128, NT*M] tiles (replicated per row) | [128, NT] tiles broadcast with a zero-stride pattern |

All rows share one position (identical-length sequences, POS = 127,
S = 128). Per-row positions need per-row rope tables (`pack_tables` already
takes a position per row), masks and `sel` rows; not built.

## 2. One layer (Devstral layer 0, TP=2, K = 1)

| B | per layer | aggregate tok/s (one layer) | PE instr. | ring | SB free |
|---|---|---|---|---|---|
| 1 (old graph) | 1289 us | 776 | 9,973 | 32K x 4 | |
| 2 | 1309 us | 1,528 | 7,692 | 20K x 4 | 15.4 KB |
| 4 | 1363 us | 2,935 | 7,866 | 20K x 4 | 6.6 KB |
| 8 | 1368 us | 5,848 | 8,235 | 16K x 4 | 4.9 KB |
| 16 | 1572 us | 10,179 | 9,128 | 8K x 4 | 1.5 KB |
| 32 | does not fit SB | | | | |

Run-to-run the same graph sometimes lands in a slow mode (B=4: 1.36 vs 1.77
ms, B=2: 1.31 vs 1.86 ms; numbers identical); the table uses the fast mode,
which every 40-layer run showed. Cause not investigated.

## 3. Correctness and batch invariance

- Every stage of a debug run (`batch_tp.py ... --dbg`: SB regions dumped,
  checked box-side against numpy computed from the device's previous stage)
  matches to ~1e-7, except where the model's scale (divide by 232) and the
  device's (multiply by 1/232) differ by an ulp and flip fp8 codes.
- **Batch invariant, bitwise:** row r's output is bit-identical for B = 2,
  4, 8, 16, to rows with the same prompt inside the batch, and to the old
  B = 1 graph (block_stream, M = 2 with a pad row) - after 1 layer and after
  all 40. Ranks are bit-identical.
- Nothing in the graph mixes rows: per-row quantization scales, per-row
  attention, column-independent RMS sums (ones-matrix matmul per column),
  PE accumulation order independent of M, no pad rows. The one op that would
  break invariance is the B = 1 graph's single activation scale, which
  takes the max over all rows; it is per row here.
- Device bugs found on the way (each cost a run):
  - A strided TENSOR_REDUCE (`nisa.reduce(step=M)`) ignores its step, so the
    "per-row" maxima were maxima over neighbouring rows. The row with the
    larger max then saturated to E4M3 0x78 (inf/NaN on the PE). Replaced by
    a pairwise max tree over contiguous tile blocks.
  - A DMA's completion arrives as 16 separate +1s on its semaphore. With two
    rows' cache DMAs in flight on one semaphore, row 0's ">= 16" wait could
    pass on a mix of both, so row 0 intermittently read a half-loaded cache
    (6-10 % error on row 0 only, in about 2 of 3 runs). Fixed with one
    semaphore per KV slot. Rule: never wait for a partial count on a
    semaphore that has two DMAs in flight.
  - PSUM: the PE must not write p_pp into the bank the ACT reads p_pv from
    (status 1004).
  - ACT write-after-write: the k insert at POS now waits for the K^T copy.
  - DVE operands with zero strides broadcast correctly
    (`tools/pattern_probe.py`).

- **Odd B (fixed 2026-12-22).** Until then only even B ran: at odd M the PE transposes of `to_tiles` (row layout -> [128, M]
  tiles, fp32 mode 2) wrote M-column tiles at a stride of 4 M bytes, and the device loses columns of such odd-count / 4-mod-8
  writes (B = 5: columns 1, 3 of odd tiles and column 4 of every tile read back zero). Now the PSUM tiles are Mp = M + (M & 1)
  wide and the ACT copy compacts them with a 2-D pattern (even M: byte-identical streams). Every row is bitwise equal to its
  result at an even B for B = 3 .. 16 and 32 (docs/neuron-loop.md 20.11); `batch_stream.emit` refuses any graph with an odd-count
  or misaligned PE transpose. B = 1 is still not a batched graph (M >= 2): use B = 2 with an idle row.

## 4. Full model, 40 layers (K = 5 layers per graph, 8 launch pairs per step)

4 distinct prompts (row b = prompt b mod 4; prompt 0 = real_tp.py's), 128
real tokens each, f64 full-model reference per prompt. Layers only (final
norm, lm_head and sampling on the host, not timed); 20 in-chain iterations.

| B | step | aggregate tok/s | per stream tok/s | per layer |
|---|---|---|---|---|
| 1 (old graph, K=5) | 48.68 ms | 20.5 | 20.5 | 1217 us |
| 2 | 49.05 ms | 40.8 | 20.4 | 1226 us |
| 4 | 49.84 ms | 80.3 | 20.1 | 1246 us |
| 8 | 51.63 ms | 155.0 | 19.4 | 1291 us |
| 16 | 56.74 ms | **282.0** | 17.6 | 1418 us |

Logits vs f64 (identical at every B, because the rows are bit-identical):

| prompt | y rel-L2 | logits rel-L2 | top-1 | top-5 | top-10 |
|---|---|---|---|---|---|
| 0 | 5.88e-2 | 8.43e-2 | == | 5/5 | 9/10 |
| 1 | 4.84e-2 | 1.19e-1 | == | 5/5 | 10/10 |
| 2 | 4.77e-2 | 2.46e-2 | == | 5/5 | 9/10 |
| 3 | 4.48e-2 | 1.89e-2 | == | 4/5 | 10/10 |

So batching is close to free: B=16 costs 1.17x the B=1 step for 13.8x the
tokens. Per layer the marginal cost is ~1.5 us/row up to B=8 and
~16 us/row from 8 to 16.

Serving engine on the same model and cores (TP=2, neuronx-cc + NKI fused
attention, 128 pages; docs/neuron-nki-fusion.md, AGENTS.md): per layer
dec1 1.32, dec4 1.64, dec8 1.79, dec16 2.12-2.14 (wide kernel; 4.20 with
the old loop), dec32 2.9-3.1 ms. Our 1.23 / 1.25 / 1.29 / 1.42 ms are
7-34 % lower. Serving end to end at 16 rows: 90.0 ms per dec16 step,
137.6 tok/s incl. head and host. Our 282 tok/s is layers only; the
engine's lm_head graph costs 3.37 ms/step, which would put a full B=16 step
near 60 ms, ~265 tok/s.

## 5. Where it stops scaling

- **Weight stream vs compute.** The PE work per projection does not grow
  with B (the weights are the moving operand, M only widens the stationary
  tile), so the layer stays weight-stream bound (~1.15 ms of 252 MB fp8
  per core). The per-row costs are what grow:
  - the attention loop runs once per row: ~60 PE instructions and ~15
    DVE/ACT ops per row, serial;
  - each row's KV cache read (512 KB per layer per row at S = 128);
  - DVE/ACT elementwise work and the quantization broadcast, which scale
    with B;
  - transposes per tile of M columns.

  Up to B = 8 these hide under the weight stream (+74 us/layer over B=1);
  from 8 to 16 they add 16 us/row/layer. Linear extrapolation puts the
  crossover (per-row work = weight stream) around B ~ 70, but the limits
  below come first.
- **SBUF.** Activations are f32 [128, NT*M]; at B = 16 the weight ring is
  already down to 8K x 4 and 1.5 KB per partition is left. B = 32 needs:
  - region aliasing (g/u/a, the quantization scratch);
  - bf16 activations, or the MLP in column chunks;
  - and it hits the PSUM limit of the rope matmul (4 M RT <= 2 KB, M <= 25).
- **Instruction count (K).** PE instructions per layer: 7.7k (B=2), 7.9k
  (4), 8.2k (8), 9.1k (16), so K <= 8 at B <= 4 and K <= 7 at B = 16
  (65,536 per stream). The batched graph is smaller than the old B = 1
  graph (9.6k) because every projection is weights-moving. K does not have
  to drop with B up to 16. Per-row attention adds ~60 PE instructions per
  row per layer, so at B ~ 64 K would drop to ~5.
- **Collective payload.** Each all-reduce moves [128, KT*M] f32 = 20 KB
  per row (40 KB at B=2, 320 KB at B=16), two per layer. Not measured
  separately. At B = 16 it is at most a part of the 16 us/row/layer
  marginal. The pad-free row-0-only trick does not apply (all rows are
  real). bf16 all-reduce (exact on device, docs/neuron-collectives.md)
  would halve it.
- **Next steps:**
  - per-row positions (tables, mask, sel per row);
  - attention for all rows of a kv head in one PE pass instead of a
    per-row loop;
  - bf16 activations to reach B = 32;
  - the lm_head on device.

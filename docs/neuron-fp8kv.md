# fp8 KV cache and streamed attention on the direct path (Devstral, TP=2, trn1)

Branch `neff-fp8kv`. Builder `tools/batch_stream.py` (`Cfg(kv8=True, CH=...)`),
runner `tools/batch_tp.py WORKDIR B L K --kv8`, inputs / checks
`tools/batch_prep.py`. Device probe of the building blocks:
`tools/kv8_probe.py`.

## 0. Device facts this rests on (tools/kv8_probe.py, all exact or bf16-exact)

| probe | result |
|---|---|
| fp8 x fp8 scores: LW fp8 q [128 d, 16], MM fp8 K^T [128 d, 512], 4 accumulating pairs | rel err 1e-7 (f32 PSUM) |
| bf16 transpose: LW bf16 P [16, 128], MM bf16 identity [16, 16] | bit-exact |
| **mixed** LW bf16 [128 keys, 16] x MM **fp8** V [128 keys, 128 d] | exact (1e-7): the PE takes a bf16 stationary with an fp8 moving operand |
| LW bf16 x MM bf16 V (V = ACT fp8 -> bf16, in byte 0xAE) | exact |
| ACT exp(y * scale_ptr + bias_ptr) -> bf16 out | 99.96 % bf16-exact (LUT) |
| DVE reduce-add with a bf16 input (byte 32 = 6) | exact |
| DMA with a zero source stride (one HBM row -> 4 partitions) | exact |
| DVE TT fp8 x fp8 -> fp8 (byte 12 = 0xEE, 13 = 14) | exact |
| DMA SB -> HBM with 1-byte elements into an **input** tensor, read back after its semaphore | exact; the in-place append works |

So the query never needs fp8: scores run as bf16 q (stationary) x fp8 K^T
(moving), PV as bf16 probabilities (stationary) x fp8 V (moving). Neither
the q quantisation nor a V dequantisation pass exists.

## 1. Decode attention with an fp8 cache (batch_stream kv8)

Cache layout per core and layer (HBM, one tensor each, written in place):

| tensor | layout | bytes / token |
|---|---|---|
| K^T codes | [M rows][NKV][128 d][S] uint8 | 512 |
| V codes | [M][S][NKV * 128] uint8 | 512 |
| SK | [M][NKV][S] f32, scale = max\|k\|/224 per (token, head) | 16 |
| SV | [M][S][NKV] f32 | 16 |

1056 B per token per layer per core (was 4096 f32): 41.3 KB per token for
40 layers per core (was 160 KB), 3.88x less.

Per layer:
1. New token: k (roped) and v tiles [128 d, NKV*M] transposed to rows
   (partition = (head, row)), |x| max over d, scale = max/224, codes by one
   DVE op each (f32 -> fp8 out). 7 DMAs write the codes / scales at POS into
   the cache tensors (K^T column = 1-byte elements with stride S).
2. Per row, chunks of CH keys (0..POS), flat over rows, 2 chunk slots (one
   DMA semaphore each), loads of chunk i+2 issued after PV(i):
   - PE scores (heads on partitions): 4 x (LW bf16 qm_j [128 d, 16], MM fp8
     K^T_j [128 d, n]) accumulated -> PSUM [16, n]; qm_j = q masked to the 4
     q heads of kv head j (one DVE op per row, f32 x 0/1 -> bf16).
   - DVE y = scores * SK (SK broadcast to the 4 heads of each kv head by a
     zero-stride DMA), row max, running max m, bias -m; ACT alpha =
     exp(m_old - m), p = exp(y - m) -> bf16.
   - DVE l = l * alpha + sum(p); o *= alpha.
   - PE p^T per key tile (bf16 identity), DVE pm = p^T * SV * head mask
     (bf16), PE PV: 16 x (LW bf16 pm [keys, 16], MM fp8 V_j [keys, 128 d])
     accumulated -> PSUM [16 heads, 128 d]; DVE o += that.
   - Last chunk of the row: o / l, transpose to [128 d, 16], scatter into
     the o tiles.
   Pipelined: PE order S(i+1), T(i), PV(i); DVE A(i+1) before B(i) / C(i).
   No masks: POS fixes the chunk shapes (all rows share POS, as before).
3. The kv outputs of the f32 graph are gone (the graph appends itself).

Attention scratch aliases the projection row buffer (free between the qkv
and o projections), so SB use is about the same as the f32 graph's (ring
24K x 4 at B=2, 8K x 4 at B=16, as before).

## 2. Step 1 results: fp8 KV at S = 128 (40 layers, K = 5, 4 prompts)

Same prompts / f64 reference as docs/neuron-batch-decode.md (128 tokens, the
cache = the f64 reference K/V quantised on the host with the device's
convention; the new token is quantised and appended by the graph).

| prompt | y rel-L2 | logits rel-L2 | top-1 | top-5 | top-10 | ref top1-top2 gap | ours |
|---|---|---|---|---|---|---|---|
| 0 | 4.82e-2 | 2.94e-2 | == | 5/5 | 10/10 | 0.130 | 0.149 |
| 1 | 4.71e-2 | 5.90e-2 | == | 5/5 | 10/10 | 1.131 | 1.062 |
| 2 | 5.18e-2 | 7.97e-2 | == | 5/5 | 10/10 | 0.270 | 0.223 |
| 3 | 4.63e-2 | 2.90e-2 | **!=** | 4/5 | 10/10 | **0.053** | 0.060 (swapped) |

f32-KV baseline (same graph family): logits rel-L2 8.4 / 11.9 / 2.5 / 1.9e-2,
top-1 4/4, top-10 9,10,9,10. fp8 KV: logits rel-L2 within the baseline range
on all 4 (better on 0 and 1), top-10 10/10 on all 4 (better), y rel-L2 the
same 4.5-5.9e-2 band. Prompt 3's top-1 flip is a near-tie: the reference's
top-2 logits are 0.053 apart (logit scale ~10-20), ours 0.060 in the other
order; 3/4 strictly, the miss is inside the noise any fp8 path has.

- 1-layer stage check (batch_prep dbg, B=16): attention output o vs numpy
  on the same fp8 cache: rel err 5.5e-4 .. 1.3e-3 per row (bf16 p); every
  other stage unchanged.
- **Batch invariance holds bitwise**: kv8 rows identical for B = 2, 4, 16
  (and within the batch); ranks bit-identical.

Timing (layers only, 20 in-chain iterations):

| B | f32 KV (neuron-batch-decode) | fp8 KV v1 | fp8 KV v2 |
|---|---|---|---|
| 2 | 49.05 ms | | 51.10 ms (+4.2 %) |
| 4 | 49.84 ms | 52.36 ms (+5.1 %) | |
| 16 | 56.74 ms | 62.53 ms | 62.12 ms (+9.5 %) |

B = 1 has no batch graph (the PE rejects 1-row LW/MM geometries, M >= 2);
B = 2 is the nearest shape (the f32 B=1 graph is 48.68 ms).

At S = 128 the fp8 graph is slower: ~+65 us/layer fixed (new-token
quantisation, 7 append DMAs - 4 of them 1-byte-element K^T column writes -
and every chunk load of the layer waiting for them) plus ~5 us/row/layer
(the per-row chain PE -> DVE -> ACT -> PE -> DVE -> PE -> ACT). v2 cut the
DVE ops per row from ~19 (incl. VeChain carriers) to 6 and moved the
normalisation / scatter to ACT; that bought only 0.4 ms at B=16, so DVE issue
was not the limit - the cross-engine chain latency per row is.

**Device rule found:** letting chunk loads that do not touch POS start before
the layer's append DMAs complete (only the POS chunk waiting) fails as soon
as a row has >= 3 chunks (NRT_EXEC_SW_NQ_OVERFLOW 1204, or exec status
5 / 1200), even with the extra wait carried by a dummy DMA instead of a Pool
event slot. With every load waiting for the appends it is fine. Not
understood; the cost is one append latency per layer.

## 3. Step 2: key streaming with online softmax (decode)

The decode graph above already streams: the cache stays in HBM, chunks of
CH = 512 keys go through an SB ring of chunk slots, the PV result is
accumulated per chunk in PSUM and folded into o with the max/sum rescale.
`batch_tp.py ... --kv8 --ctx=N` builds S = N, POS = N - 1 with one cache per
rank shared by all layers (timing; filled by tiling the real 127-token
layer-0 cache; the f64 reference is for 128 tokens, so accuracy at long
context is checked per layer with `--dbg`).

Attention check vs numpy on the same fp8 cache (1 layer, B=2, `--dbg`):
o rel err per row 5.7e-4 / 7.4e-4 (rank 0) at ctx 1536 (3 chunks, the
rescale path), 7.9e-4 / 1.4e-3 at ctx 16384 (32 chunks).

What made streaming fast (1 layer, B=2, ctx 16384, us per layer incl. launch):

| version | us / layer | attention per row per layer |
|---|---|---|
| token-major V, K^T [NKV][128][S]; 2 slots, one DMA queue per slot | 3480 | ~1.07 ms (16 GB/s) |
| 3 queues per slot (K / V / scales), same layout | 4520 | slower |
| blocked layout (one 2 KB descriptor per partition per block), 2 slots x 1 queue | 2830 | |
| blocked, 2 slots x 3 queues | 2330 | |
| blocked, 3 slots x 2 queues | **1710** | ~0.18 ms (94 GB/s) |

The Pool engine expands each PSEUDO_DMA_DIRECT2D into descriptors, so the
cost is per descriptor (one per partition per contiguous run): the token-
major layout made 512 B / 16 B descriptors (~1,500 per chunk); the blocked
layout ~400. Splitting queues only pays once descriptors are large.
(Occasional "slow mode" runs: the same 16k graph measured 2.36 ms once,
1.71 ms three times.)

HBM layouts (per core, per layer; CHL = min(CH, S), whole blocks):
K^T [M][S/CHL][128 d][NKV][CHL] uint8, V [M][S/CHL][128 p][CHL/128][NKV*128]
uint8 (key = block*CHL + kt*128 + p), SV [M][S/CHL][128][CHL/128][NKV] f32,
SK [M][NKV][S] f32 (negated). Restriction: chunks are whole blocks, i.e.
POS + 1 must be a multiple of CHL (all rows share POS, as before); a general
POS needs a partial last block (more descriptors) - not built.

### Decode step at long context (40 layers, final layout, layers only)

| ctx | B=2 step | per-stream tok/s | attention / row / layer | B=16 step (K) | aggregate tok/s | attention / row / layer |
|---|---|---|---|---|---|---|
| 128 | 50.69 ms (K=5) | 19.7 | - | 55.97 ms (5) | 285.9 | - |
| 2048 | 52.06 ms | 19.2 | 17 us | 81.40 ms (5) | 196.5 | 40 us |
| 8192 | 57.45 ms | 17.4 | 85 us (99 GB/s) | 163.13 ms (2) | 98.1 | 167 us (50 GB/s) |
| 16384 | 64.73 ms | 15.4 | 175 us (96 GB/s) | 273.30 ms (1) | 58.5 | 333 us (51 GB/s) |

f32 KV comparison: impossible past S ~ 256 on this path (the f32 graph holds
each row's whole cache in SB: NKV*S*512 B per slot, 4 slots).
- B=16 runs with 2 chunk slots (SB is short at B=16: f32 activations), so
  half the streaming rate of B=2's 3 slots; and K drops to 2 / 1 at 8k / 16k
  (PE instructions per layer: 20k at 8k, 34k at 16k; 65,536 per stream), so
  16k B=16 also pays ~40 launch pairs.
- Long-context outputs are finite and rows with the same prompt are bitwise
  equal; accuracy vs the 128-token reference is meaningless there (tiled
  cache), the per-layer `--dbg` checks above are the accuracy evidence.
- Remaining per-row cost at short context: the chain S -> A -> exp -> T -> B
  -> PV -> C per chunk, one row at a time. A row-group variant (8 rows x 16
  heads on 128 partitions, PV as V-stationary into o^T) would cut it ~8x;
  not built.

## 4. KV pool next to the weights (tools/kv_pool_probe.py, core 0)

40 x 277,872,640 B weight tensors (10.35 GiB) + small per-layer tensors, then
64 MiB blocks until nrt_tensor_allocate fails: **89 blocks = 5.56 GiB** (the
90th fails, status 4). Bytes per token per core: fp8 42,240 (40 layers x
1,056), f32 163,840. Pool: **~141,000 tokens fp8 vs ~36,400 f32** (3.9x),
e.g. 8 x 16k or 34 x 4k sequences; minus whatever the serving loop adds
(the batch NEFFs, an on-device fp8 lm_head ~335 MB/core = ~8,300 tokens).

## 5. Overflow of the old exp without max subtraction (tools/score_max.py)

f64 forward of the 4 prompts (128 tokens) through 40 layers, largest
attention logit q.k/sqrt(D) per layer: 4.9 .. 12.5 (layer 0 12.5, layers
37-39 11.2-12.2; at the decode position <= 11.3). f32 / bf16 exp overflows
above 88.7, so the old graphs never came close on these prompts (e^12.5 =
2.7e5; the sum over 128 keys is far from 3.4e38). The running max matters
for long contexts and adversarial / attention-sink-heavy inputs, and it
costs nothing measurable here (the max is a min-reduce that runs anyway).
No real long-context prompts were run (the long caches are tiled), so the
"would have overflowed" count at 2k-16k is not measured: 0 cases found.

## 6. f32 audit (decode graph, batch_stream kv8)

| buffer | dtype now | role | status |
|---|---|---|---|
| PSUM (all matmuls) | f32 | accumulation | stays f32 |
| x, xT, h1, y (residual stream) | f32 | residual | stays f32 (emulation: bf16 residual flips top-1 2/4) |
| sq, xn, hn (rms) | f32 | normed inputs, quantised to fp8 right after | candidate bf16 (not done) |
| PT, PTr, t1, t2, rq (q/k/v, rope) | f32 | q feeds attention as bf16 (qm), k/v quantised to fp8 | candidate bf16 (not done) |
| scores y [16, CH] | f32 | exp input (SB) | small (16 partitions); kept |
| p, p^T x sv (pm), qm | **bf16** | attention | done |
| o (attention out, per head row) | f32 [16, 128] + o tiles [128, NQ*M] | quantised to fp8 for o-proj | candidate bf16 |
| K/V cache | **fp8** + f32 scales | | done |
| Po, dn -> all-reduce payload | f32; **bf16 with --ar16** | AR | see below |
| g, u, th (MLP) | f32 [128, FT*M] (largest: 3 x 4 KB/row) | quantised to fp8 for the down proj | candidate bf16: frees ~6 KB/row-of-M |
| absn, rowbuf | f32 scratch | quant / row layout | follow their producers |

Device facts for the conversions (all verified): ACT out bf16 RNE, ACT in
bf16 (byte 32 low nibble), DVE TT byte 12 = (in1 dtype << 4) | in0 dtype
(**tools/mixed_probe.py: 0xA6 = bf16 in0 + f32 in1, exact**), DVE TS byte
32/33, PE bf16 stationary with fp8 moving.

### bf16 all-reduce (`batch_tp ... --kv8 --ar16`), B=16, 40 layers, S=128

Step 55.97 ms (same as f32 AR: the AR is ~0.4 % of the step), payload
20 -> 10 KB per row per AR. Accuracy passes: logits rel-L2 9.3 / 3.2 / 2.3 /
1.7e-2, top-1 4/4, top-10 10/10 x4, rows bitwise equal within the batch,
ranks identical. Kept as an option (default off); it frees no SB as built
(arA/arB stay f32-sized), its value is the halved collective bytes for
larger B.

## 7. Prefill with the fp8 cache and key streaming (branch neff-fp8kv-prefill)

Builder `tools/prefill_kv8.py` (attention) hooked into `tools/prefill_stream.py` (`Cfg(kv8=True, S=cache capacity,
MR=cache rows written)`, `build_layers`), runners `tools/prefill8_tp.py`, box-side `tools/prefill_prep.py`
(prep8 / post8attn / prepchain8 / postchain8), handoff `tools/handoff_tp.py` (+ `batch_prep.py prep ... HANDDIR`,
`posthand`).

**Cache.** The prefill writes the decode kv8 layout (section 1, CHL = min(512, S)) for a single cache row, in place
into four per-layer input tensors (`kc8 vc8 sk8 sv8`, MR copies of the row for tests): K^T codes + V codes + negated
SK + SV. The new 128-row block is quantised on device (rows of k from the rope output by PE transposes, absmax / 224
per (token, head) on the DVE, K^T codes = k^T tile x broadcast of 1/sk by a one-hot PE matmul from the [4, 128]
scale row, V codes in row layout) and appended at T0 by 4 DMAs per layer. Nothing else leaves the graph (the f32 KN / VN
outputs are gone).

**Attention (queries on partitions).** Per (q head, chunk of <= 512 keys): PE scores [128 q, n] = bf16 q^T (stationary)
x fp8 K^T (moving); DVE y = scores x SKb (SK row broadcast over the 128 queries by a one-hot f32 matmul, ACT copy to SB);
running max as the min of the negated scores; ACT alpha = exp(nb_new - nb_old), p = exp(nb - y) -> bf16; PE bf16
transposes; DVE pm = p^T x SV (bf16); PE PV = bf16 pm (stationary) x fp8 V (moving) -> [128 q, 128 d]; l = l alpha + sum p,
o = o alpha + o_ps in SB (16 heads of state = 8 KB). Last chunk: o / l, PE transpose = the o-proj stationary tile.
Chunk order: the block's own keys first (from the SB codes, causal mask added to y), then the HBM chunks
(full 512-key blocks, then the partial block T0 % 512). Two SB chunk slots (4 DMAs each on one queue = one semaphore),
next load issued after the last head's PV of the slot's chunk. The whole thing lives in the xn / absn / rowbuf regions
that are dead during attention (0.9 KB of SB still free with the 12K x 4 weight ring, so no ring change).

Device facts / bugs found:
- A DVE op that reads what the previous DVE op wrote must be a chain op (carrier for the external wait). Using the
  waits-on-PE-only form for `o += o_ps` right after the `o *= alpha` rescale gave a race: errors of 1e-2..1e-1 at the
  heads that had an HBM chunk, fixed by the chain form (o rel err 1e-3 -> 3e-4..2e-3).
- The one-hot f32 matmul with 4 contraction rows (LW rows = 4) works and is accurate enough for the scale broadcast.

Attention check (1 layer, attention only, dbg o vs numpy on the device's own q and the cache the device holds incl. the
new block; heads max / mean):

| T0 | chunks | o rel err max / mean | new K / V vs f32 (fp8 error) |
|---|---|---|---|
| 0 | 1 (own block) | 1.9e-3 / 1.2e-3 | 2.6e-2 / 2.5e-2 |
| 128 | own + partial 128 | 2.0e-3 / 8.9e-4 | 2.6e-2 / 2.5e-2 |
| 640 | own + 512 + partial 128 | 2.0e-3 / 6.7e-4 | |
| 2048 | own + 4 x 512 | 1.8e-3 / 5.5e-4 | |
| 8192 | own + 16 x 512 | 2.0e-3 / 6.1e-4 | |

Accuracy vs the f64 forward of the same 2176-token prompt, 40 layers, TP=2, chained 128-row blocks with the prefill's
own fp8 cache (`prefill8_tp.py chain WORK 40 NB 5`; K = 5 layers per graph):

| blocks | y rel-L2 mean per block | last row of the last block: logits rel-L2 / top-1 / top-5 / top-10 | cache K / V rel-L2 layer 0 / layer 39 (vs f64) |
|---|---|---|---|
| 4 (512 tokens) | 8.0 / 7.8 / 7.2 / 7.0e-2 | 9.6e-2 / == / 4 / 9 | 2.7e-2, 2.8e-2 / 4.1e-2, 6.4e-2 |
| 16 (2048 tokens) | 8.0 .. 7.0 .. 8.7 / 10.0e-2 (block 15; one row 0.82) | 5.0e-2 / == / 5 / 10 (pos 2047) | 2.7e-2, 2.8e-2 / 4.4e-2, 6.7e-2 |

(The f32-KV chain of docs/neuron-prefill.md lever 5a: 8.0 / 7.5 / 7.0 / 7.2e-2 for the first 4 blocks: the same.)

**Prefill -> decode handoff** (`prefill8_tp.py chain /w 40 16 5 /home/ubuntu/work/handoff8`, then
`handoff_tp.py /w 40 5`): 16 chained blocks = positions 0..2047 (the last row, position 2047, is the decode token: its
cache slot is overwritten by the decode append), then the batch decode graph (B = 2 rows of the same prompt, S = 2048,
POS = 2047, kv8 chunks of 512) reading the prefill's own cache tensors. vs the f64 forward (row 2047):

| path | y rel-L2 | logits rel-L2 | top-1 | top-5 | top-10 | ref top1-top2 gap / ours |
|---|---|---|---|---|---|---|
| decode after prefill (this) | 6.8e-2 | **4.2e-2** | == | 5/5 | 10/10 | 0.295 / 0.522 |
| the prefill's own row 127 of block 15 | 7.2e-2 | 5.0e-2 | == | 5/5 | 10/10 | 0.295 / 0.552 |

Decode vs prefill rows: y rel-L2 5.4e-2, logits 2.7e-2. Ranks and both rows bit-identical. Decode step B = 2, S = 2048:
51.79 ms.

## 9. What is left (for a successor)

- Step 3 conversions not done: g/u/th, xn/hn, PT/rq, o tiles to bf16 (all
  device paths verified: section 6). g/u/th alone frees 3 x FT*M*2 B per
  partition (6 KB at B=16), enough for 3 chunk slots at B=16 (2x long-context
  streaming at B=16) and the first step toward B=32 (needs also the rope PSUM
  limit M <= 25 lifted). Each needs the 4-prompt 40-layer check (`batch_tp
  16 40 5 --kv8`).
- Prefill: key streaming beyond 2560 and fp8 KV in prefill_stream not
  started; the decode pieces (blocked fp8 layout, chunk slots, online
  softmax with the min-of-negated-scores trick, bf16 x fp8 PV) carry over;
  prefill's queries-on-partition layout needs the max per partition (free
  axis), which is the easy direction.
- Decode short-context cost: per-row chain latency; row groups (8 rows x 16
  heads on 128 partitions) would amortise it.
- General POS (partial last cache block) and per-row positions.

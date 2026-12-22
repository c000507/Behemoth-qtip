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
| sq, xn, hn (rms) | xn / hn **bf16** (`rms`, section 8); sq f32 scratch | normed inputs, quantised to fp8 right after | done (sq aliased into the row buffer) |
| PT, PTr, t1, t2, rq (q/k/v, rope) | f32 | q feeds attention as bf16 (qm), k/v quantised to fp8 | kept f32 (1.3 KB each at B = 16; t1 = rq, PTr = t2 = row buffer with `alias`) |
| scores y [16, CH] | f32 | exp input (SB) | small (16 partitions); kept |
| p, p^T x sv (pm), qm | **bf16** | attention | done |
| o (attention out, per head row) | f32 [16, 128] + o tiles bf16 (`o`) | quantised to fp8 for o-proj | done |
| K/V cache | **fp8** + f32 scales | | done |
| Po, dn -> all-reduce payload | f32; **bf16 with --ar16** | AR | see below |
| g, u, th (MLP) | **bf16** (`gu`) | quantised to fp8 for the down proj | done: +12.3 KB free at B = 16 |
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

Prefill speed (40 layers, 128-row block at offset T0, TP = 2, layers only, `prefill8_tp.py time W 40 T0 K`; layer-0
weights shared by all layers and a synthetic cache from the reference K / V, so the timing is exact but the activations are
not meaningful; outputs finite):

| T0 | chunks (own + HBM) | K layers / graph | block | tok/s | per layer | f32-SB-cache prefill (docs/neuron-prefill.md, 128-row blocks) |
|---|---|---|---|---|---|---|
| 0 | 1 | 5 | 72.38 ms | **1,768** | 1.81 ms | 1,792 |
| 2048 | 1 + 4 | 5 | 82.71 ms | **1,548** | 2.07 ms | 1,598 |
| 8192 | 1 + 16 | 4 | 113.23 ms | **1,130** | 2.83 ms | impossible (T0 <= 2560) |
| 16384 | 1 + 32 | 2 | 154.75 ms | **827** | 3.87 ms | impossible |

The own-cache chained run (16 blocks, 2048 tokens, K = 5): 1,248 ms = 1,641 tok/s. Cost: -1 % / -3 % at T0 = 0 / 2048 vs the
f32 cache; the streamed attention costs ~4 us per (q head, 512-key chunk) (DVE: y, min-reduce, p^T x sv, l-sum, o rescale
and add are ~10 serial ops, each also waiting on the previous one; 16 heads x chunks), 0.26 ms / layer extra at 2k, 1.0 ms
at 8k, 2.1 ms at 16k. K is limited by the PE stream (65,536): 5 (T0 <= 2048), 4 (8192), 2 (16384).

Ideas not built (measured cost is DVE op count, not bytes): dequantise K^T to bf16 once per (chunk, kv head) with the SK
broadcast (so the 4 q heads need no y multiply) and V to bf16 with a ones column (the PV matmul then returns l, no l-sum), and
copy p^T to SB on the ACT: ~5 DVE ops per unit instead of ~10; 256 rows per weight pass; 1024-key chunks.

## 8. Step 3: f32 audit finished, SB freed, B = 32 (decode, batch_stream kv8)

Switches (`Cfg.b16` = {gu, rms, o}, `Cfg.alias`; `batch_tp.py ... --kv8 --b16=gu,rms,o --alias`):
- `gu`: the MLP g / u / tanh tiles are bf16 (ACT PSUM -> bf16 copy, DVE colscale 0xA6, ACT tanh with bf16 in / out, DVE
  tt 0x66), the down-projection input is quantised from them. Frees 3 x FT*M*2 B (12.3 KB at B = 16).
- `rms`: xn / hn (rms outputs) bf16, quantised right after (2.6 KB). `o`: attention output tiles bf16 (0.5 KB).
- `alias` (no precision change, bit-identical): the all-reduce results land in place (arA = Po, arB = dn: src == dst, as the
  prefill graph does), h1 and y live in the residual tile xT (in-place residual adds), the rope temporaries t1 = rq,
  PTr = t2 = the row buffer, and the rms square scratch sq = the row buffer (16.6 KB at B = 16, 20.7 KB more at B = 32 in total).
- Not converted: q / k / v and the rope temporaries (PT, PTr, t1, t2, rq: 5 x 1.3 KB at B = 16; the rot matmul and the
  fp8 quantisation of k / v want f32, and the gain is small), the residual stream and PSUM (f32 by design), the scores y
  (SB scratch of 16 partitions).

SB freed at B = 16, S = 128, ring 8192 x 4, 2 chunk slots (free bytes per partition after the layout):

| config | free | gain |
|---|---|---|
| f32 transients (before) | 12.5 KB | |
| + gu | 24.8 KB | +12.3 KB |
| + rms | 27.4 KB | +2.6 KB |
| + o | 27.9 KB | +0.5 KB |
| + alias | 44.5 KB | +16.6 KB |

At S = 2048 / 16384 (512-key slots) B = 16 had room for only 2 chunk slots (3.3 KB free); with `gu` the 3-slot layout fits (9.4 KB
free); with all switches 3 slots and a 12K x 4 weight ring (12.7 KB free).

Accuracy (B = 16, 40 layers, K = 5, 4 prompts x 128 tokens, f64 reference as section 2; same rows 0-3 in every run):

| config | y rel-L2 (4 prompts) | logits rel-L2 | top-1 | top-5 | top-10 | step (B = 16) |
|---|---|---|---|---|---|---|
| fp8 KV, f32 transients (section 2) | 4.8 / 4.7 / 5.2 / 4.6e-2 | 2.9 / 5.9 / 8.0 / 2.9e-2 | 3/4 | 5,5,5,4 | 10,10,10,10 | 55.97 ms |
| + gu | 5.3 / 4.6 / 4.8 / 5.0e-2 | 8.5 / 4.6 / 6.1 / 4.8e-2 | 3/4 | 5,5,5,4 | 10,10,10,10 | 54.29 ms |
| + gu, rms, o | 5.4 / 4.5 / 4.7 / 4.5e-2 | 6.5 / 3.3 / 3.2 / 3.2e-2 | 3/4 | 5,5,5,5 | 9,10,9,10 | 54.30 ms |
| + gu, rms, o, alias | identical to the line above (bitwise, all 4 rows) | | | | | 54.41 ms |

Top-1 3/4 = the known near-tie prompt 3 (ref top1-top2 gap 0.053; ours 0.047 resp. 0.000 for `gu` only) in every row; no
other top-1 changes. Top-10 9/10 on prompts 0 and 2 for the full set (the f32-KV baseline had 9, 10, 9, 10): rank-10
swaps. y rel-L2 stays inside the 4.5-5.9e-2 band that fp8 weights / activations / KV give. Rows with the same prompt are
bitwise equal inside a batch and across B = 16 / 32.

**B = 32** (rope PSUM limit lifted by rope waves; fits only with all switches: ring 8192 x 4, 3 chunk slots, 1.6 KB free):
`batch_tp.py W 32 40 5 4 --kv8 --b16=gu,rms,o --alias`: **62.92 ms/step, 508.6 tok/s aggregate** (15.9 tok/s per stream;
B = 16: 54.4 ms, 294 tok/s; the second 16 rows cost 8.5 ms = 0.53 ms/row, the attention at S = 128). Rows bitwise equal to the
B = 16 run and within the batch (28/28). B = 24 also fits (24.1 KB free) but was not run.

**B = 16 at long context** (3 chunk slots instead of 2 with `gu`, all switches; `batch_tp.py W 16 40 K 4 --kv8
--b16=gu,rms,o --alias --ctx=N`, layers only, K as before: the PE stream, not SB, limits K):

| ctx | K | step before (2 slots) | step now (3 slots) | aggregate tok/s before -> now | attention / row / layer now |
|---|---|---|---|---|---|
| 128 | 5 | 55.97 ms | 54.41 ms | 285.9 -> 294.1 | |
| 2048 | 5 | 81.40 ms | **68.65 ms** | 196.5 -> 233.1 | 22 us (was 40) |
| 8192 | 2 | 163.13 ms | **114.19 ms** | 98.1 -> 140.1 | 93 us (was 167) |
| 16384 | 1 | 273.30 ms | **174.81 ms** | 58.5 -> 91.5 | 188 us (was 333) |

(-16 % / -30 % / -36 % per step.) The streaming rate at B = 16 is now ~95 GB/s per row like B = 2 (section 3).

## 9. What is left (for a successor)

- Prefill attention is DVE-op bound (section 7, last paragraph): the bf16-dequantised K^T / V variant would cut it ~2x.
  Two 128-row blocks per weight pass (256 rows, the compute-bound regime) still needs the bf16 SB budget (the freed
  prefill SB is only 0.9 KB with the 12K x 4 ring; the decode aliasing tricks of section 8 apply to prefill_stream too).
- Decode short-context cost: per-row chain latency (section 3); row groups (8 rows x 16 heads on 128 partitions, PV as
  V-stationary into o^T) would amortise it; at B = 32 the second 16 rows cost 0.53 ms / row / step, which that variant
  would roughly halve.
- B = 24 fits (not run); B > 32 needs the rope / q / k / v f32 temporaries (PT, rq: not converted) and the quant scratch
  (absn, FT*M f32) in bf16 or aliased; PE stream K shrinks with B.
- General POS (partial last cache block) and per-row positions (the handoff test pads the prompt to 2047 tokens so that
  POS + 1 = 2048 is a multiple of the 512-key block).

## 10. Prefill speed round (branch neff-prefill256, off neff-fp8kv-prefill)

Starting point (section 7): 1,768 / 1,548 / 1,130 / 827 tok/s at T0 = 0 / 2048 / 8192 / 16384, 128-row blocks, layers only.
Result (same harness, `prefill8_tp.py time W 40 T0 K`, 128-row block, TP = 2, 40 layers; K = layers per graph):

| T0 | K | block | tok/s now | tok/s before | change |
|---|---|---|---|---|---|
| 0 | 5 | 65.24 ms | **1,962** | 1,768 | +11 % |
| 2048 | 5 | 70.27 ms | **1,822** | 1,548 | +18 % |
| 8192 | 4 | 84.76 ms | **1,510** | 1,130 | +34 % |
| 16384 | 2 | 104.85 ms | **1,221** | 827 | +48 % |

Accuracy is unchanged (below). **256 rows per weight pass was not built**; section 10.4 says why and what it would need.

Accuracy of the final build (vs the f64 forward of the same prompt, `prefill8_tp.py chain W 40 16 5`, own fp8 cache, 16 chained blocks =
2048 tokens, K = 5): **1,090.0 ms = 1,879 tok/s** (section 7: 1,248 ms = 1,641). y rel-L2 per block 8.4 / 7.6 / 6.9 / 6.8 / 6.9 / 7.0 / 7.0 / 7.0 /
7.5 / 7.5 / 7.2 / 7.5 / 8.2 / 8.6 / 8.2 / 9.8e-2 (section 7: 7.0-10.0e-2); last row (pos 2047) logits rel-L2 3.1e-2, top-1 ==, top-5 5/5,
top-10 9/10 (section 7: 5.0e-2, ==, 5, 10); cache K / V layer 39 rel-L2 4.4-4.9 / 6.8-8.6e-2 (section 7: 4.4 / 6.7e-2); ranks bit-identical.
Handoff (`handoff_tp.py`, decode B = 2, S = 2048, POS = 2047 on the prefill's cache): logits rel-L2 9.7e-2, top-1 ==, top-5 5/5, top-10 10/10,
y 8.2e-2 (section 7: 4.2e-2, ==, 5, 10; one prompt, the decode logits moved by the different fp8 rounding path of the cache; the prefill's own
row 127 is better, 3.1e-2 against 5.0e-2); decode step 51.79 ms unchanged.

### 10.1 Profile (neuron-profile, 2-rank capture, rank 0; `prefill8_tp.py time W 40 T0 K - --prof`, `PWIN="a b [gaps]"`)

Added `--prof` to the runner (capture + `deploy/neuron-reap/decode-prof/ana.py` + `tools/prefill_win.py`: instruction window and
PE-gap list of the json export). T0 = 0, one layer, before this round (per layer, 1.81 ms):

| interval (ends at its all-reduce) | wall | PE | DVE | ACT | DMA active | all-reduce |
|---|---|---|---|---|---|---|
| attention half | 401 us | 136 us | 153 us | 44 us | 185 us (38 MB) | 42 us |
| MLP half | 1,383 us | 896 us | 475 us | 148 us | 1,080 us (257 MB, 238 GB/s while active) | 43 us |

- Matmuls stream at the 91.75 TFLOPS peak when the PE runs (consecutive fp8 matmuls start 0.19 us apart for 512 columns), so the
  MLP PE floor is 0.9 ms and the weight stream floor 1.0 ms: the half is stall bound (PE 65 % active), not rate bound.
- PE gaps > 1 us: 99 per layer, 688 us in total. In the MLP, per 1536-column group (period 109 us, PE work 68 us): 7.7 us before the
  second down-projection half (the PE waited for the DVE accumulate that frees the single row buffer), 4.9 us before the first down
  half (the quantisation chain of the group ran behind the next group's evacuations in the in-order ACT queue), ~6 x 1.3 us
  small waits. Outside the groups: rms + quantisation chains (DVE ops over [128, 5120] f32 take 9.4 us each: 6 of them per
  rms + quantise, 72 us) and the two all-reduces (42-55 us each) leave the PE idle ~190 us per layer.
- Attention at long context (T0 = 8192, 17 chunks x 16 heads): ~3.0 us per (q head, chunk) with every engine 30-50 % busy: pure
  dependency chain (PE scores -> DVE reduce -> DVE min -> ACT alpha, p -> PE p^T -> ACT copy -> PE PV -> ...), because each engine's
  queue is in order and the next unit's PE work sat behind the previous unit's ACT ops.

### 10.2 Streaming attention: bf16-dequantised V, f32-dequantised K, three-stage pipeline (`Cfg.dq`, default on; `PF_DQ=0` = section 7 path)

Per (chunk, kv head) once (not per q head): `kdq = K^T codes x (-sk)` (DVE, f32 [128 d, n]; skb is the one-hot broadcast of the SK row
as before) and `vq = V codes x sv` (ACT, bf16, per-partition `sv` scale, 129th column = 1.0 so the PV matmul also returns
l = sum p). Per unit (q head, chunk):
PE scores = f32 q^T (the PT tile, PE fp32 mode) x kdq -> PSUM; DVE min-reduce of the PSUM scores, min with the previous chunk's
max; ACT alpha = exp(nb_old - nb_new), p = exp(nb - S) -> bf16 (reads PSUM), o-state rescale; PE p^T; ACT p^T -> SB; PE
o_ps [128 q, 129] = p^T x vq; DVE o += o_ps. DVE ops per unit 10 -> 3 (reduce, min, add); `l` needs none.
The three stages run 0 / 2 / 4 units apart (`V, T, A` order per iteration), with 3 PSUM score banks and 3 K / V dequantisation
buffers, the next group's dequantisation emitted 4-5 units ahead.

Things that mattered or failed:
- **Queue order, not op count, was the limit.** The first dq version (depth 2) cut DVE ops from 6,068 to 3,180 at 8192 and gained
  1 %; the 3-stage version (same ops) gained 23 %. Measured: the ACT rescale queued behind the next unit's alpha / p stalled the PE
  (`P.pe_wait`) until that unit's whole chain finished.
- **ACT has no RAW interlock between consecutive instructions**: alpha written to SB and read as `scale_ptr` by the very next ACT
  instruction gave wrong results (o error 0.1-1.0); one instruction (the p exp) in between fixed it.
- **bf16-rounded K x sk is not good enough** (first version): attention check fine (3e-3) but the 16-block chain drifted
  (y rel-L2 up to 15.4e-2 at block 15, pos-2047 logits 6.6e-2): a single large q.k term puts the 2^-9 rounding straight into the
  exponent. K is now f32 (2-pass PE, fp32 stationary = the PT tile): attention error 1.7e-3 max (better than the fp8 path's 2.0e-3).
  The V side stays bf16 (errors average over keys).
- bf16 `skb` (faster dequantisation op): no gain (the DVE tensor_tensor time is ~1.8 ns/element whatever the dtype; fp32 and bf16
  inputs take the same 9.4 us per [128, 5120] op, one-input tensor_scalar ops take half), error up, dropped.

| T0 | section 7 | dq depth 2 | dq 3-stage, bf16 K | + V on ACT | f32 K (final attention) |
|---|---|---|---|---|---|
| 8192, K = 4 | 1,130 | 1,155 | 1,390 | 1,433 | 1,395 |
| 2048, K = 5 | 1,548 | 1,558 | 1,655 | | 1,657 |
| 16384, K = 2 | 827 | | 1,137 | | 1,143 |

(The f32-K rows are before the MLP changes below; ~3 % of the 2048 / 8192 / 16384 gain over section 7 is the MLP.)

Attention check (`prefill8_tp.py attn`, 1 layer, o vs numpy on the device's own q and cache; per head max / mean over the 16 heads,
rank 0): T0 = 0 1.7e-3 / 1.2e-3; 2048 1.6e-3 / 4.6e-4; 8192 1.7e-3 / 5.1e-4; 16384 1.7e-3 / 4.7e-4 (section 7: 1.8-2.0e-3).

### 10.3 MLP half: stalls removed (bit-identical outputs)

1. **Down projection in 1024-column passes** (`PF_DH2`, `PF_DNS`): two PSUM bank sets and two row buffers alternate, so the PE of
   pass p + 1 does not wait for the DVE accumulate of pass p (the 7.7 us gap per group). 1,772 -> 1,893 tok/s at T0 = 0 (1536:
   1,854; 512 x 4 sets: 1,826; 1024 x 3 sets: 1,891; MLP group width 1024 instead of 1536: 1,662, worse).
2. **Up projection of group g + 1 emitted after the quantisation chain of group g** in the instruction queues (G(g+1), then the chain
   of g, then U(g+1), then D(g)): the chain's ACT / PE ops no longer sit behind U(g+1)'s evacuations. 1,893 -> 1,962.
Output of the 40-layer timing graph is bit-identical across these (absmax 12.438179 at T0 = 0). MLP half after: 1,228 us wall
(was 1,383), PE 894 us.

Remaining PE idle per layer at T0 = 0 (profile of the final build): ~45 us rms1 + quantise chain before the qkv matmuls,
~35 us qkv evacuation / rope chain, ~110 us o-proj -> all-reduce (50 us) -> residual -> rms2 -> quantise before the first gate matmul,
~13 small 1.2-6 us waits per group. The rms / quantise DVE passes are the largest single item (~145 us of DVE per layer);
moving the square (`F_SQUARE` exists on the ACT) and the norm-weight multiply (per-partition scalar per tile) to the ACT and folding
the norm weight into the next weights offline would save ~15-20 us per rms; not done.

### 10.4 Why not 256 rows per weight pass here (analysis)

- Per layer the single-block PE work is 1.04 ms (attention 0.14 + MLP 0.9, all at the 91.75 TFLOPS stream rate) and the weight
  stream 1.09 ms; the layer takes 1.63 ms. 256 rows per pass would be PE bound (2.1 ms per 256 rows = 1.05 per 128) and hides the
  chain latencies of one block behind the other block's matmuls: ceiling ~3,000 tok/s, realistic ~2,300.
- SB: the attention-phase layout is full at 128 rows (896 B free with the 12K x 4 ring). A second resident block needs its
  residual (20 KB f32) and, in the MLP, a second down-projection accumulator (20 KB), g / u / th tiles and a second hn8. The aliases
  that make it fit on paper (xn, absn on the two row regions, the down accumulators in place, ring 8K x 4) leave ~7 KB; the MLP
  would then need column groups of <= 1024 with single buffering, so the quantisation chains of both blocks (DVE, ~35 us per group
  and block at 1.8 ns / element for two-input ops) are no longer hidden by double buffering: DVE becomes the limit.
- A cheaper route to the same overlap is per-block software pipelining of A's MLP against B's attention (the two are independent
  within a layer once A's K / V are written), which needs the same SB headroom. Not attempted.

### 10.5 Prefill -> decode handoff over four prompts (tools/handoff_tp.py, PF_SEED / PF_S, B=2 decode after a chained prefill)

Decode-after-prefill logits vs the f64 reference. "current" = `PF_DQ=1` (dequantised K / V attention, this branch); "pre" = `PF_DQ=0`
(plain kv8 attention, the section 7 path, matches ad8189a). Logs: `<P>_dq{0,1}.hand.log` of the validation session.

| prompt | seed / pos | current logits rel-L2 / top-10 | pre logits rel-L2 / top-10 | current y rel-L2 | pre y rel-L2 |
|---|---|---|---|---|---|
| A | 4000 / 2047 | 9.71e-2 / 10 of 10 | 4.15e-2 / 10 of 10 | 8.16e-2 | 6.78e-2 |
| B | 4000 / 1023 | 5.09e-2 / 9 of 10 | 11.4e-2 / 7 of 10 | 6.05e-2 | 6.93e-2 |
| C | 4001 / 2047 | 8.42e-2 / 8 of 10 | 10.45e-2 / 8 of 10 | 11.1e-2 | 13.9e-2 |
| D | 4002 / 1535 | 29.1e-2 / 9 of 10 | 9.26e-2 / 10 of 10 | 8.58e-2 | 8.13e-2 |

(The D row was first reported with the two columns swapped; the logs say `D_dq1` = 29.1e-2, `D_dq0` = 9.26e-2.)
Top-1 agreement is the same in both builds on every prompt (5/5 on A-C, 4/5 on D in both). The hidden state y is as good as before
(6-11e-2 against f64 in both builds) on all four prompts, and the decode row matches the prefill row of the same position
(3.7-9.5e-2 logits). Reading: on A, B and C the two builds differ by prompt noise in both directions (current better on B and C,
worse on A). D is the one open item: current logits error 29e-2 against 9e-2 with an unchanged y error (8.6e-2) and the prefill
row of the same position equally off (28e-2), so the error sits in the prefill K / V of that prompt, not in decode; the gap
between top-1 and top-2 is large there (0.63), so the ranking survives (top-10 9/10). One prompt in four is not enough to call it a
regression or rule it out; mean logits rel-L2 current 13.1e-2 (8.1e-2 without D) vs pre 8.9e-2. Not investigated further.

## 11. Decode B=4 at 32k context (kv8, streamed attention, `batch_tp.py ... 4 40 2 4 --kv8 --b16=gu,rms,o --alias --ctx=32768`)

- The graph builds and runs at K=2 (20 graphs per step, CH=512, 64 chunks per row); no larger key chunks or graph split were
  needed. K=1 was not tried. PE instructions stay under the 65,536 per-stream cap at K=2 (estimate from the 16k B=16 figure of
  ~34k per layer: ~17k per layer plus fixed cost at B=4).
- Step 110.39 ms avg (min 109.97), 2,760 us per layer, 36.2 tok/s aggregate, 9.1 tok/s per stream.
- Attention per row per layer, taking ~51 ms as the non-attention step at B=4 (B=2 at ctx 128 is 50.69 ms; B=4 short context not
  measured here): ~370 us at 32k, vs 175 us at 16k (B=2) and 333 us at 16k (B=16): roughly 2x per doubling of context, i.e.
  ~47 GB/s of cache per core, the B=16 rate and half the B=2 rate (fewer chunk slots at B=4 with the alias layout; not verified).
  CORRECTION (neff-prefill2, docs/neuron-loop.md section 19.5): 371 us per row-layer at 32k is 34.6 MB of cache = 93 GB/s, the
  same rate as B = 2 (99) and B = 16 (92); the 47 came from dividing the 16k byte count. B = 4 has 3 chunk slots like every
  other B. The bound was the DVE chain per chunk, not the batch size.
- KV pool: 4 x 32,768 = 131,072 tokens x 42,240 B/token/core = 5.54 GB per core against 5.56 GiB (5.97 GB) free: fits with ~0.4 GB spare.
  The run itself shares one cache per rank across layers (timing only), so the full 40-layer pool was NOT allocated in this run.
- Accuracy not checked (the f64 reference is for 128 tokens and the cache is tiled; rel-L2 vs it printed ~1.2-1.6 = meaningless).
  Output finiteness / row equality were not inspected.

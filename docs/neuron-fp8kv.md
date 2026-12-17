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

# KV-cache / activation / probability dtypes (direct path, Devstral)

## A. What the direct path uses today

The KV cache is **f32** everywhere:
- decode `block_stream` / `batch_stream` take Kc / Vc as f32 [NKV*S, D];
- prefill reads and writes f32 K^T / V tiles (`prefill_stream`: kcT / vc,
  kn / vn outputs);
- activations and the residual stream are f32 in SB, with PSUM f32.

Bytes per token per core (TP=2: 4 kv heads x D 128 x K+V x 4 B): **4 KB per
layer, 160 KB per token for 40 layers.**
- At 16k context that is 64 MB of KV reads per layer per core for one
  sequence, +23 % on top of the 278 MB weight stream.
- At B = 16 x 16k it is 42 GB per core, which cannot fit the 16 GB of HBM
  (weights take 11.1 GB).

## B-D. Accuracy probe (`tools/dtype_probe.py`, box-side numpy, no device)

**Method.** A 40-layer emulation of the device's decode numerics: fp8 E4M3
weights with per-column scales and per-row activation scale max/232. It uses
the same 4 prompts and the same per-layer f64 KV caches as
`batch_tp.py` (tools/batch_prep.py cache). One change at a time. The base
variant lands at y rel-L2 3.7-5.0e-2, against the device's 4.5-5.9e-2.

| variant | y rel-L2 (4 prompts) | logits rel-L2 | top-1 == | top-5 | KV rel error |
|---|---|---|---|---|---|
| base (device numerics, f32 KV / activations / p) | 5.0 / 4.2 / 4.6 / 3.7e-2 | 5.2 / 8.5 / 3.5 / 1.6e-2 | 4/4 | 5,4,5,5 | 0 |
| **kv8**: K, V fp8 E4M3, scale per (token, head) = max/224; q fp8 per head (fp8 q x fp8 K) | 5.0 / 5.4 / 4.6 / 5.0e-2 | 3.2 / 7.9 / 2.5 / 2.8e-2 | **4/4** | 4,5,5,5 | K 2.5e-2, V 2.4e-2 (layers 0 and 39) |
| kvbf16 | 4.4 / 4.5 / 4.1 / 4.0e-2 | 3.5 / 7.5 / 2.1 / 1.8e-2 | 4/4 | 4,4,5,5 | 1.7e-3 |
| act16: every activation incl. the residual stream in bf16 (PSUM f32) | 4.6 / 5.1 / 4.0 / 4.4e-2 | 9.6 / 11.8 / 2.2 / 3.2e-2 | **2/4** | 5,4,5,4 | 0 |
| p8: attention probabilities fp8 (scale per head max/224) before PV | 5.1 / 4.5 / 4.6 / 3.7e-2 | 12.3 / 6.2 / 4.4 / 3.5e-2 | 4/4 | 5,4,5,5 | 0 |
| res8 (negative control): residual stream fp8 | 13.1 / 12.1 / 9.8 / 12.7e-2 | 14.8 / 8.7 / 6.8 / 7.1e-2 | 2/4 | 4,4,5,5 | 0 |

### Reading

- **fp8 KV (B) costs nothing measurable** on top of the fp8 weight / activation
  noise: the logits error moves up or down within the base's prompt-to-prompt
  spread, and top-1 holds on 4/4. Per-element KV error is 2.5 %.
  - Gain: 4x fewer KV bytes (1 KB per token per layer per core plus
    per-(token, head) scales).
  - At 16k context: the KV share of the stream falls from +23 % to +6 % per
    layer.
  - At B = 16 x 16k: 10.5 GB instead of 42 GB, so it fits.
  - On chip: 4x more cache tiles per SB region, so prefill could keep
    ~80 key tiles (T0 ~ 10k) before needing key streaming.
  - The PE runs fp8 at the bf16 rate on trn1, so score / PV compute does not
    get faster. The prefill per-key-tile cost (~12 us, mostly ACT exp and
    small PE groups) would barely change; only its DMA part shrinks.
  - **Recommendation: adopt fp8 KV.**
- **Timings for B are not measured.** Decode at 2k / 16k context needs key-tile
  streaming in the decode builder: batch_stream holds all keys of a row in SB,
  sized for S = 128. That and the fp8 score / PV emitters (P8) are the next
  build steps.
- **bf16 activations (C), as tested (including the residual stream), cost
  real accuracy:** top-1 flips on 2 of 4 prompts and logits error rises up to
  1.2e-1.
  - Recommendation: keep the residual stream (x / h1 / y) in f32 and use bf16
    only for transient tiles (normed inputs, q/k/v, g/u/a), which are
    quantized to fp8 right after anyway. That split is not probed separately
    yet.
  - What it buys: activation tiles [128, KT*M] go from 20 KB to 10 KB per
    tensor at M = 128.
  - In the merged prefill layout that frees ~50-60 KB of SB (of 3 KB free
    today), enough for 2 row blocks per weight pass (256 rows, the engine's
    regime).
  - Decode B = 32 overflowed SB by ~60 KB at f32 and fits with bf16
    transients.
- **fp8 probabilities into PV (D): borderline.** Top-1 holds on 4/4, but
  prompt 0's logits error doubles (5.2e-2 -> 1.2e-1). Not clearly inside the
  fp8-noise range with a per-head scale; not recommended without a finer
  (per key tile) scale. It would save nothing on trn1 anyway (PV at the bf16
  rate).
- **fp8 residual stream (negative control)** is clearly outside the noise:
  y error 2.5x the base, and top-1 flips on 2 of 4.

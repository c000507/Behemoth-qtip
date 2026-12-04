// Qwen4 PLE (per-layer n-gram embedding) device kernels. Math: docs/QWEN4_MODEL_MATH.md section 6.
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

namespace behemoth {
// emb[t][i] = bf16(e4m3(fp8[t][i]) * scale)   (n = rows * 2048)
void q4_ple_dequant(const uint8_t *fp8, float scale, long n, uint16_t *emb, hipStream_t st);
// Per token (key [T][8192] / val [T][2048] fp32 from the key_proj / value_proj GEMMs, r = hc residual bf16 [T][8192]):
//   kn = rms1p(key per stream; 1 + norm_key), qn = rms1p(r per stream; 1 + norm_query), s = sum(kn*qn) / sqrt(2048) per stream,
//   gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6))), gv[s] = bf16(gate * val)  (-> gv [T][8192]),
//   hist row row_off + t = bf16(rms1p(gv; 1 + norm_conv))   (hist: [9 + T][8192], rows 0..8 = history of the previous tokens)
void q4_ple_gate(const float *key, const float *val, const uint16_t *r, const uint16_t *norm_key, const uint16_t *norm_query,
                 const uint16_t *norm_conv, int T, uint16_t *gv, uint16_t *hist, int row_off, hipStream_t st);
// Decode (one token per row b, rows of distinct slots): r[b][c] += gv + silu(conv) with the taps t-9 / t-6 / t-3 from the slot's ring
// hslots[slots[b]] ([9][8192], row 8 = previous token) and tap t = gvn[b]; then the ring shifts and takes gvn[b].
void q4_ple_decode(const uint16_t *conv_w, const uint16_t *gv, const uint16_t *gvn, uint16_t *hslots, const int *slots, int B, uint16_t *r,
                   hipStream_t st);
// r[t][c] = bf16(r + gv + silu(sum_k w[c][k] * hist[9 + t - 3 * (3 - k)][c]))  (conv1d weight [8192][4], dilation 3)
void q4_ple_conv_add(const uint16_t *conv_w, const uint16_t *gv, const uint16_t *hist, int T, uint16_t *r, hipStream_t st);
// next history = rows T .. T + 8 of hist (the last 9 rows of [history; new rows]) -> hnext [9][8192]
void q4_ple_hist_next(const uint16_t *hist, int T, uint16_t *hnext, hipStream_t st);
}  // namespace behemoth

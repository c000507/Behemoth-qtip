#pragma once
// Qwen3.5 runtime host-side kernel launchers (src/qwen_kernels.hip).
#include "gpu.hpp"
#include "qtip.hpp"
#include "qwen_rope_map.hpp"
#include <cstddef>
#include <cstdint>

namespace behemoth {

// Paged KV cache of one full-attention layer: pool rows [n_pages * 64][nkv][hd]. A tensor whose scale
// pointer is null is bf16; otherwise it is OCP e4m3 bytes with one fp32 scale per (pool row, kv head)
// (value = e4m3 * scale, scale = amax(row of the head) / 448, written by the K/V append kernels).
struct QKvCache {
    void *k = nullptr, *v = nullptr;
    float *ks = nullptr, *vs = nullptr;
    bool k8() const { return ks != nullptr; }
    bool v8() const { return vs != nullptr; }
};

// In-place row Hadamard on X (rows x n, row stride ld): hadU (transpose = false) / hadUt.
// Supports n = K * P with P a power of two <= 1024 and K in {1, 12, 20, 28}.
void q_hadamard_rows(float *X, long rows, int n, long ld, bool transpose, hipStream_t s);
// u = bf16(hadUt(SU (.) x')), x' = bf16(x * rsqrt(mean(x²)+eps) * (1+norm)) when norm non-null.
void q_input_transform(const uint16_t *x, long rows, int ldx, const uint16_t *norm, float eps,
                       const float *su, int n, uint16_t *u, int ldu, hipStream_t s);
// out = bf16(bf16(z * sv))
void q_sv_cast(const float *z, const float *sv, uint16_t *out, long rows, int n, long ldz,
               hipStream_t s);
// out[r][ldo + c] = z[r][ldz + c] * sv[c] (f32; for the delta-layer z assembly)
void q_sv_cast_f32(const float *z, const float *sv, float *out, long rows, int n, long ldz, int ldo,
                   hipStream_t s);
// zero-centred rmsnorm in place on bf16 rows: x = bf16(x*rsqrt(mean(x²)+eps)*(1+w))
void q_zc_norm(uint16_t *x, long rows, int n, const uint16_t *w, float eps, hipStream_t s);
// state = bf16(state + bf16(z * sv))
void q_sv_add(const float *z, const float *sv, uint16_t *state, long rows, int n, long ldz, int lds,
              hipStream_t s);
// h = bf16(silu(g) * u), g = bf16(zg * svg), u = bf16(zu * svu); z/zu row stride ld
void q_gateup(const float *zg, const float *zu, const float *svg, const float *svu, uint16_t *h,
              long rows, int F, long ld, hipStream_t s);
// state[r][:] = embed[tokens[r]]
void q_embed_gather(const uint16_t *embed, const int *tokens, uint16_t *state, long rows, int H,
                    hipStream_t s);
// out = sum_s partial[s] (slices x n -> n)
void q_sum_slices(const float *partial, int slices, size_t n, float *out, hipStream_t s);

// Gated full attention (single sequence): in-place zc-norm + partial rope on q/k (positions pos0+r),
// raw gate extraction, k/v append to the bf16 caches [maxctx][nkv][hd].
void q_qk_norm_rope(uint16_t *q, uint16_t *k, uint16_t *v, uint16_t *G, uint16_t *kc, uint16_t *vc,
                    int rows, int pos0, int nq, int nkv, int hd, int rot, float theta,
                    const uint16_t *q_norm, const uint16_t *k_norm, float eps, hipStream_t s,
                    const int *pt = nullptr);  // pt: page table of the sequence (64-token pages)
void q_qk_norm_rope(uint16_t *q, uint16_t *k, uint16_t *v, uint16_t *G, const QKvCache &kv, int rows, int pos0,
                    int nq, int nkv, int hd, int rot, float theta, const uint16_t *q_norm, const uint16_t *k_norm,
                    float eps, hipStream_t s, const int *pt = nullptr, int slot = 0, QRopeMap rm = {});
// out[r][h*hd+d] = softmax(q·K/sqrt(hd)) · V, gated by sigmoid(G); one block per (row, head).
void q_attn(const uint16_t *q, const uint16_t *kc, const uint16_t *vc, const uint16_t *G,
            uint16_t *out, int rows, int pos0, int nq, int nkv, int hd, float scale, hipStream_t s);
void q_attn(const uint16_t *q, const QKvCache &kv, const uint16_t *G, uint16_t *out, int rows, int pos0, int nq,
            int nkv, int hd, float scale, hipStream_t s);
// One Gated DeltaNet step at row t of a T-row chunk (single sequence): qkvz rows [T][conv_dim+value_dim+2nv].
// pos0 = absolute position of row 0: the conv ring is indexed by the absolute position (pos0 + t) so
// the causal conv window carries across chunks / decode steps.
void q_delta_step(const float *qkvz, const uint16_t *conv_w, const uint16_t *dn_norm, const float *a_dt,
                  float *ring, float *S, uint16_t *out, int T, int t, int pos0, int conv_dim, int value_dim,
                  int kd, int vd, int nk, int nv, int K, float eps, hipStream_t s);

// ------------------------------------------------------------------ MoE (softmax top-k renorm routing)
// Deterministic softmax -> top-k (ties to the lowest index) -> renormalise, one block per row,
// matching the CPU reference. rlog: f32 [rows][E]; wts: f32 [rows][k]; ids: i32 [rows][k];
// cnt: i32 [E] += 1 per routed pair (pre-zeroed).
void q_moe_route(const float *rlog, int rows, int E, int k, float *wts, int *ids, int *cnt, hipStream_t s);
// base: i32 [E] = exclusive scan of cnt (single block).
void q_moe_scan(const int *cnt, int *base, int E, hipStream_t s);
// Re-runs the selection and places each (row, w) into [base[e], base[e]+cnt[e]) via atomicAdd on
// run (pre-zeroed). slot_tok: i32 [rows*k]; slot_w: f32 [rows*k].
void q_moe_route_fill(const float *rlog, int rows, int E, int k, const int *base, int *run, int *slot_tok,
                      float *slot_w, hipStream_t s);
// dst[i][c] = bf16(src[slot_tok[i]][c]); src rows have stride n. i < nslots.
void q_moe_gather(const uint16_t *src, int n, const int *slot_tok, uint16_t *dst, int nslots,
                  hipStream_t s);
// y[tok[i]][c] += slot_w[i] * z[i][c] * sv[c]; y f32 [rows][n], z f32 [nslots][n] (row stride n).
void q_moe_scatter_sv_add(float *y, const float *z, const float *sv, const int *slot_tok,
                          const float *slot_w, int nslots, int n, hipStream_t s);
// state[r][:] = bf16(state[r][:] + y[r][:]); state bf16, y f32, rows x n.
void q_moe_residual_add(uint16_t *state, const float *y, long rows, int n, hipStream_t s);
// dst[r][col0 + c] = src[r][c]; f32 row-block scatter (assembling bf16-linear qkvz rows).
void q_scatter_f32(float *dst, int ldd, int col0, const float *src, int lds, long rows, int cols,
                   hipStream_t s);
// state[r][:] = bf16(state[r][:] + g[r] * z[r][c] * sv[c]); g = sigmoid(sg[r]) when sg non-null
// else 1. z f32 [rows][n] (row stride n); shared-expert epilogue.
void q_moe_sv_add_gated(const float *z, const float *sv, const float *sg, uint16_t *state, long rows,
                        int n, hipStream_t s);

// FP8 E4M3 weights w [m][n] with 128x128 block scales ws f32 [ceil(m/128)][ceil(n/128)]
// (HF `weight_scale_inv`, multiplied on dequant). y[r][j] = sum_d x[r][d] * w[j][d] * ws[...]
// (fp32 out, row stride ldy), bandwidth-bound GEMV for small row counts.
void q_fp8_gemv(const uint8_t *w, const float *ws, int m, int n, const uint16_t *x, int ldx, int rows,
                float *y, int ldy, hipStream_t s);
// out bf16 [m][n] = dequantised weights (prefill: dequant + bf16 GEMM).
void q_fp8_dequant(const uint8_t *w, const float *ws, int m, int n, uint16_t *out, hipStream_t s);

// Split-K (flash-decoding style) gated attention, same contract as q_attn (hd 256, GQA group
// nq/nkv in {1,2,4,6,8}); scratch f32 of at least q_attn_split_scratch(rows, ...) floats.
size_t q_attn_split_scratch(int rows, int nq, int nkv, int hd, int max_len);
void q_attn_split(const uint16_t *q, const uint16_t *kc, const uint16_t *vc, const uint16_t *G,
                  uint16_t *out, int rows, int pos0, int nq, int nkv, int hd, float scale, float *scratch,
                  size_t scratch_floats, hipStream_t s, const int *pt = nullptr);
void q_attn_split(const uint16_t *q, const QKvCache &kv, const uint16_t *G, uint16_t *out, int rows, int pos0, int nq,
                  int nkv, int hd, float scale, float *scratch, size_t scratch_floats, hipStream_t s,
                  const int *pt = nullptr);

// Whole-chunk Gated DeltaNet (same math as T calls of q_delta_step): causal conv of all T rows
// (conv_scratch f32 [T][conv_dim]), ring update, then one kernel per v-head over the T tokens with
// the state in registers. kd == vd == 128.
void q_delta_chunk(const float *qkvz, const uint16_t *conv_w, const uint16_t *dn_norm, const float *a_dt,
                   float *ring, float *S, uint16_t *out, float *conv_scratch, int T, int pos0, int conv_dim,
                   int value_dim, int kd, int vd, int nk, int nv, int K, float eps, hipStream_t s);

// state = bf16(state + (a + b)) (tensor-parallel reduction of two rank partials, fixed order so
// every rank computes identical bits).
void q_residual_add2(uint16_t *state, const float *a, const float *b, long rows, int n, hipStream_t s);

// dst rows = zc-norm(src rows) (out of place).
void q_zc_norm_to(uint16_t *dst, const uint16_t *src, long rows, int n, const uint16_t *w, float eps,
                  hipStream_t s);
// y[r][j] = sum_d x[r][d] * w[j][d], bf16 weights [m][n], rows <= 8 (decode GEMV, fp32 out).
void q_bf16_gemv(const uint16_t *w, int m, int n, const uint16_t *x, int ldx, int rows, float *y, int ldy,
                 hipStream_t s);
// element copy kernel (src may be peer-device memory with P2P access enabled)
void q_copy_u16(uint16_t *dst, const uint16_t *src, long n, hipStream_t s);

}  // namespace behemoth

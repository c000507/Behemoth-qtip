#pragma once
// Qwen3.5 batched-serving kernels (src/qwen_batch.hip): W8A8 FP8 WMMA GEMMs (gfx12) with dynamic
// per-token x 128-column activation scales, paged KV gated attention, per-slot Gated DeltaNet decode
// step, device-flag tensor-parallel all-reduce through pinned host memory, top-k candidates.
#include "gpu.hpp"
#include "qwen_kernels.hpp"
#include "qwen_rope_map.hpp"
#include <cstddef>
#include <cstdint>

namespace behemoth {

// ------------------------------------------------------------------ FP8 activations
// q[r][c] = e4m3(x[r][c] / s[r][c/128]), s = amax(block) / 448 (1 when the block is zero).
// x bf16 rows (row stride ldx), n % 128 == 0; q row stride n, s row stride n/128.
void q_act_quant(const uint16_t *x, int ldx, int rows, int n, uint8_t *q, float *s, hipStream_t st);
// Fused zero-centred rmsnorm (h = bf16(x * rsqrt(mean(x^2)+eps) * (1+w))) + q_act_quant(h).
void q_norm_quant(const uint16_t *x, int rows, int n, const uint16_t *w, float eps, uint16_t *h, uint8_t *q, float *s,
                  hipStream_t st);
// Same from f32 rows.
void q_act_quant_f32(const float *x, int ldx, int rows, int n, uint8_t *q, float *s, hipStream_t st);

// ------------------------------------------------------------------ W8A8 GEMMs
// y[r][j] = sum_k (q[r][k] * xs[r][k/128]) * (w[j][k] * ws[j/128][k/128])   (fp32 out, row stride ldy)
// w: e4m3 [m][n], ws: f32 [m/128][n/128] (m, n multiples of 128).
// Decode-sized (rows <= 64): split-K with deterministic partials. The number of K splits depends on
// (m, n) only, so every row's result is independent of the batch size (batch invariance).
int q_w8a8_splits(int m, int n);
size_t q_w8a8_small_scratch(int m, int n, int rows);  // floats of partials (0 when one split)
// x8/xs must hold ceil16(rows) readable rows. partial: q_w8a8_small_scratch floats (or null if 0).
void q_w8a8_small(const uint8_t *w, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int rows,
                  float *y, int ldy, float *partial, hipStream_t st);
// Same, but the partials are only written (no reduction): for q_splitk_reduce_push consumers.
// Prefill-sized GEMM (128x128 tiles); x8/xs: rows readable rows.
void q_w8a8_gateup(const uint8_t *w, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int rows,
                   uint16_t *gu, int ldo, hipStream_t st);  // fused [gate|up] GEMM + silu(gate) * up epilogue (bf16 out)
void q_w8a8_big_bf16(const uint8_t *w, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int rows,
                     uint16_t *yb, int ldy, hipStream_t st);  // q_w8a8_big with bf16(acc) output
void q_ar_seq_add(unsigned *seq, unsigned k, hipStream_t st);  // *seq += k (device exchange counter)
void q_f32_to_bf16(const float *x, uint16_t *y, long n, hipStream_t st);  // y = bf16(x), x not modified
// state += own + peer (as q_ar_add_bf16) fused with the next zero-centred rmsnorm + fp8 quantisation (as q_norm_quant); n <= 8192
void q_ar_add_norm_quant(uint16_t *state, const uint16_t *own, const uint16_t *peer, int rank, int rows, int n, const uint16_t *w,
                         float eps, uint16_t *h, uint8_t *q, float *s, hipStream_t st);
void q_ar_add_bf16(uint16_t *state, const uint16_t *own, const uint16_t *peer, long n, int rank, hipStream_t st);
void q_w8a8_big(const uint8_t *w, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int rows,
                float *y, int ldy, hipStream_t st);
// Picks small (rows <= 64) or big.
void q_w8a8(const uint8_t *w, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int rows,
            float *y, int ldy, float *partial, hipStream_t st);

// ------------------------------------------------------------------ W4A8 GEMMs (NVFP4 weights, fp8 activations)
// y[r][j] = gs[j/128] * sum_k (q[r][k] * xs[r][k/128]) * (e2m1[j][k] * e4m3 sc[j][k/16])
// w4: "tile16" repack (q_w4_repack of the checkpoint's [m][n/2] bytes + [m][n/16] e4m3 scales: weights and scales of 16 rows x
// 128 columns in one contiguous 1152-byte chunk, m * n * 0.5625 bytes in all), gs: f32 [m/128] (m, n multiples of 128).
// Decode-sized (rows <= 64) uses the q_w8a8 split-K rule (q_w8a8_small_scratch partials).
// Default kernels (v2): the e2m1 x e4m3-scale product is rounded to e4m3 in the dequantisation (e4m3(c * s / 8), rms weight error
// 2.1% of |w|, bit-exact against round_e4m3 on the host); QWEN_W4_EXACT=1 (and the _exact entry points): per-window fp32 rescale
// of the WMMA result, product exact.
int q_w4a8_splits(int m, int n);  // K splits of the decode kernels (partials: q_w4a8_small_scratch floats; may exceed the q_w8a8 rule)
size_t q_w4a8_small_scratch(int m, int n, int rows);
void q_w4_repack(const uint8_t *packed, const uint8_t *scales, uint8_t *out, int m, int n, hipStream_t st);
void q_w4a8_small(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows, float *y,
                  int ldy, float *partial, hipStream_t st);
void q_w4a8_big(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows, float *y,
                int ldy, hipStream_t st);
void q_w4a8(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows, float *y, int ldy,
            float *partial, hipStream_t st);
void q_w4a8_small_exact(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows,
                        float *y, int ldy, float *partial, hipStream_t st);
void q_w4a8_big_exact(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows, float *y,
                      int ldy, hipStream_t st);
// v2 epilogues (prefill): bf16(acc) output / silu(gate) * up (m % 256), like the W8A8 ones
void q_w4a8_big_bf16(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows,
                     uint16_t *yb, int ldy, hipStream_t st);
void q_w4a8_gateup(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows,
                   uint16_t *gu, int ldo, hipStream_t st);

// bf16 weights [m][n] GEMV for any row count (weights shared through L2 across row groups);
// deterministic per row (same order for every batch size).
void q_wmma_peak(float *out, int blocks, int iters, hipStream_t st);  // fp8 WMMA register-only throughput probe
void q_ba_wmma(const uint16_t *w, int n, const uint16_t *x, int ldx, int rows, float *y, int ldy, hipStream_t st);  // 48-feature b|a, bf16 WMMA
void q_bf16_gemv_any(const uint16_t *w, int m, int n, const uint16_t *x, int ldx, int rows, float *y, int ldy,
                     hipStream_t st);
// fp32 -> fp8 128x128 block quantisation of a bf16 [m][n] matrix (load time; m padded to 128 rows of
// zeros by the caller when needed). ws [ceil(m/128)][n/128].
void q_quant_weight_bf16(const uint16_t *w, int m, int n, uint8_t *w8, float *ws, hipStream_t st);

}  // namespace behemoth

namespace behemoth {
// ------------------------------------------------------------------ TP all-reduce via host memory
// Host slots: nslot slots of slot_bytes at hbase (pinned, coherent, mapped); flags: 16 unsigned per
// slot (one cache line). seq / ctr: device counters (one pair per rank, zero-initialised).
// n: float count (multiple of 4). Push: writes the rank's partial (bf16: rounded; the pull rounds its own copy).
// n32_rows (device int, optional): the first *n32_rows rows of `row` elements travel as fp32, the rest as bf16
// (mixed decode pass: decode rows exact, fed prompt rows bf16 as in a prefill pass); both sides pass the same
void q_ar_push(float *part, long n, void *hbase, long slot_bytes, bool bf16, unsigned *hflag, const unsigned *seq,
               unsigned *ctr, int nslot, hipStream_t st, const int *n32_rows = nullptr, int row = 0);
// Pull: waits for the peer's flag, state = bf16(state + (p0 + p1)), advances seq.
void q_ar_pull_add(uint16_t *state, const float *own, const void *peer_hbase, long slot_bytes, bool bf16, long n,
                   int rank, const unsigned *peer_flag, unsigned *seq, unsigned *ctr, int nslot, hipStream_t st,
                   const int *n32_rows = nullptr, int row = 0);

// DMA variant of the pull: wait kernel (spins on the peer flag of exchange *seq), the caller copies
// the peer slot to device memory (hipMemcpyAsync), then the add (advances seq).
void q_ar_round_bf16(float *part, void *dst, long n, hipStream_t st);  // DMA push: bf16 copy + round own
void q_ar_flag(unsigned *hflag, const unsigned *seq, int nslot, hipStream_t st);  // raise flag of exchange *seq
// pipelined prefill push: elements [off, off + n) of the partial as bf16 into the round's slot, then raise
// piece flag `piece` (slot word 4 + piece; the peer waits with q_ar_wait(peer_flags + 4 + piece, ...))
void q_ar_push_piece(const float *part, long off, long n, void *hbase, long slot_bytes, unsigned *hflag,
                     const unsigned *seq, unsigned *ctr, int nslot, int piece, hipStream_t st);
// Qwen4 exchange: bf16 partial [n] -> this rank's host slot (+flag); peer's slot -> dst (waits for the flag, advances the round).
// n % 8 == 0. ctr: the push counter (ar_ctr + 1) / pull counter (ar_ctr + 2).
void q_ar_push_b16(const uint16_t *part, long n, void *hbase, long slot_bytes, unsigned *hflag, const unsigned *seq, unsigned *ctr,
                   int nslot, hipStream_t st);
void q_ar_pull_copy(uint16_t *dst, const void *peer_hbase, long slot_bytes, long n, const unsigned *peer_flag, unsigned *seq,
                    unsigned *ctr, int nslot, hipStream_t st);
void q_ar_wait(const unsigned *peer_flag, const unsigned *seq, int nslot, hipStream_t st);
// same with an explicit round number s (slot s % nslot, flag value s + 1): rounds overlapped with compute
void q_ar_flag_s(unsigned *hflag, unsigned s, int nslot, hipStream_t st);
void q_ar_wait_s(const unsigned *peer_flag, unsigned s, int nslot, hipStream_t st);
void q_ar_add_local(uint16_t *state, const float *own, const void *peer_dev, bool bf16, long n, int rank, unsigned *seq,
                    unsigned *ctr, hipStream_t st);

// Whole-chunk Gated DeltaNet v2 (kd == vd == 128), same math / contract as q_delta_chunk; modifies
// the qkvz b|a columns in place (beta / decay). conv scratch f32 [T][conv_dim].
// DeltaNet output gate activation of the whole-chunk (q_delta_chunk2) and batched decode / verify (q_delta_b, q_delta_bt)
// kernels: silu (default; Qwen3.5 / 3.8) or sigmoid (Qwen4). Process-wide; set before launching / capturing.
void q_delta_gate_sigmoid(bool on);
void q_dseq_nq(int nq);  // threads per state column of the prefill DeltaNet scan (2 | 4 | 8); default env QWEN_DSEQ_NQ
void q_delta_chunk2(float *qkvz, const uint16_t *conv_w, const uint16_t *dn_norm, const float *a_dt, float *ring,
                    float *S, uint16_t *out, float *conv, int T, int pos0, int conv_dim, int value_dim, int nk, int nv,
                    int K, float eps, hipStream_t st);
}  // namespace behemoth

namespace behemoth {
// ------------------------------------------------------------------ batched decode
// meta = [tokens | slots | positions] (3 x bmax ints); ptab [slots][maxpages] (64-token pages).
// Gated attention input z f32 [B][Wf]: per q head [q hd | gate hd], then k (nkv*hd), v (nkv*hd).
void q_rope_b(const float *z, int Wf, uint16_t *qout, uint16_t *G, uint16_t *kc, uint16_t *vc, const int *meta, int bmax,
              int B, const int *ptab, int maxpages, int nq, int nkv, int hd, int rot, float theta, const uint16_t *q_norm,
              const uint16_t *k_norm, float eps, hipStream_t st, QRopeMap rm = {});
void q_rope_b(const float *z, int Wf, uint16_t *qout, uint16_t *G, const QKvCache &kv, const int *meta, int bmax, int B,
              const int *ptab, int maxpages, int nq, int nkv, int hd, int rot, float theta, const uint16_t *q_norm,
              const uint16_t *k_norm, float eps, hipStream_t st, QRopeMap rm = {});
size_t q_attn_b_scratch(int bmax, int nq, int max_context);
void q_attn_b(const uint16_t *q, const uint16_t *kc, const uint16_t *vc, const uint16_t *G, uint16_t *out,
              const int *meta, int bmax, int B, const int *ptab, int maxpages, int nq, int nkv, int max_context,
              float scale, float *scratch, hipStream_t st);
void q_attn_b(const uint16_t *q, const QKvCache &kv, const uint16_t *G, uint16_t *out, const int *meta, int bmax, int B,
              const int *ptab, int maxpages, int nq, int nkv, int max_context, float scale, float *scratch,
              hipStream_t st);
// B = groups of T rows of one sequence (consecutive positions, one slot; rows s*T + j): e4m3 K + V caches
// read each K/V tile once per sequence (bf16 WMMA; per-row result independent of T). Other caches /
// q_attn_b_impl(1) / QWEN_ATTN_V1: per-row fp32 kernel (q_attn_b_v1).
// Variable groups (mixed passes, T ignored): grp1 / grp2 [ngrp] = first row | rows << 16 (0: unused entry), one
// slot per group; grp1 groups have rows * (nq / nkv) <= 16, grp2 <= 32; either may be null.
void q_attn_bt(const uint16_t *q, const QKvCache &kv, const uint16_t *G, uint16_t *out, const int *meta, int bmax, int B,
               int T, const int *ptab, int maxpages, int nq, int nkv, int max_context, float scale, float *scratch,
               hipStream_t st, const int *grp1 = nullptr, const int *grp2 = nullptr, int ngrp = 0);
void q_attn_b_v1(const uint16_t *q, const QKvCache &kv, const uint16_t *G, uint16_t *out, const int *meta, int bmax,
                 int B, const int *ptab, int maxpages, int nq, int nkv, int max_context, float scale, float *scratch,
                 hipStream_t st);
void q_attn_b_impl(int v);  // 0: auto (grouped WMMA for e4m3), 1: per-row fp32 kernel
void q_attn_b_split(int s);  // q_attn_bt keys per split (default 1024, QWEN_ATTN_SPLIT); set before any launch
// meta rows used by the decode kernels (QwenStage, NMETA x bmax ints): 0 tokens, 1 slots, 2 positions,
// 3 DeltaNet state index (physical S entry), 4 snapshot S index (q_delta_bt), 5 / 6 spare (row maps).
// One DeltaNet step per row; ring [entries][conv_dim][K] and S [entries][nv][128][128] (f32), both by
// state entry meta[3*bmax + b].
void q_delta_b(const float *qkvz, const uint16_t *conv_w, const uint16_t *dn_norm, const float *a_dt, float *ring, float *S,
               uint16_t *out, const int *meta, int bmax, int B, int conv_dim, int value_dim, int nk, int nv, int K,
               float eps, hipStream_t st);
// T consecutive DeltaNet steps per sequence (rows g*T + t, t < T, one slot, consecutive positions):
// bit-identical to T q_delta_b steps. The state + conv ring after step t < T-1 go to entry
// meta[4*bmax + g*T + t] (speculative verify snapshots), the final ones back to meta[3*bmax + g*T].
// cv: f32 [nseq*T][conv_dim]. A snapshot entry < 0 is skipped (prompt rows of a mixed pass). grp (mixed
// passes, T ignored): [nseq] = first row | rows << 16 (0: unused entry), any number of rows per group.
void q_delta_bt(const float *qkvz, const uint16_t *conv_w, const uint16_t *dn_norm, const float *a_dt, float *ring, float *S,
                uint16_t *out, float *cv, const int *meta, int bmax, int nseq, int T, int conv_dim, int value_dim, int nk,
                int nv, int K, float eps, hipStream_t st, const int *grp = nullptr);
// dst[idx[r]][:] = src[r][:] (bf16 rows of n)
void q_rows_scatter(const uint16_t *src, int n, const int *idx, uint16_t *dst, int rows, hipStream_t st);
// Top-K (unsorted, K <= 64) of each row of logits [rows][V]; ids offset by voff.
void q_topk(const float *logits, int rows, int V, int K, int voff, float *oval, int *oid, int ostride, hipStream_t st);
// Same candidate set, rows < 32 split into segments (two launches; sv / si: q_topk_scratch(K) entries).
int q_topk_scratch(int K);
void q_topk(const float *logits, int rows, int V, int K, int voff, float *oval, int *oid, int ostride, float *sv, int *si,
            hipStream_t st);
}  // namespace behemoth

namespace behemoth {
// Causal gated attention of `rows` consecutive positions pos0.. of one sequence (prefill), bf16 WMMA
// flash attention. Same contract as q_attn_split: q bf16 [rows][nq][2*hd] (q | gate), paged bf16 KV
// (pt: page table, 64-token pages; null: contiguous), out bf16 [rows][nq*hd]. hd 256.
void q_flash_prefill(const uint16_t *q, const uint16_t *kc, const uint16_t *vc, const uint16_t *G, uint16_t *out,
                     int rows, int pos0, int nq, int nkv, int hd, float scale, const int *pt, hipStream_t st);
void q_flash_prefill(const uint16_t *q, const QKvCache &kv, const uint16_t *G, uint16_t *out, int rows, int pos0,
                     int nq, int nkv, int hd, float scale, const int *pt, hipStream_t st);
// v2: split-K over absolute key ranges of q_flash_ksplit() keys (flash2_kernel; e4m3 K + V, GQA 4 / 6; else
// the v1 kernel above): scratch f32 for the partials of rows past the first split (q_flash_scratch(rows, ...)
// floats for one launch; a smaller scratch runs the rows in several launches, same bits).
void q_flash_prefill(const uint16_t *q, const QKvCache &kv, const uint16_t *G, uint16_t *out, int rows, int pos0,
                     int nq, int nkv, int hd, float scale, const int *pt, float *scratch, size_t scratch_n,
                     hipStream_t st);
bool q_flash_v2(const QKvCache &kv, int nq, int nkv, int hd);
size_t q_flash_scratch(int rows, int nq, int max_len);
void q_flash_impl(int v);     // 0 flash3 fp8 QK+PV (default), 1 v1 (QWEN_FLASH_V1), 2 flash2 bf16 (QWEN_FLASH_BF16), 3 flash3 fp8 QK + bf16 PV (QWEN_FLASH_QK8)
int q_flash_impl_env();       // the choice of the environment
void q_flash_kt(int kt);      // flash3 keys per LDS tile: 32 (default) | 64 (QWEN_FLASH_KT); same bits
void q_flash_ksplit(int s);   // keys per split (QWEN_FLASH_SPLIT, default 4096; fixed per process in serving)
int q_flash_ksplit();
void q_flash_mt(int mt);      // 16-row tiles per block (QWEN_FLASH_MT, 1 | 2, default 2)
}  // namespace behemoth

namespace behemoth {
// ------------------------------------------------------------------ prefix-cache KV page transfers
// One KV layer's page sections (pool arrays, 64-token pages): page p's K bytes at k + p * kb, V at
// v + p * vb, K / V scales at ks + p * sb / vs + p * sb (sb = 0: no scale arrays). Sizes multiples of 16.
struct QPageLayer {
    uint8_t *k = nullptr, *v = nullptr, *ks = nullptr, *vs = nullptr;
    uint8_t *x = nullptr;  // optional extra per-page section of xb bytes (qwen4: compressed indexer keys)
};
constexpr int Q_PAGE_XFER_MAX = 64;  // pages per pack / unpack launch
struct QPageList {
    int n = 0;
    int ids[Q_PAGE_XFER_MAX]{};
};
// staging page i = [layer 0: K | V | KS | VS | X][layer 1 ...] (kb + vb + 2 sb + xb bytes per layer). unpack:
// staging -> pool. layers: device array [nl].
void q_kv_pack_pages(const QPageLayer *layers, int nl, const QPageList &pages, size_t kb, size_t vb, size_t sb,
                     uint8_t *staging, bool unpack, hipStream_t st, size_t xb = 0);
}  // namespace behemoth

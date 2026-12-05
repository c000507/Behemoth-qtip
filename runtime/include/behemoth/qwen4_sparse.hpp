// Qwen4-35B-A3B QSA sparse attention (see docs/QWEN4_MODEL_MATH.md section 8 and docs/QWEN4_SPARSE.md).
//
// Per QSA layer (and the MTP layer), for contexts above 2050 tokens (exactly dense below):
//   1. q4s_index_append : indexer q (norm + rope) and compressed group keys (mean of 4 raw keys -> norm -> rope at the
//                         group's first position), written into a paged compressed-key pool (bf16, 16 groups per 64-token
//                         KV page, same page table as the KV pages) + a small per-slot ring of raw keys.
//   2. q4s_select       : score[t][g] = sum_h relu(q[t][h] . K[g]) / sqrt(128) over the complete groups visible to t,
//                         top-512 groups (ties: lower group index), written ascending.
//   3. q4s_attn         : attention over the 4 tokens of every selected group + the open tail (0..3 tokens), e4m3 paged KV,
//                         split-K + combine, output o * sigmoid(gate) (bf16).
// Rows: every function takes per-row device arrays slot[rows] / pos[rows] (the engine's meta rows are
// slot = meta + bmax, pos = meta + 2 * bmax). Rows of one sequence must be consecutive positions (pos, pos + 1, ...) and
// adjacent in the row array (decode: T verify rows or one row; prefill: a chunk). No fp32 tensor-core use anywhere: bf16 WMMA
// (QK^T of the indexer, QK^T / PV of the attention), fp32 accumulators, integer radix compare for the top-k.
// Every row's result depends only on its own inputs and the cache (not on the batch, chunking or sub-batching).
#pragma once
#include <hip/hip_runtime.h>

#include "qwen_rope_map.hpp"
#include <cstddef>
#include <cstdint>

#include "behemoth/qwen_kernels.hpp"  // QKvCache

namespace behemoth {

constexpr int Q4S_IDX_HEADS = 4;        // indexer query heads
constexpr int Q4S_IDX_DIM = 128;        // indexer head dim (1 shared key head)
constexpr int Q4S_QK_WIDTH = 640;       // index_qk_proj output: 4 x 128 q, then 128 k
constexpr int Q4S_RATIO = 4;            // tokens per group
constexpr int Q4S_BUDGET = 512;         // selected groups (2048 tokens)
constexpr int Q4S_DENSE_MAX_POS = 2050;  // rows with pos <= this attend densely (visible groups <= budget)
constexpr int Q4S_PAGE_TOKENS = 64;     // KV page size
constexpr int Q4S_GROUPS_PER_PAGE = 16;
constexpr int Q4S_RING = 8;             // raw-key ring entries per slot (2 groups: tolerates 4-token speculative rollback)
constexpr int Q4S_HD = 256;             // attention head dim
constexpr int Q4S_MAX_KEYS = 2048 + 3;  // attended tokens per row (sparse: 512 groups * 4 + tail; dense rows: pos + 1 <= 2051)

// Compressed-key pool of one layer: [n_pages * 16][128] bf16 (group g of slot s: row ptab[s][g / 16] * 16 + g % 16).
inline size_t q4s_kidx_page_bytes() { return size_t(Q4S_GROUPS_PER_PAGE) * Q4S_IDX_DIM * 2; }
// Raw-key ring of one layer: [slots][8][128] bf16 (open-group state; copy a slot's 2 KB to snapshot / restore it).
inline size_t q4s_ring_slot_bytes() { return size_t(Q4S_RING) * Q4S_IDX_DIM * 2; }

// slot[r] = slot0, pos[r] = pos0 + r (prefill chunk helper)
void q4s_fill_rows(int *slot, int *pos, int rows, int slot0, int pos0, hipStream_t st);

// qk: bf16 [rows][ldqk] = x . index_qk_proj^T (q 4x128 then k 128). q_ln / k_ln: bf16 [128] RMSNorm weights (applied as
// 1 + w). rope: first 64 dims NeoX, theta. Outputs: qidx bf16 [rows][4][128] (normed + roped queries); kidx pool (groups
// completed by a row with pos % 4 == 3, i.e. the key of the group is written by the row that completes it); ring.
// Rows already in the launch supply their own raw keys, earlier positions come from the ring: any chunking gives the same bits.
void q4s_index_append(const uint16_t *qk, int ldqk, const int *slot, const int *pos, int rows, const uint16_t *q_ln,
                      const uint16_t *k_ln, float eps, float theta, const int *ptab, int maxpages, uint16_t *kidx,
                      uint16_t *ring, uint16_t *qidx, hipStream_t st, QRopeMap rm = {});

// scores f32 scratch of q4s_select_scratch_bytes(); rows are processed in sub-batches that fit `scratch_bytes` (same bits).
// rows_per_group T: consecutive rows of one slot scored together against shared keys (decode: 1 or the verify T <= 4;
// prefill: 16 / 32 for key reuse). T <= 32. max_ctx: upper bound of any pos + 1 (sizes the grid; graph-capture safe).
size_t q4s_select_scratch_bytes(int rows, int max_ctx);
// sel: int [rows][512], ascending group indices of the selected groups (written only for rows with pos > 2050).
void q4s_select(const uint16_t *qidx, const int *slot, const int *pos, int rows, int rows_per_group, const int *ptab,
                int maxpages, const uint16_t *kidx, int max_ctx, float *scratch, size_t scratch_bytes, int *sel,
                hipStream_t st);
// the two halves, for tests / benchmarks. scores [rows][ld] fp32 (row-relative index), valid for g < (pos + 1) / 4.
void q4s_score(const uint16_t *qidx, const int *slot, const int *pos, int row0, int nrows, int rows_per_group,
               const int *ptab, int maxpages, const uint16_t *kidx, int max_ctx, float *scores, long ld, hipStream_t st);
// top-512 of scores[r - row0][0 .. (pos + 1) / 4): score descending, ties lower index first; written ascending by index.
void q4s_topk(const float *scores, long ld, const int *pos, int row0, int nrows, int *sel, hipStream_t st);

// q [row * q_row + head * q_head + d] bf16 (normed + roped), gate (raw, sigmoid applied here) likewise. Both layouts of the
// 27B runtime fit: decode q_rope_b (q [row][nq][256], G [row][nq*256]) and prefill (q | gate interleaved: q_head = 512,
// gate = q + 256).
struct Q4sQView {
    const uint16_t *q = nullptr;
    long q_row = 0, q_head = 0;
    const uint16_t *gate = nullptr;
    long g_row = 0, g_head = 0;
};
// split-K partials scratch (f32): q4s_attn_scratch_bytes(rows, nq); smaller scratch runs rows in sub-batches (same bits).
size_t q4s_attn_scratch_bytes(int rows, int nq);
// out bf16 [rows][nq * 256] = o * sigmoid(gate). kv: e4m3 K and V (+ fp32 scale per pool row and kv head), pool rows
// [n_pages * 64][nkv][256]. Rows with pos <= 2050 attend to all pos + 1 tokens (sel not read). scale = 1/16. nq / nkv <= 16.
void q4s_attn(const Q4sQView &qv, const QKvCache &kv, const int *slot, const int *pos, int rows, const int *sel,
              const int *ptab, int maxpages, int nq, int nkv, float scale, float *scratch, size_t scratch_bytes, uint16_t *out,
              hipStream_t st);

}  // namespace behemoth

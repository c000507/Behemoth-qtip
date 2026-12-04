// Qwen4-35B-A3B kernels (see docs/QWEN4_MODEL_MATH.md): MoE (router, expert sort, FP8 grouped GEMMs, shared expert,
// combine) and the 4-stream hyper-connection (gated residual) kernels. Standalone: no dependency on qwen_model.cpp.
//
// Numerics: bf16 / fp8 WMMA with fp32 accumulators only. Routed experts are FP8 e4m3 with 128x128 block scales (the
// checkpoint's weight_scale_inv is the multiplier), activations are quantised dynamically per token x 128 columns
// (q_act_quant), exactly like the W8A8 kernels of the 27B path.
#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace behemoth {

// ------------------------------------------------------------------------------------------------------------ MoE
constexpr int Q4_HIDDEN = 2048;
constexpr int Q4_TOPK = 8;

// Routing plan of one MoE layer: tokens sorted by expert. All arrays live in one caller-provided device buffer
// (q4_moe_plan_bytes / q4_moe_plan_layout): no allocation inside the launch functions (graph-capture safe).
struct Q4MoePlan {
    int T = 0, P = 0, E = 0, tm = 0, nb = 0, maxtiles = 0;
    int *counts = nullptr;   // [E] pairs per expert
    int *offs = nullptr;     // [E + 1] exclusive scan of counts
    int *perm = nullptr;     // [P] sorted position -> pair index (token * 8 + k); order inside an expert = pair order
    int *tile_e = nullptr;   // [maxtiles] expert of tile
    int *tile_s = nullptr;   // [maxtiles] first sorted position of the tile
    int *tile_n = nullptr;   // [maxtiles] rows (<= tm)
    int *ntiles = nullptr;   // [1] number of tiles
    int *hist = nullptr;     // [nb][E] scratch
    int *blkoff = nullptr;   // [nb][E] scratch
};
size_t q4_moe_plan_bytes(int T, int E, int tm);
void q4_moe_plan_layout(Q4MoePlan &p, void *base, int T, int E, int tm);

// Router: logits[T][m] = x . w^T (bf16 WMMA, fp32 accumulate, rounded to bf16 like HF's bf16 Linear). w = bf16 [m][2048]:
// rows 0..E-1 the router, row E the shared_expert_gate, the rest zero (m multiple of 16; the loader appends the rows).
void q4_router_logits(const uint16_t *x, int ldx, int T, const uint16_t *w, int m, float *logits, hipStream_t st);
// softmax over the first E logits (fp32), top-8 by probability (descending, ties -> lower index), renormalised;
// sgate[t] = sigmoid(logits[t][E]).
void q4_router_topk(const float *logits, int m, int E, int T, int *idx, float *wgt, float *sgate, hipStream_t st);
// idx [T*8] -> plan (counting sort, deterministic; tiles of tm rows for the grouped GEMMs)
void q4_moe_plan(const int *idx, Q4MoePlan &p, hipStream_t st);
// single "expert" holding tokens 0..T-1 in order (shared expert)
void q4_moe_plan_identity(Q4MoePlan &p, hipStream_t st);

// Expert weights of one layer on one GPU (local shard: intermediate Il = 512 / tp). Layouts (rows x K, row-major):
//   wgu  [E][2*Il][2048] e4m3 = [gate rows | up rows],  sgu [E][2*Il/128][16] f32 (weight_scale_inv)
//   wd   [E][2048][Il]   e4m3,                          sd  [E][16][Il/128]    f32
// Il % 128 == 0. TP2 shards Il 512 -> 256 (gate/up: rows [r*256, +256) of each, down: columns [r*256, +256) -> the
// 128x128 scale blocks stay whole); the down output is a partial sum.
struct Q4Experts {
    const uint8_t *wgu = nullptr, *wd = nullptr;
    const float *sgu = nullptr, *sd = nullptr;
    int E = 256, Il = 256;
};
// h[pos][Il] = bf16(silu(bf16(gate)) * bf16(up)), x8 / xs: q_act_quant rows of the tokens (row = perm[pos] / tokdiv).
// small: decode-shaped (tile rows tm = 16 * MT, MT in {1,2,4}; plan with tm = 16 * MT), weights streamed by 8 K-split
// waves per 16 features; big: prefill-shaped (tm = 128, WMMA 128x128 tiles through LDS).
void q4_gateup_small(const Q4Experts &w, const uint8_t *x8, const float *xs, const Q4MoePlan &p, int tokdiv, int mt,
                     uint16_t *h, hipStream_t st);
void q4_gateup_big(const Q4Experts &w, const uint8_t *x8, const float *xs, const Q4MoePlan &p, int tokdiv, uint16_t *h,
                   hipStream_t st);
// y[perm[pos]][2048] = bf16(down_e . h[pos]) (h8 / hs: q_act_quant of h, row = pos)
void q4_down_small(const Q4Experts &w, const uint8_t *h8, const float *hs, const Q4MoePlan &p, int mt, uint16_t *y,
                   hipStream_t st);
void q4_down_big(const Q4Experts &w, const uint8_t *h8, const float *hs, const Q4MoePlan &p, uint16_t *y, hipStream_t st);
// out[t] = sum_k wgt[t][k] * y[t*8+k] + sgate[t] * ys[t]   (fixed k order, fp32 sums, one bf16 rounding); ys may be null
void q4_moe_combine(const uint16_t *y, const float *wgt, const uint16_t *ys, const float *sgate, int T, uint16_t *out,
                    hipStream_t st);

// Whole layer (single GPU's share of a TP rank; out is the partial to be all-reduced).
struct Q4MoeWeights {
    const uint16_t *router = nullptr;  // [router_rows][2048] bf16 (rows 0..E-1 router, row E shared gate, zero pad)
    int router_rows = 272;
    Q4Experts routed;                  // E experts
    Q4Experts shared;                  // E = 1 (the shared expert, fp8 re-quantised at load; same layouts)
};
size_t q4_moe_workspace_bytes(int T, int E, int Il);
// path: 0 auto (small kernels with tm = min(64, ..) up to Q4_MOE_BIG_MIN tokens, big above), 1 small, 2 big
void q4_moe_forward(const Q4MoeWeights &w, const uint16_t *x, int T, void *workspace, uint16_t *out, int path,
                    hipStream_t st);

// ---------------------------------------------------------------------------------------- hyper-connection (HC)
// 4 streams x 2048 = 8192-wide bf16 residual r[T][8192] (stream s = columns s*2048 ..). One HC module (attn / mlp of a layer,
// or the final mixer) has bf16 weights:
//   gain  [8192] hc_norm (norm gain is 1 + gain), down [256][8192], up [8192][256], inject [4][8192] (null: final mixer)
//   xn   = bf16(r * rsqrt(mean_stream(r^2) + 1e-6) * (1 + gain))            (per stream)
//   lo   = bf16(silu((xn . down^T) / 4)),  gate = sigmoid(lo . up^T)
//   mixed[d] = bf16( (1/4) * sum_s gate[s*2048+d] * xn[s*2048+d] )           -> block input
//   inj[s]   = 2 * sigmoid((xn . inject[s]) / 4)                              -> r[s] += y * inj[s] after the block
struct Q4Hc {
    const uint16_t *gain = nullptr, *down = nullptr, *up = nullptr, *inject = nullptr;
};
constexpr int Q4_HC_SPLITK = 8;
size_t q4_hc_workspace_bytes(int T);  // partials + lo + inj
// per-stream inverse rms of r: inv[T][4] (the writer kernel below produces these for the next HC; this one starts a chain)
void q4_hc_stats(const uint16_t *r, int T, float *inv, hipStream_t st);
// r[t][s*2048 + d] = x[t][d] for all s (embedding), plus its stats
void q4_hc_expand(const uint16_t *x, int T, uint16_t *r, float *inv, hipStream_t st);
// read: mixed[T][2048] bf16 and inj[T][4] f32 (null for the final mixer). inv from the previous write / stats.
void q4_hc_read(const Q4Hc &hc, const uint16_t *r, const float *inv, int T, void *workspace, uint16_t *mixed, float *inj,
                hipStream_t st);
// write: r[t][s*2048+d] = bf16(r + y * inj[t][s]) with y = own + peer (fixed order, rank 0: own + peer; peer may be null)
// and the stats of the new r for the next HC (inv_out[T][4]).
void q4_hc_write(uint16_t *r, const uint16_t *own, const uint16_t *peer, int rank, const float *inj, int T, float *inv_out,
                 hipStream_t st);

}  // namespace behemoth

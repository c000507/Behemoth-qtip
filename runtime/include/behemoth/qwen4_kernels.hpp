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

// Pair slots of a token: the 8 routed experts, then (optionally) the shared expert as slot 8 with weight sigmoid(gate).
// Everything below works on pairs (token, slot): pair index = token * slots + slot.
//
// Routing plan of one MoE layer: pairs sorted by expert (the shared expert is expert id Er = number of local routed
// experts, holding all tokens). All arrays live in one caller-provided device buffer (q4_moe_plan_bytes /
// q4_moe_plan_layout): no allocation inside the launch functions (graph-capture safe). Pairs with idx < 0 (experts that
// live on another GPU in the expert-parallel layout) are dropped.
struct Q4MoePlan {
    int T = 0, P = 0, E = 0, tm = 0, nb = 0, maxtiles = 0;  // E = routed + shared experts of the plan
    int *counts = nullptr;   // [E] pairs per expert
    int *offs = nullptr;     // [E + 1] exclusive scan of counts
    int *perm = nullptr;     // [P] sorted position -> pair index; order inside an expert = pair order
    int *tile_e = nullptr;   // [maxtiles] expert of tile
    int *tile_s = nullptr;   // [maxtiles] first sorted position of the tile
    int *tile_n = nullptr;   // [maxtiles] rows (<= tm)
    int *ntiles = nullptr;   // [1] number of tiles
    int *hist = nullptr;     // [nb][E] scratch
    int *blkoff = nullptr;   // [nb][E] scratch
};
// E: experts of the plan (<= 512), P = T * slots pairs
size_t q4_moe_plan_bytes(int T, int slots, int E, int tm);
void q4_moe_plan_layout(Q4MoePlan &p, void *base, int T, int slots, int E, int tm);

// Router: logits[T][m] = x . w^T (bf16 WMMA, fp32 accumulate, rounded to bf16 like HF's bf16 Linear). w = bf16 [m][2048]:
// rows 0..E-1 the router, row E the shared_expert_gate, the rest zero (m multiple of 16; the loader appends the rows).
void q4_router_logits(const uint16_t *x, int ldx, int T, const uint16_t *w, int m, float *logits, hipStream_t st);
// softmax over the first E logits (fp32), top-8 by probability (descending, ties -> lower index), renormalised. Writes
// idx[t * slots + k] / wgt[t * slots + k] for k < 8; slots == 9: slot 8 = shared expert, idx = ep_n (or E when ep_n == 0),
// wgt = sigmoid(logits[t][E]). Expert-parallel: ids are mapped to local ids e - ep_base (or -1 when not in
// [ep_base, ep_base + ep_n)).
void q4_router_topk(const float *logits, int m, int E, int T, int slots, int ep_base, int ep_n, int *idx, float *wgt, hipStream_t st);
// idx [T * slots] -> plan (counting sort, deterministic; tiles of tm rows for the grouped GEMMs). One launch for T * slots <=
// 2048 pairs, three above.
void q4_moe_plan(const int *idx, Q4MoePlan &p, hipStream_t st);

// q4_router_topk + q4_moe_plan in one launch when T * slots <= 4096 (decode), otherwise the two calls. Same outputs up to the
// order of pairs inside an expert (arbitrary: no output bit depends on it).
void q4_route_plan(const float *logits, int m, int E_router, int slots, int ep_base, int ep_n, int *idx, float *wgt, Q4MoePlan &p, hipStream_t st);

// Mirror of a bf16 [rows][2048] partial into the all-reduce host slot of the current round (slot = *seq % nslot): the producer kernel
// (q4_moe_combine, q4_gemm_bf16 with bf16 output) stores its rows both to its device output and to hbase + slot * slot_bytes, then the
// consumer q4_hc_write_ar publishes the round flag. Device-flag protocol of q_ar_push_b16 / q_ar_pull_copy (flags / counters / seq).
struct Q4ArMirror {
    char *hbase = nullptr;
    long slot_bytes = 0;
    const unsigned *seq = nullptr;
    int nslot = 0;
    // QWEN4_AR_LL: flag-in-data host slots instead (ll != null): every 8-byte word = {2 bf16 of the row, round + 1}, written with one
    // 64-bit system-scope store; the reader polls the words themselves (no separate flag, fence or counter). [nslot][ll_slot] bytes,
    // element e of the [rows][2048] partial at byte 4 * e of the slot.
    char *ll = nullptr;
    long ll_slot = 0;
};
#if defined(__HIPCC__)
// LL write of 8 bf16 (elements e .. e + 7, e % 8 == 0) of the round's slot
__device__ __forceinline__ void q4_st_ll16(const Q4ArMirror &m, size_t e, uint4 v) {
    const unsigned rnd = *m.seq, flag = rnd + 1;
    uint64_t *q = reinterpret_cast<uint64_t *>(m.ll + size_t(rnd % unsigned(m.nslot)) * m.ll_slot) + e / 2;
    __hip_atomic_store(q, (uint64_t(flag) << 32) | v.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(q + 1, (uint64_t(flag) << 32) | v.y, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(q + 2, (uint64_t(flag) << 32) | v.z, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(q + 3, (uint64_t(flag) << 32) | v.w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
#endif

// router logits GEMM (T <= 16, T * slots <= 4096) + q4_route_plan in ONE launch (last block to finish routes); same outputs as q4_router_logits +
// q4_route_plan. q4_moe_forward uses it for T <= 16 when QWEN4_MOE_FUSE is set.
void q4_router_fused(const uint16_t *x, int ldx, const uint16_t *w, int m, float *logits, int E_router, int slots, int ep_base, int ep_n, int *idx,
                     float *wgt, Q4MoePlan &p, hipStream_t st);

// Expert weights of one layer on one GPU (local shard: intermediate Il = 512 / tp). Layouts (rows x K, row-major):
//   wgu  [E][2*Il][2048] e4m3 = [gate rows | up rows],  sgu [E][2*Il/128][16] f32 (weight_scale_inv)
//   wd   [E][2048][Il]   e4m3,                          sd  [E][16][Il/128]    f32
// Il % 128 == 0, Il <= 512. TP2 shards Il 512 -> 256 (gate/up: rows [r*256, +256) of each, down: columns [r*256, +256) ->
// the 128x128 scale blocks stay whole); the down output is a partial sum. The shared expert has the same layout with E = 1
// (bf16 weights re-quantised to fp8 at load); expert id Er of a plan selects it.
//
// NVFP4 routed experts (fmt == Q4_FMT_NVFP4, src/qwen4_moe_nvfp4.hip; the shared expert stays FP8): w = e2m1 * e4m3 scale (per 16
// columns along K) * f32 global scale (per expert and matrix). Device layouts ("q4n", made by q4::nvfp4_repack_* on the host):
//   wgu [E][2*Il][1024] / wd [E][2048][Il/2]  e2m1 nibbles; row r, K block kb (128 columns), lane half hh, window q: the 4 bytes at
//        r * (K/2) + kb * 64 + hh * 32 + q * 4; byte j = column kb*128 + 16q + 8hh + j (low nibble) | column + 4 (high nibble)
//   cgu [E][2*Il/16][16][128] / cd [E][128][Il/128][128]  e4m3 window scales; 16-row tile t, K block kb, hh, q, i: the scale of row
//        16t + 8hh + i, window 8kb + q  (the 8 scales a WMMA lane needs for its 8 D rows are one 8-byte load)
//   sgu [E][2] f32 = {gate, up} global scales, sd [E] f32 = down global scale
// Same sharding rules as FP8 (Il % 128 == 0: 16-column windows and 16-row tiles stay whole).
constexpr int Q4_FMT_FP8 = 0, Q4_FMT_NVFP4 = 1;
struct Q4Experts {
    const uint8_t *wgu = nullptr, *wd = nullptr;
    const float *sgu = nullptr, *sd = nullptr;
    int E = 256, Il = 256;
    int fmt = Q4_FMT_FP8;
    const uint8_t *cgu = nullptr, *cd = nullptr;  // NVFP4 only
};
// h[pos][Il] = bf16(silu(bf16(gate)) * bf16(up)), x8 / xs: q_act_quant rows of the tokens (row = perm[pos] / slots).
// small: decode-shaped (tile rows tm = 16 * MT, MT in {1,2,4}; plan with tm = 16 * MT), weights streamed by 8 K-split
// waves per 16 features; big: prefill-shaped (tm = 128, WMMA 128x128 tiles through LDS).
void q4_gateup_small(const Q4Experts &r, const Q4Experts &sh, const uint8_t *x8, const float *xs, const Q4MoePlan &p, int slots, int mt,
                     uint16_t *h, hipStream_t st);
void q4_gateup_big(const Q4Experts &r, const Q4Experts &sh, const uint8_t *x8, const float *xs, const Q4MoePlan &p, int slots,
                   uint16_t *h, hipStream_t st);
// y[perm[pos]][2048] = bf16(down_e . h[pos]) (h8 / hs: q_act_quant of h, row = pos)
void q4_down_small(const Q4Experts &r, const Q4Experts &sh, const uint8_t *h8, const float *hs, const Q4MoePlan &p, int mt, uint16_t *y,
                   hipStream_t st);
// same with the quantisation of h fused into the kernel (h: the bf16 rows q4_gateup_* wrote): bit-identical to q_act_quant + q4_down_small
void q4_down_small_fq(const Q4Experts &r, const Q4Experts &sh, const uint16_t *h, const Q4MoePlan &p, int mt, uint16_t *y, hipStream_t st);
void q4_down_big(const Q4Experts &r, const Q4Experts &sh, const uint8_t *h8, const float *hs, const Q4MoePlan &p, uint16_t *y,
                 hipStream_t st);
// NVFP4 routed experts + FP8 shared expert in one launch (same plans / outputs as the functions above, which dispatch here when
// r.fmt == Q4_FMT_NVFP4). Arithmetic of a routed row: fp8 WMMA of one 16-column window (activation e4m3 x e2m1-as-e4m3, exact
// operands), fp32 * e4m3 window scale, fp32 * (activation block scale * global scale) per 128-column block. Shared-expert rows
// are bit-identical to the FP8 kernels. Big kernels, QWEN4_NVFP4_PRE=1 (or pre): the window scale is folded into the weight
// bytes at staging (e4m3(code * scale / 8), the "v2" rule of q_w4a8_big: not exact, rms 2.1% of |w|) and the FP8 main loop runs.
// nw: 0 = QWEN4_NVFP4_GU16 policy, 8 / 16 = K-split waves (same bits)
void q4n_gateup_small(const Q4Experts &r, const Q4Experts &sh, const uint8_t *x8, const float *xs, const Q4MoePlan &p, int slots, int mt,
                      uint16_t *h, hipStream_t st, int nw = 0);
void q4n_gateup_big(const Q4Experts &r, const Q4Experts &sh, const uint8_t *x8, const float *xs, const Q4MoePlan &p, int slots,
                    uint16_t *h, hipStream_t st, int pre = -1);  // pre: -1 env QWEN4_NVFP4_PRE, 0 exact, 1 prescaled
void q4n_down_small(const Q4Experts &r, const Q4Experts &sh, const uint8_t *h8, const float *hs, const Q4MoePlan &p, int mt, uint16_t *y,
                    hipStream_t st);
void q4n_down_small_fq(const Q4Experts &r, const Q4Experts &sh, const uint16_t *h, const Q4MoePlan &p, int mt, uint16_t *y, hipStream_t st);
void q4n_down_big(const Q4Experts &r, const Q4Experts &sh, const uint8_t *h8, const float *hs, const Q4MoePlan &p, uint16_t *y,
                  hipStream_t st, int pre = -1);
// out[r][k] f32 of one q4n matrix (rows % 16 == 0, n % 128 == 0): order 0: (level * scale) * g, order 1: level * (scale * g)
// (the arithmetic of nmoe-tp/tools/nvfp4_ref.py dequant). Tests / debugging.
void q4n_dequant(const uint8_t *w, const uint8_t *c, float g, int rows, int n, float *out, int order, hipStream_t st);
// out[t] = sum_k wgt[t * slots + k] * y[t * slots + k]   (fixed k order, fp32 sums, one bf16 rounding)
void q4_moe_combine(const uint16_t *y, const float *wgt, int slots, int T, uint16_t *out, hipStream_t st, const Q4ArMirror *mirror = nullptr);

// Un-combined MoE outputs (per pair rows y [T * slots][2048] bf16 and weights wgt [T * slots]): q4_moe_forward(..., raw) skips the combine
// launch and fills this; q4_hc_write_ar(..., raw) then does combine + mirror + exchange + residual write in one kernel (T <= 32).
struct Q4MoeRaw {
    const uint16_t *y = nullptr;
    const float *wgt = nullptr;
    int slots = 0;
};

// Whole layer (single GPU's share of a TP rank; out is the partial to be all-reduced).
struct Q4MoeWeights {
    const uint16_t *router = nullptr;  // [router_rows][2048] bf16 (rows 0..E_global-1 router, row E_global shared gate, zero pad)
    int router_rows = 272;
    int E_global = 256;                // router experts
    Q4Experts routed;                  // local routed experts (E = E_global for TP, E_global / ep for expert parallel)
    Q4Experts shared;                  // E = 1 (shared expert)
    bool with_shared = true;           // false: this rank does not compute the shared expert (EP: rank 1)
    int ep_base = 0;                   // expert parallel: first global expert id of this rank (routed.E local experts)
};
size_t q4_moe_workspace_bytes(int T, int E_local, int Il, bool with_shared);
// NVFP4 prefill-shaped tile rows (16 / 32 / 64 / 128) for a pass of T tokens (QWEN4_NVFP4_TM overrides). Tiles up to
// QWEN4_NVFP4_MID rows (default 32) run the register-direct kernel, larger ones the LDS-staged one; per-token arithmetic is the same
// for every tile size and both kernels.
int q4n_big_tm(int T, int slots, int E_local);
// NVFP4: smallest prefill pass (tokens) that runs the big kernels under path 3 (QWEN4_NVFP4_BIG_MIN, default 1: every prefill pass;
// big kernels have one arithmetic per token whatever the pass size, so a prompt's numerics do not depend on how it was packed)
int q4n_big_min_prefill();
// path: 0 auto (small kernels up to Q4_MOE_BIG_MIN tokens, big above), 1 small, 2 big, 3 prefill pass (NVFP4: big from
// q4n_big_min_prefill() tokens; FP8: as 0)
void q4_moe_forward(const Q4MoeWeights &w, const uint16_t *x, int T, void *workspace, uint16_t *out, int path, hipStream_t st,
                    const Q4ArMirror *mirror = nullptr, const uint8_t *x8 = nullptr, const float *xs = nullptr, Q4MoeRaw *raw = nullptr);  // x8 / xs: x already quantised (q4_hc_read)

// ---------------------------------------------------------------------------------------- hyper-connection (HC)
// 4 streams x 2048 = 8192-wide bf16 residual r[T][8192] (stream s = columns s*2048 ..). One HC module (attn / mlp of a layer,
// or the final mixer) has bf16 weights:
//   gain  [8192] hc_norm (norm gain is 1 + gain), down [256][8192], up [8192][256], inject [4][8192] (null: final mixer)
//   xn   = bf16(r * rsqrt(mean_stream(r^2) + 1e-6) * (1 + gain))            (per stream)
//   lo   = bf16(silu((xn . down^T) / 4)),  gate = sigmoid(lo . up^T)
//   mixed[d] = bf16( (1/4) * sum_s gate[s*2048+d] * xn[s*2048+d] )           -> block input
//   inj[s]   = 2 * sigmoid((xn . inject[s]) / 4)                              -> r[s] += y * inj[s] after the block
// The normalised stream xn[T][8192] is materialised once by the kernel that last wrote r (q4_hc_norm / q4_hc_expand /
// q4_hc_write, with the gain of the HC that reads next) and consumed by q4_hc_read: no norm recomputation in the GEMMs.
struct Q4Hc {
    const uint16_t *gain = nullptr, *down = nullptr, *up = nullptr, *inject = nullptr;
    // optional fp8 copies of down [256][8192] / up [8192][256] with 128x128 block scales (QWEN4_HC_FP8, decode with x8 / xs only)
    const uint8_t *down8 = nullptr, *up8 = nullptr;
    const float *down_s = nullptr, *up_s = nullptr;
};
constexpr int Q4_HC_SPLITK = 8;
size_t q4_hc_workspace_bytes(int T);  // partials + lo
// xn = norm(r; gain)  (starts a chain, e.g. after the PLE injection modified r outside)
void q4_hc_norm(const uint16_t *r, const uint16_t *gain, int T, uint16_t *xn, hipStream_t st);
// r[t][s*2048 + d] = x[t][d] for all s (embedding), plus xn = norm(r; gain)
void q4_hc_expand(const uint16_t *x, const uint16_t *gain, int T, uint16_t *r, uint16_t *xn, hipStream_t st);
// read: mixed[T][2048] bf16 and inj[T][4] f32 (null for the final mixer)
// x8 / xs (optional, T <= 64): also emit the fp8 activations of the mixed rows (x8 [T][2048] e4m3, xs [T][16] f32, q_act_quant arithmetic).
void q4_hc_read(const Q4Hc &hc, const uint16_t *xn, int T, void *workspace, uint16_t *mixed, float *inj, hipStream_t st, uint8_t *x8 = nullptr,
                float *xs = nullptr);
// write: r[t][s*2048+d] = bf16(r + y * inj[t][s]) with y = own + peer (fixed order, rank 0: own + peer; peer may be null),
// and xn = norm(r_new; gain_next) for the HC that reads next.
void q4_hc_write(uint16_t *r, const uint16_t *own, const uint16_t *peer, int rank, const float *inj, const uint16_t *gain_next, int T,
                 uint16_t *xn, hipStream_t st);
// TP2 variant that also performs the exchange: publishes this rank's round flag (the producer of `own` mirrored its rows into the host
// slot, Q4ArMirror), spins on the peer's flag and reads the peer's rows straight from the peer's host slot (no push / pull kernels).
// own / peer order as q4_hc_write; the last block advances seq.
// Weight ranges to pull into L2 / MALL by extra blocks of the exchange kernel while it waits for the peer (the kernels that follow read
// them hot). Pure cache warming: no output depends on it.
// debug: per-exchange timing stamps (QWEN4_ARTRACE), current device
void q4_artrace_enable(bool on);
void q4_artrace_dump(int rank);
struct Q4Prefetch {
    static constexpr int N = 8;
    const void *p[N] = {};
    size_t n[N] = {};  // bytes (multiple of 16)
    int cnt = 0;
    int blocks = 0;  // extra blocks (1024 threads)
    void add(const void *ptr, size_t bytes) {
        if (cnt < N && ptr && bytes >= 16) p[cnt] = ptr, n[cnt++] = bytes & ~size_t(15);
    }
};
void q4_hc_write_ar(uint16_t *r, const uint16_t *own, const void *peer_hbase, long slot_bytes, const unsigned *peer_flag, unsigned *my_flag,
                    unsigned *seq, unsigned *ctr, int nslot, int rank, const float *inj, const uint16_t *gain_next, int T, uint16_t *xn,
                    hipStream_t st, const Q4MoeRaw *raw = nullptr, const Q4ArMirror *mirror = nullptr, unsigned *push_ctr = nullptr,
                    const Q4Prefetch *pf = nullptr, const char *peer_ll = nullptr, long ll_slot = 0);

// ------------------------------------------------------------------------------------------- decode bf16 GEMM
// y[row][j] = sum_k w[j][k] x[row][k], rows 1..64 (weights streamed once: bf16 WMMA, tokens as N, 8 K-split waves per 16 features).
// y: f32 or (out_bf16) bf16 with row stride ldy (elements). Optional second weight matrix w2 [m2][n] (same x, own output) in the same
// launch. n % 128, m % 16, ldx % 8.
void q4_gemm_bf16(const uint16_t *w, int m, int n, const uint16_t *x, int ldx, int rows, void *y, int ldy, bool out_bf16, hipStream_t st,
                  const uint16_t *w2 = nullptr, int m2 = 0, void *y2 = nullptr, int ldy2 = 0, const Q4ArMirror *mirror = nullptr);

// fp8 weights w8 [m][n] e4m3 with 128x128 block scales ws [m/128][n/128] (as q_quant_weight_bf16 makes them from bf16 at load) x bf16
// activations quantised in registers per token x 128 columns (the arithmetic of q_act_quant); weights read once, rows 1..64. m % 128, n % 128.
void q4_gemm_fp8(const uint8_t *w8, const float *ws, int m, int n, const uint16_t *x, int ldx, int rows, void *y, int ldy, bool out_bf16, hipStream_t st,
                 const Q4ArMirror *mirror = nullptr);

// same with activations already quantised (q_act_quant layout: x8 [rows][ldx] e4m3, xs [rows][n/128] f32): no per-block quantisation work
// q4_gemm_fp8q (f32 out) of w8 [m][n] and q4_gemm_bf16 (f32 out) of w2 [m2][n] on the bf16 rows x of the same input, one launch (rows <= 16)
void q4_gemm_fp8q_bf16(const uint8_t *w8, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int ldx, int rows, float *y, int ldy,
                       const uint16_t *w2, int m2, const uint16_t *x, float *y2, int ldy2, hipStream_t st);
void q4_gemm_fp8q(const uint8_t *w8, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int ldx, int rows, void *y, int ldy, bool out_bf16,
                  hipStream_t st, const Q4ArMirror *mirror = nullptr);

}  // namespace behemoth

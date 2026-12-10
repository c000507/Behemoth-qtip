// Qwen4-35B-A3B MoE kernels: router, expert sort, FP8 grouped W8A8 GEMMs (gfx12 v_wmma_f32_16x16x16_fp8_fp8), combine.
// See include/behemoth/qwen4_kernels.hpp for the layouts and docs/QWEN4_KERNELS.md for the design / numbers.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen4_kernels.hpp"
#include "behemoth/qwen_batch.hpp"

namespace behemoth {
namespace {
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float(uint32_t(h) << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef unsigned int u4v __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v8f wmma8(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, v8f c) {
    const v2i a = {int(a0), int(a1)}, b = {int(b0), int(b1)};
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}
__device__ __forceinline__ v8f wmma_bf(u4v a, u4v b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(bf16x8, a), __builtin_bit_cast(bf16x8, b), c);
}
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ v8f zero8() { return v8f{0, 0, 0, 0, 0, 0, 0, 0}; }

constexpr int H = Q4_HIDDEN;
constexpr int NKB = H / 128;  // 16 K blocks of the hidden dimension
constexpr int XS_PAD = 144;   // LDS row stride (bytes) of 128-byte rows

// ------------------------------------------------------------------------------------------------------ router
// grid (m / 16, ceil(T / 16)), block 128 = 4 waves splitting K (512 each); A = weights (feature rows), B = tokens.
__global__ __launch_bounds__(128) void q4_router_gemm_kernel(const uint16_t *__restrict__ w, const uint16_t *__restrict__ x, int ldx,
                                                             int T, float *__restrict__ logits, int m) {
    __shared__ float red[4][32][8];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int f0 = int(blockIdx.x) * 16, t0 = int(blockIdx.y) * 16;
    const uint16_t *wr = w + size_t(f0 + c) * H + 8 * h + wave * 512;
    const uint16_t *xr = x + size_t(min(t0 + c, T - 1)) * ldx + 8 * h + wave * 512;
    v8f acc = zero8();
#pragma unroll 8
    for (int k = 0; k < 512; k += 16) {
        const u4v b = *reinterpret_cast<const u4v *>(xr + k);
        const u4v a = *reinterpret_cast<const u4v *>(wr + k);
        acc = wmma_bf(a, b, acc);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) red[wave][lane][i] = acc[i];
    __syncthreads();
    if (wave == 0 && t0 + c < T) {
        float s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = bf2f(f2bf((red[0][lane][i] + red[1][lane][i]) + (red[2][lane][i] + red[3][lane][i])));
        float4 *o = reinterpret_cast<float4 *>(logits + size_t(t0 + c) * m + f0 + 8 * h);
        o[0] = make_float4(s[0], s[1], s[2], s[3]);
        o[1] = make_float4(s[4], s[5], s[6], s[7]);
    }
}
// softmax over E <= 256 logits of a row + top-8 for one wave (lane owns e = lane + 32 i); every lane returns the same vals / ids
// (vals: renormalised weights)
__device__ __forceinline__ void topk_wave(const float *__restrict__ row, int E, int lane, float *vals, int *ids) {
    float p[8];
    float mx = -3.0e38f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + 32 * i;
        p[i] = e < E ? row[e] : -3.0e38f;
        mx = fmaxf(mx, p[i]);
    }
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + 32 * i;
        p[i] = e < E ? expf(p[i] - mx) : 0.f;
        sum += p[i];
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = p[i] / sum;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = -1.f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + 32 * i;
            if (p[i] > bv || (p[i] == bv && e < bi)) {
                bv = p[i];
                bi = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        vals[k] = bv;
        ids[k] = bi;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (lane + 32 * i == bi) p[i] = -1.f;
    }
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) tot += vals[k];
#pragma unroll
    for (int k = 0; k < 8; ++k) vals[k] = vals[k] / tot;
}
// the pair slots of one token (lane 0 writes): idx / wgt [slots]
__device__ __forceinline__ void write_pairs(const float *row, int E, int slots, int ep_base, int ep_n, const float *vals, const int *ids, int *idx, float *wgt) {
    const int nloc = ep_n ? ep_n : E;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int e = ids[k] - ep_base;
        const bool local = e >= 0 && e < nloc;
        idx[k] = local ? e : -1;
        wgt[k] = local ? vals[k] : 0.f;  // dropped pairs: weight 0 (the combine skips them)
    }
    if (slots == 9) {
        idx[8] = nloc;  // shared expert
        wgt[8] = 1.0f / (1.0f + expf(-row[E]));
    }
}
// one wave per token: logits row (E <= 256)
__global__ __launch_bounds__(256) void q4_router_topk_kernel(const float *__restrict__ logits, int m, int E, int T, int slots, int ep_base,
                                                             int ep_n, int *__restrict__ idx, float *__restrict__ wgt) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = int(blockIdx.x) * 8 + wave;
    if (t >= T) return;
    const float *row = logits + size_t(t) * m;
    float vals[8];
    int ids[8];
    topk_wave(row, E, lane, vals, ids);
    if (lane == 0) write_pairs(row, E, slots, ep_base, ep_n, vals, ids, idx + size_t(t) * slots, wgt + size_t(t) * slots);
}

// ------------------------------------------------------------------------------------------------- sort / plan
// thread = expert (E <= 512). Counting sort with atomics: the order of pairs inside an expert is arbitrary (run-to-run), which does
// not change any output bit: a pair's result does not depend on its row position / tile.
constexpr int PCH = 512;
constexpr int PSMALL = 4096;  // pairs handled by the single-block kernels
// scan of the per-expert totals and tile lists: thread e owns expert e, run = its pair count; returns the exclusive offset
__device__ __forceinline__ int plan_tiles(int e, int E, int run, int tm, int maxtiles, int *counts, int *offs, int *tile_e, int *tile_s,
                                          int *tile_n, int *ntiles) {
    __shared__ int sc[512], st[512];
    const int nt = (run + tm - 1) / tm;
    if (e < E) counts[e] = run;
    sc[e] = e < E ? run : 0;
    st[e] = e < E ? nt : 0;
    __syncthreads();
    for (int d = 1; d < 512; d <<= 1) {  // Hillis-Steele inclusive scans
        const int a = e >= d ? sc[e - d] : 0, b = e >= d ? st[e - d] : 0;
        __syncthreads();
        sc[e] += a;
        st[e] += b;
        __syncthreads();
    }
    const int ex = sc[e] - (e < E ? run : 0), tb = st[e] - (e < E ? nt : 0);
    if (e < E) {
        offs[e] = ex;
        for (int i = 0; i < nt; ++i)
            if (tb + i < maxtiles) {
                tile_e[tb + i] = e;
                tile_s[tb + i] = ex + i * tm;
                tile_n[tb + i] = min(tm, run - i * tm);
            }
    }
    if (e == 0) {
        offs[E] = sc[E - 1];
        ntiles[0] = st[E - 1];
    }
    return ex;
}
// counting + scan + scatter of the pairs in LDS (sidx[P]) by one block of 512 threads
__device__ __forceinline__ void plan_block(const int *sidx, int P, int E, int tm, int maxtiles, int *counts, int *offs, int *perm, int *tile_e,
                                           int *tile_s, int *tile_n, int *ntiles) {
    __shared__ int cnt[512], cur[512];
    const int e = threadIdx.x;
    cnt[e] = 0;
    cur[e] = 0;
    __syncthreads();
    for (int i = e; i < P; i += 512)
        if (sidx[i] >= 0) atomicAdd(&cnt[sidx[i]], 1);
    __syncthreads();
    const int ex = plan_tiles(e, E, cnt[e], tm, maxtiles, counts, offs, tile_e, tile_s, tile_n, ntiles);
    cur[e] = ex;  // cursor
    __syncthreads();
    for (int i = e; i < P; i += 512)
        if (sidx[i] >= 0) perm[atomicAdd(&cur[sidx[i]], 1)] = i;
}
// single block, idx in global memory (P <= PSMALL)
__global__ __launch_bounds__(512) void q4_plan_small_kernel(const int *__restrict__ idx, int P, int E, int tm, int maxtiles, int *counts, int *offs,
                                                            int *__restrict__ perm, int *tile_e, int *tile_s, int *tile_n, int *ntiles) {
    __shared__ int sidx[PSMALL];
    for (int i = threadIdx.x; i < P; i += 512) sidx[i] = idx[i];
    __syncthreads();
    plan_block(sidx, P, E, tm, maxtiles, counts, offs, perm, tile_e, tile_s, tile_n, ntiles);
}
// router top-k fused with the plan (decode): 16 waves take the tokens, idx / wgt go to global memory for the combine
__device__ __forceinline__ void route_plan_body(const float *__restrict__ logits, int m, int E_router, int T, int slots, int ep_base, int ep_n, int E,
                                                int tm, int maxtiles, int *__restrict__ idx, float *__restrict__ wgt, int *counts, int *offs,
                                                int *__restrict__ perm, int *tile_e, int *tile_s, int *tile_n, int *ntiles, bool one = false) {
    __shared__ int sidx[PSMALL];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (one) {
        // T == 1: the 8 routed experts + the shared one are distinct: one single-row tile per pair, no counting / scan / scatter (wave 0 only)
        if (wave == 0) {
            const float *row = logits;
            float vals[8];
            int ids[8];
            topk_wave(row, E_router, lane, vals, ids);
            if (lane == 0) {
                int pi[9];
                float pw[9];
                write_pairs(row, E_router, slots, ep_base, ep_n, vals, ids, pi, pw);
                int nt = 0;
                for (int k = 0; k < slots; ++k) {
                    idx[k] = pi[k];
                    wgt[k] = pw[k];
                    if (pi[k] >= 0) {
                        tile_e[nt] = pi[k];
                        tile_s[nt] = nt;
                        tile_n[nt] = 1;
                        perm[nt] = k;
                        ++nt;
                    }
                }
                ntiles[0] = nt;
            }
        }
        return;
    }
    for (int t = wave; t < T; t += 16) {
        const float *row = logits + size_t(t) * m;
        float vals[8];
        int ids[8];
        topk_wave(row, E_router, lane, vals, ids);
        if (lane == 0) {
            int pi[9];
            float pw[9];
            write_pairs(row, E_router, slots, ep_base, ep_n, vals, ids, pi, pw);
            for (int k = 0; k < slots; ++k) {
                sidx[t * slots + k] = pi[k];
                idx[size_t(t) * slots + k] = pi[k];
                wgt[size_t(t) * slots + k] = pw[k];
            }
        }
    }
    __syncthreads();
    plan_block(sidx, T * slots, E, tm, maxtiles, counts, offs, perm, tile_e, tile_s, tile_n, ntiles);
}
__global__ __launch_bounds__(512) void q4_route_plan_kernel(const float *__restrict__ logits, int m, int E_router, int T, int slots, int ep_base, int ep_n,
                                                            int E, int tm, int maxtiles, int *__restrict__ idx, float *__restrict__ wgt, int *counts,
                                                            int *offs, int *__restrict__ perm, int *tile_e, int *tile_s, int *tile_n, int *ntiles) {
    route_plan_body(logits, m, E_router, T, slots, ep_base, ep_n, E, tm, maxtiles, idx, wgt, counts, offs, perm, tile_e, tile_s, tile_n, ntiles);
}
// router GEMM (T <= 16 rows; one 16-feature tile per block, 16 waves split K by 128) + route / plan in the LAST block to finish: one launch
// instead of two (decode). The self-resetting counter is a module global (one fused router per device stream at a time).
__device__ unsigned g_router_ctr = 0;
// router logits of the 16-token tile at t0 (one 16-feature tile per block, 16 waves split K by 128, partials summed in wave order):
// the arithmetic of the fused decode router, shared with q4_router_gemm16_kernel so that a token's logits do not depend on the
// number of rows of the pass (T <= 16 fused vs larger verify / decode passes, QWEN4_ROWINV)
__device__ __forceinline__ void router16_tile(const uint16_t *__restrict__ w, const uint16_t *__restrict__ x, int ldx, int T, int t0, int m,
                                              float *__restrict__ logits, float (*red)[32][8]) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int f0 = int(blockIdx.x) * 16;
    const uint16_t *wr = w + size_t(f0 + c) * H + 8 * h + wave * 128;
    const uint16_t *xr = x + size_t(min(t0 + c, T - 1)) * ldx + 8 * h + wave * 128;
    u4v a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = *reinterpret_cast<const u4v *>(wr + 16 * i);
    v8f acc = zero8();
#pragma unroll
    for (int i = 0; i < 8; ++i) acc = wmma_bf(a[i], *reinterpret_cast<const u4v *>(xr + 16 * i), acc);
#pragma unroll
    for (int i = 0; i < 8; ++i) red[wave][lane][i] = acc[i];
    __syncthreads();
    if (wave == 0 && t0 + c < T) {
        float s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = 0.f;
#pragma unroll
            for (int q = 0; q < 16; ++q) v += red[q][lane][i];
            s[i] = bf2f(f2bf(v));
        }
        float4 *o = reinterpret_cast<float4 *>(logits + size_t(t0 + c) * m + f0 + 8 * h);
        o[0] = make_float4(s[0], s[1], s[2], s[3]);
        o[1] = make_float4(s[4], s[5], s[6], s[7]);
    }
}
// grid (m / 16, ceil(T / 16)), block 512: router logits with the fused router's arithmetic for any T
__global__ __launch_bounds__(512) void q4_router_gemm16_kernel(const uint16_t *__restrict__ w, const uint16_t *__restrict__ x, int ldx, int T,
                                                               float *__restrict__ logits, int m) {
    __shared__ float red[16][32][8];
    router16_tile(w, x, ldx, T, int(blockIdx.y) * 16, m, logits, red);
}
__global__ __launch_bounds__(512) void q4_router_fused_kernel(const uint16_t *__restrict__ w, const uint16_t *__restrict__ x, int ldx, int T, int m,
                                                              float *__restrict__ logits, int E_router, int slots, int ep_base, int ep_n, int E, int tm,
                                                              int maxtiles, int *__restrict__ idx, float *__restrict__ wgt, int *counts, int *offs,
                                                              int *__restrict__ perm, int *tile_e, int *tile_s, int *tile_n, int *ntiles) {
    __shared__ float red[16][32][8];
    __shared__ int is_last;
    router16_tile(w, x, ldx, T, 0, m, logits, red);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) is_last = atomicAdd(&g_router_ctr, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (threadIdx.x == 0) g_router_ctr = 0;
    route_plan_body(logits, m, E_router, T, slots, ep_base, ep_n, E, tm, maxtiles, idx, wgt, counts, offs, perm, tile_e, tile_s, tile_n, ntiles, T == 1);
}

// multi-block: pass 1 (counts must be zeroed): LDS histogram of a chunk of 512 pairs, added to counts
__global__ __launch_bounds__(512) void q4_count_kernel(const int *__restrict__ idx, int P, int E, int *__restrict__ counts) {
    __shared__ int h[512];
    h[threadIdx.x] = 0;
    __syncthreads();
    const int p = int(blockIdx.x) * PCH + threadIdx.x;
    if (p < P && idx[p] >= 0) atomicAdd(&h[idx[p]], 1);
    __syncthreads();
    if (int(threadIdx.x) < E && h[threadIdx.x]) atomicAdd(&counts[threadIdx.x], h[threadIdx.x]);
}
// pass 2: one block: scan + tile lists, cursors
__global__ __launch_bounds__(512) void q4_scan_kernel(int E, int tm, int maxtiles, int *counts, int *offs, int *__restrict__ cursor, int *tile_e,
                                                      int *tile_s, int *tile_n, int *ntiles) {
    const int e = threadIdx.x;
    const int ex = plan_tiles(e, E, e < E ? counts[e] : 0, tm, maxtiles, counts, offs, tile_e, tile_s, tile_n, ntiles);
    if (e < E) cursor[e] = ex;
}
// pass 3
__global__ __launch_bounds__(512) void q4_scatter_kernel(const int *__restrict__ idx, int P, int *__restrict__ cursor, int *__restrict__ perm) {
    const int p = int(blockIdx.x) * PCH + threadIdx.x;
    if (p < P && idx[p] >= 0) perm[atomicAdd(&cursor[idx[p]], 1)] = p;
}

// --------------------------------------------------------------------------------- decode-shaped grouped GEMMs
// WMMA operand layout (see qwen_batch.hip): lane l -> A row (feature) l%16 / B column (token) l%16; for the k-step pair j of a
// 128-column block lane half h holds the 16 bytes [64h + 16j, +16) of the block for both operands; D: lane holds features
// 8*(l/16)+i (i < 8) of token l%16.
//
// gate|up: grid (Il / 16, tiles), block 8 waves; a block = 16 features of gate AND up of one expert tile; the 8 waves split the
// 16 K blocks (2 each), the tile's 16*MT tokens are read straight from global (rows via perm), partial sums meet in LDS
// (fixed order) and the epilogue writes h = bf16(silu(bf16(g)) * bf16(u)) in sorted-row order.
template <int MT, int NW>
__global__ __launch_bounds__(32 * NW) void q4_gu_small_kernel(const uint8_t *__restrict__ w, const float *__restrict__ ws, int Il, int Er,
                                                          const uint8_t *__restrict__ w2, const float *__restrict__ ws2,
                                                          const uint8_t *__restrict__ x, const float *__restrict__ xs,
                                                          const int *__restrict__ perm, int tokdiv, const int *__restrict__ tile_e,
                                                          const int *__restrict__ tile_s, const int *__restrict__ tile_n,
                                                          const int *__restrict__ ntiles, uint16_t *__restrict__ hout) {
    constexpr int NK = NKB / NW;  // K blocks per wave (NW 8: 2, NW 16: 1)
    __shared__ __align__(16) float red[NW][2][32][8];
    const int ti = int(blockIdx.y);
    if (ti >= ntiles[0]) return;
    const int e = tile_e[ti], s0 = tile_s[ti], nr = tile_n[ti];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, hh = lane >> 4;
    const int f0 = int(blockIdx.x) * 16;
    const int nsr = 2 * Il / 128;
    const uint8_t *wb = e < Er ? w + size_t(e) * 2 * Il * H : w2;
    const float *sb = e < Er ? ws + size_t(e) * nsr * NKB : ws2;
    const uint8_t *wg = wb + size_t(f0 + c) * H + 64 * hh;
    const uint8_t *wu = wg + size_t(Il) * H;
    const float *wsg = sb + size_t(f0 / 128) * NKB;
    const float *wsu = sb + size_t((Il + f0) / 128) * NKB;
    const uint8_t *xr[MT];
    const float *xsr[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int j = min(16 * t + c, nr - 1);
        const int tok = perm[s0 + j] / tokdiv;
        xr[t] = x + size_t(tok) * H + 64 * hh;
        xsr[t] = xs + size_t(tok) * NKB;
    }
    u4v wgr[NK][4], wur[NK][4];
#pragma unroll
    for (int i = 0; i < NK; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wgr[i][j] = *reinterpret_cast<const u4v *>(wg + size_t(wave + NW * i) * 128 + 16 * j);
            wur[i][j] = *reinterpret_cast<const u4v *>(wu + size_t(wave + NW * i) * 128 + 16 * j);
        }
    v8f ag[MT], au[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) ag[t] = au[t] = zero8();
#pragma unroll
    for (int i = 0; i < NK; ++i) {
        const int kb = wave + NW * i;
        v8f tg[MT], tu[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) tg[t] = tu[t] = zero8();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const u4v b = *reinterpret_cast<const u4v *>(xr[t] + size_t(kb) * 128 + 16 * j);
                tg[t] = wmma8(wgr[i][j].x, wgr[i][j].y, b.x, b.y, tg[t]);
                tg[t] = wmma8(wgr[i][j].z, wgr[i][j].w, b.z, b.w, tg[t]);
                tu[t] = wmma8(wur[i][j].x, wur[i][j].y, b.x, b.y, tu[t]);
                tu[t] = wmma8(wur[i][j].z, wur[i][j].w, b.z, b.w, tu[t]);
            }
        }
        const float sg = wsg[kb], su = wsu[kb];
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const float xv = xsr[t][kb];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                ag[t][q] = fmaf(tg[t][q], sg * xv, ag[t][q]);
                au[t][q] = fmaf(tu[t][q], su * xv, au[t][q]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        __syncthreads();
        {
            float4 *rg = reinterpret_cast<float4 *>(&red[wave][0][lane][0]), *ru = reinterpret_cast<float4 *>(&red[wave][1][lane][0]);
            rg[0] = make_float4(ag[t][0], ag[t][1], ag[t][2], ag[t][3]);
            rg[1] = make_float4(ag[t][4], ag[t][5], ag[t][6], ag[t][7]);
            ru[0] = make_float4(au[t][0], au[t][1], au[t][2], au[t][3]);
            ru[1] = make_float4(au[t][4], au[t][5], au[t][6], au[t][7]);
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            const int l = threadIdx.x, cc = l & 15, h2 = l >> 4, j = 16 * t + cc;
            if (j < nr) {
                uint32_t o[4];
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    float g[2], u[2];
#pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        if constexpr (NW == 8) {
                            g[d] = ((red[0][0][l][i + d] + red[1][0][l][i + d]) + (red[2][0][l][i + d] + red[3][0][l][i + d])) +
                                   ((red[4][0][l][i + d] + red[5][0][l][i + d]) + (red[6][0][l][i + d] + red[7][0][l][i + d]));
                            u[d] = ((red[0][1][l][i + d] + red[1][1][l][i + d]) + (red[2][1][l][i + d] + red[3][1][l][i + d])) +
                                   ((red[4][1][l][i + d] + red[5][1][l][i + d]) + (red[6][1][l][i + d] + red[7][1][l][i + d]));
                        } else {
                            float gs = 0.f, us = 0.f;
#pragma unroll
                            for (int q = 0; q < NW; ++q) gs += red[q][0][l][i + d], us += red[q][1][l][i + d];
                            g[d] = gs;
                            u[d] = us;
                        }
                    }
                    const float g0 = bf2f(f2bf(g[0])), u0 = bf2f(f2bf(u[0])), g1 = bf2f(f2bf(g[1])), u1 = bf2f(f2bf(u[1]));
                    o[i / 2] = uint32_t(f2bf(silu_f(g0) * u0)) | (uint32_t(f2bf(silu_f(g1) * u1)) << 16);
                }
                *reinterpret_cast<uint4 *>(hout + size_t(s0 + j) * Il + f0 + 8 * h2) = make_uint4(o[0], o[1], o[2], o[3]);
            }
        }
    }
}

// 4 floats -> 4 OCP e4m3 bytes (values already within +-448)
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
    int r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    r = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, r, true);
    return uint32_t(r);
}
// down: grid (2048 / 128, tiles), block 8 waves = 128 output features, each wave 16 features x the full K (Il); the epilogue
// scatters bf16 rows to y[perm[pos]] (pair order: the combine reads token t's rows contiguously).
// FQ: the activations are the bf16 rows h (not yet quantised): the block quantises its tile (per row x 128 columns, amax / 448:
// the arithmetic of q_act_quant) into LDS while the weight loads are in flight -- no separate quant launch, no h8 / hs.
template <int MT, bool FQ>
__global__ __launch_bounds__(256) void q4_dn_small_kernel(const uint8_t *__restrict__ w, const float *__restrict__ ws, int Il, int Er,
                                                          const uint8_t *__restrict__ w2, const float *__restrict__ ws2,
                                                          const uint8_t *__restrict__ hx, const float *__restrict__ hs,
                                                          const uint16_t *__restrict__ hbf, const int *__restrict__ perm,
                                                          const int *__restrict__ tile_e, const int *__restrict__ tile_s,
                                                          const int *__restrict__ tile_n, const int *__restrict__ ntiles, uint16_t *__restrict__ y) {
    constexpr int KBM = 4;  // Il <= 512
    __shared__ __align__(16) uint8_t xq[FQ ? 16 * MT : 1][FQ ? 512 + 16 : 1];
    __shared__ float xqs[FQ ? 16 * MT : 1][FQ ? KBM : 1];
    const int ti = int(blockIdx.y);
    if (ti >= ntiles[0]) return;
    const int e = tile_e[ti], s0 = tile_s[ti], nr = tile_n[ti];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, hh = lane >> 4;
    const int nkb = Il / 128;
    const int f0 = int(blockIdx.x) * 128 + wave * 16;
    const uint8_t *wr = (e < Er ? w + size_t(e) * H * Il : w2) + size_t(f0 + c) * Il + 64 * hh;
    const float *wsr = (e < Er ? ws + size_t(e) * (H / 128) * nkb : ws2) + size_t(f0 / 128) * nkb;
    u4v wc[KBM][4];
#pragma unroll
    for (int kb = 0; kb < KBM; ++kb)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (kb < nkb) wc[kb][j] = *reinterpret_cast<const u4v *>(wr + size_t(kb) * 128 + 16 * j);
    const uint8_t *xr[MT];
    const float *xsr[MT];
    if constexpr (FQ) {
        // jobs = (row, 128-column block); a wave takes one job at a time (lane = 4 columns)
        for (int job = wave; job < nr * nkb; job += 8) {
            const int r = job / nkb, kb = job % nkb;
            const uint2 u = *reinterpret_cast<const uint2 *>(hbf + size_t(s0 + r) * Il + kb * 128 + lane * 4);
            const float v[4] = {bf2f(uint16_t(u.x)), bf2f(uint16_t(u.x >> 16)), bf2f(uint16_t(u.y)), bf2f(uint16_t(u.y >> 16))};
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
            const float sc = am > 0.f ? am / 448.0f : 1.0f;
            float o[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = fminf(448.f, fmaxf(-448.f, v[i] / sc));
            *reinterpret_cast<uint32_t *>(&xq[r][kb * 128 + lane * 4]) = pack_fp8x4(o[0], o[1], o[2], o[3]);
            if (lane == 0) xqs[r][kb] = sc;
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int j = min(16 * t + c, nr - 1);
        if constexpr (FQ) {
            xr[t] = &xq[j][64 * hh];
            xsr[t] = &xqs[j][0];
        } else {
            xr[t] = hx + size_t(s0 + j) * Il + 64 * hh;
            xsr[t] = hs + size_t(s0 + j) * nkb;
        }
    }
    v8f acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = zero8();
#pragma unroll
    for (int kb = 0; kb < KBM; ++kb) {
        if (kb >= nkb) break;
        v8f tmp[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) tmp[t] = zero8();
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const u4v b = *reinterpret_cast<const u4v *>(xr[t] + size_t(kb) * 128 + 16 * j);
                tmp[t] = wmma8(wc[kb][j].x, wc[kb][j].y, b.x, b.y, tmp[t]);
                tmp[t] = wmma8(wc[kb][j].z, wc[kb][j].w, b.z, b.w, tmp[t]);
            }
        const float sw = wsr[kb];
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const float sc = sw * xsr[t][kb];
#pragma unroll
            for (int q = 0; q < 8; ++q) acc[t][q] = fmaf(tmp[t][q], sc, acc[t][q]);
        }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int j = 16 * t + c;
        if (j >= nr) continue;
        uint32_t o[4];
#pragma unroll
        for (int q = 0; q < 8; q += 2) o[q / 2] = uint32_t(f2bf(acc[t][q])) | (uint32_t(f2bf(acc[t][q + 1])) << 16);
        *reinterpret_cast<uint4 *>(y + size_t(perm[s0 + j]) * H + f0 + 8 * hh) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

// ---------------------------------------------------------------------------------- prefill-shaped grouped GEMM
// Block tile 128 features x 32*TT tokens of one expert tile (qwen_batch.hip w8a8_big_kernel with per-expert weights and
// gathered token rows); both operands staged in LDS per 128-column K block. GU: weight rows [gate | up] of 64 features,
// epilogue h = bf16(silu(bf16 g) * bf16 u) in sorted-row order; else (down) bf16 rows scattered to y[perm[pos]].
#define Q4_WROW(r) (GU ? ((((r) >> 4) & 1) ? F2 : 0) + f0 + (((r) >> 5) << 4) + ((r) & 15) : fb + (r))
template <int TT, bool GU>
__global__ __launch_bounds__(256) void q4_big_kernel(const uint8_t *__restrict__ w, const float *__restrict__ ws, int m, int n, int Er,
                                                     const uint8_t *__restrict__ w2, const float *__restrict__ ws2,
                                                     const uint8_t *__restrict__ x, const float *__restrict__ xs,
                                                     const int *__restrict__ perm, int tokdiv, const int *__restrict__ tile_e,
                                                     const int *__restrict__ tile_s, const int *__restrict__ tile_n,
                                                     const int *__restrict__ ntiles, uint16_t *__restrict__ out, int ldo) {
    __shared__ __align__(16) uint8_t wt[128][XS_PAD], xt[32 * TT][XS_PAD];
    __shared__ float xss[32 * TT];
    __shared__ int trow[32 * TT];
    const int ti = int(blockIdx.x);
    if (ti >= ntiles[0]) return;
    const int e = tile_e[ti], s0 = tile_s[ti], nr = tile_n[ti];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int wf = wave & 3, wk = wave >> 2;
    const int nkb = n / 128;
    const int fb = int(blockIdx.y) * 128;
    const int F2 = m / 2, f0 = int(blockIdx.y) * 64;
    if (e < Er) {
        w += size_t(e) * m * n;
        ws += size_t(e) * (m / 128) * nkb;
    } else {
        w = w2;
        ws = ws2;
    }
    for (int r = threadIdx.x; r < 32 * TT; r += 256) {
        const int pos = s0 + min(r, nr - 1);
        trow[r] = GU ? perm[pos] / tokdiv : pos;
    }
    __syncthreads();
    v8f acc[2][TT];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[a][t] = zero8();
    u4v rw[4], rx[TT];
#define Q4_GLOAD(kb)                                                                                        \
    _Pragma("unroll") for (int p = 0; p < 4; ++p) {                                                         \
        const int i = threadIdx.x + 256 * p, r = i >> 3, qq = i & 7;                                        \
        rw[p] = *reinterpret_cast<const u4v *>(w + size_t(Q4_WROW(r)) * n + size_t(kb) * 128 + qq * 16);    \
        if (p < TT) rx[p] = *reinterpret_cast<const u4v *>(x + size_t(trow[r]) * n + size_t(kb) * 128 + qq * 16); \
    }
    Q4_GLOAD(0);
    const float *wsr = ws + size_t(GU ? f0 / 128 : fb / 128) * nkb;
    const float *wsr2 = ws + size_t(GU ? (F2 + f0) / 128 : fb / 128) * nkb;
    for (int kb = 0; kb < nkb; ++kb) {
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i = threadIdx.x + 256 * p, r = i >> 3, qq = i & 7;
            *reinterpret_cast<u4v *>(&wt[r][qq * 16]) = rw[p];
            if (p < TT) *reinterpret_cast<u4v *>(&xt[r][qq * 16]) = rx[p];
        }
        if (threadIdx.x < 32 * TT) xss[threadIdx.x] = xs[size_t(trow[threadIdx.x]) * nkb + kb];
        __syncthreads();
        Q4_GLOAD(min(kb + 1, nkb - 1));
        const float sw = wsr[kb], sw2 = GU ? wsr2[kb] : sw;
        v8f tmp[2][TT];
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int t = 0; t < TT; ++t) tmp[a][t] = zero8();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            u4v av[2], bv[TT];
#pragma unroll
            for (int a = 0; a < 2; ++a) av[a] = *reinterpret_cast<const u4v *>(&wt[wf * 32 + 16 * a + c][32 * j + 16 * h]);
#pragma unroll
            for (int t = 0; t < TT; ++t) bv[t] = *reinterpret_cast<const u4v *>(&xt[wk * 16 * TT + 16 * t + c][32 * j + 16 * h]);
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    tmp[a][t] = wmma8(av[a].x, av[a].y, bv[t].x, bv[t].y, tmp[a][t]);
                    tmp[a][t] = wmma8(av[a].z, av[a].w, bv[t].z, bv[t].w, tmp[a][t]);
                }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float xv = xss[wk * 16 * TT + 16 * t + c];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const float sc = ((GU && a == 1) ? sw2 : sw) * xv;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[a][t][i] = fmaf(tmp[a][t][i], sc, acc[a][t][i]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const int rr = wk * 16 * TT + 16 * t + c;
        if (rr >= nr) continue;
        if (GU) {
            uint32_t o[4];
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const float g0 = bf2f(f2bf(acc[0][t][i])), u0 = bf2f(f2bf(acc[1][t][i]));
                const float g1 = bf2f(f2bf(acc[0][t][i + 1])), u1 = bf2f(f2bf(acc[1][t][i + 1]));
                o[i / 2] = uint32_t(f2bf(silu_f(g0) * u0)) | (uint32_t(f2bf(silu_f(g1) * u1)) << 16);
            }
            *reinterpret_cast<uint4 *>(out + size_t(s0 + rr) * ldo + f0 + wf * 16 + 8 * h) = make_uint4(o[0], o[1], o[2], o[3]);
            continue;
        }
        const size_t orow = size_t(perm[s0 + rr]) * ldo;
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            uint32_t o[4];
#pragma unroll
            for (int i = 0; i < 8; i += 2) o[i / 2] = uint32_t(f2bf(acc[a][t][i])) | (uint32_t(f2bf(acc[a][t][i + 1])) << 16);
            *reinterpret_cast<uint4 *>(out + orow + fb + wf * 32 + 16 * a + 8 * h) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
}
#undef Q4_GLOAD

// 16-byte store / load at system scope (bypass the L2: coherent with the peer GPU through host memory, no fences needed)
__device__ __forceinline__ void st_sys16(void *p, uint4 v) {
    uint64_t *q = static_cast<uint64_t *>(p);
    __hip_atomic_store(q, (uint64_t(v.y) << 32) | v.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(q + 1, (uint64_t(v.w) << 32) | v.z, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint4 ld_sys16(const void *p) {
    const uint64_t *q = static_cast<const uint64_t *>(p);
    const uint64_t a = __hip_atomic_load(q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM), b = __hip_atomic_load(q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return make_uint4(uint32_t(a), uint32_t(a >> 32), uint32_t(b), uint32_t(b >> 32));
}

// ------------------------------------------------------------------------------------------------------ combine
__global__ __launch_bounds__(256) void q4_combine_kernel(const uint16_t *__restrict__ y, const float *__restrict__ wgt, int slots,
                                                         uint16_t *__restrict__ out, Q4ArMirror mir) {
    const int t = int(blockIdx.x), col = threadIdx.x * 8;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int k = 0; k < slots; ++k) {
        const float wk = wgt[size_t(t) * slots + k];
        if (wk == 0.f) continue;  // dropped pair (expert on another GPU): its y row was never written
        const uint4 v = *reinterpret_cast<const uint4 *>(y + (size_t(t) * slots + k) * H + col);
        const uint32_t vw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[2 * i] = fmaf(wk, bf2f(uint16_t(vw[i])), acc[2 * i]);
            acc[2 * i + 1] = fmaf(wk, bf2f(uint16_t(vw[i] >> 16)), acc[2 * i + 1]);
        }
    }
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = uint32_t(f2bf(acc[2 * i])) | (uint32_t(f2bf(acc[2 * i + 1])) << 16);
    *reinterpret_cast<uint4 *>(out + size_t(t) * H + col) = make_uint4(o[0], o[1], o[2], o[3]);
    if (mir.ll) q4_st_ll16(mir, size_t(t) * H + col, make_uint4(o[0], o[1], o[2], o[3]));
    else if (mir.hbase) {  // all-reduce host slot of the round
        st_sys16(reinterpret_cast<uint16_t *>(mir.hbase + size_t(*mir.seq % unsigned(mir.nslot)) * mir.slot_bytes) + size_t(t) * H + col, make_uint4(o[0], o[1], o[2], o[3]));
    }
}

inline size_t al(size_t b) { return (b + 255) & ~size_t(255); }
}  // namespace

// ---------------------------------------------------------------------------------------------- host launchers
size_t q4_moe_plan_bytes(int T, int slots, int E, int tm) {
    const int P = T * slots, nb = (P + PCH - 1) / PCH, maxtiles = std::min(E, P) + P / tm + 1;
    return al(size_t(E) * 4) + al(size_t(E + 1) * 4) + al(size_t(P) * 4) + al(size_t(maxtiles) * 4) * 3 + 256 + al(size_t(nb) * E * 4) * 2;
}
void q4_moe_plan_layout(Q4MoePlan &p, void *base, int T, int slots, int E, int tm) {
    if (E > 512) throw std::runtime_error("q4_moe_plan: at most 512 experts");
    p.T = T;
    p.E = E;
    p.tm = tm;
    p.P = T * slots;
    p.nb = (p.P + PCH - 1) / PCH;
    p.maxtiles = std::min(E, p.P) + p.P / tm + 1;
    char *b = static_cast<char *>(base);
    auto take = [&](size_t bytes) {
        int *r = reinterpret_cast<int *>(b);
        b += al(bytes);
        return r;
    };
    p.counts = take(size_t(E) * 4);
    p.offs = take(size_t(E + 1) * 4);
    p.perm = take(size_t(p.P) * 4);
    p.tile_e = take(size_t(p.maxtiles) * 4);
    p.tile_s = take(size_t(p.maxtiles) * 4);
    p.tile_n = take(size_t(p.maxtiles) * 4);
    p.ntiles = take(4);
    p.hist = take(size_t(p.nb) * E * 4);
    p.blkoff = take(size_t(p.nb) * E * 4);
}
void q4_router_logits(const uint16_t *x, int ldx, int T, const uint16_t *w, int m, float *logits, hipStream_t st) {
    q4_router_gemm_kernel<<<dim3(unsigned(m / 16), unsigned((T + 15) / 16)), 128, 0, st>>>(w, x, ldx, T, logits, m);
    HIP_CHECK(hipGetLastError());
}
void q4_router_logits16(const uint16_t *x, int ldx, int T, const uint16_t *w, int m, float *logits, hipStream_t st) {
    q4_router_gemm16_kernel<<<dim3(unsigned(m / 16), unsigned((T + 15) / 16)), 512, 0, st>>>(w, x, ldx, T, logits, m);
    HIP_CHECK(hipGetLastError());
}
void q4_router_topk(const float *logits, int m, int E, int T, int slots, int ep_base, int ep_n, int *idx, float *wgt, hipStream_t st) {
    q4_router_topk_kernel<<<unsigned((T + 7) / 8), 256, 0, st>>>(logits, m, E, T, slots, ep_base, ep_n, idx, wgt);
    HIP_CHECK(hipGetLastError());
}
void q4_moe_plan(const int *idx, Q4MoePlan &p, hipStream_t st) {
    if (p.P <= PSMALL) {
        q4_plan_small_kernel<<<1, 512, 0, st>>>(idx, p.P, p.E, p.tm, p.maxtiles, p.counts, p.offs, p.perm, p.tile_e, p.tile_s, p.tile_n, p.ntiles);
    } else {
        HIP_CHECK(hipMemsetAsync(p.counts, 0, size_t(p.E) * 4, st));
        q4_count_kernel<<<unsigned(p.nb), 512, 0, st>>>(idx, p.P, p.E, p.counts);
        q4_scan_kernel<<<1, 512, 0, st>>>(p.E, p.tm, p.maxtiles, p.counts, p.offs, p.hist, p.tile_e, p.tile_s, p.tile_n, p.ntiles);
        q4_scatter_kernel<<<unsigned(p.nb), 512, 0, st>>>(idx, p.P, p.hist, p.perm);
    }
    HIP_CHECK(hipGetLastError());
}
void q4_router_fused(const uint16_t *x, int ldx, const uint16_t *w, int m, float *logits, int E_router, int slots, int ep_base, int ep_n, int *idx,
                     float *wgt, Q4MoePlan &p, hipStream_t st) {
    if (p.T > 16 || p.P > PSMALL || m % 16) throw std::runtime_error("q4_router_fused: T <= 16");
    q4_router_fused_kernel<<<unsigned(m / 16), 512, 0, st>>>(w, x, ldx, p.T, m, logits, E_router, slots, ep_base, ep_n, p.E, p.tm, p.maxtiles, idx, wgt,
                                                             p.counts, p.offs, p.perm, p.tile_e, p.tile_s, p.tile_n, p.ntiles);
    HIP_CHECK(hipGetLastError());
}
void q4_route_plan(const float *logits, int m, int E_router, int slots, int ep_base, int ep_n, int *idx, float *wgt, Q4MoePlan &p, hipStream_t st) {
    if (p.P > PSMALL) {
        q4_router_topk(logits, m, E_router, p.T, slots, ep_base, ep_n, idx, wgt, st);
        q4_moe_plan(idx, p, st);
        return;
    }
    q4_route_plan_kernel<<<1, 512, 0, st>>>(logits, m, E_router, p.T, slots, ep_base, ep_n, p.E, p.tm, p.maxtiles, idx, wgt, p.counts, p.offs, p.perm,
                                             p.tile_e, p.tile_s, p.tile_n, p.ntiles);
    HIP_CHECK(hipGetLastError());
}
static void check_experts(const Q4Experts &w) {
    if (w.Il % 128 || w.Il > 512) throw std::runtime_error("q4 experts: Il must be a multiple of 128 and <= 512");
}
void q4_gateup_small(const Q4Experts &r, const Q4Experts &sh, const uint8_t *x8, const float *xs, const Q4MoePlan &p, int slots, int mt,
                     uint16_t *h, hipStream_t st) {
    check_experts(r);
    if (p.tm != 16 * mt) throw std::runtime_error("q4_gateup_small: plan tm must be 16 * mt");
    const dim3 grid(unsigned(r.Il / 16), unsigned(p.maxtiles));
    static const bool gu16 = std::getenv("Q4_GU16") != nullptr;  // 16 K-split waves (one K block each) for single-tile decode
    static const int rowinv = std::getenv("QWEN4_ROWINV") ? std::atoi(std::getenv("QWEN4_ROWINV")) : 0;  // ... and for 2 / 4 token tiles
    if (gu16 && (mt == 1 || rowinv >= 2 || (rowinv == 1 && p.T <= 64))) {                                // (row-count invariant arithmetic)
#define L16(M) q4_gu_small_kernel<M, 16><<<grid, 512, 0, st>>>(r.wgu, r.sgu, r.Il, r.E, sh.wgu, sh.sgu, x8, xs, p.perm, slots, p.tile_e, p.tile_s, p.tile_n, p.ntiles, h)
        if (mt == 1) L16(1);
        else if (mt == 2) L16(2);
        else if (mt == 4) L16(4);
        else throw std::runtime_error("q4_gateup_small: mt in {1, 2, 4}");
#undef L16
        HIP_CHECK(hipGetLastError());
        return;
    }
#define L(M) q4_gu_small_kernel<M, 8><<<grid, 256, 0, st>>>(r.wgu, r.sgu, r.Il, r.E, sh.wgu, sh.sgu, x8, xs, p.perm, slots, p.tile_e, p.tile_s, p.tile_n, p.ntiles, h)
    if (mt == 1) L(1);
    else if (mt == 2) L(2);
    else if (mt == 4) L(4);
    else throw std::runtime_error("q4_gateup_small: mt in {1, 2, 4}");
#undef L
    HIP_CHECK(hipGetLastError());
}
void q4_gateup_big(const Q4Experts &r, const Q4Experts &sh, const uint8_t *x8, const float *xs, const Q4MoePlan &p, int slots, uint16_t *h,
                   hipStream_t st) {
    check_experts(r);
    if (p.tm != 128 || r.Il % 64) throw std::runtime_error("q4_gateup_big: plan tm must be 128");
    q4_big_kernel<4, true><<<dim3(unsigned(p.maxtiles), unsigned(r.Il / 64)), 256, 0, st>>>(
        r.wgu, r.sgu, 2 * r.Il, H, r.E, sh.wgu, sh.sgu, x8, xs, p.perm, slots, p.tile_e, p.tile_s, p.tile_n, p.ntiles, h, r.Il);
    HIP_CHECK(hipGetLastError());
}
void q4_down_small(const Q4Experts &r, const Q4Experts &sh, const uint8_t *h8, const float *hs, const Q4MoePlan &p, int mt, uint16_t *y,
                   hipStream_t st) {
    check_experts(r);
    if (p.tm != 16 * mt) throw std::runtime_error("q4_down_small: plan tm must be 16 * mt");
    const dim3 grid(unsigned(H / 128), unsigned(p.maxtiles));
#define L(M) q4_dn_small_kernel<M, false><<<grid, 256, 0, st>>>(r.wd, r.sd, r.Il, r.E, sh.wd, sh.sd, h8, hs, nullptr, p.perm, p.tile_e, p.tile_s, p.tile_n, p.ntiles, y)
    if (mt == 1) L(1);
    else if (mt == 2) L(2);
    else if (mt == 4) L(4);
    else throw std::runtime_error("q4_down_small: mt in {1, 2, 4}");
#undef L
    HIP_CHECK(hipGetLastError());
}
void q4_down_small_fq(const Q4Experts &r, const Q4Experts &sh, const uint16_t *h, const Q4MoePlan &p, int mt, uint16_t *y, hipStream_t st) {
    check_experts(r);
    if (p.tm != 16 * mt) throw std::runtime_error("q4_down_small_fq: plan tm must be 16 * mt");
    const dim3 grid(unsigned(H / 128), unsigned(p.maxtiles));
#define L(M) q4_dn_small_kernel<M, true><<<grid, 256, 0, st>>>(r.wd, r.sd, r.Il, r.E, sh.wd, sh.sd, nullptr, nullptr, h, p.perm, p.tile_e, p.tile_s, p.tile_n, p.ntiles, y)
    if (mt == 1) L(1);
    else if (mt == 2) L(2);
    else if (mt == 4) L(4);
    else throw std::runtime_error("q4_down_small_fq: mt in {1, 2, 4}");
#undef L
    HIP_CHECK(hipGetLastError());
}
void q4_down_big(const Q4Experts &r, const Q4Experts &sh, const uint8_t *h8, const float *hs, const Q4MoePlan &p, uint16_t *y,
                 hipStream_t st) {
    check_experts(r);
    if (p.tm != 128) throw std::runtime_error("q4_down_big: plan tm must be 128");
    q4_big_kernel<4, false><<<dim3(unsigned(p.maxtiles), unsigned(H / 128)), 256, 0, st>>>(
        r.wd, r.sd, H, r.Il, r.E, sh.wd, sh.sd, h8, hs, p.perm, 1, p.tile_e, p.tile_s, p.tile_n, p.ntiles, y, H);
    HIP_CHECK(hipGetLastError());
}
void q4_moe_combine(const uint16_t *y, const float *wgt, int slots, int T, uint16_t *out, hipStream_t st, const Q4ArMirror *mirror) {
    q4_combine_kernel<<<unsigned(T), 256, 0, st>>>(y, wgt, slots, out, mirror ? *mirror : Q4ArMirror{});
    HIP_CHECK(hipGetLastError());
}

// ----------------------------------------------------------------------------------------------- whole layer
namespace {
struct MoeWs {
    size_t x8, xs, logits, idx, wgt, plan, h, h8, hs, y, total;
};
MoeWs ws_layout(int T, int El, int Il, int m, bool shared) {
    MoeWs w{};
    const int slots = shared ? 9 : 8;
    const size_t P = size_t(T) * slots;
    size_t o = 0;
    auto take = [&](size_t b) {
        const size_t r = o;
        o += al(b);
        return r;
    };
    w.x8 = take(size_t(T) * H);
    w.xs = take(size_t(T) * NKB * 4);
    w.logits = take(size_t(T) * m * 4);
    w.idx = take(P * 4);
    w.wgt = take(P * 4);
    w.plan = take(q4_moe_plan_bytes(T, slots, El + (shared ? 1 : 0), 16));
    w.h = take(P * Il * 2);
    w.h8 = take(P * Il);
    w.hs = take(P * (Il / 128) * 4);
    w.y = take(P * H * 2);
    w.total = o;
    return w;
}
}  // namespace
size_t q4_moe_workspace_bytes(int T, int E_local, int Il, bool with_shared) { return ws_layout(T, E_local, Il, 272, with_shared).total; }

void q4_moe_forward(const Q4MoeWeights &w, const uint16_t *x, int T, void *workspace, uint16_t *out, int path, hipStream_t st,
                    const Q4ArMirror *mirror, const uint8_t *x8_in, const float *xs_in, Q4MoeRaw *raw) {
    static const int big_min = std::getenv("Q4_MOE_BIG_MIN") ? std::atoi(std::getenv("Q4_MOE_BIG_MIN")) : 1024;
    const int El = w.routed.E, Il = w.routed.Il, slots = w.with_shared ? 9 : 8, P = T * slots;
    const MoeWs L = ws_layout(T, El, Il, w.router_rows, w.with_shared);
    char *ws = static_cast<char *>(workspace);
    static const bool poison = std::getenv("Q4_POISON") != nullptr;  // debug: 0xFF into the whole workspace before every call (uninitialised reads -> NaN)
    if (poison) HIP_CHECK(hipMemsetAsync(ws, 0xFF, L.total, st));
    const bool big = path == 2 || (path == 0 && T >= big_min);
    const int mt = T <= 16 ? 1 : (T <= 32 ? 2 : 4), tm = big ? 128 : 16 * mt;
    const uint8_t *x8 = x8_in ? x8_in : reinterpret_cast<uint8_t *>(ws + L.x8);
    const float *xs = xs_in ? xs_in : reinterpret_cast<float *>(ws + L.xs);
    float *logits = reinterpret_cast<float *>(ws + L.logits);
    int *idx = reinterpret_cast<int *>(ws + L.idx);
    float *wgt = reinterpret_cast<float *>(ws + L.wgt);
    Q4MoePlan pl;
    q4_moe_plan_layout(pl, ws + L.plan, T, slots, El + (w.with_shared ? 1 : 0), tm);
    uint16_t *h = reinterpret_cast<uint16_t *>(ws + L.h), *y = reinterpret_cast<uint16_t *>(ws + L.y);
    uint8_t *h8 = reinterpret_cast<uint8_t *>(ws + L.h8);
    float *hs = reinterpret_cast<float *>(ws + L.hs);

    static const bool fuse_router = std::getenv("QWEN4_MOE_FUSE") != nullptr;  // item 4: router GEMM + route + plan in one launch (T <= 16)
    if (!x8_in) q_act_quant(x, H, T, H, reinterpret_cast<uint8_t *>(ws + L.x8), reinterpret_cast<float *>(ws + L.xs), st);
    const int ep_n = w.routed.E == w.E_global ? 0 : w.routed.E;
    // QWEN4_ROWINV: passes of more than 16 rows use the fused router's arithmetic too, so a token's routing does not depend on the pass's
    // row count (batched MTP greedy == plain greedy; =2 also packed prefill == alone below 1024 rows)
    // QWEN4_ROWINV=1: decode-shaped passes (T <= 64: verify, plain decode B > 16, short prefill pieces); =2: every T (packed prefill too,
    // ~1-3 % slower prefill; passes >= 1024 rows still take the big MoE GEMM, so packed == alone is not complete there anyway)
    static const int rowinv = std::getenv("QWEN4_ROWINV") ? std::atoi(std::getenv("QWEN4_ROWINV")) : 0;
    if (fuse_router && T <= 16 && P <= 4096) {
        q4_router_fused(x, H, w.router, w.router_rows, logits, w.E_global, slots, w.ep_base, ep_n, idx, wgt, pl, st);
    } else if (fuse_router && (rowinv >= 2 || (rowinv == 1 && T <= 64))) {
        q4_router_logits16(x, H, T, w.router, w.router_rows, logits, st);
        q4_route_plan(logits, w.router_rows, w.E_global, slots, w.ep_base, ep_n, idx, wgt, pl, st);
    } else {
        q4_router_logits(x, H, T, w.router, w.router_rows, logits, st);
        q4_route_plan(logits, w.router_rows, w.E_global, slots, w.ep_base, ep_n, idx, wgt, pl, st);
    }
    if (big) {
        q4_gateup_big(w.routed, w.shared, x8, xs, pl, slots, h, st);
        q_act_quant(h, Il, P, Il, h8, hs, st);
        q4_down_big(w.routed, w.shared, h8, hs, pl, y, st);
    } else {
        q4_gateup_small(w.routed, w.shared, x8, xs, pl, slots, mt, h, st);
        if (mt <= 2) {
            q4_down_small_fq(w.routed, w.shared, h, pl, mt, y, st);  // fused quant: wins up to 32 tokens
        } else {
            q_act_quant(h, Il, P, Il, h8, hs, st);  // 64-row tiles: the per-block redundant quantisation costs more than the launch
            q4_down_small(w.routed, w.shared, h8, hs, pl, mt, y, st);
        }
    }
    if (raw) {  // the consumer (q4_hc_write_ar) combines
        raw->y = y;
        raw->wgt = wgt;
        raw->slots = slots;
        return;
    }
    q4_moe_combine(y, wgt, slots, T, out, st, mirror);
}
}  // namespace behemoth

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
// one wave per token: logits row (E <= 256: lane owns e = lane + 32 i)
__global__ __launch_bounds__(256) void q4_router_topk_kernel(const float *__restrict__ logits, int m, int E, int T, int *__restrict__ idx,
                                                             float *__restrict__ wgt, float *__restrict__ sgate) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = int(blockIdx.x) * 8 + wave;
    if (t >= T) return;
    const float *row = logits + size_t(t) * m;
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
    float vals[8];
    int ids[8];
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
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            idx[size_t(t) * 8 + k] = ids[k];
            wgt[size_t(t) * 8 + k] = vals[k] / tot;
        }
        sgate[t] = 1.0f / (1.0f + expf(-row[E]));
    }
}

// ------------------------------------------------------------------------------------------------- sort / plan
// pass 1: grid nb = ceil(P / 256), block 256: hist[b][e] = pairs of expert e in the block's 256 pairs
__global__ __launch_bounds__(256) void q4_count_kernel(const int *__restrict__ idx, int P, int E, int *__restrict__ hist) {
    __shared__ int sidx[256];
    const int p = int(blockIdx.x) * 256 + threadIdx.x;
    sidx[threadIdx.x] = p < P ? idx[p] : -1;
    __syncthreads();
    if (int(threadIdx.x) < E) {
        int c = 0;
        for (int j = 0; j < 256; ++j) c += sidx[j] == int(threadIdx.x);
        hist[size_t(blockIdx.x) * E + threadIdx.x] = c;
    }
}
// pass 2: one block, thread = expert: per-block offsets (in pair order), counts, exclusive scans, tile lists
__global__ __launch_bounds__(256) void q4_scan_kernel(const int *__restrict__ hist, int nb, int E, int tm, int maxtiles, int *counts,
                                                      int *offs, int *__restrict__ blkoff, int *tile_e, int *tile_s, int *tile_n,
                                                      int *ntiles) {
    __shared__ int sc[256], st[256];
    const int e = threadIdx.x;
    int run = 0;
    if (e < E) {
        for (int b = 0; b < nb; ++b) {
            blkoff[size_t(b) * E + e] = run;
            run += hist[size_t(b) * E + e];
        }
        counts[e] = run;
    }
    const int nt = (run + tm - 1) / tm;
    sc[e] = e < E ? run : 0;
    st[e] = e < E ? nt : 0;
    __syncthreads();
    for (int d = 1; d < 256; d <<= 1) {  // Hillis-Steele inclusive scans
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
}
// pass 3: sorted position of every pair (deterministic: expert-major, pair order inside an expert)
__global__ __launch_bounds__(256) void q4_scatter_kernel(const int *__restrict__ idx, int P, int E, const int *__restrict__ offs,
                                                         const int *__restrict__ blkoff, int *__restrict__ perm) {
    __shared__ int sidx[256];
    const int p = int(blockIdx.x) * 256 + threadIdx.x;
    sidx[threadIdx.x] = p < P ? idx[p] : -1;
    __syncthreads();
    if (int(threadIdx.x) < E) {
        int pos = offs[threadIdx.x] + blkoff[size_t(blockIdx.x) * E + threadIdx.x];
        for (int j = 0; j < 256; ++j)
            if (sidx[j] == int(threadIdx.x)) perm[pos++] = int(blockIdx.x) * 256 + j;
    }
}
__global__ void q4_identity_plan_kernel(int T, int tm, int maxtiles, int *perm, int *counts, int *offs, int *tile_e, int *tile_s, int *tile_n,
                                        int *ntiles) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < T) perm[i] = i;
    const int nt = (T + tm - 1) / tm;
    if (i < nt && i < maxtiles) {
        tile_e[i] = 0;
        tile_s[i] = i * tm;
        tile_n[i] = min(tm, T - i * tm);
    }
    if (i == 0) {
        ntiles[0] = nt;
        counts[0] = T;
        offs[0] = 0;
        offs[1] = T;
    }
}

// --------------------------------------------------------------------------------- decode-shaped grouped GEMMs
// WMMA operand layout (see qwen_batch.hip): lane l -> A row (feature) l%16 / B column (token) l%16; for the k-step pair j of a
// 128-column block lane half h holds the 16 bytes [64h + 16j, +16) of the block for both operands; D: lane holds features
// 8*(l/16)+i (i < 8) of token l%16.
//
// gate|up: grid (Il / 16, tiles), block 8 waves; a block = 16 features of gate AND up of one expert tile; the 8 waves split the
// 16 K blocks (2 each), the tile's 16*MT tokens are read straight from global (rows via perm), partial sums meet in LDS
// (fixed order) and the epilogue writes h = bf16(silu(bf16(g)) * bf16(u)) in sorted-row order.
template <int MT>
__global__ __launch_bounds__(256) void q4_gu_small_kernel(const uint8_t *__restrict__ w, const float *__restrict__ ws, int Il,
                                                          const uint8_t *__restrict__ x, const float *__restrict__ xs,
                                                          const int *__restrict__ perm, int tokdiv, const int *__restrict__ tile_e,
                                                          const int *__restrict__ tile_s, const int *__restrict__ tile_n,
                                                          const int *__restrict__ ntiles, uint16_t *__restrict__ hout) {
    constexpr int NK = NKB / 8;
    __shared__ __align__(16) float red[8][2][32][8];
    const int ti = int(blockIdx.y);
    if (ti >= ntiles[0]) return;
    const int e = tile_e[ti], s0 = tile_s[ti], nr = tile_n[ti];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, hh = lane >> 4;
    const int f0 = int(blockIdx.x) * 16;
    const uint8_t *wg = w + (size_t(e) * 2 * Il + f0 + c) * H + 64 * hh;
    const uint8_t *wu = wg + size_t(Il) * H;
    const int nsr = 2 * Il / 128;
    const float *wsg = ws + (size_t(e) * nsr + f0 / 128) * NKB;
    const float *wsu = ws + (size_t(e) * nsr + (Il + f0) / 128) * NKB;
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
            wgr[i][j] = *reinterpret_cast<const u4v *>(wg + size_t(wave + 8 * i) * 128 + 16 * j);
            wur[i][j] = *reinterpret_cast<const u4v *>(wu + size_t(wave + 8 * i) * 128 + 16 * j);
        }
    v8f ag[MT], au[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) ag[t] = au[t] = zero8();
#pragma unroll
    for (int i = 0; i < NK; ++i) {
        const int kb = wave + 8 * i;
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
                        g[d] = ((red[0][0][l][i + d] + red[1][0][l][i + d]) + (red[2][0][l][i + d] + red[3][0][l][i + d])) +
                               ((red[4][0][l][i + d] + red[5][0][l][i + d]) + (red[6][0][l][i + d] + red[7][0][l][i + d]));
                        u[d] = ((red[0][1][l][i + d] + red[1][1][l][i + d]) + (red[2][1][l][i + d] + red[3][1][l][i + d])) +
                               ((red[4][1][l][i + d] + red[5][1][l][i + d]) + (red[6][1][l][i + d] + red[7][1][l][i + d]));
                    }
                    const float g0 = bf2f(f2bf(g[0])), u0 = bf2f(f2bf(u[0])), g1 = bf2f(f2bf(g[1])), u1 = bf2f(f2bf(u[1]));
                    o[i / 2] = uint32_t(f2bf(silu_f(g0) * u0)) | (uint32_t(f2bf(silu_f(g1) * u1)) << 16);
                }
                *reinterpret_cast<uint4 *>(hout + size_t(s0 + j) * Il + f0 + 8 * h2) = make_uint4(o[0], o[1], o[2], o[3]);
            }
        }
    }
}

// down: grid (2048 / 128, tiles), block 8 waves = 128 output features, each wave 16 features x the full K (Il); the epilogue
// scatters bf16 rows to y[perm[pos]] (pair order: the combine reads token t's 8 rows contiguously)
template <int MT>
__global__ __launch_bounds__(256) void q4_dn_small_kernel(const uint8_t *__restrict__ w, const float *__restrict__ ws, int Il,
                                                          const uint8_t *__restrict__ hx, const float *__restrict__ hs,
                                                          const int *__restrict__ perm, const int *__restrict__ tile_e,
                                                          const int *__restrict__ tile_s, const int *__restrict__ tile_n,
                                                          const int *__restrict__ ntiles, uint16_t *__restrict__ y) {
    constexpr int KBM = 4;  // Il <= 512
    const int ti = int(blockIdx.y);
    if (ti >= ntiles[0]) return;
    const int e = tile_e[ti], s0 = tile_s[ti], nr = tile_n[ti];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, hh = lane >> 4;
    const int nkb = Il / 128;
    const int f0 = int(blockIdx.x) * 128 + wave * 16;
    const uint8_t *wr = w + (size_t(e) * H + f0 + c) * Il + 64 * hh;
    const float *wsr = ws + (size_t(e) * (H / 128) + f0 / 128) * nkb;
    const uint8_t *xr[MT];
    const float *xsr[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int j = min(16 * t + c, nr - 1);
        xr[t] = hx + size_t(s0 + j) * Il + 64 * hh;
        xsr[t] = hs + size_t(s0 + j) * nkb;
    }
    u4v wc[KBM][4];
#pragma unroll
    for (int kb = 0; kb < KBM; ++kb)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (kb < nkb) wc[kb][j] = *reinterpret_cast<const u4v *>(wr + size_t(kb) * 128 + 16 * j);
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
__global__ __launch_bounds__(256) void q4_big_kernel(const uint8_t *__restrict__ w, const float *__restrict__ ws, int m, int n,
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
    w += size_t(e) * m * n;
    ws += size_t(e) * (m / 128) * nkb;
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

// ------------------------------------------------------------------------------------------------------ combine
__global__ __launch_bounds__(256) void q4_combine_kernel(const uint16_t *__restrict__ y, const float *__restrict__ wgt,
                                                         const uint16_t *__restrict__ ys, const float *__restrict__ sgate,
                                                         uint16_t *__restrict__ out) {
    const int t = int(blockIdx.x), col = threadIdx.x * 8;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float wk = wgt[size_t(t) * 8 + k];
        const uint4 v = *reinterpret_cast<const uint4 *>(y + (size_t(t) * 8 + k) * H + col);
        const uint32_t vw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[2 * i] = fmaf(wk, bf2f(uint16_t(vw[i])), acc[2 * i]);
            acc[2 * i + 1] = fmaf(wk, bf2f(uint16_t(vw[i] >> 16)), acc[2 * i + 1]);
        }
    }
    if (ys) {
        const float sg = sgate[t];
        const uint4 v = *reinterpret_cast<const uint4 *>(ys + size_t(t) * H + col);
        const uint32_t vw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[2 * i] = fmaf(sg, bf2f(uint16_t(vw[i])), acc[2 * i]);
            acc[2 * i + 1] = fmaf(sg, bf2f(uint16_t(vw[i] >> 16)), acc[2 * i + 1]);
        }
    }
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = uint32_t(f2bf(acc[2 * i])) | (uint32_t(f2bf(acc[2 * i + 1])) << 16);
    *reinterpret_cast<uint4 *>(out + size_t(t) * H + col) = make_uint4(o[0], o[1], o[2], o[3]);
}

inline size_t al(size_t b) { return (b + 255) & ~size_t(255); }
}  // namespace

// ---------------------------------------------------------------------------------------------- host launchers
size_t q4_moe_plan_bytes(int T, int E, int tm) {
    const int P = T * Q4_TOPK, nb = (P + 255) / 256, maxtiles = std::min(E, P) + P / tm + 1;
    return al(size_t(E) * 4) * 2 + al(size_t(P) * 4) + al(size_t(maxtiles) * 4) * 3 + 256 + al(size_t(nb) * E * 4) * 2 + al(size_t(E + 1) * 4);
}
void q4_moe_plan_layout(Q4MoePlan &p, void *base, int T, int E, int tm) {
    if (E > 256) throw std::runtime_error("q4_moe_plan: E <= 256");
    p.T = T;
    p.E = E;
    p.tm = tm;
    p.P = T * Q4_TOPK;
    p.nb = (p.P + 255) / 256;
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
void q4_router_topk(const float *logits, int m, int E, int T, int *idx, float *wgt, float *sgate, hipStream_t st) {
    q4_router_topk_kernel<<<unsigned((T + 7) / 8), 256, 0, st>>>(logits, m, E, T, idx, wgt, sgate);
    HIP_CHECK(hipGetLastError());
}
void q4_moe_plan(const int *idx, Q4MoePlan &p, hipStream_t st) {
    q4_count_kernel<<<unsigned(p.nb), 256, 0, st>>>(idx, p.P, p.E, p.hist);
    q4_scan_kernel<<<1, 256, 0, st>>>(p.hist, p.nb, p.E, p.tm, p.maxtiles, p.counts, p.offs, p.blkoff, p.tile_e, p.tile_s, p.tile_n,
                                      p.ntiles);
    q4_scatter_kernel<<<unsigned(p.nb), 256, 0, st>>>(idx, p.P, p.E, p.offs, p.blkoff, p.perm);
    HIP_CHECK(hipGetLastError());
}
void q4_moe_plan_identity(Q4MoePlan &p, hipStream_t st) {
    const int n = std::max(p.T, 1);
    q4_identity_plan_kernel<<<unsigned((n + 255) / 256), 256, 0, st>>>(p.T, p.tm, p.maxtiles, p.perm, p.counts, p.offs, p.tile_e,
                                                                        p.tile_s, p.tile_n, p.ntiles);
    HIP_CHECK(hipGetLastError());
}
static void check_experts(const Q4Experts &w) {
    if (w.Il % 128 || w.Il > 512) throw std::runtime_error("q4 experts: Il must be a multiple of 128 and <= 512");
}
void q4_gateup_small(const Q4Experts &w, const uint8_t *x8, const float *xs, const Q4MoePlan &p, int tokdiv, int mt, uint16_t *h,
                     hipStream_t st) {
    check_experts(w);
    if (p.tm != 16 * mt) throw std::runtime_error("q4_gateup_small: plan tm must be 16 * mt");
    const dim3 grid(unsigned(w.Il / 16), unsigned(p.maxtiles));
#define L(M) q4_gu_small_kernel<M><<<grid, 256, 0, st>>>(w.wgu, w.sgu, w.Il, x8, xs, p.perm, tokdiv, p.tile_e, p.tile_s, p.tile_n, p.ntiles, h)
    if (mt == 1) L(1);
    else if (mt == 2) L(2);
    else if (mt == 4) L(4);
    else throw std::runtime_error("q4_gateup_small: mt in {1, 2, 4}");
#undef L
    HIP_CHECK(hipGetLastError());
}
void q4_gateup_big(const Q4Experts &w, const uint8_t *x8, const float *xs, const Q4MoePlan &p, int tokdiv, uint16_t *h, hipStream_t st) {
    check_experts(w);
    if (p.tm != 128 || w.Il % 64) throw std::runtime_error("q4_gateup_big: plan tm must be 128");
    q4_big_kernel<4, true><<<dim3(unsigned(p.maxtiles), unsigned(w.Il / 64)), 256, 0, st>>>(
        w.wgu, w.sgu, 2 * w.Il, H, x8, xs, p.perm, tokdiv, p.tile_e, p.tile_s, p.tile_n, p.ntiles, h, w.Il);
    HIP_CHECK(hipGetLastError());
}
void q4_down_small(const Q4Experts &w, const uint8_t *h8, const float *hs, const Q4MoePlan &p, int mt, uint16_t *y, hipStream_t st) {
    check_experts(w);
    if (p.tm != 16 * mt) throw std::runtime_error("q4_down_small: plan tm must be 16 * mt");
    const dim3 grid(unsigned(H / 128), unsigned(p.maxtiles));
#define L(M) q4_dn_small_kernel<M><<<grid, 256, 0, st>>>(w.wd, w.sd, w.Il, h8, hs, p.perm, p.tile_e, p.tile_s, p.tile_n, p.ntiles, y)
    if (mt == 1) L(1);
    else if (mt == 2) L(2);
    else if (mt == 4) L(4);
    else throw std::runtime_error("q4_down_small: mt in {1, 2, 4}");
#undef L
    HIP_CHECK(hipGetLastError());
}
void q4_down_big(const Q4Experts &w, const uint8_t *h8, const float *hs, const Q4MoePlan &p, uint16_t *y, hipStream_t st) {
    check_experts(w);
    if (p.tm != 128) throw std::runtime_error("q4_down_big: plan tm must be 128");
    // x rows of the down GEMM are the sorted rows themselves (tokdiv unused: GU = false takes pos)
    q4_big_kernel<4, false><<<dim3(unsigned(p.maxtiles), unsigned(H / 128)), 256, 0, st>>>(
        w.wd, w.sd, H, w.Il, h8, hs, p.perm, 1, p.tile_e, p.tile_s, p.tile_n, p.ntiles, y, H);
    HIP_CHECK(hipGetLastError());
}
void q4_moe_combine(const uint16_t *y, const float *wgt, const uint16_t *ys, const float *sgate, int T, uint16_t *out, hipStream_t st) {
    q4_combine_kernel<<<unsigned(T), 256, 0, st>>>(y, wgt, ys, sgate, out);
    HIP_CHECK(hipGetLastError());
}

// ----------------------------------------------------------------------------------------------- whole layer
namespace {
struct MoeWs {
    size_t x8, xs, logits, idx, wgt, sg, planR, planS, h, h8, hs, y, hS, h8S, hsS, yS, total;
    int rows;
};
MoeWs ws_layout(int T, int E, int Il, int m) {
    MoeWs w{};
    const size_t P = size_t(T) * Q4_TOPK;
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
    w.sg = take(size_t(T) * 4);
    w.planR = take(q4_moe_plan_bytes(T, E, 16));
    w.planS = take(q4_moe_plan_bytes(T, 1, 16) + size_t(T) * 4 + 4096);
    w.h = take(P * Il * 2);
    w.h8 = take(P * Il);
    w.hs = take(P * (Il / 128) * 4);
    w.y = take(P * H * 2);
    w.hS = take(size_t(T) * Il * 2);
    w.h8S = take(size_t(T) * Il);
    w.hsS = take(size_t(T) * (Il / 128) * 4);
    w.yS = take(size_t(T) * H * 2);
    w.total = o;
    return w;
}
}  // namespace
size_t q4_moe_workspace_bytes(int T, int E, int Il) { return ws_layout(T, E, Il, 272).total; }

void q4_moe_forward(const Q4MoeWeights &w, const uint16_t *x, int T, void *workspace, uint16_t *out, int path, hipStream_t st) {
    static const int big_min = std::getenv("Q4_MOE_BIG_MIN") ? std::atoi(std::getenv("Q4_MOE_BIG_MIN")) : 1024;
    const int E = w.routed.E, Il = w.routed.Il;
    const MoeWs L = ws_layout(T, E, Il, w.router_rows);
    char *ws = static_cast<char *>(workspace);
    const bool big = path == 2 || (path == 0 && T >= big_min);
    const int mt = T <= 16 ? 1 : (T <= 32 ? 2 : 4), tm = big ? 128 : 16 * mt;
    uint8_t *x8 = reinterpret_cast<uint8_t *>(ws + L.x8);
    float *xs = reinterpret_cast<float *>(ws + L.xs), *logits = reinterpret_cast<float *>(ws + L.logits);
    int *idx = reinterpret_cast<int *>(ws + L.idx);
    float *wgt = reinterpret_cast<float *>(ws + L.wgt), *sg = reinterpret_cast<float *>(ws + L.sg);
    Q4MoePlan pr, ps;
    q4_moe_plan_layout(pr, ws + L.planR, T, E, tm);
    q4_moe_plan_layout(ps, ws + L.planS, T, 1, tm);
    ps.perm = reinterpret_cast<int *>(ws + L.planS + q4_moe_plan_bytes(T, 1, 16));  // T ints (the layout's perm holds P)
    uint16_t *h = reinterpret_cast<uint16_t *>(ws + L.h), *y = reinterpret_cast<uint16_t *>(ws + L.y);
    uint8_t *h8 = reinterpret_cast<uint8_t *>(ws + L.h8);
    float *hs = reinterpret_cast<float *>(ws + L.hs);
    uint16_t *hS = reinterpret_cast<uint16_t *>(ws + L.hS), *yS = reinterpret_cast<uint16_t *>(ws + L.yS);
    uint8_t *h8S = reinterpret_cast<uint8_t *>(ws + L.h8S);
    float *hsS = reinterpret_cast<float *>(ws + L.hsS);

    q_act_quant(x, H, T, H, x8, xs, st);
    q4_router_logits(x, H, T, w.router, w.router_rows, logits, st);
    q4_router_topk(logits, w.router_rows, E, T, idx, wgt, sg, st);
    q4_moe_plan(idx, pr, st);
    q4_moe_plan_identity(ps, st);
    const int P = T * Q4_TOPK;
    if (big) {
        q4_gateup_big(w.routed, x8, xs, pr, Q4_TOPK, h, st);
        q_act_quant(h, w.routed.Il, P, w.routed.Il, h8, hs, st);
        q4_down_big(w.routed, h8, hs, pr, y, st);
        q4_gateup_big(w.shared, x8, xs, ps, 1, hS, st);
        q_act_quant(hS, w.shared.Il, T, w.shared.Il, h8S, hsS, st);
        q4_down_big(w.shared, h8S, hsS, ps, yS, st);
    } else {
        q4_gateup_small(w.routed, x8, xs, pr, Q4_TOPK, mt, h, st);
        q_act_quant(h, w.routed.Il, P, w.routed.Il, h8, hs, st);
        q4_down_small(w.routed, h8, hs, pr, mt, y, st);
        q4_gateup_small(w.shared, x8, xs, ps, 1, mt, hS, st);
        q_act_quant(hS, w.shared.Il, T, w.shared.Il, h8S, hsS, st);
        q4_down_small(w.shared, h8S, hsS, ps, mt, yS, st);
    }
    q4_moe_combine(y, wgt, yS, sg, T, out, st);
}
}  // namespace behemoth

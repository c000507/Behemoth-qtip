// Qwen4-35B-A3B MoE grouped GEMMs with NVFP4 routed experts (e2m1 nibbles, one e4m3 scale per 16 columns along K, one f32 global
// scale per expert matrix) and the FP8 shared expert, in one launch per GEMM. Counterparts of the kernels of qwen4_moe.hip (same
// plans, grids, tile shapes and epilogues); a block branches once on its tile's expert (routed: NVFP4 body, shared: the FP8 body
// of qwen4_moe.hip, copied so the shared-expert bits do not change). See include/behemoth/qwen4_kernels.hpp (Q4Experts) for the
// device layouts and runtime/NVFP4_KERNELS_REPORT.md for the design and numbers.
//
// gfx1201 has no FP4 matrix instruction: the nibbles are widened in registers to e4m3 bytes (v_perm_b32 LUT; every e2m1 value is
// an exact e4m3 value) and multiplied with the fp8 activations by v_wmma_f32_16x16x16_fp8_fp8. One WMMA covers exactly one
// 16-column scale window (lane half hh holds columns 8hh..8hh+7 of the window for both operands), so the window scale is applied
// to the fp32 result: D lane (c, hh) holds rows 8hh..8hh+7 of token c, and the scale layout hands that lane its 8 scales in one
// 8-byte load.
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
__device__ __forceinline__ v8f wmma8(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, v8f c) {
    const v2i a = {int(a0), int(a1)}, b = {int(b0), int(b1)};
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ v8f zero8() { return v8f{0, 0, 0, 0, 0, 0, 0, 0}; }

constexpr int H = Q4_HIDDEN;
constexpr int NKB = H / 128;
constexpr int XS_PAD = 144;

// 8 nibbles (byte j: element j low, element 4 + j high) -> 8 e4m3 bytes (a0: elements 0..3, a1: 4..7).
// magnitude (3 bits) -> e4m3 byte of {0, .5, 1, 1.5, 2, 3, 4, 6}; sign bit 3 -> bit 7
__device__ __forceinline__ void fp4x8_to_fp8(uint32_t w, uint32_t &a0, uint32_t &a1) {
    const uint32_t ev = w & 0x0f0f0f0fu, od = (w >> 4) & 0x0f0f0f0fu;
    a0 = __builtin_amdgcn_perm(0x4c484440u, 0x3c383000u, ev & 0x07070707u) | ((ev & 0x08080808u) << 4);
    a1 = __builtin_amdgcn_perm(0x4c484440u, 0x3c383000u, od & 0x07070707u) | ((od & 0x08080808u) << 4);
}
// prescaled ("v2", qwen_batch.hip): 8-entry LUT e4m3(code * s / 8) of one window scale
__device__ __forceinline__ void w4_lut(float s, uint32_t &lo, uint32_t &hi) {
    int t = __builtin_amdgcn_cvt_pk_fp8_f32(0.f, s * 0.0625f, 0, false);
    lo = uint32_t(__builtin_amdgcn_cvt_pk_fp8_f32(s * 0.125f, s * 0.1875f, t, true));
    t = __builtin_amdgcn_cvt_pk_fp8_f32(s * 0.25f, s * 0.375f, 0, false);
    hi = uint32_t(__builtin_amdgcn_cvt_pk_fp8_f32(s * 0.5f, s * 0.75f, t, true));
}
__device__ __forceinline__ void w4_deq8(uint32_t w, uint32_t lo, uint32_t hi, uint32_t &a0, uint32_t &a1) {
    a0 = __builtin_amdgcn_perm(hi, lo, w & 0x07070707u) | ((w << 4) & 0x80808080u);
    a1 = __builtin_amdgcn_perm(hi, lo, (w >> 4) & 0x07070707u) | (w & 0x80808080u);
}
// 8 e4m3 bytes (2 words) -> 8 floats
__device__ __forceinline__ void e4m3x8_to_f32(uint32_t s0, uint32_t s1, float *f) {
    f[0] = __builtin_amdgcn_cvt_f32_fp8(int(s0), 0);
    f[1] = __builtin_amdgcn_cvt_f32_fp8(int(s0), 1);
    f[2] = __builtin_amdgcn_cvt_f32_fp8(int(s0), 2);
    f[3] = __builtin_amdgcn_cvt_f32_fp8(int(s0), 3);
    f[4] = __builtin_amdgcn_cvt_f32_fp8(int(s1), 0);
    f[5] = __builtin_amdgcn_cvt_f32_fp8(int(s1), 1);
    f[6] = __builtin_amdgcn_cvt_f32_fp8(int(s1), 2);
    f[7] = __builtin_amdgcn_cvt_f32_fp8(int(s1), 3);
}
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
    int r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    r = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, r, true);
    return uint32_t(r);
}

// --------------------------------------------------------------------------------- decode-shaped grouped GEMMs
// gate|up: grid (Il / 16, tiles), block 8 waves; a block = 16 features of gate AND up of one expert tile; the 8 waves split the
// 16 K blocks (2 each). Routed tile: per K block a lane loads 32 B of nibbles and 64 B of scales per matrix (FP8: 64 B of weights).
template <int MT>
__global__ __launch_bounds__(256) void q4n_gu_small_kernel(const uint8_t *__restrict__ w, const uint8_t *__restrict__ wc,
                                                           const float *__restrict__ wg, int Il, int Er,
                                                           const uint8_t *__restrict__ w2, const float *__restrict__ ws2,
                                                           const uint8_t *__restrict__ x, const float *__restrict__ xs,
                                                           const int *__restrict__ perm, int tokdiv, const int *__restrict__ tile_e,
                                                           const int *__restrict__ tile_s, const int *__restrict__ tile_n,
                                                           const int *__restrict__ ntiles, uint16_t *__restrict__ hout) {
    constexpr int NW = 8, NK = NKB / NW;
    __shared__ __align__(16) float red[NW][2][32][8];
    const int ti = int(blockIdx.y);
    if (ti >= ntiles[0]) return;
    const int e = tile_e[ti], s0 = tile_s[ti], nr = tile_n[ti];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, hh = lane >> 4;
    const int f0 = int(blockIdx.x) * 16;
    const uint8_t *xr[MT];
    const float *xsr[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int j = min(16 * t + c, nr - 1);
        const int tok = perm[s0 + j] / tokdiv;
        xr[t] = x + size_t(tok) * H;
        xsr[t] = xs + size_t(tok) * NKB;
    }
    v8f ag[MT], au[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) ag[t] = au[t] = zero8();
    if (e < Er) {  // ---- NVFP4 routed expert
        const uint8_t *eb = w + size_t(e) * size_t(2 * Il) * (H / 2);
        const uint8_t *wgp = eb + size_t(f0 + c) * (H / 2) + 32 * hh;
        const uint8_t *wup = wgp + size_t(Il) * (H / 2);
        const uint8_t *cb = wc + size_t(e) * size_t(2 * Il / 16) * (NKB * 128);
        const uint8_t *cg = cb + size_t(f0 / 16) * (NKB * 128) + 64 * hh;
        const uint8_t *cu = cb + size_t((Il + f0) / 16) * (NKB * 128) + 64 * hh;
        const float gg = wg[2 * e], gu = wg[2 * e + 1];
        u4v wgr[NK][2], wur[NK][2], sgr[NK][4], sur[NK][4];
#pragma unroll
        for (int i = 0; i < NK; ++i) {
            const int kb = wave + NW * i;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wgr[i][j] = *reinterpret_cast<const u4v *>(wgp + size_t(kb) * 64 + 16 * j);
                wur[i][j] = *reinterpret_cast<const u4v *>(wup + size_t(kb) * 64 + 16 * j);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sgr[i][j] = *reinterpret_cast<const u4v *>(cg + size_t(kb) * 128 + 16 * j);
                sur[i][j] = *reinterpret_cast<const u4v *>(cu + size_t(kb) * 128 + 16 * j);
            }
        }
#pragma unroll
        for (int i = 0; i < NK; ++i) {
            const int kb = wave + NW * i;
            v8f tg[MT], tu[MT];
#pragma unroll
            for (int t = 0; t < MT; ++t) tg[t] = tu[t] = zero8();
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                uint32_t g0, g1, u0, u1;
                fp4x8_to_fp8(wgr[i][q >> 2][q & 3], g0, g1);
                fp4x8_to_fp8(wur[i][q >> 2][q & 3], u0, u1);
                float sfg[8], sfu[8];
                e4m3x8_to_f32(sgr[i][q >> 1][2 * (q & 1)], sgr[i][q >> 1][2 * (q & 1) + 1], sfg);
                e4m3x8_to_f32(sur[i][q >> 1][2 * (q & 1)], sur[i][q >> 1][2 * (q & 1) + 1], sfu);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const uint2 b = *reinterpret_cast<const uint2 *>(xr[t] + size_t(kb) * 128 + 16 * q + 8 * hh);
                    const v8f dg = wmma8(g0, g1, b.x, b.y, zero8());
                    const v8f du = wmma8(u0, u1, b.x, b.y, zero8());
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        tg[t][k] = fmaf(dg[k], sfg[k], tg[t][k]);
                        tu[t][k] = fmaf(du[k], sfu[k], tu[t][k]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const float xv = xsr[t][kb];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    ag[t][k] = fmaf(tg[t][k], gg * xv, ag[t][k]);
                    au[t][k] = fmaf(tu[t][k], gu * xv, au[t][k]);
                }
            }
        }
    } else {  // ---- FP8 shared expert (q4_gu_small_kernel<MT, 8>)
        const float *sb = ws2;
        const uint8_t *wgp = w2 + size_t(f0 + c) * H + 64 * hh;
        const uint8_t *wup = wgp + size_t(Il) * H;
        const float *wsg = sb + size_t(f0 / 128) * NKB;
        const float *wsu = sb + size_t((Il + f0) / 128) * NKB;
        u4v wgr[NK][4], wur[NK][4];
#pragma unroll
        for (int i = 0; i < NK; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wgr[i][j] = *reinterpret_cast<const u4v *>(wgp + size_t(wave + NW * i) * 128 + 16 * j);
                wur[i][j] = *reinterpret_cast<const u4v *>(wup + size_t(wave + NW * i) * 128 + 16 * j);
            }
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
                    const u4v b = *reinterpret_cast<const u4v *>(xr[t] + 64 * hh + size_t(kb) * 128 + 16 * j);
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

// gate|up with 16 K-split waves (one K block each, 512 threads) for decode tiles of 16 / 32 rows: more loads in flight per tile at
// B 1-16. Bit-identical to q4n_gu_small_kernel: the reduction rebuilds the 8-wave partials (wave w of the 8-wave kernel holds
// fmaf(t[w + 8], s, fmaf(t[w], s, 0))) from the 16 per-K-block partials, then the same fixed tree.
template <int MT>
__global__ __launch_bounds__(512) void q4n_gu_small16_kernel(const uint8_t *__restrict__ w, const uint8_t *__restrict__ wc,
                                                             const float *__restrict__ wg, int Il, int Er,
                                                             const uint8_t *__restrict__ w2, const float *__restrict__ ws2,
                                                             const uint8_t *__restrict__ x, const float *__restrict__ xs,
                                                             const int *__restrict__ perm, int tokdiv, const int *__restrict__ tile_e,
                                                             const int *__restrict__ tile_s, const int *__restrict__ tile_n,
                                                             const int *__restrict__ ntiles, uint16_t *__restrict__ hout) {
    __shared__ __align__(16) float red[NKB][2][32][8];
    __shared__ __align__(16) float res[2][32][8];
    __shared__ float xsc[MT][16][NKB], wsc[2][NKB];
    const int ti = int(blockIdx.y);
    if (ti >= ntiles[0]) return;
    const int e = tile_e[ti], s0 = tile_s[ti], nr = tile_n[ti];
    const int kb = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, hh = lane >> 4;
    const int f0 = int(blockIdx.x) * 16;
    const bool fp4 = e < Er;
    const uint8_t *xr[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) xr[t] = x + size_t(perm[s0 + min(16 * t + c, nr - 1)] / tokdiv) * H;
    v8f tg[MT], tu[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) tg[t] = tu[t] = zero8();
    if (fp4) {
        const uint8_t *eb = w + size_t(e) * size_t(2 * Il) * (H / 2);
        const uint8_t *wgp = eb + size_t(f0 + c) * (H / 2) + 32 * hh + size_t(kb) * 64;
        const uint8_t *wup = wgp + size_t(Il) * (H / 2);
        const uint8_t *cb = wc + size_t(e) * size_t(2 * Il / 16) * (NKB * 128);
        const uint8_t *cg = cb + size_t(f0 / 16) * (NKB * 128) + 64 * hh + size_t(kb) * 128;
        const uint8_t *cu = cb + size_t((Il + f0) / 16) * (NKB * 128) + 64 * hh + size_t(kb) * 128;
        u4v wgr[2], wur[2], sgr[4], sur[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wgr[j] = *reinterpret_cast<const u4v *>(wgp + 16 * j);
            wur[j] = *reinterpret_cast<const u4v *>(wup + 16 * j);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sgr[j] = *reinterpret_cast<const u4v *>(cg + 16 * j);
            sur[j] = *reinterpret_cast<const u4v *>(cu + 16 * j);
        }
        if (threadIdx.x < 2 * NKB) wsc[threadIdx.x / NKB][threadIdx.x % NKB] = wg[2 * e + threadIdx.x / NKB];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            uint32_t g0, g1, u0, u1;
            fp4x8_to_fp8(wgr[q >> 2][q & 3], g0, g1);
            fp4x8_to_fp8(wur[q >> 2][q & 3], u0, u1);
            float sfg[8], sfu[8];
            e4m3x8_to_f32(sgr[q >> 1][2 * (q & 1)], sgr[q >> 1][2 * (q & 1) + 1], sfg);
            e4m3x8_to_f32(sur[q >> 1][2 * (q & 1)], sur[q >> 1][2 * (q & 1) + 1], sfu);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const uint2 b = *reinterpret_cast<const uint2 *>(xr[t] + size_t(kb) * 128 + 16 * q + 8 * hh);
                const v8f dg = wmma8(g0, g1, b.x, b.y, zero8());
                const v8f du = wmma8(u0, u1, b.x, b.y, zero8());
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    tg[t][k] = fmaf(dg[k], sfg[k], tg[t][k]);
                    tu[t][k] = fmaf(du[k], sfu[k], tu[t][k]);
                }
            }
        }
    } else {  // FP8 shared expert: q4_gu_small_kernel<MT, 8> K-block arithmetic
        const uint8_t *wgp = w2 + size_t(f0 + c) * H + 64 * hh + size_t(kb) * 128;
        const uint8_t *wup = wgp + size_t(Il) * H;
        u4v wgr[4], wur[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wgr[j] = *reinterpret_cast<const u4v *>(wgp + 16 * j);
            wur[j] = *reinterpret_cast<const u4v *>(wup + 16 * j);
        }
        if (threadIdx.x < 2 * NKB) {
            const int m = threadIdx.x / NKB, k2 = threadIdx.x % NKB;
            wsc[m][k2] = ws2[size_t(((m ? Il : 0) + f0) / 128) * NKB + k2];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const u4v b = *reinterpret_cast<const u4v *>(xr[t] + 64 * hh + size_t(kb) * 128 + 16 * j);
                tg[t] = wmma8(wgr[j].x, wgr[j].y, b.x, b.y, tg[t]);
                tg[t] = wmma8(wgr[j].z, wgr[j].w, b.z, b.w, tg[t]);
                tu[t] = wmma8(wur[j].x, wur[j].y, b.x, b.y, tu[t]);
                tu[t] = wmma8(wur[j].z, wur[j].w, b.z, b.w, tu[t]);
            }
    }
    if (threadIdx.x < 16 * MT * NKB / 1 && threadIdx.x < 512) {
        for (int idx = threadIdx.x; idx < MT * 16 * NKB; idx += 512) {
            const int t = idx / (16 * NKB), jj = (idx / NKB) % 16, k2 = idx % NKB;
            xsc[t][jj][k2] = xs[size_t(perm[s0 + min(16 * t + jj, nr - 1)] / tokdiv) * NKB + k2];
        }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (16 * t >= nr) break;
        __syncthreads();
        {
            float4 *rg = reinterpret_cast<float4 *>(&red[kb][0][lane][0]), *ru = reinterpret_cast<float4 *>(&red[kb][1][lane][0]);
            rg[0] = make_float4(tg[t][0], tg[t][1], tg[t][2], tg[t][3]);
            rg[1] = make_float4(tg[t][4], tg[t][5], tg[t][6], tg[t][7]);
            ru[0] = make_float4(tu[t][0], tu[t][1], tu[t][2], tu[t][3]);
            ru[1] = make_float4(tu[t][4], tu[t][5], tu[t][6], tu[t][7]);
        }
        __syncthreads();
        {
            const int m = threadIdx.x >> 8, l = (threadIdx.x >> 3) & 31, i = threadIdx.x & 7, cc = l & 15;
            float a[8];
#pragma unroll
            for (int w8 = 0; w8 < 8; ++w8) {
                const float s1 = wsc[m][w8] * xsc[t][cc][w8], s2 = wsc[m][w8 + 8] * xsc[t][cc][w8 + 8];
                a[w8] = fmaf(red[w8 + 8][m][l][i], s2, fmaf(red[w8][m][l][i], s1, 0.f));
            }
            res[m][l][i] = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
        }
        __syncthreads();
        if (threadIdx.x < 256) {
            const int l = threadIdx.x >> 3, i = threadIdx.x & 7, cc = l & 15, h2 = l >> 4, j = 16 * t + cc;
            if (j < nr) {
                const float g = bf2f(f2bf(res[0][l][i])), u = bf2f(f2bf(res[1][l][i]));
                hout[size_t(s0 + j) * Il + f0 + 8 * h2 + i] = f2bf(silu_f(g) * u);
            }
        }
    }
}

// down: grid (2048 / 128, tiles), block 8 waves = 128 output features, each wave 16 features x the full K (Il); FQ as in
// q4_dn_small_kernel (the block quantises its tile of bf16 h rows into LDS).
template <int MT, bool FQ>
__global__ __launch_bounds__(256) void q4n_dn_small_kernel(const uint8_t *__restrict__ w, const uint8_t *__restrict__ wc,
                                                           const float *__restrict__ wg, int Il, int Er,
                                                           const uint8_t *__restrict__ w2, const float *__restrict__ ws2,
                                                           const uint8_t *__restrict__ hx, const float *__restrict__ hs,
                                                           const uint16_t *__restrict__ hbf, const int *__restrict__ perm,
                                                           const int *__restrict__ tile_e, const int *__restrict__ tile_s,
                                                           const int *__restrict__ tile_n, const int *__restrict__ ntiles,
                                                           uint16_t *__restrict__ y) {
    constexpr int KBM = 4;  // Il <= 512
    __shared__ __align__(16) uint8_t xq[FQ ? 16 * MT : 1][FQ ? 512 + 16 : 1];
    __shared__ float xqs[FQ ? 16 * MT : 1][FQ ? KBM : 1];
    const int ti = int(blockIdx.y);
    if (ti >= ntiles[0]) return;
    const int e = tile_e[ti], s0 = tile_s[ti], nr = tile_n[ti];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, hh = lane >> 4;
    const int nkb = Il / 128;
    const int f0 = int(blockIdx.x) * 128 + wave * 16;
    const bool fp4 = e < Er;
    // weight loads first (in flight while the tile is quantised)
    u4v wc8[KBM][4];              // FP8: 64 B per K block
    u4v wn[KBM][2], sn[KBM][4];   // NVFP4: 32 B nibbles + 64 B scales per K block
    float sw[KBM];
    float gd = 1.f;
    if (fp4) {
        const uint8_t *wr = w + size_t(e) * size_t(H) * (Il / 2) + size_t(f0 + c) * (Il / 2) + 32 * hh;
        const uint8_t *cr = wc + (size_t(e) * (H / 16) + size_t(f0 / 16)) * size_t(nkb * 128) + 64 * hh;
        gd = wg[e];
#pragma unroll
        for (int kb = 0; kb < KBM; ++kb)
            if (kb < nkb) {
#pragma unroll
                for (int j = 0; j < 2; ++j) wn[kb][j] = *reinterpret_cast<const u4v *>(wr + size_t(kb) * 64 + 16 * j);
#pragma unroll
                for (int j = 0; j < 4; ++j) sn[kb][j] = *reinterpret_cast<const u4v *>(cr + size_t(kb) * 128 + 16 * j);
            }
    } else {
        const uint8_t *wr = w2 + size_t(f0 + c) * Il + 64 * hh;
        const float *wsr = ws2 + size_t(f0 / 128) * nkb;
#pragma unroll
        for (int kb = 0; kb < KBM; ++kb)
            if (kb < nkb) {
#pragma unroll
                for (int j = 0; j < 4; ++j) wc8[kb][j] = *reinterpret_cast<const u4v *>(wr + size_t(kb) * 128 + 16 * j);
                sw[kb] = wsr[kb];
            }
    }
    const uint8_t *xr[MT];
    const float *xsr[MT];
    if constexpr (FQ) {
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
            xr[t] = &xq[j][0];
            xsr[t] = &xqs[j][0];
        } else {
            xr[t] = hx + size_t(s0 + j) * Il;
            xsr[t] = hs + size_t(s0 + j) * nkb;
        }
    }
    v8f acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = zero8();
    if (fp4) {
#pragma unroll
        for (int kb = 0; kb < KBM; ++kb) {
            if (kb >= nkb) break;
            v8f tmp[MT];
#pragma unroll
            for (int t = 0; t < MT; ++t) tmp[t] = zero8();
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                uint32_t a0, a1;
                fp4x8_to_fp8(wn[kb][q >> 2][q & 3], a0, a1);
                float sf[8];
                e4m3x8_to_f32(sn[kb][q >> 1][2 * (q & 1)], sn[kb][q >> 1][2 * (q & 1) + 1], sf);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const uint2 b = *reinterpret_cast<const uint2 *>(xr[t] + size_t(kb) * 128 + 16 * q + 8 * hh);
                    const v8f d = wmma8(a0, a1, b.x, b.y, zero8());
#pragma unroll
                    for (int k = 0; k < 8; ++k) tmp[t][k] = fmaf(d[k], sf[k], tmp[t][k]);
                }
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const float sc = gd * xsr[t][kb];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[t][k] = fmaf(tmp[t][k], sc, acc[t][k]);
            }
        }
    } else {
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
                    const u4v b = *reinterpret_cast<const u4v *>(xr[t] + 64 * hh + size_t(kb) * 128 + 16 * j);
                    tmp[t] = wmma8(wc8[kb][j].x, wc8[kb][j].y, b.x, b.y, tmp[t]);
                    tmp[t] = wmma8(wc8[kb][j].z, wc8[kb][j].w, b.z, b.w, tmp[t]);
                }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const float sc = sw[kb] * xsr[t][kb];
#pragma unroll
                for (int q = 0; q < 8; ++q) acc[t][q] = fmaf(tmp[t][q], sc, acc[t][q]);
            }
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

// ------------------------------------------------------------------- prefill arithmetic, register-direct weights ("mid")
// Same per-token arithmetic as q4n_big_kernel (bit-identical outputs for every token), for passes whose experts get few tokens: no
// LDS staging of the weights (a lane loads and widens exactly its WMMA A fragment, as the decode kernels do), every wave owns 16
// output features (gate|up: 16 gate + the 16 matching up rows; down: 2 x 16 rows) and runs the K blocks in order, the next K block's
// weights in flight. Tile rows 16 * MT. Grid: gate|up (tiles, Il / 128), down (tiles, 2048 / 256).
//   exact: tmp = fmaf chain over windows q of WMMA(window) * e4m3 window scale; acc = fmaf(tmp, global * xscale_kb, acc)
//   PRE  : A bytes e4m3(code * scale / 8) (w4_lut), WMMA chain over j = 0..3 (cols 32j + 16h + 0..7, then + 8..15); acc scale 8 * global
//   FP8 shared expert: WMMA chain over j (bytes 32j + 16h .. + 15), acc scale = weight block scale * xscale_kb
template <int MT, bool GU, bool PRE>
__global__ __launch_bounds__(256) void q4n_mid_kernel(const uint8_t *__restrict__ w, const uint8_t *__restrict__ wc,
                                                      const float *__restrict__ wg, int m, int n, int Er,
                                                      const uint8_t *__restrict__ w2, const float *__restrict__ ws2,
                                                      const uint8_t *__restrict__ x, const float *__restrict__ xs,
                                                      const int *__restrict__ perm, int tokdiv, const int *__restrict__ tile_e,
                                                      const int *__restrict__ tile_s, const int *__restrict__ tile_n,
                                                      const int *__restrict__ ntiles, uint16_t *__restrict__ out, int ldo) {
    const int ti = int(blockIdx.x);
    if (ti >= ntiles[0]) return;
    const int e = tile_e[ti], s0 = tile_s[ti], nr = tile_n[ti];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, hh = lane >> 4;
    const int nkb = n / 128;
    // A rows of the two operands (a = 0, 1) of this lane
    int R[2];
    if (GU) {
        const int f = int(blockIdx.y) * 128 + wave * 16;
        R[0] = f + c, R[1] = m / 2 + f + c;
    } else {
        const int f = int(blockIdx.y) * 256 + wave * 32;
        R[0] = f + c, R[1] = f + 16 + c;
    }
    const uint8_t *xr[MT];
    const float *xsr[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int pos = s0 + min(16 * t + c, nr - 1);
        const int row = GU ? perm[pos] / tokdiv : pos;
        xr[t] = x + size_t(row) * n;
        xsr[t] = xs + size_t(row) * nkb;
    }
    v8f acc[2][MT];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[a][t] = zero8();
    if (e < Er) {
        const uint8_t *wb = w + size_t(e) * size_t(m) * (n / 2);
        const uint8_t *cb = wc + size_t(e) * size_t(m / 16) * size_t(nkb * 128);
        float gsc[2];
        gsc[0] = GU ? wg[2 * e] : wg[e];
        gsc[1] = GU ? wg[2 * e + 1] : gsc[0];
        if constexpr (PRE) gsc[0] *= 8.f, gsc[1] *= 8.f;
        if constexpr (!PRE) {
            // lane: nibble words of its half hh (32 B) and the 8 D-row scales of every window (64 B) per operand and K block
            const uint8_t *wp[2], *sp[2];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                wp[a] = wb + size_t(R[a]) * (n / 2) + 32 * hh;
                sp[a] = cb + size_t((R[a] - c) / 16) * size_t(nkb * 128) + 64 * hh;
            }
            u4v wn[2][2], sn[2][4];
            auto load = [&](int kb) {
#pragma unroll
                for (int a = 0; a < 2; ++a) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) wn[a][j] = *reinterpret_cast<const u4v *>(wp[a] + size_t(kb) * 64 + 16 * j);
#pragma unroll
                    for (int j = 0; j < 4; ++j) sn[a][j] = *reinterpret_cast<const u4v *>(sp[a] + size_t(kb) * 128 + 16 * j);
                }
            };
            load(0);
            for (int kb = 0; kb < nkb; ++kb) {
                u4v cn[2][2], cs[2][4];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    cn[a][0] = wn[a][0], cn[a][1] = wn[a][1];
#pragma unroll
                    for (int j = 0; j < 4; ++j) cs[a][j] = sn[a][j];
                }
                if (kb + 1 < nkb) load(kb + 1);
                v8f tmp[2][MT];
#pragma unroll
                for (int a = 0; a < 2; ++a)
#pragma unroll
                    for (int t = 0; t < MT; ++t) tmp[a][t] = zero8();
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    uint2 bv[MT];
#pragma unroll
                    for (int t = 0; t < MT; ++t) bv[t] = *reinterpret_cast<const uint2 *>(xr[t] + size_t(kb) * 128 + 16 * q + 8 * hh);
#pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        uint32_t a0, a1;
                        fp4x8_to_fp8(cn[a][q >> 2][q & 3], a0, a1);
                        float sf[8];
                        e4m3x8_to_f32(cs[a][q >> 1][2 * (q & 1)], cs[a][q >> 1][2 * (q & 1) + 1], sf);
#pragma unroll
                        for (int t = 0; t < MT; ++t) {
                            const v8f d = wmma8(a0, a1, bv[t].x, bv[t].y, zero8());
#pragma unroll
                            for (int i = 0; i < 8; ++i) tmp[a][t][i] = fmaf(d[i], sf[i], tmp[a][t][i]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const float xv = xsr[t][kb];
#pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        const float sc = gsc[a] * xv;
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[a][t][i] = fmaf(tmp[a][t][i], sc, acc[a][t][i]);
                    }
                }
            }
        } else {
            // lane half h, group j: window q = 2j + h, both nibble halves (the row's 64 B per K block), the A row's scale of q
            const uint8_t *wp[2], *sp[2];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                wp[a] = wb + size_t(R[a]) * (n / 2);
                sp[a] = cb + size_t(R[a] >> 4) * size_t(nkb * 128) + ((R[a] >> 3) & 1) * 64 + (R[a] & 7) + 8 * hh;
            }
            u4v wn[2][4];
            uint8_t sb[2][4];
            auto load = [&](int kb) {
#pragma unroll
                for (int a = 0; a < 2; ++a) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) wn[a][j] = *reinterpret_cast<const u4v *>(wp[a] + size_t(kb) * 64 + 16 * j);
#pragma unroll
                    for (int j = 0; j < 4; ++j) sb[a][j] = sp[a][size_t(kb) * 128 + 16 * j];
                }
            };
            load(0);
            for (int kb = 0; kb < nkb; ++kb) {
                u4v cn[2][4];
                uint8_t cs[2][4];
#pragma unroll
                for (int a = 0; a < 2; ++a)
#pragma unroll
                    for (int j = 0; j < 4; ++j) cn[a][j] = wn[a][j], cs[a][j] = sb[a][j];
                if (kb + 1 < nkb) load(kb + 1);
                v8f tmp[2][MT];
#pragma unroll
                for (int a = 0; a < 2; ++a)
#pragma unroll
                    for (int t = 0; t < MT; ++t) tmp[a][t] = zero8();
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    u4v bv[MT];
#pragma unroll
                    for (int t = 0; t < MT; ++t) bv[t] = *reinterpret_cast<const u4v *>(xr[t] + size_t(kb) * 128 + 32 * j + 16 * hh);
#pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        const int q = 2 * j + hh;  // nibble word of half 0 at byte 4q (word q of chunk 0/1), half 1 at 32 + 4q
                        const uint32_t w0 = cn[a][q >> 2][q & 3], w1 = cn[a][2 + (q >> 2)][q & 3];
                        uint32_t lo, hi, a0, a1, b0, b1;
                        w4_lut(__builtin_amdgcn_cvt_f32_fp8(int(cs[a][j]), 0), lo, hi);
                        w4_deq8(w0, lo, hi, a0, a1);
                        w4_deq8(w1, lo, hi, b0, b1);
#pragma unroll
                        for (int t = 0; t < MT; ++t) {
                            tmp[a][t] = wmma8(a0, a1, bv[t].x, bv[t].y, tmp[a][t]);
                            tmp[a][t] = wmma8(b0, b1, bv[t].z, bv[t].w, tmp[a][t]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const float xv = xsr[t][kb];
#pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        const float sc = gsc[a] * xv;
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[a][t][i] = fmaf(tmp[a][t][i], sc, acc[a][t][i]);
                    }
                }
            }
        }
    } else {  // ---- FP8 shared expert (q4_big_kernel arithmetic)
        const uint8_t *wp[2];
        const float *wsr[2];
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            wp[a] = w2 + size_t(R[a]) * n + 16 * hh;
            wsr[a] = ws2 + size_t((R[a] - c) / 128) * nkb;
        }
        u4v wn[2][4];
        auto load = [&](int kb) {
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int j = 0; j < 4; ++j) wn[a][j] = *reinterpret_cast<const u4v *>(wp[a] + size_t(kb) * 128 + 32 * j);
        };
        load(0);
        for (int kb = 0; kb < nkb; ++kb) {
            u4v cn[2][4];
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int j = 0; j < 4; ++j) cn[a][j] = wn[a][j];
            if (kb + 1 < nkb) load(kb + 1);
            v8f tmp[2][MT];
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int t = 0; t < MT; ++t) tmp[a][t] = zero8();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                u4v bv[MT];
#pragma unroll
                for (int t = 0; t < MT; ++t) bv[t] = *reinterpret_cast<const u4v *>(xr[t] + size_t(kb) * 128 + 32 * j + 16 * hh);
#pragma unroll
                for (int a = 0; a < 2; ++a)
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        tmp[a][t] = wmma8(cn[a][j].x, cn[a][j].y, bv[t].x, bv[t].y, tmp[a][t]);
                        tmp[a][t] = wmma8(cn[a][j].z, cn[a][j].w, bv[t].z, bv[t].w, tmp[a][t]);
                    }
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const float xv = xsr[t][kb];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    const float sc = wsr[a][kb] * xv;
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[a][t][i] = fmaf(tmp[a][t][i], sc, acc[a][t][i]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int rr = 16 * t + c;
        if (rr >= nr) continue;
        if (GU) {
            uint32_t o[4];
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const float ga = bf2f(f2bf(acc[0][t][i])), ua = bf2f(f2bf(acc[1][t][i]));
                const float gb = bf2f(f2bf(acc[0][t][i + 1])), ub = bf2f(f2bf(acc[1][t][i + 1]));
                o[i / 2] = uint32_t(f2bf(silu_f(ga) * ua)) | (uint32_t(f2bf(silu_f(gb) * ub)) << 16);
            }
            *reinterpret_cast<uint4 *>(out + size_t(s0 + rr) * ldo + (R[0] - c) + 8 * hh) = make_uint4(o[0], o[1], o[2], o[3]);
            continue;
        }
        const size_t orow = size_t(perm[s0 + rr]) * ldo;
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            uint32_t o[4];
#pragma unroll
            for (int i = 0; i < 8; i += 2) o[i / 2] = uint32_t(f2bf(acc[a][t][i])) | (uint32_t(f2bf(acc[a][t][i + 1])) << 16);
            *reinterpret_cast<uint4 *>(out + orow + (R[a] - c) + 8 * hh) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
}

// ---------------------------------------------------------------------------------- prefill-shaped grouped GEMM
// q4_big_kernel with NVFP4 routed tiles: block tile 128 features x 32*TT tokens; the staging thread of a (row, 16-column window)
// widens its 8 B of nibbles to 16 e4m3 bytes in LDS. Exact (PRE false): window scales staged as f32 [window][row], main loop one
// WMMA per window + fp32 rescale. PRE: weights staged as e4m3(code * scale / 8), FP8 main loop, block scale 8 * global.
#define Q4_WROW(r) (GU ? ((((r) >> 4) & 1) ? F2 : 0) + f0 + (((r) >> 5) << 4) + ((r) & 15) : fb + (r))
template <int TT, bool GU, bool PRE>
__global__ __launch_bounds__(256) void q4n_big_kernel(const uint8_t *__restrict__ w, const uint8_t *__restrict__ wc,
                                                      const float *__restrict__ wg, int m, int n, int Er,
                                                      const uint8_t *__restrict__ w2, const float *__restrict__ ws2,
                                                      const uint8_t *__restrict__ x, const float *__restrict__ xs,
                                                      const int *__restrict__ perm, int tokdiv, const int *__restrict__ tile_e,
                                                      const int *__restrict__ tile_s, const int *__restrict__ tile_n,
                                                      const int *__restrict__ ntiles, uint16_t *__restrict__ out, int ldo) {
    __shared__ __align__(16) uint8_t wt[128][XS_PAD], xt[32 * TT][XS_PAD];
    __shared__ __align__(16) float sct[PRE ? 1 : 8][PRE ? 1 : 128];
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
    const bool fp4 = e < Er;
    float g0 = 1.f, g1 = 1.f;
    const float *ws = ws2;
    if (fp4) {
        w += size_t(e) * size_t(m) * (n / 2);
        wc += size_t(e) * size_t(m / 16) * size_t(nkb * 128);
        g0 = GU ? wg[2 * e] : wg[e];
        g1 = GU ? wg[2 * e + 1] : g0;
        if constexpr (PRE) g0 *= 8.f, g1 *= 8.f;
    } else {
        w = w2;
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
    u4v rw[4], rx[TT];  // fp4: rw[p] = {nibbles half 0, nibbles half 1, scale byte, -}
#define Q4N_GLOAD(kb)                                                                                                    \
    _Pragma("unroll") for (int p = 0; p < 4; ++p) {                                                                      \
        const int i = threadIdx.x + 256 * p, r = i >> 3, qq = i & 7;                                                     \
        const int R = Q4_WROW(r);                                                                                        \
        if (fp4) {                                                                                                       \
            const uint8_t *rp = w + size_t(R) * (n / 2) + size_t(kb) * 64 + qq * 4;                                      \
            rw[p].x = *reinterpret_cast<const uint32_t *>(rp);                                                           \
            rw[p].y = *reinterpret_cast<const uint32_t *>(rp + 32);                                                      \
            rw[p].z = wc[(size_t(R >> 4) * nkb + size_t(kb)) * 128 + ((R >> 3) & 1) * 64 + qq * 8 + (R & 7)];            \
        } else {                                                                                                         \
            rw[p] = *reinterpret_cast<const u4v *>(w + size_t(R) * n + size_t(kb) * 128 + qq * 16);                      \
        }                                                                                                                \
        if (p < TT) rx[p] = *reinterpret_cast<const u4v *>(x + size_t(trow[r]) * n + size_t(kb) * 128 + qq * 16);        \
    }
    Q4N_GLOAD(0);
    const float *wsr = ws + size_t(GU ? f0 / 128 : fb / 128) * nkb;
    const float *wsr2 = ws + size_t(GU ? (F2 + f0) / 128 : fb / 128) * nkb;
    for (int kb = 0; kb < nkb; ++kb) {
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i = threadIdx.x + 256 * p, r = i >> 3, qq = i & 7;
            u4v v = rw[p];
            if (fp4) {
                uint32_t a0, a1, b0, b1;
                if constexpr (PRE) {
                    uint32_t lo, hi;
                    w4_lut(__builtin_amdgcn_cvt_f32_fp8(int(rw[p].z), 0), lo, hi);
                    w4_deq8(rw[p].x, lo, hi, a0, a1);
                    w4_deq8(rw[p].y, lo, hi, b0, b1);
                } else {
                    fp4x8_to_fp8(rw[p].x, a0, a1);
                    fp4x8_to_fp8(rw[p].y, b0, b1);
                    sct[qq][r] = __builtin_amdgcn_cvt_f32_fp8(int(rw[p].z), 0);
                }
                v = u4v{a0, a1, b0, b1};
            }
            *reinterpret_cast<u4v *>(&wt[r][qq * 16]) = v;
            if (p < TT) *reinterpret_cast<u4v *>(&xt[r][qq * 16]) = rx[p];
        }
        if (threadIdx.x < 32 * TT) xss[threadIdx.x] = xs[size_t(trow[threadIdx.x]) * nkb + kb];
        __syncthreads();
        Q4N_GLOAD(min(kb + 1, nkb - 1));
        const float sw = fp4 ? g0 : wsr[kb], sw2 = fp4 ? g1 : (GU ? wsr2[kb] : sw);
        v8f tmp[2][TT];
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int t = 0; t < TT; ++t) tmp[a][t] = zero8();
        if (!PRE && fp4) {  // one WMMA per scale window, fp32 window rescale
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                uint2 av[2], bv[TT];
                float sf[2][8];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    av[a] = *reinterpret_cast<const uint2 *>(&wt[wf * 32 + 16 * a + c][16 * q + 8 * h]);
                    if constexpr (!PRE) {
                        const float4 *sp = reinterpret_cast<const float4 *>(&sct[q][wf * 32 + 16 * a + 8 * h]);
                        const float4 s0v = sp[0], s1v = sp[1];
                        sf[a][0] = s0v.x, sf[a][1] = s0v.y, sf[a][2] = s0v.z, sf[a][3] = s0v.w;
                        sf[a][4] = s1v.x, sf[a][5] = s1v.y, sf[a][6] = s1v.z, sf[a][7] = s1v.w;
                    }
                }
#pragma unroll
                for (int t = 0; t < TT; ++t) bv[t] = *reinterpret_cast<const uint2 *>(&xt[wk * 16 * TT + 16 * t + c][16 * q + 8 * h]);
#pragma unroll
                for (int a = 0; a < 2; ++a)
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        const v8f d = wmma8(av[a].x, av[a].y, bv[t].x, bv[t].y, zero8());
#pragma unroll
                        for (int i = 0; i < 8; ++i) tmp[a][t][i] = fmaf(d[i], sf[a][i], tmp[a][t][i]);
                    }
            }
        } else {  // FP8 main loop (shared expert / prescaled NVFP4)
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
                const float ga = bf2f(f2bf(acc[0][t][i])), ua = bf2f(f2bf(acc[1][t][i]));
                const float gb = bf2f(f2bf(acc[0][t][i + 1])), ub = bf2f(f2bf(acc[1][t][i + 1]));
                o[i / 2] = uint32_t(f2bf(silu_f(ga) * ua)) | (uint32_t(f2bf(silu_f(gb) * ub)) << 16);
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
#undef Q4N_GLOAD
#undef Q4_WROW

// one thread per element
__global__ void q4n_dequant_kernel(const uint8_t *__restrict__ w, const uint8_t *__restrict__ c, float g, int rows, int n,
                                   float *__restrict__ out, int order) {
    const long idx = long(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= long(rows) * n) return;
    const int r = int(idx / n), col = int(idx % n);
    const int kb = col >> 7, q = (col >> 4) & 7, hh = (col >> 3) & 1, j = col & 3, hi = (col >> 2) & 1;
    const uint32_t word = *reinterpret_cast<const uint32_t *>(w + size_t(r) * (n / 2) + size_t(kb) * 64 + hh * 32 + q * 4);
    uint32_t a0, a1;
    fp4x8_to_fp8(word, a0, a1);
    const float lv = __builtin_amdgcn_cvt_f32_fp8(int((hi ? a1 : a0) >> (8 * j)), 0);
    const int nkb = n / 128;
    const uint32_t sb = c[(size_t(r >> 4) * nkb + size_t(kb)) * 128 + ((r >> 3) & 1) * 64 + q * 8 + (r & 7)];
    const float s = __builtin_amdgcn_cvt_f32_fp8(int(sb), 0);
    out[idx] = order ? lv * (s * g) : (lv * s) * g;
}

void check_experts(const Q4Experts &r, const Q4Experts &sh) {
    if (r.fmt != Q4_FMT_NVFP4 || sh.fmt != Q4_FMT_FP8) throw std::runtime_error("q4n: routed experts must be NVFP4, the shared expert FP8");
    if (r.Il % 128 || r.Il > 512 || sh.Il != r.Il) throw std::runtime_error("q4n experts: Il must be a multiple of 128 and <= 512");
    if (!r.wgu || !r.wd || !r.cgu || !r.cd || !r.sgu || !r.sd) throw std::runtime_error("q4n experts: missing NVFP4 buffers");
}
int gu16_max_t() {  // decode gate|up: 16-wave kernel for passes of up to this many tokens with 16-row tiles (QWEN4_NVFP4_GU16, default 8;
                    // qwen4_nvfp4_bench Il 512: layer -2.5 % at T 1, -1.3 % at T 4, +0.5 % at T 16)
    static const int v = std::getenv("QWEN4_NVFP4_GU16") ? std::atoi(std::getenv("QWEN4_NVFP4_GU16")) : 8;
    return v;
}
int mid_max_tm() {  // largest tile (rows) that runs the register-direct prefill kernel (QWEN4_NVFP4_MID, default 32)
    static const int v = std::getenv("QWEN4_NVFP4_MID") ? std::atoi(std::getenv("QWEN4_NVFP4_MID")) : 32;
    return v;
}
bool pre_mode(int pre) {
    static const bool env = std::getenv("QWEN4_NVFP4_PRE") && std::getenv("QWEN4_NVFP4_PRE")[0] == '1';
    return pre < 0 ? env : pre != 0;
}
}  // namespace

int q4n_big_tm(int T, int slots, int E_local) {
    static const int env = std::getenv("QWEN4_NVFP4_TM") ? std::atoi(std::getenv("QWEN4_NVFP4_TM")) : 0;
    if (env == 16 || env == 32 || env == 64 || env == 128) return env;
    // measured (qwen4_nvfp4_bench, Il 512, uniform routing, T 1 .. 4096, exact and prescaled): the register-direct kernel with 32-row
    // tiles is the fastest from ~1 routed pair per expert up (T = 2048: exact gate|up + down 1.74 ms vs 2.54 / 3.20 ms for the LDS
    // kernel at 64 / 128 rows); 16-row tiles below that
    const long pairs = long(T) * (slots - 1);
    return pairs < long(std::max(1, E_local)) ? 16 : 32;
}
int q4n_big_min_prefill() {
    static const int v = std::getenv("QWEN4_NVFP4_BIG_MIN") ? std::atoi(std::getenv("QWEN4_NVFP4_BIG_MIN")) : 1;
    return v;
}

void q4n_gateup_small(const Q4Experts &r, const Q4Experts &sh, const uint8_t *x8, const float *xs, const Q4MoePlan &p, int slots, int mt,
                      uint16_t *h, hipStream_t st, int nw) {
    check_experts(r, sh);
    if (p.tm != 16 * mt) throw std::runtime_error("q4n_gateup_small: plan tm must be 16 * mt");
    const dim3 grid(unsigned(r.Il / 16), unsigned(p.maxtiles));
    if (nw == 16 || (nw == 0 && mt == 1 && p.T <= gu16_max_t())) {  // 16 K-split waves (bit-identical to the 8-wave kernel)
        if (mt == 1) q4n_gu_small16_kernel<1><<<grid, 512, 0, st>>>(r.wgu, r.cgu, r.sgu, r.Il, r.E, sh.wgu, sh.sgu, x8, xs, p.perm, slots, p.tile_e, p.tile_s, p.tile_n, p.ntiles, h);
        else if (mt == 2) q4n_gu_small16_kernel<2><<<grid, 512, 0, st>>>(r.wgu, r.cgu, r.sgu, r.Il, r.E, sh.wgu, sh.sgu, x8, xs, p.perm, slots, p.tile_e, p.tile_s, p.tile_n, p.ntiles, h);
        else q4n_gu_small16_kernel<4><<<grid, 512, 0, st>>>(r.wgu, r.cgu, r.sgu, r.Il, r.E, sh.wgu, sh.sgu, x8, xs, p.perm, slots, p.tile_e, p.tile_s, p.tile_n, p.ntiles, h);
        HIP_CHECK(hipGetLastError());
        return;
    }
#define L(M) q4n_gu_small_kernel<M><<<grid, 256, 0, st>>>(r.wgu, r.cgu, r.sgu, r.Il, r.E, sh.wgu, sh.sgu, x8, xs, p.perm, slots, p.tile_e, p.tile_s, p.tile_n, p.ntiles, h)
    if (mt == 1) L(1);
    else if (mt == 2) L(2);
    else if (mt == 4) L(4);
    else throw std::runtime_error("q4n_gateup_small: mt in {1, 2, 4}");
#undef L
    HIP_CHECK(hipGetLastError());
}
void q4n_gateup_big(const Q4Experts &r, const Q4Experts &sh, const uint8_t *x8, const float *xs, const Q4MoePlan &p, int slots, uint16_t *h,
                    hipStream_t st, int pre) {
    check_experts(r, sh);
    if ((p.tm != 16 && p.tm != 32 && p.tm != 64 && p.tm != 128) || r.Il % 128) throw std::runtime_error("q4n_gateup_big: plan tm must be 16, 32, 64 or 128");
    const bool pr = pre_mode(pre);
    if (p.tm <= mid_max_tm()) {
        const dim3 g2(unsigned(p.maxtiles), unsigned(r.Il / 128));
#define M(MT, PR)                                                                                                                          \
    q4n_mid_kernel<MT, true, PR><<<g2, 256, 0, st>>>(r.wgu, r.cgu, r.sgu, 2 * r.Il, H, r.E, sh.wgu, sh.sgu, x8, xs, p.perm, slots, p.tile_e,   \
                                                     p.tile_s, p.tile_n, p.ntiles, h, r.Il)
        if (p.tm == 16) pr ? M(1, true) : M(1, false);
        else if (p.tm == 32) pr ? M(2, true) : M(2, false);
        else pr ? M(4, true) : M(4, false);
#undef M
        HIP_CHECK(hipGetLastError());
        return;
    }
    if (p.tm == 16) throw std::runtime_error("q4n_gateup_big: 16-row tiles need the register-direct kernel");
    const dim3 grid(unsigned(p.maxtiles), unsigned(r.Il / 64));
#define L(TT, PR)                                                                                                                          \
    q4n_big_kernel<TT, true, PR><<<grid, 256, 0, st>>>(r.wgu, r.cgu, r.sgu, 2 * r.Il, H, r.E, sh.wgu, sh.sgu, x8, xs, p.perm, slots, p.tile_e, \
                                                       p.tile_s, p.tile_n, p.ntiles, h, r.Il)
    if (p.tm == 32) pr ? L(1, true) : L(1, false);
    else if (p.tm == 64) pr ? L(2, true) : L(2, false);
    else pr ? L(4, true) : L(4, false);
#undef L
    HIP_CHECK(hipGetLastError());
}
void q4n_down_small(const Q4Experts &r, const Q4Experts &sh, const uint8_t *h8, const float *hs, const Q4MoePlan &p, int mt, uint16_t *y,
                    hipStream_t st) {
    check_experts(r, sh);
    if (p.tm != 16 * mt) throw std::runtime_error("q4n_down_small: plan tm must be 16 * mt");
    const dim3 grid(unsigned(H / 128), unsigned(p.maxtiles));
#define L(M) q4n_dn_small_kernel<M, false><<<grid, 256, 0, st>>>(r.wd, r.cd, r.sd, r.Il, r.E, sh.wd, sh.sd, h8, hs, nullptr, p.perm, p.tile_e, p.tile_s, p.tile_n, p.ntiles, y)
    if (mt == 1) L(1);
    else if (mt == 2) L(2);
    else if (mt == 4) L(4);
    else throw std::runtime_error("q4n_down_small: mt in {1, 2, 4}");
#undef L
    HIP_CHECK(hipGetLastError());
}
void q4n_down_small_fq(const Q4Experts &r, const Q4Experts &sh, const uint16_t *h, const Q4MoePlan &p, int mt, uint16_t *y, hipStream_t st) {
    check_experts(r, sh);
    if (p.tm != 16 * mt) throw std::runtime_error("q4n_down_small_fq: plan tm must be 16 * mt");
    const dim3 grid(unsigned(H / 128), unsigned(p.maxtiles));
#define L(M) q4n_dn_small_kernel<M, true><<<grid, 256, 0, st>>>(r.wd, r.cd, r.sd, r.Il, r.E, sh.wd, sh.sd, nullptr, nullptr, h, p.perm, p.tile_e, p.tile_s, p.tile_n, p.ntiles, y)
    if (mt == 1) L(1);
    else if (mt == 2) L(2);
    else if (mt == 4) L(4);
    else throw std::runtime_error("q4n_down_small_fq: mt in {1, 2, 4}");
#undef L
    HIP_CHECK(hipGetLastError());
}
void q4n_down_big(const Q4Experts &r, const Q4Experts &sh, const uint8_t *h8, const float *hs, const Q4MoePlan &p, uint16_t *y, hipStream_t st,
                  int pre) {
    check_experts(r, sh);
    if (p.tm != 16 && p.tm != 32 && p.tm != 64 && p.tm != 128) throw std::runtime_error("q4n_down_big: plan tm must be 16, 32, 64 or 128");
    const bool pr = pre_mode(pre);
    if (p.tm <= mid_max_tm()) {
        const dim3 g2(unsigned(p.maxtiles), unsigned(H / 256));
#define M(MT, PR)                                                                                                                          \
    q4n_mid_kernel<MT, false, PR><<<g2, 256, 0, st>>>(r.wd, r.cd, r.sd, H, r.Il, r.E, sh.wd, sh.sd, h8, hs, p.perm, 1, p.tile_e, p.tile_s,     \
                                                      p.tile_n, p.ntiles, y, H)
        if (p.tm == 16) pr ? M(1, true) : M(1, false);
        else if (p.tm == 32) pr ? M(2, true) : M(2, false);
        else pr ? M(4, true) : M(4, false);
#undef M
        HIP_CHECK(hipGetLastError());
        return;
    }
    if (p.tm == 16) throw std::runtime_error("q4n_down_big: 16-row tiles need the register-direct kernel");
    const dim3 grid(unsigned(p.maxtiles), unsigned(H / 128));
#define L(TT, PR)                                                                                                                          \
    q4n_big_kernel<TT, false, PR><<<grid, 256, 0, st>>>(r.wd, r.cd, r.sd, H, r.Il, r.E, sh.wd, sh.sd, h8, hs, p.perm, 1, p.tile_e, p.tile_s, \
                                                        p.tile_n, p.ntiles, y, H)
    if (p.tm == 32) pr ? L(1, true) : L(1, false);
    else if (p.tm == 64) pr ? L(2, true) : L(2, false);
    else pr ? L(4, true) : L(4, false);
#undef L
    HIP_CHECK(hipGetLastError());
}
void q4n_dequant(const uint8_t *w, const uint8_t *c, float g, int rows, int n, float *out, int order, hipStream_t st) {
    if (rows % 16 || n % 128) throw std::runtime_error("q4n_dequant: rows % 16, n % 128");
    const long total = long(rows) * n;
    q4n_dequant_kernel<<<unsigned((total + 255) / 256), 256, 0, st>>>(w, c, g, rows, n, out, order);
    HIP_CHECK(hipGetLastError());
}
}  // namespace behemoth

// Qwen3.5 batched-serving kernels: W8A8 FP8 WMMA GEMMs (gfx12 v_wmma_f32_16x16x16_fp8_fp8) with
// dynamic per-token x 128-column activation scales and the checkpoint's 128x128 weight block scales.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen_batch.hpp"
#include "qwen_kv_dev.hpp"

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
typedef unsigned int u4v __attribute__((ext_vector_type(4)));  // native vector (HIP uint4 register arrays end up in scratch)
__device__ __forceinline__ v8f wmma8(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, v8f c) {
    const v2i a = {int(a0), int(a1)}, b = {int(b0), int(b1)};
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}
// 4 floats -> 4 OCP e4m3 bytes (values already within +-448)
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
    int r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    r = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, r, true);
    return uint32_t(r);
}

// one wave per (row, 128-column block); lane = 4 consecutive columns
template <class T>
__device__ __forceinline__ void load4(const T *p, float *v);
template <>
__device__ __forceinline__ void load4<uint16_t>(const uint16_t *p, float *v) {
    const uint2 u = *reinterpret_cast<const uint2 *>(p);
    v[0] = bf2f(uint16_t(u.x));
    v[1] = bf2f(uint16_t(u.x >> 16));
    v[2] = bf2f(uint16_t(u.y));
    v[3] = bf2f(uint16_t(u.y >> 16));
}
template <>
__device__ __forceinline__ void load4<float>(const float *p, float *v) {
    const float4 u = *reinterpret_cast<const float4 *>(p);
    v[0] = u.x;
    v[1] = u.y;
    v[2] = u.z;
    v[3] = u.w;
}
template <class T>
__global__ __launch_bounds__(256) void act_quant_kernel(const T *__restrict__ x, int ldx, int rows, int n,
                                                        uint8_t *__restrict__ q, float *__restrict__ s) {
    const int nb = n / 128;
    const long gid = long(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (gid >= long(rows) * nb) return;
    const int r = int(gid / nb), b = int(gid % nb);
    float v[4];
    load4<T>(x + long(r) * ldx + b * 128 + lane * 4, v);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = am > 0.f ? am / 448.0f : 1.0f;
    float o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = fminf(448.f, fmaxf(-448.f, v[i] / sc));
    *reinterpret_cast<uint32_t *>(q + long(r) * n + b * 128 + lane * 4) = pack_fp8x4(o[0], o[1], o[2], o[3]);
    if (lane == 0) s[long(r) * nb + b] = sc;
}

// zero-centred rmsnorm + fp8 quantisation in one pass: h = bf16(x * rsqrt(mean(x^2)+eps) * (1+w)),
// q / s = act_quant(h). grid rows, block 1024 (wave per 128-column block, strided).
__global__ __launch_bounds__(1024) void norm_quant_kernel(const uint16_t *__restrict__ x, int n,
                                                          const uint16_t *__restrict__ w, float eps,
                                                          uint16_t *__restrict__ h, uint8_t *__restrict__ q,
                                                          float *__restrict__ s) {
    const int r = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n / 128;
    const uint16_t *xr = x + long(r) * n;
    float ss = 0.f;
    for (int b = wave; b < nb; b += 32) {
        float v[4];
        load4<uint16_t>(xr + b * 128 + lane * 4, v);
        ss += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    __shared__ float red[32];
    if (lane == 0) red[wave] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 32; ++i) tot += red[i];
    const float inv = rsqrtf(tot / n + eps);
    for (int b = wave; b < nb; b += 32) {
        const int c0 = b * 128 + lane * 4;
        float v[4], g[4];
        load4<uint16_t>(xr + c0, v);
        load4<uint16_t>(w + c0, g);
        uint16_t hb[4];
        float am = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            hb[i] = f2bf(v[i] * inv * (1.0f + g[i]));
            v[i] = bf2f(hb[i]);
            am = fmaxf(am, fabsf(v[i]));
        }
        *reinterpret_cast<uint2 *>(h + long(r) * n + c0) =
            make_uint2(uint32_t(hb[0]) | (uint32_t(hb[1]) << 16), uint32_t(hb[2]) | (uint32_t(hb[3]) << 16));
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
        const float sc = am > 0.f ? am / 448.0f : 1.0f;
        float o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = fminf(448.f, fmaxf(-448.f, v[i] / sc));
        *reinterpret_cast<uint32_t *>(q + long(r) * n + c0) = pack_fp8x4(o[0], o[1], o[2], o[3]);
        if (lane == 0) s[long(r) * nb + b] = sc;
    }
}

// all-reduce residual add (state += own + peer, bf16 like ar_add_bb_kernel) fused with the next zero-centred rmsnorm +
// fp8 quantisation (norm_quant_kernel): same arithmetic, the new state rows stay in registers. n <= 64 * 128 (two blocks per wave).
__global__ __launch_bounds__(1024) void ar_add_norm_quant_kernel(uint16_t *__restrict__ state, const uint16_t *__restrict__ own,
                                                                 const uint16_t *__restrict__ peer, int rank, int n,
                                                                 const uint16_t *__restrict__ w, float eps, uint16_t *__restrict__ h,
                                                                 uint8_t *__restrict__ q, float *__restrict__ s) {
    const int r = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n / 128;
    const long ro = long(r) * n;
    float xv[2][4];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int b = wave + 32 * j;
        if (b >= nb) continue;
        const long i = ro + b * 128 + lane * 4;
        const uint2 o = *reinterpret_cast<const uint2 *>(own + i), p = *reinterpret_cast<const uint2 *>(peer + i),
                    st = *reinterpret_cast<const uint2 *>(state + i);
        const uint32_t ow[2] = {o.x, o.y}, pw[2] = {p.x, p.y}, sw[2] = {st.x, st.y};
        uint32_t nw[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float o0 = bf2f(uint16_t(ow[k])), o1 = bf2f(uint16_t(ow[k] >> 16));
            const float p0 = bf2f(uint16_t(pw[k])), p1 = bf2f(uint16_t(pw[k] >> 16));
            const uint16_t r0 = f2bf(bf2f(uint16_t(sw[k])) + (rank == 0 ? o0 + p0 : p0 + o0));
            const uint16_t r1 = f2bf(bf2f(uint16_t(sw[k] >> 16)) + (rank == 0 ? o1 + p1 : p1 + o1));
            nw[k] = uint32_t(r0) | (uint32_t(r1) << 16);
            xv[j][2 * k] = bf2f(r0);
            xv[j][2 * k + 1] = bf2f(r1);
        }
        *reinterpret_cast<uint2 *>(state + i) = make_uint2(nw[0], nw[1]);
        ss += xv[j][0] * xv[j][0] + xv[j][1] * xv[j][1] + xv[j][2] * xv[j][2] + xv[j][3] * xv[j][3];
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    __shared__ float red[32];
    if (lane == 0) red[wave] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 32; ++i) tot += red[i];
    const float inv = rsqrtf(tot / n + eps);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int b = wave + 32 * j;
        if (b >= nb) continue;
        const int c0 = b * 128 + lane * 4;
        float g[4];
        load4<uint16_t>(w + c0, g);
        uint16_t hb[4];
        float am = 0.f;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            hb[i] = f2bf(xv[j][i] * inv * (1.0f + g[i]));
            v[i] = bf2f(hb[i]);
            am = fmaxf(am, fabsf(v[i]));
        }
        *reinterpret_cast<uint2 *>(h + ro + c0) =
            make_uint2(uint32_t(hb[0]) | (uint32_t(hb[1]) << 16), uint32_t(hb[2]) | (uint32_t(hb[3]) << 16));
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
        const float sc = am > 0.f ? am / 448.0f : 1.0f;
        float o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = fminf(448.f, fmaxf(-448.f, v[i] / sc));
        *reinterpret_cast<uint32_t *>(q + ro + c0) = pack_fp8x4(o[0], o[1], o[2], o[3]);
        if (lane == 0) s[long(r) * nb + b] = sc;
    }
}

// ---------------------------------------------------------------- decode-sized W8A8 GEMM
// Block = 8 waves = 128 output features (wave: 16 features, A operand = weights straight from global
// into registers), all 16*MT tokens of the K window staged in LDS (B operand). K split over
// gridDim.y; split s writes raw sums of its K blocks to y + s * split_stride.
// WMMA operand layout (gfx12 wave32): lane l -> A row (feature) l%16 / B column (token) l%16; k
// slots 8*(l/16)..+8. For the k-step pair j of a 128-column block lane half h holds the 16 bytes
// [64h + 16j, +16) (decode kernel: each lane streams 64 contiguous weight bytes per K block; the
// prefill kernel uses [32j + 16h, +16) from LDS): the first 8 feed the even step, the last 8 the odd
// step (same k mapping for A and B). D: lane holds features 8*(l/16)+i (i < 8) of token l%16.
constexpr int XS_PAD = 144;  // LDS row stride (bytes) of 128-byte token rows
template <int MT, bool G>
__global__ __launch_bounds__(256) void w8a8_small_kernel(const uint8_t *__restrict__ w, const float *__restrict__ ws,
                                                         int m, int n, const uint8_t *__restrict__ x,
                                                         const float *__restrict__ xs, int rows,
                                                         float *__restrict__ y, int ldy, long split_stride,
                                                         int kbps) {
    __shared__ __align__(16) uint8_t xt[16 * MT][XS_PAD];
    __shared__ float xss[16 * MT];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int nkb = n / 128;
    const int f0 = int(blockIdx.x) * 128 + wave * 16;
    const int kb0 = int(blockIdx.y) * kbps, kb1 = min(nkb, kb0 + kbps);
    const bool active = f0 < m;
    const uint8_t *wr = w + size_t(active ? f0 + c : 0) * n + 64 * h;  // lane half h streams the 64 contiguous bytes [64h, 64h + 64) of each K block
    const float *wsr = ws + size_t(active ? f0 / 128 : 0) * nkb;
    v8f acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    uint4 wc[4], wn[4];
    const int kl = kb1 - 1;
#pragma unroll
    for (int j = 0; j < 4; ++j) wc[j] = *reinterpret_cast<const uint4 *>(wr + size_t(kb0) * 128 + 16 * j);
#pragma unroll
    for (int j = 0; j < 4; ++j) wn[j] = *reinterpret_cast<const uint4 *>(wr + size_t(min(kb0 + 1, kl)) * 128 + 16 * j);
    for (int kb = kb0; kb < kb1; ++kb) {
        if (!G) {
        __syncthreads();
        for (int i = threadIdx.x; i < 16 * MT * 8; i += 256) {
            const int r = i >> 3, qq = i & 7;
            *reinterpret_cast<uint4 *>(&xt[r][qq * 16]) =
                *reinterpret_cast<const uint4 *>(x + size_t(r) * n + size_t(kb) * 128 + qq * 16);
        }
        if (threadIdx.x < 16 * MT) xss[threadIdx.x] = xs[size_t(threadIdx.x) * nkb + kb];
        __syncthreads();
        }
        uint4 wn2[4];  // two K blocks of weight loads in flight
        const int kn = min(kb + 2, kl);
#pragma unroll
        for (int j = 0; j < 4; ++j) wn2[j] = *reinterpret_cast<const uint4 *>(wr + size_t(kn) * 128 + 16 * j);
        const float sw = wsr[kb];
        v8f tmp[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) tmp[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const uint4 b = G ? *reinterpret_cast<const uint4 *>(x + size_t(16 * t + c) * n + size_t(kb) * 128 + 64 * h + 16 * j)
                                  : *reinterpret_cast<const uint4 *>(&xt[16 * t + c][64 * h + 16 * j]);
                tmp[t] = wmma8(wc[j].x, wc[j].y, b.x, b.y, tmp[t]);
                tmp[t] = wmma8(wc[j].z, wc[j].w, b.z, b.w, tmp[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const float sc = sw * (G ? xs[size_t(16 * t + c) * nkb + kb] : xss[16 * t + c]);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(tmp[t][i], sc, acc[t][i]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wc[j] = wn[j];
            wn[j] = wn2[j];
        }
    }
    if (!active) return;
    float *yo = y + long(blockIdx.y) * split_stride;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int tok = 16 * t + c;
        if (tok < rows) {
            float4 *p = reinterpret_cast<float4 *>(yo + size_t(tok) * ldy + f0 + 8 * h);
            p[0] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
            p[1] = make_float4(acc[t][4], acc[t][5], acc[t][6], acc[t][7]);
        }
    }
}
// y[r][j] = sum_s partial[s][r][j] (fixed order)
__global__ void splitk_reduce_kernel(const float *__restrict__ p, int splits, int rows, int m, long sstride,
                                     float *__restrict__ y, int ldy) {
    const long i = long(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= long(rows) * m / 4) return;
    const long e = i * 4;
    const int r = int(e / m), j = int(e % m);
    float4 a = *reinterpret_cast<const float4 *>(p + size_t(r) * m + j);
    for (int s = 1; s < splits; ++s) {
        const float4 b = *reinterpret_cast<const float4 *>(p + s * sstride + size_t(r) * m + j);
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
    }
    *reinterpret_cast<float4 *>(y + size_t(r) * ldy + j) = a;
}

// ---------------------------------------------------------------- prefill-sized W8A8 GEMM
// Block tile 128 features x 128 tokens, 8 waves as 4 (32 features) x 2 (64 tokens); both operands
// staged in LDS per 128-column K block (one weight scale per block tile and K block).
__device__ __forceinline__ float silu_gu(float x) { return x / (1.0f + __expf(-x)); }
// fused gate|up GEMM (GU): the weight is [gate rows | up rows] (F2 each); a block covers 64 features f0.. of both: LDS
// weight row r = 32 * (feature group) + 16 * (a: 0 gate / 1 up) + (feature % 16), so one lane holds the gate and the
// up value of the same (feature, token): epilogue h = bf16(silu(bf16(g)) * bf16(u)) like q_gateup
#define WROW(r) (GU ? ((((r) >> 4) & 1) ? F2 : 0) + f0 + (((r) >> 5) << 4) + ((r) & 15) : fb + (r))
template <int TT, bool GU, bool OB>
__global__ __launch_bounds__(256) void w8a8_big_kernel(const uint8_t *__restrict__ w, const float *__restrict__ ws,
                                                       int m, int n, const uint8_t *__restrict__ x,
                                                       const float *__restrict__ xs, int rows,
                                                       float *__restrict__ y, int ldy, uint16_t *__restrict__ guo) {
    __shared__ __align__(16) uint8_t wt[128][XS_PAD], xt[32 * TT][XS_PAD];
    __shared__ float xss[32 * TT];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int wf = wave & 3, wk = wave >> 2;
    const int nkb = n / 128;
    const int fb = int(blockIdx.y) * 128, tb = int(blockIdx.x) * 32 * TT;  // token blocks fastest: weight tile reuse in L2
    const int F2 = m / 2, f0 = int(blockIdx.y) * 64;
    v8f acc[2][TT];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[a][t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    // global -> register staging: 4 x 16 B of weights and of tokens per thread per K block
    u4v rw[4], rx[TT];
#define GLOAD(kb)                                                                                                  \
    _Pragma("unroll") for (int p = 0; p < 4; ++p) {                                                                \
        const int i = threadIdx.x + 256 * p, r = i >> 3, qq = i & 7;                                               \
        rw[p] = *reinterpret_cast<const u4v *>(w + size_t(WROW(r)) * n + size_t(kb) * 128 + qq * 16);           \
        if (p < TT) {                                                                                              \
            const int tr = min(tb + r, rows - 1);                                                                  \
            rx[p] = *reinterpret_cast<const u4v *>(x + size_t(tr) * n + size_t(kb) * 128 + qq * 16);             \
        }                                                                                                          \
    }
    GLOAD(0);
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
        if (threadIdx.x < 32 * TT) xss[threadIdx.x] = xs[size_t(min(tb + int(threadIdx.x), rows - 1)) * nkb + kb];
        __syncthreads();
        GLOAD(min(kb + 1, nkb - 1));
        const float sw = wsr[kb], sw2 = GU ? wsr2[kb] : sw;
        v8f tmp[2][TT];
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int t = 0; t < TT; ++t) tmp[a][t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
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
        const int tok = tb + wk * 16 * TT + 16 * t + c;
        if (tok >= rows) continue;
        if (GU) {
            uint32_t o[4];
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const float g0 = bf2f(f2bf(acc[0][t][i])), u0 = bf2f(f2bf(acc[1][t][i]));
                const float g1 = bf2f(f2bf(acc[0][t][i + 1])), u1 = bf2f(f2bf(acc[1][t][i + 1]));
                o[i / 2] = uint32_t(f2bf(silu_gu(g0) * u0)) | (uint32_t(f2bf(silu_gu(g1) * u1)) << 16);
            }
            *reinterpret_cast<uint4 *>(guo + size_t(tok) * ldy + f0 + wf * 16 + 8 * h) = make_uint4(o[0], o[1], o[2], o[3]);
            continue;
        }
        if (OB) {  // bf16 output (guo = y as bf16)
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                uint32_t o[4];
#pragma unroll
                for (int i = 0; i < 8; i += 2) o[i / 2] = uint32_t(f2bf(acc[a][t][i])) | (uint32_t(f2bf(acc[a][t][i + 1])) << 16);
                *reinterpret_cast<uint4 *>(guo + size_t(tok) * ldy + fb + wf * 32 + 16 * a + 8 * h) = make_uint4(o[0], o[1], o[2], o[3]);
            }
            continue;
        }
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            float4 *p = reinterpret_cast<float4 *>(y + size_t(tok) * ldy + fb + wf * 32 + 16 * a + 8 * h);
            p[0] = make_float4(acc[a][t][0], acc[a][t][1], acc[a][t][2], acc[a][t][3]);
            p[1] = make_float4(acc[a][t][4], acc[a][t][5], acc[a][t][6], acc[a][t][7]);
        }
    }
}
#undef GLOAD


// ---------------------------------------------------------------- NVFP4 weights x fp8 activations (W4A8)
// Weight = e2m1 value * e4m3 scale (per 16 columns along K) * fp32 gs (per 128 rows). e2m1 values are exact
// e4m3 values.
// Repacked weight layout "tile16" (q_w4_repack, from the checkpoint's [m][n/2] bytes, element 2i in the low nibble, and its
// [m][n/16] e4m3 scales): per tile of 16 rows and per 128-column K block one contiguous 1152-byte chunk,
//   tile_chunk(t, kb) = w4 + (t * (n/128) + kb) * 1152
//   [0, 1024):    weights, 16-byte pieces ((p * 2 + h) * 16 + c): row c of the tile, window half h, windows 4p..4p+3: one
//                 32-bit word per window; byte j of a word holds element j (low nibble) and element 4+j (high nibble) of
//                 columns 16 * window + 8h .. +8
//   [1024, 1152): scales, row c: 8 bytes (windows 0..7) at 1024 + 8 c
// A wave (16 rows) streams its tile's chunks back to back; a lane loads 16 B pieces that are consecutive across the wave
// (512 B per instruction) instead of 16 strided rows per instruction.
constexpr int W4_CHUNK = 1152;
__device__ __forceinline__ void fp4x8_to_fp8(uint32_t w, uint32_t &a0, uint32_t &a1) {
    const uint32_t ev = w & 0x0f0f0f0fu, od = (w >> 4) & 0x0f0f0f0fu;
    // magnitude (3 bits) -> e4m3 byte {0, .5, 1, 1.5, 2, 3, 4, 6}; sign bit 3 -> bit 7
    a0 = __builtin_amdgcn_perm(0x4c484440u, 0x3c383000u, ev & 0x07070707u) | ((ev & 0x08080808u) << 4);
    a1 = __builtin_amdgcn_perm(0x4c484440u, 0x3c383000u, od & 0x07070707u) | ((od & 0x08080808u) << 4);
}
__device__ __forceinline__ void e4m3x8_to_f32(uint2 s, float *f) {
    f[0] = __builtin_amdgcn_cvt_f32_fp8(int(s.x), 0);
    f[1] = __builtin_amdgcn_cvt_f32_fp8(int(s.x), 1);
    f[2] = __builtin_amdgcn_cvt_f32_fp8(int(s.x), 2);
    f[3] = __builtin_amdgcn_cvt_f32_fp8(int(s.x), 3);
    f[4] = __builtin_amdgcn_cvt_f32_fp8(int(s.y), 0);
    f[5] = __builtin_amdgcn_cvt_f32_fp8(int(s.y), 1);
    f[6] = __builtin_amdgcn_cvt_f32_fp8(int(s.y), 2);
    f[7] = __builtin_amdgcn_cvt_f32_fp8(int(s.y), 3);
}
// one thread per output 32-bit word of the chunks (288 words per chunk)
__global__ void w4_repack_kernel(const uint8_t *__restrict__ in, const uint8_t *__restrict__ sc, uint32_t *__restrict__ out,
                                 int m, int n) {
    const long idx = long(blockIdx.x) * blockDim.x + threadIdx.x;
    const int nkb = n / 128;
    const long nchunks = long(m / 16) * nkb;
    if (idx >= nchunks * (W4_CHUNK / 4)) return;
    const long chunk = idx / (W4_CHUNK / 4);
    const int wi = int(idx % (W4_CHUNK / 4));
    const int tile = int(chunk / nkb), kb = int(chunk % nkb);
    uint32_t w = 0;
    if (wi < 256) {
        const int wq = wi & 3, c = (wi >> 2) & 15, ph = wi >> 6;  // ph = p * 2 + h
        const int h = ph & 1, q = (ph >> 1) * 4 + wq;
        const long row = long(tile) * 16 + c;
        for (int e = 0; e < 8; ++e) {
            const long col = long(kb) * 128 + 16 * q + 8 * h + e;
            const uint32_t byte = in[row * (n / 2) + col / 2];
            const uint32_t nib = (col & 1) ? (byte >> 4) : (byte & 15);
            const int j = e & 3, hi = e >> 2;
            w |= nib << (8 * j + 4 * hi);
        }
    } else {
        const int s = wi - 256, c = s >> 1, hh = s & 1;
        const long row = long(tile) * 16 + c;
        for (int i = 0; i < 4; ++i) w |= uint32_t(sc[row * (n / 16) + long(kb) * 8 + 4 * hh + i]) << (8 * i);
    }
    out[idx] = w;
}
#define W4CHUNK(tile, kb) (w4 + (size_t(tile) * size_t(nkb) + size_t(kb)) * size_t(W4_CHUNK))

// ---- exact decode kernel: the e4m3 scale of each 16-column window is applied to the fp32 WMMA result (one WMMA = one
// window), the activation block scale once per K block, gs at the end. A = tokens, B = weights (D[token][feature]).
// Decode-sized: block = 8 waves = 128 features (wave: 16 features), K split over gridDim.y (partials as in w8a8_small).
template <int MT>
__global__ __launch_bounds__(256) void w4a8_small_exact_kernel(const uint8_t *__restrict__ w4, const float *__restrict__ gs,
                                                               int m, int n, const uint8_t *__restrict__ x,
                                                               const float *__restrict__ xs, int rows,
                                                               float *__restrict__ y, int ldy, long split_stride, int kbps) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int nkb = n / 128;
    const int tile = int(blockIdx.x) * 8 + wave, f0 = tile * 16;
    const int kb0 = int(blockIdx.y) * kbps, kb1 = min(nkb, kb0 + kbps);
    const uint8_t *xr = x + size_t(c) * n + 8 * h;
    v8f acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    const int kl = kb1 - 1;
#define LD4(KB, W0, W1, SC)                                                                                    \
    {                                                                                                          \
        const uint8_t *cb_ = W4CHUNK(tile, KB);                                                                \
        W0 = *reinterpret_cast<const uint4 *>(cb_ + (0 * 2 + h) * 256 + c * 16);                               \
        W1 = *reinterpret_cast<const uint4 *>(cb_ + (1 * 2 + h) * 256 + c * 16);                               \
        SC = *reinterpret_cast<const uint2 *>(cb_ + 1024 + c * 8);                                             \
    }
    uint4 wc[2], wn[2];
    uint2 sc_c, sc_n;
    LD4(kb0, wc[0], wc[1], sc_c);
    {
        const int k1 = min(kb0 + 1, kl);
        LD4(k1, wn[0], wn[1], sc_n);
    }
    for (int kb = kb0; kb < kb1; ++kb) {
        uint4 wn2[2];
        uint2 sc_n2;
        {
            const int kn = min(kb + 2, kl);
            LD4(kn, wn2[0], wn2[1], sc_n2);
        }
        float sf[8];
        e4m3x8_to_f32(sc_c, sf);
        const uint32_t wd[8] = {wc[0].x, wc[0].y, wc[0].z, wc[0].w, wc[1].x, wc[1].y, wc[1].z, wc[1].w};
        v8f bk[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) bk[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            uint32_t b0, b1;
            fp4x8_to_fp8(wd[q], b0, b1);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const uint2 a = *reinterpret_cast<const uint2 *>(xr + size_t(16 * t) * n + size_t(kb) * 128 + 16 * q);
                const v8f d = wmma8(a.x, a.y, b0, b1, v8f{0, 0, 0, 0, 0, 0, 0, 0});
#pragma unroll
                for (int i = 0; i < 8; ++i) bk[t][i] = fmaf(d[i], sf[q], bk[t][i]);
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(bk[t][i], xs[size_t(16 * t + 8 * h + i) * nkb + kb], acc[t][i]);
        wc[0] = wn[0];
        wc[1] = wn[1];
        sc_c = sc_n;
        wn[0] = wn2[0];
        wn[1] = wn2[1];
        sc_n = sc_n2;
    }
#undef LD4
    const float g = gs[f0 / 128];
    float *yo = y + long(blockIdx.y) * split_stride + f0 + c;
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = 16 * t + 8 * h + i;
            if (tok < rows) yo[size_t(tok) * ldy] = acc[t][i] * g;
        }
}

// ---- v2: the e2m1 x e4m3-scale product is formed in the dequantisation (one 8-entry e4m3 LUT per 16-column window:
// e4m3(c * s / 8), c in {0,.5,1,1.5,2,3,4,6}; the /8 keeps 6 * 448 inside the e4m3 range and is undone with the fp32
// result), so the WMMA loop has no per-window rescale: ONE fp32 rescale (activation block scale) per K block. The e4m3
// rounding of the product is not exact for ~23% of the weights (codes 1.5/3/6 with an odd-mantissa scale): rms weight error
// 2.1% of |w| on top of the 9-10% e2m1 quantisation error (QWEN_W4_EXACT=1: the exact kernels above).
template <int J>
__device__ __forceinline__ void w4_lut(uint32_t sw, uint32_t &lo, uint32_t &hi) {
    const float s = __builtin_amdgcn_cvt_f32_fp8(int(sw), J);
    int t = __builtin_amdgcn_cvt_pk_fp8_f32(0.f, s * 0.0625f, 0, false);
    lo = uint32_t(__builtin_amdgcn_cvt_pk_fp8_f32(s * 0.125f, s * 0.1875f, t, true));
    t = __builtin_amdgcn_cvt_pk_fp8_f32(s * 0.25f, s * 0.375f, 0, false);
    hi = uint32_t(__builtin_amdgcn_cvt_pk_fp8_f32(s * 0.5f, s * 0.75f, t, true));
}
__device__ __forceinline__ uint32_t fp4x4_lut(uint32_t sel8, uint32_t sgn8, uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, sel8) | sgn8;
}
// 8 nibbles (byte j: element j low, element 4+j high) -> 8 prescaled e4m3 bytes (a0: elements 0..3, a1: 4..7)
__device__ __forceinline__ void w4_deq8(uint32_t w, uint32_t lo, uint32_t hi, uint32_t &a0, uint32_t &a1) {
    a0 = fp4x4_lut(w & 0x07070707u, (w << 4) & 0x80808080u, lo, hi);
    a1 = fp4x4_lut((w >> 4) & 0x07070707u, w & 0x80808080u, lo, hi);
}
// 16 columns of a window (words w0: columns 0..7, w1: 8..15) -> 16 prescaled e4m3 bytes
#define W4_DQ(Q, S, W0, W1, OUT)                       \
    {                                                  \
        uint32_t lo_, hi_, a0_, a1_, b0_, b1_;         \
        w4_lut<Q>(S, lo_, hi_);                        \
        w4_deq8(W0, lo_, hi_, a0_, a1_);               \
        w4_deq8(W1, lo_, hi_, b0_, b1_);               \
        OUT = u4v{a0_, a1_, b0_, b1_};                 \
    }

// Decode-sized v2: A = weights (16 features x 16 K slots), B = tokens: D[feature][token], so the lane that owns token c also
// owns its activation scale (one load per K block and tile). Lane (c, h) dequantises windows 4h..4h+3 (64 weights of
// feature c, 32 contiguous packed bytes + 4 scale bytes per K block); WMMA j consumes 8 consecutive columns of them
// (columns 64h + 8j.. of the K block) against the same columns of the tokens, so each lane half contributes its own columns.
template <int MT>
__global__ __launch_bounds__(256) void w4a8_small_kernel(const uint8_t *__restrict__ w4, const float *__restrict__ gs, int m,
                                                         int n, const uint8_t *__restrict__ x, const float *__restrict__ xs,
                                                         int rows, float *__restrict__ y, int ldy, long split_stride,
                                                         int kbps) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int nkb = n / 128;
    const int tile = int(blockIdx.x) * 8 + wave, f0 = tile * 16;
    const int kb0 = int(blockIdx.y) * kbps, kb1 = min(nkb, kb0 + kbps);
    const uint8_t *xr = x + size_t(c) * n + 64 * h;
    const float *xsr = xs + size_t(c) * nkb;
    v8f acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    const int kl = kb1 - 1;
#define LD4(KB, W0, W1, SC)                                                                                    \
    {                                                                                                          \
        const uint8_t *cb_ = W4CHUNK(tile, KB);                                                                \
        W0 = *reinterpret_cast<const u4v *>(cb_ + (h * 2 + 0) * 256 + c * 16);                                 \
        W1 = *reinterpret_cast<const u4v *>(cb_ + (h * 2 + 1) * 256 + c * 16);                                 \
        SC = *reinterpret_cast<const uint32_t *>(cb_ + 1024 + c * 8 + 4 * h);                                  \
    }
    u4v wc0, wc1, wn0, wn1;
    uint32_t sc_c, sc_n;
    LD4(kb0, wc0, wc1, sc_c);
    {
        const int k1 = min(kb0 + 1, kl);
        LD4(k1, wn0, wn1, sc_n);
    }
    for (int kb = kb0; kb < kb1; ++kb) {
        u4v wn20, wn21;
        uint32_t sc_n2;
        {
            const int kn = min(kb + 2, kl);
            LD4(kn, wn20, wn21, sc_n2);
        }
        // token columns past `rows` are not loaded (zeros): at 1..8 rows the activation traffic drops 16x..2x; their outputs are never stored
        float xsv[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) xsv[t] = (16 * t + c < rows) ? xsr[size_t(16 * t) * nkb + kb] : 0.f;
        v8f tmp[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) tmp[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t w0[4] = {wc0.x, wc0.y, wc0.z, wc0.w}, w1[4] = {wc1.x, wc1.y, wc1.z, wc1.w};
#define OP(Q)                                                                                                       \
    {                                                                                                               \
        u4v d_;                                                                                                     \
        W4_DQ(Q, sc_c, w0[Q], w1[Q], d_);                                                                           \
        _Pragma("unroll") for (int t = 0; t < MT; ++t) {                                                            \
            const u4v xa = (16 * t + c < rows)                                                                      \
                               ? *reinterpret_cast<const u4v *>(xr + size_t(16 * t) * n + size_t(kb) * 128 + 16 * Q) \
                               : u4v{0, 0, 0, 0};                                                                   \
            tmp[t] = wmma8(d_.x, d_.y, xa.x, xa.y, tmp[t]);                                                         \
            tmp[t] = wmma8(d_.z, d_.w, xa.z, xa.w, tmp[t]);                                                         \
        }                                                                                                           \
    }
        OP(0) OP(1) OP(2) OP(3)
#undef OP
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(tmp[t][i], xsv[t], acc[t][i]);
        wc0 = wn0;
        wc1 = wn1;
        sc_c = sc_n;
        wn0 = wn20;
        wn1 = wn21;
        sc_n = sc_n2;
    }
#undef LD4
    const float g8 = 8.f * gs[f0 / 128];
    float *yo = y + long(blockIdx.y) * split_stride + f0 + 8 * h;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int tok = 16 * t + c;
        if (tok >= rows) continue;
        float4 *p = reinterpret_cast<float4 *>(yo + size_t(tok) * ldy);
        p[0] = make_float4(acc[t][0] * g8, acc[t][1] * g8, acc[t][2] * g8, acc[t][3] * g8);
        p[1] = make_float4(acc[t][4] * g8, acc[t][5] * g8, acc[t][6] * g8, acc[t][7] * g8);
    }
}

// Prefill-sized exact kernel: tile 128 features x 32*TT tokens, 8 waves as 4 (32 features) x 2 (16*TT tokens). Weights are
// dequantised to e4m3 (unscaled) into LDS per 128-column K block, their 16-column scales kept beside them.
template <int TT>
__global__ __launch_bounds__(256) void w4a8_big_exact_kernel(const uint8_t *__restrict__ w4, const float *__restrict__ gs,
                                                             int m, int n, const uint8_t *__restrict__ x,
                                                             const float *__restrict__ xs, int rows, float *__restrict__ y,
                                                             int ldy) {
    __shared__ __align__(16) uint8_t wt[128][XS_PAD], xt[32 * TT][XS_PAD];
    __shared__ __align__(8) uint8_t ssl[128][8];
    __shared__ float xss[32 * TT];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int wf = wave & 3, wk = wave >> 2;
    const int nkb = n / 128;
    const int fb = int(blockIdx.y) * 128, tb = int(blockIdx.x) * 32 * TT;
    v8f acc[2][TT];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[a][t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    u4v rw[2], rx[TT];
    uint2 rs = make_uint2(0, 0);
    const int wr_ = threadIdx.x >> 1, wh = threadIdx.x & 1;  // weight staging: row, half
    const int wtile = (fb + wr_) >> 4, wc_ = wr_ & 15, stile = (fb + int(threadIdx.x & 127)) >> 4, sc_ = threadIdx.x & 15;
#define GLOAD4(kb)                                                                                                 \
    do {                                                                                                           \
        const uint8_t *p_ = W4CHUNK(wtile, kb) + wh * 256 + wc_ * 16;                                              \
        rw[0] = *reinterpret_cast<const u4v *>(p_);                                                              \
        rw[1] = *reinterpret_cast<const u4v *>(p_ + 512);                                                        \
        if (threadIdx.x < 128) rs = *reinterpret_cast<const uint2 *>(W4CHUNK(stile, kb) + 1024 + sc_ * 8);         \
        _Pragma("unroll") for (int p = 0; p < TT; ++p) {                                                           \
            const int i = threadIdx.x + 256 * p, r = i >> 3, qq = i & 7;                                           \
            const int tr = min(tb + r, rows - 1);                                                                  \
            rx[p] = *reinterpret_cast<const u4v *>(x + size_t(tr) * n + size_t(kb) * 128 + qq * 16);             \
        }                                                                                                          \
    } while (0)
    GLOAD4(0);
    for (int kb = 0; kb < nkb; ++kb) {
        __syncthreads();
        {
            const uint32_t wd[8] = {rw[0].x, rw[0].y, rw[0].z, rw[0].w, rw[1].x, rw[1].y, rw[1].z, rw[1].w};
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                uint32_t b0, b1;
                fp4x8_to_fp8(wd[q], b0, b1);
                *reinterpret_cast<uint2 *>(&wt[wr_][16 * q + 8 * wh]) = make_uint2(b0, b1);
            }
        }
        if (threadIdx.x < 128) *reinterpret_cast<uint2 *>(&ssl[threadIdx.x][0]) = rs;
#pragma unroll
        for (int p = 0; p < TT; ++p) {
            const int i = threadIdx.x + 256 * p, r = i >> 3, qq = i & 7;
            *reinterpret_cast<u4v *>(&xt[r][qq * 16]) = rx[p];
        }
        if (threadIdx.x < 32 * TT) xss[threadIdx.x] = xs[size_t(min(tb + int(threadIdx.x), rows - 1)) * nkb + kb];
        __syncthreads();
        GLOAD4(min(kb + 1, nkb - 1));
        float sf[2][8];
#pragma unroll
        for (int a = 0; a < 2; ++a) e4m3x8_to_f32(*reinterpret_cast<const uint2 *>(&ssl[wf * 32 + 16 * a + c][0]), sf[a]);
        v8f bk[2][TT];
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int t = 0; t < TT; ++t) bk[a][t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            uint2 bw[2], ax[TT];
#pragma unroll
            for (int a = 0; a < 2; ++a) bw[a] = *reinterpret_cast<const uint2 *>(&wt[wf * 32 + 16 * a + c][16 * q + 8 * h]);
#pragma unroll
            for (int t = 0; t < TT; ++t) ax[t] = *reinterpret_cast<const uint2 *>(&xt[wk * 16 * TT + 16 * t + c][16 * q + 8 * h]);
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const v8f d = wmma8(ax[t].x, ax[t].y, bw[a].x, bw[a].y, v8f{0, 0, 0, 0, 0, 0, 0, 0});
#pragma unroll
                    for (int i = 0; i < 8; ++i) bk[a][t][i] = fmaf(d[i], sf[a][q], bk[a][t][i]);
                }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float xv = xss[wk * 16 * TT + 16 * t + 8 * h + i];
#pragma unroll
                for (int a = 0; a < 2; ++a) acc[a][t][i] = fmaf(bk[a][t][i], xv, acc[a][t][i]);
            }
    }
#undef GLOAD4
    const float g = gs[fb / 128];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = tb + wk * 16 * TT + 16 * t + 8 * h + i;
            if (tok >= rows) continue;
#pragma unroll
            for (int a = 0; a < 2; ++a) y[size_t(tok) * ldy + fb + wf * 32 + 16 * a + c] = acc[a][t][i] * g;
        }
}

// Prefill v2 (W8A8-style main loop on the LDS tile of prescaled e4m3 weights, see above). Thread (row, wh) loads the 16 B of
// windows 4wh..4wh+3 for both halves and their 4 scale bytes, so every window is dequantised by one thread (LUT built once).
template <int TT, bool GU, bool OB>
__global__ __launch_bounds__(256) void w4a8_big2_kernel(const uint8_t *__restrict__ w4, const float *__restrict__ gs, int m,
                                                        int n, const uint8_t *__restrict__ x, const float *__restrict__ xs,
                                                        int rows, float *__restrict__ y, int ldy,
                                                        uint16_t *__restrict__ guo) {
    __shared__ __align__(16) uint8_t wt[128][XS_PAD], xt[32 * TT][XS_PAD];
    __shared__ float xss[32 * TT];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int wf = wave & 3, wk = wave >> 2;
    const int nkb = n / 128;
    const int fb = int(blockIdx.y) * 128, tb = int(blockIdx.x) * 32 * TT;
    const int F2 = m / 2, f0 = int(blockIdx.y) * 64;
    v8f acc[2][TT];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[a][t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    const int sr_ = threadIdx.x >> 1, wh = threadIdx.x & 1;  // weight staging: tile row, window group
    const int grow = WROW(sr_), wtile = grow >> 4, wc_ = grow & 15;
    u4v rw0, rw1, rx[TT];
    uint32_t rs;
#define GLOAD4(kb)                                                                                                 \
    do {                                                                                                           \
        const uint8_t *p_ = W4CHUNK(wtile, kb);                                                                    \
        rw0 = *reinterpret_cast<const u4v *>(p_ + (wh * 2 + 0) * 256 + wc_ * 16);                                  \
        rw1 = *reinterpret_cast<const u4v *>(p_ + (wh * 2 + 1) * 256 + wc_ * 16);                                  \
        rs = *reinterpret_cast<const uint32_t *>(p_ + 1024 + wc_ * 8 + 4 * wh);                                    \
        _Pragma("unroll") for (int p = 0; p < TT; ++p) {                                                           \
            const int i = threadIdx.x + 256 * p, r = i >> 3, qq = i & 7;                                           \
            const int tr = min(tb + r, rows - 1);                                                                  \
            rx[p] = *reinterpret_cast<const u4v *>(x + size_t(tr) * n + size_t(kb) * 128 + qq * 16);             \
        }                                                                                                          \
    } while (0)
    GLOAD4(0);
    for (int kb = 0; kb < nkb; ++kb) {
        u4v dq[4];
        {
            const uint32_t w0[4] = {rw0.x, rw0.y, rw0.z, rw0.w}, w1[4] = {rw1.x, rw1.y, rw1.z, rw1.w};
            W4_DQ(0, rs, w0[0], w1[0], dq[0]) W4_DQ(1, rs, w0[1], w1[1], dq[1]) W4_DQ(2, rs, w0[2], w1[2], dq[2])
            W4_DQ(3, rs, w0[3], w1[3], dq[3])
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) *reinterpret_cast<u4v *>(&wt[sr_][64 * wh + 16 * q]) = dq[q];
#pragma unroll
        for (int p = 0; p < TT; ++p) {
            const int i = threadIdx.x + 256 * p, r = i >> 3, qq = i & 7;
            *reinterpret_cast<u4v *>(&xt[r][qq * 16]) = rx[p];
        }
        if (threadIdx.x < 32 * TT) xss[threadIdx.x] = xs[size_t(min(tb + int(threadIdx.x), rows - 1)) * nkb + kb];
        __syncthreads();
        GLOAD4(min(kb + 1, nkb - 1));
        v8f tmp[2][TT];
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int t = 0; t < TT; ++t) tmp[a][t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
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
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[a][t][i] = fmaf(tmp[a][t][i], xv, acc[a][t][i]);
        }
    }
#undef GLOAD4
    // 8 * gs: the prescale; gate / up rows of the GU tile come from two tensors (two gs entries)
    const float g8 = 8.f * gs[GU ? f0 / 128 : fb / 128], g8u = GU ? 8.f * gs[(F2 + f0) / 128] : g8;
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const int tok = tb + wk * 16 * TT + 16 * t + c;
        if (tok >= rows) continue;
        if (GU) {
            uint32_t o[4];
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const float g0 = bf2f(f2bf(acc[0][t][i] * g8)), u0 = bf2f(f2bf(acc[1][t][i] * g8u));
                const float g1 = bf2f(f2bf(acc[0][t][i + 1] * g8)), u1 = bf2f(f2bf(acc[1][t][i + 1] * g8u));
                o[i / 2] = uint32_t(f2bf(silu_gu(g0) * u0)) | (uint32_t(f2bf(silu_gu(g1) * u1)) << 16);
            }
            *reinterpret_cast<uint4 *>(guo + size_t(tok) * ldy + f0 + wf * 16 + 8 * h) = make_uint4(o[0], o[1], o[2], o[3]);
            continue;
        }
        if (OB) {
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                uint32_t o[4];
#pragma unroll
                for (int i = 0; i < 8; i += 2)
                    o[i / 2] = uint32_t(f2bf(acc[a][t][i] * g8)) | (uint32_t(f2bf(acc[a][t][i + 1] * g8)) << 16);
                *reinterpret_cast<uint4 *>(guo + size_t(tok) * ldy + fb + wf * 32 + 16 * a + 8 * h) = make_uint4(o[0], o[1], o[2], o[3]);
            }
            continue;
        }
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            float4 *p = reinterpret_cast<float4 *>(y + size_t(tok) * ldy + fb + wf * 32 + 16 * a + 8 * h);
            p[0] = make_float4(acc[a][t][0] * g8, acc[a][t][1] * g8, acc[a][t][2] * g8, acc[a][t][3] * g8);
            p[1] = make_float4(acc[a][t][4] * g8, acc[a][t][5] * g8, acc[a][t][6] * g8, acc[a][t][7] * g8);
        }
    }
}

// ---------------------------------------------------------------- bf16 GEMV, any row count
// grid (row groups of 8, feature groups of 8): consecutive blocks share a weight tile (L2 reuse).
template <int R>
__global__ __launch_bounds__(256) void bf16_gemv_any_kernel(const uint16_t *__restrict__ w, int m, int n,
                                                            const uint16_t *__restrict__ x, int ldx, int rows,
                                                            float *__restrict__ y, int ldy) {
    const int lane = threadIdx.x & 31;
    const int j = int(blockIdx.y) * 8 + (threadIdx.x >> 5);
    const int row0 = int(blockIdx.x) * R;
    if (j >= m) return;
    const int live = min(R, rows - row0);
    const uint16_t *wr = w + size_t(j) * n;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int d = lane * 8; d < n; d += 256) {
        const uint4 pk = *reinterpret_cast<const uint4 *>(wr + d);
        const uint32_t pw[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < live) {
                const uint4 xa = *reinterpret_cast<const uint4 *>(x + size_t(row0 + r) * ldx + d);
                const uint32_t px[4] = {xa.x, xa.y, xa.z, xa.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc[r] = fmaf(bf2f(uint16_t(px[q])), bf2f(uint16_t(pw[q])), acc[r]);
                    acc[r] = fmaf(bf2f(uint16_t(px[q] >> 16)), bf2f(uint16_t(pw[q] >> 16)), acc[r]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0 && r < live) y[size_t(row0 + r) * ldy + j] = v;
    }
}

// 128x128 block quantisation of bf16 weights: one block (256 threads) per (row block, col block)
__global__ __launch_bounds__(256) void quant_weight_kernel(const uint16_t *__restrict__ w, int m, int n,
                                                           uint8_t *__restrict__ w8, float *__restrict__ ws) {
    const int rb = blockIdx.y, cb = blockIdx.x, nb = n / 128;
    __shared__ float red[8];
    float am = 0.f;
    for (int i = threadIdx.x; i < 128 * 128; i += 256) {
        const int r = rb * 128 + i / 128, cc = cb * 128 + i % 128;
        if (r < m) am = fmaxf(am, fabsf(bf2f(w[size_t(r) * n + cc])));
    }
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = am;
    __syncthreads();
    am = 0.f;
    for (int i = 0; i < 8; ++i) am = fmaxf(am, red[i]);
    const float sc = am > 0.f ? am / 448.f : 1.f;
    for (int i = threadIdx.x * 4; i < 128 * 128; i += 1024) {
        const int r = rb * 128 + i / 128, cc = cb * 128 + i % 128;
        if (r >= m) continue;
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = fminf(448.f, fmaxf(-448.f, bf2f(w[size_t(r) * n + cc + k]) / sc));
        *reinterpret_cast<uint32_t *>(w8 + size_t(r) * n + cc) = pack_fp8x4(v[0], v[1], v[2], v[3]);
    }
    if (threadIdx.x == 0) ws[size_t(rb) * nb + cb] = sc;
}
}  // namespace

void q_act_quant(const uint16_t *x, int ldx, int rows, int n, uint8_t *q, float *s, hipStream_t st) {
    if (n % 128 || ldx % 4) throw std::runtime_error("q_act_quant: n % 128");
    const long waves = long(rows) * (n / 128);
    act_quant_kernel<uint16_t><<<unsigned((waves + 7) / 8), 256, 0, st>>>(x, ldx, rows, n, q, s);
    HIP_CHECK(hipGetLastError());
}
void q_norm_quant(const uint16_t *x, int rows, int n, const uint16_t *w, float eps, uint16_t *h, uint8_t *q, float *s,
                  hipStream_t st) {
    if (n % 128) throw std::runtime_error("q_norm_quant: n % 128");
    norm_quant_kernel<<<unsigned(rows), 1024, 0, st>>>(x, n, w, eps, h, q, s);
    HIP_CHECK(hipGetLastError());
}
void q_act_quant_f32(const float *x, int ldx, int rows, int n, uint8_t *q, float *s, hipStream_t st) {
    if (n % 128 || ldx % 4) throw std::runtime_error("q_act_quant_f32: n % 128");
    const long waves = long(rows) * (n / 128);
    act_quant_kernel<float><<<unsigned((waves + 7) / 8), 256, 0, st>>>(x, ldx, rows, n, q, s);
    HIP_CHECK(hipGetLastError());
}

int q_w8a8_splits(int m, int n) {
    // aim for >= ~2048 waves streaming weights; each split keeps >= 2 K blocks
    const int fblocks = (m + 127) / 128, nkb = n / 128;
    static const int target = std::getenv("QWEN_SPLITW") ? std::atoi(std::getenv("QWEN_SPLITW")) : 256;
    int want = std::max(1, target / std::max(1, fblocks));
    want = std::min(want, std::max(1, nkb / 2));
    const int kbps = (nkb + want - 1) / want;
    return (nkb + kbps - 1) / kbps;
}
size_t q_w8a8_small_scratch(int m, int n, int rows) {
    const int s = q_w8a8_splits(m, n);
    return s > 1 ? size_t(s) * size_t(rows) * size_t(m) : 0;
}
void q_w8a8_small(const uint8_t *w, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int rows,
                  float *y, int ldy, float *partial, hipStream_t st) {
    if (m % 16 || n % 128 || rows > 64 || rows < 1) throw std::runtime_error("q_w8a8_small: shape");
    const int nkb = n / 128, splits = q_w8a8_splits(m, n);
    const int kbps = (nkb + splits - 1) / splits;
    const dim3 grid(unsigned((m + 127) / 128), unsigned(splits));
    float *out = splits > 1 ? partial : y;
    const int ldo = splits > 1 ? m : ldy;
    const long ss = long(rows) * m;
    if (splits > 1 && !partial) throw std::runtime_error("q_w8a8_small: partial scratch required");
    const int mt = (rows + 15) / 16;
#define QW8(MT, G) w8a8_small_kernel<MT, G><<<grid, 256, 0, st>>>(w, ws, m, n, x8, xs, rows, out, ldo, ss, kbps)
    // B straight from global for 3-4 tiles too (the LDS-staged variant, QWEN_W8A8_LDS=1, was ~1.5x slower at 33-64
    // rows: two barriers per K block stall the weight stream); same bits, only the operand source differs
    static const int g_all = std::getenv("QWEN_W8A8_LDS") ? 0 : 1;
    switch (mt) {
    case 1: QW8(1, true); break;
    case 2: QW8(2, true); break;
    case 3: if (g_all) QW8(3, true); else QW8(3, false); break;
    default: if (g_all) QW8(4, true); else QW8(4, false); break;
    }
#undef QW8
    HIP_CHECK(hipGetLastError());
    if (splits > 1) {
        const long n4 = long(rows) * m / 4;
        splitk_reduce_kernel<<<unsigned((n4 + 255) / 256), 256, 0, st>>>(partial, splits, rows, m, ss, y, ldy);
        HIP_CHECK(hipGetLastError());
    }
}
void q_w8a8_big(const uint8_t *w, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int rows,
                float *y, int ldy, hipStream_t st) {
    if (m % 128 || n % 128) throw std::runtime_error("q_w8a8_big: m, n % 128");
    static const int tt = std::getenv("QWEN_BIG_TT") ? std::atoi(std::getenv("QWEN_BIG_TT")) : 4;
    if (tt == 2) {
        const dim3 grid(unsigned((rows + 63) / 64), unsigned(m / 128));
        w8a8_big_kernel<2, false, false><<<grid, 256, 0, st>>>(w, ws, m, n, x8, xs, rows, y, ldy, nullptr);
    } else {
        const dim3 grid(unsigned((rows + 127) / 128), unsigned(m / 128));
        w8a8_big_kernel<4, false, false><<<grid, 256, 0, st>>>(w, ws, m, n, x8, xs, rows, y, ldy, nullptr);
    }
    HIP_CHECK(hipGetLastError());
}
// same GEMM, bf16 output (bf16(acc): what the consumers of the fp32 output round to anyway)
void q_w8a8_big_bf16(const uint8_t *w, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int rows,
                     uint16_t *yb, int ldy, hipStream_t st) {
    if (m % 128 || n % 128) throw std::runtime_error("q_w8a8_big_bf16: m, n % 128");
    const dim3 grid(unsigned((rows + 127) / 128), unsigned(m / 128));
    w8a8_big_kernel<4, false, true><<<grid, 256, 0, st>>>(w, ws, m, n, x8, xs, rows, nullptr, ldy, yb);
    HIP_CHECK(hipGetLastError());
}
// gate|up GEMM + silu(gate) * up epilogue: w = [gate rows | up rows] (m = 2F), gu[rows][ldo] bf16 (F columns); 128 x 128 tiles
void q_w8a8_gateup(const uint8_t *w, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int rows,
                   uint16_t *gu, int ldo, hipStream_t st) {
    if (m % 256 || n % 128) throw std::runtime_error("q_w8a8_gateup: m % 256, n % 128");
    const dim3 grid(unsigned((rows + 127) / 128), unsigned(m / 128));
    w8a8_big_kernel<4, true, false><<<grid, 256, 0, st>>>(w, ws, m, n, x8, xs, rows, nullptr, ldo, gu);
    HIP_CHECK(hipGetLastError());
}
void q_w8a8(const uint8_t *w, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int rows,
            float *y, int ldy, float *partial, hipStream_t st) {
    if (rows <= 64) q_w8a8_small(w, ws, m, n, x8, xs, rows, y, ldy, partial, st);
    else q_w8a8_big(w, ws, m, n, x8, xs, rows, y, ldy, st);
}
void q_w4_repack(const uint8_t *packed, const uint8_t *scales, uint8_t *out, int m, int n, hipStream_t st) {
    if (n % 128 || m % 128) throw std::runtime_error("q_w4_repack: m, n % 128");
    const long words = long(m / 16) * (n / 128) * (W4_CHUNK / 4);
    w4_repack_kernel<<<unsigned((words + 255) / 256), 256, 0, st>>>(packed, scales, reinterpret_cast<uint32_t *>(out), m, n);
    HIP_CHECK(hipGetLastError());
}
// K splits of the W4A8 decode kernels: aim for >= target blocks (QWEN_W4_SPLITW, default 64: swept 64..1024, see NOTES)
int q_w4a8_splits(int m, int n) {
    const int fblocks = (m + 127) / 128, nkb = n / 128;
    static const int target = std::getenv("QWEN_W4_SPLITW") ? std::atoi(std::getenv("QWEN_W4_SPLITW")) : 64;
    int want = std::max(1, target / std::max(1, fblocks));
    want = std::min(want, std::max(1, nkb / 2));
    const int kbps = (nkb + want - 1) / want;
    return (nkb + kbps - 1) / kbps;
}
size_t q_w4a8_small_scratch(int m, int n, int rows) {
    const int s = q_w4a8_splits(m, n);
    return s > 1 ? size_t(s) * size_t(rows) * size_t(m) : 0;
}
static bool w4_exact() {
    static const bool e = std::getenv("QWEN_W4_EXACT") && std::getenv("QWEN_W4_EXACT")[0] == '1';
    return e;
}
static void w4a8_small_launch(bool exact, const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs,
                              int rows, float *y, int ldy, float *partial, hipStream_t st) {
    if (m % 128 || n % 128 || rows > 64 || rows < 1) throw std::runtime_error("q_w4a8_small: shape");
    const int nkb = n / 128, splits = q_w4a8_splits(m, n);
    const int kbps = (nkb + splits - 1) / splits;
    const dim3 grid(unsigned(m / 128), unsigned(splits));
    float *out = splits > 1 ? partial : y;
    const int ldo = splits > 1 ? m : ldy;
    const long ss = long(rows) * m;
    if (splits > 1 && !partial) throw std::runtime_error("q_w4a8_small: partial scratch required");
    const int mt = (rows + 15) / 16;
#define QW4(MT)                                                                                                         \
    if (exact) w4a8_small_exact_kernel<MT><<<grid, 256, 0, st>>>(w4, gs, m, n, x8, xs, rows, out, ldo, ss, kbps);       \
    else w4a8_small_kernel<MT><<<grid, 256, 0, st>>>(w4, gs, m, n, x8, xs, rows, out, ldo, ss, kbps)
    switch (mt) {
    case 1: QW4(1); break;
    case 2: QW4(2); break;
    case 3: QW4(3); break;
    default: QW4(4); break;
    }
#undef QW4
    HIP_CHECK(hipGetLastError());
    if (splits > 1) {
        const long n4 = long(rows) * m / 4;
        splitk_reduce_kernel<<<unsigned((n4 + 255) / 256), 256, 0, st>>>(partial, splits, rows, m, ss, y, ldy);
        HIP_CHECK(hipGetLastError());
    }
}
void q_w4a8_small(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows, float *y,
                  int ldy, float *partial, hipStream_t st) {
    w4a8_small_launch(w4_exact(), w4, gs, m, n, x8, xs, rows, y, ldy, partial, st);
}
void q_w4a8_small_exact(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows,
                        float *y, int ldy, float *partial, hipStream_t st) {
    w4a8_small_launch(true, w4, gs, m, n, x8, xs, rows, y, ldy, partial, st);
}
void q_w4a8_big_exact(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows, float *y,
                      int ldy, hipStream_t st) {
    if (m % 128 || n % 128) throw std::runtime_error("q_w4a8_big: m, n % 128");
    const dim3 grid(unsigned((rows + 127) / 128), unsigned(m / 128));
    w4a8_big_exact_kernel<4><<<grid, 256, 0, st>>>(w4, gs, m, n, x8, xs, rows, y, ldy);
    HIP_CHECK(hipGetLastError());
}
void q_w4a8_big(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows, float *y,
                int ldy, hipStream_t st) {
    if (w4_exact()) return q_w4a8_big_exact(w4, gs, m, n, x8, xs, rows, y, ldy, st);
    if (m % 128 || n % 128) throw std::runtime_error("q_w4a8_big: m, n % 128");
    const dim3 grid(unsigned((rows + 127) / 128), unsigned(m / 128));
    w4a8_big2_kernel<4, false, false><<<grid, 256, 0, st>>>(w4, gs, m, n, x8, xs, rows, y, ldy, nullptr);
    HIP_CHECK(hipGetLastError());
}
void q_w4a8_big_bf16(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows,
                     uint16_t *yb, int ldy, hipStream_t st) {
    if (m % 128 || n % 128) throw std::runtime_error("q_w4a8_big_bf16: m, n % 128");
    const dim3 grid(unsigned((rows + 127) / 128), unsigned(m / 128));
    w4a8_big2_kernel<4, false, true><<<grid, 256, 0, st>>>(w4, gs, m, n, x8, xs, rows, nullptr, ldy, yb);
    HIP_CHECK(hipGetLastError());
}
void q_w4a8_gateup(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows,
                   uint16_t *gu, int ldo, hipStream_t st) {
    if (m % 256 || n % 128) throw std::runtime_error("q_w4a8_gateup: m % 256, n % 128");
    const dim3 grid(unsigned((rows + 127) / 128), unsigned(m / 128));
    w4a8_big2_kernel<4, true, false><<<grid, 256, 0, st>>>(w4, gs, m, n, x8, xs, rows, nullptr, ldo, gu);
    HIP_CHECK(hipGetLastError());
}
void q_w4a8(const uint8_t *w4, const float *gs, int m, int n, const uint8_t *x8, const float *xs, int rows, float *y, int ldy,
            float *partial, hipStream_t st) {
    if (rows <= 64) q_w4a8_small(w4, gs, m, n, x8, xs, rows, y, ldy, partial, st);
    else q_w4a8_big(w4, gs, m, n, x8, xs, rows, y, ldy, st);
}
void q_bf16_gemv_any(const uint16_t *w, int m, int n, const uint16_t *x, int ldx, int rows, float *y, int ldy,
                     hipStream_t st) {
    if (n % 256 || ldx % 8) throw std::runtime_error("q_bf16_gemv_any: n % 256");
    if (m < 2048) {  // few features (DeltaNet b|a): more row groups for parallelism
        const dim3 grid(unsigned((rows + 1) / 2), unsigned((m + 7) / 8));
        bf16_gemv_any_kernel<2><<<grid, 256, 0, st>>>(w, m, n, x, ldx, rows, y, ldy);
    } else {
        const dim3 grid(unsigned((rows + 7) / 8), unsigned((m + 7) / 8));
        bf16_gemv_any_kernel<8><<<grid, 256, 0, st>>>(w, m, n, x, ldx, rows, y, ldy);
    }
    HIP_CHECK(hipGetLastError());
}
void q_quant_weight_bf16(const uint16_t *w, int m, int n, uint8_t *w8, float *ws, hipStream_t st) {
    if (n % 128) throw std::runtime_error("q_quant_weight_bf16: n % 128");
    quant_weight_kernel<<<dim3(unsigned(n / 128), unsigned((m + 127) / 128)), 256, 0, st>>>(w, m, n, w8, ws);
    HIP_CHECK(hipGetLastError());
}

}  // namespace behemoth

// ------------------------------------------------------------------ tensor-parallel all-reduce (2 ranks)
// Each rank pushes its row-parallel partial into a pinned host slot (zero-copy writes) and raises a
// host flag; the peer spins on the flag, then state = bf16(state + (p_rank0 + p_rank1)) (fixed order:
// both ranks compute identical bits). Exchange sequence numbers live in device memory, so the kernels
// can be captured in HIP graphs and need no host synchronisation. bf16 mode rounds BOTH partials to
// bf16 (the pushed one and the rank's own copy) to keep the ranks bit-identical.
namespace behemoth {
namespace {
__device__ __forceinline__ unsigned ld_flag(const unsigned *p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
// SYS: the block's writes went to host memory (push) and must be visible to the peer GPU before the
// flag; otherwise (pull / add: device-local writes) a device-scope fence suffices — a system fence
// here writes back the dirty L2 (5x slower add kernels)
template <bool SYS>
__device__ __forceinline__ void last_block(unsigned *ctr, unsigned *flag, unsigned flag_val, unsigned *seq,
                                           unsigned seq_val) {
    if (SYS) __threadfence_system();
    else __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned done = atomicAdd(ctr, 1u);
        if (done == gridDim.x - 1) {
            *ctr = 0;
            if (SYS) __threadfence_system();
            if (flag) __hip_atomic_store(flag, flag_val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (seq) *seq = seq_val;
        }
    }
}
// split precision (n32r: decode rows of a mixed pass): float4 i < n32_4 travels as fp32, the rest (prompt rows
// fed through the pass) as bf16; slot layout fp32 part then bf16 part
__device__ __forceinline__ long ar_n32_4(const int *n32r, int row4, int bf16, long n4) {
    return n32r ? min(n4, long(*n32r) * row4) : bf16 ? 0 : n4;
}
__global__ void ar_push_kernel(float *__restrict__ part, long n4, char *hbase, long slot_bytes, int bf16,
                               unsigned *hflag, const unsigned *seq, unsigned *ctr, int nslot, const int *n32r, int row4) {
    const unsigned s = *seq;
    const int slot = int(s % unsigned(nslot));
    char *dst = hbase + slot * slot_bytes;
    const long n32 = ar_n32_4(n32r, row4, bf16, n4);
    for (long i = long(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += long(gridDim.x) * blockDim.x) {
        float4 v = reinterpret_cast<float4 *>(part)[i];
        if (i >= n32) {
            const uint16_t a = f2bf(v.x), b = f2bf(v.y), c = f2bf(v.z), d = f2bf(v.w);
            reinterpret_cast<uint2 *>(dst + n32 * 16)[i - n32] = make_uint2(uint32_t(a) | (uint32_t(b) << 16), uint32_t(c) | (uint32_t(d) << 16));
            // (own copy is rounded by the pull/add kernel: no device writes here, so the system
            // fence below does not have to write back dirty L2 lines)
        } else {
            reinterpret_cast<float4 *>(dst)[i] = v;
        }
    }
    last_block<true>(ctr, hflag + slot * 16, s + 1, nullptr, 0);
}
__global__ void ar_pull_kernel(uint16_t *__restrict__ state, const float *__restrict__ own, const char *hbase,
                               long slot_bytes, int bf16, long n4, int rank, const unsigned *peer_flag,
                               unsigned *seq, unsigned *ctr, int nslot, int sysfence, const int *n32r, int row4) {
    const unsigned s = *seq;
    const int slot = int(s % unsigned(nslot));
    if (peer_flag && threadIdx.x == 0)
        while (ld_flag(peer_flag + slot * 16) < s + 1) __builtin_amdgcn_s_sleep(2);
    __syncthreads();
    const char *src = hbase + slot * slot_bytes;
    const long n32 = ar_n32_4(n32r, row4, bf16, n4);
    for (long i = long(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += long(gridDim.x) * blockDim.x) {
        float4 o = reinterpret_cast<const float4 *>(own)[i];
        float4 p;
        if (i >= n32) {
            o = make_float4(bf2f(f2bf(o.x)), bf2f(f2bf(o.y)), bf2f(f2bf(o.z)), bf2f(f2bf(o.w)));
            const uint2 u = *reinterpret_cast<const uint2 *>(src + n32 * 16 + (i - n32) * 8);
            p = make_float4(bf2f(uint16_t(u.x)), bf2f(uint16_t(u.x >> 16)), bf2f(uint16_t(u.y)), bf2f(uint16_t(u.y >> 16)));
        } else {
            p = *reinterpret_cast<const float4 *>(src + i * 16);
        }
        const float4 a = rank == 0 ? o : p, b = rank == 0 ? p : o;
        uint2 st = reinterpret_cast<uint2 *>(state)[i];
        const float r0 = bf2f(uint16_t(st.x)) + (a.x + b.x), r1 = bf2f(uint16_t(st.x >> 16)) + (a.y + b.y);
        const float r2 = bf2f(uint16_t(st.y)) + (a.z + b.z), r3 = bf2f(uint16_t(st.y >> 16)) + (a.w + b.w);
        st.x = uint32_t(f2bf(r0)) | (uint32_t(f2bf(r1)) << 16);
        st.y = uint32_t(f2bf(r2)) | (uint32_t(f2bf(r3)) << 16);
        reinterpret_cast<uint2 *>(state)[i] = st;
    }
    if (sysfence) last_block<true>(ctr, nullptr, 0, seq, s + 1);
    else last_block<false>(ctr, nullptr, 0, seq, s + 1);
}
// pipelined prefill exchange: piece [off4, off4 + n4) (float4 units) of the partial -> bf16 into the round's
// host slot, then the piece flag (slot word 4 + piece) := round + 1; the peer DMAs the piece meanwhile
__global__ void ar_push_piece_kernel(const float *__restrict__ part, long off4, long n4, char *hbase, long slot_bytes,
                                     unsigned *hflag, const unsigned *seq, unsigned *ctr, int nslot, int piece) {
    const unsigned s = *seq;
    const int slot = int(s % unsigned(nslot));
    uint2 *dst = reinterpret_cast<uint2 *>(hbase + slot * slot_bytes) + off4;
    const float4 *src = reinterpret_cast<const float4 *>(part) + off4;
    for (long i = long(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += long(gridDim.x) * blockDim.x) {
        const float4 v = src[i];
        const uint16_t a = f2bf(v.x), b = f2bf(v.y), c = f2bf(v.z), d = f2bf(v.w);
        dst[i] = make_uint2(uint32_t(a) | (uint32_t(b) << 16), uint32_t(c) | (uint32_t(d) << 16));
    }
    last_block<true>(ctr, hflag + slot * 16 + 4 + piece, s + 1, nullptr, 0);
}
// bf16 round of the partial: dst bf16 copy for the DMA push, part rounded in place
__global__ void ar_round_kernel(float *part, uint2 *dst, long n4) {
    for (long i = long(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += long(gridDim.x) * blockDim.x) {
        const float4 v = reinterpret_cast<float4 *>(part)[i];
        const uint16_t a = f2bf(v.x), b = f2bf(v.y), c = f2bf(v.z), d = f2bf(v.w);
        dst[i] = make_uint2(uint32_t(a) | (uint32_t(b) << 16), uint32_t(c) | (uint32_t(d) << 16));
        reinterpret_cast<float4 *>(part)[i] = make_float4(bf2f(a), bf2f(b), bf2f(c), bf2f(d));
    }
}
// Qwen4: bf16 partial -> the round's host slot, flag; then the peer's slot -> device buffer (no add: the hyper-connection
// write adds own + peer). Same slot / flag / counter protocol as push / pull above.
__global__ void ar_push_b16_kernel(const uint4 *__restrict__ part, long n8, char *hbase, long slot_bytes, unsigned *hflag,
                                   const unsigned *seq, unsigned *ctr, int nslot) {
    const unsigned s = *seq;
    const int slot = int(s % unsigned(nslot));
    uint4 *dst = reinterpret_cast<uint4 *>(hbase + slot * slot_bytes);
    for (long i = long(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += long(gridDim.x) * blockDim.x) dst[i] = part[i];
    last_block<true>(ctr, hflag + slot * 16, s + 1, nullptr, 0);
}
__global__ void ar_pull_copy_kernel(uint4 *__restrict__ dst, const char *hbase, long slot_bytes, long n8, const unsigned *peer_flag,
                                    unsigned *seq, unsigned *ctr, int nslot) {
    const unsigned s = *seq;
    const int slot = int(s % unsigned(nslot));
    if (threadIdx.x == 0)
        while (ld_flag(peer_flag + slot * 16) < s + 1) __builtin_amdgcn_s_sleep(2);
    __syncthreads();
    const uint4 *src = reinterpret_cast<const uint4 *>(hbase + slot * slot_bytes);
    for (long i = long(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += long(gridDim.x) * blockDim.x) dst[i] = src[i];
    last_block<false>(ctr, nullptr, 0, seq, s + 1);
}
__global__ void ar_flag_kernel(unsigned *hflag, const unsigned *seq, int nslot) {
    const unsigned s = *seq;
    __threadfence_system();
    __hip_atomic_store(hflag + int(s % unsigned(nslot)) * 16, s + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void ar_wait_kernel(const unsigned *peer_flag, const unsigned *seq, int nslot) {
    const unsigned s = *seq;
    while (ld_flag(peer_flag + int(s % unsigned(nslot)) * 16) < s + 1) __builtin_amdgcn_s_sleep(2);
}
__global__ void ar_seq_add_kernel(unsigned *seq, unsigned k) { *seq += k; }
__global__ void f32_to_bf16_kernel(const float *__restrict__ x, uint2 *__restrict__ y, long n4) {
    for (long i = long(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += long(gridDim.x) * blockDim.x) {
        const float4 v = reinterpret_cast<const float4 *>(x)[i];
        y[i] = make_uint2(uint32_t(f2bf(v.x)) | (uint32_t(f2bf(v.y)) << 16), uint32_t(f2bf(v.z)) | (uint32_t(f2bf(v.w)) << 16));
    }
}
// state = bf16(state + (a + b)) with a / b = the rank 0 / rank 1 partial (both already bf16-rounded); same arithmetic as
// ar_pull_kernel's bf16 mode, 8 elements per thread
__global__ void ar_add_bb_kernel(uint16_t *__restrict__ state, const uint16_t *__restrict__ own, const uint16_t *__restrict__ peer,
                                 long n8, int rank) {
    for (long i = long(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += long(gridDim.x) * blockDim.x) {
        const uint4 o = reinterpret_cast<const uint4 *>(own)[i], p = reinterpret_cast<const uint4 *>(peer)[i];
        uint4 st = reinterpret_cast<uint4 *>(state)[i];
        const uint32_t ow[4] = {o.x, o.y, o.z, o.w}, pw[4] = {p.x, p.y, p.z, p.w};
        uint32_t sw[4] = {st.x, st.y, st.z, st.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o0 = bf2f(uint16_t(ow[j])), o1 = bf2f(uint16_t(ow[j] >> 16));
            const float p0 = bf2f(uint16_t(pw[j])), p1 = bf2f(uint16_t(pw[j] >> 16));
            const float r0 = bf2f(uint16_t(sw[j])) + (rank == 0 ? o0 + p0 : p0 + o0);
            const float r1 = bf2f(uint16_t(sw[j] >> 16)) + (rank == 0 ? o1 + p1 : p1 + o1);
            sw[j] = uint32_t(f2bf(r0)) | (uint32_t(f2bf(r1)) << 16);
        }
        reinterpret_cast<uint4 *>(state)[i] = make_uint4(sw[0], sw[1], sw[2], sw[3]);
    }
}
// explicit round number (several rounds in flight: the device counter is not read)
__global__ void ar_flag_s_kernel(unsigned *hflag, unsigned s, int nslot) {
    __threadfence_system();
    __hip_atomic_store(hflag + int(s % unsigned(nslot)) * 16, s + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void ar_wait_s_kernel(const unsigned *peer_flag, unsigned s, int nslot) {
    while (ld_flag(peer_flag + int(s % unsigned(nslot)) * 16) < s + 1) __builtin_amdgcn_s_sleep(2);
}
}  // namespace

void q_ar_round_bf16(float *part, void *dst, long n, hipStream_t st) {
    const long n4 = n / 4;
    ar_round_kernel<<<unsigned(std::min<long>(1024, (n4 + 255) / 256)), 256, 0, st>>>(part, static_cast<uint2 *>(dst), n4);
    HIP_CHECK(hipGetLastError());
}
void q_ar_flag(unsigned *hflag, const unsigned *seq, int nslot, hipStream_t st) {
    ar_flag_kernel<<<1, 1, 0, st>>>(hflag, seq, nslot);
    HIP_CHECK(hipGetLastError());
}
void q_ar_wait(const unsigned *peer_flag, const unsigned *seq, int nslot, hipStream_t st) {
    ar_wait_kernel<<<1, 1, 0, st>>>(peer_flag, seq, nslot);
    HIP_CHECK(hipGetLastError());
}
void q_ar_seq_add(unsigned *seq, unsigned k, hipStream_t st) {
    ar_seq_add_kernel<<<1, 1, 0, st>>>(seq, k);
    HIP_CHECK(hipGetLastError());
}
void q_ar_add_norm_quant(uint16_t *state, const uint16_t *own, const uint16_t *peer, int rank, int rows, int n, const uint16_t *w,
                         float eps, uint16_t *h, uint8_t *q, float *s, hipStream_t st) {
    if (n % 128 || n > 64 * 128) throw std::runtime_error("q_ar_add_norm_quant: n % 128, n <= 8192");
    ar_add_norm_quant_kernel<<<unsigned(rows), 1024, 0, st>>>(state, own, peer, rank, n, w, eps, h, q, s);
    HIP_CHECK(hipGetLastError());
}
void q_f32_to_bf16(const float *x, uint16_t *y, long n, hipStream_t st) {
    const long n4 = n / 4;
    f32_to_bf16_kernel<<<unsigned(std::min<long>(1024, (n4 + 255) / 256)), 256, 0, st>>>(x, reinterpret_cast<uint2 *>(y), n4);
    HIP_CHECK(hipGetLastError());
}
void q_ar_add_bf16(uint16_t *state, const uint16_t *own, const uint16_t *peer, long n, int rank, hipStream_t st) {
    const long n8 = n / 8;
    ar_add_bb_kernel<<<unsigned(std::min<long>(2048, (n8 + 255) / 256)), 256, 0, st>>>(state, own, peer, n8, rank);
    HIP_CHECK(hipGetLastError());
}
void q_ar_flag_s(unsigned *hflag, unsigned s, int nslot, hipStream_t st) {
    ar_flag_s_kernel<<<1, 1, 0, st>>>(hflag, s, nslot);
    HIP_CHECK(hipGetLastError());
}
void q_ar_wait_s(const unsigned *peer_flag, unsigned s, int nslot, hipStream_t st) {
    ar_wait_s_kernel<<<1, 1, 0, st>>>(peer_flag, s, nslot);
    HIP_CHECK(hipGetLastError());
}
void q_ar_add_local(uint16_t *state, const float *own, const void *peer_dev, bool bf16, long n, int rank, unsigned *seq,
                    unsigned *ctr, hipStream_t st) {
    const long n4 = n / 4;
    const unsigned blocks = unsigned(std::min<long>(1024, (n4 + 255) / 256));
    ar_pull_kernel<<<blocks, 256, 0, st>>>(state, own, static_cast<const char *>(peer_dev), 0, bf16 ? 1 : 0, n4, rank,
                                           nullptr, seq, ctr, 1, 0, nullptr, 0);
    HIP_CHECK(hipGetLastError());
}

void q_ar_push_piece(const float *part, long off, long n, void *hbase, long slot_bytes, unsigned *hflag,
                     const unsigned *seq, unsigned *ctr, int nslot, int piece, hipStream_t st) {
    if (off % 4 || n % 4 || piece < 0 || piece > 11) throw std::invalid_argument("q_ar_push_piece: bad piece");
    const long n4 = n / 4;
    const unsigned blocks = unsigned(std::max<long>(1, std::min<long>(64, (n4 + 255) / 256)));
    ar_push_piece_kernel<<<blocks, 256, 0, st>>>(part, off / 4, n4, static_cast<char *>(hbase), slot_bytes, hflag, seq, ctr,
                                                 nslot, piece);
    HIP_CHECK(hipGetLastError());
}
void q_ar_push(float *part, long n, void *hbase, long slot_bytes, bool bf16, unsigned *hflag, const unsigned *seq,
               unsigned *ctr, int nslot, hipStream_t st, const int *n32_rows, int row) {
    const long n4 = n / 4;
    // 64 blocks: grid-stride (256 blocks hit a ~20 us floor on zero-copy writes on this box)
    const unsigned blocks = unsigned(std::min<long>(64, (n4 + 255) / 256));
    ar_push_kernel<<<blocks, 256, 0, st>>>(part, n4, static_cast<char *>(hbase), slot_bytes, bf16 ? 1 : 0, hflag, seq,
                                           ctr, nslot, n32_rows, row / 4);
    HIP_CHECK(hipGetLastError());
}
void q_ar_push_b16(const uint16_t *part, long n, void *hbase, long slot_bytes, unsigned *hflag, const unsigned *seq, unsigned *ctr,
                   int nslot, hipStream_t st) {
    const long n8 = n / 8;
    const unsigned blocks = unsigned(std::max<long>(1, std::min<long>(64, (n8 + 255) / 256)));
    ar_push_b16_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<const uint4 *>(part), n8, static_cast<char *>(hbase), slot_bytes, hflag,
                                               seq, ctr, nslot);
    HIP_CHECK(hipGetLastError());
}
void q_ar_pull_copy(uint16_t *dst, const void *peer_hbase, long slot_bytes, long n, const unsigned *peer_flag, unsigned *seq,
                    unsigned *ctr, int nslot, hipStream_t st) {
    const long n8 = n / 8;
    const unsigned blocks = unsigned(std::max<long>(1, std::min<long>(64, (n8 + 255) / 256)));
    ar_pull_copy_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<uint4 *>(dst), static_cast<const char *>(peer_hbase), slot_bytes, n8,
                                                peer_flag, seq, ctr, nslot);
    HIP_CHECK(hipGetLastError());
}
void q_ar_pull_add(uint16_t *state, const float *own, const void *peer_hbase, long slot_bytes, bool bf16, long n,
                   int rank, const unsigned *peer_flag, unsigned *seq, unsigned *ctr, int nslot, hipStream_t st,
                   const int *n32_rows, int row) {
    const long n4 = n / 4;
    const unsigned blocks = unsigned(std::min<long>(1024, (n4 + 255) / 256));
    static const bool spin_all = std::getenv("QWEN_AR_SPIN_ALL") != nullptr;
    if (!spin_all) ar_wait_kernel<<<1, 1, 0, st>>>(peer_flag, seq, nslot);  // one spinner, not one per block
    ar_pull_kernel<<<blocks, 256, 0, st>>>(state, own, static_cast<const char *>(peer_hbase), slot_bytes, bf16 ? 1 : 0,
                                           n4, rank, spin_all ? peer_flag : nullptr, seq, ctr, nslot,
                                           std::getenv("QWEN_AR_SYSFENCE") ? 1 : 0, n32_rows, row / 4);
    HIP_CHECK(hipGetLastError());
}
}  // namespace behemoth

// ------------------------------------------------------------------ Gated DeltaNet, whole chunk (v2)
// conv (silu'd causal conv of q|k|v, f32 [T][conv_dim]) -> prep: l2-normalise q (x 1/sqrt(kd)) and k
// in place, beta / decay into the qkvz row's b / a columns -> seq: one block per v-head, thread d owns
// state column S[:, d] in registers, q/k of 16 tokens staged in LDS, no per-token block reductions
// (raw o written over the conv v section) -> norm: gated rmsnorm of o -> bf16 out.
namespace behemoth {
namespace {
__device__ __forceinline__ float silu_d(float x) { return x / (1.0f + __expf(-x)); }
// DeltaNet output gate: silu (Qwen3.5 / 3.8) or sigmoid (Qwen4 output_gate_type)
__device__ __forceinline__ float gate_d(float z, int sig) { return sig ? 1.0f / (1.0f + __expf(-z)) : silu_d(z); }
__device__ __forceinline__ float softplus_d(float x) { return x > 20.0f ? x : __logf(1.0f + __expf(x)); }
__global__ void dconv_kernel(const float *qkvz, long W, const uint16_t *conv_w, const float *ring, int T, int pos0,
                             int conv_dim, int K, float *conv) {
    const long i = long(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= long(T) * conv_dim) return;
    const int t = int(i / conv_dim), c = int(i % conv_dim);
    const int tp = pos0 + t;
    float a = 0.f;
    for (int k = 0; k < K; ++k) {
        const int p = tp - K + 1 + k;
        float x = 0.f;
        if (p >= pos0) x = qkvz[long(p - pos0) * W + c];
        else if (p >= 0) x = ring[long(c) * K + (p % K)];
        a += x * bf2f(conv_w[long(c) * K + k]);
    }
    conv[i] = silu_d(a);
}
// conv with a sliding window: thread = channel, TT consecutive tokens (each qkvz element is loaded once); same arithmetic as dconv_kernel
// (K == 4)
template <int TT>
__global__ __launch_bounds__(256) void dconv4_kernel(const float *qkvz, long W, const uint16_t *conv_w, const float *ring, int T, int pos0,
                                                      int conv_dim, float *conv) {
    constexpr int K = 4;
    const int c = int(blockIdx.x) * 256 + threadIdx.x;
    if (c >= conv_dim) return;
    const int t0 = int(blockIdx.y) * TT;
    float wk[K], win[K];
#pragma unroll
    for (int k = 0; k < K; ++k) wk[k] = bf2f(conv_w[long(c) * K + k]);
#pragma unroll
    for (int k = 0; k < K - 1; ++k) {  // positions pos0 + t0 - (K - 1) + k
        const int p = pos0 + t0 - (K - 1) + k;
        win[k] = p >= pos0 ? qkvz[long(p - pos0) * W + c] : (p >= 0 ? ring[long(c) * K + (p % K)] : 0.f);
    }
#pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        const int t = t0 + tt;
        if (t >= T) break;
        win[K - 1] = qkvz[long(t) * W + c];
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < K; ++k) a += win[k] * wk[k];
        conv[long(t) * conv_dim + c] = silu_d(a);
#pragma unroll
        for (int k = 0; k < K - 1; ++k) win[k] = win[k + 1];
    }
}
__global__ void dring_kernel(const float *qkvz, long W, float *ring, int T, int pos0, int conv_dim, int K) {
    const int c = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    for (int p = max(pos0, pos0 + T - K); p < pos0 + T; ++p) ring[long(c) * K + (p % K)] = qkvz[long(p - pos0) * W + c];
}
// grid T, block 32 * nk (wave per k head; lane = 4 dims)
template <bool LOGG>
__global__ void dprep_kernel(float *conv, float *qkvz, long W, int conv_dim, int value_dim, int nk, int nv,
                             const float *a_dt) {
    const int t = blockIdx.x, kh = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int key_dim = nk * 128;
    float *cr = conv + long(t) * conv_dim;
    float q[4], k[4], qs = 0, ks = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = cr[kh * 128 + lane * 4 + i];
        k[i] = cr[key_dim + kh * 128 + lane * 4 + i];
        qs += q[i] * q[i];
        ks += k[i] * k[i];
    }
    for (int off = 16; off > 0; off >>= 1) {
        qs += __shfl_xor(qs, off, 32);
        ks += __shfl_xor(ks, off, 32);
    }
    const float iq = rsqrtf(qs + 1e-6f) * rsqrtf(128.f), ik = rsqrtf(ks + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        cr[kh * 128 + lane * 4 + i] = q[i] * iq;
        cr[key_dim + kh * 128 + lane * 4 + i] = k[i] * ik;
    }
    for (int hv = threadIdx.x; hv < nv; hv += blockDim.x) {
        float *row = qkvz + long(t) * W;
        const float beta = 1.0f / (1.0f + __expf(-row[conv_dim + value_dim + hv]));
        const float lg = -__expf(a_dt[hv]) * softplus_d(row[conv_dim + value_dim + nv + hv] + a_dt[nv + hv]);
        row[conv_dim + value_dim + hv] = beta;
        row[conv_dim + value_dim + nv + hv] = LOGG ? lg : __expf(lg);  // chunked scan: log decay
    }
}
constexpr int DT = 16;
// grid (nv, 4 column groups), block 64: thread (col = 32 * group + tid / 2, half = tid & 1) owns
// S[64 * half .. +64][col]; the two halves of a dot product meet through one lane shuffle.
template <bool BF>
__global__ __launch_bounds__(64) void dseq_kernel(float *__restrict__ conv, const float *__restrict__ qkvz, long W,
                                                  float *__restrict__ S, int T, int conv_dim, int value_dim, int nk,
                                                  int nv) {
    const int hv = blockIdx.x, col = int(blockIdx.y) * 32 + (threadIdx.x >> 1), half = threadIdx.x & 1;
    const int kh = hv / (nv / nk), key_dim = nk * 128;
    float s[64];
    const long sbase = long(hv) * 128 * 128 + long(half) * 64 * 128 + col;
    float *Sh = S + sbase;
    uint16_t *Sb = reinterpret_cast<uint16_t *>(S) + sbase;  // bf16 state (QWEN_DSTATE_BF16)
#pragma unroll
    for (int i = 0; i < 64; ++i) s[i] = BF ? bf2f(Sb[long(i) * 128]) : Sh[long(i) * 128];
    __shared__ float4 sq[DT][32], sk[DT][32];
    __shared__ float sb[DT], sd[DT];
    for (int t0 = 0; t0 < T; t0 += DT) {
        const int nt = min(DT, T - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < nt * 64; i += 64) {
            const int tt = i >> 6, part = i & 63;
            const float *cr = conv + long(t0 + tt) * conv_dim;
            if (part < 32) sq[tt][part] = *reinterpret_cast<const float4 *>(cr + kh * 128 + part * 4);
            else sk[tt][part - 32] = *reinterpret_cast<const float4 *>(cr + key_dim + kh * 128 + (part - 32) * 4);
        }
        if (threadIdx.x < nt) {
            const float *row = qkvz + long(t0 + threadIdx.x) * W;
            sb[threadIdx.x] = row[conv_dim + value_dim + hv];
            sd[threadIdx.x] = row[conv_dim + value_dim + nv + hv];
        }
        __syncthreads();
        for (int tt = 0; tt < nt; ++tt) {
            float *vp = conv + long(t0 + tt) * conv_dim + 2 * key_dim + hv * 128 + col;
            const float vv = *vp, decay = sd[tt], beta = sb[tt];
            float m0 = 0, m1 = 0, m2 = 0, m3 = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 k4 = sk[tt][half * 16 + i];
                s[4 * i] *= decay;
                s[4 * i + 1] *= decay;
                s[4 * i + 2] *= decay;
                s[4 * i + 3] *= decay;
                m0 = fmaf(s[4 * i], k4.x, m0);
                m1 = fmaf(s[4 * i + 1], k4.y, m1);
                m2 = fmaf(s[4 * i + 2], k4.z, m2);
                m3 = fmaf(s[4 * i + 3], k4.w, m3);
            }
            float mem = (m0 + m1) + (m2 + m3);
            const float mo = __shfl_xor(mem, 1, 32);
            mem = half ? mo + mem : mem + mo;  // same order in both lanes
            const float delta = (vv - mem) * beta;
            float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 k4 = sk[tt][half * 16 + i], q4 = sq[tt][half * 16 + i];
                s[4 * i] = fmaf(k4.x, delta, s[4 * i]);
                s[4 * i + 1] = fmaf(k4.y, delta, s[4 * i + 1]);
                s[4 * i + 2] = fmaf(k4.z, delta, s[4 * i + 2]);
                s[4 * i + 3] = fmaf(k4.w, delta, s[4 * i + 3]);
                o0 = fmaf(s[4 * i], q4.x, o0);
                o1 = fmaf(s[4 * i + 1], q4.y, o1);
                o2 = fmaf(s[4 * i + 2], q4.z, o2);
                o3 = fmaf(s[4 * i + 3], q4.w, o3);
            }
            float o = (o0 + o1) + (o2 + o3);
            const float oo = __shfl_xor(o, 1, 32);
            if (!half) *vp = o + oo;
        }
    }
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        if (BF) Sb[long(i) * 128] = f2bf(s[i]);
        else Sh[long(i) * 128] = s[i];
    }
}
// dseq with NQ threads per state column (rows 128 / NQ each): more waves than the 2-thread kernel (which leaves most SIMDs
// idle: 192 waves), shorter dependency chains per token. Block 64 threads = 64 / NQ columns; grid (nv, 2 * NQ). The dot
// products meet through xor shuffles (commutative adds: every lane of a column gets the same bits). fp32 state.
// xor-exchange within a lane group without the LDS crossbar (__shfl_xor = ds_bpermute): DPP quad permutes (VALU, a few cycles)
template <int OFF>
__device__ __forceinline__ float xchg(float x) {
    if constexpr (OFF == 1) return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xB1, 0xF, 0xF, false));
    else if constexpr (OFF == 2) return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4E, 0xF, 0xF, false));
    else return __shfl_xor(x, OFF, 32);
}
template <int NQ, int DTT>
__global__ __launch_bounds__(64) void dseqq_kernel(float *__restrict__ conv, const float *__restrict__ qkvz, long W,
                                                   float *__restrict__ S, int T, int conv_dim, int value_dim, int nk,
                                                   int nv) {
    constexpr int RPT = 128 / NQ, G = RPT / 4, CPB = 64 / NQ;
    const int hv = blockIdx.x, col = int(blockIdx.y) * CPB + (threadIdx.x / NQ), qid = threadIdx.x % NQ;
    const int kh = hv / (nv / nk), key_dim = nk * 128;
    float s[RPT];
    float *Sh = S + long(hv) * 128 * 128 + long(qid) * RPT * 128 + col;
#pragma unroll
    for (int i = 0; i < RPT; ++i) s[i] = Sh[long(i) * 128];
    __shared__ float4 sq[DTT][32], sk[DTT][32];
    __shared__ float sb[DTT], sd[DTT];
    for (int t0 = 0; t0 < T; t0 += DTT) {
        const int nt = min(DTT, T - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < nt * 64; i += 64) {
            const int tt = i >> 6, part = i & 63;
            const float *cr = conv + long(t0 + tt) * conv_dim;
            if (part < 32) sq[tt][part] = *reinterpret_cast<const float4 *>(cr + kh * 128 + part * 4);
            else sk[tt][part - 32] = *reinterpret_cast<const float4 *>(cr + key_dim + kh * 128 + (part - 32) * 4);
        }
        if (threadIdx.x < nt) {
            const float *row = qkvz + long(t0 + threadIdx.x) * W;
            sb[threadIdx.x] = row[conv_dim + value_dim + hv];
            sd[threadIdx.x] = row[conv_dim + value_dim + nv + hv];
        }
        __syncthreads();
        for (int tt = 0; tt < nt; ++tt) {
            float *vp = conv + long(t0 + tt) * conv_dim + 2 * key_dim + hv * 128 + col;
            const float vv = *vp, decay = sd[tt], beta = sb[tt];
            float m0 = 0, m1 = 0, m2 = 0, m3 = 0;
#pragma unroll
            for (int i = 0; i < G; ++i) {
                const float4 k4 = sk[tt][qid * G + i];
                s[4 * i] *= decay;
                s[4 * i + 1] *= decay;
                s[4 * i + 2] *= decay;
                s[4 * i + 3] *= decay;
                m0 = fmaf(s[4 * i], k4.x, m0);
                m1 = fmaf(s[4 * i + 1], k4.y, m1);
                m2 = fmaf(s[4 * i + 2], k4.z, m2);
                m3 = fmaf(s[4 * i + 3], k4.w, m3);
            }
            float mem = (m0 + m1) + (m2 + m3);
            if constexpr (NQ >= 2) mem += xchg<1>(mem);
            if constexpr (NQ >= 4) mem += xchg<2>(mem);
            if constexpr (NQ >= 8) mem += xchg<4>(mem);
            const float delta = (vv - mem) * beta;
            float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
#pragma unroll
            for (int i = 0; i < G; ++i) {
                const float4 k4 = sk[tt][qid * G + i], q4 = sq[tt][qid * G + i];
                s[4 * i] = fmaf(k4.x, delta, s[4 * i]);
                s[4 * i + 1] = fmaf(k4.y, delta, s[4 * i + 1]);
                s[4 * i + 2] = fmaf(k4.z, delta, s[4 * i + 2]);
                s[4 * i + 3] = fmaf(k4.w, delta, s[4 * i + 3]);
                o0 = fmaf(s[4 * i], q4.x, o0);
                o1 = fmaf(s[4 * i + 1], q4.y, o1);
                o2 = fmaf(s[4 * i + 2], q4.z, o2);
                o3 = fmaf(s[4 * i + 3], q4.w, o3);
            }
            float o = (o0 + o1) + (o2 + o3);
            if constexpr (NQ >= 2) o += xchg<1>(o);
            if constexpr (NQ >= 4) o += xchg<2>(o);
            if constexpr (NQ >= 8) o += xchg<4>(o);
            if (qid == 0) *vp = o;
        }
    }
#pragma unroll
    for (int i = 0; i < RPT; ++i) Sh[long(i) * 128] = s[i];
}

// ---- chunked-parallel gated delta rule (WY form, chunks of 64 ABSOLUTE positions). With gc = cumulative log decay
// inside a chunk, beta, q, k (normalised) and the chunk-start state S0 (S[key][value]):
//   (I + Om) delta = beta v - diag(beta e^gc) k S0,  Om_jl = beta_j e^(gc_j - gc_l) k_j.k_l (l < j)   =>  delta = U - W S0
//   o = diag(e^gc) q S0 + Gam delta,  Gam_ij = e^(gc_i - gc_j) q_i.k_j (j <= i)
//   S_end = e^gc_63 S0 + K'^T delta,  K'_j = e^(gc_63 - gc_j) k_j
// Kernel A (parallel over chunks x heads): Om / Gam on f16 WMMA (fp32 accumulate), W / U by fp32 forward substitution,
// operands for B in f16 (W, Q' = e^gc q, K'^T, Gam) / fp32 (U^T). Kernel B (sequential over the chunks of a head, value
// columns split over blocks, fp32 state in registers, f16 WMMA operands): delta, o, S. Rows outside [pos0, pos0 + T) of the
// first / last chunk are padding (beta = 0, g = 0, zero q / k / v): a row's result depends only on the rows before it in its
// absolute chunk (and the chunk-start state).
constexpr int CK = 64;
typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v8f wmma_h(uint4 a, uint4 b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(f16x8, a), __builtin_bit_cast(f16x8, b), c);
}
__device__ __forceinline__ uint4 h8(float4 a, float4 b) {
    f16x8 r = {(_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w, (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
    return __builtin_bit_cast(uint4, r);
}
__device__ __forceinline__ uint4 h8f(const float *x) {  // 8 floats -> 8 halves
    return h8(*reinterpret_cast<const float4 *>(x), *reinterpret_cast<const float4 *>(x + 4));
}
__global__ __launch_bounds__(256) void dchA_kernel(const float *__restrict__ conv, const float *__restrict__ qkvz, long W, int T,
                                                   int pos0, int conv_dim, int value_dim, int nk, int nv,
                                                   _Float16 *__restrict__ w16, float *__restrict__ ut, _Float16 *__restrict__ q16,
                                                   _Float16 *__restrict__ gam, _Float16 *__restrict__ kt16, float *__restrict__ gcs) {
    __shared__ __align__(16) float omt[CK][68];
    __shared__ float sbeta[CK], sg[CK], sgc[CK];
    const int ci = blockIdx.x, hv = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, c = lane & 15, h = lane >> 4;
    const int c0 = (pos0 / CK) * CK + ci * CK;
    const int lo = max(c0, pos0) - pos0, hi = min(c0 + CK, pos0 + T) - pos0;
    const int off = max(c0, pos0) - c0, nvld = hi - lo;  // chunk-local rows off .. off + nvld - 1 are real
    const int kh = hv / (nv / nk), key_dim = nk * 128;
    const size_t ch = size_t(ci) * nv + hv;
    auto rowptr = [&](int r) { return conv + long(lo + r - off) * conv_dim; };
    auto valid = [&](int r) { return r >= off && r < off + nvld; };
    if (tid < CK) {
        const bool v = valid(tid);
        const float *row = qkvz + long(lo + tid - off) * W;
        sbeta[tid] = v ? row[conv_dim + value_dim + hv] : 0.f;
        sg[tid] = v ? row[conv_dim + value_dim + nv + hv] : 0.f;
    }
    __syncthreads();
    if (tid < CK) {
        float a = 0.f;
        for (int i = 0; i <= tid; ++i) a += sg[i];
        sgc[tid] = a;
        gcs[ch * CK + tid] = a;
    }
    __syncthreads();
    for (int i = tid; i < CK * 16; i += 256) *reinterpret_cast<float4 *>(&omt[i >> 4][(i & 15) * 4]) = make_float4(0, 0, 0, 0);
    __syncthreads();
    // Om (k.k) and Gam (q.k): 10 lower-triangular 16x16 tiles each, 20 jobs over 8 waves (Om upper tiles stay zero)
    for (int job = wave; job < 20; job += 8) {
        const bool isG = job >= 10;
        const int tix = job % 10;
        int it = 0;
        while ((it + 1) * (it + 2) / 2 <= tix) ++it;
        const int lt = tix - it * (it + 1) / 2;
        const int ra = 16 * it + c, rb = 16 * lt + c;
        const float *pa = rowptr(ra) + (isG ? 0 : key_dim) + kh * 128 + 8 * h;
        const float *pb = rowptr(rb) + key_dim + kh * 128 + 8 * h;
        const bool va = valid(ra), vb = valid(rb);
        v8f acc = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint4 a = va ? h8f(pa + 16 * ks) : make_uint4(0, 0, 0, 0);
            const uint4 b = vb ? h8f(pb + 16 * ks) : make_uint4(0, 0, 0, 0);
            acc = wmma_h(a, b, acc);
        }
        const int l = rb;  // column index of this lane
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 16 * it + 8 * h + i;
            const float e = __expf(sgc[r] - sgc[l]);
            if (!isG) omt[r][l] = (l < r) ? sbeta[r] * e * acc[i] : 0.f;
            else gam[ch * (CK * CK) + r * CK + l] = (_Float16)((l <= r) ? e * acc[i] : 0.f);
        }
    }
    // Q' = e^gc q (f16 [j][d])
    for (int i = tid; i < CK * 16; i += 256) {
        const int r = i >> 4, q = i & 15;
        uint4 o = make_uint4(0, 0, 0, 0);
        if (valid(r)) {
            const float e = __expf(sgc[r]);
            float4 x0 = *reinterpret_cast<const float4 *>(rowptr(r) + kh * 128 + q * 8);
            float4 x1 = *reinterpret_cast<const float4 *>(rowptr(r) + kh * 128 + q * 8 + 4);
            x0.x *= e, x0.y *= e, x0.z *= e, x0.w *= e, x1.x *= e, x1.y *= e, x1.z *= e, x1.w *= e;
            o = h8(x0, x1);
        }
        *reinterpret_cast<uint4 *>(q16 + ch * (CK * 128) + r * 128 + q * 8) = o;
    }
    {   // K'^T (f16 [d][j]): thread (d = tid & 127, 32 consecutive j)
        const int d = tid & 127, j0 = (tid >> 7) * 32;
        const float gl = sgc[CK - 1];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            f16x8 o;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int j = j0 + g * 8 + k;
                o[k] = (_Float16)(valid(j) ? __expf(gl - sgc[j]) * rowptr(j)[key_dim + kh * 128 + d] : 0.f);
            }
            *reinterpret_cast<uint4 *>(kt16 + ch * (128 * CK) + d * CK + j0 + g * 8) = __builtin_bit_cast(uint4, o);
        }
    }
    __syncthreads();
    {   // (I + Om) Y = X for 256 columns (128 W: beta e^gc k, 128 U: beta v), right-looking, lane = row (j = lane, lane + 32):
        // y_l = x_l (readlane), x_j -= Om_jl y_l for all rows at once (Om_jl = 0 for l >= j); 4 columns per step
        float olo[32], ohi[CK];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float4 o = *reinterpret_cast<const float4 *>(&omt[lane][g * 4]);
            olo[4 * g] = o.x, olo[4 * g + 1] = o.y, olo[4 * g + 2] = o.z, olo[4 * g + 3] = o.w;
        }
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            const float4 o = *reinterpret_cast<const float4 *>(&omt[lane + 32][g * 4]);
            ohi[4 * g] = o.x, ohi[4 * g + 1] = o.y, ohi[4 * g + 2] = o.z, ohi[4 * g + 3] = o.w;
        }
        const float flo = sbeta[lane] * __expf(sgc[lane]), fhi = sbeta[lane + 32] * __expf(sgc[lane + 32]);
        const bool vlo = valid(lane), vhi = valid(lane + 32);
        float4 pxl[8], pxh[8];  // all 8 column groups of this wave loaded up front (the loads overlap instead of one latency per group)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int g = wave + 8 * i;
            const float *pl = conv + long(lo + lane - off) * conv_dim + (g < 32 ? key_dim + kh * 128 : 2 * key_dim + hv * 128) + (g & 31) * 4;
            pxl[i] = vlo ? *reinterpret_cast<const float4 *>(pl) : make_float4(0, 0, 0, 0);
            pxh[i] = vhi ? *reinterpret_cast<const float4 *>(pl + long(32) * conv_dim) : make_float4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {  // column group of 4: g < 32 W (k head columns 4 g ..), else U
            const int g = wave + 8 * i;
            const bool isW = g < 32;
            const int c4 = (g & 31) * 4;
            const float4 xl = pxl[i], xh = pxh[i];
            const float sl = isW ? flo : sbeta[lane], sh = isW ? fhi : sbeta[lane + 32];
            float x0[4] = {xl.x * sl, xl.y * sl, xl.z * sl, xl.w * sl}, x1[4] = {xh.x * sh, xh.y * sh, xh.z * sh, xh.w * sh};
#pragma unroll
            for (int l = 0; l < 32; ++l)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float y = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x0[k]), l));
                    x0[k] = fmaf(-olo[l], y, x0[k]);
                    x1[k] = fmaf(-ohi[l], y, x1[k]);
                }
#pragma unroll
            for (int l = 32; l < CK; ++l)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float y = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x1[k]), l - 32));
                    x1[k] = fmaf(-ohi[l], y, x1[k]);
                }
            if (isW) {
                _Float16 *o0 = w16 + ch * (CK * 128) + lane * 128 + c4, *o1 = o0 + 32 * 128;
#pragma unroll
                for (int k = 0; k < 4; ++k) o0[k] = (_Float16)x0[k], o1[k] = (_Float16)x1[k];
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float *o = ut + ch * (128 * CK) + size_t(c4 + k) * CK;
                    o[lane] = x0[k];
                    o[lane + 32] = x1[k];
                }
            }
        }
    }
}
// grid (nv, NS), block 256 (8 waves): head hv, value columns [vs * VS, +VS) of the state. Wave w: (a), (b): row tile jt = w & 3
// and value tile nt = w >> 2 (VS = 32); (c): key rows 16 w .. +16 of the state, all value tiles; the state lives in fp32
// accumulator registers (S) and, as an f16 B operand [value][key], in LDS.
__global__ __launch_bounds__(256) void dchB_kernel(float *__restrict__ conv, const _Float16 *__restrict__ w16,
                                                   const float *__restrict__ ut, const _Float16 *__restrict__ q16,
                                                   const _Float16 *__restrict__ gam, const _Float16 *__restrict__ kt16,
                                                   const float *__restrict__ gcs, float *__restrict__ S, int T, int pos0,
                                                   int conv_dim, int nk, int nv, int nch) {
    constexpr int VS = 32;
    __shared__ __align__(16) _Float16 st[VS][136], dt[VS][72];
    const int hv = blockIdx.x, vs = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, c = lane & 15, h = lane >> 4;
    const int key_dim = nk * 128;
    const int jt = wave & 3, nt = wave >> 2;
    float *Sg = S + size_t(hv) * 128 * 128 + vs * VS;
    v8f sc[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        f16x8 o;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = Sg[size_t(16 * wave + 8 * h + i) * 128 + 16 * t + c];
            sc[t][i] = v;
            o[i] = (_Float16)v;
        }
        *reinterpret_cast<uint4 *>(&st[16 * t + c][16 * wave + 8 * h]) = __builtin_bit_cast(uint4, o);
    }
    for (int ci = 0; ci < nch; ++ci) {
        const int c0 = (pos0 / CK) * CK + ci * CK;
        const int lo = max(c0, pos0) - pos0, hi = min(c0 + CK, pos0 + T) - pos0;
        const int off = max(c0, pos0) - c0, nvld = hi - lo;
        const size_t ch = size_t(ci) * nv + hv;
        const _Float16 *wr = w16 + ch * (CK * 128) + (16 * jt + c) * 128 + 8 * h;
        const _Float16 *qr = q16 + ch * (CK * 128) + (16 * jt + c) * 128 + 8 * h;
        const _Float16 *gr = gam + ch * (CK * CK) + (16 * jt + c) * CK + 8 * h;
        const _Float16 *kr = kt16 + ch * (128 * CK) + (16 * wave + c) * CK + 8 * h;
        uint4 wf[8], qf[8], gf[4], kf[4];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) wf[ks] = *reinterpret_cast<const uint4 *>(wr + 16 * ks);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) qf[ks] = *reinterpret_cast<const uint4 *>(qr + 16 * ks);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) gf[ks] = *reinterpret_cast<const uint4 *>(gr + 16 * ks);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) kf[ks] = *reinterpret_cast<const uint4 *>(kr + 16 * ks);
        const float *up = ut + ch * (128 * CK) + size_t(vs * VS + 16 * nt + c) * CK + 16 * jt + 8 * h;
        const float4 u0 = *reinterpret_cast<const float4 *>(up), u1 = *reinterpret_cast<const float4 *>(up + 4);
        __syncthreads();  // previous chunk's (c) finished with st / dt
        // (a) delta = U - W S0
        v8f acc = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) acc = wmma_h(wf[ks], *reinterpret_cast<const uint4 *>(&st[16 * nt + c][16 * ks + 8 * h]), acc);
        {
            f16x8 o = {(_Float16)(u0.x - acc[0]), (_Float16)(u0.y - acc[1]), (_Float16)(u0.z - acc[2]), (_Float16)(u0.w - acc[3]),
                       (_Float16)(u1.x - acc[4]), (_Float16)(u1.y - acc[5]), (_Float16)(u1.z - acc[6]), (_Float16)(u1.w - acc[7])};
            *reinterpret_cast<uint4 *>(&dt[16 * nt + c][16 * jt + 8 * h]) = __builtin_bit_cast(uint4, o);
        }
        __syncthreads();
        // (b) o = Q' S0 + Gam delta
        v8f ao = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) ao = wmma_h(qf[ks], *reinterpret_cast<const uint4 *>(&st[16 * nt + c][16 * ks + 8 * h]), ao);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
            if (ks <= jt) ao = wmma_h(gf[ks], *reinterpret_cast<const uint4 *>(&dt[16 * nt + c][16 * ks + 8 * h]), ao);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 16 * jt + 8 * h + i;
            if (r >= off && r < off + nvld)
                conv[long(lo + r - off) * conv_dim + 2 * key_dim + hv * 128 + vs * VS + 16 * nt + c] = ao[i];
        }
        __syncthreads();  // all waves done reading st
        // (c) S = e^gc_63 S0 + K'^T delta
        const float dec = __expf(gcs[ch * CK + CK - 1]);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            v8f a2 = sc[t] * dec;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) a2 = wmma_h(kf[ks], *reinterpret_cast<const uint4 *>(&dt[16 * t + c][16 * ks + 8 * h]), a2);
            sc[t] = a2;
            f16x8 o;
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = (_Float16)a2[i];
            *reinterpret_cast<uint4 *>(&st[16 * t + c][16 * wave + 8 * h]) = __builtin_bit_cast(uint4, o);
        }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) Sg[size_t(16 * wave + 8 * h + i) * 128 + 16 * t + c] = sc[t][i];
}
// grid (T, nv), block 128: out = bf16(o * rsqrt(mean(o^2)+eps) * w * silu(z))
__global__ __launch_bounds__(128) void dnorm_kernel(const float *conv, const float *qkvz, long W, const uint16_t *dn_norm,
                                                    uint16_t *out, int conv_dim, int value_dim, int nk, float eps, int sig) {
    const int t = blockIdx.x, hv = blockIdx.y, d = threadIdx.x;
    const float o = conv[long(t) * conv_dim + 2 * nk * 128 + hv * 128 + d];
    float ss = o * o;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    __shared__ float red[4];
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    ss = red[0] + red[1] + red[2] + red[3];
    const float z = qkvz[long(t) * W + conv_dim + hv * 128 + d];
    out[long(t) * value_dim + hv * 128 + d] = f2bf(o * rsqrtf(ss / 128.f + eps) * bf2f(dn_norm[d]) * gate_d(z, sig));
}
}  // namespace

static int g_delta_sig = 0;  // DeltaNet output gate: 0 silu (default, 27B), 1 sigmoid (Qwen4)
void q_delta_gate_sigmoid(bool on) { g_delta_sig = on ? 1 : 0; }
static int g_dseq_nq = std::getenv("QWEN_DSEQ_NQ") ? std::atoi(std::getenv("QWEN_DSEQ_NQ")) : 99;  // 99: chunked WY scan (default); 2 / 12 / 4 / 8: sequential scan with NQ threads per column; 1: the original shuffle kernel
void q_dseq_nq(int nq) { g_dseq_nq = nq; }
namespace {
struct DchScratch {
    char *base = nullptr;
    size_t cap = 0;  // chunk-heads
};
// per chunk-head bytes: W 16 KB f16, U^T 32 KB f32, Q' 16 KB f16, Gam 8 KB f16, K'^T 16 KB f16, gc 256 B
constexpr size_t DCH_BYTES = 16384 + 32768 + 16384 + 8192 + 16384 + 256;
DchScratch &dch_scratch(size_t nch_heads, hipStream_t st) {  // per (device, stream): scans of different streams may overlap
    static std::mutex mu;
    static std::map<std::pair<int, hipStream_t>, DchScratch> m;
    int dev = 0;
    HIP_CHECK(hipGetDevice(&dev));
    std::lock_guard<std::mutex> lk(mu);
    DchScratch &d = m[{dev, st}];
    if (d.cap < nch_heads) {
        if (d.base) {
            HIP_CHECK(hipStreamSynchronize(st));
            HIP_CHECK(hipFree(d.base));
        }
        HIP_CHECK(hipMalloc(&d.base, nch_heads * DCH_BYTES));
        d.cap = nch_heads;
    }
    return d;
}
}  // namespace
void q_delta_chunk2(float *qkvz, const uint16_t *conv_w, const uint16_t *dn_norm, const float *a_dt, float *ring,
                    float *S, uint16_t *out, float *conv, int T, int pos0, int conv_dim, int value_dim, int nk, int nv,
                    int K, float eps, hipStream_t st) {
    const long W = long(conv_dim) + value_dim + 2 * nv;
    const long n = long(T) * conv_dim;
    static const bool bf = std::getenv("QWEN_DSTATE_BF16") != nullptr;
    const int nq = g_dseq_nq;
    const bool chunked = nq == 99 && !bf;
    static const bool dconv_old = std::getenv("QWEN_DCONV_OLD") != nullptr;
    if (K == 4 && conv_dim % 256 == 0 && !dconv_old)
        dconv4_kernel<16><<<dim3(unsigned(conv_dim / 256), unsigned((T + 15) / 16)), 256, 0, st>>>(qkvz, W, conv_w, ring, T, pos0, conv_dim, conv);
    else
        dconv_kernel<<<unsigned((n + 255) / 256), 256, 0, st>>>(qkvz, W, conv_w, ring, T, pos0, conv_dim, K, conv);
    HIP_CHECK(hipGetLastError());
    dring_kernel<<<unsigned((conv_dim + 255) / 256), 256, 0, st>>>(qkvz, W, ring, T, pos0, conv_dim, K);
    HIP_CHECK(hipGetLastError());
    (chunked ? dprep_kernel<true> : dprep_kernel<false>)<<<unsigned(T), unsigned(32 * nk), 0, st>>>(conv, qkvz, W, conv_dim, value_dim, nk, nv, a_dt);
    HIP_CHECK(hipGetLastError());
    if (chunked) {
        const int nch = (pos0 + T - 1) / CK - pos0 / CK + 1;
        DchScratch &sc = dch_scratch(size_t(nch) * nv, st);
        const size_t nh = size_t(nch) * nv;
        _Float16 *w16 = reinterpret_cast<_Float16 *>(sc.base);
        float *ut = reinterpret_cast<float *>(sc.base + nh * 16384);
        _Float16 *q16 = reinterpret_cast<_Float16 *>(sc.base + nh * (16384 + 32768));
        _Float16 *gam = reinterpret_cast<_Float16 *>(sc.base + nh * (16384 + 32768 + 16384));
        _Float16 *kt16 = reinterpret_cast<_Float16 *>(sc.base + nh * (16384 + 32768 + 16384 + 8192));
        float *gcs = reinterpret_cast<float *>(sc.base + nh * (16384 + 32768 + 16384 + 8192 + 16384));
        dchA_kernel<<<dim3(unsigned(nch), unsigned(nv)), 256, 0, st>>>(conv, qkvz, W, T, pos0, conv_dim, value_dim, nk, nv, w16, ut, q16, gam, kt16, gcs);
        HIP_CHECK(hipGetLastError());
        dchB_kernel<<<dim3(unsigned(nv), 4), 256, 0, st>>>(conv, w16, ut, q16, gam, kt16, gcs, S, T, pos0, conv_dim, nk, nv, nch);
        HIP_CHECK(hipGetLastError());
    } else
    if (nq == 2 && !bf) dseqq_kernel<2, 32><<<dim3(unsigned(nv), 4), 64, 0, st>>>(conv, qkvz, W, S, T, conv_dim, value_dim, nk, nv);
    else if (nq == 12 && !bf) dseqq_kernel<2, 16><<<dim3(unsigned(nv), 4), 64, 0, st>>>(conv, qkvz, W, S, T, conv_dim, value_dim, nk, nv);
    else if (nq == 4 && !bf) dseqq_kernel<4, 16><<<dim3(unsigned(nv), 8), 64, 0, st>>>(conv, qkvz, W, S, T, conv_dim, value_dim, nk, nv);
    else if (nq == 8 && !bf) dseqq_kernel<8, 16><<<dim3(unsigned(nv), 16), 64, 0, st>>>(conv, qkvz, W, S, T, conv_dim, value_dim, nk, nv);
    else
    (bf ? dseq_kernel<true> : dseq_kernel<false>)<<<dim3(unsigned(nv), 4), 64, 0, st>>>(conv, qkvz, W, S, T, conv_dim, value_dim, nk, nv);
    HIP_CHECK(hipGetLastError());
    dnorm_kernel<<<dim3(unsigned(T), unsigned(nv)), 128, 0, st>>>(conv, qkvz, W, dn_norm, out, conv_dim, value_dim, nk,
                                                                  eps, g_delta_sig);
    HIP_CHECK(hipGetLastError());
}
}  // namespace behemoth

// ------------------------------------------------------------------ batched decode (one token per sequence)
// Rows b < B carry (token, slot, pos) in meta = [tokens | slots | pos] (3 x bmax ints). KV: 64-token
// pages, page table ptab[slot][maxpages]. DeltaNet ring / state: per-slot pools.
namespace behemoth {
namespace {
__device__ __forceinline__ float bsum256(float v, float *red) {  // block of 256: sum to every thread
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < int(blockDim.x >> 5); ++i) r += red[i];
    __syncthreads();
    return r;
}
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ long kvrow_b(const int *pt, int t) { return long(pt[t >> 6]) * 64 + (t & 63); }

// grid (nq + nkv, B), block hd (256)
template <bool K8, bool V8>
__global__ __launch_bounds__(256) void rope_b_kernel(const float *__restrict__ z, int Wf, uint16_t *__restrict__ qout,
                                                     uint16_t *__restrict__ G, QKvCache kv, const int *__restrict__ meta, int bmax,
                                                     const int *__restrict__ ptab, int maxpages, int nq, int nkv, int rot,
                                                     float theta, const uint16_t *__restrict__ q_norm,
                                                     const uint16_t *__restrict__ k_norm, float eps, QRopeMap rm) {
    constexpr int hd = 256;
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const int slot = meta[bmax + b], pos = meta[2 * bmax + b];
    const float *zr = z + long(b) * Wf;
    const bool is_q = h < nq;
    float raw;
    long kvr = 0;
    if (is_q) {
        raw = rbf(zr[h * 2 * hd + d]);
        G[long(b) * nq * hd + h * hd + d] = f2bf(zr[h * 2 * hd + hd + d]);
    } else {
        const int kh = h - nq;
        raw = rbf(zr[nq * 2 * hd + kh * hd + d]);
        kvr = kvrow_b(ptab + long(slot) * maxpages, pos);
    }
    __shared__ float red[32], sh[hd];
    if (!is_q)  // uniform over the block
        kvd::st_row<V8>(kv.v, kv.vs, kvr * nkv + (h - nq), hd, d, rbf(zr[nq * 2 * hd + nkv * hd + (h - nq) * hd + d]), red);
    const float ss = bsum256(raw * raw, red);
    const float inv = rsqrtf(ss / hd + eps);
    const uint16_t *w = is_q ? q_norm : k_norm;
    const float sv = raw * inv * (1.0f + bf2f(w[d]));
    sh[d] = sv;
    __syncthreads();
    float o;
    if (d < rot / 2) {
        const float inv_freq = __powf(theta, -2.0f * float(d) / float(rot));
        const float ang = qrope_pos(rm, slot, pos, d % 3) * inv_freq;
        o = sv * cosf(ang) - sh[d + rot / 2] * sinf(ang);
    } else if (d < rot) {
        const int dd = d - rot / 2;
        const float inv_freq = __powf(theta, -2.0f * float(dd) / float(rot));
        const float ang = qrope_pos(rm, slot, pos, dd % 3) * inv_freq;
        o = sv * cosf(ang) + sh[dd] * sinf(ang);
    } else {
        o = sv;
    }
    if (is_q) qout[long(b) * nq * hd + h * hd + d] = f2bf(o);
    else kvd::st_row<K8>(kv.k, kv.ks, kvr * nkv + (h - nq), hd, d, rbf(o), red);
}

// grid (maxsplit, nkv, B), block 256 (8 waves): split of 512 positions; in-block ordered merge of
// the 8 wave partials; one (m, l, acc[256]) partial per (b, q head, split).
constexpr int ASPLIT = 512;
template <int GQ, bool K8, bool V8>
__global__ __launch_bounds__(256) void attn_b_kernel(const uint16_t *__restrict__ q, QKvCache kv, const int *__restrict__ meta,
                                                     int bmax, const int *__restrict__ ptab, int maxpages, int nq,
                                                     int nkv, int maxsplit, float scale, float *__restrict__ pml,
                                                     float *__restrict__ pacc) {
    constexpr int HD = 256, DPL = HD / 32;
    const int split = blockIdx.x, kh = blockIdx.y, b = blockIdx.z;
    const int len = meta[2 * bmax + b] + 1;
    if (split * ASPLIT >= len) return;
    const int *pt = ptab + long(meta[bmax + b]) * maxpages;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float qs[GQ][HD];
    __shared__ float wm[8][GQ], wl[8][GQ];
    __shared__ float red[8][HD];
    for (int i = threadIdx.x; i < GQ * HD; i += 256) {
        const int g = i / HD, d = i % HD;
        qs[g][d] = bf2f(q[long(b) * nq * HD + long(kh * GQ + g) * HD + d]) * scale;
    }
    __syncthreads();
    const int t_beg = split * ASPLIT, t_end = min(len, t_beg + ASPLIT);
    float m[GQ], l[GQ], acc[GQ][DPL];
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
        m[g] = -1e30f;
        l[g] = 0.f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) acc[g][i] = 0.f;
    }
    const long kstride = long(nkv) * HD;
    for (int base = t_beg + wave * 32; base < t_end; base += 8 * 32) {
        const int t = base + lane;
        const bool ok = t < t_end;
        float dot[GQ];
#pragma unroll
        for (int g = 0; g < GQ; ++g) dot[g] = 0.f;
        const long krow = kvrow_b(pt, base) + lane;  // base is 32-aligned: the 32 positions share one page
        if (ok) {
            const long koff = krow * kstride + long(kh) * HD;
#pragma unroll 4
            for (int c = 0; c < HD / 8; ++c) {
                float kf[8];
                kvd::ld8<K8>(kv.k, koff + c * 8, kf);
#pragma unroll
                for (int e = 0; e < 8; ++e)
#pragma unroll
                    for (int g = 0; g < GQ; ++g) dot[g] = fmaf(qs[g][c * 8 + e], kf[e], dot[g]);
            }
            if constexpr (K8) {
                const float ksc = kv.ks[krow * nkv + kh];
#pragma unroll
                for (int g = 0; g < GQ; ++g) dot[g] *= ksc;
            }
        }
        float p[GQ];
#pragma unroll
        for (int g = 0; g < GQ; ++g) {
            float cm = ok ? dot[g] : -1e30f;
            for (int off = 16; off > 0; off >>= 1) cm = fmaxf(cm, __shfl_xor(cm, off, 32));
            const float mn = fmaxf(m[g], cm);
            const float corr = __expf(m[g] - mn);
            m[g] = mn;
            p[g] = ok ? __expf(dot[g] - mn) : 0.f;
            l[g] = l[g] * corr + p[g];
#pragma unroll
            for (int i = 0; i < DPL; ++i) acc[g][i] *= corr;
        }
        const int nj = min(32, t_end - base);
        const long vrow0 = krow - lane;
        if constexpr (V8) {  // fold the per-position V scale into the probabilities (l keeps the raw p)
            const float vsc = ok ? kv.vs[krow * nkv + kh] : 0.f;
#pragma unroll
            for (int g = 0; g < GQ; ++g) p[g] *= vsc;
        }
        for (int j = 0; j < nj; ++j) {
            float v[DPL];
            kvd::ld8<V8>(kv.v, (vrow0 + j) * kstride + long(kh) * HD + lane * DPL, v);
#pragma unroll
            for (int g = 0; g < GQ; ++g) {
                const float pg = __shfl(p[g], j, 32);
#pragma unroll
                for (int i = 0; i < DPL; ++i) acc[g][i] = fmaf(pg, v[i], acc[g][i]);
            }
        }
    }
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
        float ls = l[g];
        for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor(ls, off, 32);
        if (lane == 0) {
            wm[wave][g] = m[g];
            wl[wave][g] = ls;
        }
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
        float M = -1e30f;
        for (int w = 0; w < 8; ++w) M = fmaxf(M, wm[w][g]);
        const float f = wl[wave][g] > 0.f ? __expf(m[g] - M) : 0.f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) red[wave][lane * DPL + i] = acc[g][i] * f;
        __syncthreads();
        const int d = threadIdx.x;
        float a = 0.f, L = 0.f;
        for (int w = 0; w < 8; ++w) {
            a += red[w][d];
            L += wl[w][g] > 0.f ? wl[w][g] * __expf(wm[w][g] - M) : 0.f;
        }
        const long e = (long(b) * nq + kh * GQ + g) * maxsplit + split;
        pacc[e * HD + d] = a;
        if (d == 0) {
            pml[2 * e] = M;
            pml[2 * e + 1] = L;
        }
        __syncthreads();
    }
}
// grid (nq, B), block 256
__global__ __launch_bounds__(256) void attn_b_combine_kernel(const float *pml, const float *pacc, int maxsplit,
                                                             const int *meta, int bmax, const uint16_t *G,
                                                             uint16_t *out, int nq, int asplit) {
    constexpr int HD = 256;
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const int len = meta[2 * bmax + b] + 1, ns = (len + asplit - 1) / asplit;
    const long e0 = (long(b) * nq + h) * maxsplit;
    float M = -1e30f;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, pml[2 * (e0 + s)]);
    float num = 0.f, den = 0.f;
    for (int s = 0; s < ns; ++s) {
        const float w = __expf(pml[2 * (e0 + s)] - M);
        den += w * pml[2 * (e0 + s) + 1];
        num += w * pacc[(e0 + s) * HD + d];
    }
    const float gt = bf2f(G[long(b) * nq * HD + h * HD + d]);
    out[long(b) * nq * HD + h * HD + d] = f2bf(num / den / (1.0f + __expf(-gt)));
}

// grid (nv, B), block 256: thread (col = tid / 2, half = tid & 1)
template <bool BF>
__global__ __launch_bounds__(256) void delta_b_kernel(const float *__restrict__ qkvz, long W,
                                                      const uint16_t *__restrict__ conv_w,
                                                      const uint16_t *__restrict__ dn_norm,
                                                      const float *__restrict__ a_dt, float *__restrict__ ring,
                                                      float *__restrict__ S, uint16_t *__restrict__ out,
                                                      const int *__restrict__ meta, int bmax, int conv_dim,
                                                      int value_dim, int nk, int nv, int K, float eps, int sig) {
    const int hv = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int pos = meta[2 * bmax + b], sidx = meta[3 * bmax + b];
    const int kh = hv / (nv / nk), key_dim = nk * 128;
    const float *row = qkvz + long(b) * W;
    float *rg = ring + long(sidx) * conv_dim * K;  // the conv ring follows the state entry
    __shared__ float sq[128], sk[128], sv[128], red[8];
    // causal conv of this head's q / k (threads < 128) and v (threads >= 128) channel
    float cq = 0.f, ck = 0.f;
    {
        const int i = tid & 127;
        const int c0 = tid < 128 ? kh * 128 + i : 2 * key_dim + hv * 128 + i;
        const int c1 = key_dim + kh * 128 + i;  // k (threads < 128 only)
        auto conv1 = [&](int c) {
            const float x = row[c];
            float a = 0.f;
            for (int k = 0; k < K - 1; ++k) {
                const int p = pos - K + 1 + k;
                a += (p >= 0 ? rg[long(c) * K + (p % K)] : 0.f) * bf2f(conv_w[long(c) * K + k]);
            }
            a += x * bf2f(conv_w[long(c) * K + K - 1]);
            return silu_d(a);
        };
        cq = conv1(c0);
        if (tid < 128) ck = conv1(c1);
    }
    __syncthreads();  // all ring reads of this block done before the writes below
    {
        const int i = tid & 127;
        const int c0 = tid < 128 ? kh * 128 + i : 2 * key_dim + hv * 128 + i;
        rg[long(c0) * K + (pos % K)] = row[c0];
        if (tid < 128) rg[long(key_dim + kh * 128 + i) * K + (pos % K)] = row[key_dim + kh * 128 + i];
    }
    const float qs = bsum256(tid < 128 ? cq * cq : 0.f, red);
    const float ks = bsum256(tid < 128 ? ck * ck : 0.f, red);
    if (tid < 128) {
        sq[tid] = cq * rsqrtf(qs + 1e-6f) * rsqrtf(128.f);
        sk[tid] = ck * rsqrtf(ks + 1e-6f);
    } else {
        sv[tid - 128] = cq;
    }
    __syncthreads();
    const float beta = 1.0f / (1.0f + __expf(-row[conv_dim + value_dim + hv]));
    const float decay = __expf(-__expf(a_dt[hv]) * softplus_d(row[conv_dim + value_dim + nv + hv] + a_dt[nv + hv]));
    const int col = tid >> 1, half = tid & 1;
    const long sbase = (long(sidx) * nv + hv) * 128 * 128 + long(half) * 64 * 128 + col;
    float *Sh = S + sbase;
    uint16_t *Sb = reinterpret_cast<uint16_t *>(S) + sbase;
    float s[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) s[i] = (BF ? bf2f(Sb[long(i) * 128]) : Sh[long(i) * 128]) * decay;
    float m0 = 0, m1 = 0, m2 = 0, m3 = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        m0 = fmaf(s[4 * i], sk[half * 64 + 4 * i], m0);
        m1 = fmaf(s[4 * i + 1], sk[half * 64 + 4 * i + 1], m1);
        m2 = fmaf(s[4 * i + 2], sk[half * 64 + 4 * i + 2], m2);
        m3 = fmaf(s[4 * i + 3], sk[half * 64 + 4 * i + 3], m3);
    }
    float mem = (m0 + m1) + (m2 + m3);
    const float mo = __shfl_xor(mem, 1, 32);
    mem = half ? mo + mem : mem + mo;
    const float delta = (sv[col] - mem) * beta;
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        s[4 * i] = fmaf(sk[half * 64 + 4 * i], delta, s[4 * i]);
        s[4 * i + 1] = fmaf(sk[half * 64 + 4 * i + 1], delta, s[4 * i + 1]);
        s[4 * i + 2] = fmaf(sk[half * 64 + 4 * i + 2], delta, s[4 * i + 2]);
        s[4 * i + 3] = fmaf(sk[half * 64 + 4 * i + 3], delta, s[4 * i + 3]);
        o0 = fmaf(s[4 * i], sq[half * 64 + 4 * i], o0);
        o1 = fmaf(s[4 * i + 1], sq[half * 64 + 4 * i + 1], o1);
        o2 = fmaf(s[4 * i + 2], sq[half * 64 + 4 * i + 2], o2);
        o3 = fmaf(s[4 * i + 3], sq[half * 64 + 4 * i + 3], o3);
    }
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        if (BF) Sb[long(i) * 128] = f2bf(s[i]);
        else Sh[long(i) * 128] = s[i];
    }
    float o = (o0 + o1) + (o2 + o3);
    const float oo = __shfl_xor(o, 1, 32);
    o = half ? oo + o : o + oo;
    const float os = bsum256(half ? 0.f : o * o, red);
    if (!half) {
        const float zz = row[conv_dim + hv * 128 + col];
        out[long(b) * value_dim + hv * 128 + col] = f2bf(o * rsqrtf(os / 128.f + eps) * bf2f(dn_norm[col]) * gate_d(zz, sig));
    }
}

// Speculative verify: T consecutive rows per sequence (rows g*T .. g*T+T-1 of one slot, positions
// pos, pos+1, ..). Same arithmetic per step as delta_b_kernel (bit-identical to T single steps).
// Conv pass: one thread per (channel, sequence), the T steps in order (ring per slot as delta_b);
// conv outputs (silu) -> cv [rows][conv_dim]. The ring is indexed by state entry (meta[3]) like S; the
// ring after step t < T-1 is copied to the snapshot entry meta[4*bmax + g*T + t] (so a rejected
// draft restores ring and state together by switching the slot's entry).
__global__ __launch_bounds__(256) void delta_conv_t_kernel(const float *__restrict__ qkvz, long W,
                                                           const uint16_t *__restrict__ conv_w, float *__restrict__ ring,
                                                           float *__restrict__ cv, const int *__restrict__ meta, int bmax,
                                                           int T, const int *__restrict__ grp, int conv_dim, int K) {
    const int c = blockIdx.x * 256 + threadIdx.x, g = blockIdx.y;
    int b0 = g * T;
    if (grp) {  // variable groups: grp[g] = first row | rows << 16 (0: no group)
        const int d = grp[g];
        T = d >> 16;
        b0 = d & 0xffff;
        if (T == 0) return;
    }
    if (c >= conv_dim) return;
    float *rg = ring + long(meta[3 * bmax + b0]) * conv_dim * K;
    for (int t = 0; t < T; ++t) {
        const int b = b0 + t, pos = meta[2 * bmax + b];
        const float x = qkvz[long(b) * W + c];
        float a = 0.f;
        for (int k = 0; k < K - 1; ++k) {
            const int p = pos - K + 1 + k;
            a += (p >= 0 ? rg[long(c) * K + (p % K)] : 0.f) * bf2f(conv_w[long(c) * K + k]);
        }
        a += x * bf2f(conv_w[long(c) * K + K - 1]);
        cv[long(b) * conv_dim + c] = silu_d(a);
        rg[long(c) * K + (pos % K)] = x;
        if (t + 1 < T && meta[4 * bmax + b] >= 0) {  // snapshot entry < 0: none (prompt rows)
            float *sn = ring + long(meta[4 * bmax + b]) * conv_dim * K;
            for (int k = 0; k < K; ++k) sn[long(c) * K + k] = rg[long(c) * K + k];
        }
    }
}
// Recurrence: grid (nv, sequences). State read once from S[meta[3*bmax + g*T]] (f32), kept in
// registers; after step t < T-1 written to S[meta[4*bmax + g*T + t]] (snapshot), after the last step
// back to S[meta[3*bmax + g*T]].
__global__ __launch_bounds__(256) void delta_rec_t_kernel(const float *__restrict__ qkvz, long W,
                                                          const float *__restrict__ cv,
                                                          const uint16_t *__restrict__ dn_norm,
                                                          const float *__restrict__ a_dt, float *__restrict__ S,
                                                          uint16_t *__restrict__ out, const int *__restrict__ meta,
                                                          int bmax, int T, const int *__restrict__ grp, int conv_dim,
                                                          int value_dim, int nk, int nv, float eps, int sig) {
    const int hv = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    int b0 = g * T;
    if (grp) {
        const int d = grp[g];
        T = d >> 16;
        b0 = d & 0xffff;
        if (T == 0) return;
    }
    const int kh = hv / (nv / nk), key_dim = nk * 128;
    __shared__ float sq[128], sk[128], sv[128], red[8];
    const int col = tid >> 1, half = tid & 1;
    const long soff = long(half) * 64 * 128 + col;
    float s[64];
    for (int t = 0; t < T; ++t) {
        const int b = b0 + t;
        const float *row = qkvz + long(b) * W;
        const float *cr = cv + long(b) * conv_dim;
        float cq, ck = 0.f;
        {
            const int i = tid & 127;
            cq = cr[tid < 128 ? kh * 128 + i : 2 * key_dim + hv * 128 + i];
            if (tid < 128) ck = cr[key_dim + kh * 128 + i];
        }
        const float qs = bsum256(tid < 128 ? cq * cq : 0.f, red);
        const float ks = bsum256(tid < 128 ? ck * ck : 0.f, red);
        if (tid < 128) {
            sq[tid] = cq * rsqrtf(qs + 1e-6f) * rsqrtf(128.f);
            sk[tid] = ck * rsqrtf(ks + 1e-6f);
        } else {
            sv[tid - 128] = cq;
        }
        __syncthreads();
        const float beta = 1.0f / (1.0f + __expf(-row[conv_dim + value_dim + hv]));
        const float decay = __expf(-__expf(a_dt[hv]) * softplus_d(row[conv_dim + value_dim + nv + hv] + a_dt[nv + hv]));
        if (t == 0) {
            const float *Sh = S + (long(meta[3 * bmax + b0]) * nv + hv) * 128 * 128 + soff;
#pragma unroll
            for (int i = 0; i < 64; ++i) s[i] = Sh[long(i) * 128] * decay;
        } else {
#pragma unroll
            for (int i = 0; i < 64; ++i) s[i] = s[i] * decay;
        }
        float m0 = 0, m1 = 0, m2 = 0, m3 = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            m0 = fmaf(s[4 * i], sk[half * 64 + 4 * i], m0);
            m1 = fmaf(s[4 * i + 1], sk[half * 64 + 4 * i + 1], m1);
            m2 = fmaf(s[4 * i + 2], sk[half * 64 + 4 * i + 2], m2);
            m3 = fmaf(s[4 * i + 3], sk[half * 64 + 4 * i + 3], m3);
        }
        float mem = (m0 + m1) + (m2 + m3);
        const float mo = __shfl_xor(mem, 1, 32);
        mem = half ? mo + mem : mem + mo;
        const float delta = (sv[col] - mem) * beta;
        float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            s[4 * i] = fmaf(sk[half * 64 + 4 * i], delta, s[4 * i]);
            s[4 * i + 1] = fmaf(sk[half * 64 + 4 * i + 1], delta, s[4 * i + 1]);
            s[4 * i + 2] = fmaf(sk[half * 64 + 4 * i + 2], delta, s[4 * i + 2]);
            s[4 * i + 3] = fmaf(sk[half * 64 + 4 * i + 3], delta, s[4 * i + 3]);
            o0 = fmaf(s[4 * i], sq[half * 64 + 4 * i], o0);
            o1 = fmaf(s[4 * i + 1], sq[half * 64 + 4 * i + 1], o1);
            o2 = fmaf(s[4 * i + 2], sq[half * 64 + 4 * i + 2], o2);
            o3 = fmaf(s[4 * i + 3], sq[half * 64 + 4 * i + 3], o3);
        }
        {
            const int dst = t + 1 < T ? meta[4 * bmax + b] : meta[3 * bmax + b0];
            if (dst >= 0) {  // snapshot entry < 0: none (prompt rows keep the state in registers)
                float *Sh = S + (long(dst) * nv + hv) * 128 * 128 + soff;
#pragma unroll
                for (int i = 0; i < 64; ++i) Sh[long(i) * 128] = s[i];
            }
        }
        float o = (o0 + o1) + (o2 + o3);
        const float oo = __shfl_xor(o, 1, 32);
        o = half ? oo + o : o + oo;
        const float os = bsum256(half ? 0.f : o * o, red);
        if (!half) {
            const float zz = row[conv_dim + hv * 128 + col];
            out[long(b) * value_dim + hv * 128 + col] = f2bf(o * rsqrtf(os / 128.f + eps) * bf2f(dn_norm[col]) * gate_d(zz, sig));
        }
        __syncthreads();
    }
}
__global__ void rows_scatter_kernel(const uint16_t *__restrict__ src, int n, const int *__restrict__ idx,
                                    uint16_t *__restrict__ dst, long total) {
    const long i = long(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int r = int(i / n), c = int(i % n);
    dst[long(idx[r]) * n + c] = src[i];
}

// Top-K (K <= 64) of each row: 4-pass 8-bit radix select of the K-th largest key, then collect.
// grid rows, block 1024. Output unsorted.
__device__ __forceinline__ uint32_t fkey(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// Block b: row b / S, segment b % S (CL elements; ids from ids_in when set, else position + voff), output
// row b (stride ostride). S > 1: first stage of a split top-K (segment candidates, merged by a second
// launch with S = 1 over the S*K candidates).
__global__ __launch_bounds__(1024) void topk_kernel(const float *__restrict__ logits, long rstride, int Vrow, int CL, int S,
                                                    const int *__restrict__ ids_in, int K, int voff,
                                                    float *__restrict__ oval, int *__restrict__ oid, int ostride) {
    const int row = int(blockIdx.x) / S, seg = int(blockIdx.x) % S;
    const long base = long(row) * rstride + long(seg) * CL;
    const float *x = logits + base;
    const int V = min(CL, Vrow - seg * CL);
    // per-wave histograms (the keys of a row pile into a few bins: one shared histogram serialises on LDS atomics), summed per bin,
    // then wave 0 finds the bin of the K-th largest key with a lane-parallel suffix scan (same selection as a serial scan from bin 255)
    __shared__ unsigned whist[32][256];
    __shared__ unsigned hist[256];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int s_need, cgt, ceq;
    const int wv = threadIdx.x >> 5, ln = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        s_prefix = 0;
        s_mask = 0;
        s_need = K;
    }
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
#pragma unroll
        for (int j = 0; j < 8; ++j) whist[wv][ln + 32 * j] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix, mask = s_mask;
        for (int i = threadIdx.x; i < V; i += 1024) {
            const uint32_t k = fkey(x[i]);
            if ((k & mask) == prefix) atomicAdd(&whist[wv][(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x < 256) {
            unsigned t = 0;
#pragma unroll 8
            for (int w = 0; w < 32; ++w) t += whist[w][threadIdx.x];
            hist[threadIdx.x] = t;
        }
        __syncthreads();
        if (wv == 0) {
            // lane l owns bins 255 - 8l .. 248 - 8l (descending)
            int c[8], tot = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) tot += (c[i] = int(hist[255 - 8 * ln - i]));
            int inc = tot;  // inclusive prefix over lanes 0..l
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int o = __shfl_up(inc, off, 32);
                if (ln >= off) inc += o;
            }
            const int need0 = s_need;
            const unsigned long long hit = __ballot(inc >= need0);
            const int first = hit ? __ffsll(hit) - 1 : 31;
            if (ln == first) {
                int need = need0, cum = inc - tot, sel = 0;
                for (int i = 0; i < 8; ++i) {
                    if (cum + c[i] >= need) {
                        sel = 255 - 8 * ln - i;
                        need -= cum;
                        break;
                    }
                    cum += c[i];
                }
                s_need = need;
                s_prefix = prefix | (uint32_t(sel) << shift);
                s_mask = mask | (255u << shift);
            }
        }
        __syncthreads();
    }
    const uint32_t T = s_prefix;
    const int need = s_need, ngt = K - need;
    if (threadIdx.x == 0) {
        cgt = 0;
        ceq = 0;
    }
    __syncthreads();
    float *ov = oval + long(blockIdx.x) * ostride;
    int *oi = oid + long(blockIdx.x) * ostride;
    for (int i = threadIdx.x; i < V; i += 1024) {
        const uint32_t k = fkey(x[i]);
        const int id = ids_in ? ids_in[base + i] : seg * CL + i + voff;
        if (k > T) {
            const int p = atomicAdd(&cgt, 1);
            ov[p] = x[i];
            oi[p] = id;
        } else if (k == T) {
            const int p = atomicAdd(&ceq, 1);
            if (p < need) {
                ov[ngt + p] = x[i];
                oi[ngt + p] = id;
            }
        }
    }
}
}  // namespace

void q_rope_b(const float *z, int Wf, uint16_t *qout, uint16_t *G, const QKvCache &kv, const int *meta, int bmax, int B,
              const int *ptab, int maxpages, int nq, int nkv, int hd, int rot, float theta, const uint16_t *q_norm,
              const uint16_t *k_norm, float eps, hipStream_t st, QRopeMap rm) {
    if (hd != 256) throw std::runtime_error("q_rope_b: head dim 256 only");
    const dim3 grid{unsigned(nq + nkv), unsigned(B)};
#define ROPE_B(K8, V8) \
    rope_b_kernel<K8, V8><<<grid, 256, 0, st>>>(z, Wf, qout, G, kv, meta, bmax, ptab, maxpages, nq, nkv, rot, theta, q_norm, k_norm, eps, rm)
    if (kv.k8() && kv.v8()) ROPE_B(true, true);
    else if (kv.k8()) ROPE_B(true, false);
    else if (kv.v8()) ROPE_B(false, true);
    else ROPE_B(false, false);
#undef ROPE_B
    HIP_CHECK(hipGetLastError());
}
void q_rope_b(const float *z, int Wf, uint16_t *qout, uint16_t *G, uint16_t *kc, uint16_t *vc, const int *meta, int bmax,
              int B, const int *ptab, int maxpages, int nq, int nkv, int hd, int rot, float theta, const uint16_t *q_norm,
              const uint16_t *k_norm, float eps, hipStream_t st, QRopeMap rm) {
    QKvCache kv;
    kv.k = kc;
    kv.v = vc;
    q_rope_b(z, Wf, qout, G, kv, meta, bmax, B, ptab, maxpages, nq, nkv, hd, rot, theta, q_norm, k_norm, eps, st, rm);
}
constexpr int ASPLIT_MIN = 128;  // smallest split of q_attn_bt (q_attn_b_split)
size_t q_attn_b_scratch(int bmax, int nq, int max_context) {
    const int maxsplit = (max_context + ASPLIT_MIN - 1) / ASPLIT_MIN;
    return size_t(bmax) * nq * maxsplit * (256 + 2);
}
template <bool K8, bool V8>
static void attn_b_launch(int g, dim3 grid, hipStream_t st, const uint16_t *q, const QKvCache &kv, const int *meta,
                          int bmax, const int *ptab, int maxpages, int nq, int nkv, int maxsplit, float scale, float *pml,
                          float *pacc) {
    switch (g) {
    case 1: attn_b_kernel<1, K8, V8><<<grid, 256, 0, st>>>(q, kv, meta, bmax, ptab, maxpages, nq, nkv, maxsplit, scale, pml, pacc); break;
    case 2: attn_b_kernel<2, K8, V8><<<grid, 256, 0, st>>>(q, kv, meta, bmax, ptab, maxpages, nq, nkv, maxsplit, scale, pml, pacc); break;
    case 4: attn_b_kernel<4, K8, V8><<<grid, 256, 0, st>>>(q, kv, meta, bmax, ptab, maxpages, nq, nkv, maxsplit, scale, pml, pacc); break;
    case 6: attn_b_kernel<6, K8, V8><<<grid, 256, 0, st>>>(q, kv, meta, bmax, ptab, maxpages, nq, nkv, maxsplit, scale, pml, pacc); break;
    default: throw std::runtime_error("q_attn_b: unsupported GQA group");
    }
}
void q_attn_b_v1(const uint16_t *q, const QKvCache &kv, const uint16_t *G, uint16_t *out, const int *meta, int bmax,
                 int B, const int *ptab, int maxpages, int nq, int nkv, int max_context, float scale, float *scratch,
                 hipStream_t st) {
    const int maxsplit = (max_context + ASPLIT - 1) / ASPLIT;
    float *pml = scratch, *pacc = scratch + size_t(bmax) * nq * maxsplit * 2;
    const dim3 grid{unsigned(maxsplit), unsigned(nkv), unsigned(B)};
    const int g = nq / nkv;
    if (kv.k8() && kv.v8()) attn_b_launch<true, true>(g, grid, st, q, kv, meta, bmax, ptab, maxpages, nq, nkv, maxsplit, scale, pml, pacc);
    else if (kv.k8()) attn_b_launch<true, false>(g, grid, st, q, kv, meta, bmax, ptab, maxpages, nq, nkv, maxsplit, scale, pml, pacc);
    else if (kv.v8()) attn_b_launch<false, true>(g, grid, st, q, kv, meta, bmax, ptab, maxpages, nq, nkv, maxsplit, scale, pml, pacc);
    else attn_b_launch<false, false>(g, grid, st, q, kv, meta, bmax, ptab, maxpages, nq, nkv, maxsplit, scale, pml, pacc);
    HIP_CHECK(hipGetLastError());
    attn_b_combine_kernel<<<dim3(unsigned(nq), unsigned(B)), 256, 0, st>>>(pml, pacc, maxsplit, meta, bmax, G, out, nq, ASPLIT);
    HIP_CHECK(hipGetLastError());
}
void q_attn_b(const uint16_t *q, const QKvCache &kv, const uint16_t *G, uint16_t *out, const int *meta, int bmax, int B,
              const int *ptab, int maxpages, int nq, int nkv, int max_context, float scale, float *scratch,
              hipStream_t st) {
    q_attn_bt(q, kv, G, out, meta, bmax, B, 1, ptab, maxpages, nq, nkv, max_context, scale, scratch, st);
}
void q_attn_b(const uint16_t *q, const uint16_t *kc, const uint16_t *vc, const uint16_t *G, uint16_t *out,
              const int *meta, int bmax, int B, const int *ptab, int maxpages, int nq, int nkv, int max_context,
              float scale, float *scratch, hipStream_t st) {
    QKvCache kv;
    kv.k = const_cast<uint16_t *>(kc);
    kv.v = const_cast<uint16_t *>(vc);
    q_attn_b(q, kv, G, out, meta, bmax, B, ptab, maxpages, nq, nkv, max_context, scale, scratch, st);
}
void q_delta_b(const float *qkvz, const uint16_t *conv_w, const uint16_t *dn_norm, const float *a_dt, float *ring, float *S,
               uint16_t *out, const int *meta, int bmax, int B, int conv_dim, int value_dim, int nk, int nv, int K,
               float eps, hipStream_t st) {
    const long W = long(conv_dim) + value_dim + 2 * nv;
    static const bool bf = std::getenv("QWEN_DSTATE_BF16") != nullptr;
    (bf ? delta_b_kernel<true> : delta_b_kernel<false>)<<<dim3(unsigned(nv), unsigned(B)), 256, 0, st>>>(qkvz, W, conv_w, dn_norm, a_dt, ring, S, out, meta, bmax,
                                                                   conv_dim, value_dim, nk, nv, K, eps, g_delta_sig);
    HIP_CHECK(hipGetLastError());
}
void q_delta_bt(const float *qkvz, const uint16_t *conv_w, const uint16_t *dn_norm, const float *a_dt, float *ring, float *S,
                uint16_t *out, float *cv, const int *meta, int bmax, int nseq, int T, int conv_dim, int value_dim, int nk,
                int nv, int K, float eps, hipStream_t st, const int *grp) {
    if (std::getenv("QWEN_DSTATE_BF16")) throw std::runtime_error("q_delta_bt: fp32 DeltaNet state only");
    const long W = long(conv_dim) + value_dim + 2 * nv;
    delta_conv_t_kernel<<<dim3(unsigned((conv_dim + 255) / 256), unsigned(nseq)), 256, 0, st>>>(qkvz, W, conv_w, ring, cv,
                                                                                               meta, bmax, T, grp, conv_dim, K);
    HIP_CHECK(hipGetLastError());
    delta_rec_t_kernel<<<dim3(unsigned(nv), unsigned(nseq)), 256, 0, st>>>(qkvz, W, cv, dn_norm, a_dt, S, out, meta, bmax, T,
                                                                          grp, conv_dim, value_dim, nk, nv, eps, g_delta_sig);
    HIP_CHECK(hipGetLastError());
}
void q_rows_scatter(const uint16_t *src, int n, const int *idx, uint16_t *dst, int rows, hipStream_t st) {
    const long total = long(rows) * n;
    rows_scatter_kernel<<<unsigned((total + 255) / 256), 256, 0, st>>>(src, n, idx, dst, total);
    HIP_CHECK(hipGetLastError());
}
void q_topk(const float *logits, int rows, int V, int K, int voff, float *oval, int *oid, int ostride, hipStream_t st) {
    if (K > 64 || K < 1) throw std::runtime_error("q_topk: K <= 64");
    topk_kernel<<<unsigned(rows), 1024, 0, st>>>(logits, V, V, V, 1, nullptr, K, voff, oval, oid, ostride);
    HIP_CHECK(hipGetLastError());
}
int q_topk_scratch(int K) { return 64 * K; }
void q_topk(const float *logits, int rows, int V, int K, int voff, float *oval, int *oid, int ostride, float *sv, int *si,
            hipStream_t st) {
    // few rows: one block per row would leave the GPU idle (~135 us for a 124k row): split each row into
    // S segments (>= 64 blocks in all), top-K per segment, then top-K of the S*K candidates
    int S = rows >= 32 ? 1 : std::min(32, 64 / rows);
    while (S > 1 && (V + S - 1) / S < 4 * K) S /= 2;
    if (S == 1 || !sv || !si) return q_topk(logits, rows, V, K, voff, oval, oid, ostride, st);
    if (K > 64 || K < 1) throw std::runtime_error("q_topk: K <= 64");
    const int CL = (V + S - 1) / S;
    topk_kernel<<<unsigned(rows * S), 1024, 0, st>>>(logits, V, V, CL, S, nullptr, K, voff, sv, si, K);
    HIP_CHECK(hipGetLastError());
    topk_kernel<<<unsigned(rows), 1024, 0, st>>>(sv, long(S) * K, S * K, S * K, 1, si, K, 0, oval, oid, ostride);
    HIP_CHECK(hipGetLastError());
}
}  // namespace behemoth

// ------------------------------------------------------------------ flash attention (prefill, bf16 WMMA)
// One block per (16 query rows, kv head): GQ waves, wave g = q head kh*GQ+g. S = Q K^T and O += P V on
// v_wmma_f32_16x16x16_bf16 (fp32 accumulators), online softmax in fp32 registers, causal, paged KV.
// q: bf16 [rows][nq][2*hd] (q | gate per head), out: bf16 [rows][nq*hd] (* sigmoid(gate)).
namespace behemoth {
namespace {
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v8f wmma_bf(uint4 a, uint4 b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(bf16x8, a), __builtin_bit_cast(bf16x8, b), c);
}
// two floats that are exact in bf16 (dequantised e4m3) -> packed bf16 pair
__device__ __forceinline__ uint32_t trunc_bf2(float a, float b) {
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000u);
}
// DeltaNet b|a projection for prefill rows: y[tok][f] = sum_k x[tok][k] * w[f][k], 48 features (3 WMMA tiles), bf16 WMMA with
// fp32 accumulators. Wave = 16 tokens, A = weights (feature rows), B = tokens, D: lane = token, features 8 * (lane / 16) + i.
// Each row's result depends only on its own data (fixed k order): row-count invariant.
__global__ __launch_bounds__(128) void ba_wmma_kernel(const uint16_t *__restrict__ w, int n, const uint16_t *__restrict__ x,
                                                      int ldx, int rows, float *__restrict__ y, int ldy) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int tok0 = (int(blockIdx.x) * 4 + wave) * 16;
    if (tok0 >= rows) return;
    const uint16_t *xr = x + size_t(min(tok0 + c, rows - 1)) * ldx + 8 * h;
    const uint16_t *wr = w + size_t(c) * n + 8 * h;
    v8f a0 = v8f{0, 0, 0, 0, 0, 0, 0, 0}, a1 = a0, a2 = a0;
#pragma unroll 8
    for (int k = 0; k < n; k += 16) {
        const uint4 b = *reinterpret_cast<const uint4 *>(xr + k);
        const uint4 w0 = *reinterpret_cast<const uint4 *>(wr + k);
        const uint4 w1 = *reinterpret_cast<const uint4 *>(wr + size_t(16) * n + k);
        const uint4 w2 = *reinterpret_cast<const uint4 *>(wr + size_t(32) * n + k);
        a0 = wmma_bf(w0, b, a0);
        a1 = wmma_bf(w1, b, a1);
        a2 = wmma_bf(w2, b, a2);
    }
    if (tok0 + c < rows) {
        float *yo = y + size_t(tok0 + c) * ldy + 8 * h;
        *reinterpret_cast<float4 *>(yo) = make_float4(a0[0], a0[1], a0[2], a0[3]);
        *reinterpret_cast<float4 *>(yo + 4) = make_float4(a0[4], a0[5], a0[6], a0[7]);
        *reinterpret_cast<float4 *>(yo + 16) = make_float4(a1[0], a1[1], a1[2], a1[3]);
        *reinterpret_cast<float4 *>(yo + 20) = make_float4(a1[4], a1[5], a1[6], a1[7]);
        *reinterpret_cast<float4 *>(yo + 32) = make_float4(a2[0], a2[1], a2[2], a2[3]);
        *reinterpret_cast<float4 *>(yo + 36) = make_float4(a2[4], a2[5], a2[6], a2[7]);
    }
}
constexpr int FK = 32;           // keys per LDS tile
constexpr int FKP = 256 + 8;     // K tile row stride (bf16)
constexpr int FVP = FK + 8;      // V^T tile row stride (bf16)
template <int GQ, bool K8, bool V8>
__global__ __launch_bounds__(32 * GQ) void flash_prefill_kernel(const uint16_t *__restrict__ q, QKvCache kv,
                                                                const uint16_t *__restrict__ G,
                                                                uint16_t *__restrict__ out, int rows, int pos0, int nq,
                                                                int nkv, float scale, const int *__restrict__ pt) {
    constexpr int HD = 256, NT = 32 * GQ;
    __shared__ __align__(16) uint16_t ks[FK][FKP];
    __shared__ __align__(16) uint16_t vt[HD][FVP];
    __shared__ __align__(16) uint16_t pl[GQ][16][24];
    __shared__ float kss[K8 ? FK : 1], vss[V8 ? FK : 1];  // per-key scales of the e4m3 tiles
    const int r0 = int(blockIdx.x) * 16, kh = blockIdx.y;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int qh = kh * GQ + wave;
    // Q fragments (A operand): lane (c, h) holds row r0+c, dims ks*16 + 8h .. +8
    uint4 qa[16];
    {
        const int r = min(r0 + c, rows - 1);
        const uint16_t *qr = q + (long(r) * nq + qh) * 2 * HD;
#pragma unroll
        for (int k = 0; k < 16; ++k) qa[k] = *reinterpret_cast<const uint4 *>(qr + k * 16 + 8 * h);
    }
    float m[8], l[8];
    v8f o[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m[i] = -1e30f;
        l[i] = 0.f;
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) o[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    const int last = pos0 + min(r0 + 15, rows - 1);  // last key any row of the tile needs
    const long kst = long(nkv) * HD;
    for (int kt0 = 0; kt0 <= last; kt0 += FK) {
        __syncthreads();
        // K tile [32][256] and V^T tile [256][32] (keys past `last` zero-filled)
        for (int i = threadIdx.x; i < FK * (HD / 8); i += NT) {
            const int key = i / (HD / 8), d8 = (i % (HD / 8)) * 8;
            const int t = kt0 + key;
            uint4 kq = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (d8 == 0) {
                if constexpr (K8) kss[key] = 0.f;
                if constexpr (V8) vss[key] = 0.f;
            }
            if (t <= last) {  // e4m3 caches: dequantised (x scale) into the bf16 tiles
                const long prow = pt ? long(pt[t >> 6]) * 64 + (t & 63) : long(t);
                const long row = prow * kst + long(kh) * HD + d8;
                if constexpr (K8) {  // e4m3 -> bf16 is exact; the scale multiplies S (column = key)
                    float f[8];
                    kvd::ld8<true>(kv.k, row, f);
                    kq = make_uint4(trunc_bf2(f[0], f[1]), trunc_bf2(f[2], f[3]), trunc_bf2(f[4], f[5]), trunc_bf2(f[6], f[7]));
                    if (d8 == 0) kss[key] = kv.ks[prow * nkv + kh];
                } else {
                    kq = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint16_t *>(kv.k) + row);
                }
                if constexpr (V8) {  // exact bf16; the scale multiplies P (row of V^T = key)
                    float f[8];
                    kvd::ld8<true>(kv.v, row, f);
                    vv = make_uint4(trunc_bf2(f[0], f[1]), trunc_bf2(f[2], f[3]), trunc_bf2(f[4], f[5]), trunc_bf2(f[6], f[7]));
                    if (d8 == 0) vss[key] = kv.vs[prow * nkv + kh];
                } else {
                    vv = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint16_t *>(kv.v) + row);
                }
            }
            *reinterpret_cast<uint4 *>(&ks[key][d8]) = kq;
            const uint32_t w4[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                vt[d8 + 2 * e][key] = uint16_t(w4[e]);
                vt[d8 + 2 * e + 1][key] = uint16_t(w4[e] >> 16);
            }
        }
        __syncthreads();
#pragma unroll
        for (int sub = 0; sub < FK / 16; ++sub) {
            const int kb = kt0 + sub * 16;
            if (kb > last) break;  // uniform over the block
            v8f s = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k = 0; k < 16; ++k)
                s = wmma_bf(qa[k], *reinterpret_cast<const uint4 *>(&ks[sub * 16 + c][k * 16 + 8 * h]), s);
            // s[i]: row r0 + 8h + i, key kb + c
            const int key = kb + c;
            float ksl = 1.f, vsl = 1.f;
            if constexpr (K8) ksl = kss[sub * 16 + c];
            if constexpr (V8) vsl = vss[sub * 16 + c];
            float corr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int pos = pos0 + r0 + 8 * h + i;
                float v = key <= pos ? s[i] * (K8 ? ksl * scale : scale) : -1e30f;
                float mx = v;
                mx = fmaxf(mx, __shfl_xor(mx, 1, 32));
                mx = fmaxf(mx, __shfl_xor(mx, 2, 32));
                mx = fmaxf(mx, __shfl_xor(mx, 4, 32));
                mx = fmaxf(mx, __shfl_xor(mx, 8, 32));
                const float mn = fmaxf(m[i], mx);
                corr[i] = __expf(m[i] - mn);
                m[i] = mn;
                const float p = key <= pos ? __expf(v - mn) : 0.f;
                l[i] = l[i] * corr[i] + p;
                pl[wave][8 * h + i][c] = f2bf(V8 ? p * vsl : p);
            }
#pragma unroll
            for (int t = 0; t < 16; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[t][i] *= corr[i];
            __syncthreads();  // P tile visible to the wave's other lanes
            const uint4 pa = *reinterpret_cast<const uint4 *>(&pl[wave][c][8 * h]);
#pragma unroll
            for (int t = 0; t < 16; ++t)
                o[t] = wmma_bf(pa, *reinterpret_cast<const uint4 *>(&vt[t * 16 + c][sub * 16 + 8 * h]), o[t]);
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float lt = l[i];
        lt += __shfl_xor(lt, 1, 32);
        lt += __shfl_xor(lt, 2, 32);
        lt += __shfl_xor(lt, 4, 32);
        lt += __shfl_xor(lt, 8, 32);
        l[i] = 1.0f / lt;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = r0 + 8 * h + i;
        if (r >= rows) continue;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const long idx = long(r) * nq * HD + long(qh) * HD + t * 16 + c;
            const float gt = bf2f(G[idx]);
            out[idx] = f2bf(o[t][i] * l[i] / (1.0f + __expf(-gt)));
        }
    }
}

__device__ __forceinline__ uint4 fp8x8_bf_(uint32_t lo, uint32_t hi) {  // 8 e4m3 -> 8 bf16 (exact)
    float f[8];
    kvd::dec4(lo, f);
    kvd::dec4(hi, f + 4);
    return make_uint4(trunc_bf2(f[0], f[1]), trunc_bf2(f[2], f[3]), trunc_bf2(f[4], f[5]), trunc_bf2(f[6], f[7]));
}
// ------------------------------------------------------------------ flash attention v2 (prefill, split-K, e4m3 K + V)
// grid (row tiles of 16 MT rows, kv head, kv split), block MT x GQ waves: wave (mt, g) = rows r0 + 16 mt ..
// +16 of q head kh * GQ + g. Keys of split sp: [sp * ksplit, (sp + 1) * ksplit) (absolute positions, fixed per
// process), so long-context tails of few rows still fill the GPU. Per 32-key tile (K bf16 [key][dim] and
// V^T bf16 [dim][key] in LDS, e4m3 -> bf16 exact at the fill, next tile prefetched in registers):
//   S^T = K Q^T (bf16 WMMA, A = K tile, B = Q fragments in registers, fp32 accumulators): lane (c, h) gets
//     row c, keys 8h + i -> the softmax of a row is one lane pair (one xor-16 shuffle), and the bf16 P^T
//     packs straight into the B operand of O^T += V^T P^T (no LDS round trip for P).
//   K scale on S, V scale on P (as v1); the o rescale is skipped while no row max of the wave grew (x 1.0).
// A row's bits depend only on its q, its position and the KV: the key tiles of each split are walked from
// the split start in the same 32-key steps whatever the launch, fully masked tiles are exact identities
// (or skipped), splits are merged in index order by flash2_combine_kernel. Rows at positions < ksplit (one
// split) are normalised in place; others leave (m, l, o) partials: part = [rows][nq][nsplit][2] floats, then
// [rows][nq][nsplit][256].
constexpr int F2K = 32;         // keys per tile
constexpr int F2KP = 256 + 8;   // K tile row stride (bf16)
constexpr int F2VP = F2K + 8;   // V^T tile row stride (bf16)
constexpr int F2ITEMS = 768;
    // fill items per tile: 512 K chunks (16 dims of a key) + 256 V chunk pairs
#ifndef F2_AHEAD
#define F2_AHEAD 3
#endif
// scheduling: 16 (LDS read -> WMMA) pairs as F2_AHEAD reads, then (WMMA, read) x (16 - F2_AHEAD), then WMMAs
__device__ __forceinline__ void f2_pipe16() {
#if F2_AHEAD > 0
    __builtin_amdgcn_sched_group_barrier(0x100, F2_AHEAD, 0);
#pragma unroll
    for (int i = 0; i < 16 - F2_AHEAD; ++i) {
        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);
    }
    __builtin_amdgcn_sched_group_barrier(0x008, F2_AHEAD, 0);
#endif
}
__device__ __forceinline__ void fp8x16_bf(uint4 a, uint4 &lo, uint4 &hi) {  // 16 e4m3 -> 16 bf16 (exact)
    lo = fp8x8_bf_(a.x, a.y);
    hi = fp8x8_bf_(a.z, a.w);
}
__host__ __device__ __forceinline__ long f2_oofs(long rows, long nq, long nsplit) {  // o partials offset (64-float aligned)
    return (rows * nq * nsplit * 2 + 63) / 64 * 64;
}
template <int MT, int GQ>
__global__ __launch_bounds__(32 * MT * GQ) void flash2_kernel(const uint16_t *__restrict__ q, QKvCache kv,
                                                              const uint16_t *__restrict__ G, uint16_t *__restrict__ out,
                                                              float *__restrict__ part, int rows, int pos0, int nq,
                                                              int nkv, float scale, const int *__restrict__ pt,
                                                              int ksplit, int nsplit) {
    constexpr int HD = 256, NT = 32 * MT * GQ, NI = (F2ITEMS + NT - 1) / NT;
    __shared__ __align__(16) uint16_t ks[F2K][F2KP];
    __shared__ __align__(16) uint16_t vt[HD][F2VP];
    __shared__ __align__(16) float kss[F2K];
    __shared__ __align__(16) float vss[F2K];
    const int r0 = int(blockIdx.x) * 16 * MT, kh = blockIdx.y, sp = blockIdx.z;
    const int last = pos0 + min(r0 + 16 * MT - 1, rows - 1);  // last key any row of the block needs
    const int t_beg = sp * ksplit;
    if (t_beg > last) return;
    const int t_end = min(last + 1, t_beg + ksplit);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, c = lane & 15, h = lane >> 4;
    const int mt = wave / GQ, qh = kh * GQ + (wave - mt * GQ);
    const int rw0 = r0 + 16 * mt, row = rw0 + c, pos = pos0 + row;
    const int wlast = pos0 + min(rw0 + 15, rows - 1);  // last position of the wave's real rows
    const bool wact = rw0 < rows && wlast >= t_beg;
    uint4 qa[16];
    {
        const uint16_t *qr = q + (long(min(row, rows - 1)) * nq + qh) * 2 * HD + 8 * h;
#pragma unroll
        for (int k = 0; k < 16; ++k) qa[k] = *reinterpret_cast<const uint4 *>(qr + k * 16);
    }
    const long kst = long(nkv) * HD;
    const uint8_t *K8 = reinterpret_cast<const uint8_t *>(kv.k) + long(kh) * HD;
    const uint8_t *V8 = reinterpret_cast<const uint8_t *>(kv.v) + long(kh) * HD;
    // fill items (wave-uniform kind): it < 512: K chunk (key it >> 4, dims 16 (it & 15) ..); else V pair
    // (keys 2 kp, 2 kp + 1 with kp = (it - 512) & 15, dims 16 ((it - 512) >> 4) ..); scales: threads 0..63
    float m_r = -1e30f, l_r = 0.f;  // row c (both lane halves hold the same m)
    v8f o[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) o[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    for (int kt0 = t_beg; kt0 < t_end; kt0 += F2K) {
        uint4 pa[NI], pb[NI];
        float sc_ = 0.f;
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int it = tid + j * NT;
            pa[j] = pb[j] = make_uint4(0, 0, 0, 0);
            if (it < 512) {
                const int t = kt0 + (it >> 4);
                if (t < t_end) {
                    const long pr = pt ? long(pt[t >> 6]) * 64 + (t & 63) : long(t);
                    pa[j] = *reinterpret_cast<const uint4 *>(K8 + pr * kst + 16 * (it & 15));
                }
            } else if (it < F2ITEMS) {
                const int pi = it - 512, t = kt0 + 2 * (pi & 15), dc = pi >> 4;
                if (t < t_end) {
                    const long pr = pt ? long(pt[t >> 6]) * 64 + (t & 63) : long(t);
                    pa[j] = *reinterpret_cast<const uint4 *>(V8 + pr * kst + 16 * dc);
                }
                if (t + 1 < t_end) {
                    const long pr = pt ? long(pt[(t + 1) >> 6]) * 64 + ((t + 1) & 63) : long(t + 1);
                    pb[j] = *reinterpret_cast<const uint4 *>(V8 + pr * kst + 16 * dc);
                }
            }
        }
        if (tid < 2 * F2K) {
            const int t = kt0 + (tid & (F2K - 1));
            if (t < t_end) {
                const long pr = pt ? long(pt[t >> 6]) * 64 + (t & 63) : long(t);
                sc_ = tid < F2K ? kv.ks[pr * nkv + kh] : kv.vs[pr * nkv + kh];
            }
        }
        __syncthreads();  // previous tile consumed
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int it = tid + j * NT;
            if (it < 512) {
                const int key = it >> 4, dc = it & 15;
                uint4 lo, hi;
                fp8x16_bf(pa[j], lo, hi);
                *reinterpret_cast<uint4 *>(&ks[key][16 * dc]) = lo;
                *reinterpret_cast<uint4 *>(&ks[key][16 * dc + 8]) = hi;
            } else if (it < F2ITEMS) {
                const int pi = it - 512, kp = pi & 15, dc = pi >> 4;
                const uint32_t wa[4] = {pa[j].x, pa[j].y, pa[j].z, pa[j].w}, wb[4] = {pb[j].x, pb[j].y, pb[j].z, pb[j].w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float fa[4], fb[4];
                    kvd::dec4(wa[w], fa);
                    kvd::dec4(wb[w], fb);
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        *reinterpret_cast<uint32_t *>(&vt[16 * dc + 4 * w + e][2 * kp]) = trunc_bf2(fa[e], fb[e]);
                }
            }
        }
        if (tid < F2K) kss[tid] = sc_;
        else if (tid < 2 * F2K) vss[tid - F2K] = sc_;
        __syncthreads();
        if (!wact || kt0 > wlast) continue;  // wave-uniform: no key of this tile is visible to its rows
        // per 16-key subtile: S^T (16 WMMA), softmax of the lane's row over its 8 keys + the lane pair,
        // O^T += V^T P^T (16 WMMA)
#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int kb = kt0 + 16 * sub;
            if (kb > wlast) break;  // wave-uniform
            v8f s = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k = 0; k < 16; ++k)
                s = wmma_bf(*reinterpret_cast<const uint4 *>(&ks[sub * 16 + c][k * 16 + 8 * h]), qa[k], s);
            f2_pipe16();  // LDS fragment reads at most F2_AHEAD ahead of the WMMAs (256-VGPR budget)
            // s[i]: key kb + 8h + i, row c
            const bool diag = kb + 15 > pos0 + rw0;  // some key of the subtile is past some row of the wave
            const float4 k0 = *reinterpret_cast<const float4 *>(&kss[sub * 16 + 8 * h]);
            const float4 k1 = *reinterpret_cast<const float4 *>(&kss[sub * 16 + 8 * h + 4]);
            const float kf[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
            float mx = -1e30f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = s[i] * (kf[i] * scale);
                if (diag && kb + 8 * h + i > pos) v = -1e30f;
                s[i] = v;
                mx = fmaxf(mx, v);
            }
            mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
            const float mn = fmaxf(m_r, mx);
            const float corr = __expf(m_r - mn);
            m_r = mn;
            const float4 v0 = *reinterpret_cast<const float4 *>(&vss[sub * 16 + 8 * h]);
            const float4 v1 = *reinterpret_cast<const float4 *>(&vss[sub * 16 + 8 * h + 4]);
            const float vf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            float ps = 0.f;
            uint32_t pw[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p0 = s[2 * e] > -1e29f ? __expf(s[2 * e] - mn) : 0.f;
                const float p1 = s[2 * e + 1] > -1e29f ? __expf(s[2 * e + 1] - mn) : 0.f;
                ps += p0;
                ps += p1;
                pw[e] = uint32_t(f2bf(p0 * vf[2 * e])) | (uint32_t(f2bf(p1 * vf[2 * e + 1])) << 16);
            }
            const uint4 pp = make_uint4(pw[0], pw[1], pw[2], pw[3]);
            l_r = l_r * corr + ps;
            if (__any(corr != 1.f)) {  // x 1.0 is exact: skipping it changes no bit
#pragma unroll
                for (int t = 0; t < 16; ++t)
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[t][i] *= corr;
            }
#pragma unroll
            for (int t = 0; t < 16; ++t)
                o[t] = wmma_bf(*reinterpret_cast<const uint4 *>(&vt[t * 16 + c][sub * 16 + 8 * h]), pp, o[t]);
            f2_pipe16();
        }
    }
    if (!wact || row >= rows || pos < t_beg) return;
    const float lt = l_r + __shfl_xor(l_r, 16, 32);
    // o[t][i]: row, dim 16 t + 8h + i
    if (pos < ksplit) {  // one split: final output here
        const float inv = 1.0f / lt;
        const long base = long(row) * nq * HD + long(qh) * HD + 8 * h;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint4 gv = *reinterpret_cast<const uint4 *>(G + base + 16 * t);
            const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
            uint32_t ow[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float g0 = bf2f(uint16_t(gw[e])), g1 = bf2f(uint16_t(gw[e] >> 16));
                ow[e] = uint32_t(f2bf(o[t][2 * e] * inv / (1.0f + __expf(-g0)))) |
                        (uint32_t(f2bf(o[t][2 * e + 1] * inv / (1.0f + __expf(-g1)))) << 16);
            }
            *reinterpret_cast<uint4 *>(out + base + 16 * t) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }
    const long e = (long(row) * nq + qh) * nsplit + sp;
    if (h == 0) {
        part[2 * e] = m_r;
        part[2 * e + 1] = lt;
    }
    float *po = part + f2_oofs(rows, nq, nsplit) + e * HD + 8 * h;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        *reinterpret_cast<float4 *>(po + 16 * t) = make_float4(o[t][0], o[t][1], o[t][2], o[t][3]);
        *reinterpret_cast<float4 *>(po + 16 * t + 4) = make_float4(o[t][4], o[t][5], o[t][6], o[t][7]);
    }
}
// merge the splits 0 .. pos / ksplit of every row at a position >= ksplit (index order), gate, bf16
__global__ __launch_bounds__(256) void flash2_combine_kernel(const float *__restrict__ part, int nsplit,
                                                             const uint16_t *__restrict__ G, uint16_t *__restrict__ out,
                                                             int rows, int pos0, int nq, int ksplit) {
    const int r = blockIdx.x, qh = blockIdx.y, d = threadIdx.x;
    const int pos = pos0 + r;
    if (pos < ksplit) return;
    const int ns = pos / ksplit + 1;
    const long e0 = (long(r) * nq + qh) * nsplit;
    const float *ml = part + 2 * e0;
    const float *po = part + f2_oofs(rows, nq, nsplit) + e0 * 256 + d;
    float M = -1e30f;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, ml[2 * s]);
    float L = 0.f, O = 0.f;
    for (int s = 0; s < ns; ++s) {
        const float w = __expf(ml[2 * s] - M);
        L += ml[2 * s + 1] * w;
        O += po[long(s) * 256] * w;
    }
    const long idx = (long(r) * nq + qh) * 256 + d;
    out[idx] = f2bf(O / L / (1.0f + __expf(-bf2f(G[idx]))));
}

// ------------------------------------------------------------------ flash attention v3 (prefill, split-K, FP8 WMMA)
// flash2 with S^T = K Q^T on v_wmma_f32_16x16x16_fp8_fp8: Q quantised in registers to e4m3 with one dynamic
// scale per (row, q head) (amax / 448), K tile e4m3 straight from the cache into LDS (no decode); q scale *
// K scale * softmax scale applied to S in fp32. PV8: O^T += V^T P^T on fp8 WMMA too: V^T e4m3 in LDS (4-key
// dword transpose at the fill), P^T = e4m3(p * V scale[key] * U) with U a per-row power of two, lowered
// whenever a value of the row would pass 448 (o scaled by the same power of two: exact), so the row's largest
// p * vs land in (224, 448]. !PV8: P^T bf16 and V^T bf16 (flash2 numerics for PV).
// 32-key tile per step, both 16-key WMMA groups before one softmax step: lane half h owns keys 16h .. 16h+15
// of the tile (WMMA group g: A row 8h' + i <-> key 16h' + 8g + i), so the P^T B operands are the lane's own
// values and one 16-byte V^T read feeds both PV WMMAs of a dim tile. Split / invariance contract and partial
// layout as flash2 (a row's bits depend on its q, position, the KV and ksplit only).
constexpr int F3KP = 256 + 16;  // K tile row stride (bytes)
__device__ __forceinline__ uint32_t f3_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
    return __builtin_amdgcn_perm(hi, lo, sel);
}
template <int MT, int GQ, bool PV8, int KT>
__global__ __launch_bounds__(32 * MT * GQ) void flash3_kernel(const uint16_t *__restrict__ q, QKvCache kv,
                                                              const uint16_t *__restrict__ G, uint16_t *__restrict__ out,
                                                              float *__restrict__ part, int rows, int pos0, int nq,
                                                              int nkv, float scale, const int *__restrict__ pt,
                                                              int ksplit, int nsplit) {
    // fill items (4 x 16-byte loads each): it < 128: K key it >> 2, bytes 64 (it & 3) ..; it < 256: V keys
    // 4 kq .. + 4 (kq = (it - 128) & 7), dims 16 dc .. + 16 (dc = (it - 128) >> 3); scales: threads 0 .. 63
    // KT keys per LDS tile (32 | 64: one fill + 2 barriers per KT keys), computed in 32-key steps
    constexpr int HD = 256, NT = 32 * MT * GQ, NIT = 8 * KT, NI = (NIT + NT - 1) / NT, KQ = KT / 4;
    static_assert(KT == 32 || KT == 64, "flash3: 32 / 64-key tiles");
    static_assert(NT >= 2 * KT, "flash3: scale loads need 2 KT threads");
    __shared__ __align__(16) uint8_t ks[KT][F3KP];
    __shared__ __align__(16) uint8_t vt8[PV8 ? HD : 1][KT + 16];
    __shared__ __align__(16) uint16_t vtb[PV8 ? 1 : HD][KT + 8];
    __shared__ __align__(16) float kss[KT];
    __shared__ __align__(16) float vss[KT];
    const int r0 = int(blockIdx.x) * 16 * MT, kh = blockIdx.y, sp = blockIdx.z;
    const int last = pos0 + min(r0 + 16 * MT - 1, rows - 1);
    const int t_beg = sp * ksplit;
    if (t_beg > last) return;
    const int t_end = min(last + 1, t_beg + ksplit);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, c = lane & 15, h = lane >> 4;
    const int mt = wave / GQ, qh = kh * GQ + (wave - mt * GQ);
    const int rw0 = r0 + 16 * mt, row = rw0 + c, pos = pos0 + row;
    const int wlast = pos0 + min(rw0 + 15, rows - 1);
    const bool wact = rw0 < rows && wlast >= t_beg;
    // Q -> e4m3: qa[j] = dims 32 j + 16 h .. + 16 (bytes 0..7: WMMA 2j, 8..15: WMMA 2j + 1; the K fragments
    // read the same dims), qs = q scale * softmax scale
    uint4 qa[8];
    float qs;
    {
        const uint16_t *qr = q + (long(min(row, rows - 1)) * nq + qh) * 2 * HD + 16 * h;
        float am = 0.f;
        uint4 raw[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            raw[2 * j] = *reinterpret_cast<const uint4 *>(qr + 32 * j);
            raw[2 * j + 1] = *reinterpret_cast<const uint4 *>(qr + 32 * j + 8);
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t w[4] = {raw[k].x, raw[k].y, raw[k].z, raw[k].w};
#pragma unroll
            for (int e = 0; e < 4; ++e) am = fmaxf(am, fmaxf(fabsf(bf2f(uint16_t(w[e]))), fabsf(bf2f(uint16_t(w[e] >> 16)))));
        }
        am = fmaxf(am, __shfl_xor(am, 16, 32));
        const float inv = am > 0.f ? 448.f / am : 0.f;
        qs = am * (1.f / 448.f) * scale;
        uint32_t pw[32];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t w[4] = {raw[k].x, raw[k].y, raw[k].z, raw[k].w};
#pragma unroll
            for (int e = 0; e < 2; ++e)
                pw[2 * k + e] = pack_fp8x4(bf2f(uint16_t(w[2 * e])) * inv, bf2f(uint16_t(w[2 * e] >> 16)) * inv,
                                           bf2f(uint16_t(w[2 * e + 1])) * inv, bf2f(uint16_t(w[2 * e + 1] >> 16)) * inv);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) qa[j] = make_uint4(pw[4 * j], pw[4 * j + 1], pw[4 * j + 2], pw[4 * j + 3]);
    }
    const long kst = long(nkv) * HD;
    const uint8_t *K8 = reinterpret_cast<const uint8_t *>(kv.k) + long(kh) * HD;
    const uint8_t *V8 = reinterpret_cast<const uint8_t *>(kv.v) + long(kh) * HD;
    float m_r = -1e30f, l_r = 0.f, U = 0x1p32f;
    v8f o[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) o[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    const int kr = 16 * (c >> 3) + (c & 7);  // A row c of WMMA group 0 -> tile key (group 1: + 8)
    for (int kt0 = t_beg; kt0 < t_end; kt0 += KT) {
        uint4 pa[NI][4];
        float sc_ = 0.f;
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int it = tid + j * NT;
#pragma unroll
            for (int e = 0; e < 4; ++e) pa[j][e] = make_uint4(0, 0, 0, 0);
            if (it < 4 * KT) {
                const int t = kt0 + (it >> 2);
                if (t < t_end) {
                    const long pr = pt ? long(pt[t >> 6]) * 64 + (t & 63) : long(t);
                    const uint4 *src = reinterpret_cast<const uint4 *>(K8 + pr * kst + 64 * (it & 3));
#pragma unroll
                    for (int e = 0; e < 4; ++e) pa[j][e] = src[e];
                }
            } else if (it < NIT) {
                const int vi = it - 4 * KT, kq = vi % KQ, dc = vi / KQ;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int t = kt0 + 4 * kq + e;
                    if (t < t_end) {
                        const long pr = pt ? long(pt[t >> 6]) * 64 + (t & 63) : long(t);
                        pa[j][e] = *reinterpret_cast<const uint4 *>(V8 + pr * kst + 16 * dc);
                    }
                }
            }
        }
        if (tid < 2 * KT) {
            const int t = kt0 + (tid & (KT - 1));
            if (t < t_end) {
                const long pr = pt ? long(pt[t >> 6]) * 64 + (t & 63) : long(t);
                sc_ = tid < KT ? kv.ks[pr * nkv + kh] : kv.vs[pr * nkv + kh];
            }
        }
        __syncthreads();  // previous tile consumed
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int it = tid + j * NT;
            if (it < 4 * KT) {
#pragma unroll
                for (int e = 0; e < 4; ++e) *reinterpret_cast<uint4 *>(&ks[it >> 2][64 * (it & 3) + 16 * e]) = pa[j][e];
            } else if (it < NIT) {
                const int vi = it - 4 * KT, kq = vi % KQ, dc = vi / KQ;
                const uint32_t w[4][4] = {{pa[j][0].x, pa[j][0].y, pa[j][0].z, pa[j][0].w},
                                          {pa[j][1].x, pa[j][1].y, pa[j][1].z, pa[j][1].w},
                                          {pa[j][2].x, pa[j][2].y, pa[j][2].z, pa[j][2].w},
                                          {pa[j][3].x, pa[j][3].y, pa[j][3].z, pa[j][3].w}};
#pragma unroll
                for (int e = 0; e < 4; ++e) {  // dims 16 dc + 4 e .. + 4 of keys 4 kq .. + 4
                    if constexpr (PV8) {
                        const uint32_t t0 = f3_perm(w[1][e], w[0][e], 0x05010400u), t1 = f3_perm(w[1][e], w[0][e], 0x07030602u);
                        const uint32_t u0 = f3_perm(w[3][e], w[2][e], 0x05010400u), u1 = f3_perm(w[3][e], w[2][e], 0x07030602u);
                        *reinterpret_cast<uint32_t *>(&vt8[16 * dc + 4 * e + 0][4 * kq]) = f3_perm(u0, t0, 0x05040100u);
                        *reinterpret_cast<uint32_t *>(&vt8[16 * dc + 4 * e + 1][4 * kq]) = f3_perm(u0, t0, 0x07060302u);
                        *reinterpret_cast<uint32_t *>(&vt8[16 * dc + 4 * e + 2][4 * kq]) = f3_perm(u1, t1, 0x05040100u);
                        *reinterpret_cast<uint32_t *>(&vt8[16 * dc + 4 * e + 3][4 * kq]) = f3_perm(u1, t1, 0x07060302u);
                    } else {
                        float f[4][4];
#pragma unroll
                        for (int k = 0; k < 4; ++k) kvd::dec4(w[k][e], f[k]);
#pragma unroll
                        for (int b = 0; b < 4; ++b)
                            *reinterpret_cast<uint2 *>(&vtb[16 * dc + 4 * e + b][4 * kq]) =
                                make_uint2(trunc_bf2(f[0][b], f[1][b]), trunc_bf2(f[2][b], f[3][b]));
                    }
                }
            }
        }
        if (tid < KT) kss[tid] = sc_;
        else if (tid < 2 * KT) vss[tid - KT] = sc_;
        __syncthreads();
#pragma unroll 1
        for (int hf = 0; hf < KT / 32; ++hf) {
        const int kb = kt0 + 32 * hf, kr2 = kr + 32 * hf;
        if (!wact || kb > wlast) break;  // wave-uniform
        v8f s0 = v8f{0, 0, 0, 0, 0, 0, 0, 0}, s1 = s0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint4 a0 = *reinterpret_cast<const uint4 *>(&ks[kr2][32 * j + 16 * h]);
            const uint4 a1 = *reinterpret_cast<const uint4 *>(&ks[kr2 + 8][32 * j + 16 * h]);
            s0 = wmma8(a0.x, a0.y, qa[j].x, qa[j].y, s0);
            s1 = wmma8(a1.x, a1.y, qa[j].x, qa[j].y, s1);
            s0 = wmma8(a0.z, a0.w, qa[j].z, qa[j].w, s0);
            s1 = wmma8(a1.z, a1.w, qa[j].z, qa[j].w, s1);
        }
        // s0[i]: key kb + 16h + i, s1[i]: key kb + 16h + 8 + i (row c)
        const bool diag = kb + 31 > pos0 + rw0;
        float v[16], kf[16], vf[16];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float4 a = *reinterpret_cast<const float4 *>(&kss[32 * hf + 16 * h + 4 * e]);
            const float4 b = *reinterpret_cast<const float4 *>(&vss[32 * hf + 16 * h + 4 * e]);
            kf[4 * e] = a.x, kf[4 * e + 1] = a.y, kf[4 * e + 2] = a.z, kf[4 * e + 3] = a.w;
            vf[4 * e] = b.x, vf[4 * e + 1] = b.y, vf[4 * e + 2] = b.z, vf[4 * e + 3] = b.w;
        }
        float mx = -1e30f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float x = (i < 8 ? s0[i] : s1[i - 8]) * (kf[i] * qs);
            if (diag && kb + 16 * h + i > pos) x = -1e30f;
            v[i] = x;
            mx = fmaxf(mx, x);
        }
        mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
        const float mn = fmaxf(m_r, mx);
        float f = __expf(m_r - mn);
        m_r = mn;
        float ps = 0.f, xm = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float p = v[i] > -1e29f ? __expf(v[i] - mn) : 0.f;
            ps += p;
            v[i] = p * vf[i];
            xm = fmaxf(xm, v[i]);
        }
        l_r = l_r * f + ps;
        if constexpr (PV8) {
            xm = fmaxf(xm, __shfl_xor(xm, 16, 32));
            if (xm * U > 448.f) {  // lower U by 2^e: (xm * U) * 2^-e < 448; o follows (exact)
                int ex;
                frexpf(xm * U * (1.f / 448.f), &ex);
                U = ldexpf(U, -ex);
                f = ldexpf(f, -ex);
            }
        }
        if (__any(f != 1.f)) {  // x 1.0 is exact: skipping it changes no bit
#pragma unroll
            for (int t = 0; t < 16; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[t][i] *= f;
        }
        if constexpr (PV8) {
            uint32_t pw[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) pw[e] = pack_fp8x4(v[4 * e] * U, v[4 * e + 1] * U, v[4 * e + 2] * U, v[4 * e + 3] * U);
#pragma unroll
            for (int t0 = 0; t0 < 16; t0 += 4) {
                uint4 a[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) a[u] = *reinterpret_cast<const uint4 *>(&vt8[(t0 + u) * 16 + c][32 * hf + 16 * h]);
#pragma unroll
                for (int u = 0; u < 4; ++u) o[t0 + u] = wmma8(a[u].x, a[u].y, pw[0], pw[1], o[t0 + u]);
#pragma unroll
                for (int u = 0; u < 4; ++u) o[t0 + u] = wmma8(a[u].z, a[u].w, pw[2], pw[3], o[t0 + u]);
            }
        } else {
            uint32_t pw[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) pw[e] = uint32_t(f2bf(v[2 * e])) | (uint32_t(f2bf(v[2 * e + 1])) << 16);
            const uint4 p0 = make_uint4(pw[0], pw[1], pw[2], pw[3]), p1 = make_uint4(pw[4], pw[5], pw[6], pw[7]);
#pragma unroll
            for (int t0 = 0; t0 < 16; t0 += 4) {
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    o[t0 + u] = wmma_bf(*reinterpret_cast<const uint4 *>(&vtb[(t0 + u) * 16 + c][32 * hf + 16 * h]), p0, o[t0 + u]);
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    o[t0 + u] = wmma_bf(*reinterpret_cast<const uint4 *>(&vtb[(t0 + u) * 16 + c][32 * hf + 16 * h + 8]), p1, o[t0 + u]);
            }
        }
        }  // hf
    }
    if (!wact || row >= rows || pos < t_beg) return;
    const float lt = l_r + __shfl_xor(l_r, 16, 32);
    const float ui = PV8 ? 1.0f / U : 1.0f;  // power of two: exact
    if (pos < ksplit) {
        const float inv = 1.0f / lt;
        const long base = long(row) * nq * HD + long(qh) * HD + 8 * h;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const uint4 gv = *reinterpret_cast<const uint4 *>(G + base + 16 * t);
            const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
            uint32_t ow[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float g0 = bf2f(uint16_t(gw[e])), g1 = bf2f(uint16_t(gw[e] >> 16));
                ow[e] = uint32_t(f2bf(o[t][2 * e] * ui * inv / (1.0f + __expf(-g0)))) |
                        (uint32_t(f2bf(o[t][2 * e + 1] * ui * inv / (1.0f + __expf(-g1)))) << 16);
            }
            *reinterpret_cast<uint4 *>(out + base + 16 * t) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }
    const long e = (long(row) * nq + qh) * nsplit + sp;
    if (h == 0) {
        part[2 * e] = m_r;
        part[2 * e + 1] = lt;
    }
    float *po = part + f2_oofs(rows, nq, nsplit) + e * HD + 8 * h;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        *reinterpret_cast<float4 *>(po + 16 * t) = make_float4(o[t][0] * ui, o[t][1] * ui, o[t][2] * ui, o[t][3] * ui);
        *reinterpret_cast<float4 *>(po + 16 * t + 4) = make_float4(o[t][4] * ui, o[t][5] * ui, o[t][6] * ui, o[t][7] * ui);
    }
}

// ------------------------------------------------------------------ decode attention, KV read once per sequence
// grid (maxsplit, nkv, B / T), block 256 (8 waves): block = (split of asplit keys, kv head, sequence).
// The sequence's T rows (consecutive positions, rows s*T + j) x GQ q heads = NR <= 32 query vectors
// (r = j * GQ + g) as MT 16-row tiles share every K/V tile. Per DK-key step:
//   S = Q K^T: bf16 WMMA (e4m3 K -> bf16 exact, Q bf16, fp32 accumulators); wave (mt = w / 4, kt = w % 4)
//     owns 16 keys, K straight from global (lane half h holds dims 128h.. of its key: 8 x 16-byte loads);
//     scale, K scale and the per-row length mask (key < len_j) applied in fp32.
//   online softmax per row in fp32 (8 threads per row, 8 keys each); P = bf16(p * V scale).
//   O += P V: bf16 WMMA, V^T e4m3 tile in LDS (decoded at the fragment read), fp32 accumulators.
// The next step's K / V loads are issued before the softmax / PV of the current one. Every value of a
// row depends only on its q, its length and the KV (fully masked keys / steps are exact identities),
// not on T, NR or the tile slot: T rows of one sequence == T one-row launches, bit for bit.
constexpr int DK = 64;       // keys per step (one 64-token page: DK | ASPLIT)
constexpr int VTP = DK + 8;  // V^T LDS row stride (bytes)
constexpr int SSP = DK + 4;  // S LDS row stride (floats)
constexpr int SPP = DK + 8;  // P LDS row stride (bf16)
__device__ __forceinline__ uint4 fp8x8_bf(uint32_t lo, uint32_t hi) {  // 8 e4m3 -> 8 bf16 (exact)
    float f[8];
    kvd::dec4(lo, f);
    kvd::dec4(hi, f + 4);
    return make_uint4(trunc_bf2(f[0], f[1]), trunc_bf2(f[2], f[3]), trunc_bf2(f[4], f[5]), trunc_bf2(f[6], f[7]));
}
template <int MT>
__global__ __launch_bounds__(256) void attn_bt_kernel(const uint16_t *__restrict__ q, QKvCache kv,
                                                      const int *__restrict__ meta, int bmax, int T, int GQ,
                                                      const int *__restrict__ ptab, int maxpages, int nq, int nkv,
                                                      int maxsplit, int asplit, float scale, float *__restrict__ pml,
                                                      float *__restrict__ pacc, const int *__restrict__ grp) {
    constexpr int HD = 256, NT = MT == 1 ? 2 : 4;  // NT: d tiles per wave in the PV phase
    const int split = blockIdx.x, kh = blockIdx.y;
    int b0 = int(blockIdx.z) * T;
    if (grp) {  // variable groups: grp[z] = first row | rows << 16 (0: none); rows * GQ <= 16 * MT
        const int d = grp[blockIdx.z];
        T = d >> 16;
        b0 = d & 0xffff;
        if (T == 0) return;
    }
    const int NR = T * GQ;
    int lenmax = 0;
    for (int j = 0; j < T; ++j) lenmax = max(lenmax, meta[2 * bmax + b0 + j] + 1);
    const int t_beg = split * asplit;
    if (t_beg >= lenmax) return;
    const int t_end = min(lenmax, t_beg + asplit);
    __shared__ int slen[32];
    __shared__ __align__(16) uint8_t vt[HD][VTP];
    __shared__ float ss[MT * 16][SSP];
    __shared__ __align__(16) uint16_t sp[MT * 16][SPP];
    __shared__ float scorr[MT * 16], svs[DK];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, c = lane & 15, h = lane >> 4;
    if (tid < T) slen[tid] = meta[2 * bmax + b0 + tid] + 1;
    const int *pt = ptab + long(meta[bmax + b0]) * maxpages;
    const long kst = long(nkv) * HD;
    const uint8_t *K = reinterpret_cast<const uint8_t *>(kv.k) + long(kh) * HD;
    const uint8_t *V = reinterpret_cast<const uint8_t *>(kv.v) + long(kh) * HD;
    // S role
    const int smt = wave >> 2, kt = wave & 3;
    const bool s_on = smt < MT;
    uint4 qa[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) qa[k] = make_uint4(0, 0, 0, 0);
    if (s_on) {
        const int r = smt * 16 + c;
        if (r < NR) {
            const int j = r / GQ, g = r - j * GQ;
            const uint16_t *qr = q + (long(b0 + j) * nq + kh * GQ + g) * HD + 128 * h;
#pragma unroll
            for (int k = 0; k < 16; ++k) qa[k] = *reinterpret_cast<const uint4 *>(qr + 8 * k);
        }
    }
    // V-load role: thread (quad = tid / 16: keys 4 quad .. +4, dch = tid % 16: dims 16 dch .. +16)
    const int quad = tid >> 4, dch = tid & 15;
    uint4 kr[8], vr[4];
    float ksc = 0.f, vsr = 0.f;
    auto load = [&](int k0) {  // k0: multiple of DK (one page)
        const long prow0 = long(pt[k0 >> 6]) * 64;
        if (s_on) {
            const int t = k0 + kt * 16 + c;
            if (t < t_end) {
                const long prow = prow0 + (t & 63);
                const uint4 *src = reinterpret_cast<const uint4 *>(K + prow * kst + 128 * h);
#pragma unroll
                for (int i = 0; i < 8; ++i) kr[i] = src[i];
                ksc = kv.ks[prow * nkv + kh];
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) kr[i] = make_uint4(0, 0, 0, 0);
                ksc = 0.f;
            }
        }
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
            const int t = k0 + 4 * quad + kq;
            vr[kq] = t < t_end ? *reinterpret_cast<const uint4 *>(V + (prow0 + (t & 63)) * kst + 16 * dch)
                               : make_uint4(0, 0, 0, 0);
        }
        if (tid < DK) {
            const int t = k0 + tid;
            vsr = t < t_end ? kv.vs[(prow0 + (t & 63)) * nkv + kh] : 0.f;
        }
    };
    // softmax role: row sr = tid / 8, keys 8 sq .. +8
    const int sr = tid >> 3, sq = tid & 7;
    float m_r = -1e30f, l_r = 0.f;
    // PV role: m tile pmt, d tiles pd0 .. +NT
    const int pmt = MT == 1 ? 0 : wave >> 2, pd0 = MT == 1 ? wave * 2 : (wave & 3) * 4;
    v8f o[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) o[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    load(t_beg);
    __syncthreads();  // slen
    for (int k0 = t_beg; k0 < t_end; k0 += DK) {
        // V tile -> V^T LDS (4 keys x 4 bytes -> one dword per dim)
        {
            const uint32_t w[4][4] = {{vr[0].x, vr[0].y, vr[0].z, vr[0].w},
                                      {vr[1].x, vr[1].y, vr[1].z, vr[1].w},
                                      {vr[2].x, vr[2].y, vr[2].z, vr[2].w},
                                      {vr[3].x, vr[3].y, vr[3].z, vr[3].w}};
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int bb = 0; bb < 4; ++bb) {
                    const int sh = 8 * bb;
                    const uint32_t x = ((w[0][e] >> sh) & 0xffu) | (((w[1][e] >> sh) & 0xffu) << 8) |
                                       (((w[2][e] >> sh) & 0xffu) << 16) | (((w[3][e] >> sh) & 0xffu) << 24);
                    *reinterpret_cast<uint32_t *>(&vt[16 * dch + 4 * e + bb][4 * quad]) = x;
                }
            if (tid < DK) svs[tid] = vsr;
        }
        if (s_on) {
            v8f s = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const uint4 kk = kr[k >> 1];
                s = wmma_bf(qa[k], (k & 1) ? fp8x8_bf(kk.z, kk.w) : fp8x8_bf(kk.x, kk.y), s);
            }
            // s[i]: row smt*16 + 8h + i, key k0 + kt*16 + c
            const int t = k0 + kt * 16 + c;
            const float f = ksc * scale;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = smt * 16 + 8 * h + i;
                const bool ok = rr < NR && t < slen[rr / GQ];
                ss[rr][kt * 16 + c] = ok ? s[i] * f : -1e30f;
            }
        }
        if (k0 + DK < t_end) load(k0 + DK);
        __syncthreads();
        if (sr < MT * 16) {
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = ss[sr][8 * sq + e];
            float mx = v[0];
#pragma unroll
            for (int e = 1; e < 8; ++e) mx = fmaxf(mx, v[e]);
            mx = fmaxf(mx, __shfl_xor(mx, 1, 32));
            mx = fmaxf(mx, __shfl_xor(mx, 2, 32));
            mx = fmaxf(mx, __shfl_xor(mx, 4, 32));
            const float mn = fmaxf(m_r, mx);
            const float corr = __expf(m_r - mn);
            m_r = mn;
            float ps = 0.f;
            uint16_t pb[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p = v[e] > -1e29f ? __expf(v[e] - mn) : 0.f;
                ps += p;
                pb[e] = f2bf(p * svs[8 * sq + e]);
            }
            ps += __shfl_xor(ps, 1, 32);
            ps += __shfl_xor(ps, 2, 32);
            ps += __shfl_xor(ps, 4, 32);
            l_r = l_r * corr + ps;
            *reinterpret_cast<uint4 *>(&sp[sr][8 * sq]) =
                make_uint4(pb[0] | (uint32_t(pb[1]) << 16), pb[2] | (uint32_t(pb[3]) << 16),
                           pb[4] | (uint32_t(pb[5]) << 16), pb[6] | (uint32_t(pb[7]) << 16));
            if (sq == 0) scorr[sr] = corr;
        }
        __syncthreads();
        {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float cr = scorr[pmt * 16 + 8 * h + i];
#pragma unroll
                for (int t = 0; t < NT; ++t) o[t][i] *= cr;
            }
#pragma unroll
            for (int kk = 0; kk < DK / 16; ++kk) {
                const uint4 pa = *reinterpret_cast<const uint4 *>(&sp[pmt * 16 + c][kk * 16 + 8 * h]);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint2 vv = *reinterpret_cast<const uint2 *>(&vt[(pd0 + t) * 16 + c][kk * 16 + 8 * h]);
                    o[t] = wmma_bf(pa, fp8x8_bf(vv.x, vv.y), o[t]);
                }
            }
        }
        __syncthreads();
    }
    if (sr < NR && sq == 0) {
        const int j = sr / GQ, g = sr - j * GQ;
        if (t_beg < slen[j]) {
            const long e = (long(b0 + j) * nq + kh * GQ + g) * maxsplit + split;
            pml[2 * e] = m_r;
            pml[2 * e + 1] = l_r;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = pmt * 16 + 8 * h + i;
        if (rr >= NR) continue;
        const int j = rr / GQ, g = rr - j * GQ;
        if (t_beg >= slen[j]) continue;
        const long e = (long(b0 + j) * nq + kh * GQ + g) * maxsplit + split;
#pragma unroll
        for (int t = 0; t < NT; ++t) pacc[e * HD + (pd0 + t) * 16 + c] = o[t][i];
    }
}
}  // namespace

// decode attention entry (see attn_b_kernel / attn_bt_kernel): rows grouped by sequence (T rows each)
// when the cache is e4m3 K + V; QWEN_ATTN_V1 (or q_attn_b_impl(1)): the per-row fp32 kernel
static int g_attn_impl = std::getenv("QWEN_ATTN_V1") ? 1 : 0;
// split 1024: fewer partials (the T x GQ x 1 KB of fp32 partials per block + the combine re-read cost
// ~10% of the KV bytes at 512); 512 / 256 only win for short contexts at B = 1 (micro-bench as_attn_bench2.log)
constexpr int ASPLIT_BT = 1024;
static int g_attn_split = std::getenv("QWEN_ATTN_SPLIT") ? std::atoi(std::getenv("QWEN_ATTN_SPLIT")) : ASPLIT_BT;
void q_attn_b_impl(int v) { g_attn_impl = v; }
void q_attn_b_split(int s) { g_attn_split = s; }
void q_attn_bt(const uint16_t *q, const QKvCache &kv, const uint16_t *G, uint16_t *out, const int *meta, int bmax, int B,
               int T, const int *ptab, int maxpages, int nq, int nkv, int max_context, float scale, float *scratch,
               hipStream_t st, const int *grp1, const int *grp2, int ngrp) {
    const int g = nq / nkv;
    if (g_attn_impl == 1 || !kv.k8() || !kv.v8() || g > 32 || g * nkv != nq) {
        q_attn_b_v1(q, kv, G, out, meta, bmax, B, ptab, maxpages, nq, nkv, max_context, scale, scratch, st);
        return;
    }
    const int asplit = g_attn_split;  // fixed per process: a row's bits must not depend on the launch
    if (asplit < ASPLIT_MIN || asplit % DK) throw std::runtime_error("q_attn_bt: split must be a multiple of 64, >= 128");
    const int maxsplit = (max_context + asplit - 1) / asplit;
    float *pml = scratch, *pacc = scratch + size_t(bmax) * nq * maxsplit * 2;
    if (grp1 || grp2) {  // variable groups (mixed passes): grp1 groups of <= 16 / g rows (MT 1), grp2 <= 32 / g (MT 2)
        const dim3 grid{unsigned(maxsplit), unsigned(nkv), unsigned(ngrp)};
        if (grp1)
            attn_bt_kernel<1><<<grid, 256, 0, st>>>(q, kv, meta, bmax, 1, g, ptab, maxpages, nq, nkv, maxsplit, asplit, scale,
                                                    pml, pacc, grp1);
        if (grp2)
            attn_bt_kernel<2><<<grid, 256, 0, st>>>(q, kv, meta, bmax, 1, g, ptab, maxpages, nq, nkv, maxsplit, asplit, scale,
                                                    pml, pacc, grp2);
    } else {
        if (T < 1 || T * g > 32 || B % T) T = 1;
        const dim3 grid{unsigned(maxsplit), unsigned(nkv), unsigned(B / T)};
        if (T * g <= 16)
            attn_bt_kernel<1><<<grid, 256, 0, st>>>(q, kv, meta, bmax, T, g, ptab, maxpages, nq, nkv, maxsplit, asplit, scale,
                                                    pml, pacc, nullptr);
        else
            attn_bt_kernel<2><<<grid, 256, 0, st>>>(q, kv, meta, bmax, T, g, ptab, maxpages, nq, nkv, maxsplit, asplit, scale,
                                                    pml, pacc, nullptr);
    }
    HIP_CHECK(hipGetLastError());
    attn_b_combine_kernel<<<dim3(unsigned(nq), unsigned(B)), 256, 0, st>>>(pml, pacc, maxsplit, meta, bmax, G, out, nq, asplit);
    HIP_CHECK(hipGetLastError());
}

template <bool K8, bool V8>
static void flash_launch(int g, dim3 grid, hipStream_t st, const uint16_t *q, const QKvCache &kv, const uint16_t *G,
                         uint16_t *out, int rows, int pos0, int nq, int nkv, float scale, const int *pt) {
    switch (g) {
    case 1: flash_prefill_kernel<1, K8, V8><<<grid, 32, 0, st>>>(q, kv, G, out, rows, pos0, nq, nkv, scale, pt); break;
    case 2: flash_prefill_kernel<2, K8, V8><<<grid, 64, 0, st>>>(q, kv, G, out, rows, pos0, nq, nkv, scale, pt); break;
    case 4: flash_prefill_kernel<4, K8, V8><<<grid, 128, 0, st>>>(q, kv, G, out, rows, pos0, nq, nkv, scale, pt); break;
    case 6: flash_prefill_kernel<6, K8, V8><<<grid, 192, 0, st>>>(q, kv, G, out, rows, pos0, nq, nkv, scale, pt); break;
    case 8: flash_prefill_kernel<8, K8, V8><<<grid, 256, 0, st>>>(q, kv, G, out, rows, pos0, nq, nkv, scale, pt); break;
    default: throw std::runtime_error("q_flash_prefill: unsupported GQA group");
    }
}
// split-K kernels unless QWEN_FLASH_V1 / q_flash_impl(1): 0 flash3 fp8 QK + fp8 PV (default), 2 flash2 bf16
// (QWEN_FLASH_BF16), 3 flash3 fp8 QK + bf16 PV (QWEN_FLASH_QK8); split / tile rows fixed per process (a row's
// bits depend on the split size and the kernel)
static int flash_impl_env() {
    if (std::getenv("QWEN_FLASH_V1")) return 1;
    if (std::getenv("QWEN_FLASH_BF16")) return 2;
    if (std::getenv("QWEN_FLASH_QK8")) return 3;
    return 0;
}
static int g_flash_impl = flash_impl_env();
int q_flash_impl_env() { return flash_impl_env(); }
static int g_flash_split = std::getenv("QWEN_FLASH_SPLIT") ? std::atoi(std::getenv("QWEN_FLASH_SPLIT")) : 4096;
static int g_flash_mt = std::getenv("QWEN_FLASH_MT") ? std::atoi(std::getenv("QWEN_FLASH_MT")) : 2;
// flash3 LDS tile (QWEN_FLASH_KT 32 | 64; same bits: keys are walked in the same 32-key steps either way)
static int g_flash_kt = std::getenv("QWEN_FLASH_KT") && std::atoi(std::getenv("QWEN_FLASH_KT")) == 64 ? 64 : 32;
void q_flash_kt(int kt) { g_flash_kt = kt == 64 ? 64 : 32; }
void q_flash_impl(int v) { g_flash_impl = v; }
void q_flash_ksplit(int s) { g_flash_split = s; }
void q_flash_mt(int mt) { g_flash_mt = mt; }
int q_flash_ksplit() { return g_flash_split; }
size_t q_flash_scratch(int rows, int nq, int max_len) {
    const int ns = (std::max(1, max_len) - 1) / std::max(F2K, g_flash_split) + 1;
    return ns > 1 ? size_t(rows) * nq * ns * (256 + 2) + 64 : 0;
}
template <int MT, int GQ>
static void flash2_launch(const uint16_t *q, const QKvCache &kv, const uint16_t *G, uint16_t *out, float *part, int rows,
                          int pos0, int nq, int nkv, float scale, const int *pt, int ksplit, hipStream_t st) {
    const int nsplit = (pos0 + rows - 1) / ksplit + 1;
    const dim3 grid{unsigned((rows + 16 * MT - 1) / (16 * MT)), unsigned(nkv), unsigned(nsplit)};
    if (g_flash_impl == 0 && g_flash_kt == 64)
        flash3_kernel<MT, GQ, true, 64><<<grid, 32 * MT * GQ, 0, st>>>(q, kv, G, out, part, rows, pos0, nq, nkv, scale, pt, ksplit, nsplit);
    else if (g_flash_impl == 0)
        flash3_kernel<MT, GQ, true, 32><<<grid, 32 * MT * GQ, 0, st>>>(q, kv, G, out, part, rows, pos0, nq, nkv, scale, pt, ksplit, nsplit);
    else if (g_flash_impl == 3)
        flash3_kernel<MT, GQ, false, 32><<<grid, 32 * MT * GQ, 0, st>>>(q, kv, G, out, part, rows, pos0, nq, nkv, scale, pt, ksplit, nsplit);
    else
        flash2_kernel<MT, GQ><<<grid, 32 * MT * GQ, 0, st>>>(q, kv, G, out, part, rows, pos0, nq, nkv, scale, pt, ksplit, nsplit);
    HIP_CHECK(hipGetLastError());
    if (nsplit > 1) {
        flash2_combine_kernel<<<dim3(unsigned(rows), unsigned(nq)), 256, 0, st>>>(part, nsplit, G, out, rows, pos0, nq, ksplit);
        HIP_CHECK(hipGetLastError());
    }
}
bool q_flash_v2(const QKvCache &kv, int nq, int nkv, int hd) {
    const int g = nkv > 0 ? nq / nkv : 0;
    return g_flash_impl != 1 && hd == 256 && kv.k8() && kv.v8() && (g == 4 || g == 6) && g * nkv == nq;
}
void q_flash_prefill(const uint16_t *q, const QKvCache &kv, const uint16_t *G, uint16_t *out, int rows, int pos0,
                     int nq, int nkv, int hd, float scale, const int *pt, float *scratch, size_t scratch_n,
                     hipStream_t st) {
    if (!q_flash_v2(kv, nq, nkv, hd)) return q_flash_prefill(q, kv, G, out, rows, pos0, nq, nkv, hd, scale, pt, st);
    const int ks = g_flash_split, mt = g_flash_mt == 1 ? 1 : 2, g = nq / nkv;
    if (ks < F2K || ks % F2K) throw std::runtime_error("q_flash_prefill: split must be a multiple of 32");
    if (rows < 1) return;
    // rows per launch: the partials of a launch must fit the scratch (rows are independent: same bits)
    const int nsplit = (pos0 + rows - 1) / ks + 1;
    int rb = rows;
    if (nsplit > 1) {
        const size_t per_row = size_t(nq) * nsplit * (256 + 2);
        rb = int(std::min<size_t>(size_t(rows), scratch && scratch_n > 64 ? (scratch_n - 64) / per_row : 0));
        if (rb < rows) rb = rb / 32 * 32;
        if (rb < 1) throw std::runtime_error("q_flash_prefill: scratch too small");
    }
    for (int r = 0; r < rows; r += rb) {
        const int n = std::min(rb, rows - r);
        const uint16_t *qr = q + size_t(r) * nq * 2 * hd, *gr = G + size_t(r) * nq * hd;
        uint16_t *orow = out + size_t(r) * nq * hd;
        if (g == 6 && mt == 2) flash2_launch<2, 6>(qr, kv, gr, orow, scratch, n, pos0 + r, nq, nkv, scale, pt, ks, st);
        else if (g == 6) flash2_launch<1, 6>(qr, kv, gr, orow, scratch, n, pos0 + r, nq, nkv, scale, pt, ks, st);
        else if (mt == 2) flash2_launch<2, 4>(qr, kv, gr, orow, scratch, n, pos0 + r, nq, nkv, scale, pt, ks, st);
        else flash2_launch<1, 4>(qr, kv, gr, orow, scratch, n, pos0 + r, nq, nkv, scale, pt, ks, st);
    }
}
void q_flash_prefill(const uint16_t *q, const QKvCache &kv, const uint16_t *G, uint16_t *out, int rows, int pos0,
                     int nq, int nkv, int hd, float scale, const int *pt, hipStream_t st) {
    if (hd != 256) throw std::runtime_error("q_flash_prefill: head dim 256 only");
    const dim3 grid{unsigned((rows + 15) / 16), unsigned(nkv), 1u};
    const int g = nq / nkv;
    if (kv.k8() && kv.v8()) flash_launch<true, true>(g, grid, st, q, kv, G, out, rows, pos0, nq, nkv, scale, pt);
    else if (kv.k8()) flash_launch<true, false>(g, grid, st, q, kv, G, out, rows, pos0, nq, nkv, scale, pt);
    else if (kv.v8()) flash_launch<false, true>(g, grid, st, q, kv, G, out, rows, pos0, nq, nkv, scale, pt);
    else flash_launch<false, false>(g, grid, st, q, kv, G, out, rows, pos0, nq, nkv, scale, pt);
    HIP_CHECK(hipGetLastError());
}
void q_flash_prefill(const uint16_t *q, const uint16_t *kc, const uint16_t *vc, const uint16_t *G, uint16_t *out,
                     int rows, int pos0, int nq, int nkv, int hd, float scale, const int *pt, hipStream_t st) {
    QKvCache kv;
    kv.k = const_cast<uint16_t *>(kc);
    kv.v = const_cast<uint16_t *>(vc);
    q_flash_prefill(q, kv, G, out, rows, pos0, nq, nkv, hd, scale, pt, st);
}
}  // namespace behemoth

// ------------------------------------------------------------------ prefix-cache KV page transfers
namespace behemoth {
namespace {
__global__ void kv_pack_pages_kernel(const QPageLayer *layers, QPageList list, long kw, long vw, long sw, long xw,
                                     uint8_t *staging, int nl, int unpack) {
    const int i = int(blockIdx.x), l = int(blockIdx.y);
    const long page = list.ids[i];
    const QPageLayer L = layers[l];
    const long lw = kw + vw + 2 * sw + xw;  // 16-byte words per (page, layer); xw: optional extra section (qwen4 compressed indexer keys)
    uint4 *packed = reinterpret_cast<uint4 *>(staging) + (long(i) * nl + l) * lw;
    uint4 *k = reinterpret_cast<uint4 *>(L.k) + page * kw, *v = reinterpret_cast<uint4 *>(L.v) + page * vw;
    uint4 *ks = sw ? reinterpret_cast<uint4 *>(L.ks) + page * sw : nullptr;
    uint4 *vs = sw ? reinterpret_cast<uint4 *>(L.vs) + page * sw : nullptr;
    uint4 *xs = xw ? reinterpret_cast<uint4 *>(L.x) + page * xw : nullptr;
    for (long w = threadIdx.x; w < lw; w += blockDim.x) {
        uint4 *src = w < kw ? k + w : w < kw + vw ? v + (w - kw) : w < kw + vw + sw ? ks + (w - kw - vw)
                     : w < kw + vw + 2 * sw ? vs + (w - kw - vw - sw) : xs + (w - kw - vw - 2 * sw);
        if (unpack) *src = packed[w];
        else packed[w] = *src;
    }
}
}  // namespace
void q_kv_pack_pages(const QPageLayer *layers, int nl, const QPageList &pages, size_t kb, size_t vb, size_t sb,
                     uint8_t *staging, bool unpack, hipStream_t st, size_t xb) {
    if (pages.n < 1 || pages.n > Q_PAGE_XFER_MAX || nl < 1 || kb % 16 || vb % 16 || sb % 16 || xb % 16)
        throw std::invalid_argument("q_kv_pack_pages: bad page list / sizes");
    kv_pack_pages_kernel<<<dim3(unsigned(pages.n), unsigned(nl)), 256, 0, st>>>(
        layers, pages, long(kb / 16), long(vb / 16), long(sb / 16), long(xb / 16), staging, nl, unpack ? 1 : 0);
    HIP_CHECK(hipGetLastError());
}
}  // namespace behemoth

namespace behemoth {
// y[rows][ldy cols from y] = x (bf16 [rows][ldx]) . w^T with w = [48][n] bf16 (DeltaNet b|a), prefill rows (>= 1)
void q_ba_wmma(const uint16_t *w, int n, const uint16_t *x, int ldx, int rows, float *y, int ldy, hipStream_t st) {
    if (n % 16 || ldx % 8 || ldy % 4) throw std::runtime_error("q_ba_wmma: shape");
    ba_wmma_kernel<<<unsigned((rows + 63) / 64), 128, 0, st>>>(w, n, x, ldx, rows, y, ldy);
    HIP_CHECK(hipGetLastError());
}
}  // namespace behemoth

// peak probe: fp8 WMMA throughput with register operands only (no memory), 8 independent accumulators per wave
namespace behemoth {
namespace {
__global__ __launch_bounds__(256) void wmma_peak_kernel(float *out, int iters) {
    v8f acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t a0 = threadIdx.x * 0x01010101u, a1 = a0 ^ 0x22222222u, b0 = a0 + 0x03030303u, b1 = b0 ^ 0x11111111u;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = wmma8(a0, a1, b0, b1, acc[i]);
    }
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) sum += acc[i][j];
    if (sum == 1.2345f) out[0] = sum;
}
}  // namespace
void q_wmma_peak(float *out, int blocks, int iters, hipStream_t st) {
    wmma_peak_kernel<<<blocks, 256, 0, st>>>(out, iters);
    HIP_CHECK(hipGetLastError());
}
}  // namespace behemoth

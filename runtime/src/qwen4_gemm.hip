// Qwen4 decode-shaped bf16 GEMM: y[row][j] = sum_k w[j][k] * x[row][k] for 1..64 token rows, weights read ONCE (bf16 WMMA, fp32 accumulate).
#include <hip/hip_runtime.h>
#include <algorithm>
#include <stdexcept>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen4_kernels.hpp"

namespace behemoth {
namespace {
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float(uint32_t(h) << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
typedef float v8f __attribute__((ext_vector_type(8)));
typedef unsigned int u4v __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v8f wmma_bf(u4v a, u4v b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(bf16x8, a), __builtin_bit_cast(bf16x8, b), c);
}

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

// grid (m1/16 + m2/16): block = 16 features, 8 waves split K in chunks of 128 (chunk c -> wave c % 8). A = weight rows (lane (c,h): row c,
// the 64 contiguous columns [64h, 64h+64) of the chunk = 8 WMMA k-steps of 8 columns; the k permutation is the same for the token
// operand), B = token rows from global (TT tiles of 16 tokens; the weight fragments are reused for all of them).
template <int TT, bool BF>
__device__ __forceinline__ void skinny_body(int blk, const uint16_t *__restrict__ w1, int m1, const uint16_t *__restrict__ w2, int m2, int n,
                                            const uint16_t *__restrict__ x, int ldx, int rows, void *__restrict__ y1, int ldy1,
                                            void *__restrict__ y2, int ldy2, Q4ArMirror mir) {
    __shared__ __align__(16) float red[8][TT][32][8];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const uint16_t *w = w1;
    void *y = y1;
    int ldy = ldy1;
    if (blk * 16 >= m1) {
        blk -= (m1 + 15) / 16;
        w = w2;
        y = y2;
        ldy = ldy2;
    }
    const int f0 = blk * 16;
    const int nch = n / 128;
    const uint16_t *wr = w + size_t(f0 + c) * n + 64 * h;
    const uint16_t *xr[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) xr[t] = x + size_t(min(16 * t + c, rows - 1)) * ldx + 64 * h;
    v8f acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    for (int ch = wave; ch < nch; ch += 8) {
        u4v a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) a[i] = *reinterpret_cast<const u4v *>(wr + size_t(ch) * 128 + 8 * i);
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[t] = wmma_bf(a[i], *reinterpret_cast<const u4v *>(xr[t] + size_t(ch) * 128 + 8 * i), acc[t]);
    }
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) red[wave][t][lane][i] = acc[t][i];
    __syncthreads();
    if (threadIdx.x < 32 * TT) {
        const int t = threadIdx.x >> 5, l = threadIdx.x & 31;
        const int row = 16 * t + (l & 15);
        if (row < rows) {
            float v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                v[i] = ((red[0][t][l][i] + red[1][t][l][i]) + (red[2][t][l][i] + red[3][t][l][i])) +
                       ((red[4][t][l][i] + red[5][t][l][i]) + (red[6][t][l][i] + red[7][t][l][i]));
            const int f = f0 + 8 * (l >> 4);
            if (BF) {
                uint32_t o[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) o[i] = uint32_t(f2bf(v[2 * i])) | (uint32_t(f2bf(v[2 * i + 1])) << 16);
                *reinterpret_cast<uint4 *>(static_cast<uint16_t *>(y) + size_t(row) * ldy + f) = make_uint4(o[0], o[1], o[2], o[3]);
                if (mir.ll) q4_st_ll16(mir, size_t(row) * ldy + f, make_uint4(o[0], o[1], o[2], o[3]));
                else if (mir.hbase)  // all-reduce host slot of the round (same [row][ldy] layout)
                    st_sys16(reinterpret_cast<uint16_t *>(mir.hbase + size_t(*mir.seq % unsigned(mir.nslot)) * mir.slot_bytes) + size_t(row) * ldy + f,
                             make_uint4(o[0], o[1], o[2], o[3]));
            } else {
                float4 *p = reinterpret_cast<float4 *>(static_cast<float *>(y) + size_t(row) * ldy + f);
                p[0] = make_float4(v[0], v[1], v[2], v[3]);
                p[1] = make_float4(v[4], v[5], v[6], v[7]);
            }
        }
    }
}

template <int TT, bool BF>
__global__ __launch_bounds__(256) void q4_skinny_kernel(const uint16_t *__restrict__ w1, int m1, const uint16_t *__restrict__ w2, int m2, int n,
                                                        const uint16_t *__restrict__ x, int ldx, int rows, void *__restrict__ y1, int ldy1,
                                                        void *__restrict__ y2, int ldy2, Q4ArMirror mir) {
    skinny_body<TT, BF>(int(blockIdx.x), w1, m1, w2, m2, n, x, ldx, rows, y1, ldy1, y2, ldy2, mir);
}

// ---------------------------------------------------------------- fp8 weights (128x128 block scales) x bf16 activations quantised on the fly
typedef int v2i __attribute__((ext_vector_type(2)));
__device__ __forceinline__ v8f wmma8(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, v8f c) {
    const v2i a = {int(a0), int(a1)}, b = {int(b0), int(b1)};
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
    int r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    r = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, r, true);
    return uint32_t(r);
}
// block = 16 features x 8 K-split waves (chunks of 128 columns, wave = chunk % 8). Lane (c, h) of a chunk owns token c's columns
// [64h, 64h + 64): it loads them, takes the 128-column amax together with its partner lane (xor 16), quantises (amax / 448, the
// arithmetic of q_act_quant) in registers and feeds them as the B fragment. Weights: A = 4 x 16 contiguous bytes per lane and chunk.
// Q: the activations are already quantised (x8 [rows][ldx] bytes, xs [rows][n/128]) -> B fragments straight from memory (no VALU quant)
template <int TT, bool BF, bool Q>
__device__ __forceinline__ void skinny8_body(int blk, const uint8_t *__restrict__ w, const float *__restrict__ ws, int n, const void *__restrict__ xv_,
                                             int ldx, int rows, void *__restrict__ y, int ldy, Q4ArMirror mir, const float *__restrict__ xs) {
    const uint16_t *x = static_cast<const uint16_t *>(xv_);
    const uint8_t *x8 = static_cast<const uint8_t *>(xv_);
    __shared__ __align__(16) float red[8][TT][32][8];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int f0 = blk * 16;
    const int nch = n / 128;
    const uint8_t *wr = w + size_t(f0 + c) * n + 64 * h;
    const float *wsr = ws + size_t(f0 / 128) * nch;
    const uint16_t *xr[TT];
    const uint8_t *xq[TT];
    const float *xsr[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const int row = min(16 * t + c, rows - 1);
        xr[t] = x + size_t(row) * ldx + 64 * h;
        xq[t] = x8 + size_t(row) * ldx + 64 * h;
        xsr[t] = xs + size_t(row) * nch;
    }
    v8f acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    for (int ch = wave; ch < nch; ch += 8) {
        u4v a[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = *reinterpret_cast<const u4v *>(wr + size_t(ch) * 128 + 16 * j);
        const float sw = wsr[ch];
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if constexpr (Q) {
                v8f tmp = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const u4v b = *reinterpret_cast<const u4v *>(xq[t] + size_t(ch) * 128 + 16 * j);
                    tmp = wmma8(a[j][0], a[j][1], b[0], b[1], tmp);
                    tmp = wmma8(a[j][2], a[j][3], b[2], b[3], tmp);
                }
                const float k = sw * xsr[t][ch];
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(tmp[i], k, acc[t][i]);
                continue;
            }
            u4v xv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) xv[i] = *reinterpret_cast<const u4v *>(xr[t] + size_t(ch) * 128 + 8 * i);
            float am = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    am = fmaxf(am, fabsf(__uint_as_float(xv[i][q] << 16)));
                    am = fmaxf(am, fabsf(__uint_as_float(xv[i][q] & 0xffff0000u)));
                }
            am = fmaxf(am, __shfl_xor(am, 16, 32));
            const float sc = am > 0.f ? am / 448.0f : 1.0f;
            v8f tmp = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t qd[4];
#pragma unroll
                for (int g = 0; g < 2; ++g) {  // 8 columns of the 16 of step j: xv[2j + g]
                    const u4v v = xv[2 * j + g];
                    const float f0_ = fminf(448.f, fmaxf(-448.f, __uint_as_float(v[0] << 16) / sc)), f1 = fminf(448.f, fmaxf(-448.f, __uint_as_float(v[0] & 0xffff0000u) / sc)),
                                f2 = fminf(448.f, fmaxf(-448.f, __uint_as_float(v[1] << 16) / sc)), f3 = fminf(448.f, fmaxf(-448.f, __uint_as_float(v[1] & 0xffff0000u) / sc)),
                                f4 = fminf(448.f, fmaxf(-448.f, __uint_as_float(v[2] << 16) / sc)), f5 = fminf(448.f, fmaxf(-448.f, __uint_as_float(v[2] & 0xffff0000u) / sc)),
                                f6 = fminf(448.f, fmaxf(-448.f, __uint_as_float(v[3] << 16) / sc)), f7 = fminf(448.f, fmaxf(-448.f, __uint_as_float(v[3] & 0xffff0000u) / sc));
                    qd[2 * g] = pack_fp8x4(f0_, f1, f2, f3);
                    qd[2 * g + 1] = pack_fp8x4(f4, f5, f6, f7);
                }
                tmp = wmma8(a[j][0], a[j][1], qd[0], qd[1], tmp);
                tmp = wmma8(a[j][2], a[j][3], qd[2], qd[3], tmp);
            }
            const float k = sw * sc;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(tmp[i], k, acc[t][i]);
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) red[wave][t][lane][i] = acc[t][i];
    __syncthreads();
    if (threadIdx.x < 32 * TT) {
        const int t = threadIdx.x >> 5, l = threadIdx.x & 31;
        const int row = 16 * t + (l & 15);
        if (row < rows) {
            float v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                v[i] = ((red[0][t][l][i] + red[1][t][l][i]) + (red[2][t][l][i] + red[3][t][l][i])) +
                       ((red[4][t][l][i] + red[5][t][l][i]) + (red[6][t][l][i] + red[7][t][l][i]));
            const int f = f0 + 8 * (l >> 4);
            if (BF) {
                uint32_t o[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) o[i] = uint32_t(f2bf(v[2 * i])) | (uint32_t(f2bf(v[2 * i + 1])) << 16);
                *reinterpret_cast<uint4 *>(static_cast<uint16_t *>(y) + size_t(row) * ldy + f) = make_uint4(o[0], o[1], o[2], o[3]);
                if (mir.ll) q4_st_ll16(mir, size_t(row) * ldy + f, make_uint4(o[0], o[1], o[2], o[3]));
                else if (mir.hbase)
                    st_sys16(reinterpret_cast<uint16_t *>(mir.hbase + size_t(*mir.seq % unsigned(mir.nslot)) * mir.slot_bytes) + size_t(row) * ldy + f,
                             make_uint4(o[0], o[1], o[2], o[3]));
            } else {
                float4 *p = reinterpret_cast<float4 *>(static_cast<float *>(y) + size_t(row) * ldy + f);
                p[0] = make_float4(v[0], v[1], v[2], v[3]);
                p[1] = make_float4(v[4], v[5], v[6], v[7]);
            }
        }
    }
}
template <int TT, bool BF, bool Q>
__global__ __launch_bounds__(256) void q4_skinny8_kernel(const uint8_t *__restrict__ w, const float *__restrict__ ws, int n, const void *__restrict__ xv_,
                                                         int ldx, int rows, void *__restrict__ y, int ldy, Q4ArMirror mir, const float *__restrict__ xs) {
    skinny8_body<TT, BF, Q>(int(blockIdx.x), w, ws, n, xv_, ldx, rows, y, ldy, mir, xs);
}
// fp8 linear (pre-quantised activations, f32 out) + a small bf16 linear on the bf16 rows of the same input in one launch
// (DeltaNet in_proj_qkvz + in_proj_b|a): blocks [0, m/16) the fp8 kernel's, the rest the bf16 kernel's (same arithmetic each)
__global__ __launch_bounds__(256) void q4_skinny8_bf16_kernel(const uint8_t *__restrict__ w, const float *__restrict__ ws, int m, int n,
                                                              const uint8_t *__restrict__ x8, const float *__restrict__ xs, int ldx, int rows,
                                                              float *__restrict__ y, int ldy, const uint16_t *__restrict__ w2, int m2,
                                                              const uint16_t *__restrict__ x, float *__restrict__ y2, int ldy2) {
    const int b = int(blockIdx.x), nb = m / 16;
    if (b < nb) skinny8_body<1, false, true>(b, w, ws, n, x8, ldx, rows, y, ldy, Q4ArMirror{}, xs);
    else skinny_body<1, false>(b - nb, w2, m2, nullptr, 0, n, x, ldx, rows, y2, ldy2, nullptr, 0, Q4ArMirror{});
}
}  // namespace

void q4_gemm_bf16(const uint16_t *w, int m, int n, const uint16_t *x, int ldx, int rows, void *y, int ldy, bool out_bf16, hipStream_t st,
                  const uint16_t *w2, int m2, void *y2, int ldy2, const Q4ArMirror *mirror) {
    const Q4ArMirror mir = mirror ? *mirror : Q4ArMirror{};
    if (n % 128 || ldx % 8 || m % 16 || m2 % 16 || rows < 1 || rows > 64) throw std::runtime_error("q4_gemm_bf16: n % 128, m % 16, rows 1..64");
    const unsigned nb = unsigned(m / 16 + m2 / 16);
#define L(TT, BF) q4_skinny_kernel<TT, BF><<<nb, 256, 0, st>>>(w, m, w2, m2, n, x, ldx, rows, y, ldy, y2, ldy2, mir)
    if (rows <= 16) out_bf16 ? L(1, true) : L(1, false);
    else if (rows <= 32) out_bf16 ? L(2, true) : L(2, false);
    else out_bf16 ? L(4, true) : L(4, false);
#undef L
    HIP_CHECK(hipGetLastError());
}
static void gemm8_launch(const uint8_t *w8, const float *ws, int m, int n, const void *x, int ldx, int rows, void *y, int ldy, bool out_bf16, hipStream_t st,
                         const Q4ArMirror *mirror, const float *xs) {
    if (n % 128 || ldx % 8 || m % 128 || rows < 1 || rows > 64) throw std::runtime_error("q4_gemm_fp8: n % 128, m % 128, rows 1..64");
    const Q4ArMirror mir = mirror ? *mirror : Q4ArMirror{};
    const unsigned nb = unsigned(m / 16);
#define L(TT, BF) (xs ? q4_skinny8_kernel<TT, BF, true> : q4_skinny8_kernel<TT, BF, false>)<<<nb, 256, 0, st>>>(w8, ws, n, x, ldx, rows, y, ldy, mir, xs)
    if (rows <= 16) out_bf16 ? L(1, true) : L(1, false);
    else if (rows <= 32) out_bf16 ? L(2, true) : L(2, false);
    else out_bf16 ? L(4, true) : L(4, false);
#undef L
    HIP_CHECK(hipGetLastError());
}
void q4_gemm_fp8(const uint8_t *w8, const float *ws, int m, int n, const uint16_t *x, int ldx, int rows, void *y, int ldy, bool out_bf16, hipStream_t st,
                 const Q4ArMirror *mirror) {
    gemm8_launch(w8, ws, m, n, x, ldx, rows, y, ldy, out_bf16, st, mirror, nullptr);
}
void q4_gemm_fp8q_bf16(const uint8_t *w8, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int ldx, int rows, float *y, int ldy,
                       const uint16_t *w2, int m2, const uint16_t *x, float *y2, int ldy2, hipStream_t st) {
    if (n % 128 || ldx % 8 || m % 128 || m2 % 16 || rows < 1 || rows > 16) throw std::runtime_error("q4_gemm_fp8q_bf16: n % 128, m % 128, m2 % 16, rows 1..16");
    q4_skinny8_bf16_kernel<<<unsigned(m / 16 + m2 / 16), 256, 0, st>>>(w8, ws, m, n, x8, xs, ldx, rows, y, ldy, w2, m2, x, y2, ldy2);
    HIP_CHECK(hipGetLastError());
}
void q4_gemm_fp8q(const uint8_t *w8, const float *ws, int m, int n, const uint8_t *x8, const float *xs, int ldx, int rows, void *y, int ldy, bool out_bf16,
                  hipStream_t st, const Q4ArMirror *mirror) {
    gemm8_launch(w8, ws, m, n, x8, ldx, rows, y, ldy, out_bf16, st, mirror, xs);
}
}  // namespace behemoth

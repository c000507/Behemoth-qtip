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
__global__ __launch_bounds__(256) void q4_skinny_kernel(const uint16_t *__restrict__ w1, int m1, const uint16_t *__restrict__ w2, int m2, int n,
                                                        const uint16_t *__restrict__ x, int ldx, int rows, void *__restrict__ y1, int ldy1,
                                                        void *__restrict__ y2, int ldy2, Q4ArMirror mir) {
    __shared__ __align__(16) float red[8][TT][32][8];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    int blk = int(blockIdx.x);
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
                if (mir.hbase)  // all-reduce host slot of the round (same [row][ldy] layout)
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
}  // namespace behemoth

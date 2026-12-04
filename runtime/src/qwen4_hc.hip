// Qwen4-35B-A3B hyper-connection (4-stream gated residual) kernels. Layouts / math: include/behemoth/qwen4_kernels.hpp.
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
__device__ __forceinline__ v8f zero8() { return v8f{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }

constexpr int HC = 4, D = 2048, W = HC * D, LR = 256;

// block of 1024 threads (thread i: stream i / 256): sum of squares -> inv[4] = rsqrt(mean + 1e-6) per stream
__device__ __forceinline__ void stream_inv(float ss, float *inv) {
    __shared__ float red[32];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 4) {
        float t = 0.f;
        for (int k = 0; k < 8; ++k) t += red[threadIdx.x * 8 + k];
        inv[threadIdx.x] = rsqrtf(t / float(D) + 1e-6f);
    }
}
__device__ __forceinline__ void unpack8(uint4 v, float *f) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = bf2f(uint16_t(w[i]));
        f[2 * i + 1] = bf2f(uint16_t(w[i] >> 16));
    }
}
__device__ __forceinline__ uint4 pack8(const float *f) {
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = uint32_t(f2bf(f[2 * i])) | (uint32_t(f2bf(f[2 * i + 1])) << 16);
    return make_uint4(o[0], o[1], o[2], o[3]);
}

__global__ __launch_bounds__(1024) void q4_hc_stats_kernel(const uint16_t *__restrict__ r, float *__restrict__ inv) {
    const size_t i = size_t(blockIdx.x) * W + size_t(threadIdx.x) * 8;
    float v[8];
    unpack8(*reinterpret_cast<const uint4 *>(r + i), v);
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    stream_inv(ss, inv + size_t(blockIdx.x) * HC);
}
__global__ __launch_bounds__(1024) void q4_hc_expand_kernel(const uint16_t *__restrict__ x, uint16_t *__restrict__ r, float *__restrict__ inv) {
    const int s = threadIdx.x >> 8, d = (threadIdx.x & 255) * 8;
    const uint4 v = *reinterpret_cast<const uint4 *>(x + size_t(blockIdx.x) * D + d);
    *reinterpret_cast<uint4 *>(r + size_t(blockIdx.x) * W + s * D + d) = v;
    float f[8];
    unpack8(v, f);
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += f[k] * f[k];
    stream_inv(ss, inv + size_t(blockIdx.x) * HC);
}
__global__ __launch_bounds__(1024) void q4_hc_write_kernel(uint16_t *__restrict__ r, const uint16_t *__restrict__ own,
                                                           const uint16_t *__restrict__ peer, int rank, const float *__restrict__ inj,
                                                           float *__restrict__ inv_out) {
    const int t = int(blockIdx.x), s = threadIdx.x >> 8, d = (threadIdx.x & 255) * 8;
    float rv[8], ov[8], pv[8];
    uint16_t *rp = r + size_t(t) * W + s * D + d;
    unpack8(*reinterpret_cast<const uint4 *>(rp), rv);
    unpack8(*reinterpret_cast<const uint4 *>(own + size_t(t) * D + d), ov);
    if (peer) unpack8(*reinterpret_cast<const uint4 *>(peer + size_t(t) * D + d), pv);
    const float ij = inj[size_t(t) * HC + s];
    float nv[8], ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float y = peer ? (rank == 0 ? ov[k] + pv[k] : pv[k] + ov[k]) : ov[k];
        nv[k] = bf2f(f2bf(rv[k] + y * ij));
        ss += nv[k] * nv[k];
    }
    *reinterpret_cast<uint4 *>(rp) = pack8(nv);
    stream_inv(ss, inv_out + size_t(t) * HC);
}

// xn = bf16(r * inv * (1 + gain)) for 8 consecutive features
__device__ __forceinline__ u4v xn8(uint4 rr, uint4 gg, float inv) {
    float rv[8], gv[8];
    unpack8(rr, rv);
    unpack8(gg, gv);
    float o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = rv[i] * inv * (1.0f + gv[i]);
    const uint4 p = pack8(o);
    return u4v{p.x, p.y, p.z, p.w};
}

// pre-activations [lo 256 | inject 4 (+12 pad)] = xn . [down; inject]^T, split-K partials. grid (17 | 16 tiles, KS, token tiles),
// block 4 waves: wave = 256 consecutive K (16 WMMA k-steps), partials of the 4 waves summed in LDS.
__global__ __launch_bounds__(128) void q4_hc_down_kernel(const uint16_t *__restrict__ r, const float *__restrict__ inv,
                                                         const uint16_t *__restrict__ gain, const uint16_t *__restrict__ down,
                                                         const uint16_t *__restrict__ inject, int T, float *__restrict__ part) {
    __shared__ float red[4][32][8];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int tile = int(blockIdx.x), ks = int(blockIdx.y), t0 = int(blockIdx.z) * 16;
    const int kbase = ks * 1024 + wave * 256;  // inside one stream (2048 = 8 x 256)
    const int s = kbase / D;
    const int tok = min(t0 + c, T - 1);
    const float iv = inv[size_t(tok) * HC + s];
    const uint16_t *rr = r + size_t(tok) * W + kbase + 8 * h;
    const uint16_t *gg = gain + kbase + 8 * h;
    const uint16_t *wr = tile < 16 ? down + size_t(tile * 16 + c) * W + kbase + 8 * h : inject + size_t(min(c, HC - 1)) * W + kbase + 8 * h;
    v8f acc = zero8();
#pragma unroll
    for (int k = 0; k < 256; k += 16) {
        const u4v a = *reinterpret_cast<const u4v *>(wr + k);
        const u4v b = xn8(*reinterpret_cast<const uint4 *>(rr + k), *reinterpret_cast<const uint4 *>(gg + k), iv);
        acc = wmma_bf(a, b, acc);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) red[wave][lane][i] = acc[i];
    __syncthreads();
    if (wave == 0 && t0 + c < T) {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = (red[0][lane][i] + red[1][lane][i]) + (red[2][lane][i] + red[3][lane][i]);
        float4 *o = reinterpret_cast<float4 *>(part + (size_t(ks) * T + t0 + c) * 272 + tile * 16 + 8 * h);
        o[0] = make_float4(v[0], v[1], v[2], v[3]);
        o[1] = make_float4(v[4], v[5], v[6], v[7]);
    }
}
// lo = bf16(silu(pre / 4)), inj = 2 sigmoid(pre_inject / 4). grid T, block 256
__global__ __launch_bounds__(256) void q4_hc_act_kernel(const float *__restrict__ part, int T, uint16_t *__restrict__ lo,
                                                        float *__restrict__ inj) {
    const int t = int(blockIdx.x), j = threadIdx.x;
    float a = 0.f, b = 0.f;
    for (int ks = 0; ks < Q4_HC_SPLITK; ++ks) {
        a += part[(size_t(ks) * T + t) * 272 + j];
        if (inj && j < HC) b += part[(size_t(ks) * T + t) * 272 + LR + j];
    }
    lo[size_t(t) * LR + j] = f2bf(silu_f(a * 0.25f));
    if (inj && j < HC) inj[size_t(t) * HC + j] = 2.0f * sigm(b * 0.25f);
}
// gate = sigmoid(lo . up^T), mixed = bf16(mean_s gate * xn). grid (2048 / 64, token tiles), block 8 waves = 4 groups of 16 features
// x 2 K halves (128 each); the 4 streams of a feature group are 4 WMMA row tiles.
__global__ __launch_bounds__(512) void q4_hc_mix_kernel(const uint16_t *__restrict__ r, const float *__restrict__ inv,
                                                        const uint16_t *__restrict__ gain, const uint16_t *__restrict__ up,
                                                        const uint16_t *__restrict__ lo, int T, uint16_t *__restrict__ mixed) {
    __shared__ float red[4][HC][32][8];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int dg = wave & 3, kh = wave >> 2;
    const int d0 = int(blockIdx.x) * 64 + dg * 16, t0 = int(blockIdx.y) * 16;
    const int tok = min(t0 + c, T - 1);
    const uint16_t *lr = lo + size_t(tok) * LR + kh * 128 + 8 * h;
    const uint16_t *ur[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) ur[s] = up + size_t(s * D + d0 + c) * LR + kh * 128 + 8 * h;
    v8f acc[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) acc[s] = zero8();
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
        const u4v b = *reinterpret_cast<const u4v *>(lr + k);
#pragma unroll
        for (int s = 0; s < HC; ++s) acc[s] = wmma_bf(*reinterpret_cast<const u4v *>(ur[s] + k), b, acc[s]);
    }
    if (kh == 1) {
#pragma unroll
        for (int s = 0; s < HC; ++s)
#pragma unroll
            for (int i = 0; i < 8; ++i) red[dg][s][lane][i] = acc[s][i];
    }
    __syncthreads();
    if (kh == 0 && t0 + c < T) {
        float mix[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) mix[i] = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            float rv[8], gv[8];
            const int col = s * D + d0 + 8 * h;
            unpack8(*reinterpret_cast<const uint4 *>(r + size_t(tok) * W + col), rv);
            unpack8(*reinterpret_cast<const uint4 *>(gain + col), gv);
            const float iv = inv[size_t(tok) * HC + s];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float xn = bf2f(f2bf(rv[i] * iv * (1.0f + gv[i])));
                const float g = sigm(acc[s][i] + red[dg][s][lane][i]);
                mix[i] += g * xn;
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) mix[i] *= 0.25f;
        *reinterpret_cast<uint4 *>(mixed + size_t(tok) * D + d0 + 8 * h) = pack8(mix);
    }
}
inline size_t al(size_t b) { return (b + 255) & ~size_t(255); }
}  // namespace

size_t q4_hc_workspace_bytes(int T) { return al(size_t(Q4_HC_SPLITK) * T * 272 * 4) + al(size_t(T) * LR * 2); }
void q4_hc_stats(const uint16_t *r, int T, float *inv, hipStream_t st) {
    q4_hc_stats_kernel<<<unsigned(T), 1024, 0, st>>>(r, inv);
    HIP_CHECK(hipGetLastError());
}
void q4_hc_expand(const uint16_t *x, int T, uint16_t *r, float *inv, hipStream_t st) {
    q4_hc_expand_kernel<<<unsigned(T), 1024, 0, st>>>(x, r, inv);
    HIP_CHECK(hipGetLastError());
}
void q4_hc_read(const Q4Hc &hc, const uint16_t *r, const float *inv, int T, void *workspace, uint16_t *mixed, float *inj, hipStream_t st) {
    char *ws = static_cast<char *>(workspace);
    float *part = reinterpret_cast<float *>(ws);
    uint16_t *lo = reinterpret_cast<uint16_t *>(ws + al(size_t(Q4_HC_SPLITK) * T * 272 * 4));
    const int tt = (T + 15) / 16;
    const bool has_inj = hc.inject != nullptr;
    q4_hc_down_kernel<<<dim3(has_inj ? 17u : 16u, Q4_HC_SPLITK, unsigned(tt)), 128, 0, st>>>(r, inv, hc.gain, hc.down, hc.inject, T, part);
    q4_hc_act_kernel<<<unsigned(T), 256, 0, st>>>(part, T, lo, has_inj ? inj : nullptr);
    q4_hc_mix_kernel<<<dim3(D / 64, unsigned(tt)), 512, 0, st>>>(r, inv, hc.gain, hc.up, lo, T, mixed);
    HIP_CHECK(hipGetLastError());
}
void q4_hc_write(uint16_t *r, const uint16_t *own, const uint16_t *peer, int rank, const float *inj, int T, float *inv_out, hipStream_t st) {
    q4_hc_write_kernel<<<unsigned(T), 1024, 0, st>>>(r, own, peer, rank, inj, inv_out);
    HIP_CHECK(hipGetLastError());
}
}  // namespace behemoth

// Qwen4-35B-A3B hyper-connection (4-stream gated residual) kernels. Layouts / math: include/behemoth/qwen4_kernels.hpp.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdlib>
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

// block of 1024 threads (thread i: stream i / 256): sum of squares -> inv[stream i / 256] for every thread of the stream
__device__ __forceinline__ float stream_inv(float ss) {
    __shared__ float red[32];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    const int s = threadIdx.x >> 8;
    float t = 0.f;
    for (int k = 0; k < 8; ++k) t += red[s * 8 + k];
    return rsqrtf(t / float(D) + 1e-6f);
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
// xn row piece: bf16(v * inv * (1 + gain)) for 8 features (v: the bf16-rounded residual values)
__device__ __forceinline__ void store_xn(const float *v, float inv, const uint16_t *gain, int col, uint16_t *dst) {
    float g[8], o[8];
    unpack8(*reinterpret_cast<const uint4 *>(gain + col), g);
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = v[i] * inv * (1.0f + g[i]);
    *reinterpret_cast<uint4 *>(dst) = pack8(o);
}

__global__ __launch_bounds__(1024) void q4_hc_norm_kernel(const uint16_t *__restrict__ r, const uint16_t *__restrict__ gain, uint16_t *__restrict__ xn) {
    const size_t i = size_t(blockIdx.x) * W + size_t(threadIdx.x) * 8;
    float v[8];
    unpack8(*reinterpret_cast<const uint4 *>(r + i), v);
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    const float inv = stream_inv(ss);
    store_xn(v, inv, gain, threadIdx.x * 8, xn + i);
}
__global__ __launch_bounds__(1024) void q4_hc_expand_kernel(const uint16_t *__restrict__ x, const uint16_t *__restrict__ gain, uint16_t *__restrict__ r,
                                                            uint16_t *__restrict__ xn) {
    const int s = threadIdx.x >> 8, d = (threadIdx.x & 255) * 8;
    const uint4 v = *reinterpret_cast<const uint4 *>(x + size_t(blockIdx.x) * D + d);
    const size_t i = size_t(blockIdx.x) * W + s * D + d;
    *reinterpret_cast<uint4 *>(r + i) = v;
    float f[8];
    unpack8(v, f);
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += f[k] * f[k];
    const float inv = stream_inv(ss);
    store_xn(f, inv, gain, threadIdx.x * 8, xn + i);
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
__device__ __forceinline__ unsigned ld_flag_sys(const unsigned *p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM); }
// AR: the exchange is part of the kernel (peer_hbase != null): block 0 publishes this rank's flag for round s = *seq (the producer
// mirrored `own` into the host slot), every block waits for the peer's flag and reads the peer row from its host slot; the last block
// advances seq.
__global__ __launch_bounds__(1024) void q4_hc_write_kernel(uint16_t *__restrict__ r, const uint16_t *__restrict__ own,
                                                           const uint16_t *__restrict__ peer, int rank, const float *__restrict__ inj,
                                                           const uint16_t *__restrict__ gain, uint16_t *__restrict__ xn, const char *peer_hbase,
                                                           long slot_bytes, const unsigned *peer_flag, unsigned *my_flag, unsigned *seq,
                                                           unsigned *ctr, int nslot) {
    const int t = int(blockIdx.x), s = threadIdx.x >> 8, d = (threadIdx.x & 255) * 8;
    float rv[8], ov[8], pv[8];
    const size_t ri = size_t(t) * W + s * D + d;
    unpack8(*reinterpret_cast<const uint4 *>(r + ri), rv);
    unpack8(*reinterpret_cast<const uint4 *>(own + size_t(t) * D + d), ov);
    const float ij = inj[size_t(t) * HC + s];
    unsigned rnd = 0;
    if (peer_hbase) {
        rnd = *seq;
        const int slot = int(rnd % unsigned(nslot));
        if (threadIdx.x == 0) {
            if (blockIdx.x == 0) {
                // the producer kernel (previous launch in the stream) wrote the host slot with uncached stores: complete at its end;
                // a system-scope fence here would write back the whole dirty L2 (10+ us)
                __threadfence();
                __hip_atomic_store(my_flag + slot * 16, rnd + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            while (ld_flag_sys(peer_flag + slot * 16) < rnd + 1) __builtin_amdgcn_s_sleep(1);
        }
        __syncthreads();
        peer = reinterpret_cast<const uint16_t *>(peer_hbase + size_t(slot) * slot_bytes);
    }
    if (peer) unpack8(peer_hbase ? ld_sys16(peer + size_t(t) * D + d) : *reinterpret_cast<const uint4 *>(peer + size_t(t) * D + d), pv);
    float nv[8], ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float y = peer ? (rank == 0 ? ov[k] + pv[k] : pv[k] + ov[k]) : ov[k];
        nv[k] = bf2f(f2bf(rv[k] + y * ij));
        ss += nv[k] * nv[k];
    }
    *reinterpret_cast<uint4 *>(r + ri) = pack8(nv);
    const float inv = stream_inv(ss);
    store_xn(nv, inv, gain, s * D + d, xn + ri);
    if (peer_hbase) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0 && atomicAdd(ctr, 1u) == gridDim.x - 1) {
            *ctr = 0;
            __threadfence();
            *seq = rnd + 1;
        }
    }
}

// pre-activations [lo 256 | inject 4 (+12 pad)] = xn . [down; inject]^T, split-K partials. grid (17 | 16 tiles, KS, token tile groups),
// block 4 waves: wave = 256 consecutive K (16 WMMA k-steps, the weight fragments stay in registers over the TTB token tiles of the
// block), partials of the 4 waves summed in LDS.
template <int TTB>
__global__ __launch_bounds__(128) void q4_hc_down_kernel(const uint16_t *__restrict__ xn, const uint16_t *__restrict__ down,
                                                         const uint16_t *__restrict__ inject, int T, float *__restrict__ part) {
    __shared__ float red[4][32][8];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int tile = int(blockIdx.x), ks = int(blockIdx.y);
    const int kbase = ks * 1024 + wave * 256;
    const uint16_t *wr = tile < 16 ? down + size_t(tile * 16 + c) * W + kbase + 8 * h : inject + size_t(min(c, HC - 1)) * W + kbase + 8 * h;
    u4v a[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) a[i] = *reinterpret_cast<const u4v *>(wr + 16 * i);
#pragma unroll
    for (int q = 0; q < TTB; ++q) {
        const int t0 = (int(blockIdx.z) * TTB + q) * 16;
        if (t0 >= T) break;
        const uint16_t *xr = xn + size_t(min(t0 + c, T - 1)) * W + kbase + 8 * h;
        v8f acc = zero8();
#pragma unroll
        for (int i = 0; i < 16; ++i) acc = wmma_bf(a[i], *reinterpret_cast<const u4v *>(xr + 16 * i), acc);
        __syncthreads();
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
// gate = sigmoid(lo . up^T), mixed = bf16(mean_s gate * xn). grid (2048 / 64, token tile groups), block 8 waves = 4 groups of 16
// features x 2 K halves (128 each); the 4 streams of a feature group are 4 WMMA row tiles whose fragments stay in registers
// over the MTT token tiles of the block.
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
    int r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    r = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, r, true);
    return uint32_t(r);
}
// FA (T <= 4, MTT 1): the split-K partials of [lo | inject] are reduced here (silu / sigmoid) instead of by q4_hc_act_kernel: lo goes to LDS
// (no global round trip, one launch less), block column 0 writes inj.
// QO: the block covers 128 output features (16 waves, grid.x = 16) = one activation-quantisation block, and also emits the fp8 activations
// x8 [T][2048] + scales xs [T][16] of the (bf16-rounded) mixed rows (q_act_quant arithmetic): the next fp8 GEMMs / the MoE need no quant launch.
template <int MTT, bool FA, bool QO>
__global__ __launch_bounds__(QO ? 512 : 256) void q4_hc_mix_kernel(const uint16_t *__restrict__ xn, const uint16_t *__restrict__ up,
                                                        const uint16_t *__restrict__ lo, int T, uint16_t *__restrict__ mixed,
                                                        const float *__restrict__ part, float *__restrict__ inj, uint8_t *__restrict__ x8,
                                                        float *__restrict__ xs) {
    constexpr int NDG = QO ? 8 : 4;
    __shared__ float red[NDG][HC][32][8];
    __shared__ __align__(16) uint16_t lo_s[FA ? 16 : 1][FA ? LR + 8 : 1];
    __shared__ float mxs[QO ? 8 : 1][QO ? 16 : 1];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int dg = wave & (NDG - 1), kh = wave / NDG;
    const int d0 = int(blockIdx.x) * (NDG * 16) + dg * 16;
    u4v a[HC][8];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const uint16_t *ur = up + size_t(s * D + d0 + c) * LR + kh * 128 + 8 * h;
#pragma unroll
        for (int i = 0; i < 8; ++i) a[s][i] = *reinterpret_cast<const u4v *>(ur + 16 * i);
    }
    if constexpr (FA) {
        if (threadIdx.x < LR)
            for (int i = 0; i < T; ++i) {
                float v = 0.f, b = 0.f;
                for (int ks = 0; ks < Q4_HC_SPLITK; ++ks) {
                    v += part[(size_t(ks) * T + i) * 272 + threadIdx.x];
                    if (inj && blockIdx.x == 0 && threadIdx.x < HC) b += part[(size_t(ks) * T + i) * 272 + LR + threadIdx.x];
                }
                lo_s[i][threadIdx.x] = f2bf(silu_f(v * 0.25f));
                if (inj && blockIdx.x == 0 && threadIdx.x < HC) inj[size_t(i) * HC + threadIdx.x] = 2.0f * sigm(b * 0.25f);
            }
        __syncthreads();
    }
#pragma unroll
    for (int q = 0; q < MTT; ++q) {
        const int t0 = (int(blockIdx.y) * MTT + q) * 16;
        if (t0 >= T) break;
        const int tok = min(t0 + c, T - 1);
        const uint16_t *lr = FA ? &lo_s[min(c, T - 1)][kh * 128 + 8 * h] : lo + size_t(tok) * LR + kh * 128 + 8 * h;
        v8f acc[HC];
#pragma unroll
        for (int s = 0; s < HC; ++s) acc[s] = zero8();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const u4v b = *reinterpret_cast<const u4v *>(lr + 16 * i);
#pragma unroll
            for (int s = 0; s < HC; ++s) acc[s] = wmma_bf(a[s][i], b, acc[s]);
        }
        __syncthreads();
        if (kh == 1) {
#pragma unroll
            for (int s = 0; s < HC; ++s)
#pragma unroll
                for (int i = 0; i < 8; ++i) red[dg][s][lane][i] = acc[s][i];
        }
        __syncthreads();
        float mix[8];
        if (kh == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) mix[i] = 0.f;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                float xv[8];
                unpack8(*reinterpret_cast<const uint4 *>(xn + size_t(tok) * W + s * D + d0 + 8 * h), xv);
#pragma unroll
                for (int i = 0; i < 8; ++i) mix[i] += sigm(acc[s][i] + red[dg][s][lane][i]) * xv[i];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) mix[i] = bf2f(f2bf(mix[i] * 0.25f));
            if (t0 + c < T) *reinterpret_cast<uint4 *>(mixed + size_t(tok) * D + d0 + 8 * h) = pack8(mix);
        }
        if constexpr (QO) {
            float am = 0.f;
            if (kh == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(mix[i]));
            }
            am = fmaxf(am, __shfl_xor(am, 16, 32));
            if (kh == 0 && h == 0) mxs[dg][c] = am;
            __syncthreads();
            if (kh == 0) {
                float m = 0.f;
#pragma unroll
                for (int g = 0; g < 8; ++g) m = fmaxf(m, mxs[g][c]);
                const float sc = m > 0.f ? m / 448.0f : 1.0f;
                float o[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) o[i] = fminf(448.f, fmaxf(-448.f, mix[i] / sc));
                if (t0 + c < T) {
                    *reinterpret_cast<uint2 *>(x8 + size_t(tok) * D + d0 + 8 * h) = make_uint2(pack_fp8x4(o[0], o[1], o[2], o[3]), pack_fp8x4(o[4], o[5], o[6], o[7]));
                    if (dg == 0 && h == 0) xs[size_t(tok) * 16 + blockIdx.x] = sc;
                }
            }
            __syncthreads();
        }
    }
}
inline size_t al(size_t b) { return (b + 255) & ~size_t(255); }
}  // namespace

size_t q4_hc_workspace_bytes(int T) { return al(size_t(Q4_HC_SPLITK) * T * 272 * 4) + al(size_t(T) * LR * 2); }
void q4_hc_norm(const uint16_t *r, const uint16_t *gain, int T, uint16_t *xn, hipStream_t st) {
    q4_hc_norm_kernel<<<unsigned(T), 1024, 0, st>>>(r, gain, xn);
    HIP_CHECK(hipGetLastError());
}
void q4_hc_expand(const uint16_t *x, const uint16_t *gain, int T, uint16_t *r, uint16_t *xn, hipStream_t st) {
    q4_hc_expand_kernel<<<unsigned(T), 1024, 0, st>>>(x, gain, r, xn);
    HIP_CHECK(hipGetLastError());
}
void q4_hc_read(const Q4Hc &hc, const uint16_t *xn, int T, void *workspace, uint16_t *mixed, float *inj, hipStream_t st, uint8_t *x8, float *xs) {
    char *ws = static_cast<char *>(workspace);
    float *part = reinterpret_cast<float *>(ws);
    uint16_t *lo = reinterpret_cast<uint16_t *>(ws + al(size_t(Q4_HC_SPLITK) * T * 272 * 4));
    const int tt = (T + 15) / 16;
    const bool has_inj = hc.inject != nullptr;
    if (T <= 64) {
        q4_hc_down_kernel<1><<<dim3(has_inj ? 17u : 16u, Q4_HC_SPLITK, unsigned(tt)), 128, 0, st>>>(xn, hc.down, hc.inject, T, part);
    } else {
        q4_hc_down_kernel<4><<<dim3(has_inj ? 17u : 16u, Q4_HC_SPLITK, unsigned((tt + 3) / 4)), 128, 0, st>>>(xn, hc.down, hc.inject, T, part);
    }
    static const bool fuse = std::getenv("QWEN4_HC_FUSE") != nullptr;  // item 3: act fused into the mix kernel (T <= 4)
    const bool fa = fuse && T <= 4;
    if (x8 && T <= 64) {  // 128-feature blocks + fused activation quantisation (bf16 mixed rows are still written)
        if (fa) q4_hc_mix_kernel<1, true, true><<<dim3(D / 128, 1u), 512, 0, st>>>(xn, hc.up, lo, T, mixed, part, has_inj ? inj : nullptr, x8, xs);
        else {
            q4_hc_act_kernel<<<unsigned(T), 256, 0, st>>>(part, T, lo, has_inj ? inj : nullptr);
            q4_hc_mix_kernel<1, false, true><<<dim3(D / 128, unsigned(tt)), 512, 0, st>>>(xn, hc.up, lo, T, mixed, nullptr, nullptr, x8, xs);
        }
        HIP_CHECK(hipGetLastError());
        return;
    }
    if (fa) {
        q4_hc_mix_kernel<1, true, false><<<dim3(D / 64, 1u), 256, 0, st>>>(xn, hc.up, lo, T, mixed, part, has_inj ? inj : nullptr, nullptr, nullptr);
        HIP_CHECK(hipGetLastError());
        return;
    }
    q4_hc_act_kernel<<<unsigned(T), 256, 0, st>>>(part, T, lo, has_inj ? inj : nullptr);
    if (T <= 64) {
        q4_hc_mix_kernel<1, false, false><<<dim3(D / 64, unsigned(tt)), 256, 0, st>>>(xn, hc.up, lo, T, mixed, nullptr, nullptr, nullptr, nullptr);
    } else {
        q4_hc_mix_kernel<4, false, false><<<dim3(D / 64, unsigned((tt + 3) / 4)), 256, 0, st>>>(xn, hc.up, lo, T, mixed, nullptr, nullptr, nullptr, nullptr);
    }
    HIP_CHECK(hipGetLastError());
}
void q4_hc_write(uint16_t *r, const uint16_t *own, const uint16_t *peer, int rank, const float *inj, const uint16_t *gain_next, int T,
                 uint16_t *xn, hipStream_t st) {
    q4_hc_write_kernel<<<unsigned(T), 1024, 0, st>>>(r, own, peer, rank, inj, gain_next, xn, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0);
    HIP_CHECK(hipGetLastError());
}
void q4_hc_write_ar(uint16_t *r, const uint16_t *own, const void *peer_hbase, long slot_bytes, const unsigned *peer_flag, unsigned *my_flag,
                    unsigned *seq, unsigned *ctr, int nslot, int rank, const float *inj, const uint16_t *gain_next, int T, uint16_t *xn,
                    hipStream_t st) {
    q4_hc_write_kernel<<<unsigned(T), 1024, 0, st>>>(r, own, nullptr, rank, inj, gain_next, xn, static_cast<const char *>(peer_hbase), slot_bytes,
                                                     peer_flag, my_flag, seq, ctr, nslot);
    HIP_CHECK(hipGetLastError());
}
}  // namespace behemoth

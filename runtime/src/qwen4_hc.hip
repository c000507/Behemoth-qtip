// Qwen4-35B-A3B hyper-connection (4-stream gated residual) kernels. Layouts / math: include/behemoth/qwen4_kernels.hpp.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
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
__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
    int r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    r = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, r, true);
    return uint32_t(r);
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
__device__ uint32_t g_pf_sink = 0;
// QWEN4_ARTRACE: s_memrealtime stamps (100 MHz) of block 0 per exchange round: entry, before the peer poll, after it, end
__device__ unsigned long long g_artr[1024][5];
__device__ int g_artr_on = 0;
__device__ __forceinline__ unsigned ld_flag_sys(const unsigned *p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM); }
// AR: the exchange is part of the kernel (peer_hbase != null): block 0 publishes this rank's flag for round s = *seq (the producer
// mirrored `own` into the host slot), every block waits for the peer's flag and reads the peer row from its host slot; the last block
// advances seq.
__global__ __launch_bounds__(1024) void q4_hc_write_kernel(uint16_t *__restrict__ r, const uint16_t *__restrict__ own,
                                                           const uint16_t *__restrict__ peer, int rank, const float *__restrict__ inj,
                                                           const uint16_t *__restrict__ gain, uint16_t *__restrict__ xn, const char *peer_hbase,
                                                           long slot_bytes, const unsigned *peer_flag, unsigned *my_flag, unsigned *seq,
                                                           unsigned *ctr, int nslot, const uint16_t *__restrict__ cy, const float *__restrict__ cw,
                                                           int cslots, char *mir_hbase, unsigned *push_ctr, Q4Prefetch pf, int T,
                                                           Q4ArMirror llm, const char *peer_ll) {
    if (int(blockIdx.x) >= T) {  // cache-warming blocks: stream the next kernels' weights through L2 / MALL
        const unsigned nb = gridDim.x - unsigned(T), b = blockIdx.x - unsigned(T);
        uint32_t a = 0;
        for (int i = 0; i < pf.cnt; ++i) {
            const uint4 *q = static_cast<const uint4 *>(pf.p[i]);
            const size_t n = pf.n[i] / 16, st = size_t(nb) * blockDim.x;
            size_t j = size_t(b) * blockDim.x + threadIdx.x;
            for (; j + 3 * st < n; j += 4 * st) {
                const uint4 v0 = q[j], v1 = q[j + st], v2 = q[j + 2 * st], v3 = q[j + 3 * st];
                a ^= v0.x ^ v1.y ^ v2.z ^ v3.w;
            }
            for (; j < n; j += st) a ^= q[j].x;
        }
        if (a == 0x9e3779b9u) g_pf_sink = a;  // keeps the loads alive (a sink nobody reads)
        return;
    }
    const int t = int(blockIdx.x), s = threadIdx.x >> 8, d = (threadIdx.x & 255) * 8;
    const bool trc = g_artr_on && t == 0 && threadIdx.x == 0 && (peer_hbase || peer_ll);
    unsigned long long tr0 = trc ? wall_clock64() : 0, tr1 = 0, tr2 = 0;
    float rv[8], ov[8], pv[8];
    const size_t ri = size_t(t) * W + s * D + d;
    unpack8(*reinterpret_cast<const uint4 *>(r + ri), rv);
    const uint4 gv = *reinterpret_cast<const uint4 *>(gain + s * D + d);  // before the exchange wait (one round trip less after it)
    const float ij = inj[size_t(t) * HC + s];
    unsigned rnd = 0;
    if (cy) {
        // fused MoE combine: own = bf16(sum_k wgt[k] * y[k]) (the arithmetic of q4_combine_kernel), mirrored into this rank's exchange slot;
        // the last block to finish the mirror publishes the round flag
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < cslots; ++k) {
            const float wk = cw[size_t(t) * cslots + k];
            if (wk == 0.f) continue;
            float yv[8];
            unpack8(*reinterpret_cast<const uint4 *>(cy + (size_t(t) * cslots + k) * D + d), yv);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(wk, yv[i], acc[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) ov[i] = bf2f(f2bf(acc[i]));
        rnd = *seq;
        const int slot0 = int(rnd % unsigned(nslot));
        if (peer_ll) {  // LL: the words carry the round, nothing to publish
            if (s == 0) q4_st_ll16(llm, size_t(t) * D + d, pack8(ov));
        } else {
        if (s == 0) st_sys16(reinterpret_cast<uint16_t *>(mir_hbase + size_t(slot0) * slot_bytes) + size_t(t) * D + d, pack8(ov));
        __threadfence();
        __syncthreads();
        }
        if (!peer_ll && threadIdx.x == 0 && atomicAdd(push_ctr, 1u) == unsigned(T) - 1) {
            *push_ctr = 0;
            __threadfence();
            __hip_atomic_store(my_flag + slot0 * 16, rnd + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    } else
        unpack8(*reinterpret_cast<const uint4 *>(own + size_t(t) * D + d), ov);
    __shared__ uint4 llp[256];
    if (peer_ll) {  // LL: the 256 stream-0 threads poll their 4 words of the peer row (round rnd + 1), share them through LDS
        rnd = *seq;
        if (trc) tr1 = wall_clock64();
        if (s == 0) {
            const uint64_t *q = reinterpret_cast<const uint64_t *>(peer_ll + size_t(rnd % unsigned(nslot)) * llm.ll_slot) + (size_t(t) * D + d) / 2;
            const unsigned want = rnd + 1;
            uint64_t w0, w1, w2, w3;
            for (;;) {
                w0 = __hip_atomic_load(q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                w1 = __hip_atomic_load(q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                w2 = __hip_atomic_load(q + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                w3 = __hip_atomic_load(q + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                if (unsigned(w0 >> 32) == want && unsigned(w1 >> 32) == want && unsigned(w2 >> 32) == want && unsigned(w3 >> 32) == want) break;
                __builtin_amdgcn_s_sleep(1);
            }
            llp[threadIdx.x] = make_uint4(uint32_t(w0), uint32_t(w1), uint32_t(w2), uint32_t(w3));
        }
        if (trc) tr2 = wall_clock64();
        __syncthreads();
        unpack8(llp[threadIdx.x & 255], pv);
    } else if (peer_hbase) {
        rnd = *seq;
        const int slot = int(rnd % unsigned(nslot));
        if (threadIdx.x == 0) {
            if (blockIdx.x == 0 && !cy) {
                // the producer kernel (previous launch in the stream) wrote the host slot with uncached stores: complete at its end;
                // a system-scope fence here would write back the whole dirty L2 (10+ us)
                __threadfence();
                __hip_atomic_store(my_flag + slot * 16, rnd + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            if (trc) tr1 = wall_clock64();
            while (ld_flag_sys(peer_flag + slot * 16) < rnd + 1) __builtin_amdgcn_s_sleep(1);
            if (trc) tr2 = wall_clock64();
        }
        __syncthreads();
        peer = reinterpret_cast<const uint16_t *>(peer_hbase + size_t(slot) * slot_bytes);
    }
    if (peer && !peer_ll) unpack8(peer_hbase ? ld_sys16(peer + size_t(t) * D + d) : *reinterpret_cast<const uint4 *>(peer + size_t(t) * D + d), pv);
    const bool has_peer = peer || peer_ll;
    float nv[8], ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float y = has_peer ? (rank == 0 ? ov[k] + pv[k] : pv[k] + ov[k]) : ov[k];
        nv[k] = bf2f(f2bf(rv[k] + y * ij));
        ss += nv[k] * nv[k];
    }
    *reinterpret_cast<uint4 *>(r + ri) = pack8(nv);
    const float inv = stream_inv(ss);
    {
        float g[8], o[8];
        unpack8(gv, g);
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = nv[i] * inv * (1.0f + g[i]);  // store_xn arithmetic
        *reinterpret_cast<uint4 *>(xn + ri) = pack8(o);
    }
    if (peer_hbase || peer_ll) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0 && atomicAdd(ctr, 1u) == unsigned(T) - 1) {
            *ctr = 0;
            __threadfence();
            *seq = rnd + 1;
        }
        if (trc) {
            unsigned long long *e = g_artr[rnd % 1024u];
            e[0] = tr0, e[1] = tr1, e[2] = tr2, e[3] = wall_clock64(), e[4] = cy ? 1 : 0;
        }
    }
}

// pre-activations [lo 256 | inject 4 (+12 pad)] = xn . [down; inject]^T, split-K partials. grid (17 | 16 tiles, KS, token tile groups),
// block 4 waves: wave = 256 consecutive K (16 WMMA k-steps, the weight fragments stay in registers over the TTB token tiles of the
// block), partials of the 4 waves summed in LDS.
// NF feature tiles per block (tile = blockIdx.x * NF + f; tiles past the last are skipped): the xn rows of a block are loaded once for NF
// tiles (L2 traffic of the prefill-sized call / NF); per output the same per-wave K range, WMMA chain and 4-wave sum (bit-identical).
template <int TTB, int NF = 1>
__global__ __launch_bounds__(128) void q4_hc_down_kernel(const uint16_t *__restrict__ xn, const uint16_t *__restrict__ down,
                                                         const uint16_t *__restrict__ inject, int T, float *__restrict__ part, int ntl = 17) {
    __shared__ float red[4][NF][32][8];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int ks = int(blockIdx.y);
    const int kbase = ks * 1024 + wave * 256;
    u4v a[NF][16];
#pragma unroll
    for (int f = 0; f < NF; ++f) {
        const int tile = min(int(blockIdx.x) * NF + f, ntl - 1);
        const uint16_t *wr = tile < 16 ? down + size_t(tile * 16 + c) * W + kbase + 8 * h : inject + size_t(min(c, HC - 1)) * W + kbase + 8 * h;
#pragma unroll
        for (int i = 0; i < 16; ++i) a[f][i] = *reinterpret_cast<const u4v *>(wr + 16 * i);
    }
#pragma unroll
    for (int q = 0; q < TTB; ++q) {
        const int t0 = (int(blockIdx.z) * TTB + q) * 16;
        if (t0 >= T) break;
        const uint16_t *xr = xn + size_t(min(t0 + c, T - 1)) * W + kbase + 8 * h;
        v8f acc[NF];
#pragma unroll
        for (int f = 0; f < NF; ++f) acc[f] = zero8();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const u4v b = *reinterpret_cast<const u4v *>(xr + 16 * i);
#pragma unroll
            for (int f = 0; f < NF; ++f) acc[f] = wmma_bf(a[f][i], b, acc[f]);
        }
        __syncthreads();
#pragma unroll
        for (int f = 0; f < NF; ++f)
#pragma unroll
            for (int i = 0; i < 8; ++i) red[wave][f][lane][i] = acc[f][i];
        __syncthreads();
        if (wave < NF && t0 + c < T) {
            const int f = wave, tile = int(blockIdx.x) * NF + f;
            if (tile < ntl) {
                float v[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = (red[0][f][lane][i] + red[1][f][lane][i]) + (red[2][f][lane][i] + red[3][f][lane][i]);
                float4 *o = reinterpret_cast<float4 *>(part + (size_t(ks) * T + t0 + c) * 272 + tile * 16 + 8 * h);
                o[0] = make_float4(v[0], v[1], v[2], v[3]);
                o[1] = make_float4(v[4], v[5], v[6], v[7]);
            }
        }
    }
}
// ---- fp8 hyper-connection weights (QWEN4_HC_FP8): down / up as e4m3 with 128x128 block scales (made at load from the bf16 weights), bf16
// activations quantised in registers per token x 128 columns (amax / 448, the q_act_quant arithmetic). Decode only (T <= 64).
typedef int v2i __attribute__((ext_vector_type(2)));
__device__ __forceinline__ v8f wmma8(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, v8f c) {
    const v2i a = {int(a0), int(a1)}, b = {int(b0), int(b1)};
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}
// lane (c, h) of a 128-column chunk: its 64 contiguous bf16 columns -> 16 fp8 dwords, scale from the 128-column amax (partner lane ^ 16)
__device__ __forceinline__ float quant_chunk(const uint16_t *p, uint32_t *qd) {
    u4v xv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = *reinterpret_cast<const u4v *>(p + 8 * i);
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
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float f[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            f[2 * q] = fminf(448.f, fmaxf(-448.f, __uint_as_float(xv[i][q] << 16) / sc));
            f[2 * q + 1] = fminf(448.f, fmaxf(-448.f, __uint_as_float(xv[i][q] & 0xffff0000u) / sc));
        }
        qd[2 * i] = pack_fp8x4(f[0], f[1], f[2], f[3]);
        qd[2 * i + 1] = pack_fp8x4(f[4], f[5], f[6], f[7]);
    }
    return sc;
}
// as q4_hc_down_kernel<1>: tiles 0..15 = down rows from fp8, tile 16 = the 4 inject rows (bf16, as before)
__global__ __launch_bounds__(128) void q4_hc_down8_kernel(const uint16_t *__restrict__ xn, const uint8_t *__restrict__ down8, const float *__restrict__ dsc,
                                                          const uint16_t *__restrict__ inject, int T, float *__restrict__ part) {
    __shared__ float red[4][32][8];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int tile = int(blockIdx.x), ks = int(blockIdx.y), t0 = int(blockIdx.z) * 16;
    const int kbase = ks * 1024 + wave * 256;
    const int tok = min(t0 + c, T - 1);
    v8f acc = zero8();
    if (tile < 16) {
        const uint8_t *wr = down8 + size_t(tile * 16 + c) * W + 64 * h;
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const int ch = kbase / 128 + cc;
            u4v a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) a[j] = *reinterpret_cast<const u4v *>(wr + size_t(ch) * 128 + 16 * j);
            uint32_t qd[16];
            const float sc = quant_chunk(xn + size_t(tok) * W + ch * 128 + 64 * h, qd);
            v8f tmp = zero8();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                tmp = wmma8(a[j][0], a[j][1], qd[4 * j], qd[4 * j + 1], tmp);
                tmp = wmma8(a[j][2], a[j][3], qd[4 * j + 2], qd[4 * j + 3], tmp);
            }
            const float k = dsc[(tile / 8) * (W / 128) + ch] * sc;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(tmp[i], k, acc[i]);
        }
    } else {
        const uint16_t *wr = inject + size_t(min(c, HC - 1)) * W + kbase + 8 * h;
        const uint16_t *xr = xn + size_t(tok) * W + kbase + 8 * h;
#pragma unroll
        for (int i = 0; i < 16; ++i) acc = wmma_bf(*reinterpret_cast<const u4v *>(wr + 16 * i), *reinterpret_cast<const u4v *>(xr + 16 * i), acc);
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
// gate = sigmoid(lo . up^T), mixed = bf16(mean_s gate * xn). grid (2048 / 64, token tile groups), block 8 waves = 4 groups of 16
// features x 2 K halves (128 each); the 4 streams of a feature group are 4 WMMA row tiles whose fragments stay in registers
// over the MTT token tiles of the block.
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
// fp8 `up` weights (q4_hc_mix_kernel with QO; MTT 1): K = 256 = 2 chunks, one per K-half wave
template <bool FA>
__global__ __launch_bounds__(512) void q4_hc_mix8_kernel(const uint16_t *__restrict__ xn, const uint8_t *__restrict__ up8, const float *__restrict__ usc,
                                                        const uint16_t *__restrict__ lo, int T, uint16_t *__restrict__ mixed,
                                                        const float *__restrict__ part, float *__restrict__ inj, uint8_t *__restrict__ x8,
                                                        float *__restrict__ xs) {
    constexpr int NDG = 8, MTT = 1;
    constexpr bool QO = true;
    __shared__ float red[NDG][HC][32][8];
    __shared__ __align__(16) uint16_t lo_s[FA ? 16 : 1][FA ? LR + 8 : 1];
    __shared__ float mxs[QO ? 8 : 1][QO ? 16 : 1];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int dg = wave & (NDG - 1), kh = wave / NDG;
    const int d0 = int(blockIdx.x) * (NDG * 16) + dg * 16;
    u4v a[HC][4];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const uint8_t *ur = up8 + size_t(s * D + d0 + c) * LR + kh * 128 + 64 * h;
#pragma unroll
        for (int j = 0; j < 4; ++j) a[s][j] = *reinterpret_cast<const u4v *>(ur + 16 * j);
    }
    // operands that do not depend on this kernel's work, loaded before the barriers (one memory round trip less each)
    float uscv[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) uscv[s] = usc[((s * D + d0) / 128) * 2 + kh];
    uint4 xnv[HC];
    {
        const int tok0 = min(int(blockIdx.y) * 16 + c, T - 1);
#pragma unroll
        for (int s = 0; s < HC; ++s) xnv[s] = kh == 0 ? *reinterpret_cast<const uint4 *>(xn + size_t(tok0) * W + s * D + d0 + 8 * h) : make_uint4(0, 0, 0, 0);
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
        const uint16_t *lr = FA ? &lo_s[min(c, T - 1)][kh * 128 + 64 * h] : lo + size_t(tok) * LR + kh * 128 + 64 * h;
        v8f acc[HC];
        uint32_t qd[16];
        const float scq = quant_chunk(lr, qd);
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            v8f tmp = zero8();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                tmp = wmma8(a[s][j][0], a[s][j][1], qd[4 * j], qd[4 * j + 1], tmp);
                tmp = wmma8(a[s][j][2], a[s][j][3], qd[4 * j + 2], qd[4 * j + 3], tmp);
            }
            const float k = uscv[s] * scq;
            acc[s] = zero8();
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[s][i] = tmp[i] * k;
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
                unpack8(xnv[s], xv);  // MTT == 1: tok == the row loaded above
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

// q4_hc_mix8_kernel split over more blocks (QWEN4_HC_MIXS = NDG feature groups of 16 per block, 2 or 4; 8 = the original): a block covers
// NDG * 16 output features, so one 128-feature activation-quantisation block spans 8 / NDG blocks. Every block writes its bf16 mixed rows;
// the LAST block of a (128-feature group, token tile) to finish (device counter, self-resetting) reads the group's mixed rows back and
// quantises them (amax over the same bf16 values, the same division): bit-identical x8 / xs, 2-4x the blocks for the latency-bound decode.
__device__ unsigned g_mixs_ctr[16 * 4];
template <bool FA, int NDG>
__global__ __launch_bounds__(NDG * 64) void q4_hc_mix8s_kernel(const uint16_t *__restrict__ xn, const uint8_t *__restrict__ up8, const float *__restrict__ usc,
                                                              const uint16_t *__restrict__ lo, int T, uint16_t *__restrict__ mixed,
                                                              const float *__restrict__ part, float *__restrict__ inj, uint8_t *__restrict__ x8,
                                                              float *__restrict__ xs) {
    constexpr int NSUB = 8 / NDG, NT = NDG * 64;
    __shared__ float red[NDG][HC][32][8];
    __shared__ __align__(16) uint16_t lo_s[FA ? 16 : 1][FA ? LR + 8 : 1];
    __shared__ int is_last;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    const int dg = wave % NDG, kh = wave / NDG;
    const int d0 = int(blockIdx.x) * (NDG * 16) + dg * 16;
    const int grp = int(blockIdx.x) / NSUB;
    u4v a[HC][4];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const uint8_t *ur = up8 + size_t(s * D + d0 + c) * LR + kh * 128 + 64 * h;
#pragma unroll
        for (int j = 0; j < 4; ++j) a[s][j] = *reinterpret_cast<const u4v *>(ur + 16 * j);
    }
    float uscv[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) uscv[s] = usc[((s * D + d0) / 128) * 2 + kh];
    const int t0 = int(blockIdx.y) * 16;
    const int tok = min(t0 + c, T - 1);
    uint4 xnv[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) xnv[s] = kh == 0 ? *reinterpret_cast<const uint4 *>(xn + size_t(tok) * W + s * D + d0 + 8 * h) : make_uint4(0, 0, 0, 0);
    if constexpr (FA) {
        for (int j = int(threadIdx.x); j < LR; j += NT)
            for (int i = 0; i < T; ++i) {
                float v = 0.f, b = 0.f;
                for (int ks = 0; ks < Q4_HC_SPLITK; ++ks) {
                    v += part[(size_t(ks) * T + i) * 272 + j];
                    if (inj && blockIdx.x == 0 && j < HC) b += part[(size_t(ks) * T + i) * 272 + LR + j];
                }
                lo_s[i][j] = f2bf(silu_f(v * 0.25f));
                if (inj && blockIdx.x == 0 && j < HC) inj[size_t(i) * HC + j] = 2.0f * sigm(b * 0.25f);
            }
        __syncthreads();
    }
    const uint16_t *lr = FA ? &lo_s[min(c, T - 1)][kh * 128 + 64 * h] : lo + size_t(tok) * LR + kh * 128 + 64 * h;
    v8f acc[HC];
    uint32_t qd[16];
    const float scq = quant_chunk(lr, qd);
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        v8f tmp = zero8();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            tmp = wmma8(a[s][j][0], a[s][j][1], qd[4 * j], qd[4 * j + 1], tmp);
            tmp = wmma8(a[s][j][2], a[s][j][3], qd[4 * j + 2], qd[4 * j + 3], tmp);
        }
        const float k = uscv[s] * scq;
        acc[s] = zero8();
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[s][i] = tmp[i] * k;
    }
    if (kh == 1) {
#pragma unroll
        for (int s = 0; s < HC; ++s)
#pragma unroll
            for (int i = 0; i < 8; ++i) red[dg][s][lane][i] = acc[s][i];
    }
    __syncthreads();
    if (kh == 0) {
        float mix[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) mix[i] = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            float xv[8];
            unpack8(xnv[s], xv);
#pragma unroll
            for (int i = 0; i < 8; ++i) mix[i] += sigm(acc[s][i] + red[dg][s][lane][i]) * xv[i];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) mix[i] = bf2f(f2bf(mix[i] * 0.25f));
        if (t0 + c < T) *reinterpret_cast<uint4 *>(mixed + size_t(tok) * D + d0 + 8 * h) = pack8(mix);
    }
    // the last block of the 128-feature group quantises the group's 128 columns of the tile's rows
    __threadfence();
    __syncthreads();
    unsigned *ctr = g_mixs_ctr + grp * 4 + int(blockIdx.y);
    if (threadIdx.x == 0) is_last = atomicAdd(ctr, 1u) == unsigned(NSUB - 1);
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (threadIdx.x == 0) *ctr = 0;
    for (int it = int(threadIdx.x); it < 256; it += NT) {  // item = (row t of the tile, 8-column piece p)
        const int t = it >> 4, p = it & 15, row = t0 + t;
        float v[8];
        float am = 0.f;
        if (row < T) {
            unpack8(*reinterpret_cast<const uint4 *>(mixed + size_t(row) * D + grp * 128 + 8 * p), v);
#pragma unroll
            for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
        }
        for (int off = 8; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
        if (row < T) {
            const float sc = am > 0.f ? am / 448.0f : 1.0f;
            float o[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = fminf(448.f, fmaxf(-448.f, v[i] / sc));
            *reinterpret_cast<uint2 *>(x8 + size_t(row) * D + grp * 128 + 8 * p) = make_uint2(pack_fp8x4(o[0], o[1], o[2], o[3]), pack_fp8x4(o[4], o[5], o[6], o[7]));
            if (p == 0) xs[size_t(row) * 16 + grp] = sc;
        }
    }
}

// ONE launch for the fp8 HC read (T <= 16, QWEN4_HC_ONE): blocks [0, ndb) = the down8 work (4 groups of 4 waves per block, group = one
// (tile, ks) block of q4_hc_down8_kernel with the same per-wave arithmetic and the same 4-wave reduction), blocks [ndb, ndb + 16) = the
// q4_hc_mix8_kernel<true> blocks: they load their `up` fragments first, then wait for the down blocks (device counter), then reduce the
// partials (the act arithmetic), mix and quantise exactly as before. Bit-identical to down8 + mix8<true>; one launch and the up-weight
// load latency hidden behind the down phase. Producers have the lower block ids (dispatched first; the 16 waiting blocks cannot starve them).
__device__ unsigned g_hc_one_ctr[2] = {0, 0};
__global__ __launch_bounds__(512) void q4_hc_one8_kernel(const uint16_t *__restrict__ xn, const uint8_t *__restrict__ down8, const float *__restrict__ dsc,
                                                         const uint16_t *__restrict__ inject, const uint8_t *__restrict__ up8, const float *__restrict__ usc,
                                                         int T, int ntl, int ndb, float *__restrict__ part, uint16_t *__restrict__ mixed, float *__restrict__ inj,
                                                         uint8_t *__restrict__ x8, float *__restrict__ xs) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    if (int(blockIdx.x) < ndb) {
        __shared__ float dred[4][4][32][8];
        const int g = wave >> 2, wv = wave & 3;
        const int gi = int(blockIdx.x) * 4 + g;
        const bool act = gi < ntl * Q4_HC_SPLITK;
        const int tile = act ? gi % ntl : 0, ks = act ? gi / ntl : 0, t0 = 0;
        const int kbase = ks * 1024 + wv * 256;
        const int tok = min(t0 + c, T - 1);
        v8f acc = zero8();
        if (act && tile < 16) {
            const uint8_t *wr = down8 + size_t(tile * 16 + c) * W + 64 * h;
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const int ch = kbase / 128 + cc;
                u4v a[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) a[j] = *reinterpret_cast<const u4v *>(wr + size_t(ch) * 128 + 16 * j);
                uint32_t qd[16];
                const float sc = quant_chunk(xn + size_t(tok) * W + ch * 128 + 64 * h, qd);
                v8f tmp = zero8();
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    tmp = wmma8(a[j][0], a[j][1], qd[4 * j], qd[4 * j + 1], tmp);
                    tmp = wmma8(a[j][2], a[j][3], qd[4 * j + 2], qd[4 * j + 3], tmp);
                }
                const float k = dsc[(tile / 8) * (W / 128) + ch] * sc;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = fmaf(tmp[i], k, acc[i]);
            }
        } else if (act) {
            const uint16_t *wr = inject + size_t(min(c, HC - 1)) * W + kbase + 8 * h;
            const uint16_t *xr = xn + size_t(tok) * W + kbase + 8 * h;
#pragma unroll
            for (int i = 0; i < 16; ++i) acc = wmma_bf(*reinterpret_cast<const u4v *>(wr + 16 * i), *reinterpret_cast<const u4v *>(xr + 16 * i), acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) dred[g][wv][lane][i] = acc[i];
        __syncthreads();
        if (act && wv == 0 && t0 + c < T) {
            float v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = (dred[g][0][lane][i] + dred[g][1][lane][i]) + (dred[g][2][lane][i] + dred[g][3][lane][i]);
            float4 *o = reinterpret_cast<float4 *>(part + (size_t(ks) * T + t0 + c) * 272 + tile * 16 + 8 * h);
            o[0] = make_float4(v[0], v[1], v[2], v[3]);
            o[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) __hip_atomic_fetch_add(&g_hc_one_ctr[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }
    // ---- mix blocks (q4_hc_mix8_kernel<true> arithmetic)
    constexpr int NDG = 8;
    __shared__ float red[NDG][HC][32][8];
    __shared__ __align__(16) uint16_t lo_s[16][LR + 8];
    __shared__ float mxs[8][16];
    const int bx = int(blockIdx.x) - ndb;
    const int dg = wave & (NDG - 1), kh = wave / NDG;
    const int d0 = bx * (NDG * 16) + dg * 16;
    u4v a[HC][4];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const uint8_t *ur = up8 + size_t(s * D + d0 + c) * LR + kh * 128 + 64 * h;
#pragma unroll
        for (int j = 0; j < 4; ++j) a[s][j] = *reinterpret_cast<const u4v *>(ur + 16 * j);
    }
    float uscv[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) uscv[s] = usc[((s * D + d0) / 128) * 2 + kh];
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(&g_hc_one_ctr[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < unsigned(ndb)) __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    if (threadIdx.x < LR)
        for (int i = 0; i < T; ++i) {
            float v = 0.f, b = 0.f;
            for (int ks = 0; ks < Q4_HC_SPLITK; ++ks) {
                v += __hip_atomic_load(&part[(size_t(ks) * T + i) * 272 + threadIdx.x], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (inj && bx == 0 && threadIdx.x < HC) b += __hip_atomic_load(&part[(size_t(ks) * T + i) * 272 + LR + threadIdx.x], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            lo_s[i][threadIdx.x] = f2bf(silu_f(v * 0.25f));
            if (inj && bx == 0 && threadIdx.x < HC) inj[size_t(i) * HC + threadIdx.x] = 2.0f * sigm(b * 0.25f);
        }
    __syncthreads();
    // all 16 mix blocks have read the partials: the last one resets the counters for the next launch
    if (threadIdx.x == 0 && __hip_atomic_fetch_add(&g_hc_one_ctr[1], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - unsigned(ndb) - 1) {
        __hip_atomic_store(&g_hc_one_ctr[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&g_hc_one_ctr[0], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int tok = min(t0 + c, T - 1);
        const uint16_t *lr = &lo_s[tok][kh * 128 + 64 * h];
        v8f acc[HC];
        uint32_t qd[16];
        const float scq = quant_chunk(lr, qd);
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            v8f tmp = zero8();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                tmp = wmma8(a[s][j][0], a[s][j][1], qd[4 * j], qd[4 * j + 1], tmp);
                tmp = wmma8(a[s][j][2], a[s][j][3], qd[4 * j + 2], qd[4 * j + 3], tmp);
            }
            const float k = uscv[s] * scq;
            acc[s] = zero8();
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[s][i] = tmp[i] * k;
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
                if (dg == 0 && h == 0) xs[size_t(tok) * 16 + bx] = sc;
            }
        }
        __syncthreads();
    }
}
inline size_t al(size_t b) { return (b + 255) & ~size_t(255); }
}  // namespace

void q4_artrace_enable(bool on) {
    const int v = on ? 1 : 0;
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_artr_on), &v, sizeof(v)));
}
// mean us of (entry -> poll start, poll, after poll -> end, end -> next entry) over the recorded rounds, per kind (attn / moe)
void q4_artrace_dump(int rank) {
    static unsigned long long h[1024][5];
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpyFromSymbol(h, HIP_SYMBOL(g_artr), sizeof(h)));
    int dev = 0, khz = 100000;
    HIP_CHECK(hipGetDevice(&dev));
    HIP_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev));
    const double tick_us = 1000.0 / double(khz);
    double a[2][4] = {}, n[2] = {};
    for (int i = 1; i < 1024; ++i) {
        if (!h[i][0] || !h[i - 1][3] || h[i][0] < h[i - 1][3] || h[i][0] - h[i - 1][3] > 100000) continue;
        const int k = int(h[i][4]);
        a[k][0] += double(h[i][1] - h[i][0]), a[k][1] += double(h[i][2] - h[i][1]), a[k][2] += double(h[i][3] - h[i][2]), a[k][3] += double(h[i][0] - h[i - 1][3]);
        n[k] += 1;
    }
    for (int k = 0; k < 2; ++k)
        if (n[k] > 0)
            std::fprintf(stderr, "artrace rank %d %s: n %.0f  pre-poll %.2f us  poll %.2f us  post %.2f us  since prev exchange end %.2f us\n", rank, k ? "moe " : "attn",
                         n[k], a[k][0] / n[k] * tick_us, a[k][1] / n[k] * tick_us, a[k][2] / n[k] * tick_us, a[k][3] / n[k] * tick_us);
}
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
    static const bool fuse = std::getenv("QWEN4_HC_FUSE") != nullptr;  // item 3: act fused into the mix kernel (T <= 4)
    const bool fa = fuse && T <= 4;
    static const bool hc8_ = std::getenv("QWEN4_HC_FP8") != nullptr;
    const bool use8 = hc8_ && hc.down8 && hc.up8 && x8 && T <= 64;
    if (!use8) {
        if (T <= 64) {
            q4_hc_down_kernel<1><<<dim3(has_inj ? 17u : 16u, Q4_HC_SPLITK, unsigned(tt)), 128, 0, st>>>(xn, hc.down, hc.inject, T, part);
        } else {
            static const int pfm = std::getenv("QWEN4_HC_PF") ? std::atoi(std::getenv("QWEN4_HC_PF")) : 0;  // prefill HC kernels: 1 = 2 feature tiles per down block
            const int ntl = has_inj ? 17 : 16;
            if (pfm >= 1)
                q4_hc_down_kernel<4, 2><<<dim3(unsigned((ntl + 1) / 2), Q4_HC_SPLITK, unsigned((tt + 3) / 4)), 128, 0, st>>>(xn, hc.down, hc.inject, T, part, ntl);
            else
                q4_hc_down_kernel<4><<<dim3(unsigned(ntl), Q4_HC_SPLITK, unsigned((tt + 3) / 4)), 128, 0, st>>>(xn, hc.down, hc.inject, T, part, ntl);
        }
    }
    static const bool hc8 = std::getenv("QWEN4_HC_FP8") != nullptr;  // fp8 down / up weights (decode, T <= 64, needs x8 / xs and hc.down8 / hc.up8)
    static const bool one = std::getenv("QWEN4_HC_ONE") != nullptr;  // down8 + act + mix8 in one launch (T <= 16)
    if (hc8 && hc.down8 && hc.up8 && x8 && T <= 16 && one) {
        const int ntl = has_inj ? 17 : 16, ndb = (ntl * Q4_HC_SPLITK + 3) / 4;
        q4_hc_one8_kernel<<<unsigned(ndb + D / 128), 512, 0, st>>>(xn, hc.down8, hc.down_s, hc.inject, hc.up8, hc.up_s, T, ntl, ndb, part, mixed,
                                                                   has_inj ? inj : nullptr, x8, xs);
        HIP_CHECK(hipGetLastError());
        return;
    }
    if (hc8 && hc.down8 && hc.up8 && x8 && T <= 64) {
        q4_hc_down8_kernel<<<dim3(has_inj ? 17u : 16u, Q4_HC_SPLITK, unsigned(tt)), 128, 0, st>>>(xn, hc.down8, hc.down_s, hc.inject, T, part);
        static const int mixs = std::getenv("QWEN4_HC_MIXS") ? std::atoi(std::getenv("QWEN4_HC_MIXS")) : 8;  // feature groups per mix block (2, 4; 8 = original)
        if (mixs == 2 || mixs == 4) {
            if (!fa) q4_hc_act_kernel<<<unsigned(T), 256, 0, st>>>(part, T, lo, has_inj ? inj : nullptr);
            const dim3 g(unsigned(D / (16 * mixs)), unsigned(tt));
#define LS(F, N) q4_hc_mix8s_kernel<F, N><<<g, N * 64, 0, st>>>(xn, hc.up8, hc.up_s, lo, T, mixed, F ? part : nullptr, F && has_inj ? inj : nullptr, x8, xs)
            if (fa) { if (mixs == 2) LS(true, 2); else LS(true, 4); }
            else { if (mixs == 2) LS(false, 2); else LS(false, 4); }
#undef LS
            HIP_CHECK(hipGetLastError());
            return;
        }
        if (fa) q4_hc_mix8_kernel<true><<<dim3(D / 128, 1u), 512, 0, st>>>(xn, hc.up8, hc.up_s, lo, T, mixed, part, has_inj ? inj : nullptr, x8, xs);
        else {
            q4_hc_act_kernel<<<unsigned(T), 256, 0, st>>>(part, T, lo, has_inj ? inj : nullptr);
            q4_hc_mix8_kernel<false><<<dim3(D / 128, unsigned(tt)), 512, 0, st>>>(xn, hc.up8, hc.up_s, lo, T, mixed, nullptr, nullptr, x8, xs);
        }
        HIP_CHECK(hipGetLastError());
        return;
    }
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
        static const int pfm = std::getenv("QWEN4_HC_PF") ? std::atoi(std::getenv("QWEN4_HC_PF")) : 0;  // 2: also 8 token tiles per mix block
        if (pfm >= 2)
            q4_hc_mix_kernel<8, false, false><<<dim3(D / 64, unsigned((tt + 7) / 8)), 256, 0, st>>>(xn, hc.up, lo, T, mixed, nullptr, nullptr, nullptr, nullptr);
        else
            q4_hc_mix_kernel<4, false, false><<<dim3(D / 64, unsigned((tt + 3) / 4)), 256, 0, st>>>(xn, hc.up, lo, T, mixed, nullptr, nullptr, nullptr, nullptr);
    }
    HIP_CHECK(hipGetLastError());
}
void q4_hc_write(uint16_t *r, const uint16_t *own, const uint16_t *peer, int rank, const float *inj, const uint16_t *gain_next, int T,
                 uint16_t *xn, hipStream_t st) {
    q4_hc_write_kernel<<<unsigned(T), 1024, 0, st>>>(r, own, peer, rank, inj, gain_next, xn, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr,
                                                     Q4Prefetch{}, T, Q4ArMirror{}, nullptr);
    HIP_CHECK(hipGetLastError());
}
void q4_hc_write_ar(uint16_t *r, const uint16_t *own, const void *peer_hbase, long slot_bytes, const unsigned *peer_flag, unsigned *my_flag,
                    unsigned *seq, unsigned *ctr, int nslot, int rank, const float *inj, const uint16_t *gain_next, int T, uint16_t *xn,
                    hipStream_t st, const Q4MoeRaw *raw, const Q4ArMirror *mirror, unsigned *push_ctr, const Q4Prefetch *pf, const char *peer_ll,
                    long ll_slot) {
    if (raw && (!mirror || !push_ctr || T > 32)) throw std::runtime_error("q4_hc_write_ar: raw needs the mirror and the push counter, T <= 32");
    const Q4Prefetch pfv = pf && pf->cnt && pf->blocks > 0 ? *pf : Q4Prefetch{};
    if (peer_ll && (!mirror || !mirror->ll)) throw std::runtime_error("q4_hc_write_ar: LL needs the mirror with its LL slots");
    Q4ArMirror llm = mirror ? *mirror : Q4ArMirror{};
    if (!peer_ll) llm.ll = nullptr;
    llm.ll_slot = ll_slot;
    llm.nslot = nslot;
    llm.seq = seq;
    q4_hc_write_kernel<<<unsigned(T + pfv.blocks), 1024, 0, st>>>(r, own, nullptr, rank, inj, gain_next, xn, static_cast<const char *>(peer_hbase), slot_bytes,
                                                     peer_flag, my_flag, seq, ctr, nslot, raw ? raw->y : nullptr, raw ? raw->wgt : nullptr,
                                                     raw ? raw->slots : 0, mirror ? mirror->hbase : nullptr, push_ctr, pfv, T, llm, peer_ll);
    HIP_CHECK(hipGetLastError());
}
}  // namespace behemoth

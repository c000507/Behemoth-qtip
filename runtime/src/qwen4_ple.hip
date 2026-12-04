// Qwen4 PLE device kernels (see include/behemoth/qwen4_ple.hpp).
#include <hip/hip_runtime.h>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen4_ple.hpp"

namespace behemoth {
namespace {
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float(uint32_t(h) << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
__device__ __forceinline__ float e4m3f(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    float v = e == 0 ? ldexpf(float(m), -9) : ldexpf(1.0f + float(m) * 0.125f, e - 7);
    if (e == 15 && m == 7) v = __uint_as_float(0x7fc00000u);
    return (b & 0x80) ? -v : v;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
constexpr int D = 2048, W = 4 * D, HIST = 9;

__global__ void ple_dequant_kernel(const uint8_t *fp8, float scale, long n, uint16_t *emb) {
    const long i = long(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) emb[i] = f2bf(e4m3f(fp8[i]) * scale);
}
// block of 1024 threads: thread i -> stream i / 256, features (i % 256) * 8 .. +8
__device__ __forceinline__ float stream_sum(float v) {
    __shared__ float red[32];
    __syncthreads();
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    const int s = threadIdx.x >> 8;
    float t = 0.f;
    for (int k = 0; k < 8; ++k) t += red[s * 8 + k];
    return t;
}
__global__ __launch_bounds__(1024) void ple_gate_kernel(const float *key, const float *val, const uint16_t *r, const uint16_t *nk,
                                                        const uint16_t *nq, const uint16_t *nc, uint16_t *gv, uint16_t *hist, int row_off) {
    const int t = blockIdx.x, s = threadIdx.x >> 8, d0 = (threadIdx.x & 255) * 8, col = s * D + d0;
    float kv[8], rv[8], vv[8];
    for (int i = 0; i < 8; ++i) {
        kv[i] = key[size_t(t) * W + col + i];
        rv[i] = bf2f(r[size_t(t) * W + col + i]);
        vv[i] = val[size_t(t) * D + d0 + i];
    }
    float ks = 0.f, rs = 0.f;
    for (int i = 0; i < 8; ++i) ks += kv[i] * kv[i], rs += rv[i] * rv[i];
    const float kinv = rsqrtf(stream_sum(ks) / float(D) + 1e-6f);
    const float rinv = rsqrtf(stream_sum(rs) / float(D) + 1e-6f);
    float dot = 0.f;
    for (int i = 0; i < 8; ++i) dot += (kv[i] * kinv * (1.0f + bf2f(nk[col + i]))) * (rv[i] * rinv * (1.0f + bf2f(nq[col + i])));
    float sc = stream_sum(dot) / sqrtf(float(D));
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float gate = sigm(sc < 0.f ? -mag : (sc > 0.f ? mag : 0.f));
    float g[8], ss = 0.f;
    for (int i = 0; i < 8; ++i) {
        const uint16_t b = f2bf(gate * vv[i]);
        gv[size_t(t) * W + col + i] = b;
        g[i] = bf2f(b);
        ss += g[i] * g[i];
    }
    const float ginv = rsqrtf(stream_sum(ss) / float(D) + 1e-6f);
    for (int i = 0; i < 8; ++i) hist[size_t(row_off + t) * W + col + i] = f2bf(g[i] * ginv * (1.0f + bf2f(nc[col + i])));
}
__global__ void ple_conv_add_kernel(const uint16_t *cw, const uint16_t *gv, const uint16_t *hist, uint16_t *r) {
    const int t = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
    float acc = 0.f;
    for (int k = 0; k < 4; ++k) acc += bf2f(cw[size_t(c) * 4 + k]) * bf2f(hist[size_t(HIST + t - 3 * (3 - k)) * W + c]);
    const float cv = acc / (1.0f + __expf(-acc));
    r[size_t(t) * W + c] = f2bf(bf2f(r[size_t(t) * W + c]) + (bf2f(gv[size_t(t) * W + c]) + cv));
}
// decode rows (one token per row, rows of different slots): taps t-9, t-6, t-3 from the slot's history ring [9][W] (row 8 = t-1),
// tap t = gvn of this row; the ring then shifts by one and takes gvn.
__global__ void ple_decode_kernel(const uint16_t *cw, const uint16_t *gv, const uint16_t *gvn, uint16_t *hslots, const int *slots, uint16_t *r) {
    const int b = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
    uint16_t *h = hslots + size_t(slots[b]) * HIST * W + c;
    uint16_t hv[HIST];
    for (int j = 0; j < HIST; ++j) hv[j] = h[size_t(j) * W];
    const uint16_t cur = gvn[size_t(b) * W + c];
    const float acc = bf2f(cw[size_t(c) * 4 + 0]) * bf2f(hv[0]) + bf2f(cw[size_t(c) * 4 + 1]) * bf2f(hv[3]) +
                      bf2f(cw[size_t(c) * 4 + 2]) * bf2f(hv[6]) + bf2f(cw[size_t(c) * 4 + 3]) * bf2f(cur);
    const float cv = acc / (1.0f + __expf(-acc));
    r[size_t(b) * W + c] = f2bf(bf2f(r[size_t(b) * W + c]) + (bf2f(gv[size_t(b) * W + c]) + cv));
    for (int j = 0; j + 1 < HIST; ++j) h[size_t(j) * W] = hv[j + 1];
    h[size_t(HIST - 1) * W] = cur;
}
// speculative verify: groups of T consecutive rows of one slot (slots[g * T]); the ring is NOT modified, the new gvn rows go to
// pend[slot][T][W] (committed by ple_commit once the number of accepted rows is known)
__global__ void ple_verify_kernel(const uint16_t *cw, const uint16_t *gv, const uint16_t *gvn, const uint16_t *hslots, uint16_t *pend,
                                  const int *slots, int T, uint16_t *r) {
    const int g = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
    const int slot = slots[g * T];
    const uint16_t *h = hslots + size_t(slot) * HIST * W + c;
    uint16_t hv[HIST];
    for (int j = 0; j < HIST; ++j) hv[j] = h[size_t(j) * W];
    float w4[4];
    for (int k = 0; k < 4; ++k) w4[k] = bf2f(cw[size_t(c) * 4 + k]);
    for (int t = 0; t < T; ++t) {
        float acc = 0.f;
        for (int k = 0; k < 4; ++k) {
            const int tt = t - 3 * (3 - k);  // token index of the tap (< 0: ring row 9 + tt)
            const uint16_t v = tt >= 0 ? gvn[size_t(g * T + tt) * W + c] : hv[HIST + tt];
            acc += w4[k] * bf2f(v);
        }
        const float cv = acc / (1.0f + __expf(-acc));
        const size_t o = size_t(g * T + t) * W + c;
        r[o] = f2bf(bf2f(r[o]) + (bf2f(gv[o]) + cv));
        pend[(size_t(slot) * 4 + t) * W + c] = gvn[o];
    }
}
// commit the first n rows of pend[slot] into the ring: ring' = last 9 rows of [ring; pend[0..n-1]]
__global__ void ple_commit_kernel(uint16_t *hslots, const uint16_t *pend, int slot, int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    uint16_t *h = hslots + size_t(slot) * HIST * W + c;
    uint16_t hv[HIST];
    for (int j = 0; j < HIST; ++j) hv[j] = h[size_t(j) * W];
    for (int j = 0; j < HIST; ++j) {
        const int i = n + j;  // index into [ring (9); pend (n)]
        h[size_t(j) * W] = i < HIST ? hv[i] : pend[(size_t(slot) * 4 + (i - HIST)) * W + c];
    }
}
// MTP input: out = bf16(x * rsqrt(mean(x^2) + 1e-6) * (1 + w)) per row of 2048
__global__ __launch_bounds__(256) void mtp_enorm_kernel(const uint16_t *x, const uint16_t *w, uint16_t *out) {
    __shared__ float red[8];
    const int row = blockIdx.x, d0 = threadIdx.x * 8;
    float v[8], ss = 0.f;
    for (int i = 0; i < 8; ++i) v[i] = bf2f(x[size_t(row) * D + d0 + i]), ss += v[i] * v[i];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
    for (int k = 0; k < 8; ++k) t += red[k];
    const float inv = rsqrtf(t / float(D) + 1e-6f);
    for (int i = 0; i < 8; ++i) out[size_t(row) * D + d0 + i] = f2bf(v[i] * inv * (1.0f + bf2f(w[d0 + i])));
}
// r[row][s * 2048 + d] = bf16(bf16(ee[row][d]) + bf16(hh[row * 4 + s][d]))
__global__ void mtp_combine_kernel(const float *ee, const float *hh, uint16_t *r) {
    const int row = blockIdx.x, s = blockIdx.y, d = threadIdx.x * 8;
    for (int i = 0; i < 8; ++i)
        r[size_t(row) * W + s * D + d + i] = f2bf(bf2f(f2bf(ee[size_t(row) * D + d + i])) + bf2f(f2bf(hh[(size_t(row) * 4 + s) * D + d + i])));
}
__global__ void ple_hist_next_kernel(const uint16_t *hist, int T, uint16_t *hnext) {
    const int i = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
    hnext[size_t(i) * W + c] = hist[size_t(T + i) * W + c];
}
}  // namespace

void q4_ple_dequant(const uint8_t *fp8, float scale, long n, uint16_t *emb, hipStream_t st) {
    ple_dequant_kernel<<<unsigned((n + 255) / 256), 256, 0, st>>>(fp8, scale, n, emb);
    HIP_CHECK(hipGetLastError());
}
void q4_ple_gate(const float *key, const float *val, const uint16_t *r, const uint16_t *nk, const uint16_t *nq, const uint16_t *nc, int T,
                 uint16_t *gv, uint16_t *hist, int row_off, hipStream_t st) {
    ple_gate_kernel<<<unsigned(T), 1024, 0, st>>>(key, val, r, nk, nq, nc, gv, hist, row_off);
    HIP_CHECK(hipGetLastError());
}
void q4_ple_conv_add(const uint16_t *cw, const uint16_t *gv, const uint16_t *hist, int T, uint16_t *r, hipStream_t st) {
    ple_conv_add_kernel<<<dim3(unsigned(T), W / 256), 256, 0, st>>>(cw, gv, hist, r);
    HIP_CHECK(hipGetLastError());
}
void q4_ple_decode(const uint16_t *cw, const uint16_t *gv, const uint16_t *gvn, uint16_t *hslots, const int *slots, int B, uint16_t *r,
                   hipStream_t st) {
    ple_decode_kernel<<<dim3(unsigned(B), W / 256), 256, 0, st>>>(cw, gv, gvn, hslots, slots, r);
    HIP_CHECK(hipGetLastError());
}
void q4_ple_verify(const uint16_t *cw, const uint16_t *gv, const uint16_t *gvn, const uint16_t *hslots, uint16_t *pend, const int *slots, int groups,
                   int T, uint16_t *r, hipStream_t st) {
    ple_verify_kernel<<<dim3(unsigned(groups), W / 256), 256, 0, st>>>(cw, gv, gvn, hslots, pend, slots, T, r);
    HIP_CHECK(hipGetLastError());
}
void q4_ple_commit(uint16_t *hslots, const uint16_t *pend, int slot, int n, hipStream_t st) {
    ple_commit_kernel<<<W / 256, 256, 0, st>>>(hslots, pend, slot, n);
    HIP_CHECK(hipGetLastError());
}
void q4_mtp_enorm(const uint16_t *x, const uint16_t *w, int rows, uint16_t *out, hipStream_t st) {
    mtp_enorm_kernel<<<unsigned(rows), 256, 0, st>>>(x, w, out);
    HIP_CHECK(hipGetLastError());
}
void q4_mtp_combine(const float *ee, const float *hh, int rows, uint16_t *r, hipStream_t st) {
    mtp_combine_kernel<<<dim3(unsigned(rows), 4), 256, 0, st>>>(ee, hh, r);
    HIP_CHECK(hipGetLastError());
}
void q4_ple_hist_next(const uint16_t *hist, int T, uint16_t *hnext, hipStream_t st) {
    ple_hist_next_kernel<<<dim3(HIST, W / 256), 256, 0, st>>>(hist, T, hnext);
    HIP_CHECK(hipGetLastError());
}
}  // namespace behemoth

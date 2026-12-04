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
void q4_ple_hist_next(const uint16_t *hist, int T, uint16_t *hnext, hipStream_t st) {
    ple_hist_next_kernel<<<dim3(HIST, W / 256), 256, 0, st>>>(hist, T, hnext);
    HIP_CHECK(hipGetLastError());
}
}  // namespace behemoth

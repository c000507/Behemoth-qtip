// Qwen4 QSA sparse attention kernels (API + design: include/behemoth/qwen4_sparse.hpp, docs/QWEN4_SPARSE.md).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen4_sparse.hpp"
#include "qwen_kv_dev.hpp"

namespace behemoth {
namespace {
typedef float v8f __attribute__((ext_vector_type(8)));
typedef unsigned int u4v __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8f wmma_bf(u4v a, u4v b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(bf16x8, a), __builtin_bit_cast(bf16x8, b), c);
}
using kvd::bf;
using kvd::tobf;
__device__ __forceinline__ float rbf(float x) { return bf(tobf(x)); }  // round to bf16 and back

__device__ __forceinline__ uint32_t trunc_bf2(float a, float b) { return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000u); }
__device__ __forceinline__ u4v fp8x8_bf(uint32_t lo, uint32_t hi) {  // 8 e4m3 -> 8 bf16 (exact)
    float f[8];
    kvd::dec4(lo, f);
    kvd::dec4(hi, f + 4);
    return u4v{trunc_bf2(f[0], f[1]), trunc_bf2(f[2], f[3]), trunc_bf2(f[4], f[5]), trunc_bf2(f[6], f[7])};
}

constexpr int KD = Q4S_IDX_DIM;
constexpr int BUDGET = Q4S_BUDGET;
constexpr int TK_CAP = 2048;  // candidates of the threshold bin handled in LDS (else: 2 more histogram passes + ordered compaction)

// ------------------------------------------------------------------------------------------------ rows helper
__global__ void fill_rows_kernel(int *slot, int *pos, int rows, int slot0, int pos0) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        slot[r] = slot0;
        pos[r] = pos0 + r;
    }
}

// ------------------------------------------------------------------------------------------------ indexer append
// Compressed key of the group completed by row r (pos % 4 == 3): block = row, thread = dim.
__global__ __launch_bounds__(128) void idx_key_kernel(const uint16_t *__restrict__ qk, int ldqk, const int *__restrict__ slot,
                                                      const int *__restrict__ pos, const uint16_t *__restrict__ k_ln, float eps,
                                                      float theta, const int *__restrict__ ptab, int maxpages,
                                                      uint16_t *__restrict__ kidx, const uint16_t *__restrict__ ring, QRopeMap rm) {
    const int r = blockIdx.x, d = threadIdx.x;
    const int p = pos[r];
    if ((p & 3) != 3) return;
    const int s = slot[r];
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int pj = p - 3 + j, rj = r - (3 - j);
        const bool in = rj >= 0 && slot[rj] == s && pos[rj] == pj;
        x[j] = bf(in ? qk[long(rj) * ldqk + 512 + d] : ring[(long(s) * Q4S_RING + (pj & (Q4S_RING - 1))) * KD + d]);
    }
    const float m = (((x[0] + x[1]) + x[2]) + x[3]) * 0.25f;
    __shared__ float red[4], sh[KD];
    float ss = m * m;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 32);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    ss = ((red[0] + red[1]) + red[2]) + red[3];
    const float y = rbf(m * rsqrtf(ss * (1.0f / KD) + eps) * (1.0f + bf(k_ln[d])));
    sh[d] = y;
    __syncthreads();
    const int p0 = p - 3;
    float o = y;
    if (d < 64) {
        const int j = d & 31;
        const float ang = qrope_pos(rm, s, p0, j % 3) * powf(theta, -float(j) / 32.0f);
        const float c = cosf(ang), sn = sinf(ang);
        o = d < 32 ? y * c - sh[d + 32] * sn : y * c + sh[d - 32] * sn;
    }
    const long page = ptab[long(s) * maxpages + (p0 >> 6)];
    kidx[(page * Q4S_GROUPS_PER_PAGE + ((p0 & 63) >> 2)) * KD + d] = tobf(o);
}

// Queries (norm + rope, wave = head) and the raw-key ring update (wave 4); block = row. Runs after idx_key_kernel.
__global__ __launch_bounds__(160) void idx_q_kernel(const uint16_t *__restrict__ qk, int ldqk, const int *__restrict__ slot,
                                                    const int *__restrict__ pos, int rows, const uint16_t *__restrict__ q_ln,
                                                    float eps, float theta, uint16_t *__restrict__ qidx,
                                                    uint16_t *__restrict__ ring, QRopeMap rm) {
    const int r = blockIdx.x, wave = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int p = pos[r], s = slot[r];
    if (wave == 4) {
        const bool later = r + Q4S_RING < rows && slot[r + Q4S_RING] == s && pos[r + Q4S_RING] == p + Q4S_RING;
        if (!later) {
            const uint2 v = *reinterpret_cast<const uint2 *>(qk + long(r) * ldqk + 512 + 4 * l);
            *reinterpret_cast<uint2 *>(ring + (long(s) * Q4S_RING + (p & (Q4S_RING - 1))) * KD + 4 * l) = v;
        }
        return;
    }
    const uint16_t *src = qk + long(r) * ldqk + wave * KD;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = bf(src[l + 32 * i]);
    float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 32);
    const float inv = rsqrtf(ss * (1.0f / KD) + eps);
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = rbf(x[i] * inv * (1.0f + bf(q_ln[l + 32 * i])));
    const float ang = qrope_pos(rm, s, p, l % 3) * powf(theta, -float(l) / 32.0f);
    const float c = cosf(ang), sn = sinf(ang);
    uint16_t *dst = qidx + (long(r) * Q4S_IDX_HEADS + wave) * KD;
    dst[l] = tobf(y[0] * c - y[1] * sn);
    dst[l + 32] = tobf(y[1] * c + y[0] * sn);
    dst[l + 64] = tobf(y[2]);
    dst[l + 96] = tobf(y[3]);
}

// ------------------------------------------------------------------------------------------------ scoring
// Block (4 waves) = (TI x 64 groups, group of T <= 4 * MT consecutive rows of one slot). A = queries (M = 4 rows x 4 heads per
// 16-row tile, from LDS), B = 16 group keys (one page: contiguous 4 KB, lane (c, h): key c, dims 64h .. 64h + 63), 8 k-steps.
// D lane (c, h): M rows 8h .. 8h + 7 = rows 2h, 2h + 1 of the tile x 4 heads, key c: relu + sum over the 4 heads in a fixed order.
constexpr int SQS = KD + 8;  // LDS row stride (bf16)
template <int MT>
__global__ __launch_bounds__(128) void idx_score_kernel(const uint16_t *__restrict__ qidx, const int *__restrict__ slot,
                                                        const int *__restrict__ pos, int row0, int nrows, int T,
                                                        const int *__restrict__ ptab, int maxpages,
                                                        const uint16_t *__restrict__ kidx, float *__restrict__ scr, long ld, int TI) {
    __shared__ __align__(16) uint16_t qs[MT * 16][SQS];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, c = lane & 15, h = lane >> 4;
    const int r0 = row0 + blockIdx.y * T;
    const int n = min(T, row0 + nrows - r0);
    const int vmax = (pos[r0 + n - 1] + 1) >> 2;
    if (vmax <= BUDGET) return;  // uniform
    const int gstart = (blockIdx.x * 4 + wave) * 16 * TI;
    if (blockIdx.x * 4 * 16 * TI >= vmax) return;  // uniform
    for (int i = tid; i < MT * 16 * 16; i += 128) {
        const int m = i >> 4, ch = i & 15, mt = m >> 4, mm = m & 15;
        const int rr = 4 * mt + (mm >> 2), hd = mm & 3;
        u4v v = u4v{0, 0, 0, 0};
        if (rr < n) v = *reinterpret_cast<const u4v *>(qidx + ((long(r0 + rr) * Q4S_IDX_HEADS + hd) * KD) + ch * 8);
        *reinterpret_cast<u4v *>(&qs[m][ch * 8]) = v;
    }
    __syncthreads();
    int vl[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int rr = 4 * mt + 2 * h + j;
            vl[mt][j] = rr < n ? ((pos[r0 + rr] + 1) >> 2) : 0;
        }
    const int *pt = ptab + long(slot[r0]) * maxpages;
    u4v bcur[8], bnext[8];
    auto load = [&](u4v *b, int g0) {
        const long page = pt[g0 >> 4];
        const u4v *kp = reinterpret_cast<const u4v *>(kidx + (page * Q4S_GROUPS_PER_PAGE + c) * KD + 64 * h);
#pragma unroll
        for (int k = 0; k < 8; ++k) b[k] = kp[k];
    };
    if (gstart < vmax) load(bcur, gstart);
    for (int i = 0; i < TI; ++i) {
        const int g0 = gstart + 16 * i;
        if (g0 >= vmax) break;
        if (i + 1 < TI && g0 + 16 < vmax) load(bnext, g0 + 16);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            v8f acc = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int kc = 0; kc < 8; ++kc) acc = wmma_bf(*reinterpret_cast<const u4v *>(&qs[mt * 16 + c][64 * h + 8 * kc]), bcur[kc], acc);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float s = ((fmaxf(acc[4 * j], 0.f) + fmaxf(acc[4 * j + 1], 0.f)) + fmaxf(acc[4 * j + 2], 0.f)) + fmaxf(acc[4 * j + 3], 0.f);
                const int rr = 4 * mt + 2 * h + j, g = g0 + c;
                if (rr < n && g < vl[mt][j]) scr[long(r0 + rr - row0) * ld + g] = s / 11.313708498984761f;  // sqrt(128)
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) bcur[k] = bnext[k];
    }
}

// ------------------------------------------------------------------------------------------------ top-512 (radix select)
// Block (1024 threads) = row. Scores >= 0 (relu sum): the fp32 bit pattern is monotone. A 2048-bin histogram of bits 30..20 (float4
// loads) finds the threshold bin. Usual case (<= TK_CAP elements in it): one more pass gathers the elements above the bin (always
// selected) and the bin's elements into LDS; two 10-bit radix levels over the LDS candidates give the threshold T and the number
// `need` of elements equal to T that are taken (lowest indices); the selection is sorted by rank. Otherwise (huge ties): two more
// histogram passes over the scores and one ordered compaction pass. Output: ascending group indices.
__global__ __launch_bounds__(1024) void idx_topk_kernel(const float *__restrict__ scr, long ld, const int *__restrict__ pos, int row0,
                                                        int *__restrict__ sel, int probe) {
    const int r = row0 + blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int V = (pos[r] + 1) >> 2;
    if (V <= BUDGET) return;
    const float *sc = scr + long(blockIdx.x) * ld;
    __shared__ int hist[2048];
    __shared__ int wsum[32];
    __shared__ int sh_bin, sh_rem;
    __shared__ int D[BUDGET], Ci[TK_CAP], nD, nC;
    __shared__ uint32_t Cb[TK_CAP];
    uint32_t prefix = 0;
    int rem = BUDGET;
    // choose the bin holding the rem-th largest (bins scanned from the top); updates prefix / rem
    auto pick = [&](int nb, int nbits) {
        const int u = 1023 - tid;  // thread t covers bins 2u, 2u + 1: ascending t = descending bins, inclusive scan = suffix counts
        const int c1 = (2 * u + 1 < nb) ? hist[2 * u + 1] : 0, c0 = (2 * u < nb) ? hist[2 * u] : 0;
        int v = c0 + c1;
        const int own = v;
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up(v, o, 32);
            if (lane >= o) v += t;
        }
        if (lane == 31) wsum[wave] = v;
        __syncthreads();
        int off = 0;
        for (int w = 0; w < wave; ++w) off += wsum[w];
        const int excl = v + off - own;
        if (excl < rem && excl + own >= rem) {
            if (excl + c1 >= rem) {
                sh_bin = 2 * u + 1;
                sh_rem = rem - excl;
            } else {
                sh_bin = 2 * u;
                sh_rem = rem - excl - c1;
            }
        }
        __syncthreads();
        prefix = (prefix << nbits) | uint32_t(sh_bin);
        rem = sh_rem;
    };
    // pass 0: max score bits (scores concentrate in a few octaves: bins relative to the max spread the histogram atomics)
    uint32_t mx = 0;
#pragma unroll 4
    for (int i = tid * 4; i < V; i += 4096) {
        const float4 f = *reinterpret_cast<const float4 *>(sc + i);
        const float fv[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (i + k < V) mx = max(mx, __float_as_uint(fv[k]) & 0x7fffffffu);
    }
    for (int o = 16; o > 0; o >>= 1) mx = max(mx, uint32_t(__shfl_xor(int(mx), o, 32)));
    __shared__ uint32_t wmax[32];
    if (lane == 0) wmax[wave] = mx;
    __syncthreads();
    mx = 0;
    for (int w = 0; w < 32; ++w) mx = max(mx, wmax[w]);
    // key: 2047 - min((mx - bits) >> 13, 2047): larger score -> larger key, 2 octaves below the max resolved, key 0 = the rest
    auto keyf = [&](uint32_t b) -> int {
        const uint32_t q = (mx - b) >> 13;
        return q > 2047u ? 0 : 2047 - int(q);
    };
    if (probe == 1) { if (mx == 12345u) sel[0] = 1; return; }
    for (int i = tid; i < 2048; i += 1024) hist[i] = 0;
    __syncthreads();
#pragma unroll 4
    for (int i = tid * 4; i < V; i += 4096) {
        const float4 f = *reinterpret_cast<const float4 *>(sc + i);
        const float fv[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (i + k < V) {
                const int kk = keyf(__float_as_uint(fv[k]) & 0x7fffffffu);
                if (kk > 0) atomicAdd(&hist[kk], 1);  // the bulk collapses into key 0: not counted (it would serialise the atomics)
            }
    }
    __syncthreads();
    if (tid == 0) hist[0] = 1 << 20;  // key 0 = 'everything else': if the cut falls there the slow path runs
    __syncthreads();
    pick(2048, 11);
    const int c0 = hist[prefix];  // elements in the threshold bin
    const int key0 = int(prefix);
    __syncthreads();
    if (probe == 2) { if (c0 == 12345) sel[0] = 1; return; }
    if (key0 > 0 && c0 <= TK_CAP) {
        if (tid == 0) nD = nC = 0;
        __syncthreads();
#pragma unroll 4
        for (int i = tid * 4; i < V; i += 4096) {
            const float4 f = *reinterpret_cast<const float4 *>(sc + i);
            const float fv[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (i + k >= V) continue;
                const uint32_t b = __float_as_uint(fv[k]) & 0x7fffffffu;
                const int kk = keyf(b);
                if (kk > key0) D[atomicAdd(&nD, 1)] = i + k;
                else if (kk == key0) {
                    const int p = atomicAdd(&nC, 1);
                    Cb[p] = (uint32_t(key0) << 13) | (8191u - ((mx - b) & 8191u));  // monotone in the score inside the bin
                    Ci[p] = i + k;
                }
            }
        }
        __syncthreads();
        if (probe == 3) { if (nD == 12345) sel[0] = 1; return; }
        const int nc = nC;
        for (int i = tid; i < 2048; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int t = tid; t < nc; t += 1024) atomicAdd(&hist[(Cb[t] >> 7) & 63], 1);
        __syncthreads();
        pick(64, 6);  // prefix = key0 << 6 | l1
        __syncthreads();
        for (int i = tid; i < 2048; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int t = tid; t < nc; t += 1024)
            if ((Cb[t] >> 7) == prefix) atomicAdd(&hist[Cb[t] & 127], 1);
        __syncthreads();
        pick(128, 7);
        const uint32_t T = prefix;
        const int need = rem;
        for (int t = tid; t < nc; t += 1024) {
            const uint32_t bt = Cb[t];
            if (bt > T) D[atomicAdd(&nD, 1)] = Ci[t];
            else if (bt == T) {
                const int it = Ci[t];
                int rk = 0;
                for (int j = 0; j < nc; ++j) rk += (Cb[j] == T) && (Ci[j] < it);
                if (rk < need) D[atomicAdd(&nD, 1)] = it;
            }
        }
        __syncthreads();
        if (tid < BUDGET) {
            const int me = D[tid];
            int rk = 0;
            for (int j = 0; j < BUDGET; ++j) rk += D[j] < me;
            sel[long(r) * BUDGET + rk] = me;
        }
        return;
    }
    // slow path (threshold in the lowest bin or >= TK_CAP elements in it: massive ties): absolute 11 + 10 + 10 bit radix select,
    // then one ordered compaction pass
    prefix = 0;
    rem = BUDGET;
    for (int stage = 0; stage < 3; ++stage) {
        const int shift = stage == 0 ? 20 : (stage == 1 ? 10 : 0), nb = stage == 0 ? 2048 : 1024;
        const int hi_shift = shift + (stage == 0 ? 11 : 10);
        for (int i = tid; i < 2048; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < V; i += 1024) {
            const uint32_t b = __float_as_uint(sc[i]) & 0x7fffffffu;
            if (stage == 0 || (b >> hi_shift) == prefix) atomicAdd(&hist[(b >> shift) & (nb - 1)], 1);
        }
        __syncthreads();
        pick(nb, stage == 0 ? 11 : 10);
        __syncthreads();
    }
    const uint32_t T = prefix;  // threshold bits (31 bit)
    const int need = rem;       // elements == T to take
    int sel_base = 0, eq_base = 0;
    for (int i0 = 0; i0 < V && sel_base < BUDGET; i0 += 1024) {
        const int i = i0 + tid;
        int gt = 0, eq = 0;
        if (i < V) {
            const uint32_t b = __float_as_uint(sc[i]) & 0x7fffffffu;
            gt = b > T;
            eq = b == T;
        }
        int v = gt | (eq << 16);
        const int own = v;
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up(v, o, 32);
            if (lane >= o) v += t;
        }
        if (lane == 31) wsum[wave] = v;
        __syncthreads();
        int off = 0, tot = 0;
        for (int w = 0; w < 32; ++w) {
            const int x = wsum[w];
            if (w < wave) off += x;
            tot += x;
        }
        const int excl = v + off - own;
        const int gt_before = excl & 0xffff, eq_before = excl >> 16;
        const int gt_tot = tot & 0xffff, eq_tot = tot >> 16;
        const bool take = gt || (eq && eq_base + eq_before < need);
        if (take) {
            const int p = sel_base + gt_before + min(eq_base + eq_before, need) - min(eq_base, need);
            sel[long(r) * BUDGET + p] = i;
        }
        sel_base += gt_tot + min(eq_base + eq_tot, need) - min(eq_base, need);
        eq_base += eq_tot;
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------ gathered attention
// grid (NSPLIT, nkv, rows), block 256 (8 waves): one (row, kv head, split of ASPLIT keys of the row's key list). The key list of a
// sparse row: j < 2048: token 4 sel[j / 4] + j % 4; then the tail 4 * ((pos + 1) / 4) + (j - 2048). Dense rows: token j.
// Same structure as the 27B decode kernel (attn_bt_kernel): S = K Q^T bf16 WMMA (e4m3 K -> bf16 exact, q bf16, fp32
// accumulators), online softmax fp32, P = bf16(p * v scale), O += P V bf16 WMMA with the V^T e4m3 tile in LDS.
constexpr int ASPLIT = 256;
constexpr int NSPLIT = (Q4S_MAX_KEYS + ASPLIT - 1) / ASPLIT;  // 9
constexpr int DK = 64, VTP = DK + 8, SSP = DK + 4, SPP = DK + 8, HD = Q4S_HD;

__global__ __launch_bounds__(256) void qattn_kernel(Q4sQView qv, QKvCache kv, const int *__restrict__ slot, const int *__restrict__ pos,
                                                    int row0, const int *__restrict__ sel, const int *__restrict__ ptab, int maxpages,
                                                    int nq, int nkv, float scale, float *__restrict__ pml, float *__restrict__ pacc) {
    const int split = blockIdx.x, kh = blockIdx.y, row = row0 + blockIdx.z, lrow = blockIdx.z;
    const int pz = pos[row];
    const bool dense = ((pz + 1) >> 2) <= BUDGET;
    const int L = dense ? pz + 1 : 2048 + ((pz + 1) & 3);
    const int t_beg = split * ASPLIT;
    if (t_beg >= L) return;
    const int t_end = min(L, t_beg + ASPLIT);
    const int GQ = nq / nkv, NR = GQ;
    __shared__ int lprow[ASPLIT];
    __shared__ __align__(16) uint8_t vt[HD][VTP];
    __shared__ float ss[16][SSP];
    __shared__ __align__(16) uint16_t sp[16][SPP];
    __shared__ float scorr[16], svs[DK];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, c = lane & 15, h = lane >> 4;
    const int *pt = ptab + long(slot[row]) * maxpages;
    {
        const int j = t_beg + tid;
        if (j < t_end) {
            int p;
            if (dense) p = j;
            else if (j < 2048) p = 4 * sel[long(row) * BUDGET + (j >> 2)] + (j & 3);
            else p = 4 * ((pz + 1) >> 2) + (j - 2048);
            lprow[tid] = pt[p >> 6] * 64 + (p & 63);
        }
    }
    __syncthreads();
    const long kst = long(nkv) * HD;
    const uint8_t *K = reinterpret_cast<const uint8_t *>(kv.k) + long(kh) * HD;
    const uint8_t *V = reinterpret_cast<const uint8_t *>(kv.v) + long(kh) * HD;
    const bool s_on = wave < 4;
    const int kt = wave & 3;
    u4v qa[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) qa[k] = u4v{0, 0, 0, 0};
    if (s_on && c < NR) {
        const uint16_t *qr = qv.q + long(row) * qv.q_row + long(kh * GQ + c) * qv.q_head + 128 * h;
#pragma unroll
        for (int k = 0; k < 16; ++k) qa[k] = *reinterpret_cast<const u4v *>(qr + 8 * k);
    }
    const int quad = tid >> 4, dch = tid & 15;
    u4v kr[8], vr[4];
    float ksc = 0.f, vsr = 0.f;
    auto load = [&](int k0) {
        if (s_on) {
            const int t = k0 + kt * 16 + c;
            if (t < t_end) {
                const long prow = lprow[t - t_beg];
                const u4v *src = reinterpret_cast<const u4v *>(K + prow * kst + 128 * h);
#pragma unroll
                for (int i = 0; i < 8; ++i) kr[i] = src[i];
                ksc = kv.ks[prow * nkv + kh];
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) kr[i] = u4v{0, 0, 0, 0};
                ksc = 0.f;
            }
        }
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
            const int t = k0 + 4 * quad + kq;
            vr[kq] = t < t_end ? *reinterpret_cast<const u4v *>(V + long(lprow[t - t_beg]) * kst + 16 * dch) : u4v{0, 0, 0, 0};
        }
        if (tid < DK) {
            const int t = k0 + tid;
            vsr = t < t_end ? kv.vs[long(lprow[t - t_beg]) * nkv + kh] : 0.f;
        }
    };
    const int sr = tid >> 3, sq = tid & 7;
    float m_r = -1e30f, l_r = 0.f;
    const int pd0 = wave * 2;
    v8f o[2];
    o[0] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    o[1] = o[0];
    load(t_beg);
    for (int k0 = t_beg; k0 < t_end; k0 += DK) {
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
                    const uint32_t x = ((w[0][e] >> sh) & 0xffu) | (((w[1][e] >> sh) & 0xffu) << 8) | (((w[2][e] >> sh) & 0xffu) << 16) |
                                       (((w[3][e] >> sh) & 0xffu) << 24);
                    *reinterpret_cast<uint32_t *>(&vt[16 * dch + 4 * e + bb][4 * quad]) = x;
                }
            if (tid < DK) svs[tid] = vsr;
        }
        if (s_on) {
            v8f s = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const u4v kk = kr[k >> 1];
                s = wmma_bf(qa[k], (k & 1) ? fp8x8_bf(kk.z, kk.w) : fp8x8_bf(kk.x, kk.y), s);
            }
            const int t = k0 + kt * 16 + c;
            const float f = ksc * scale;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = 8 * h + i;
                ss[rr][kt * 16 + c] = (rr < NR && t < t_end) ? s[i] * f : -1e30f;
            }
        }
        if (k0 + DK < t_end) load(k0 + DK);
        __syncthreads();
        if (sr < 16) {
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
                pb[e] = tobf(p * svs[8 * sq + e]);
            }
            ps += __shfl_xor(ps, 1, 32);
            ps += __shfl_xor(ps, 2, 32);
            ps += __shfl_xor(ps, 4, 32);
            l_r = l_r * corr + ps;
            *reinterpret_cast<u4v *>(&sp[sr][8 * sq]) = u4v{pb[0] | (uint32_t(pb[1]) << 16), pb[2] | (uint32_t(pb[3]) << 16),
                                                            pb[4] | (uint32_t(pb[5]) << 16), pb[6] | (uint32_t(pb[7]) << 16)};
            if (sq == 0) scorr[sr] = corr;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float cr = scorr[8 * h + i];
            o[0][i] *= cr;
            o[1][i] *= cr;
        }
#pragma unroll
        for (int kk = 0; kk < DK / 16; ++kk) {
            const u4v pa = *reinterpret_cast<const u4v *>(&sp[c][kk * 16 + 8 * h]);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint2 vv = *reinterpret_cast<const uint2 *>(&vt[(pd0 + t) * 16 + c][kk * 16 + 8 * h]);
                o[t] = wmma_bf(pa, fp8x8_bf(vv.x, vv.y), o[t]);
            }
        }
        __syncthreads();
    }
    if (sr < NR && sq == 0) {
        const long e = (long(lrow) * nq + kh * GQ + sr) * NSPLIT + split;
        pml[2 * e] = m_r;
        pml[2 * e + 1] = l_r;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = 8 * h + i;
        if (rr >= NR) continue;
        const long e = (long(lrow) * nq + kh * GQ + rr) * NSPLIT + split;
#pragma unroll
        for (int t = 0; t < 2; ++t) pacc[e * HD + (pd0 + t) * 16 + c] = o[t][i];
    }
}

__global__ __launch_bounds__(256) void qattn_combine_kernel(const float *pml, const float *pacc, Q4sQView qv, const int *pos, int row0,
                                                            uint16_t *out, int nq) {
    const int hd_ = blockIdx.x, lrow = blockIdx.y, row = row0 + lrow, d = threadIdx.x;
    const int pz = pos[row];
    const int L = ((pz + 1) >> 2) <= BUDGET ? pz + 1 : 2048 + ((pz + 1) & 3);
    const int ns = (L + ASPLIT - 1) / ASPLIT;
    const long e0 = (long(lrow) * nq + hd_) * NSPLIT;
    float M = -1e30f;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, pml[2 * (e0 + s)]);
    float num = 0.f, den = 0.f;
    for (int s = 0; s < ns; ++s) {
        const float w = __expf(pml[2 * (e0 + s)] - M);
        den += w * pml[2 * (e0 + s) + 1];
        num += w * pacc[(e0 + s) * HD + d];
    }
    const float gt = bf(qv.gate[long(row) * qv.g_row + long(hd_) * qv.g_head + d]);
    out[(long(row) * nq + hd_) * HD + d] = tobf(num / den / (1.0f + __expf(-gt)));
}
}  // namespace

// ------------------------------------------------------------------------------------------------ host API
void q4s_fill_rows(int *slot, int *pos, int rows, int slot0, int pos0, hipStream_t st) {
    fill_rows_kernel<<<unsigned((rows + 255) / 256), 256, 0, st>>>(slot, pos, rows, slot0, pos0);
    HIP_CHECK(hipGetLastError());
}

void q4s_index_append(const uint16_t *qk, int ldqk, const int *slot, const int *pos, int rows, const uint16_t *q_ln,
                      const uint16_t *k_ln, float eps, float theta, const int *ptab, int maxpages, uint16_t *kidx, uint16_t *ring,
                      uint16_t *qidx, hipStream_t st, QRopeMap rm) {
    if (rows <= 0) return;
    idx_key_kernel<<<unsigned(rows), 128, 0, st>>>(qk, ldqk, slot, pos, k_ln, eps, theta, ptab, maxpages, kidx, ring, rm);
    HIP_CHECK(hipGetLastError());
    idx_q_kernel<<<unsigned(rows), 160, 0, st>>>(qk, ldqk, slot, pos, rows, q_ln, eps, theta, qidx, ring, rm);
    HIP_CHECK(hipGetLastError());
}

static long score_ld(int max_ctx) { return (long(max_ctx / Q4S_RATIO) + 16 + 15) / 16 * 16; }
size_t q4s_select_scratch_bytes(int rows, int max_ctx) { return size_t(rows) * score_ld(max_ctx) * 4; }

static constexpr int SCORE_TI = 8;
void q4s_score(const uint16_t *qidx, const int *slot, const int *pos, int row0, int nrows, int T, const int *ptab, int maxpages,
               const uint16_t *kidx, int max_ctx, float *scores, long ld, hipStream_t st) {
    if (T < 1 || T > 32) throw std::runtime_error("q4s_score: rows_per_group 1..32");
    const int groups = (max_ctx / Q4S_RATIO) + 1;
    const dim3 grid{unsigned((groups + 64 * SCORE_TI - 1) / (64 * SCORE_TI)), unsigned((nrows + T - 1) / T)};
#define SC(MTV) idx_score_kernel<MTV><<<grid, 128, 0, st>>>(qidx, slot, pos, row0, nrows, T, ptab, maxpages, kidx, scores, ld, SCORE_TI)
    const int mt = (T + 3) / 4;
    if (mt <= 1) SC(1);
    else if (mt <= 2) SC(2);
    else if (mt <= 4) SC(4);
    else SC(8);
#undef SC
    HIP_CHECK(hipGetLastError());
}

void q4s_topk(const float *scores, long ld, const int *pos, int row0, int nrows, int *sel, hipStream_t st) {
    static const int probe = std::getenv("Q4S_TOPK_PROBE") ? std::atoi(std::getenv("Q4S_TOPK_PROBE")) : 0;
    idx_topk_kernel<<<unsigned(nrows), 1024, 0, st>>>(scores, ld, pos, row0, sel, probe);
    HIP_CHECK(hipGetLastError());
}

void q4s_select(const uint16_t *qidx, const int *slot, const int *pos, int rows, int T, const int *ptab, int maxpages,
                const uint16_t *kidx, int max_ctx, float *scratch, size_t scratch_bytes, int *sel, hipStream_t st) {
    const long ld = score_ld(max_ctx);
    long rsub = long(scratch_bytes / 4) / ld;
    rsub = rsub / T * T;
    if (rsub < T) throw std::runtime_error("q4s_select: scratch too small for one row group");
    for (int r0 = 0; r0 < rows; r0 += int(rsub)) {
        const int n = int(std::min<long>(rsub, rows - r0));
        q4s_score(qidx, slot, pos, r0, n, T, ptab, maxpages, kidx, max_ctx, scratch, ld, st);
        q4s_topk(scratch, ld, pos, r0, n, sel, st);
    }
}

size_t q4s_attn_scratch_bytes(int rows, int nq) { return size_t(rows) * nq * NSPLIT * (2 + HD) * 4; }

void q4s_attn(const Q4sQView &qv, const QKvCache &kv, const int *slot, const int *pos, int rows, const int *sel, const int *ptab,
              int maxpages, int nq, int nkv, float scale, float *scratch, size_t scratch_bytes, uint16_t *out, hipStream_t st) {
    if (!kv.k8() || !kv.v8()) throw std::runtime_error("q4s_attn: e4m3 K and V caches only");
    if (nq % nkv || nq / nkv > 16) throw std::runtime_error("q4s_attn: GQA group <= 16");
    const size_t per_row = size_t(nq) * NSPLIT * (2 + HD) * 4;
    const long rsub = std::max<long>(1, long(scratch_bytes / per_row));
    for (int r0 = 0; r0 < rows; r0 += int(rsub)) {
        const int n = int(std::min<long>(rsub, rows - r0));
        float *pml = scratch, *pacc = scratch + size_t(n) * nq * NSPLIT * 2;
        qattn_kernel<<<dim3(NSPLIT, unsigned(nkv), unsigned(n)), 256, 0, st>>>(qv, kv, slot, pos, r0, sel, ptab, maxpages, nq, nkv, scale,
                                                                              pml, pacc);
        HIP_CHECK(hipGetLastError());
        qattn_combine_kernel<<<dim3(unsigned(nq), unsigned(n)), 256, 0, st>>>(pml, pacc, qv, pos, r0, out, nq);
        HIP_CHECK(hipGetLastError());
    }
}
}  // namespace behemoth

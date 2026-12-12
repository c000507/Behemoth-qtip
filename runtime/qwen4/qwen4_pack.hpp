#pragma once
// Host-side extraction of a rank's TP shard of any tensor, and the proposed per-layer expert packing for the grouped GEMM.
//
// Expert layout (per layer, per TP rank; F = moe_inter / tp, H = hidden, E experts; all row-major, 256 B aligned bases):
//   w13 : fp8 [E][2F][H]        rows 0..F-1 = gate rows of this rank, F..2F-1 = up rows  (the q_w8a8_gateup "[gate | up]" operand,
//                                m = 2F, n = H; expert e at base + e * 2F*H)
//   s13 : f32 [E][2F/128][H/128]  128x128 block scales in the checkpoint's own [row-block][col-block] order
//   w2  : fp8 [E][H][F]         column slice of down_proj (m = H, n = F), expert stride H*F
//   s2  : f32 [E][H/128][F/128]
// One contiguous allocation per layer and rank; the grouped GEMM takes (base, stride, per-expert row offsets) and needs no pointer
// arrays. Real model, TP2: w13 256 MiB + w2 128 MiB + 0.1 MiB scales per layer per rank; 41 layers (40 + MTP) = 15.8 GiB per GPU.
#include <cstdint>
#include <vector>

#include "qwen4_spec.hpp"

namespace behemoth::q4 {

// Raw bytes of rank's slices of one tensor, concatenated along dim 0 (rows) for row slices / along dim 1 for column slices.
// Works for every dtype; scale tensors of FP8 weights are sliced with the same rule in block units via extract_scale.
std::vector<uint8_t> extract(Checkpoint &, const Expected &, const Config &, int rank, int tp);

struct ExpertPack {
    int E = 0, H = 0, F = 0;
    size_t w13_stride = 0, s13_stride = 0, w2_stride = 0, s2_stride = 0;  // bytes per expert
    size_t w13_off = 0, s13_off = 0, w2_off = 0, s2_off = 0;              // byte offsets inside blob
    std::vector<uint8_t> blob;
    uint8_t *w13(int e) { return blob.data() + w13_off + size_t(e) * w13_stride; }
    float *s13(int e) { return reinterpret_cast<float *>(blob.data() + s13_off + size_t(e) * s13_stride); }
    uint8_t *w2(int e) { return blob.data() + w2_off + size_t(e) * w2_stride; }
    float *s2(int e) { return reinterpret_cast<float *>(blob.data() + s2_off + size_t(e) * s2_stride); }
};
// layer: trunk layer index; mtp: the MTP layer (tensor prefix "mtp.layers.<layer>.")
ExpertPack pack_experts(Checkpoint &, const Config &, int layer, bool mtp, int rank, int tp, int threads = 8);

// ------------------------------------------------------------------------------------------------ NVFP4 routed experts
// Checkpoint format of an NVFP4 expert matrix [m][n] (n % 16 == 0), either naming:
//   Behemoth (src/nvfp4.hpp, tools/qwen_nvfp4_quant.py): <mod>.weight_packed U8 [m][n/2], <mod>.weight_scale F8_E4M3 [m][n/16],
//                                                       <mod>.weight_global_scale F32 scalar
//   modelopt / nmoe (nmoe-tp/tools/nvfp4_ref.py):       <mod>.weight U8 [m][n/2], <mod>.weight_scale F8_E4M3 [m][n/16],
//                                                       <mod>.weight_scale_2 F32 scalar (<mod>.input_scale ignored)
// value = e2m1(nibble) * e4m3(weight_scale) * global; element 2i in the low nibble of byte i; levels {0, .5, 1, 1.5, 2, 3, 4, 6}, bit 3 sign.
enum class ExpertFormat { FP8, NVFP4 };
// Format of the routed experts of a layer (looks at expert 0's gate_proj). Throws on anything that is neither format.
ExpertFormat expert_format(const Checkpoint &, int layer, bool mtp);

// Natural [rows][n/2] nibbles (row stride `stride` bytes, first column c0, c0 % 16 == 0) -> the kernel's "q4n" nibble layout
// (include/behemoth/qwen4_kernels.hpp): dst [rows][n/2], n % 128 == 0.
void nvfp4_repack_codes(const uint8_t *src, size_t stride, int c0, int rows, int n, uint8_t *dst);
// Natural [rows][n/16] e4m3 scales (row stride, first window w0) -> "q4n" scale layout: dst [rows/16][n/128][2][8][8]; rows % 16 == 0.
void nvfp4_repack_scales(const uint8_t *src, size_t stride, int w0, int rows, int n, uint8_t *dst);
// Inverse lookups of the q4n layouts (tests / references)
inline uint8_t q4n_code(const uint8_t *w, int n, int r, int col) {
    const int kb = col >> 7, q = (col >> 4) & 7, hh = (col >> 3) & 1, j = col & 3, hi = (col >> 2) & 1;
    return uint8_t((w[size_t(r) * (n / 2) + size_t(kb) * 64 + hh * 32 + q * 4 + j] >> (4 * hi)) & 15);
}
inline uint8_t q4n_scale(const uint8_t *c, int n, int r, int col) {
    return c[(size_t(r >> 4) * (n / 128) + size_t(col >> 7)) * 128 + ((r >> 3) & 1) * 64 + ((col >> 4) & 7) * 8 + (r & 7)];
}

// Per layer and TP rank (F = moe_inter / tp), 256 B aligned bases inside blob:
//   w13 : q4n nibbles [E][2F][H/2] (gate rows of the rank, then up rows),  c13 : q4n scales [E][2F/16][H/128][128]
//   w2  : q4n nibbles [E][H][F/2] (column slice of down_proj),             c2  : q4n scales [E][H/16][F/128][128]
//   g13 : f32 [E][2] {gate, up} global scales,                             g2  : f32 [E]
// 0.5625 B per weight: TP2 real model 144 MiB + 72 MiB per layer per rank (FP8: 256 + 128 MiB).
struct ExpertPackNvfp4 {
    int E = 0, H = 0, F = 0;
    size_t w13_stride = 0, c13_stride = 0, w2_stride = 0, c2_stride = 0;
    size_t w13_off = 0, c13_off = 0, w2_off = 0, c2_off = 0, g13_off = 0, g2_off = 0;
    std::vector<uint8_t> blob;
};
// Validates names, dtypes, shapes, scale codes (no NaN / negative e4m3 scale) and global scales (finite, > 0); throws otherwise.
ExpertPackNvfp4 pack_experts_nvfp4(Checkpoint &, const Config &, int layer, bool mtp, int rank, int tp, int threads = 8);

}  // namespace behemoth::q4

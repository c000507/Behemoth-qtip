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

}  // namespace behemoth::q4

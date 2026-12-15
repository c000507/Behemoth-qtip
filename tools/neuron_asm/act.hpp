// act.hpp: C++ port of tools/act_synth.py - synthesize Activation0.bin for
// matmul oracles from (M, K, N). Byte-exact acceptance: the 29 "act_" lines
// of tools/neuron_asm/oracle_ref2.txt via /tmp/opencode/test_act.cpp.
//
// Stream layout (verified against 29 oracle buckets in shape_templates.json):
//   32B slots: prologue [op177][pad][op204][pad][op35][pad]  (byte-identical
//   across all buckets), then one [op33 ACTIVATE][op170 TENSOR_LOAD] pair per
//   "pass".  A pass drains a chunk of PSUM state through the SB window at
//   0x4000 (op170@16 = 0x4000 + 4*cumulative_elems).
//
// Pass structure (counts in f32 elems):
//   pass 1        = M*AS  (A-phase x-temp drain, AS = K//128)
//   middles       = final-tile gather, only when the PE stream has a PV/tile
//                   phase (see middles)
//   last pass     = N     (final y drain)
//
// Rules derived from the 29-bucket corpus:
//   middles:
//     - K==128 col mode (tiles at PSUM|4M*t, contiguous): one pass of
//       tiles*M elems when tiles >= 2, none otherwise.  M64 N>256 K128 is
//       direct (single PSUM|0 dst) -> no middle.
//     - pv mode (B temps in strided banks, M==32 & (K>=512 or (N>=256 &
//       K>=256)), or M==64 & N>=256): NT passes of M each when NT <= 2,
//       none when NT >= 3 (matches degenerate 64_512_384 oracle: np=2).
//     - M==64 & K>=1024 & N<256 (64_1024_128 swapped-roles family):
//       one pass of M.
//     - direct (everything else, incl. M >= 96): no middles.
//   np = 2 + len(middles) is always in {2,3,4} under these rules; the
//   op33 semaphore byte (byte17, via u16@16 = sem<<8) depends only on np:
//       np=2 -> [8, 0]   np=3 -> [16, 0, 8]   np=4 -> [0, 16, 8, 24]
//   op33:  @8 = pass index (1-based), @26 = pass elems, other u16 constant.
//   op170: @2 = 0x8080 for all passes except the last, which is 0x8000+M
//          (byte2 = M, byte3 = 128); @16 = 0x4000 + 4*cum_prev; @26 = elems.
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "hexbytes.hpp"

namespace nact {

// PROLOGUE = first 6 x 32B slots of the 32_128_128 oracle act_hex
// ([op177][pad][op204][pad][op35][pad]); byte-identical across all buckets.
inline const char* kActPrologue_hex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "2310000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000";

// op33 semaphore list per pass count (python _SEM_BY_NP).
inline const std::vector<int>& sem_by_np(int np) {
    static const std::vector<int> s2 = {8, 0};
    static const std::vector<int> s3 = {16, 0, 8};
    static const std::vector<int> s4 = {0, 16, 8, 24};
    if (np == 2) return s2;
    if (np == 3) return s3;
    if (np == 4) return s4;
    throw std::invalid_argument("np out of range (2..4)");
}

inline void append_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(uint8_t(v & 0xFF));
    out.push_back(uint8_t(v >> 8));
}

// Port of act_synth._op33: [33,16,0,0] + 14 little-endian u16 (32 bytes).
inline std::vector<uint8_t> op33(int phase, int sem, int elems) {
    std::vector<uint8_t> out = {uint8_t(33), uint8_t(16), uint8_t(0), uint8_t(0)};
    const int vals[14] = {1285, 1043, phase, 0, 1, 256, sem << 8, 512,
                          1, 1, 1, elems, 1, 1};
    for (int v : vals) append_u16(out, uint16_t(uint32_t(v) & 0xFFFFu));
    return out;
}

// Port of act_synth._op170: [170,10] + u16(src & 0xFFFF) + 14 u16 (32 bytes).
inline std::vector<uint8_t> op170(int src, int off, int elems) {
    std::vector<uint8_t> out = {uint8_t(170), uint8_t(10)};
    append_u16(out, uint16_t(uint32_t(src) & 0xFFFFu));
    const int vals[14] = {0, 0x3F80, 0, 0, 0, 0, off, 0, 1, 1, 1, elems, 1, 1};
    for (int v : vals) append_u16(out, uint16_t(uint32_t(v) & 0xFFFFu));
    return out;
}

// Port of act_synth._middles: final-tile gather passes between the A-drain
// and y-drain.
inline std::vector<int> middles(int M, int K, int N) {
    if (K == 128) {
        int tiles;
        if (N > 256) {
            if (M == 64) return {};  // direct single-bank final
            tiles = (N + 127) / 128;  // col, dn = M
        } else {
            int dn = (M >= 96 || M == 32) ? N : 128;
            tiles = (N + dn - 1) / dn;
        }
        return tiles >= 2 ? std::vector<int>{tiles * M} : std::vector<int>{};
    }
    if (M >= 96) return {};
    int NT = (N + 127) / 128;
    bool pv = (M == 32 && (K >= 512 || (N >= 256 && K >= 256))) ||
              (M == 64 && N >= 256);
    if (pv) {
        if (NT <= 2) {
            std::vector<int> v;
            for (int i = 0; i < NT; ++i) v.push_back(M);
            return v;
        }
        return {};
    }
    if (M == 64 && K >= 1024 && N < 256) return {M};  // swapped-roles K1024
    return {};
}

// Port of act_synth.synth_act: Activation0.bin bytes for the M x K @ K x N
// matmul oracle.
inline std::vector<uint8_t> synth_act(int M, int K, int N) {
    int AS = K / 128;
    std::vector<int> counts = {M * AS};
    for (int m : middles(M, K, N)) counts.push_back(m);
    counts.push_back(N);
    int np = int(counts.size());
    const std::vector<int>& sems = sem_by_np(np);
    std::vector<uint8_t> out = nasm::hex2bytes(kActPrologue_hex);
    int cum = 0;
    for (int p = 0; p < np; ++p) {
        int elems = counts[p];
        std::vector<uint8_t> o33 = op33(p + 1, sems[p], elems);
        out.insert(out.end(), o33.begin(), o33.end());
        int off = 0x4000 + 4 * cum;
        int src = (p == np - 1) ? (0x8000 + M) : 0x8080;
        std::vector<uint8_t> o170 = op170(src, off, elems);
        out.insert(out.end(), o170.begin(), o170.end());
        cum += elems;
    }
    return out;
}

}  // namespace nact
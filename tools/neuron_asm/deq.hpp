// deq.hpp: C++ port of tools/deq_synth.py (dequant engine stream synthesis:
// PE cast + DVE s-broadcast).
//
// y = q.cast(f32) * s[None, :], q uint8 [M, K], s f32 [K].
//
// Cloned from dequant128 [128,128] oracle, K-parameters from
// dq128x256 [128,256] oracle diff (M128 family; ACT invariant):
//   DVE: u16@272 = -K, u16@282 = K, u16@298 = K, u16@314 = K
//   POOL: @164 = @188 = @292 = @304 = @316 = 4K; @168 = -5K;
//         @216 = @228 = @252 = K; @248 = M; @232 = -K
//   PE0: u16@272 = -5K, u16@282 = K, u16@314 = K (PE0 differs from DVE!)
//   SP0: no shape fields.
// Byte-exact vs dequant128 (128,128), dq128x256 (128,256) and deq64x192
// (64,192) oracles. M fields (K-independent, no-op at M=128) from the
// deq64x192 [64,192] diff:
//   DVE: u16@270 = M*256 + 6
//   POOL: @224 = @248 = @288 = @312 = M
//   PE0: @208 = 0x4000 + 4*(M-1); @218 = M; @230 = @294 = M*256 + 1
// VALIDATED (port-gate) = M128 K{128,256} + M64 K{128,192,256}.
// M64 K=128/256: the compiler lowers those into a distinct identity/
// spill-reload bucket (reference: tools/oracle_sg00/deq64x{128,256}); we
// synthesize the shape-generic M128-family structure for them too
// (device BIT-EXACT, 2026-12-16). Port-gate ground truth for those two =
// the Python synth (oracle_ref2.txt deq64x128/deq64x256 entries).
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "hexbytes.hpp"

namespace ndeq {

// ------------------------------------------------- oracle base streams ----
// Dumped from tools/oracle_sg00/dequant128/{DVE0,Activation0,Pool0,PE0,SP0}.bin

// kDeqDve: 320 bytes
inline const char* kDeqDve_hex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "4910000000001306000000000000000000000000000000000000000080000000"
    "0a008000000000000000803f0040000001000100010001008000010001000100"
    "a010000005090000100000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "411000000505130601000000a30a068080ff0200010001000100800001000100"
    "0000000201000100010080000100010000420000010001000100800001000100";

// kDeqAct: 128 bytes
inline const char* kDeqAct_hex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000";

// kDeqPool: 384 bytes
inline const char* kDeqPool_hex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "d410000000000000000000000008100000000000000000200100000001000000"
    "010001000002000080fd02000000001001000000010000000100010000020a0a"
    "d410000000000000000000000009100000000000010000208000000001000000"
    "800001008000000080ff02000000001000000400010000008000010080000303"
    "d41000000506000002000000000a100000420000000000100000040001000000"
    "8000010000020000000000000200002000020000010000008000010000020a0a"
    "a4100000050a0000100000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000";

// kDeqPe: 320 bytes
inline const char* kDeqPe_hex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "a010000005080000100000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "01100000050600000100000000000000fc410000ffff00000000800001000100"
    "0a02000000000180000000000f0f020000000000000000000000000000000000"
    "0210000000001305000000000000000080fd0200010000000000800001000100"
    "0a03000000000180000000030f0f100000000002010000000000800001000100";

// kDeqSp: 128 bytes
inline const char* kDeqSp_hex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000";

// ------------------------------------------------------------ validated ----

// Port-gate coverage: M128 K{128,256} + M64 K192 byte-exact vs oracles;
// M64 K{128,256} byte-exact vs the Python synth (compiler bucket = a
// different valid lowering). (M128 K192 = K-interpolation, verified via
// the M64 K192 M-diff.)
inline bool validated(int M, int K) {
    return (M == 128 && (K == 128 || K == 256)) ||
           (M == 64 && (K == 128 || K == 192 || K == 256));
}

// ------------------------------------------------------------- synth ------

// Port of deq_synth._m128_family: template-clone + K patches + M patches.
// M128 family (M=128, K 64..256 mult 64) and M64 K in {128,192,256}.
inline std::map<std::string, std::vector<uint8_t>> synth_streams(int M, int K) {
    bool m128 = (M == 128 && K >= 64 && K <= 256 && K % 64 == 0);
    bool m64 = (M == 64 && (K == 128 || K == 192 || K == 256));
    if (!m128 && !m64)
        throw std::invalid_argument(
            "dequant synth: M128 family (K 64..256 mult 64) or M64 K in "
            "{128,192,256}");
    std::vector<uint8_t> d = nasm::hex2bytes(kDeqDve_hex);
    std::vector<uint8_t> p = nasm::hex2bytes(kDeqPool_hex);
    std::vector<uint8_t> e = nasm::hex2bytes(kDeqPe_hex);

    // DVE
    nasm::poke_u16s(d, 272, -K);
    nasm::poke_u16s(d, 282, K);
    nasm::poke_u16s(d, 298, K);
    nasm::poke_u16s(d, 314, K);

    // POOL
    for (int off : {164, 188, 292, 304, 316}) nasm::poke_u16s(p, off, 4 * K);
    nasm::poke_u16s(p, 168, -5 * K);
    nasm::poke_u16s(p, 216, K);
    nasm::poke_u16s(p, 228, K);
    nasm::poke_u16s(p, 232, -K);
    nasm::poke_u16s(p, 252, K);

    // PE0 (differs from DVE!)
    nasm::poke_u16s(e, 272, -5 * K);
    nasm::poke_u16s(e, 282, K);
    nasm::poke_u16s(e, 314, K);

    // M fields (K-independent; no-op at M=128 - template already holds them)
    nasm::poke_u16s(d, 270, M * 256 + 6);
    for (int off : {224, 248, 288, 312}) nasm::poke_u16s(p, off, M);
    nasm::poke_u16s(e, 208, 0x4000 + 4 * (M - 1));
    nasm::poke_u16s(e, 218, M);
    nasm::poke_u16s(e, 230, M * 256 + 1);
    nasm::poke_u16s(e, 294, M * 256 + 1);

    std::vector<uint8_t> act = nasm::hex2bytes(kDeqAct_hex);
    std::vector<uint8_t> sp = nasm::hex2bytes(kDeqSp_hex);

    return {{"DVE0.bin", d}, {"Activation0.bin", act},
            {"Pool0.bin", p}, {"PE0.bin", e},
            {"SP0.bin", sp}};
}

}  // namespace ndeq
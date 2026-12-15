// sf.hpp: C++ port of tools/sf_synth.py (softmax engine stream synthesis:
// DVE max/sum reduce + row-div, ACT exp pair).
//
// Own synthesis of the softmax engine streams (max/sum DVE + ACT exp).
// y = softmax(x, -1), x [M, K] f32. NO PE.
//
// Structure (decoded from softmax128 [128,128] + sf M96 K384 oracles):
//   DVE = max-reduce (op66@128), row-prepare (op67@192 + op10@224),
//   sum-reduce (op66@256 + op10@288), row-div (op72@320 + op10@352).
//   ACT = setup pair (op33 + op170 w/ f32 1.0 + u32 0x408 payload) + exp pair.
//   Shape fields (verified on both oracles):
//     DVE op66#1: u16@140 = -4K, u16@152 = K
//     DVE op10#1: u16@162 = M, @172 = 0x4000
//     DVE op10#2: u16@226 = M
//     DVE op66#2: u16@280 = K
//     DVE op10#3: u16@290 = M, u16@300 = 0x4000 + 4K + 0x10
//     DVE op72:   u16@332 = 0x4000 + 4K + 0x10
//     DVE op10#4: u16@354 = M, u16@364 = 0x4000 + 4K + 0x18
//     ACT pair1:  u16@208 = -4K, u16@218 = K,
//                 u16@226 = 0x780 - 0x20*max(0, (128-M)//32), u16@250 = K
//     ACT pair2:  u16@272 = 0x4010, u16@290 = 0x8000+M, u16@282 = K,
//                 u16@292 = 0x4000+4K+0x18, u16@304 = 0x4000+4K+0x20,
//                 u16@314 = K
//     POOL @152/164/188/228/240/252 = 4K; @160/184/224/248 = M;
//          @168 = -4K; @208 = 0x4000 + 4K + 0x20
//   Remaining bytes = constants (f32 -inf / 1.0 seeds, LUT family).
//   NOTE: all PSUM/rearm windows scale with K (not M) for softmax.
//
// Template-clone + field-patch port: base oracle streams (softmax128)
// embedded as hex, patched at fixed offsets (nasm::poke_* = struct.pack_into
// parity). Byte-exact vs softmax128 (128,128) and softmax96x384 (96,384)
// oracles. Device-validated shapes: (128,128) only (VALIDATED mirror).
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "hexbytes.hpp"

namespace nsf {

// ------------------------------------------------------- base streams ----
// Dumped from tools/oracle_sg00/softmax128/{DVE0,Activation0,Pool0}.bin.

// kSfDve: 384 bytes
inline const char* kSfDve_hex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "42100000050813061000000000fe020001000100010001008000010001000100"
    "0a0a800008020000000000000040000001000100010001000100010001000100"
    "4310000005061306010000000000000000400000010001000100010001000100"
    "0a0a800008060000000080ff000080bf08400000010001000100010001000100"
    "4210000005041306010000001040000001000100010001008000010001000100"
    "0a0a800004020000000000001042000001000100010001000100010001000100"
    "4810000005061306030000001042000001000100010001000100010001000100"
    "0a0a800000000000000000001842000001000100010001000100010001000100";

// kSfAct: 320 bytes
inline const char* kSfAct_hex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "2310000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "2110000005061304020000000000000000fe0200010001000100800001000100"
    "aa0a80070000803f084000000000000010400000010001000100800001000100"
    "2110000005061304040000000101000110400000010001000100800001000100"
    "aa0a808018420000000000000000000020420000010001000100800001000100";

// kSfPool: 320 bytes
inline const char* kSfPool_hex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "d410000000000000000000000008100000000000000000200002000001000000"
    "800001000002000000fe02000000001000000400010000008000010000020a0a"
    "d410000005040000020000000009100020420000000000100000040001000000"
    "8000010000020000000000000100002000020000010000008000010000020a0a"
    "a410000005090000100000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000";

// ------------------------------------------------------------ domains ----

// Device-validated shapes (sf_synth.VALIDATED mirror). Only (128,128).
inline bool validated(int M, int K) {
    return M == 128 && K == 128;
}

// Shapes with a frozen oracle sg00 dir (lift_hip.SOFTMAX_ORACLE_DIRS
// mirror): container emit source for PE0/SP0/tables.
inline bool has_oracle(int M, int K) {
    return (M == 128 && K == 128) || (M == 96 && K == 384);
}

// Oracle dir basename under tools/oracle_sg00/ for (M, K); empty if none.
inline std::string oracle_dir(int M, int K) {
    if (M == 128 && K == 128) return "softmax128";
    if (M == 96 && K == 384) return "softmax96x384";
    return std::string();
}

// ------------------------------------------------------------- synth ------

// Port of sf_synth.synth_dve: template-clone + u16 field patches.
inline std::vector<uint8_t> synth_dve(int M, int K) {
    auto d = nasm::hex2bytes(kSfDve_hex);
    nasm::poke_u16s(d, 140, -4 * K);
    nasm::poke_u16s(d, 152, K);
    nasm::poke_u16s(d, 162, M);
    nasm::poke_u16s(d, 226, M);
    nasm::poke_u16s(d, 280, K);
    nasm::poke_u16s(d, 290, M);
    nasm::poke_u16s(d, 300, 0x4000 + 4 * K + 0x10);
    nasm::poke_u16s(d, 332, 0x4000 + 4 * K + 0x10);
    nasm::poke_u16s(d, 354, M);
    nasm::poke_u16s(d, 364, 0x4000 + 4 * K + 0x18);
    return d;
}

// Port of sf_synth.synth_act.
inline std::vector<uint8_t> synth_act(int M, int K) {
    auto a = nasm::hex2bytes(kSfAct_hex);
    nasm::poke_u16s(a, 208, -4 * K);
    nasm::poke_u16s(a, 218, K);
    int tail = (128 - M) / 32;  // Python floor-div; max(0,.) clamps negatives
    if (tail < 0) tail = 0;
    nasm::poke_u16s(a, 226, 0x780 - 0x20 * tail);
    nasm::poke_u16s(a, 250, K);
    nasm::poke_u16s(a, 290, 0x8000 + M);
    nasm::poke_u16s(a, 282, K);
    nasm::poke_u16s(a, 292, 0x4000 + 4 * K + 0x18);
    nasm::poke_u16s(a, 304, 0x4000 + 4 * K + 0x20);
    nasm::poke_u16s(a, 314, K);
    return a;
}

// Port of sf_synth.synth_pool.
inline std::vector<uint8_t> synth_pool(int M, int K) {
    auto p = nasm::hex2bytes(kSfPool_hex);
    nasm::poke_u16s(p, 152, 4 * K);
    nasm::poke_u16s(p, 160, M);
    nasm::poke_u16s(p, 164, 4 * K);
    nasm::poke_u16s(p, 168, -4 * K);
    nasm::poke_u16s(p, 184, M);
    nasm::poke_u16s(p, 188, 4 * K);
    nasm::poke_u16s(p, 208, 0x4000 + 4 * K + 0x20);
    nasm::poke_u16s(p, 224, M);
    nasm::poke_u16s(p, 228, 4 * K);
    nasm::poke_u16s(p, 240, 4 * K);
    nasm::poke_u16s(p, 248, M);
    nasm::poke_u16s(p, 252, 4 * K);
    return p;
}

// ---------------------------------------------------------- streams ------

inline std::map<std::string, std::vector<uint8_t>> synth_streams(int M, int K) {
    return {{"DVE0.bin", synth_dve(M, K)},
            {"Activation0.bin", synth_act(M, K)},
            {"Pool0.bin", synth_pool(M, K)}};
}

}  // namespace nsf
// rms.hpp: C++ port of tools/rms_synth.py (RMSNorm engine stream synthesis:
// DVE reduce + ACT chain + Pool staging). Byte-exact acceptance: oracle hex
// in oracle_ref2.txt (rms128 / rms256), via test_rms.cpp.
//
// Own synthesis of the RMSNorm engine streams (DVE reduce + ACT chain).
// y = x * rsqrt(mean(x^2, -1) + eps), x [M, K] f32. NO PE engine.
//
// Structure (decoded from rms128 [128,128] + rms256 [256,128] oracles):
//
// DVE0 (256B):
//   slot192 = op66 TENSOR_REDUCE_ARITH_OP: wait (5,4) = pool-in sem4,
//     u16@210 = 1 if M <= 128 else K, u16@216 = K, u16@218 = P (M/128),
//     u16@236 = 0x4000 + 4M + 8 (PSUM reduce-result base, in op10 @224),
//     u16@244 = P.
// Activation0: prologue [177][204][160][35] + pairs:
//   setup (op33+op122): u16@272 = -4M, u16@282 = M, u32@296 = K*K,
//     u16@316 = 0x4008, f32@292 = 1.0;
//   sqrt/div (op33+op170): u16@330 = P, u16@336 = 0x4000+4M+8,
//     f32@356 = 1/K, f32@360 = eps, u16@368 = 0x4000+4M+0x10, @374 = P;
//   y-passes j = 0..P-1 (see y_pair; family constants A/B/C verified on
//   oracles M in {128,256,384,512,640-fallback}; M640 = preload-split family).
// Pool0: [op212 d0 sem8][op128][op67+op10][op212 d1 sem9][op128][op164]:
//   u16@152/164/188 = 2P, @168 = -4M, @218/250 = P, @272 = 0x4000+4M+8,
//   @292/304/316 = 2P.
//
// Verified byte-exact vs rms128 (M=128) and rms256 (M=256) oracles.
// Constants = rms128 oracle bytes (M=128, K=128, eps=1e-6 base).
//
// Template-clone + field-patch port: base oracle streams embedded as hex,
// patched at fixed offsets (nasm::poke_* = struct.pack_into parity).
#pragma once

#include <cstdint>
#include <vector>
#include <string>
#include <map>
#include <stdexcept>
#include <cstring>

#include "hexbytes.hpp"

namespace nrms {

// ------------------------------------------------------- base streams ----
// Dumped from tools/rms_oracles/rms128/{DVE0,Activation0,Pool0}.bin.

// kRmsDve: 256 bytes
inline const char* kRmsDve_hex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "4910000000001306000000000000000000000000000000000000000001000000"
    "0500800000000000000000000040000001000100010001000100010001000100"
    "4210000005041306010000000840000001000100010001008000010001000100"
    "0a0a800004020000000000000842000001000100010001000100010001000100";

// kRmsPool: 384 bytes
inline const char* kRmsPool_hex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "d410000000000000000000000008100000000000000000200002000001000000"
    "800001000002000000fe02000000001000000400010000008000010000020a0a"
    "4310000005041303020000000000000010420000010001000100010001000100"
    "0a0a80001d000000000000000000000018420000010001000100010001000100"
    "d410000005040000030000000009100020420000000000100000040001000000"
    "8000010000020000000000000100002000020000010000008000010000020a0a"
    "a410000005090000100000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000";

// kRmsAct: 448 bytes
inline const char* kRmsAct_hex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "a010000005080000100000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "2310000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "2110000005061304010000000000000000fe0200010001000100800001000100"
    "7a0a801e0000803f004000000000000008400000010001000100800001000100"
    "2110000005061304020000000100000108420000010001000100010001000100"
    "aa0a80800000003cbd3786350000000010420000010001000100010001000100"
    "2110000005031304010000000101000100fe0200010001000100800001000100"
    "aa0a808018420000000000000000000020420000010001000100800001000100";

// ------------------------------------------------------------ domains ----

// Domains with device-verified numerics (stream bytes = oracle-equal at
// these points). Mirrors the Python VALIDATED set: M in {128..512 step 128}
// at K=128. K in {256,+} unprobed: device K256 = wrong values (reduce may
// need K/128 sub-passes and per-pass row caps not visible in the two
// K=128 oracles).
inline bool validated(int M, int K) {
    return (K == 128 && M >= 128 && M <= 512 && M % 128 == 0);
}

// ------------------------------------------------------------- DVE0 ------

inline std::vector<uint8_t> synth_dve(int M, int K) {
    int P = M / 128;
    auto d = nasm::hex2bytes(kRmsDve_hex);
    nasm::poke_u16s(d, 210, (M <= 128) ? 1 : K);
    nasm::poke_u16s(d, 216, K);
    nasm::poke_u16s(d, 218, P);
    nasm::poke_u16s(d, 236, 0x4000 + 4 * M + 8);
    nasm::poke_u16s(d, 248, P);
    return d;
}

// ------------------------------------------------------- ACT y-passes ----

// (op33, op170) 64B for y-pass j (0-based), cloned from rms128 y0.
//
// Verified against oracles M in {128,256,384,512} (P = M/128):
//   y_j op33: wait (5,3) if j==0 else (0,0); const (13,04) iff P==1 or
//     j == P-1; phase 1 if j==0 else 0; u16@16 = -4M + 4K*j; @26 = K.
//   op170: u16@4 = 0x4000 + 4M + C4 + 4j with
//     C4 = 0x18 + 0x10*((P-1)//2)  for P > 1, else 0x18 (P==1: 0x4218
//     base at M=128 = 4M + 0x18 fits the same formula);
//     u16@16 = 0x4000 + 4M + C4 + 8*ceil(P/2) + 4K*j;  @26 = K.
inline std::vector<uint8_t> y_pair(int j, int P, int M, int K) {
    auto act = nasm::hex2bytes(kRmsAct_hex);
    std::vector<uint8_t> a(act.begin() + 384, act.begin() + 448);
    bool last = (j == P - 1) && P > 1;
    bool first = (j == 0);
    if (first) {
        nasm::poke_u16(a, 4, 0x0305);  // wait (5,3)
        nasm::poke_u16(a, 8, 1);       // phase 1
        if (P > 1) nasm::poke_u16(a, 6, 0);  // const ->0
    } else if (last) {
        nasm::poke_u16(a, 4, 0);       // wait (0,0)
        nasm::poke_u16(a, 8, 0);       // phase 0
    } else {  // intermediate
        a[4] = a[5] = a[6] = a[7] = 0;
        nasm::poke_u16(a, 8, 0);
    }
    nasm::poke_u16s(a, 16, -4 * M + 4 * K * j);
    nasm::poke_u16s(a, 26, K);
    int g = (P - 1) / 2;
    int q = (P + 1) / 2;
    int A = 0x10 + 8 * g;   // sqrt-div / pool @208 step
    int B = A + 8 * q;      // op170@4 base / pool @240
    int C = A + 0x10 * q;   // op170@16 base / pool @272
    nasm::poke_u16s(a, 32 + 4, 0x4000 + 4 * M + B + 4 * j);       // op170@4
    nasm::poke_u16s(a, 32 + 16, 0x4000 + 4 * M + C + 4 * K * j);  // op170@16
    nasm::poke_u16s(a, 32 + 26, K);
    return a;
}

// ------------------------------------------------------------ ACT -------

inline std::vector<uint8_t> synth_act(int M, int K, float eps) {
    int P = M / 128;
    auto a = nasm::hex2bytes(kRmsAct_hex);  // 448B = prologue + setup + sqrt/div + y0
    nasm::poke_u16s(a, 272, -4 * M);                 // pair1 op33@16
    nasm::poke_u16s(a, 282, M);                      // pair1 op33@26
    nasm::poke_u32(a, 296, uint32_t(K) * uint32_t(K));
    nasm::poke_u16s(a, 346, P);                      // pair2 op33@26
    nasm::poke_u16s(a, 336, 0x4000 + 4 * M + 8);     // pair2 op33@16
    nasm::poke_u16s(a, 314, M);                      // op122@26 (per-pass rows)
    nasm::poke_u16s(a, 378, P);                      // pair2 op170@26
    nasm::poke_f32(a, 356, 1.0f / float(K));
    nasm::poke_f32(a, 360, eps);
    nasm::poke_u16s(a, 368, 0x4000 + 4 * M + 0x10 + 8 * ((P - 1) / 2));  // pair2 op170@16
    std::vector<uint8_t> out(a.begin(), a.begin() + 384);
    for (int j = 0; j < P; ++j) {
        auto p = y_pair(j, P, M, K);
        out.insert(out.end(), p.begin(), p.end());
    }
    return out;
}

// ------------------------------------------------------------ Pool -------

inline std::vector<uint8_t> synth_pool(int M, int K) {
    int P = M / 128;
    auto p = nasm::hex2bytes(kRmsPool_hex);
    nasm::poke_u16s(p, 152, 4 * M);
    nasm::poke_u16s(p, 164, 4 * M);
    nasm::poke_u16s(p, 168, -4 * M);
    nasm::poke_u16s(p, 188, 4 * M);
    nasm::poke_u16s(p, 218, P);
    nasm::poke_u16s(p, 250, P);
    int g = (P - 1) / 2;
    int q = (P + 1) / 2;
    nasm::poke_u16s(p, 208, 0x4000 + 4 * M + 0x10 + 8 * g);
    nasm::poke_u16s(p, 240, 0x4000 + 4 * M + 0x10 + 8 * g + 8 * q);
    nasm::poke_u16s(p, 272, 0x4000 + 4 * M + 0x10 + 8 * g + 0x10 * q);
    nasm::poke_u16s(p, 292, 4 * M);
    nasm::poke_u16s(p, 304, 4 * M);
    nasm::poke_u16s(p, 316, 4 * M);
    return p;
}

// ---------------------------------------------------------- streams ------

inline std::map<std::string, std::vector<uint8_t>> synth_streams(int M, int K, float eps) {
    return {{"DVE0.bin", synth_dve(M, K)},
            {"Activation0.bin", synth_act(M, K, eps)},
            {"Pool0.bin", synth_pool(M, K)}};
}

}  // namespace nrms
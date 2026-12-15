// mm_universal.hpp: matmul container symbols ported from tools/mm_synth.py
// lines 583-646: UNIVERSAL_DVE_HEX / UNIVERSAL_SP_HEX (frozen engine/queue
// config constants, byte-identical across all 29 oracle buckets), QUEUE_SETS
// and identity_desc(M, K, N) (the SP0.json identity-refill DMA desc), plus
// the identity npy writer (numpy.save parity for eye(128) f32).
//
// mm.hpp itself is NOT edited; this header extends via nmm::final_scheme.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "hexbytes.hpp"
#include "mm.hpp"
#include "neff_writer.hpp"

namespace nmmu {

// ------------------------------------------------- universal engine streams --
// mm_synth.UNIVERSAL_DVE_HEX (128B) / UNIVERSAL_SP_HEX (192B), verbatim.

inline const char* kUniversalDveHex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000";

inline const char* kUniversalSpHex =
    "b110000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "cc10000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "c110000000000000000000007153505370696c6c52656c6f6164300000000000"
    "0000000000000000000000000000000000000000000000000000000000000000";

inline std::vector<uint8_t> universal_dve() {
    return nasm::hex2bytes(kUniversalDveHex);
}
inline std::vector<uint8_t> universal_sp() {
    return nasm::hex2bytes(kUniversalSpHex);
}

// ---------------------------------------------------------------- queues ----

// mm_synth.QUEUE_SETS (insertion order preserved: qPoolDynamic, qSPSpillReload0).
inline const std::vector<std::pair<std::string, std::vector<int>>>& queue_sets() {
    static const std::vector<std::pair<std::string, std::vector<int>>> q = {
        {"qPoolDynamic", {8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}},
        {"qSPSpillReload0", {24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39}},
    };
    return q;
}

// --------------------------------------------------------- identity desc ----

// The identity_desc wring predicate (mm_synth.py 615-617). NOTE: differs
// from nmm::wring (PE-synthesis variant) in the third clause (K != 128).
inline bool id_wring(int M, int K, int N) {
    return (M == 32 && K >= 512 && N <= 128) ||
           (N >= 256 && K >= 256 && M <= 64) ||
           (N >= 256 && M == 64 && K != 128);
}

// rows logic (mm_synth.py identity_desc 618-626).
inline int identity_rows(int M, int K, int N) {
    std::string kind = nmm::final_scheme(M, K, N).kind;
    bool wr = id_wring(M, K, N);
    if (((kind == "pv" || wr) && !(M == 64 && K == 512 && N == 384)) ||
        (K >= 1024 && M <= 64) ||
        (kind == "col" && N >= 384 && M <= 32) ||
        (M == 64 && K == 128 && N == 256))
        return 512;
    if (M == 64 && K == 512 && N == 384)
        return 256;  // degenerate compiler oracle (d2 = 0)
    return 4 * M;
}

// SP0.json identity-refill DMA desc (single qSPSpillReload0 @24).
// Key order = Python dict insertion order (loader is order-sensitive).
inline nasm::Json identity_desc(int M, int K, int N) {
    int rows = identity_rows(M, K, N);
    nasm::Json desc = nasm::Json::object();
    desc.set("from", nasm::Json::str("identity_0_sg0000"));
    desc.set("from_dtype", nasm::Json::str("float32"));
    desc.set("from_off", nasm::Json::number(0));
    nasm::Json fs = nasm::Json::array();
    fs.arr.push_back(nasm::Json::number(rows));
    fs.arr.push_back(nasm::Json::number(128));
    desc.set("from_sizes", fs);
    nasm::Json fst = nasm::Json::array();
    fst.arr.push_back(nasm::Json::number(1));
    fst.arr.push_back(nasm::Json::number(512));
    desc.set("from_steps", fst);
    desc.set("num_tiling_dimensions", nasm::Json::number(1));
    desc.set("op", nasm::Json::str("copy"));
    desc.set("to", nasm::Json::str("SB"));
    desc.set("to_dtype", nasm::Json::str("float32"));
    desc.set("to_off", nasm::Json::number(0x30000 - rows));
    nasm::Json ts = nasm::Json::array();
    ts.arr.push_back(nasm::Json::number(rows));
    ts.arr.push_back(nasm::Json::number(128));
    desc.set("to_sizes", ts);
    nasm::Json tst = nasm::Json::array();
    tst.arr.push_back(nasm::Json::number(1));
    tst.arr.push_back(nasm::Json::number(262144));
    desc.set("to_steps", tst);

    nasm::Json j = nasm::Json::object();
    j.set("#comment", nasm::Json::str("I-52-0-block-1"));
    nasm::Json arr = nasm::Json::array();
    arr.arr.push_back(desc);
    j.set("desc", arr);
    j.set("id", nasm::Json::number(0));
    j.set("queue", nasm::Json::str("qSPSpillReload0"));
    j.set("semaphore", nasm::Json::number(24));
    return j;
}

// ---------------------------------------------------------- identity npy ----

// Byte-parity writer for numpy.save(np.eye(128, dtype=float32).reshape(128,
// 128, 1, 1)): npy v1.0 = magic \x93NUMPY + ver(1,0) + u16-LE header len +
// header dict space-padded so (64 + header_len) % 64 == 0 ending in '\n',
// then 65536 data bytes (eye row-major f32).
inline std::vector<uint8_t> identity_npy() {
    std::vector<uint8_t> out;
    const char magic[6] = {char(0x93), 'N', 'U', 'M', 'P', 'Y'};
    out.insert(out.end(), magic, magic + 6);
    out.push_back(1);
    out.push_back(0);

    std::string header =
        "{'descr': '<f4', 'fortran_order': False, 'shape': (128, 128, 1, 1), }";
    size_t total = 10 + header.size() + 1;  // preamble + dict + newline
    size_t pad = (64 - (total % 64)) % 64;  // numpy aligns 10+header_len to 64
    header.append(pad, ' ');
    header.push_back('\n');

    uint16_t hl = uint16_t(header.size());
    out.push_back(uint8_t(hl & 0xFF));
    out.push_back(uint8_t(hl >> 8));
    out.insert(out.end(), header.begin(), header.end());

    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 128; ++j) {
            float v = (i == j) ? 1.0f : 0.0f;
            uint32_t b;
            std::memcpy(&b, &v, 4);
            for (int k = 0; k < 4; ++k) out.push_back(uint8_t(b >> (8 * k)));
        }
    }
    return out;
}

}  // namespace nmmu
// hexbytes.hpp: shared byte-stream helpers for the template-clone
// synthesizer ports (ew / rms / deq / act). Oracle base streams are embedded
// as hex constants and patched at fixed offsets; these helpers do the hex
// parse + little-endian field pokes that the Python ports do with
// struct.pack_into. Dependency-free, header-only, C++20.
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace nasm {

inline uint8_t hex_nibble(char c) {
    if (c >= '0' && c <= '9') return uint8_t(c - '0');
    if (c >= 'a' && c <= 'f') return uint8_t(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return uint8_t(c - 'A' + 10);
    throw std::invalid_argument(std::string("bad hex char: ") + c);
}

// Parse a hex string (whitespace / newlines tolerated) into bytes.
inline std::vector<uint8_t> hex2bytes(const std::string& h) {
    std::vector<uint8_t> out;
    out.reserve(h.size() / 2);
    uint8_t hi = 0;
    bool have_hi = false;
    for (char c : h) {
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        uint8_t n = hex_nibble(c);
        if (!have_hi) { hi = n; have_hi = true; }
        else { out.push_back(uint8_t((hi << 4) | n)); have_hi = false; }
    }
    if (have_hi) throw std::invalid_argument("odd hex length");
    return out;
}

// Little-endian field pokes into a byte stream (struct.pack_into parity).
inline void poke_u16(std::vector<uint8_t>& b, size_t off, uint16_t v) {
    b[off] = uint8_t(v & 0xFF);
    b[off + 1] = uint8_t(v >> 8);
}

inline void poke_u32(std::vector<uint8_t>& b, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) b[off + i] = uint8_t(v >> (8 * i));
}

inline void poke_f32(std::vector<uint8_t>& b, size_t off, float f) {
    uint32_t v;
    std::memcpy(&v, &f, 4);
    poke_u32(b, off, v);
}

// Python `struct.pack_into("<H", buf, off, val & 0xFFFF)` parity: takes a
// signed value and masks to u16 (handles negative deltas like -4*M).
inline void poke_u16s(std::vector<uint8_t>& b, size_t off, int32_t v) {
    poke_u16(b, off, uint16_t(uint32_t(v) & 0xFFFFu));
}

// Little-endian u16 read (struct.unpack_from("<H", ...) parity).
inline uint16_t get_u16(const std::vector<uint8_t>& b, size_t off) {
    return uint16_t(uint16_t(b[off]) | (uint16_t(b[off + 1]) << 8));
}

}  // namespace nasm
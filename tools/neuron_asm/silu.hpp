// silu.hpp: C++ port of tools/silu_synth.py - silu stream synthesis,
// y = silu(gate) * up = gate * sigmoid(gate) * up. Byte-identical to the
// Python synthesizer for n in VALIDATED.
//
// One NEFF graph, one NeuronCore, f32, 128 partitions:
//   Pool  op212 PSEUDO_DMA_DIRECT2D: gate HBM->SB (sem 8), up HBM->SB
//         (sem 9), out SB->HBM (sem 12, waits DVE sem 6 GE 1) + op164 tail
//         (waits out DMA sem 12 GE 16, truncated to 32B + 32 zero bytes).
//   ACT   op35 ACTIVATION_TABLE_LOAD + op33 ACTIVATE sigmoid(gate) -> sig
//         (func 5, waits memset sem 5 GE 1, updates ACT sem 4); additive
//         bias = memset'd f32 vector (bias_ptr mode, b[32]=0x7A).
//   DVE   op73 MEMSET(bias=0) (waits gate DMA sem 8 GE 16, updates sem 5),
//         op65 MULT gate*sig -> silu (waits ACT sem 4 GE 1),
//         op65 MULT silu*up -> out (waits up DMA sem 9 GE 16, updates sem 6).
//
// Chain: gate DMA -> memset -> ACT sigmoid -> MULT(gate*sig) -> MULT(silu*up)
// -> out DMA. DVE executes in stream order, so the second MULT sees `silu`
// from the first; it waits on the up-DMA semaphore for `up`.
//
// SB layout (deterministic allocator, upward from SCRATCH0):
//   gate@0x4000, up@+4n, sig@+8n, silu@+12n, out@+16n, bias@+20n.
//
// DEVICE-PROVEN (trn1, neuronctl, f32): n in {1024, 4096, 8192} pass vs
// numpy silu (maxdiff ~6-8e-07 = ACT sigmoid LUT approx error, not a bug).
// VALIDATED = {1024, 4096, 8192} (op65 MULT chain, template-A style P
// passes; P*16 must fit u16 -> P <= 4095 -> n <= ~524160, guarded in
// synth_streams).
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "hexbytes.hpp"

namespace nsilu {

// struct.pack_into("<Q") parity: little-endian u64 write (hexbytes.hpp has
// no u64 poke; the op212 descs need it for the HBM/SB marker addresses).
inline void poke_u64(std::vector<uint8_t>& b, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) b[off + i] = uint8_t(v >> (8 * i));
}

inline constexpr uint32_t kPsum = 0x02000000;
inline constexpr uint32_t kScratch0 = 0x4000;
inline constexpr uint32_t kPartStride = 0x40000;
inline constexpr uint8_t kFp32 = 0x0A;
inline constexpr uint16_t kAluMul = 6;
inline constexpr uint8_t kActSigmoid = 5;
inline constexpr uint8_t kWaitGe = 5;
inline constexpr uint8_t kUpdInc = 19;
inline constexpr uint8_t kSemDmaGate = 8;
inline constexpr uint8_t kSemDmaUp = 9;
inline constexpr uint8_t kSemDmaOut = 12;
inline constexpr uint8_t kSemMemset = 5;
inline constexpr uint8_t kSemAct = 4;
inline constexpr uint8_t kSemDve = 6;

// Python _head(b, op, wait, upd): b[0]=op, b[1]=16; wait -> b[4]=WAIT_GE,
// b[5]=sem, u32@8=val; upd -> b[6]=UPD_INC, b[7]=upd. Sentinel semantics
// match the Python None checks (wait tuple always truthy, upd `is not None`):
// wait_sem < 0 = no wait, upd < 0 = no update.
inline void head(std::vector<uint8_t>& b, uint8_t op,
                 int wait_sem, int wait_val, int upd) {
    b[0] = op;
    b[1] = 16;
    if (wait_sem >= 0) {
        b[4] = kWaitGe;
        b[5] = uint8_t(wait_sem);
        nasm::poke_u32(b, 8, uint32_t(wait_val));
    }
    if (upd >= 0) {
        b[6] = kUpdInc;
        b[7] = uint8_t(upd);
    }
}

// Python _pattern(b, off, addr, num, step=1, fill=1): MEM_PATTERN, 16 bytes:
// u32@off=addr, i16@off+4=step, u16@off+6=fill, u16@off+8=fill,
// u16@off+10=num, u16@off+12=1, u16@off+14=1.
inline void pattern(std::vector<uint8_t>& b, size_t off, uint32_t addr,
                    uint16_t num, int16_t step = 1, uint16_t fill = 1) {
    nasm::poke_u32(b, off, addr);
    nasm::poke_u16(b, off + 4, uint16_t(step));
    nasm::poke_u16(b, off + 6, fill);
    nasm::poke_u16(b, off + 8, fill);
    nasm::poke_u16(b, off + 10, num);
    nasm::poke_u16(b, off + 12, 1);
    nasm::poke_u16(b, off + 14, 1);
}

// Python slot(op=None, wait=None, upd=None): 64 zero bytes, head if op given.
inline std::vector<uint8_t> slot(int op = -1, int wait_sem = -1,
                                 int wait_val = 0, int upd = -1) {
    std::vector<uint8_t> b(64, 0);
    if (op >= 0) head(b, uint8_t(op), wait_sem, wait_val, upd);
    return b;
}

// Python activate(src, dst, n, func, nch=128, wait, upd, bias_ptr): op33
// ACTIVATE, dst = func(src * 1.0 + bias). bias_ptr < 0 = the None branch
// (inline scalar mode); otherwise bias-pointer mode (b[32]=0x7A, u32@40).
inline std::vector<uint8_t> activate(uint32_t src, uint32_t dst, int n,
                                      int func, int nch = 128,
                                      int wait_sem = -1, int wait_val = 0,
                                      int upd = -1, int bias_ptr = -1) {
    std::vector<uint8_t> b(64, 0);
    head(b, 33, wait_sem, wait_val, upd);
    if (bias_ptr < 0) {
        b[12] = 1;
        b[15] = 1;
        b[32] = 0xAA;
    } else {
        b[32] = 0x7A;
        nasm::poke_u32(b, 40, uint32_t(bias_ptr));
    }
    pattern(b, 16, src, uint16_t(n));
    b[33] = kFp32;
    b[34] = uint8_t(nch);
    b[35] = uint8_t(func);
    nasm::poke_f32(b, 36, 1.0f);
    pattern(b, 48, dst, uint16_t(n));
    return b;
}

// Python tensor_tensor(src0, src1, dst, n, alu, wait, upd): op65
// TENSOR_TENSOR_ARITH, dst = src0 alu src1.
inline std::vector<uint8_t> tensor_tensor(uint32_t src0, uint32_t src1,
                                          uint32_t dst, int n, int alu,
                                          int wait_sem = -1, int wait_val = 0,
                                          int upd = -1) {
    std::vector<uint8_t> b(64, 0);
    head(b, 65, wait_sem, wait_val, upd);
    b[12] = 0xAA;
    b[13] = kFp32;
    b[14] = uint8_t(alu);
    b[15] = 128;
    pattern(b, 16, src0, uint16_t(n));
    pattern(b, 32, src1, uint16_t(n));
    pattern(b, 48, dst, uint16_t(n));
    return b;
}

// Python memset(dst): op73 MEMSET of one f32 per partition (the ACT bias
// vector), no wait/update head.
inline std::vector<uint8_t> memset_(uint32_t dst) {
    std::vector<uint8_t> b(64, 0);
    b[0] = 73;
    b[1] = 16;
    b[28] = 1;
    b[32] = 5;
    b[34] = 128;
    nasm::poke_u32(b, 44, dst);
    for (int i = 0; i < 8; ++i) nasm::poke_u16(b, size_t(48 + 2 * i), 1);
    return b;
}

// Python _memset_headed(dst, wait, upd): memset body with the wait/update
// head. synth_streams uses this (the plain memset it appends first is
// overwritten by this - net effect identical).
inline std::vector<uint8_t> memset_headed(uint32_t dst, int wait_sem = -1,
                                          int wait_val = 0, int upd = -1) {
    std::vector<uint8_t> b(64, 0);
    head(b, 73, wait_sem, wait_val, upd);
    b[28] = 1;
    b[32] = 5;
    b[34] = 128;
    nasm::poke_u32(b, 44, dst);
    for (int i = 0; i < 8; ++i) nasm::poke_u16(b, size_t(48 + 2 * i), 1);
    return b;
}

// Python hbm(table_index, offset=0) / sbuf(addr): 64-bit marker addresses
// (0x20<<56 = HBM var via DGE table, 0x10<<56 = scratch).
inline uint64_t hbm(uint64_t table_index, uint64_t offset = 0) {
    return (uint64_t(0x20) << 56) | (table_index << 32) | offset;
}

inline uint64_t sbuf(uint64_t addr) {
    return (uint64_t(0x10) << 56) | addr;
}

// Python dma(sem, src, src_dims, dst, dst_dims, elem, wait): op212
// PSEUDO_DMA_DIRECT2D; completion adds 16 to semaphore `sem`.
inline std::vector<uint8_t> dma(uint8_t sem, uint64_t src,
                                const uint32_t src_dims[4], uint64_t dst,
                                const uint32_t dst_dims[4], uint32_t elem,
                                int wait_sem = -1, int wait_val = 0) {
    std::vector<uint8_t> b(64, 0);
    head(b, 212, wait_sem, wait_val, -1);
    b[13] = sem;
    b[14] = 16;
    poke_u64(b, 16, src);
    nasm::poke_u32(b, 24, src_dims[0]);
    nasm::poke_u32(b, 28, src_dims[1]);
    nasm::poke_u16(b, 32, uint16_t(src_dims[2]));
    nasm::poke_u16(b, 34, uint16_t(src_dims[3]));
    nasm::poke_u16(b, 36, elem);
    poke_u64(b, 40, dst);
    nasm::poke_u32(b, 48, dst_dims[0]);
    nasm::poke_u32(b, 52, dst_dims[1]);
    nasm::poke_u16(b, 56, uint16_t(dst_dims[2]));
    nasm::poke_u16(b, 58, uint16_t(dst_dims[3]));
    nasm::poke_u16(b, 60, elem);
    b[62] = kFp32;
    b[63] = kFp32;
    return b;
}

// Python PROLOGUE = slot(177) + slot(204): 128 bytes.
inline std::vector<uint8_t> prologue() {
    std::vector<uint8_t> b = slot(177);
    std::vector<uint8_t> s = slot(204);
    b.insert(b.end(), s.begin(), s.end());
    return b;
}

// Python layout(n): deterministic SB allocator, gate/up/sig/silu/out/bias
// upward from SCRATCH0.
struct Layout {
    uint32_t gate, up, sig, silu, out, bias;
};

inline Layout layout(int n) {
    uint32_t s = kScratch0;
    return Layout{s, s + 4u * uint32_t(n), s + 8u * uint32_t(n),
                  s + 12u * uint32_t(n), s + 16u * uint32_t(n),
                  s + 20u * uint32_t(n)};
}

// Python VALIDATED: device-proven element counts (op65 MULT chain,
// template-A style P passes). Separate from the synth_streams range guard.
inline bool validated(int n) {
    return n == 1024 || n == 4096 || n == 8192;
}

// Python synth_streams(n): -> engine streams for y = silu(gate) * up over
// n elements. Range guard matches the Python ValueError.
inline std::map<std::string, std::vector<uint8_t>> synth_streams(int n) {
    if (n <= 0 || (n + 127) / 128 > 4095)
        throw std::invalid_argument(
            "silu synth: n out of range (1..~524160)");
    Layout lay = layout(n);
    std::vector<uint8_t> pe = prologue();
    std::vector<uint8_t> sp = prologue();
    std::vector<uint8_t> act = prologue();
    std::vector<uint8_t> dve = prologue();
    std::vector<uint8_t> pool = prologue();

    // Pool: gate HBM->SB (sem 8), up HBM->SB (sem 9), out SB->HBM (sem 12,
    // waits MULT2), then the op164 tail (first 32B + 32 zero bytes).
    uint32_t rowb = 4u * uint32_t(n);
    const uint32_t dims[4] = {rowb, 1, 1, 1};
    auto append = [](std::vector<uint8_t>& dst, const std::vector<uint8_t>& src) {
        dst.insert(dst.end(), src.begin(), src.end());
    };
    append(pool, dma(kSemDmaGate, hbm(0), dims, sbuf(lay.gate), dims, rowb));
    append(pool, dma(kSemDmaUp, hbm(1), dims, sbuf(lay.up), dims, rowb));
    append(pool, dma(kSemDmaOut, sbuf(lay.out), dims, hbm(2), dims, rowb,
                    kSemDve, 3));
    std::vector<uint8_t> tail = slot(164, kSemDmaOut, 16);
    tail.resize(32);
    tail.insert(tail.end(), 32, 0);
    append(pool, tail);

    // ACT: sigmoid(gate) -> sig, waits memset (sem 5), updates ACT (sem 4).
    append(act, slot(35));
    append(act, activate(lay.gate, lay.sig, n, kActSigmoid, 128,
                         kSemMemset, 1, kSemAct, int(lay.bias)));

    // DVE: memset(bias) headed off the gate DMA, then the two MULTs.
    append(dve, memset_headed(lay.bias, kSemDmaGate, 16, kSemMemset));
    // RAW rule: MULT1 bumps kSemDve; a 1-element carrier holds the up-DMA
    // wait; MULT2 waits kSemDve >= 2 (DVE has no read-after-write interlock).
    append(dve, tensor_tensor(lay.gate, lay.sig, lay.silu, n, kAluMul,
                              kSemAct, 1, kSemDve));
    append(dve, tensor_tensor(lay.up, lay.up, lay.out, 1, kAluMul,
                              kSemDmaUp, 16, kSemDve));
    append(dve, tensor_tensor(lay.silu, lay.up, lay.out, n, kAluMul,
                              kSemDve, 2, kSemDve));

    return {{"PE0.bin", pe}, {"SP0.bin", sp}, {"DVE0.bin", dve},
            {"Activation0.bin", act}, {"Pool0.bin", pool}};
}

}  // namespace nsilu
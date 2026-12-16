// dve_add.hpp: C++ port of tools/dve_add_synth.py - synthesis of the op65
// NEURON_ISA_TPB_OPCODE_TENSOR_TENSOR_ARITH_OP elementwise streams,
// y = scale * (a OP b), default OP = ADD. Unblocks residual_add, the split-K
// device-side merge and silu's add/div stages.
//
// op65 is the n>128 "first pass" of the elementwise container (ew template A):
// pool stages x (sem8) and w (sem9) into DVE scratch, op65 combines them with
// one ALU code, ACTIVATE applies a constant scale, op212-out drains to HBM.
// The op65 unit is one 64B NEURON_ISA_TPB_S3S3D3_TT_STRUCT instruction at
// DVE0 @192; its ALU code is the u16 at unit offset +14 (= DVE0 @206),
// encoded 0x8000 | NEURON_ISA_TPB_ALU_OP.
//
// ALU codes (NEURON_ISA_TPB_ALU_OP, decoded from libnrt.so DWARF):
//   0 BYPASS  1 BITWISE_NOT  2 ARITH_SHIFT_LEFT  3 ARITH_SHIFT_RIGHT
//   4 ADD  5 SUBTRACT  6 MULT  7 DIVIDE  8 MAX  9 MIN  10 BITWISE_AND
//   11 BITWISE_OR  12 BITWISE_XOR ... 29 RSQRT  196 ADD_INT  197 MULT_INT
//   198 SUBTRACT_INT.  Full table + geometry: tools/dve_add_synth.py.
//
// DEVICE-PROVEN (trn1, neuronctl, f32, scale=1.0 passthrough, n>128):
//   0x8004 ADD      y == a+b   bit-exact (maxdiff 0.0) n in {1024,4096,8192}
//   0x8005 SUBTRACT y == a-b   bit-exact (n=4096)
//   0x8008 MAX      y == max    bit-exact (n=4096)
//   0x8009 MIN      y == min    bit-exact (n=4096)
//   0x8006 MULT     reproduces the ew y == a*b baseline (sanity).
//   0x8007 DIVIDE   executes but returns 0 - divide operand staging differs;
//                   separate decode, not needed for add/merge/silu-add.
// n<=128 uses ew template B (op67 TENSOR_SCALAR_ARITH), not op65, so this
// emitter requires n>128.
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "ew.hpp"
#include "hexbytes.hpp"

namespace dve_add {

// op65 unit slot in DVE0 (ew template A) and the ALU-code offset within it.
inline constexpr int kOp65Slot = 192;
inline constexpr int kAluOff = kOp65Slot + 14;  // = 206

// NEURON_ISA_TPB_ALU_OP, encoded 0x8000 | op (the op65 @14 field).
enum AluOp : uint16_t {
    kAluBypass = 0x8000,
    kAluBitwiseNot = 0x8001,
    kAluArithShiftLeft = 0x8002,
    kAluArithShiftRight = 0x8003,
    kAluAdd = 0x8004,
    kAluSubtract = 0x8005,
    kAluMult = 0x8006,
    kAluDivide = 0x8007,
    kAluMax = 0x8008,
    kAluMin = 0x8009,
    kAluBitwiseAnd = 0x800A,
    kAluBitwiseOr = 0x800B,
    kAluBitwiseXor = 0x800C,
    kAluRsqrt = 0x801D,
    kAluAddInt = 0x80C4,
    kAluMultInt = 0x80C5,
    kAluSubtractInt = 0x80C6,
};

// Engine streams for y = scale*(a OP b). Reuses the device-proved ew template
// A synthesis, then rewrites the op65 ALU code at DVE0 @206. scale=1.0 makes
// the ACTIVATE pass an f32 bit-exact passthrough so y == a OP b exactly.
inline std::map<std::string, std::vector<uint8_t>> synth_tt_arith_streams(
        int n, uint16_t alu_op, float scale = 1.0f) {
    if (n <= 128)
        throw std::invalid_argument(
            "op65 TT arith requires n>128 (ew template A; n<=128 is op67)");
    auto streams = new_::synth_streams(n, scale);
    std::vector<uint8_t>& dve = streams["DVE0.bin"];
    if (dve.size() <= kAluOff + 1 || dve[kOp65Slot] != 65)
        throw std::runtime_error(
            "DVE0 @192 is not op65 - expected ew template A");
    nasm::poke_u16(dve, kAluOff, alu_op);
    return streams;
}

// Convenience: y = a + b (residual_add / split-K merge primitive).
inline std::map<std::string, std::vector<uint8_t>> synth_add_streams(int n) {
    return synth_tt_arith_streams(n, kAluAdd, 1.0f);
}

}  // namespace dve_add
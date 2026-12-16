# BITVEC address-field decode (op81 / op83)

Date: 2026-12-16 · Branch: `rocm-to-neff` · Scope: DVE `TENSOR_TENSOR_BITVEC_OP`
(op81, `0x51`) and `TENSOR_SCALAR_BITVEC_OP` (op83, `0x53`) memory-pattern
address fields.

## TL;DR verdict

**The `src`/`dst` address fields are `u32`, not `u16`. BITVEC ops CAN address
scratch above `0xFFFF`.** The `bv_synth` / `rmsnorm_quant_synth` assumption that
the address is a 16-bit field (and the `mod 2^16` wrap that "OPEN question 0"
in `rmsnorm_quant_synth.py` relies on) is a misparse. Stage-Q scratch at
`~0x14820` is directly addressable; no wrap is needed.

Three independent lines of evidence agree:

1. **DWARF field map** (`tools/neff-isa-fields.json`, extracted from
   neuron-dbg): the start-address field is `size: 4` (u32) at offset 16 (src)
   and 48 (dst) for both struct layouts.
2. **Compiler oracles** (real `neuronx-cc` output, the thing the device
   accepts bit-exact): op81 and op83 parse cleanly as u32-address MEM_PATTERNs,
   and one op83 oracle carries a src address of `0x804438` — far above
   `0xFFFF`.
3. **Our own device-proven op65** (`silu_synth._pattern`, u32 addr) already
   reaches `0x2C000` on trn1. op81/op83 reuse the identical MEM_PATTERN layout.

---

## Q1 — u16 or u32 for the address field?

**u32.**

`tools/neff-isa-fields.json` (DWARF-extracted, authoritative). The BITVEC ops
are not in the neuron-dbg *accessor* struct set (`tools/opcode-enum.json`:
op81/op83 `structs: []`), but they reuse the same DWARF struct layouts as their
arith twins op65/op67 (`structs: ['S3S3D3_TT']` / `['S3D3_TS']`):

| struct (prefix) | field | off | size | DWARF addr |
|---|---|---|---|---|
| `common.NEURON_ISA_TPB_S3S3D3_TT_STRUCT` | `src0_mem_pattern_start_addr` | 16 | **4** | `0xe2517e` |
| `common.NEURON_ISA_TPB_S3S3D3_TT_STRUCT` | `src1_mem_pattern_start_addr` | 32 | **4** | `0xe2547a` |
| `common.NEURON_ISA_TPB_S3S3D3_TT_STRUCT` | `dst_mem_pattern_start_addr` | 48 | **4** | `0xe25776` |
| `v2.NEURON_ISA_TPB_S3D3_TS_STRUCT` | `src_mem_pattern_start_addr` | 16 | **4** | `0xe8ee6c` |
| `v2.NEURON_ISA_TPB_S3D3_TS_STRUCT` | `dst_mem_pattern_start_addr` | 48 | **4** | `0xe8fa68` |

Each start-address is a 4-byte union:

- `*_addr_immediate` — off 16/32/48, size 4 (the immediate address)
- `*_addr_reg` — off 16/32/48, size 4
- `*_addr_reg_marker` — off **19/35/51**, size **1** (the top byte)
- `*_addr_reg_regnum` — off 16/32/48, size **1** (the low byte)

So the address is a full 32-bit field; the marker byte (the MSB, at +3) selects
immediate vs register mode (Q2).

## Q2 — can BITVEC address scratch > 0xFFFF?

**Yes.**

Compiler oracle `/tmp/opencode/fp8task/dec8s_x/sg00/DVE0.bin`:

- op83 @6208 (AND): `src u32@16 = 0x00804438`, `marker@19 = 0x00` (immediate),
  `dst u32@48 = 0x00004440`.
- op83 @6464 (SHR): `src u32@16 = 0x00804438`, `op0@36 = 3`, `imm0 u32@40 = 4`,
  `dst u32@48 = 0x00006220`.

`0x804438` = 8,406,072 — well above `0xFFFF` (65,535). The compiler emits it,
the device executes it. A u16 field could not hold it.

Marker semantics (from the same field map + oracles):

- `marker == 0` → **immediate** mode; address = the u32 at @16/@48. Because the
  marker occupies the top byte, an immediate address is effectively 24 bits
  (max `0xFFFFFF` = 16 MiB). `0x14820` and `0x804438` both fit.
- `marker != 0` → **register** mode; `regnum` = low byte at @16/@48 (e.g. the
  gather oracle's `marker@19 = 0x01`, `regnum@16 = 0x18`).

SB scratch lives far below the 24-bit ceiling (silu reaches `0x34000`; the PSUM
window at `0x02000000` is a different address space, not a MEM_PATTERN target).

## Q3 — corrected offsets / widths

### op81 `TENSOR_TENSOR_BITVEC_OP` (S3S3D3_TT, 64 B)

| off | size | field | oracle @576 |
|---|---|---|---|
| 0 | 1 | `header_opcode` = 0x51 | `51` |
| 1 | 1 | `header_inst_word_len` = 16 | `10` |
| 4 | 1 | `events_wait_mode` | `05` |
| 5 | 1 | `events_wait_idx` | `03` |
| 8 | 4 | `events_semaphore_value` | `02000000` |
| 12 | 1 | `in0_in1_dtype` | `33` |
| 13 | 1 | `out_dtype` | `03` |
| 14 | 1 | `op` (ALU: 0x0A=AND, 0x0B=OR, 0x0C=XOR) | `0a` |
| 15 | 1 | `num_active_channels` (=128) | `80` |
| **16** | **4** | **`src0_mem_pattern_start_addr`** | `20400000` = 0x4020 |
| 19 | 1 | `src0 ..._addr_reg_marker` | `00` |
| **32** | **4** | **`src1_mem_pattern_start_addr`** | `28400000` = 0x4028 |
| 35 | 1 | `src1 ..._addr_reg_marker` | `00` |
| **48** | **4** | **`dst_mem_pattern_start_addr`** | `30400000` = 0x4030 |
| 51 | 1 | `dst ..._addr_reg_marker` | `00` |

Each `*_mem_pattern` is 16 B: `addr u32 @+0`, `step i16 @+4`, `fill u16 @+6`,
`fill u16 @+8`, `num u16 @+10`, `u16 @+12`, `u16 @+14`.

### op83 `TENSOR_SCALAR_BITVEC_OP` (S3D3_TS, single 64 B instruction)

op83 is **one** 64-byte instruction (word_len 16 = 16 u32 words), not an
"op83 head + op8 carrier" pair. The `@32..47` region is its scalar-operand
field block, not a second opcode. (Oracle: op83 @6208, next instruction op67
@6272 — exactly 64 B apart.)

| off | size | field | oracle @6208 | oracle @6464 |
|---|---|---|---|---|
| 0 | 1 | `header_opcode` = 0x53 | `53` | `53` |
| 1 | 1 | `header_inst_word_len` = 16 | `10` | `10` |
| 4 | 1 | `events_wait_mode` | `05` | `00` |
| 5 | 1 | `events_wait_idx` | `1d` | `00` |
| 6 | 1 | `events_update_mode` | `13` | `13` |
| 7 | 1 | `events_update_idx` | `06` | `06` |
| 8 | 4 | `events_semaphore_value` | `30000000` | `00000000` |
| 12 | 1 | `accumulator_cmd` | `00` | `00` |
| **16** | **4** | **`src_mem_pattern_start_addr`** | `38448000` = **0x804438** | `38448000` = **0x804438** |
| 19 | 1 | `src ..._addr_reg_marker` | `00` | `00` |
| 32 | 1 | `in_dtype` (8 = INT32) | `08` | `08` |
| 33 | 1 | `out_dtype` (8 = INT32) | `08` | `08` |
| 34 | 1 | `num_active_channels` | `08` | `08` |
| 35 | 1 | `imm0_src` | `00` | `00` |
| 36 | 1 | `op0` (3=SHR, 10=AND, 16=SHL) | `0a` (AND) | `03` (SHR) |
| 37 | 1 | `op1` | `00` | `00` |
| 38 | 1 | `reverse_operands` | `00` | `00` |
| 39 | 1 | `imm1_src` | `00` | `00` |
| **40** | **4** | **`imm0_imm_bitvec_uint32`** (shift / mask) | `0f000000` = 15 | `04000000` = 4 |
| 44 | 4 | `imm1_imm_bitvec_uint32` | `00000000` | `00000000` |
| **48** | **4** | **`dst_mem_pattern_start_addr`** | `40440000` = 0x4440 | `20620000` = 0x6220 |
| 51 | 1 | `dst ..._addr_reg_marker` | `00` | `00` |

DTYPE enum (`docs/neff-isa.md:142`): `INT32 = 8`. The oracle's `0x0808` at
@32/@33 = INT32→INT32, correct for a bit-parallel integer op. (Cross-check:
`docs/fp8-staging-probe.md:156` "dt=8 (0x0808, INT32)".)

`op0` is a **single byte** at @36 (not a u16 "MODE"), and `imm0` is a **u32** at
@40 (`imm0_imm_bitvec_uint32`, size 4) — the oracles write the shift/mask as a
u16 with the upper two bytes zero, consistent with u32.

## Q4 — contradictions to the `bv_synth` u16 assumption

`tools/bv_synth.py` (and its copies in `tools/rmsnorm_quant_synth.py`) encode a
different, wrong layout:

| what bv_synth writes | file:line | truth (field map + oracle) |
|---|---|---|
| `src0` as `u16 @12` | `bv_synth.py:73` (op81), `:109` (op83) | @12 is `accumulator_cmd`/`in0_in1_dtype`; src addr is `u32 @16` |
| `0xFFF0` as `u16 @16` | `bv_synth.py:75`, `:111` | @16 **is** the src address (u32) |
| `dst` as `u16 @48` | `bv_synth.py:85`, `:123` | dst addr is `u32 @48` (low half only → truncates > 0xFFFF) |
| "ALU u16 @14 = 0x800A" | `bv_synth.py:74` | @14 = `op` (0x0A), @15 = `num_active_channels` (0x80). The "0x800A" is op+nch coinciding, not one ALU word |
| op83 = "32 B head + op8 32 B carrier" | `bv_synth.py:18-23, 93-128` | op83 is **one** 64 B instruction; @32..47 is its scalar field block |
| `MODE u16 @36`, `IMM u16 @40` | `bv_synth.py:119-121` | `op0` is u8 @36; `imm0` is u32 @40 |

Consequences:

- **`bv_synth` numerics fail.** Its own `VALIDATED` note (`bv_synth.py:162-168`)
  already admits "numerics FAIL vs numpy (bit-level mismatch TBD)". Writing
  `src0` to @12 corrupts `accumulator_cmd`/dtype and leaves the real src-address
  field (@16) holding `0xFFF0`; the device reads the wrong operand address. The
  2026-11-10 "bit-exact" device proof (AGENTS.md memory 34) was on **compiler
  oracle** graphs, not on `bv_synth` output — the misparse was never caught
  because `bv_synth` was never the thing that ran bit-exact.
- **`rmsnorm_quant_synth._addr` wraps for no reason.** `rmsnorm_quant_synth.py:334-341`
  packs the address as `u16` (`val & 0xFFFF`) with the docstring "*Stage Q
  scratch reaches beyond 0xFFFF (y1 end ~0x14820 for 128x128) ... addresses are
  wrapped mod 2^16 ... OPEN question 0*". That wrap is the bug, not a hardware
  limit. `stage_q_addrs` (`:568-598`) places the whole Q4..Q15 encode chain
  (`v/s/t/au/e/t2/m3/e2/b1/b2/b3/q32/q`) above `y1_end ≈ 0x14820`; `_op65`
  (`:358`), `_op83` (`:462-498`) and `_op81` (`:501-532`) all route those
  addresses through `_addr`, truncating `0x14820 → 0x4820`. **OPEN question 0 is
  resolved: the field is u32; write the full address, drop the wrap.**
- **`silu_synth` is already correct.** `silu_synth._pattern` (`:61-64`) writes
  the address as u32 (`_put(b, off, 'I', addr)`) and its op65 chain is
  device-verified bit-exact up to `0x2C000` (> 0xFFFF). op81/op83 must adopt the
  same u32 writer.

## Corrected address writer (u32, marker-aware)

Drop-in replacement for the `u16` address writes. Mirrors `silu_synth._pattern`
and adds the immediate/register marker byte:

```python
import struct

def _put(b, off, fmt, *v):
    struct.pack_into('<' + fmt, b, off, *v)

def pattern(b, off, addr, num, step=1, fill=1, marker=0, regnum=0):
    """16-byte MEM_PATTERN. addr is a u32 SB offset (immediate mode, marker=0).

    off+0  addr u32   (immediate) / regnum u8 (register mode, marker!=0)
    off+3  marker u8  (0 = immediate, else register)
    off+4  step i16, off+6 fill u16, off+8 fill u16,
    off+10 num u16,  off+12 u16=1, off+14 u16=1
    """
    if marker:
        _put(b, off, 'B', regnum)      # low byte = regnum
        _put(b, off + 3, 'B', marker)  # top byte = marker
    else:
        _put(b, off, 'I', addr & 0xFFFFFF)  # u32 immediate (24-bit effective)
        _put(b, off + 3, 'B', 0)
    _put(b, off + 4, 'hHH', step, fill, fill)
    _put(b, off + 10, 'HHH', num, 1, 1)

# op83 scalar operand block (single 64B instruction):
def op83_scalar(b, op0, imm0, in_dtype=8, out_dtype=8, nch=8):
    _put(b, 32, 'BB', in_dtype, out_dtype)
    _put(b, 34, 'B', nch)
    _put(b, 36, 'B', op0)          # 3=SHR 10=AND 16=SHL
    _put(b, 40, 'I', imm0)         # u32 shift / mask
```

Usage for a Stage-Q-class address: `pattern(b, 16, 0x14820, num=P)` writes
`0x00014820` as a u32 at @16 — no truncation.

## Repro / verification

- Field map: `python3 -c "import json;d=json.load(open('tools/neff-isa-fields.json'));print(d['v2.NEURON_ISA_TPB_S3D3_TS_STRUCT.src_mem_pattern_start_addr'])"`
  → `{'off': 16, 'size': 4, ...}`.
- Oracle bytes: `xxd -s 6208 -l 64 /tmp/opencode/fp8task/dec8s_x/sg00/DVE0.bin`
  (op83 AND), `-s 6464` (op83 SHR); `xxd -s 576 -l 64
  /tmp/opencode/oracle_take_256x128_256/sg00/DVE0.bin` (op81).
- Device probe for the > 0xFFFF claim: `tools/bv_addr_probe.py` (emits one op83
  SHR with src=dst=`0x14820`, u32 addresses; `--selftest` is numpy-only).
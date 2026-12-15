# WEIGHT_MASK (op4) / WEIGHT_SHIFT (op5) probe — trn1

Date: 2026-12-16. Box: trn1 (i-0adbefb8af607c610), libnrt 2.33.10, sunda arch.
Status: **CLOSED — verdict: op4/op5 NOT implemented in trn1 hardware.**

Closes open door #2 in `docs/neuron-unpacking-research.md` ("PE WEIGHT_MASK (4) /
WEIGHT_SHIFT (5) probe: the only unexplored native unpack primitives").

## 1. What op4/op5 are

From the DWARF opcode enum (`readelf --debug-dump=info` on libnrt,
`tools/opcode-enum.json`, full table in `docs/opcode-enum.md`):

| # | hex | name | description | category | oracle | doc | struct |
|---:|---|---|---|---|:--:|:--:|---|
| 4 | 0x04 | `NEURON_ISA_TPB_OPCODE_WEIGHT_MASK` | PE weight mask | weight/matmul | — | Y | — |
| 5 | 0x05 | `NEURON_ISA_TPB_OPCODE_WEIGHT_SHIFT` | PE weight shift | weight/matmul | — | Y | — |

Both sit in the PE weight/matmul family next to LDWEIGHTS (1), MATMUL (2),
PE_REG_WRITE (3), LDTAGS (6), MATMUL_SPARSE (7). Names suggest on-PE unpack
primitives for packed weights (mask a nibble / shift a packed field before the
PE consumes it) — the natural hardware home for int4/fp4 decode. Neither has
ever been emitted by a compiler oracle, and no struct layout exists for either
(no `NEURON_ISA_TPB_WEIGHT_MASK_STRUCT` / `..._SHIFT_STRUCT` in DWARF, nothing
in `tools/neff-isa-fields.json`).

## 2. Probe methodology

Base = the validated 32x128x128 matmul container (`/tmp/opencode/op345/base`):
x = 32x128 identity, w = 128x128, y = first 32 rows of w. PE0.bin holds 8
64-byte LW/MM slots (A-phase LW/MM x2, B-phase LW/MM x2 after the prologue).

Probe builder: `/tmp/opencode/op345/build_probes.py`. Each variant patches the
opcode byte (offset 0 of a 64B slot), re-emits with `neff_emit.py`, runs on trn1
via `neff_io2` with a 30s timeout.

| variant | patch | intent |
|---|---|---|
| `base` | none | control (runs, y exact) |
| `a3_*` / `b3_*` | opcode 3 into each of the 8 slots | op3 (PE_REG_WRITE) mapping control |
| `blw4_z` | B_LW0 opcode → 4, src addr (bytes 16-19) zeroed | rule out bad-address hang |
| `blw5_z` | B_LW0 opcode → 5, src addr zeroed | same for op5 |
| `blw4_m` | B_LW0 opcode → 4, mask imm 0x0F @44 | plausible mask field |
| `blw5_s` | B_LW0 opcode → 5, shift imm 4 @44 | plausible shift field |

## 3. Results

| variant | outcome |
|---|---|
| `base` | PASS — y = expected, exact |
| `blw4_z`, `blw4_m` | **HANG** — nrt_execute never returns (30s timeout), no output, no error status |
| `blw5_z`, `blw5_s` | **HANG** — same |

Field variants (zeroed src, mask/shift immediates) change nothing: the hang is
independent of payload. Signature contrast with earlier dead-opcode probes:
op123/op104 returned an explicit `execute failed: 1004`
(NRT_EXEC_COMPLETED_WITH_ERR) — the EU processed the instruction and flagged
it. op4/op5 never complete at all: the stream stalls, the completion semaphore
never fires, and everything downstream waits forever. That is a *decode*
failure signature, not an *execution* failure.

## 4. Investigation

### 4.1 No struct definitions in DWARF

`grep WEIGHT_MASK\|WEIGHT_SHIFT` over the libnrt and neuron-dbg DWARF dumps:
enum entries only, no `structure_type` for either. No byte layout exists to
encode — consistent with "defined in the shared enum, never built out for this
arch".

### 4.2 No oracle uses them

Compiler-emitted opcode set across all oracle corpora
(`/tmp/opencode/oracle_ops.json`):
`[1, 2, 33, 35, 65, 66, 67, 72, 73, 160, 164, 177, 193, 204, 212]`.
No 4, no 5. The neuronx-cc compiler has never emitted either opcode on any
shape tested.

### 4.3 Validators exist (red herring)

libnrt carries `dbg_is_valid_weight_mask` (@0x2d1a30) and
`dbg_is_valid_weight_shift` (@0x2d5a80) — the runtime *can validate* an
instruction of either type. Validation support ≠ hardware implementation:
the enum and validators are shared across all Neuron architectures, while the
decode hardware is per-arch.

### 4.4 trn1 = sunda, hwdecode stubbed

The container kelf metadata targets `"sunda"` (trn1's arch). libnrt's
per-arch hardware-decode init — `aws_hal_stpb_sunda_pe_hw_decode_table_init`
(disassembled via `/tmp/opencode/dw18.sh`) — is **entirely stubbed**: sunda
gets no per-arch decode table population.

### 4.5 Global decode CAM analysis

The decode CAM dumped from the runtime (`/tmp/opencode/{pe,dve,act,pool}_cam.bin`,
1024B = 64 entries x 16B `{opcode u32, 0xff, count=1, 0}`; identical across
all four engine dumps — one shared global table). 46 opcodes present:

```
1, 2, 3, 6, 7, 33, 34, 35, 36, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75,
76, 78, 81, 82, 83, 84, 94, 103, 104, 160, 161, 162, 163, 164, 165, 166,
167, 168, 169, 170, 171, 177, 178, 184, 187, 189
```

PE-family opcodes in the CAM: **1 (LDWEIGHTS), 2 (MATMUL), 3 (PE_REG_WRITE),
6 (LDTAGS), 7 (MATMUL_SPARSE)**.

**4 and 5 are absent.** The PE decoder matches an instruction's opcode against
this CAM; with no entry for 4/5 there is no match, the instruction is never
dispatched, and the stream stalls — exactly the observed hang.

## 5. Verdict

**op4/op5 (WEIGHT_MASK / WEIGHT_SHIFT) are NOT implemented in trn1 hardware.**

The enum entries and runtime validators are architecture-generic (shared
across the Neuron family); trn1's sunda decode path has no CAM entries for
them, and the per-arch hwdecode init is stubbed. They are dead opcodes on
trn1 — present in the ISA definition, absent from the machine.

## 6. Implications for int4/fp4 support

The "PE-native unpack" door is closed on trn1. WEIGHT_MASK/WEIGHT_SHIFT were
the only candidate hardware primitives for on-PE nibble unpack/mask of packed
int4/fp4 weights; they do not exist here. Consequences (cross-ref
`docs/neuron-quant-feasibility.md`):

- **DVE BITVEC decode**: measured NO-GO — 57-171 G elem-ops/s vs the ~440 G
  values/s needed to keep up with the 220 GB/s weight-stream plateau.
- **ACT LUT decode**: ~121 G/s marginal — also short of the plateau.
- **PE-native packed dtype** (fp8 `in_dtype=14`): the only GO door; gated on
  the 16-bit LW/desc staging geometry decode. fp8 is already native in the
  real layer (native fp8xfp8 matmuls, AGENTS.md 43).

Practical read: on trn1, sub-8-bit weight formats cannot be streamed at full
bandwidth. int4/fp4 would require software decode that runs at roughly half
the needed rate; the viable low-byte formats are **fp8** (native PE dtype,
proven in-layer) and **bf16** (2x byte reduction, proven bit-exact). Any
int4/fp4 work on trn1 must either accept reduced decode throughput (batch
amortization) or target a different arch whose decode CAM carries op4/op5.

## 7. Artifacts

- Probe containers: `/tmp/opencode/op345/probes/{base,blw4_z,blw4_m,blw5_z,blw5_s,a3_*,b3_*}/`
- Builder: `/tmp/opencode/op345/build_probes.py`; analyzer: `/tmp/opencode/op345/analyze.py`
- CAM/table dumps: `/tmp/opencode/{pe,dve,act,pool}_{cam,table}.bin`
- Investigation scripts: `/tmp/opencode/dw11-dw26.sh`, `wm1-wm17.sh` (DWARF,
  validator disasm, sunda hwdecode init, CAM extraction)
- Enum source: `tools/opcode-enum.json`, `docs/opcode-enum.md`
# DVE BITVEC numerics — shift / bitwise semantics

Companion to `tools/bv_numerics_probe.py`. Scope: the DVE TS-BITVEC op family
(op83 `TENSOR_SCALAR_BITVEC` + op8 scalar carrier, op81 `TENSOR_TENSOR_BITVEC`),
as used by the NVFP4 / QTIP decode path. Everything below is either
**device-validated** (trn1, compiler-oracle or our own synth, bit-exact) or
flagged **open** with the exact probe that settles it. No device run was
possible offline; the probe emits the containers, the box runs them.

Op codes / field layouts source of truth: `tools/bv_synth.py` (decoded from
compiler oracles, bit-exact on device 2026-11-10) and
`docs/neuron-quant-feasibility.md` §"Measured results".

---

## Q1 — SHR signedness: arithmetic (ashr) vs logical (lshr)

**Model shipped: ashr (arithmetic, sign-filling) is the primary; lshr is the
alternative the probe discriminates.**

Evidence for **ashr**:
- The compiler oracle `a >> 4` (op83 SHR) is bit-exact on trn1 against
  `jnp.right_shift` (`docs/neuron-quant-feasibility.md:149-153`). JAX/numpy
  `right_shift` on a signed int32 is an **arithmetic** shift (sign bit fills).
- Our own single-op shr container is the fully-validated 1-input base
  (`docs/neuron-quant-feasibility.md:235-241`); its numpy mirror is ashr.

Evidence for **lshr** (why it stays open):
- The task hint "cast to uint32 before `>>`" reads as a logical shift. That is
  ambiguous — it can equally mean "cast so the shift is well-defined", not
  "zero-fill". Offline it cannot be resolved.

**Discriminator** (`bv_numerics_probe.py --mode shr`): one SHR op over an input
that contains negatives. ashr and lshr diverge on every negative element:

| x (int32)   | shift | ashr        | lshr        |
|-------------|-------|-------------|-------------|
| `-1`        | 1     | `-1`        | `0x7FFFFFFF`|
| `-5`        | 1     | `-3`        | `0x7FFFFFFD` |
| `5`         | 1     | `2`         | `2`         |

`--compare` diffs the device `out0` against both references; whichever matches
is the hardware semantics. `make_inputs` seeds `[-1,-5,0,1,±2^31,5,-16]` plus
random int32 so the divergence is unmissable.

**SHL wraps mod 2^32.** The compiler oracle `a << 4` is bit-exact against JAX
(`docs/neuron-quant-feasibility.md:149-153`), and JAX int32 `<<` wraps. The
probe models `(u32 << s) -> i32` (`_shl_wrap`); selftest pins `shl(-1,1) == -2`
and `shl(2^30,1) == -2^31`.

---

## Q2 — op81 TT-BITVEC and/or/xor (documentation-only)

ALU codes live in the src0 pattern field, u16 @14 of the 64 B op81 instr
(`tools/bv_synth.py:59`, `docs/neuron-quant-feasibility.md:155-158`):

| op  | ALU u16  |
|-----|----------|
| AND | `0x800A` |
| OR  | `0x800B` |
| XOR | `0x800C` |
| MUL | `0x8006` |

**`0x8006` (MUL) belongs to the arith twin op65, NOT op81** — same pattern
field, different opcode (`tools/bv_synth.py:10-11`,
`docs/neuron-quant-feasibility.md:157-158`). Putting `mul` in an op81 stream is
a category error.

Why the probe does not device-test op81: op81 is **tensor-tensor** — src1 is a
second tensor staged into B-registers by pool desc1 (sem 9), a producer/consumer
shape (`tools/bv_synth.py:14-16`). The 1-input container has no second staged
operand, so op81 and/or/xor stay documentation-only here. They are already
device-proven bit-exact as compiler oracles
(`docs/neuron-quant-feasibility.md:149-153, 240-241`).

---

## Q3 — the chain race (real cause of the device-vs-numpy mismatch)

**The mismatch is a hardware write→read race, not a shift-semantics bug.**

Observed (device-proven): a chain `[shr x->Y][shl Y->Y]` over a **shared** dst
buffer Y yields `y = 2x` at every P — the shl reads Y *before* the shr's write
is visible, so it shifts the pre-shr value (`docs/neuron-quant-feasibility.md:265-268`,
`tools/bv_synth.py:162-166` VALIDATED note, AGENTS.md memory 35). Timing is
unaffected (the dst chain is data-flow independent); only numerics break.

**Correct model (ping-pong).** With separate dst buffers the chain composes:
per round `y = (y >> s) << s = y & ~((1<<s)-1)`, which is **idempotent**, so R
rounds collapse to one application. For `s = 1` the closed form is
`y = x & 0xFFFFFFFE`. Selftest pins `chain == x & ~1` and round-invariance.

Probe output:
- `--mode chain` (default) emits the **shared-dst race form** (shr and shl both
  write y) to reproduce the `2x` result — the Q3 evidence.
- `--mode chain --pingpong` emits `shr x->tmp, shl tmp->y` (final still at y),
  the fix candidate.
- `reference("chain")` returns the **sequential** (correct) result, so
  `--compare` shows the race form diverging from it.

**Emitter bug to avoid.** `bv_synth.chain_streams` patches the final update at
`len(dve) - 128 + 6` (`tools/bv_synth.py:158`), which is wrong for a 4-slot /
128 B prologue — it lands on the second-to-last op. The correct offset is
`len(dve) - 64 + 6` (the head of the final 64 B instr). `bv_pscale` already does
it right, building ops inline (`tools/bv_pscale.py:102`). The probe builds ops
inline and patches `len - 64 + 6` (selftest asserts the last op carries
`UPD_LAST`).

---

## Q4 — int32 geometry and the P field

- **Element = int32 = 4 B.** Pool copies move `4n` bytes; the DGE/shape side
  carries the tensor size (`docs/neuron-quant-feasibility.md:269-274`).
- **P = n / 128** is the DVE internal 128-lane pass count. It does **not**
  change the per-element result: P = 8 still processes all 4096 elements, and
  rate *falls* with P at fixed n (per-op ≈ 54 ns + 0.61 ns·P) — P is per-channel
  overhead, not a parallelism or coverage knob
  (`docs/neuron-quant-feasibility.md:257-264`, AGENTS.md memory 35).

Field map the probe encodes (from fresh shr oracles n=2048/4096/8192,
`tools/bv_pscale.py:50-55, 64-68`, `docs/neuron-quant-feasibility.md:269-273`):

| stream        | field                         | value |
|---------------|-------------------------------|-------|
| DVE op83 head | rel16                         | `-4P` |
| DVE op83 head | rel26                         | `P`   |
| op8 carrier   | rel26                         | `P`   |
| Pool desc0    | rel{24,36,60} / rel40         | `4P` / `-4P` |
| Pool desc1    | rel{36,48,60}                 | `4P`  |

Note `bv_synth.ts_bitvec` hardcodes head rel16 = `0xFFF0`; that is a P=4-era
placeholder. The shr-oracle law is `-4P`, which is what `bv_pscale` patches in
and what the probe emits (`ts_op`, selftest asserts `rel16 == -4P`).

---

## Container shape + what is / isn't validated

The probe emits the **1-input / 1-output shr-oracle shape** — the only bitvec
container validated end-to-end (`docs/neuron-quant-feasibility.md:227-238`):

- x staged HBM→SB by pool desc0 (sem 8, +16); y drained SB→HBM by pool desc1
  (sem 12, +16, waits the DVE-completion sem 6).
- DVE = `[op177][op204]` prologue + op83 chain; last op carries `UPD_LAST`
  `(19, 6)` — upd=0 on the final op hangs the y-out drain (status 5).
- ACT = prologue-only passthrough, `activation_function_sets = []` — exactly the
  `dequant128` oracle shape, which loads + runs.
- SB addresses (shr-oracle convention): x @ `0`, y @ `4n`, tmp @ `8n`.

**Open / at-risk, in priority order:**
1. **Pool geometry.** The probe copies the silu flat-1D op212 desc
   (`silu_synth.dma`, device-proven for HBM↔SB), *not* the shr oracle's
   per-channel 4P desc layout — the shr-oracle bytes are no longer on disk
   (`/tmp/opencode/bvw_shr` gone). If the device misreads elements, the pool
   desc geometry is the first thing to re-derive (needs a fresh shr oracle).
2. **ashr vs lshr** — needs the device run (Q1).
3. **Ping-pong chaining semaphores.** `--pingpong` uses separate buffers but
   every op still waits only on the x-DMA sem; a fully race-free long chain
   needs per-op completion semaphores (qPoolDynamic has 16, enough for small R).

---

## Device run

```bash
# emit + input (local)
python3 tools/bv_numerics_probe.py --mode shr --n 4096 --outdir /tmp/opencode/bvprobe
# device (box; neuronctl mailbox)
neuronctl run /tmp/opencode/bvprobe/bv_shr_4096/bv_shr_4096.neff \
    /tmp/opencode/bvprobe/bv_shr_4096/IN0.bin --iters 1 --out <outdir>
# diff
python3 tools/bv_numerics_probe.py --mode shr --n 4096 --compare <outdir>
```

`--compare` exits 0 iff the device output matches at least one reference model.
Selftest (`--selftest`) is numpy-only and pins every reference + stream field
above; it passes offline.

---

## Q1 update — dedicated signedness probe built (2026-12-16, offline)

`tools/bv_shift_probe.py` (new; `bv_addr_probe.py` untouched) isolates the
ashr-vs-lshr question on the device-proven container geometry (op83 SHR,
src == dst == `0x14820`, 1-input/1-output shr-oracle shape). Difference from
`bv_addr_probe.py`: inputs are **all negative f32** (fixed `-1.0, -2.5, -1e-3,
-448.0, -0.15` + random negatives, sign bit set on every element), and the
reference computes **both** models — `y_ashr = int32 >> 4` and
`y_lshr = uint32 >> 4` — asserting they differ on every element. `--compare`
reports mismatch counts vs each and a verdict (ASHR / LSHR / NEITHER).

Worked example (selftest-pinned): `-1.0 = 0xBF800000 >> 4` → ashr
`0xFBF80000`, lshr `0x0BF80000`.

**Prediction: ASHR** (compiler oracle `a >> 4` bit-exact vs `jnp.right_shift`
on signed int32; DVE in_dtype = INT32). Device run pending:

```bash
python3 tools/bv_shift_probe.py /tmp/opencode/bv_shift   # emit probe.neff + IN0.bin
neuronctl run probe.neff IN0.bin --out dev              # on box
python3 tools/bv_shift_probe.py --compare dev/out0
```
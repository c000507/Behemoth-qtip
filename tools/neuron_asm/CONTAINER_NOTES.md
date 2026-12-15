# CONTAINER_NOTES: C++ NEFF container assembly (stage 1, final piece)

## Deliverables

| file | role |
|------|------|
| `mm_universal.hpp` | matmul universal streams (DVE/SP hex), QUEUE_SETS, `identity_desc`, `identity_npy` |
| `container.hpp` | namespace `ncont`: json/def/neff/info helpers + `build_elementwise` / `build_matmul` / `build_rms` / `build_dequant` |
| `emit_neff.cpp` | CLI: `emit_neff <family> [params...] --out FILE --tables DIR [--name NAME]` |
| `verify_container.py` | rebuild-if-stale + C++ vs Python emit + unpack + member compare |

Build: `g++ -std=c++20 -I. emit_neff.cpp -o emit_neff` (g++ 13.3, no deps).
`container.hpp` is I/O-free like `neff_writer.hpp`: frozen tables arrive as
bytes (`TableSet`); the CLI does the file reading.

## Verification

`python3 verify_container.py` -> 8/8 PASS (exit 0):

- elementwise n=256 scale=1.0, n=100 scale=2.5 (both template paths: A n>128, B n<=128)
- matmul 128x128x128 (in-bucket), 64x384x128 (out-of-bucket synth)
- rms 128x128 eps=1e-6, 256x128 eps=1e-3
- dequant 128x128, 128x256

Compare per case: header name field @0xDC, member set equality, per-member
bytes (.json = semantic deep-equal, .bin/.npy = byte-exact).

## Expected non-identities (by design)

1. **gzip payload**: C++ packs stored-block gzip (BTYPE=00), Python uses zlib
   deflate -> .neff files differ in size. Runtime accepts both (neff_writer
   stored-gzip verified on device). Compare unpacked members, not .neff bytes.
2. **JSON whitespace**: Python `json.dumps` (default separators, `indent=1`
   for def.json) vs C++ compact. Acceptance = semantic equality. Key ORDER
   is still reproduced exactly (def.json is key-order sensitive: nrt loader
   rejects reordered vars -> load fail 2).

## Ground-truth mapping

- `def.json`: 32-key skeleton, exact Python insertion order, all 4 families
  (`def_json()` in container.hpp). Per-family deltas: `dma_queue`, debug
  lists, `var`.
- `dma_queue`: elementwise/rms/dequant = qPoolDynamic only; matmul =
  qPoolDynamic + qSPSpillReload0 (owner sp, type data, sems 24..39).
- Debug lists: elementwise = asm+backend for all engines + dma backend;
  matmul = all empty; rms = asm lists + dma backend; dequant = rms + sp_asm.
- `var` blocks: elementwise DGETable0 [1,2,3] id4; matmul SB/input0/input1/
  output0/identity_0_sg0000/DGETable0 [1,2,3] id5; rms DGETable0 [1,2] id3;
  dequant DGETable0 [2,1,3] id4, input0 size M*K (uint8).
- Tables: ew/rms = elementwise/ subdir (act_info + exp_and_others family) +
  top-level default DVE tables; matmul = all 7 top-level; dequant =
  elementwise/act_info.json + default tables ONLY.
- Activation sets: `["exp_and_others"]` except dequant = `[]` (shipping the
  set breaks load).
- matmul DVE0.json has NO `dve_tables` key; others have it.
- matmul SP0.json carries the identity dma desc (`identity_desc`).
- rms PE0/SP0 = 128B prologue (`rms_synth.PROLOGUE` == `new_::prologue()`,
  byte-compared).
- neff.json: nodes/arg_nodes/heads/attrs/node_row_ptr/metadata order;
  attrs = `["list_shape", [...]]` style; metadata = signatures.default.
  {inputs, outputs:{}}.
- kelf-0.json: graphs[{definition:"sg00/def.json", name:"sg00"}], version
  "0.5", target "sunda", revision "".
- info.json: tool_version "behemoth-reverse-0.1", kelp_version "Dynamic",
  name "<name>.neff", num_tpb 1, num_tpb_requested 1, num_tpb_per_node
  [1]+[0]*63.
- metrics.json: literal `[]`.
- Tar member order: sorted by name (python tars sorted(rglob)); `finalize()`
  sorts before handing to `NeffBuild`.
- Header: 1024B, digest A = md5(gz) u32-word-swapped @0xAC, name @0xDC
  (neff_writer.hpp).

## Guards (mirror Python emit)

- elementwise: `n<=0 || (n+127)//128 > 4095` -> throw.
- matmul: unsupported shapes throw from `nmm::synth_pe` (e.g. 32_640_256
  multi-round w staging).
- rms: `nrms::validated(M,K)`. NOTE: the existing rms.hpp header accepts
  M in {128..512 step 128} at K=128, while Python VALIDATED =
  {(128,128),(256,128)} only. Container wraps whatever the stream port
  accepts; verification cases stay in the intersection.
- dequant: `M!=128 || K<64 || K>256 || K%64` -> throw.

## Adding a family

1. Stream port header (byte-exact vs Python synth, port-gate it).
2. `build_<family>()` in container.hpp: streams -> `Members`, tables via
   `TableSet`, json via shared helpers, `finalize()`.
3. CLI dispatch entry in emit_neff.cpp + table spec fn.
4. Verify case in verify_container.py.

## Gotchas hit during the port

- npy header pad: numpy aligns `10 + header_len` to 64, not header_len
  alone. eye(128) f32: header_len = 118 (dict 69 + 48 spaces + newline),
  total 65664B. First pass aligned header_len to 128 -> 10B diff.
- def.json key order is load-critical; every dict built in Python insertion
  order via the ordered `Json` type.
- `identity_desc` wring predicate differs from `nmm::wring` (third clause
  `K != 128`); rows 512 vs 4M vs 256 rules per mm_synth.py 583-646.
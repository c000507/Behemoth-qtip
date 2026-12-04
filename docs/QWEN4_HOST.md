# Qwen4-35B-A3B host side (chat format, loader spec, TP sharding, expert packing, n-gram table)

Code: `runtime/tools/qwen4_chat.py`, `runtime/qwen4/` (standalone CMake: `cmake -S runtime/qwen4 -B build`; or `add_subdirectory(qwen4)`),
tests in `runtime/tests/qwen4_*` and `runtime/qwen4/tests`. Math: `docs/QWEN4_MODEL_MATH.md` (stage 0).

## 1. Chat format and tool calls (`qwen4_chat.py`, server flag `--chat-format auto|hf|qwen4`)
* Prompt: the checkpoint's own `encoding_qwen4.py` (loaded from the model dir) renders messages + tools to segments; the tokenizer
  (`tokenization_qwen4`, tiktoken, `trust_remote_code`) tokenizes each segment with its own `allow_special` flag, so user/tool data can
  never produce control ids. `load_tokenizer` registers an empty `xgrammar` stub when xgrammar is not installed (transformers' static
  import check wants it for an SGLang-only hook).
* Generation prompt: `<|im_start|>assistant\n<think>` (adaptive thinking; the model may close the block at once), with reasoning off
  `...<think></think>`. Default effort high adds the system line "Reasoning effort is set to high." (as the reference does). Request
  controls: `chat_template_kwargs`/top level `enable_thinking`, `reasoning_effort` (OpenAI none/minimal/low/medium/high/xhigh mapped to
  off/low/low/high/high/xhigh), `preserve_thinking`. Conflicting settings raise (HTTP 400) exactly like the encoder.
* tool_choice: `none` renders no tools, `required`/named add a system nudge; with thinking off the answer is prefilled with
  `<tool_call>` + `\n<function=NAME>\n` (real control id + data tokens), with thinking on it is best effort (as the Qwen3 path).
* Output: `Qwen4Parser` is a token state machine (control ids `<think> </think> <tool_call> </tool_call> <|im_end|>` are single tokens, so
  there is no partial-tag holding): reasoning -> content -> tool calls. Streaming emits reasoning/content deltas with outer whitespace
  trimmed (the encoder strips both on history re-render) and one tool_call (id/name, then arguments) per completed block. Parameters are
  typed by the request's JSON schema (integer/number/boolean/array/object/null; string stays raw), else `json.loads`-or-raw like
  `parse_assistant_response_ids`. An unterminated call is parsed on a clean stop and dropped on a length cut.
* Tests: `runtime/tests/qwen4_chat_test.py MODEL_DIR` (needs transformers+tiktoken; use the .229 venv): 400 random conversations per seed
  (system/developer, list content, reasoning/reasoning_content, dict and JSON-string arguments, shuffled tool results, all
  thinking/effort/preserve combinations, control strings inside data) -> ids identical to `Qwen4ChatEncoder.render_tokens`, every 8th also
  to `tokenizer.apply_chat_template`; 800 assistant bodies per seed -> parser equals `parse_assistant_response_ids` (reasoning, content,
  calls), stream deltas concatenate to the result, every truncation parses without error, arguments round-trip through encode->parse.
  `runtime/tests/qwen4_server_fake_test.py MODEL_DIR` runs the real server against a fake worker (stream and non-stream).

## 2. Loader spec (`qwen4_spec.hpp`)
* `Config::load` (text_config nested or flat; `ple_layer_ids` are 1-based -> layer index id-1 = layer 1; `seed` defaults to 1234, absent from
  config.json), `Checkpoint::open` (index + every shard header, mmap on demand), `expected_tensors(cfg)` = 64,028 tensors, `check_checkpoint`.
* Dtypes: ONLY routed experts (`mlp.experts.E.{gate,up,down}_proj.weight` F8_E4M3 + `weight_scale_inv` F32 128x128 blocks, multiply) and the
  n-gram shards (128 x [1250028,128] F8_E4M3 + one global BF16 `weight_scale` 0.005127, multiply) are FP8. Everything else is BF16, the hash
  constants (`layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets`) are I64. 333 `model.visual.*` tensors are ignored.
* `qwen4_loader_check MODEL_DIR [--headers-json F]` (real model, .229): 33 shards, 64,361 tensors, expected 64,028, all verified (name, dtype,
  shape, byte size), 0 problems, 0 unclaimed, hash constants in the checkpoint == the formulas (`NgramHash::derive`), TP2 slices tile every
  tensor and every FP8 slice is 128-block aligned. Byte plan: total 59.26 GB = experts 33.03 + n-gram 20.48 (host) + 5.75 bf16.
* Memory plan TP2 (GPU bytes per rank, GB): experts 16.51, DeltaNet 1.01, global 1.53 (embed 1.02 replicated + lm_head 0.51), hyper-connection
  0.71, QSA 0.30, shared expert 0.13, router 0.04, PLE 0.04, indexer 0.03, MTP glue 0.02: **20.32 GB/rank**, leaving ~11 GB of 32 for KV
  (1 KB/token/layer fp8 x 10 layers / 2 ranks = 5 KB/token/rank), DeltaNet snapshots, activations, graphs.

## 3. TP2 sharding rules (`tp_kind` / `tp_slices`; `tp_slices` is the executable form, covered by the loader check)
| tensor | rule | note |
|---|---|---|
| expert gate/up `[512,2048]` (+scale `[4,16]`) | rows split 256/256 (scale rows 2/2) | 128-aligned; each rank processes ALL routed tokens with half the intermediate -> balanced weight reads, one all-reduce of `[T,2048]` for routed+shared together |
| expert down `[2048,512]` (+scale `[16,4]`) | cols split 256/256 (scale cols 2/2) | partial sums |
| shared_expert gate/up / down | rows / cols | `shared_expert_gate [1,2048]` replicated (sigmoid applied per rank before the sum) |
| `mlp.gate [256,2048]` | replicate | both ranks run the identical router + top-k (deterministic) |
| DeltaNet `in_proj_qkv [8192,2048]`, `conv1d [8192,1,4]` | rows = [q 2048 \| k 2048 \| v 4096], each segment split by head (8 QK / 16 V heads per rank; K head h serves V heads 2h,2h+1 so the split is consistent) | three row ranges per rank (repack at load) |
| `in_proj_z [4096,2048]`, `in_proj_a/b [32,2048]`, `A_log`, `dt_bias [32]` | rows (16 V heads per rank) | |
| DeltaNet `out_proj [2048,4096]` | cols (partial sums, all-reduce) | `norm [128]` replicated |
| QSA `q_proj [8192,2048]` | rows: 8 heads/rank (per-head (q,gate) interleave stays contiguous) | |
| QSA `k_proj/v_proj [512,2048]` | rows: 1 KV head/rank (GQA group 8 matches q heads 8r..8r+7) | `o_proj [2048,4096]` cols; `q_norm/k_norm` replicated |
| indexer (`index_qk_proj [640,2048]`, norms) | replicate | scores sum over 4 heads; splitting heads needs a `[T,groups]` reduction; identical selection on both ranks; compressed-key cache replicated (64 B/token/layer) |
| hyper-connection (`hc_norm`, `down [256,8192]`, `up [8192,256]`, `inject [4,8192]`, x2/layer + mixer) | replicate | 17 MB/layer read per token on both ranks (~0.7 GB, ~1 ms of decode bandwidth): any split needs extra tiny all-reduces whose latency exceeds the saving |
| PLE (`key_proj [8192,2048]`, `value_proj`, norms, conv1d) | replicate | one layer, 42 MB |
| `embed_tokens` | replicate (1 GB; host/GPU gather) | `lm_head [248320,2048]` vocab rows 124160/124160 (logit merge as 27B) |
| MTP glue, MTP layer | replicate / same rules as QSA + MoE | |
| n-gram table | host | |

## 4. Proposed expert packing (`qwen4_pack.hpp`, verified by `qwen4_pack_check` on real layers 0 and 20, both ranks, 0.8 G values, 0 mismatches)
Per layer and rank, one contiguous allocation (F = 256, H = 2048, E = 256, 256 B aligned bases):
`w13 fp8 [E][2F][H]` (gate rows then up rows of the rank = the existing `q_w8a8_gateup` `[gate | up]` operand, m = 512, n = 2048),
`s13 f32 [E][4][16]`, `w2 fp8 [E][H][F]` (m = 2048, n = 256: only 2 K-blocks!), `s2 f32 [E][16][2]`. Expert stride w13 1 MiB, w2 512 KiB, so the
grouped GEMM takes (base, stride, per-expert row offsets) and needs no pointer arrays. 384 MiB + 0.1 MiB scales per layer per rank, 41 layers
(40 + MTP) = 15.8 GiB/rank. Scales keep the checkpoint's `[row-block][col-block]` order = the existing `ws` operand. Pack time per layer per rank
0.2 s (page-cache hot, 16 threads) -> load can pack straight into a pinned staging buffer per layer and overlap H2D.
Why TP over expert parallel: no P2P here, EP needs an all-to-all through host per layer; TP keeps weight reads balanced at any batch size
(EP at B=1 reads ~4 experts on each GPU only on average) and merges routed + shared into the single per-layer all-reduce.

## 5. N-gram / PLE host table (`qwen4_ngram.hpp`)
* `NgramHash` (exact math of section 6 of the model doc): splitmix64 multipliers `2*(sm(seed+10007*ple_idx+gamma*(j+1)) mod half)+1`, head
  vocab sizes = consecutive primes from 10,000,000, offsets = prefix sums; `derive()` equals the checkpoint constants (checked on real).
* `PleSeqState`: the last ng-1 = 2 token ids (eos-initialised). The reference's "eos cuts the context" rule reduces to: ctx_s = eos if any
  of the s most recent ids is eos, else the s-th most recent id; no other history is needed. Snapshot/restore = value copy (+ optional
  opaque `conv` bytes for the GPU-computed 9-row PLE conv ring, 8192 x 9 bf16 = 147 KB, which the model owner snapshots with the DeltaNet
  state); `from_tokens(history, len)` rebuilds the state of any prefix (prefix-cache resume); MTP verify: `hash_rows` for k drafts without
  committing, then `advance` by the accepted count (tested).
* `NgramTable`: `HugeCopy` = one anonymous MADV_HUGEPAGE region (rows contiguous, no shard division, optional mbind/interleave, mlock),
  parallel memcpy load; `Mmap` = read-only shard mappings (page cache, zero load time). Not pinned: the gather goes through a staging buffer.
* `NgramStager`: ring of pinned slots + a worker thread; `submit` (returns at once) -> hash + gather + `Copier::h2d_async` on the caller's
  stream + event; `wait_enqueued` before launching the consuming kernel on that stream. `HostCopier` (tests), `HipCopier` (qwen4_hip_copier.hpp).
* Bit-exactness: `qwen4_ngram_ref_check.py` compares row ids and fp32 dequantised embeddings against `qwen4_ref.py` (`ngram_ids` +
  `NgramTable.rows`) on the tiny checkpoint and the real one (layer 1, 1500 random tokens x eos rates 0/2/30 % x huge/mmap x one-shot / random chunking):
  all identical bit for bit. `qwen4_host_tests` (no checkpoint): hash vs a direct transcription of the reference, chunking, snapshot/restore,
  from_tokens, peek/commit, stager, threaded gather, e4m3 dequant.
* Throughput (.229, real table, 20.5 GB, `qwen4_ngram_tool bench`, live server running): load 0.5 s page-cache hot (HugeCopy, 16 threads);
  hash 19.7 M tok/s/thread; gather of a 2048-token prefill chunk (4 MB): 1 thread 0.65 ms = 3.1 M tok/s, 8 threads 0.14 ms = 14.5 M tok/s
  (30 GB/s), 16 threads 14.8 M tok/s; decode 0.3 us/token single thread (B=64: 20 us); mmap backing 1.9-2.4 M tok/s/thread; interleaved NUMA same.
  Stager + HostCopier 2.7 M tok/s per 2048 chunk; stager + real HIP H2D (GPU shared with the live server) 1.17 M tok/s, 2.4 GB/s sustained,
  decode submit->enqueued 16-24 us (B 1-8). The model needs ~2-3 k tok/s of prefill, so the table is not a bottleneck.

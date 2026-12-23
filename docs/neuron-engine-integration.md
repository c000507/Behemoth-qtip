# The direct-NEFF path as a backend of the serving engine

**Update 2026-12-23, branch `neff-engine3` (off `neff-engine2`): chunked prefill interleaved with decode (sections 1, 3.4, 3.6). The text of sections 1-3.3 and 5 below describes
the state of `neff-engine2` where it is not marked as changed; section 3.4 is rewritten with before / after numbers.**

Branch `neff-engine2` (off `neff-engine`, which is off `neff-devloop`; session 2026-12-22). `neff-engine2` = `neff-engine` + `neff-oddb` (row-group
decode attention, odd batch sizes) + `neff-head` (candidate device head, host rescoring) merged, see section 4. The direct path of `docs/neuron-loop.md` (own NEFFs: 128-row prefill blocks, fp8 KV, device KV
append, device head, B decode rows at fixed S = 2048) is plugged into the existing engine (`neuron_engine.cpp`: scheduler, sampling,
constraints, stop strings, tool calls, HTTP server) as a `neuron::Backend`. Devstral 24B fp8, trn1.2xlarge, TP = 2.

## 1. Design (Stage A)

```
neuron_server (runtime/src/server.cpp, unchanged)            HTTP, chat template, tokenizer, stop strings, streaming
  -> behemoth::Engine  (neuron/cpp/neuron_engine.cpp)        scheduler, sampling, constraints, cancel, metrics
     -> neuron::NeuronModel -> DirectBackend                 neuron/cpp/direct_model.cpp  (row <-> request map, prompt buffering)
        -> tools/direct_worker.py   (stdin/stdout JSON lines, logits through a /dev/shm file)
           -> tools/direct_session.py  DirectSession          prefill(row), head(rows), decode(feeds), free(row)
              -> neffchain daemon (tools/neurond/neffchain.cpp)   ONE weight copy, 16 prefill + 1 decode + 2 head NEFFs
```

Selected by `BEHEMOTH_NEURON_DIRECT_CMD` (the worker command line); without it `NeuronModel` is the unchanged Llama path.
Why a worker process and not C++: the plan (weights streaming from the prepared shards, rope tables, masks, `assemble`) is the Python
of `loop_box.py` / `loop_serve.py`; the C++ side is the part the engine needs (a `Backend`), the worker is `loop_serve.run_serve` cut into
request-level operations. Cost: one pipe round trip per step (measured below), no second copy of anything.

**Rows and requests.** B decode rows of S = 2048 slots. A request is identified by its FIRST KV page (the engine calls
`state_drop(first page)` when it retires, `drop_finished_state() = true`); a chunk at position 0 takes a free row. The page pool is sized
`B * S / 16` pages and the scheduler is told to run at most B requests (`Backend::max_sequences()` -> `SchedulerPolicy::max_running`, new),
so the pool never runs dry, no request is ever preempted, and a row is never orphaned. `max_context = S - 1`; the engine rejects
`prompt + max_tokens > 2047` at submit.

**Prefill (neff-engine3: chunked, interleaved with decode).** The engine chunks prompts (`--prefill-chunk`, default 256, rounded down to a multiple of 128 = the
device's block size; the token budget is raised to chunk + B so a chunk is not cut by the decode rows) and each step carries ONE prompt chunk plus all decode rows.
The backend forwards the chunk to the worker in the step that schedules it (`{"row","tokens","begin","final"}`; a remainder below one block is buffered and sent
with the next chunk). The worker runs the blocks `pb{begin/128} .. pb{end}` of the plan: every block is its own NEFF set at T0 = 128 * block that reads the earlier blocks' K / V
from the one-row prefill cache (docs/neuron-prefill.md lever 5a), so a chunk is "the next blocks of the same chain" and **no new NEFF, no new golden, no change of
the graphs** is needed (`tools/guards.py` unchanged). The final chunk also reads the last token's hidden state, copies the one-row cache device -> device into row b
(11 ms, once per prompt) and the hidden state goes through the device head for the first token. The prefill cache belongs to ONE prompt at a time:
`Backend::max_prefilling() = 1` (new `SchedulerPolicy::max_prefilling`): a started prompt keeps its turn until its last chunk, queued prompts wait (arrival order, or
`--prefill-order shortest`). A row is a decode row only after its final chunk (`decoding`), so a row mid-prefill is never in a decode feed; the all-rows decode graph
runs a dummy token on it at slot 0 of ITS OWN row, which the cache copy overwrites (whole row). A cancelled / retired request is `state_drop`ped -> the row is
freed at the next step (`free` first in the step), the worker abandons the prompt in flight (`begin = 0` of the next prompt also abandons it), the scheduler
releases the pages (cancel mid-prefill tested on the fake worker and on the device, section 3.6).

**Decode.** One worker call per engine step: `(row, token, position)` per decode request, positions checked against the row's `n_past`.
All B rows run every step (the NEFF is fixed-B); rows that are idle or not scheduled in this step run a dummy token at their own
`n_past`, which the next real step of that row overwrites before the key mask admits it. Per-row positions are data (rope tables, key
mask, append offsets: `loop_box.Rows.write_inputs`).

**Sampling.** The engine already has a device-token fast path (`want_argmax` + `device_token(row)`); `Backend` got both
(default off for other backends) and the direct backend turns it on by default: when every sampled row of a step is unconstrained greedy, the
worker returns tokens from the device head (argmax only: (max logit, index) per core). Any other step (temperature, top-k/p, penalties,
grammar / tool-call constraints) takes the **logits path**: a second head NEFF (`--logits`, plan mark `h2`) writes the f32 logits of
all B rows (`[B, 2 x 65536]`, 2 MB per core at B = 8), the worker copies the sampled rows into a shared `/dev/shm` file that the C++ side
maps, and the engine samples on the host exactly as for any backend. Cost: head 1 runs first (1.4 ms, plan marks are positions in one step
list), then head 2; + the logits readback and copy; measured below.

**Failure.** Any worker error, death or timeout kills the worker's process group and throws; the engine used to treat that as fatal. New
`Backend::recover()`: the engine fails the requests it holds (`error`, their device state is gone), the backend starts a clean worker (weights
are streamed again, ~2 min) and serving goes on; `/metrics` has `backend_restarts`. If the restart throws, the engine stops as before
(`/health` 503).

## 2. Gap list (interface and engine vs the direct path)

| # | gap | decision / state |
|---|---|---|
| 1 | `Backend::forward` returns logits only; the device head returns argmax | `forward(batch, want_argmax)` + `device_token()` on `Backend`; greedy steps use device tokens (done) |
| 2 | non-greedy sampling, penalties, constraints, tool calls need logits | logits path through a second head NEFF + shm readback; host sampling unchanged (done; cost in section 3) |
| 3 | fixed B rows, a row per request | `max_sequences()` -> `SchedulerPolicy::max_running`; row by first page; pool = B x S/16 pages (done) |
| 4 | request retire / cancel must free the row | `drop_finished_state()`; same path as GLM's KDA slots (done, tested incl. cancel) |
| 5 | prefill is blocks of 128 over the whole prompt in one chain | neff-engine2: chunks buffered, whole prompt at the final chunk. neff-engine3: chunks run as they are scheduled, one decode step between chunks (done, 3.4) |
| 6 | no multi-token verify (speculation, MTP), no `logprobs` | speculation off (`recurrent()` = true for a backend); the server has no logprobs |
| 7 | no prefix cache (the cache is a per-row slab, not pages) | engine cache off (`kv_page_bytes() = 0`); a hit would need a device copy from a saved row (open) |
| 8 | S = 2048 per NEFF set, B fixed per plan | context limit 2047; more contexts = more NEFF sets (open) |
| 9 | device error leaves the engine dead | `Backend::recover()` (done); a real DMA abort may leave the device dirty (AGENTS 49): the restart then fails and the engine stops as before |
| 10 | the engine's `retire` / failure paths touch `scheduler` state | `Scheduler::abort_inflight()` for the recovery path (done) |

## 3. Measured on the box (Stage B)

Everything below is MEASURED on the trn1.2xlarge (TP = 2, Devstral 24B fp8, S = 2048, K = 5, bf16 GEMM inputs, row-group attention from B = 4,
candidate head), through the real `neuron_server` (HTTP, chat template, SSE streaming), one box session 2026-12-22, load client
`neuron/tests/engine_http_bench.py` (`--calibrate`: every prompt is rescaled until the server counts 98.5-100 % of the target token count;
texts are the repo's own docs, greedy, 64 new tokens unless stated). Job: `tools/engine_job.py` + `tools/engine_phase.sh` (build of the server on
the box, server + worker under the device lock, battery, shutdown). Raw per-run lines: `docs/neuron-engine-data/`.
Two serve plans, one weight copy each: **B = 2** (a single stream is served as one live row + one idle row; B = 1 does not exist,
`docs/neuron-loop.md` section 20.11) and **B = 8** (the continuous-batching plan). One plan per server process; the choice is made at start.

### 3.1 Decode step (what one engine step costs)

| plan | live rows | engine step wall p50 / p90 / p99 | worker (device + head + read) | pipe round trip (ipc) | per-stream tok/s |
|---|---|---|---|---|---|
| B = 2 | 1 or 2 | 53.07 / 53.4 / 53.8 ms | 52.95 ms | 0.08 ms | 18.8 |
| B = 8 | 1 | 59.88 / 60.2 / 65.6 ms | 59.75 ms | 0.08 ms | 16.7 |
| B = 8 | 4 | 60.16 / 82.8 / 89.2 ms (p90 / p99 contain the sampled-request steps of the battery) | 60.0 ms | 0.09 ms | 16.6 |
| B = 8 | 8 | 60.23 / 60.75 / 65.0 ms | 60.0 ms | 0.11 ms | 16.6 |

The engine adds 0.1 ms (pipe) + 0.01 ms (sampling bookkeeping) to the worker's step; the worker's step is the loop's step of
`docs/neuron-loop.md` (B = 8: 59.2 ms device + head + host input + read). The fixed-B graph costs the same whether 1 or 8 rows are live: a lone
stream on the B = 8 plan is 6.8 ms slower per token than on the B = 2 plan (60.0 vs 53.1 ms), which is why the plan is chosen for the expected
concurrency. Greedy with the candidate head: 0 flips against the host f32 head on the same hidden state by construction (section 21 of
`docs/neuron-loop.md`); the rescoring cost sits inside these step times; measured separately in neff-engine3 (section 3.7).
Host-sampled steps (temperature, top-p, grammar / json_schema, tool calls): **83 ms** wall at 4 rows (forward 71 ms = the step + the second head
NEFF with f32 logits of all rows + readback, host sampling of 4 rows x 131,072 logits 11 ms) = 12 tok/s per stream instead of 16.6.

### 3.2 Single stream: latency per token and TTFT (B = 2 plan; the B = 8 plan in brackets)

Streaming greedy requests, one at a time (3 repeats each, different text slices; spread +-3 ms).

| prompt tokens | TTFT (ms) | worker prefill: host input / device blocks / cache copy / head (ms) | prefill speed (device blocks only) | tokens/s after the first (64 new) | request wall (64 tokens) |
|---|---|---|---|---|---|
| 222 | 174 (173) | 35 / 115 / 11.2 / 2.6 = 166 | 1.9k tok/s | 18.8 (16.7) | 3.52 s (3.95 s) |
| 696 | 483 (483) | 104 / 348 / 11.2 / 2.6 = 468 | 2.0k tok/s | 18.8 (16.7) | 3.84 s (4.26 s) |
| 1,308 | 883 (884) | 193 / 647 / 11.2 / 2.7 = 857 | 2.0k tok/s | 18.9 (16.7) | 4.22 s (4.66 s) |
| 1,935 | 1,285 (1,291) | 284 / 952 / 11.3 / 3.4 = 1,253 (B = 8 plan) | 2.0k tok/s | 18.9 (16.7) | 4.63 s (5.07 s) |

- ms per token: 53.1 (B = 2) / 60.0 (B = 8 plan). A 256-token completion: 13.5 s wall at 18.9 tok/s.
- Prefill = 128-row blocks chained on device (0.49 ms per prompt token), then the one-row prefill cache is copied device -> device into the
  request's decode row (**11.2-11.3 ms**, independent of the prompt length: a fixed-size S = 2048 row copy) and the last token's hidden state goes through the
  head (2.6 ms at B = 2, 3.4 ms at B = 8, includes the candidate readback). TTFT = worker prefill + 7-38 ms (tokenisation, template, scheduling, SSE).
- **The host input is 21-23 % of the prefill** (0.147 ms per prompt token: embedding gather + writing every block's input to both cores). It is the
  obvious next lever (overlap it with the previous block's device time) and is not done.
- Reference point (earlier session, older kernel stack, engine's legacy Llama path on the same box, prompts of 1,331 / 1,782 tokens): TTFT 764 / 894 ms, 18.9-19.4 tok/s
  single stream. The direct path's single-stream token rate is equal (18.8 on the B = 2 plan), its prefill is about 15 % slower per token at those
  lengths (the host input); its batch decode is the reason for the direct path (3.3).

### 3.3 Concurrent streams (continuous batching, B = 8 plan)

Aggregate generated tokens per second over the wall time of the whole round (all streams started together, each request is a different text).

| workload | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| **decode-bound**: 224-token prompts, 256 new tokens | 16.8 (B = 2 plan: 18.9) | 32.6 (B = 2 plan: 36.7) | 53.1 / 62.8 (two rounds) | **117.4** (118.6 / 116.1) |
| per-stream tok/s in that workload | 16.8 | 16.3 | 16.5 | 16.2 |
| prompts of 224 / 704 / 1,312 / 1,952 mixed, 64 new tokens (prefill-bound) | | 27.8 | 36.4 | 51.3 |
| all prompts 704 tokens, 64 new tokens | | | | 64.7 |
| host-sampled requests (temperature 0.8, top-p 0.9; 224 / 704 tokens, 64 new) | | | 37.3 | |

- Decode-bound 8 streams: 117 tok/s = 88 % of the 133 tok/s that 8 / 60.2 ms allows; the rest is the 8 prefills (0.17-0.4 s each), the ramp and the
  tail. The step itself (60.2 ms) is the loop's step; the engine adds the pipe (0.1 ms) and the scheduling, no measurable per-step cost.
- The 4-stream rounds scatter (53 vs 63) because the timing of the 4 prefills against the decode steps differs between rounds; the step itself is
  60.2 ms in both.
- The B = 2 plan at 2 streams: 36.7 tok/s (decode-bound), 30.8 (mixed prompts).
- Same-length mixed prefill-bound workloads are dominated by prefill (8 prompts of 224-1,952 tokens = 6.0 s of device prefill in a 10 s round).

TTFT under concurrency (B = 8 plan, mixed lengths, each request submitted at t = 0; median of 3 rounds; the server runs prefills one after the other in
arrival order, shortest first within a step):

| prompt tokens | alone | 2 streams | 4 streams | 8 streams |
|---|---|---|---|---|
| 224 | 173 ms | 174 | 174 | 290 (176 / 404) |
| 704 | 483 ms | 824 | 828 | 1,460 |
| 1,312 | 884 ms | | 1,868 | 3,351 |
| 1,952 | 1,291 ms | | 3,246 | 6,147 (4,800-6,160) |

### 3.4 Prefill vs decode: stall before / after chunking

**Before (neff-engine2, `old` below; measured again in the neff-engine3 session, same numbers as the first session):** prefill and decode were one worker call per engine step and the device
runs one graph at a time; the worker took a request's WHOLE prompt. A 1,952-token prompt stalled every running stream for 1.25 s, a 704-token one for 0.47 s, several prompts in
one step added up (mixed steps in the 8-stream load: p50 0.92 s, p99 / max 2.56 s).

**After (neff-engine3):** the prompt is cut into chunks of `--prefill-chunk` tokens (multiples of 128) and the engine runs **one chunk + all decode rows per step**, so a decoding
stream waits one chunk time (+ its own step), not the prompt. Device cost of chunking (`tools/chunk_bench.py`, one worker, prompt of 1,952 tokens into row 0, median of 3):

| prompt tokens | whole prompt | chunks of 1,024 | 512 | 256 | 128 | worst chunk time at 128 / 256 / 512 / 1,024 |
|---|---|---|---|---|---|---|
| 224 | 162 ms (1,386 tok/s) | 162 | 162 | 161 | 161 (1,395) | 88 / 162 / 162 / 162 |
| 704 | 470 ms (1,497) | 468 | 463 | 459 | 469 | 90 / 163 / 303 / 466 |
| 1,312 | 854 ms (1,536) | 854 | 848 | 848 | 845 | 90 / 154 / 304 / 610 |
| 1,952 | 1,253 ms (1,558) | 1,242 (1,572) | 1,244 | 1,249 (1,563) | 1,240 (1,574) | 92 / 170 / 327 / 636 |

Throughput cost of chunking on the device: **none** (all within +-1 %; 1,386-1,574 tok/s incl. host input and the cache copy; the whole-prompt column is the same NEFFs in one `run`, the
only extra per chunk is one daemon call, ~1 ms). A chunk of c tokens costs ~0.61 ms per token + ~14 ms (host input and daemon call): 92 / 170 / 327 / 636 ms for 128 / 256 / 512 / 1,024.
The cost of interleaving is in the ENGINE: each chunk step also runs a decode step (60 ms for B = 8, whatever the number of live rows), see below.

Server runs (B = 8 plan, HTTP, same prompts for every variant, greedy; one box session, device otherwise idle; raw: `docs/neuron-engine-data/chunk_*`, table `chunk_table.md`):

- **mixed load**: 8 streams, prompts 224 / 704 / 1,312 / 1,952 (two each) submitted together, 64 new tokens, 3 rounds. The stall = the wall time of the engine steps that carry a prompt chunk AND
  decode rows ("mixed step", engine step log) and the inter-token gaps the clients see.
- **staggered**: 4 background streams (224 tokens, 300 new) are decoding; 3 s later prompts of 1,952 / 1,312 / 1,952 / 704 tokens arrive 0.4 s apart (`engine_stall_load.py`, 2 rounds); gaps of the 4 background streams.
- **decode-bound**: 8 x (224-token prompt, 256 new).

| variant (chunk, order) | mixed step wall p50 / p99 / max | mixed load: client inter-token gap p50 / p99 / max | staggered: background-stream gap p99 / max | aggregate tok/s: mixed / staggered / decode-bound |
|---|---|---|---|---|
| **before** (whole prompt) | 916 / 2,559 / 2,559 ms | 60 / 1,769 / 2,559 ms | 912 / 1,313 ms | 51.4 / 53.1 / 117.6 |
| chunk 128 | 136 / 156 / 159 | 135 / 156 / 160 | 153 / 157 | 38.4 / 52.8 / 113.4 |
| **chunk 256 (default)** | 214 / 235 / 239 | 60 / 234 / 240 | 228 / 236 | 45.0 / 53.0 / 115.7 |
| chunk 512 | 356 / 387 / 388 | 60 / 386 / 388 | 367 / 388 | 49.5 / 53.3 / 116.1 |
| chunk 1,024 | 529 / 705 / 707 | 60 / 703 / 707 | 670 / 705 | 51.4 / 52.9 / 115.6 |
| chunk 256, shortest first | 213 / 235 / 239 | 60 / 236 / 240 | 228 / 236 | 45.0 / 53.2 / 115.5 |
| chunk 512, shortest first | 359 / 393 / 397 | 60 / 391 / 397 | 370 / 391 | 49.2 / 53.3 / 116.2 |

TTFT p50 / p99 per prompt length in the mixed load (ms; the second prompt of each length is submitted behind the first set; n = 6 per cell):

| variant | 224 | 704 | 1,312 | 1,952 |
|---|---|---|---|---|
| before | 183 / 408 | 1,461 / 1,463 | 3,343 / 3,472 | 6,146 / 6,152 |
| chunk 128 | 181 / 467 | 1,295 / 2,126 | 3,633 / 7,299 | 7,368 / 9,580 |
| chunk 256 | 181 / 1,702 | 1,054 / 2,919 | 2,919 / 5,860 | 5,869 / 7,596 |
| chunk 512 | 182 / 405 | 987 / 4,057 | 3,472 / 5,082 | 5,084 / 6,555 |
| chunk 1,024 | 186 / 411 | 941 / 3,809 | 3,282 / 4,801 | 3,825 / 6,177 |
| chunk 256, shortest first | 184 / 407 | 1,057 / 1,706 | 2,918 / 4,140 | 5,867 / 7,593 |
| chunk 512, shortest first | 400 / 933 | 1,000 / 1,587 | 2,619 / 3,659 | 5,141 / 6,627 |

Single stream (no decode competing): TTFT 1,952 tokens 1,287 (before) vs 1,273 / 1,278 / 1,272 / 1,291 ms at chunk 128 / 256 / 512 / 1,024; 704 tokens 483 vs 480-485; decode 16.8 tok/s in all.

Reading:
- **Worst decode stall 2.56 s -> 0.24 s (chunk 256), 0.16 s (128), 0.39 s (512)**; it is chunk time + one decode step (170 + 60 = 230 ms at 256), as predicted. The p99 of the
  mixed load is the same as the max (every chunk step of a long prompt stalls the same). Pure decode steps are untouched (p50 59.9 ms, p99 64.5 ms, max 65-70 ms in every variant).
- **The price is aggregate throughput of a prefill-bound burst, not prefill speed**: in the all-at-once load the old order prefilled all 8 prompts first and then decoded the 8 streams
  together (8 rows per 60 ms step); chunked, the earliest streams decode alone / in small batches while the later prompts are still prefilled, and every chunk step carries a 60 ms decode step
  (a step costs the same for 1 and 8 rows): 8 streams x 64 tokens take 11.4 s (chunk 256) / 13.3 s (128) / 10.3 s (512) / 10.0 s (1,024) per round instead of 10.0 s: **-12 % / -25 % / -4 % / 0 %**.
  With streams that run longer than their prefill phase (staggered, decode-bound loads) the aggregate is unchanged (53.0 +- 0.3 tok/s staggered; decode-bound 113.4-116.1 vs 117.6, -1.3 to -3.6 %: one prompt per step with a decode step in between during the 8-stream ramp-up).
- **TTFT**: arrival order (FIFO) now means a prompt waits for the chunked prefills of everything ahead of it, each chunk stretched by a decode step when streams are running:
  the longest prompts submitted last get slower in this synthetic burst (1,952: p99 7.6 s at 256 vs 6.15 s), the middle ones faster (704 p50 1.05 vs 1.46 s, 1,312 2.9 vs 3.3 s) because the old
  engine prefilled all prompts of a step in one go. `--prefill-order shortest` starts the queued prompt with the fewest tokens (a started one keeps its turn): p99 TTFT 224 / 704 / 1,312 tokens
  407 / 1,706 / 4,140 ms instead of 1,702 / 2,919 / 5,860 at chunk 256, same aggregate; a long prompt can wait behind a stream of short ones (no aging), which is why it is not the default.
- **Default 256**: the stall target (4 x a decode step) at -12 % only in a synthetic simultaneous burst of 8 mixed prompts; 128 halves the stall again but costs -25 % there (and a prefill step is then
  only 1.5 x a decode step: more decode steps than useful work); 512 is the throughput-leaning choice (stall 0.39 s, -4 %); 1,024 gives no stall guarantee (0.7 s) for 1 % of the burst.
  `--prefill-chunk N` (any value; rounded down to a multiple of 128) selects it per server.

### 3.5 Correctness

1. **Integration (rows, positions, batching).** Greedy requests with the same prompt are token-for-token identical whatever row, batch, load or time they run
   in: `engine_compare.py --self` over the diagnostic capture of the B = 8 server: 117 repeated prompts (8 streams together vs alone vs probes of 1 token, 224-1,936
   tokens), 0 mismatches on the common prefix; B = 2 server: 22 repeated prompts, 0 mismatches. Host fake-worker suite (`direct_engine_test.py`: 7 mixed
   requests on 4 rows, chunking 128 / 256 / 1000, logits path vs device tokens, top_k = 1 equals greedy, cancellation, worker failure + restart): all pass on
   the merged tree. Cancelled requests free their row: after the battery (510 requests, 2 of them cancelled by the client mid-stream) `/metrics` has `active_requests` 0,
   `kv_pages_free` 1,024 of 1,024, `backend_restarts` 0, `preemptions` 0.
2. **Against the f32 reference** (`tools/engine_ref.py` -> `tools/loop_ref.py`: f32 forward over the SAME fp8 weights, f32 activations / KV / softmax; teacher-forced on the
   engine's own greedy tokens; it is not the bf16 checkpoint, whose comparison is `docs/neuron-loop.md` section 14). Ten real prompts (162-791 tokens, 4 on the
   B = 2 server, 6 on the B = 8 server, mixed-batch conditions), 64 generated tokens each:

   | prompt tokens | server | top-1 equal to the reference | first divergence | reference top-1 vs top-2 gap there | engine token's rank in the reference |
   |---|---|---|---|---|---|
   | 162, 503, 626, 791 (B = 8), 208, 619 (B = 2) | | 64 / 64 | none: text identical | | |
   | 224 | B = 8 | 63 / 64 | step 48 | 0.020 logits | 2 |
   | 700 | B = 8 | 62 / 64 | step 28 (engine token 0.17 below the reference's; a second one, 0.15 below) | 0.105 | 3 |
   | 167 | B = 2 | 63 / 64 | step 62 | 0.064 | 2 |
   | 759 | B = 2 | 63 / 64 | step 53 | 0.007 | 2 |

   635 of 640 steps agree (99.2 %). The five disagreements are near-ties of the reference (largest reference gap to the engine's token 0.17 logits), as
   `docs/neuron-loop.md` section 14 found for the kernels in general (4-5 % top-1 disagreement against the bf16 checkpoint, mostly gaps < 0.3); six of ten
   completions are identical to the reference's greedy text over 64 tokens, the other four continue from the engine's own token (a free-running reference
   would diverge from there). Not a quality benchmark (10 prompts, one model, 64 tokens).
3. **Sampling and constraints through the logits path** (second head NEFF + host sampling): temperature 0.8 / top-p 0.9 requests in a mixed batch
   complete (8 of 8 requests), a `response_format: json_schema` request returns `{"name": "Whiskers", "age": 3}` (valid, 80-token budget, host grammar on the device
   logits), cancel + restart of the next request on the freed rows works (`docs/neuron-engine-data/`).
4. Worker crash recovery (`Backend::recover()`) is tested on the fake worker only (host suite); not on the device in this session (a restart streams the weights again,
   ~130 s).

### 3.6 Correctness of chunked prefill

1. **Bit-identical to the whole prompt, on the device** (`tools/chunk_bench.py`, `docs/neuron-engine-data/chunk_bench_b8.json`): for prompts of 224 / 704 / 1,312 / 1,952 tokens and chunks of 1,024 / 512 / 256 / 128 the sha1 of the last-token hidden
   state (f32), of the row's WHOLE decode KV cache after the hand-off (40 layers x 2 cores x K / V, fp8-in-f32 words, 320 buffers read back) and the first token + 16 greedy decode tokens are **equal to the whole-prompt run's in all 20 runs**
   (this is expected: the same NEFFs on the same data in the same order; the only variable is where `run` is split). The fp8 KV hand-off semantics are unchanged (same copy, same cache bytes).
2. **Interleaved with decode**: row 1 decodes 41 steps while row 0's 1,952-token prompt is prefilled in 8 chunks of 256 with one decode step between chunks: row 0's hidden state / cache hash / tokens equal the solo whole-prompt run, row 1's 41 tokens equal its solo run (the decode graph and the prefill chain do not share any
   state buffer; decode of row 1 does not touch row 0's prefill cache).
3. **Real prompts through the server** (neuron_server, chat template, greedy, 64 / 256 new tokens): the completion texts of all 24 mixed-load requests, the 16 staggered-load requests, the lone-stream requests (1,952 / 704 / 224 tokens) and the 16 decode-bound requests are **identical between the old server and every chunked variant** (chunk 128 / 256 / 512 / 1,024): 0 differences.
4. **Cancel mid-prefill** (device, `engine_cancel_prefill.py`): with two streams decoding a 1,952-token request is closed after 0.6 s (inside its prefill; `request_metrics`: `cancelled client_disconnect`, 0 tokens), a 1,312-token request queued behind it then runs on the freed row and its text, and the two background streams' texts, equal their solo runs; afterwards `active_requests` 0, `kv_pages_free` = `kv_pages_total`, `backend_restarts` 0.
   Host suite (`direct_engine_test.py`, fake worker): chunked == whole prompt, decode of a row mid-prefill refused, a chunk at the wrong position / of a freed prompt refused, chunks never above the configured size, prompts and decode rows share steps, cancel mid-prefill on 2 rows with 6 requests (the others exact), chunk 200 / budget 300 rounded to 128 / raised, FIFO and shortest-first order.

### 3.7 Lone stream on the B = 8 plan, and the candidate head's rescoring cost

- **Lone stream (not fixed).** Measured again on the chunked server: B = 8 plan, one stream: 16.8 tok/s = 59.7 ms per step (device call 59.7 ms) vs 53.1 ms on the B = 2 plan (7 ms = 12 % per token). The cause is the fixed-B decode graph (the row-group attention, the
  GEMMs with M = 8 and the head run for all 8 rows whatever is live). A B = 2 decode graph next to the B = 8 one in the same process would fit memory-wise (a decode NEFF is ~100 KB of instructions; weights, the 8-row KV cache (671 MB per core) and the head weights are shared buffers, the B = 2 graph would read rows 0-1 as views of the
  row-major cache like the cache hand-off does: no second weight copy, HBM stays at 11.1 GB of weights + 0.7 GB cache + 0.7 GB head per 16 GB core) but it is NOT built: it needs a second set of decode input buffers (rope tables, masks, append offsets are B-shaped, `loop_box.Rows`), a B = 2 head NEFF with its own HCAND / HRES buffers, plan marks `d2` / `h2b` and a
  switch in `DirectSession.decode` for steps whose live rows are all in {0, 1} (the row allocator already hands out the lowest free row). Estimated gain 6-7 ms per step for a lone stream or two, none for more rows; the alternative (one plan per server) stays: choose B = 2 for a single-user server.
- **Candidate-head host rescoring, separately** (new `read_tokens` / `rescore` fields in the worker's step profile; 8-stream battery of this session, decode steps without a prefill chunk): the host rescoring (hidden-state read-back + f64 rms + candidate rows of the bf16 lm_head) costs per decode step
  **0.03 ms mean at 1 live row** (8.6 % of steps rescore a row, 0.33 ms each), 0.12 ms at 2-3 rows, 0.14 ms at 4, **0.25 ms at 8 rows** (50 % of steps rescore at least one row, 0.67 rows per step, 0.49 ms per rescoring step); p99 0.3-0.5 ms, and a whole-group rescoring (the `deep` path) 4.5-5.1 ms in 1-2 % of steps at 5+ rows.
  The whole host side of reading the tokens (device result read + rescoring) is 0.28 ms (1 row) to 0.51 ms (8 rows) of the 60 ms step: **<= 0.4 %**; no action needed.

## 4. Rebase / merge onto the newest kernel stack

`neff-engine2` (off `neff-engine`) = `neff-engine` + `neff-oddb` (which holds `neff-rowgroup`, `neff-prefill2`, odd-B fix) + `neff-head`.
- `neff-oddb`: one conflict, `tools/loop_tp.py` (`dec_plan`: the engine's `logits_head` argument next to `Kdec` / `share`; `MODS` has both the worker modules and `loop_soak.py`).
- **The engine needs `neff-head`.** The old device head flips 1-2 % of the greedy decisions against the f32 head on the same hidden state (33 of 3,072, gaps to 0.26 logits,
  docs/neuron-loop.md section 21): for a server, whose answers are compared with other backends, that is a visible quality loss at no speed benefit; the candidate head costs
  +0.3 ms of a 60 ms step. Conflicts: `tools/loop_serve.py` (result.json: both `force` and `head`), `tools/loop_tp.py` (`head_mode`, `build(headonly=)` next to `logits=`),
  `tools/stream_hashes.json` (union: 34 + 4 new head configs; the 34 old hashes are byte-equal in both parents), `tools/ve_raw_check.py` (mutation list), `AGENTS.md` and
  `docs/neuron-loop.md`: both branches had a **section 20** (row-group attention vs head); the head branch's text is renumbered **section 21** (and its item 77 stays 77, the
  row-group items are 78 / 79), cross-references inside it adjusted. `tools/guards.py` (CPU, whole suite) passes on the merged tree: 38 golden stream configs unchanged, happens-before,
  odd-M transpose check.
- Engine changes for the candidate head: `DirectSession` builds `lh.make_head` (HeadCand when the plan has the HCAND buffers), reads tokens only for the requested rows
  (the rescoring needs those rows' hidden states), and the logits path un-permutes the head's vocabulary-position order back to token ids (`perm.bin`); the second head NEFF no longer
  re-declares the HCAND buffer. The worker needs the permuted shards (`loop_head.py prep perm`, present on the box's disk across the stop / start of this session)
  and holds the bf16 lm_head as f32 in RAM (2.7 GB, 2.1 s at start; worker start to ready: 130 s on this box: 115 s weight streaming, 2.5 s head weights).
- New code in this branch: `neuron/cpp/direct_model.cpp`, `tools/direct_worker.py`, `tools/direct_session.py` (sections 1-2), `tools/engine_job.py`, `tools/engine_phase.sh`,
  `tools/engine_ref.py`, `neuron/tests/engine_http_bench.py` (`--calibrate`), `neuron/tests/engine_compare.py` (`--self`).

## 5. Limitations and what is next

- **Context is S = 2048 per row, fixed in the NEFFs**: prompt + max_tokens must be <= 2,047, the engine rejects more with HTTP 400 (observed: a 2,300-token prompt). Longer
  contexts need another NEFF set (S = 32768 decode exists as a timing plan only: docs/neuron-loop.md section 19 / 20).
- **One plan (B) per server process**: B = 2 gives 18.8 tok/s to a lone stream, B = 8 gives 16.7; there is no switching, no B = 1. A lone stream on the B = 8 plan pays 7 ms per token for idle rows (3.7: a B = 2 graph inside the B = 8 plan would fit memory-wise, not built).
- **Prefill vs decode** (3.4): chunked since neff-engine3, but the device still runs one graph at a time (no overlap of a prefill chunk with a decode step): a decoding stream waits one chunk
  (+ the decode step) per chunk step, 0.24 s at the default 256; TTFT under load is the sum of the (chunked) prefills ahead of the request, each chunk step stretched by a 60 ms decode step while streams are running;
  ONE prompt is prefilled at a time (one prefill cache); the aggregate of a simultaneous burst of long prompts with short completions drops (-12 % at chunk 256, 3.4). The host input (21-23 % of prefill, 0.147 ms per token) is not overlapped with the device.
  Unaligned engine chunks (token budget cuts) work (a sub-block remainder is buffered) but run later. `--prefill-order shortest` has no aging.
- Host-sampled steps (anything but unconstrained greedy) cost +23 ms per step (83 ms at 4 rows); structured output / tool calls always go through this path, and a batch with ONE
  sampled row takes it for all rows (the step is all-greedy or logits).
- No prefix cache (a row is a slab, not pages), no speculation / MTP, no logprobs.
- Worker failure recovery is only tested against the fake worker; a real DMA abort may leave the device dirty (AGENTS 49).
- The candidate head's host rescoring is now reported separately by the worker (3.7: 0.03-0.25 ms per step, <= 0.4 % of a step; whole-group rescoring 5 ms in 1-2 % of the steps at 5+ rows).
- The reference check is small (10 prompts) and compares to our own f32 forward over the fp8 weights, not to a bf16 checkpoint.
- Numbers are one session on one box with the box otherwise idle (the device lock was free, no other job ran).

## 6. Reproduce

```
python3 tools/engine_job.py WORK --phases b2,b8,ref      # builds both serve plans (loop_tp build --serve --logits --B n), ships, runs under the device lock
python3 tools/engine_job.py WORK --phases b2l            # B = 2 plan, only the 1,952-token TTFT
```
Chunked prefill (neff-engine3; reuses the built serve plans, the NEFFs did not change):
```
python3 tools/engine_chunk_job.py WORK --plans-from DIR --phases bench,old,c128,c256,c512,c1024,c256s,c512s,cancel
    # bench = tools/chunk_bench.py (device: hashes / tokens / timing for whole vs chunked prompts, interleaving check); old = neff-engine2 server + worker (rev 2d96747);
    # cNNN = neuron_server --prefill-chunk NNN (s: --prefill-order shortest); cancel = neuron/tests/engine_cancel_prefill.py
python3 neuron/tests/engine_chunk_table.py OUTDIR...      # the table of 3.4;  engine_stall_report.py: per-run stall / TTFT report from the step log + bench JSON
bash neuron/cpp/host_test.sh BUILD                        # host suite incl. the chunked-prefill / cancel / order tests (fake worker)
```
Server flags: `--prefill-chunk N` (default 256, rounded down to a multiple of 128), `--token-budget` (raised to chunk + B if smaller), `--prefill-order fifo|shortest`.
Server environment (`tools/engine_phase.sh`): `BEHEMOTH_NEURON_DIRECT_CMD="env NEFFCHAIN=... python direct_worker.py --plan serve/plan.txt --B 8 --S 2048 --L 40 --K 5 --NB 16 --model-dir DIR"`,
`neuron_server --model DIR --host 127.0.0.1 --port 18080`. In the data directory the B = 2 file `http_b2_plan.txt` shows `400` for the 1,952-token rows: the calibration of that
first run could not reach the length (a bug, fixed: a refused probe now shrinks the guess); the 1,952-token B = 2 numbers are `http_b2_plan_1952.txt` (separate server start, same plan).

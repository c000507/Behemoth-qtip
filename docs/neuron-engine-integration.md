# The direct-NEFF path as a backend of the serving engine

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

**Prefill.** The engine chunks prompts (`--prefill-chunk`, token budget). The backend only buffers the chunks; the whole prompt goes to
the worker with the chunk that carries the sampled row (the final one): 128-row blocks chained on device, the one-row prefill cache is copied
device -> device into row b (11 ms), the hidden state of the last prompt token goes through the device head for the first token. So
the engine's chunking is irrelevant (tested with 128 / 256 / 1000), and prefill runs as one blocking device call per request (as in the
direct path: no overlap with decode).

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
| 5 | prefill is blocks of 128 over the whole prompt in one chain | prompt chunks buffered, run at the final chunk (done); no chunked prefill interleaved with decode |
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
`docs/neuron-loop.md`); the rescoring cost sits inside these step times (not separately instrumented in the worker).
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

### 3.4 Prefill blocks decode (honest behaviour, not fixed)

Prefill and decode are one worker call per engine step and the device runs one graph at a time; the worker takes a request's WHOLE prompt (the engine's
prefill chunking is buffered, see section 1). While a prompt is prefilled every other stream waits: a 1,952-token prompt stalls all running streams for
**1.25 s**, a 704-token one for 0.47 s; when several prompts arrive in one step the stall is the sum (steps with prefill + decode rows in the 8-stream battery: p50 915 ms,
p90 1.77 s, max 2.57 s). Inter-token latency over the whole battery (`/metrics`): p50 65.8 ms, p95 89 ms (the p95 is the sampled-request steps; the
 stalls show in the per-stream rate of the prefill-bound rounds: 6.9 - 16.5 tok/s). The decode step
itself is never slowed by a concurrent prefill (they never overlap). No chunked prefill interleaved with decode, no priority between them.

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
- **One plan (B) per server process**: B = 2 gives 18.8 tok/s to a lone stream, B = 8 gives 16.7; there is no switching, no B = 1. A lone stream on the B = 8 plan pays 7 ms per token for idle rows.
- **Prefill blocks decode** (3.4); no chunked prefill, no prefill / decode overlap; TTFT under load is the sum of the prefills ahead of the request. The host input (21-23 % of prefill)
  is not overlapped with the device.
- Host-sampled steps (anything but unconstrained greedy) cost +23 ms per step (83 ms at 4 rows); structured output / tool calls always go through this path, and a batch with ONE
  sampled row takes it for all rows (the step is all-greedy or logits).
- No prefix cache (a row is a slab, not pages), no speculation / MTP, no logprobs.
- Worker failure recovery is only tested against the fake worker; a real DMA abort may leave the device dirty (AGENTS 49).
- The candidate head's host rescoring (7-16 % of decisions rescored, 0.2-0.3 ms typical, 5 ms for a whole group) is inside the step time and not reported separately by the worker.
- The reference check is small (10 prompts) and compares to our own f32 forward over the fp8 weights, not to a bf16 checkpoint.
- Numbers are one session on one box with the box otherwise idle (the device lock was free, no other job ran).

## 6. Reproduce

```
python3 tools/engine_job.py WORK --phases b2,b8,ref      # builds both serve plans (loop_tp build --serve --logits --B n), ships, runs under the device lock
python3 tools/engine_job.py WORK --phases b2l            # B = 2 plan, only the 1,952-token TTFT
```
Server environment (`tools/engine_phase.sh`): `BEHEMOTH_NEURON_DIRECT_CMD="env NEFFCHAIN=... python direct_worker.py --plan serve/plan.txt --B 8 --S 2048 --L 40 --K 5 --NB 16 --model-dir DIR"`,
`neuron_server --model DIR --host 127.0.0.1 --port 18080`. In the data directory the B = 2 file `http_b2_plan.txt` shows `400` for the 1,952-token rows: the calibration of that
first run could not reach the length (a bug, fixed: a refused probe now shrinks the guess); the 1,952-token B = 2 numbers are `http_b2_plan_1952.txt` (separate server start, same plan).

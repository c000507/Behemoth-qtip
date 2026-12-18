# The direct-NEFF path as a backend of the serving engine

Branch `neff-engine` (off `neff-devloop`). The direct path of `docs/neuron-loop.md` (own NEFFs: 128-row prefill blocks, fp8 KV, device KV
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

(filled in below)

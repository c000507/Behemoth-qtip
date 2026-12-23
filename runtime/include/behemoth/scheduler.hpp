#pragma once
#include <vector>
#include <utility>
#include "cache.hpp"
#include <deque>
#include <functional>
#include <map>
#include <span>
#include <stdexcept>
#include <string>

namespace behemoth {
struct SamplingOptions {
    float temperature = 0;
    int top_k = 0;
    float top_p = 1;
    uint64_t seed = 0;
    // Logit processing before temperature / top-k / top-p (sampling.hpp apply_logit_processing; vLLM / OpenAI semantics):
    float repetition_penalty = 1; // > 1: every token seen in the window (prompt + output) has its logit divided (> 0) or multiplied (< 0)
    float frequency_penalty = 0;  // minus this x the token's count among the generated tokens
    float presence_penalty = 0;   // minus this once if the token was generated
    float min_p = 0;              // drop tokens whose probability (after temperature) is below min_p x the top one
    int penalty_range = 0;        // window of most recent tokens the penalties look at (0: the whole sequence)
    std::vector<std::pair<int, float>> logit_bias; // added to the logit of the token id
};
struct Request {
    uint64_t id{};
    std::vector<int> history, pages;
    size_t cached = 0, prompt_size = 0, generated = 0, max_new = 0;
    SamplingOptions sampling;
    bool done = false, inflight = false;
    // Prefix cache (PREFIX_CACHE_REPORT.md): while `restoring`, KV pages are being copied in
    // (or the request waits for them); it is neither scheduled nor preempted. `restored`: prompt
    // tokens whose KV came from the cache (reset to 0 when the request is preempted).
    bool restoring = false;
    size_t restored = 0;
    // A prefill chunk never crosses this position (0: none): the engine wants a step boundary there (a recurrent
    // model's state can only be snapshotted between steps). Set by set_prefill_split().
    size_t prefill_split = 0;
    // A prefill chunk that starts off a multiple of this (0: off) ends at the next multiple: after a chunk shortened by
    // the token budget, the request's chunk boundaries are on the absolute grid again (aligned prefix-cache snapshots of
    // recurrent models; set_prefill_align()).
    size_t prefill_align = 0;
    std::string reason;
};
struct ScheduledRequest {
    uint64_t id;
    size_t begin, count;
    bool sample;
};
struct ScheduledBatch {
    std::vector<ScheduledRequest> requests;
    size_t tokens = 0;
};
// Decode-first step composition (PREFILL_SCHED_REPORT.md). Decodes always enter a step first
// (one token each). While at least one request is decoding, prefill work is limited so a long
// prompt cannot stretch every decode step:
//  - mixed_prefill_tokens: at most this many prefill tokens in a step that also carries decodes
//    (0: no extra cap, i.e. the token budget / prefill chunk as before);
//  - prefill_interval: with decodes running, only every N-th step carries prefill tokens, the
//    others are decode-only (1: every step).
// Without decodes, prefill uses the full token budget in prefill_chunk pieces. Queued prompts
// prefill in arrival order. max_requests bounds the requests (and sampled rows) per step;
// max_queued bounds the requests held at all (running, waiting and finished-unread), so
// submit() past it throws CapacityError (the server answers 503) instead of growing without limit.
struct SchedulerPolicy {
    size_t mixed_prefill_tokens = 0;
    size_t prefill_interval = 1;
    size_t max_requests = 256;
    size_t max_queued = 1024;
    // Requests that may hold KV pages at once (0: unlimited). A queued request that holds none is not started while that many
    // are running: backends with a fixed number of sequence slots (the direct-NEFF rows) cannot start a request without one.
    size_t max_running = 0;
    // Requests that may be mid-prefill at once (0: unlimited): a started prompt keeps its turn until its last chunk is scheduled, a
    // queued one waits. For backends with ONE prefill working state (the direct-NEFF path's one-row prefill cache): the prompts are
    // then chunked in arrival order with the decode rows in between.
    size_t max_prefilling = 0;
    // Order in which queued (not started) prompts begin their prefill: false = arrival order, true = fewest remaining prompt tokens first
    // (a started prompt always keeps its turn). Shorter first lowers the median TTFT; a long prompt can wait behind a stream of short ones.
    bool prefill_shortest_first = false;
};
struct CapacityError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
class Scheduler {
    PagePool pool_;
    std::map<uint64_t, Request> requests_;
    uint64_t next_id_ = 1;
    size_t token_budget_, chunk_, cursor_ = 0;
    size_t preemptions_ = 0;
    SchedulerPolicy policy_;
    int vocab_ = 32768;
    size_t steps_since_prefill_ = 0;
    bool retain_finished_ = false;
    std::function<std::vector<int>(size_t)> reclaim_;
    bool grow(std::vector<int> &table, size_t tokens);

  public:
    // `vocab`: token ids are 0 <= id < vocab (the Behemoth models have 32768; Llama 3 has 128257).
    Scheduler(int pages, size_t token_budget = 1024, size_t prefill_chunk = 256,
              SchedulerPolicy policy = {}, int vocab = 32768);
    const SchedulerPolicy &policy() const {
        return policy_;
    }
    uint64_t submit(std::span<const int> prompt, size_t max_new, SamplingOptions = {});
    void cancel(uint64_t id);
    // After a failed step whose results are lost: every in-flight request is no longer in flight (the caller then cancels them).
    void abort_inflight();
    ScheduledBatch schedule();
    void complete(const ScheduledRequest &, int sampled_token = -1, bool eos = false);
    // Speculative decoding support. reserve: make the request's page table cover `tokens` tokens (so draft
    // tokens past the scheduled one have KV slots); false when the pool cannot. accept: after complete(), append
    // a token whose K/V the model already wrote in that step (a verified draft position), advancing `cached`.
    bool reserve(uint64_t id, size_t tokens);
    void accept(uint64_t id, int token, bool eos = false);
    const Request &request(uint64_t id) const {
        return requests_.at(id);
    }
    void erase(uint64_t id);
    size_t preemptions() const {
        return preemptions_;
    }
    size_t free_pages() const {
        return pool_.free_pages();
    }
    int capacity() const {
        return pool_.capacity();
    }
    size_t pending() const;
    size_t held_pages() const; // pages owned by requests (active, restoring or retained)

    // Prefix cache hooks (PREFIX_CACHE_REPORT.md).
    // Finished/cancelled requests keep their KV pages until erase() or take_pages() (default:
    // released as soon as the request is done).
    void set_retain_finished(bool retain) {
        retain_finished_ = retain;
    }
    // Called when the pool runs out of pages, before any request is preempted: returns pages
    // (prefix-cache GPU tier) that are released into the pool.
    void set_reclaim(std::function<std::vector<int>(size_t pages_needed)> reclaim) {
        reclaim_ = std::move(reclaim);
    }
    // Pages of a done request (moved out; the caller releases them later).
    std::vector<int> take_pages(uint64_t id);
    void release_pages(std::vector<int> &pages);
    // Grows `table` to cover `tokens` from the pool (reclaiming cache pages if needed).
    bool allocate_pages(std::vector<int> &table, size_t tokens);
    void set_prefill_split(uint64_t id, size_t position);
    void set_prefill_align(uint64_t id, size_t chunk);
    // A queued request waits for a prefix restore (not scheduled until finish/abort_restore).
    void wait_restore(uint64_t id);
    // Restore copies into `pages` (the request's first pages) are in flight.
    void begin_restore(uint64_t id, std::vector<int> pages);
    // KV of the first `tokens` prompt tokens is in the request's pages.
    void finish_restore(uint64_t id, size_t tokens);
    // Restore not done: the request prefills from scratch (pages released).
    void abort_restore(uint64_t id);
};
} // namespace behemoth

#pragma once
// Qwen4 n-gram / PLE host side: exact token hash, FP8 table (20.5 GB, host RAM), per-token gather (2 KB/token),
// per-sequence state with snapshot / restore (prefix cache, MTP rollback) and an async H2D staging ring.
// Pure CPU; the GPU copy goes through the `Copier` interface (HostCopier for tests, HipCopier in qwen4_hip_copier.hpp).
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "qwen4_spec.hpp"

namespace behemoth::q4 {

// ------------------------------------------------------------------------------------------------ hash
struct NgramHash {
    int ng = 3, hpn = 8, eos = 0;
    int nheads = 16;                       // (ng - 1) * hpn
    std::vector<int64_t> mult;             // [ng]
    std::vector<int64_t> vocab, offset;    // [nheads]

    // Constants derived from the formulas (seed, ple_idx, vocab_size): see docs/QWEN4_MODEL_MATH.md section 6.
    static NgramHash derive(const Config &, int ple_idx = 0);
    // Constants stored in the checkpoint (layer_multipliers / ngram_heads_vocab_sizes / ngram_heads_offsets).
    static NgramHash from_checkpoint(Checkpoint &, const Config &, int layer);
    bool operator==(const NgramHash &o) const {
        return ng == o.ng && hpn == o.hpn && eos == o.eos && mult == o.mult && vocab == o.vocab && offset == o.offset;
    }
    int64_t total_rows() const { return vocab.empty() ? 0 : offset.back() + vocab.back(); }

    // Table row ids of one position given its token and the effective context ctx[1..ng-1] (see PleSeqState::ctx).
    void rows_at(int32_t tok, const int32_t *ctx, uint32_t *rows /*[nheads]*/) const;
};

// Per-sequence hashing state: the last ng-1 token ids (most recent first), eos-initialised. The segment cut of the
// reference (an eos in the past hides everything before it) is a function of these ids only, so the state is tiny
// and any prefix state can be rebuilt from the token history (from_tokens).
struct PleSeqState {
    static constexpr int kMaxCtx = 7;
    int32_t prev[kMaxCtx];  // prev[0] = token at p-1, prev[1] = p-2, ...
    int n = 2;              // ng - 1
    // PLE conv ring (GPU-computed RMSNorm(gv) rows, 9 rows x hc*H bf16): opaque bytes carried with snapshots; empty when
    // the owner keeps it on the GPU (then only prev[] is snapshotted here).
    std::vector<uint8_t> conv;

    PleSeqState() = default;
    explicit PleSeqState(const NgramHash &h) { reset(h); }
    void reset(const NgramHash &h);
    // State after the first `len` tokens of a history (len may be 0).
    static PleSeqState from_tokens(const NgramHash &h, const int32_t *tok, size_t len);
    void advance(const int32_t *tok, size_t n);
    // Effective context ids for the next position: ctx[s] for s = 1..n (ctx[0] unused).
    void ctx(int32_t eos, int32_t *ctx) const;
};
using PleSnapshot = PleSeqState;  // value copy; snapshot() / restore() are plain assignment

// ------------------------------------------------------------------------------------------------ table
class NgramTable {
  public:
    enum class Backing {
        Mmap,      // read-only mappings of the safetensors shards (page cache, no copy; separate base per shard)
        HugeCopy,  // one anonymous MADV_HUGEPAGE region, rows contiguous (r * row_bytes), parallel copy at load
    };
    struct Options {
        Backing backing = Backing::HugeCopy;
        int load_threads = 16;
        bool lock = false;      // mlock (needs RLIMIT_MEMLOCK) after load
        int numa = -1;          // -1: default policy, -2: interleave over all nodes, >= 0: bind to node (HugeCopy)
        bool populate = true;   // Mmap: MAP_POPULATE-style prefetch (madvise WILLNEED)
    };
    static std::shared_ptr<NgramTable> open(Checkpoint &, const Config &, int layer, const Options &);
    // Test / synthetic table: `rows` x `row_bytes`, filled by the caller via data().
    static std::shared_ptr<NgramTable> synthetic(int64_t rows, int row_bytes, float scale);
    ~NgramTable();

    int64_t rows() const { return rows_; }
    int row_bytes() const { return rb_; }
    int nheads_hint() const { return 0; }
    float scale() const { return scale_; }  // multiply the FP8 value (global weight_scale)
    uint8_t *data() { return flat_; }       // flat table (HugeCopy / synthetic) or nullptr
    const uint8_t *row(uint32_t r) const {
        if (flat_) return flat_ + size_t(r) * size_t(rb_);
        const uint32_t s = r / uint32_t(shard_rows_);
        return shard_[s] + size_t(r - s * uint32_t(shard_rows_)) * size_t(rb_);
    }
    // out[i] = row(rows[i]) (n x row_bytes), software-prefetched, optionally multi-threaded.
    void gather(const uint32_t *rows, size_t n, uint8_t *out, int threads = 1) const;
    double load_seconds = 0;
    size_t resident_bytes() const { return size_t(rows_) * size_t(rb_); }

  private:
    NgramTable() = default;
    int64_t rows_ = 0;
    int rb_ = 0;
    int64_t shard_rows_ = 0;
    float scale_ = 1;
    uint8_t *flat_ = nullptr;
    size_t flat_bytes_ = 0;
    std::vector<const uint8_t *> shard_;
    bool owns_flat_ = false;
};

// ------------------------------------------------------------------------------------------------ host facade
class NgramHost {
  public:
    NgramHost(NgramHash h, std::shared_ptr<NgramTable> t) : hash_(std::move(h)), table_(std::move(t)) {}
    const NgramHash &hash() const { return hash_; }
    NgramTable &table() { return *table_; }
    int heads() const { return hash_.nheads; }
    size_t token_bytes() const { return size_t(hash_.nheads) * size_t(table_->row_bytes()); }  // 2048 for the real model

    // rows[n][nheads] for tokens tok[0..n) following `st` (st is not modified)
    void hash_rows(const PleSeqState &st, const int32_t *tok, size_t n, uint32_t *rows) const;
    // hash + gather: out[n][nheads][row_bytes]; if commit, st advances past the tokens
    void stage(PleSeqState &st, const int32_t *tok, size_t n, uint8_t *out, bool commit = true, int threads = 1) const;
    // Reference-style dequantised embedding of one token position (tests): float[nheads * row_bytes]
    void dequant(const uint8_t *staged, size_t n_tokens, float *out) const;

  private:
    NgramHash hash_;
    std::shared_ptr<NgramTable> table_;
};

// ------------------------------------------------------------------------------------------------ async staging
struct Copier {
    virtual ~Copier() = default;
    virtual uint8_t *alloc_pinned(size_t bytes) = 0;
    virtual void free_pinned(uint8_t *p) = 0;
    virtual void h2d_async(void *dst_dev, const void *src, size_t bytes, void *stream) = 0;
    virtual void *event_record(void *stream) = 0;     // after the copy; returns an opaque event (may be null)
    virtual bool event_done(void *ev) = 0;
    virtual void event_free(void *ev) = 0;
};
struct HostCopier : Copier {  // memcpy "device" (tests): dst_dev is host memory
    uint8_t *alloc_pinned(size_t b) override;
    void free_pinned(uint8_t *p) override;
    void h2d_async(void *dst, const void *src, size_t bytes, void *) override;
    void *event_record(void *) override { return nullptr; }
    bool event_done(void *) override { return true; }
    void event_free(void *) override {}
};

// Ring of pinned staging slots + one worker thread: submit() returns at once; the worker hashes, gathers into the slot and
// enqueues the H2D copy on `stream`; wait_enqueued(t) returns when the copy is enqueued (dependent kernels launched
// afterwards on the same stream are ordered after it). A slot is reusable when its copy event completed.
class NgramStager {
  public:
    NgramStager(NgramHost &host, Copier &copier, int slots, int max_tokens, int gather_threads = 4);
    ~NgramStager();
    struct Ticket {
        int slot = -1;
        uint64_t seq = 0;
    };
    // st: committed state advanced past the tokens when commit (copied at submit; the caller's st is updated at once).
    // Blocks while every slot is in flight (event not done / not yet consumed).
    Ticket submit(PleSeqState &st, const int32_t *tok, int n, void *dst_dev, void *stream, bool commit = true);
    void wait_enqueued(const Ticket &);
    // Slot ids with their buffers (tests / zero-copy consumers): pinned host bytes of the ticket
    const uint8_t *buffer(const Ticket &t) const { return bufs_[size_t(t.slot)]; }
    double busy_seconds() const { return busy_s_.load(); }

  private:
    struct Job {
        int slot;
        PleSeqState st;
        std::vector<int32_t> tok;
        void *dst, *stream;
    };
    void run();
    NgramHost &host_;
    Copier &cp_;
    int max_tokens_, threads_;
    std::vector<uint8_t *> bufs_;
    std::vector<void *> events_;
    std::vector<char> busy_;  // slot in use (job queued/running or copy not completed)
    std::vector<uint64_t> done_seq_, slot_seq_;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<Job> q_;
    uint64_t next_seq_ = 1;
    bool stop_ = false;
    std::atomic<double> busy_s_{0};
    std::thread worker_;
};

}  // namespace behemoth::q4

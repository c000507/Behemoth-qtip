#include "qwen4_ngram.hpp"

#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace behemoth::q4 {

// ------------------------------------------------------------------------------------------------ hash
static uint64_t splitmix64(uint64_t x) {  // state += gamma, then the standard finaliser (matches the checkpoint constants)
    uint64_t z = x + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static bool is_prime(int64_t n) {
    if (n < 2) return false;
    for (int64_t i = 2; i * i <= n; ++i)
        if (n % i == 0) return false;
    return true;
}

NgramHash NgramHash::derive(const Config &c, int ple_idx) {
    NgramHash h;
    h.ng = c.ngram;
    h.hpn = c.heads_per_ngram;
    h.eos = c.eos;
    h.nheads = (h.ng - 1) * h.hpn;
    const uint64_t half = std::max<uint64_t>(1, ((uint64_t(INT64_MAX)) / uint64_t(c.vocab)) / 2);
    for (int j = 0; j < h.ng; ++j) {
        const uint64_t x = uint64_t(c.seed) + 10007ull * uint64_t(ple_idx) + 0x9E3779B97F4A7C15ull * uint64_t(j + 1);
        h.mult.push_back(int64_t(2 * (splitmix64(x) % half) + 1));
    }
    int64_t p = c.ngram_vocab_base, off = 0;
    for (int i = 0; i < h.nheads; ++i) {
        while (!is_prime(p)) ++p;
        h.vocab.push_back(p++);
        h.offset.push_back(off);
        off += h.vocab.back();
    }
    return h;
}

NgramHash NgramHash::from_checkpoint(Checkpoint &ck, const Config &c, int layer) {
    NgramHash h;
    h.ng = c.ngram;
    h.hpn = c.heads_per_ngram;
    h.eos = c.eos;
    h.nheads = (h.ng - 1) * h.hpn;
    const std::string b = "model.language_model.layers." + std::to_string(layer) + ".ple.ple_embedding.";
    for (double v : ck.values(b + "layer_multipliers")) h.mult.push_back(int64_t(v));
    // I64 values > 2^53 would lose precision through double: read raw for exactness
    {
        const TensorInfo *t = ck.find(b + "layer_multipliers");
        const uint8_t *p = ck.data(*t);
        for (int j = 0; j < h.ng; ++j) std::memcpy(&h.mult[size_t(j)], p + 8 * j, 8);
        const TensorInfo *tv = ck.find(b + "ngram_heads_vocab_sizes"), *to = ck.find(b + "ngram_heads_offsets");
        h.vocab.resize(size_t(h.nheads));
        h.offset.resize(size_t(h.nheads));
        std::memcpy(h.vocab.data(), ck.data(*tv), 8 * size_t(h.nheads));
        std::memcpy(h.offset.data(), ck.data(*to), 8 * size_t(h.nheads));
    }
    return h;
}

void NgramHash::rows_at(int32_t tok, const int32_t *ctx, uint32_t *rows) const {
    int64_t term[8];
    term[0] = int64_t(tok) * mult[0];
    for (int s = 1; s < ng; ++s) term[s] = int64_t(ctx[s]) * mult[size_t(s)];
    int64_t mixed = term[0];
    for (int g = 2; g <= ng; ++g) {
        mixed ^= term[g - 1];
        for (int k = 0; k < hpn; ++k) {
            const size_t h = size_t((g - 2) * hpn + k);
            rows[h] = uint32_t(mixed % vocab[h] + offset[h]);
        }
    }
}

void PleSeqState::reset(const NgramHash &h) {
    n = h.ng - 1;
    for (int i = 0; i < kMaxCtx; ++i) prev[i] = h.eos;
    conv.clear();
}
PleSeqState PleSeqState::from_tokens(const NgramHash &h, const int32_t *tok, size_t len) {
    PleSeqState s(h);
    for (int i = 0; i < s.n; ++i)
        if (size_t(i) < len) s.prev[i] = tok[len - 1 - size_t(i)];
    return s;
}
void PleSeqState::advance(const int32_t *tok, size_t cnt) {
    for (size_t i = 0; i < cnt; ++i) {
        for (int k = n - 1; k > 0; --k) prev[k] = prev[k - 1];
        prev[0] = tok[i];
    }
}
void PleSeqState::ctx(int32_t eos, int32_t *c) const {
    bool cut = false;  // an eos among prev[0..s-1] hides everything older (the eos itself reads as eos)
    c[0] = 0;
    for (int s = 1; s <= n; ++s) {
        cut = cut || prev[s - 1] == eos;
        c[s] = cut ? eos : prev[s - 1];
    }
}

// ------------------------------------------------------------------------------------------------ thread pool
namespace {
class Pool {
  public:
    static Pool &get() {
        static Pool *p = new Pool();  // leaked on purpose: worker threads outlive static destruction
        return *p;
    }
    // runs f(t) for t in [0, nt) with nt-1 pool threads + the caller
    void run(int nt, const std::function<void(int)> &f) {
        if (nt <= 1) return f(0);
        std::lock_guard<std::mutex> ser(serial_);  // one parallel region at a time
        ensure(nt - 1);
        {
            std::lock_guard<std::mutex> l(m_);
            fn_ = &f;
            nt_ = nt;
            next_ = 1;
            pending_ = nt - 1;
            ++gen_;
        }
        cv_.notify_all();
        f(0);
        std::unique_lock<std::mutex> l(m_);
        done_.wait(l, [&] { return pending_ == 0; });
    }

  private:
    void ensure(int n) {
        while (int(th_.size()) < n) th_.emplace_back([this] { loop(); });
    }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            int t;
            const std::function<void(int)> *f;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return gen_ != seen && next_ < nt_; });
                t = next_++;
                f = fn_;
                if (next_ >= nt_) seen = gen_;
            }
            (*f)(t);
            std::lock_guard<std::mutex> l(m_);
            if (--pending_ == 0) done_.notify_one();
        }
    }
    std::mutex m_, serial_;
    std::condition_variable cv_, done_;
    std::vector<std::thread> th_;
    const std::function<void(int)> *fn_ = nullptr;
    int nt_ = 0, next_ = 0, pending_ = 0;
    uint64_t gen_ = 0;
};
}  // namespace

// ------------------------------------------------------------------------------------------------ table
static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static float bf16_to_f(const uint8_t *p) {
    uint32_t u = (uint32_t(p[0]) | uint32_t(p[1]) << 8) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::shared_ptr<NgramTable> NgramTable::open(Checkpoint &ck, const Config &c, int layer, const Options &o) {
    const double t0 = now_s();
    std::shared_ptr<NgramTable> t(new NgramTable());
    const std::string b = "model.language_model.layers." + std::to_string(layer) + ".ple.ple_embedding.ngram_embedding.";
    const TensorInfo *sc = ck.find(b + "weight_scale");
    if (!sc) throw std::runtime_error("missing n-gram weight_scale");
    t->scale_ = bf16_to_f(ck.data(*sc));
    std::vector<const TensorInfo *> sh;
    for (int s = 0; s < c.parts; ++s) {
        const TensorInfo *x = ck.find(b + "shard_" + std::to_string(s) + ".weight");
        if (!x) throw std::runtime_error("missing n-gram shard " + std::to_string(s));
        sh.push_back(x);
    }
    t->shard_rows_ = sh[0]->shape[0];
    t->rb_ = int(sh[0]->shape[1]);
    for (auto *x : sh)
        if (x->shape[0] != t->shard_rows_ || x->shape[1] != t->rb_) throw std::runtime_error("n-gram shard shapes differ");
    t->rows_ = t->shard_rows_ * int64_t(c.parts);
    if (t->rows_ >= (1ll << 32)) throw std::runtime_error("table too large for 32-bit row ids");
    const size_t shard_bytes = size_t(t->shard_rows_) * size_t(t->rb_);
    if (o.backing == Backing::Mmap) {
        for (auto *x : sh) {
            const uint8_t *p = ck.data(*x);
            t->shard_.push_back(p);
            if (o.populate) ::madvise(const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(uintptr_t(p) & ~uintptr_t(4095))), shard_bytes + 4096, MADV_WILLNEED);
        }
    } else {
        t->flat_bytes_ = shard_bytes * size_t(c.parts);
        size_t len = (t->flat_bytes_ + (2u << 20) - 1) & ~size_t((2u << 20) - 1);
        void *m = ::mmap(nullptr, len + (2u << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) throw std::runtime_error("mmap table");
        uint8_t *a = reinterpret_cast<uint8_t *>((uintptr_t(m) + (2u << 20) - 1) & ~uintptr_t((2u << 20) - 1));  // 2 MB aligned
        ::madvise(a, len, MADV_HUGEPAGE);
        if (o.numa >= 0 || o.numa == -2) {
            unsigned long mask[16] = {};
            int mode;
            if (o.numa == -2) { mask[0] = 3; mode = 3; /* MPOL_INTERLEAVE */ }
            else { mask[o.numa / 64] = 1ul << (o.numa % 64); mode = 2; /* MPOL_BIND */ }
            ::syscall(SYS_mbind, a, len, mode, mask, 1024ul, 0);
        }
        t->flat_ = a;
        t->owns_flat_ = true;
        std::vector<const uint8_t *> src;
        for (auto *x : sh) src.push_back(ck.data(*x));
        std::atomic<int> next{0};
        Pool::get().run(std::max(1, o.load_threads), [&](int) {
            for (;;) {
                const int s = next.fetch_add(1);
                if (s >= c.parts) break;
                std::memcpy(a + size_t(s) * shard_bytes, src[size_t(s)], shard_bytes);
                // release the file pages of this shard right away (the copy is the resident table)
                ::madvise(const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(uintptr_t(src[size_t(s)]) & ~uintptr_t(4095))), shard_bytes + 4096, MADV_DONTNEED);
            }
        });
        if (o.lock) ::mlock(a, t->flat_bytes_);
        t->flat_bytes_ = len;
        // keep the 2 MB-aligned pointer for munmap bookkeeping
        t->shard_.clear();
        t->shard_.push_back(reinterpret_cast<const uint8_t *>(m));
    }
    t->load_seconds = now_s() - t0;
    return t;
}

std::shared_ptr<NgramTable> NgramTable::synthetic(int64_t rows, int row_bytes, float scale) {
    std::shared_ptr<NgramTable> t(new NgramTable());
    t->rows_ = rows;
    t->rb_ = row_bytes;
    t->scale_ = scale;
    t->shard_rows_ = rows;
    t->flat_bytes_ = size_t(rows) * size_t(row_bytes);
    t->flat_ = static_cast<uint8_t *>(std::aligned_alloc(4096, (t->flat_bytes_ + 4095) / 4096 * 4096));
    t->owns_flat_ = false;  // freed in the destructor via free()
    t->shard_.push_back(nullptr);
    return t;
}

NgramTable::~NgramTable() {
    if (!flat_) return;
    if (owns_flat_) ::munmap(const_cast<uint8_t *>(shard_[0]), flat_bytes_ + (2u << 20));
    else std::free(flat_);
}

void NgramTable::gather(const uint32_t *rows, size_t n, uint8_t *out, int threads) const {
    const size_t rb = size_t(rb_);
    auto body = [&](size_t b, size_t e) {
        constexpr size_t D = 24;  // prefetch distance (rows)
        for (size_t i = b; i < e; ++i) {
            if (i + D < e) {
                const uint8_t *q = row(rows[i + D]);
                for (size_t o = 0; o < rb; o += 64) __builtin_prefetch(q + o, 0, 0);
                __builtin_prefetch(q + rb - 1, 0, 0);
            }
            std::memcpy(out + i * rb, row(rows[i]), rb);
        }
    };
    if (threads <= 1 || n < 512) return body(0, n);
    const size_t per = (n + size_t(threads) - 1) / size_t(threads);
    Pool::get().run(threads, [&](int t) {
        const size_t b = size_t(t) * per, e = std::min(n, b + per);
        if (b < e) body(b, e);
    });
}

// ------------------------------------------------------------------------------------------------ host facade
void NgramHost::hash_rows(const PleSeqState &st0, const int32_t *tok, size_t n, uint32_t *rows) const {
    PleSeqState st = st0;
    int32_t ctx[PleSeqState::kMaxCtx + 1];
    for (size_t i = 0; i < n; ++i) {
        st.ctx(hash_.eos, ctx);
        hash_.rows_at(tok[i], ctx, rows + i * size_t(hash_.nheads));
        st.advance(tok + i, 1);
    }
}

void NgramHost::stage(PleSeqState &st, const int32_t *tok, size_t n, uint8_t *out, bool commit, int threads) const {
    std::vector<uint32_t> rows(n * size_t(hash_.nheads));
    hash_rows(st, tok, n, rows.data());
    table_->gather(rows.data(), rows.size(), out, threads);
    if (commit) st.advance(tok, n);
}

static float e4m3_to_f(uint8_t v) {  // OCP e4m3fn
    const int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
    float f;
    if (e == 0) f = float(m) / 8.f / 64.f;  // subnormal: m/8 * 2^-6
    else if (e == 15 && m == 7) f = __builtin_nanf("");
    else f = (1.f + float(m) / 8.f) * float(1 << e) / 128.f;  // 2^(e-7)
    return s ? -f : f;
}
void NgramHost::dequant(const uint8_t *staged, size_t n_tokens, float *out) const {
    const size_t n = n_tokens * token_bytes();
    for (size_t i = 0; i < n; ++i) out[i] = e4m3_to_f(staged[i]) * table_->scale();
}

// ------------------------------------------------------------------------------------------------ staging
uint8_t *HostCopier::alloc_pinned(size_t b) { return static_cast<uint8_t *>(std::aligned_alloc(4096, (b + 4095) / 4096 * 4096)); }
void HostCopier::free_pinned(uint8_t *p) { std::free(p); }
void HostCopier::h2d_async(void *dst, const void *src, size_t bytes, void *) { std::memcpy(dst, src, bytes); }

NgramStager::NgramStager(NgramHost &host, Copier &cp, int slots, int max_tokens, int gather_threads)
    : host_(host), cp_(cp), max_tokens_(max_tokens), threads_(gather_threads) {
    for (int i = 0; i < slots; ++i) {
        bufs_.push_back(cp.alloc_pinned(size_t(max_tokens) * host.token_bytes()));
        events_.push_back(nullptr);
        busy_.push_back(0);
        done_seq_.push_back(0);
        slot_seq_.push_back(0);
    }
    worker_ = std::thread([this] { run(); });
}
NgramStager::~NgramStager() {
    {
        std::lock_guard<std::mutex> l(m_);
        stop_ = true;
    }
    cv_.notify_all();
    worker_.join();
    for (size_t i = 0; i < bufs_.size(); ++i) {
        if (events_[i]) cp_.event_free(events_[i]);
        cp_.free_pinned(bufs_[i]);
    }
}

NgramStager::Ticket NgramStager::submit(PleSeqState &st, const int32_t *tok, int n, void *dst, void *stream, bool commit) {
    if (n > max_tokens_) throw std::runtime_error("NgramStager: too many tokens");
    std::unique_lock<std::mutex> l(m_);
    int slot = -1;
    for (;;) {
        for (size_t s = 0; s < bufs_.size(); ++s) {
            if (busy_[s]) continue;
            if (events_[s] && !cp_.event_done(events_[s])) continue;
            slot = int(s);
            break;
        }
        if (slot >= 0) break;
        cv_.wait_for(l, std::chrono::microseconds(200));
    }
    if (events_[size_t(slot)]) {
        cp_.event_free(events_[size_t(slot)]);
        events_[size_t(slot)] = nullptr;
    }
    busy_[size_t(slot)] = 1;
    Ticket t{slot, next_seq_++};
    Job j{slot, st, std::vector<int32_t>(tok, tok + n), dst, stream};
    j.st.conv.clear();  // conv bytes are not needed for hashing
    q_.push_back(std::move(j));
    q_.back().slot = slot;
    slot_seq_[size_t(slot)] = t.seq;
    if (commit) st.advance(tok, size_t(n));
    l.unlock();
    cv_.notify_all();
    return t;
}

void NgramStager::wait_enqueued(const Ticket &t) {
    std::unique_lock<std::mutex> l(m_);
    cv_.wait(l, [&] { return done_seq_[size_t(t.slot)] >= t.seq; });
}

void NgramStager::run() {
    for (;;) {
        Job j;
        {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [&] { return stop_ || !q_.empty(); });
            if (stop_ && q_.empty()) return;
            j = std::move(q_.front());
            q_.pop_front();
        }
        const double t0 = now_s();
        host_.stage(j.st, j.tok.data(), j.tok.size(), bufs_[size_t(j.slot)], false, threads_);
        cp_.h2d_async(j.dst, bufs_[size_t(j.slot)], j.tok.size() * host_.token_bytes(), j.stream);
        void *ev = cp_.event_record(j.stream);
        busy_s_.store(busy_s_.load() + (now_s() - t0));
        {
            std::lock_guard<std::mutex> l(m_);
            events_[size_t(j.slot)] = ev;
            busy_[size_t(j.slot)] = 0;
            done_seq_[size_t(j.slot)] = slot_seq_[size_t(j.slot)];
        }
        cv_.notify_all();
    }
}

}  // namespace behemoth::q4

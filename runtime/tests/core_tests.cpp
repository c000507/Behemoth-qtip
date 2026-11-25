#include "behemoth/cache.hpp"
#include "behemoth/checkpoint.hpp"
#include "behemoth/prefix_cache.hpp"
#include "behemoth/prefill.hpp"
#include "behemoth/protocol.hpp"
#include "behemoth/qtip.hpp"
#include "behemoth/sampling.hpp"
#include "behemoth/sorted_layout.hpp"
#include "behemoth/tuning.hpp"
#include "behemoth/worker.hpp"
#include "fixtures.hpp"
#include <filesystem>
#include <fstream>
#include <functional>
#include <tuple>
#include <iostream>
#include <unistd.h>

using namespace behemoth;
static int assertions = 0;
#define CHECK(x)                                                                                   \
    do {                                                                                           \
        ++assertions;                                                                              \
        if (!(x))                                                                                  \
            throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +      \
                                     ": " #x);                                                     \
    } while (false)
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    CHECK(caught);
}
static void numeric_tests() {
    for (int i = 0; i < 256; ++i) {
        auto b = uint8_t(i);
        float f = decode_e4m3(b);
        if ((b & 127) == 127)
            CHECK(std::isnan(f));
        else
            CHECK(encode_e4m3(f) == b);
    }
    CHECK(encode_e4m3(1000) == 126);
    CHECK(encode_e4m3(INFINITY) == 126);
    CHECK(encode_e4m3(-INFINITY) == 254);
    CHECK(encode_e4m3(std::numeric_limits<float>::max()) == 126);
    CHECK(encode_e4m3(-std::numeric_limits<float>::max()) == 254);
    CHECK(encode_e4m3(std::bit_cast<float>(0x7fc00000U)) == 127);
    CHECK(encode_e4m3(std::bit_cast<float>(0xffc00000U)) == 255);
    CHECK(decode_e4m3(126) == 448);
    CHECK(encode_e4m3(1 + 1.f / 16) == 56);
    CHECK(encode_e4m3(1 + 3.f / 16) == 58);
    CHECK(encode_e4m3(std::ldexp(1.f, -10)) == 0);
    CHECK(encode_e4m3(std::ldexp(3.f, -10)) == 2);
    // Brute-force nearest representable value is independent of exponent-based conversion.
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> uniform(-600, 600);
    for (int t = 0; t < 20000; ++t) {
        float x = uniform(rng), a = std::abs(x), best = INFINITY;
        int winner = 0;
        for (int i = 0; i < 127; ++i) {
            float e = std::abs(a - decode_e4m3(uint8_t(i)));
            if (e < best || (e == best && !(i & 1))) {
                best = e;
                winner = i;
            }
        }
        CHECK(encode_e4m3(x) == uint8_t(winner | (std::signbit(x) ? 128 : 0)));
    }
    CHECK(float(BFloat16(1.f)) == 1);
    CHECK(float(BFloat16(std::bit_cast<float>(0x3f808000U))) == 1);
    CHECK(float(BFloat16(std::bit_cast<float>(0x3f818000U))) == std::bit_cast<float>(0x3f820000U));
    CHECK(std::isnan(float(BFloat16(NAN))));
    CHECK(decode_checkpoint_f16(0x3c00) == 1);
    CHECK(decode_checkpoint_f16(1) == std::ldexp(1.f, -24));
    CHECK(decode_checkpoint_f16(0x7bff) == 65504);
    CHECK(std::isinf(decode_checkpoint_f16(0x7c00)));
    CHECK(std::isnan(decode_checkpoint_f16(0x7fff)));
    rejects([] {
        std::array<float, 1> x{NAN};
        quantize(x);
    });
    rejects([] { checked_mul(SIZE_MAX, 2); });
}
static void attention_tests() {
    for (int len : {1, 15, 16, 17, 31, 32, 33, 127, 129}) {
        auto f = test::fixture({len}, {{len - 1}});
        auto r = reference_attention(f.layout, f.data),
             split = reference_attention(f.layout, f.data, true, 32);
        auto unquant = reference_attention(f.layout, f.data, false),
             unsplit_unquant = reference_attention(f.layout, f.data, false, 32);
        CHECK(compare_attention(unquant.output, unsplit_unquant.output).max_abs < 1e-6);
        CHECK(compare_attention(r.output, r.output).pass);
        CHECK(compare_attention(split.output, split.output).pass);
        std::fill(f.data.q.begin(), f.data.q.end(), 0);
        for (auto &v : f.data.v)
            v = encode_e4m3(1);
        std::fill(f.data.v_scale.begin(), f.data.v_scale.end(), 1);
        auto constant = reference_attention(f.layout, f.data, true, 32);
        for (float x : constant.output)
            CHECK(x == 1.f);
        auto bad = f.layout;
        bad.positions[0] = len;
        rejects([&] { bad.validate(); });
    }
    auto f = test::fixture({33, 17}, {{0, 15, 16, 32}, {0, 16}}, 9);
    auto r = reference_attention(f.layout, f.data);
    auto changed = f;
    // Poison future values in request 0; its first query must be unchanged.
    for (int t = 1; t < 33; ++t)
        for (int h = 0; h < 4; ++h) {
            int page = f.layout.page_table[size_t(t / 16)];
            size_t loc = (size_t(page) * 4 + size_t(h)) * 16 + size_t(t % 16);
            std::fill_n(changed.data.v.begin() + std::ptrdiff_t(loc * 128), 128, encode_e4m3(448));
        }
    auto r2 = reference_attention(changed.layout, changed.data);
    CHECK(std::equal(r.output.begin(), r.output.begin() + 48 * 128, r2.output.begin()));
    auto full = test::fixture({17}, {{16}}, 17, 96);
    auto full_result = reference_attention(full.layout, full.data);
    for (int rank = 0; rank < 2; ++rank) {
        auto shard = full;
        auto &l = shard.layout;
        auto &d = shard.data;
        l.query_heads = 48;
        l.kv_heads = 4;
        d.q.assign(full.data.q.begin() + rank * 48 * 128,
                   full.data.q.begin() + (rank + 1) * 48 * 128);
        d.q_scale.assign(full.data.q_scale.begin() + rank * 48,
                         full.data.q_scale.begin() + (rank + 1) * 48);
        d.k.resize(size_t(l.physical_pages) * 4 * 16 * 128);
        d.v.resize(d.k.size());
        d.k_scale.resize(size_t(l.physical_pages) * 4 * 16);
        d.v_scale.resize(d.k_scale.size());
        for (int p = 0; p < l.physical_pages; ++p)
            for (int h = 0; h < 4; ++h)
                for (int t = 0; t < 16; ++t) {
                    size_t src = (size_t(p) * 8 + size_t(h + rank * 4)) * 16 + size_t(t),
                           dst = (size_t(p) * 4 + size_t(h)) * 16 + size_t(t);
                    std::copy_n(full.data.k.begin() + std::ptrdiff_t(src * 128), 128,
                                d.k.begin() + std::ptrdiff_t(dst * 128));
                    std::copy_n(full.data.v.begin() + std::ptrdiff_t(src * 128), 128,
                                d.v.begin() + std::ptrdiff_t(dst * 128));
                    d.k_scale[dst] = full.data.k_scale[src];
                    d.v_scale[dst] = full.data.v_scale[src];
                }
        auto got = reference_attention(l, d);
        CHECK(std::equal(got.output.begin(), got.output.end(),
                         full_result.output.begin() + rank * 48 * 128));
    }
    auto invalid = f.layout;
    invalid.page_table[1] = invalid.page_table[0];
    rejects([&] { invalid.validate(); });
    invalid = f.layout;
    invalid.query_offsets[1] = -1;
    rejects([&] { invalid.validate(); });
    invalid = f.layout;
    invalid.query_offsets[1] = 100;
    rejects([&] { invalid.validate(); });
    auto append = test::fixture({17}, {{15, 16}});
    std::vector<BFloat16> k(2 * 4 * 128, BFloat16(2)), v(k.size(), BFloat16(-3));
    reference_append(append.layout, append.data, k, v);
    for (int t : {15, 16})
        for (int h = 0; h < 4; ++h) {
            int p = append.layout.page_table[size_t(t / 16)];
            size_t i = (size_t(p) * 4 + size_t(h)) * 16 + size_t(t % 16);
            CHECK(std::abs(decode_e4m3(append.data.k[i * 128]) * append.data.k_scale[i] - 2) <
                  1e-5);
            CHECK(std::abs(decode_e4m3(append.data.v[i * 128]) * append.data.v_scale[i] + 3) <
                  1e-5);
        }
    auto corrupted = r.output;
    corrupted[0] += 1;
    CHECK(!compare_attention(corrupted, r.output).pass);
}
static void scheduler_tests() {
    PagePool pool(3);
    std::vector<int> a, b;
    CHECK(pool.grow(a, 17));
    CHECK(!pool.grow(b, 17));
    CHECK(b.empty());
    std::vector<int> duplicate{a[0], a[0]};
    rejects([&] { pool.release(duplicate); });
    CHECK(pool.free_pages() == 1);
    CHECK(pool.grow(b, 1));
    pool.release(a);
    pool.release(b);
    CHECK(pool.free_pages() == 3);
    CHECK(PagePool::bytes_per_page() == 1486848);
    rejects([] { PagePool::capacity_for_budget(1024, 1024, 1); });
    Scheduler s(4, 9, 5);
    std::vector<int> prompt(17, 7);
    std::vector<uint64_t> ids;
    for (int i = 0; i < 5; ++i)
        ids.push_back(s.submit(prompt, 19));
    int rounds = 0;
    while (s.pending() && ++rounds < 1000) {
        auto batch = s.schedule();
        CHECK(!batch.requests.empty());
        CHECK(batch.tokens <= 9);
        for (const auto &step : batch.requests)
            s.complete(step, step.sample ? 7 : -1);
    }
    CHECK(rounds < 1000);
    CHECK(s.free_pages() == 4);
    CHECK(s.preemptions() > 0);
    for (auto id : ids) {
        CHECK(s.request(id).generated == 19);
        s.erase(id);
    }
    auto id = s.submit(std::vector<int>{1}, 1);
    s.cancel(id);
    CHECK(s.request(id).reason == "cancelled");
    s.erase(id);
    rejects([&] { s.submit(std::vector<int>(65, 1), 1); });
    rejects([&] { s.submit(std::vector<int>{-1}, 1); });
    Scheduler r(4, 1, 1);
    auto r1 = r.submit(std::vector<int>{1}, 3), r2 = r.submit(std::vector<int>{1}, 3);
    auto step = r.schedule();
    CHECK(step.requests.size() == 1);
    rejects([&] { r.schedule(); });
    r.complete(step.requests[0], 2);
    for (int i = 0; i < 20 && r.pending(); ++i) {
        auto bch = r.schedule();
        for (auto x : bch.requests)
            r.complete(x, x.sample ? 2 : -1);
    }
    CHECK(r.request(r1).done && r.request(r2).done);
}
// Decode-first step composition (SchedulerPolicy): mixed-step prefill cap, decode-only
// interleaving, FIFO prefill order, request cap, full chunks without decodes.
static void scheduler_policy_tests() {
    auto finish_step = [](Scheduler &s, const ScheduledBatch &b) {
        for (const auto &x : b.requests)
            s.complete(x, x.sample ? 5 : -1);
    };
    auto prefill_tokens = [](const Scheduler &s, const ScheduledBatch &b) {
        size_t n = 0;
        for (const auto &x : b.requests)
            if (!(s.request(x.id).cached > 0 && x.count == 1 && x.begin + 1 == s.request(x.id).history.size()))
                n += x.count;
        return n;
    };
    {
        // Cap: 2 decodes + a 1000-token prompt with budget 512 / chunk 512 / mixed cap 64.
        SchedulerPolicy p;
        p.mixed_prefill_tokens = 64;
        Scheduler s(1024, 512, 512, p);
        auto d1 = s.submit(std::vector<int>(3, 1), 100), d2 = s.submit(std::vector<int>(5, 1), 100);
        auto first = s.schedule(); // both prompts prefill (no decodes yet): full chunks
        CHECK(first.requests.size() == 2 && first.tokens == 8);
        finish_step(s, first);
        auto big = s.submit(std::vector<int>(1000, 1), 4);
        for (int i = 0; i < 4; ++i) {
            auto b = s.schedule();
            CHECK(b.requests.size() == 3);
            CHECK(b.requests[0].count == 1 && b.requests[1].count == 1); // decodes first
            CHECK(b.requests[2].id == big && b.requests[2].count == 64);
            CHECK(prefill_tokens(s, b) == 64 && b.tokens == 66);
            finish_step(s, b);
        }
        CHECK(s.request(big).cached == 256);
        s.cancel(d1);
        s.cancel(d2);
        auto alone = s.schedule(); // no decodes: full prefill chunk
        CHECK(alone.requests.size() == 1 && alone.requests[0].count == 512);
        finish_step(s, alone);
        CHECK(s.request(big).cached == 768);
    }
    {
        // Interval: prefill only every 3rd step while decoding; FIFO among queued prompts.
        SchedulerPolicy p;
        p.prefill_interval = 3;
        p.mixed_prefill_tokens = 100;
        Scheduler s(1024, 512, 64, p);
        auto d = s.submit(std::vector<int>(2, 1), 1000);
        finish_step(s, s.schedule());
        auto a = s.submit(std::vector<int>(300, 1), 2), b = s.submit(std::vector<int>(300, 1), 2);
        std::vector<size_t> pattern;
        for (int i = 0; i < 9; ++i) {
            auto bt = s.schedule();
            CHECK(bt.requests.size() >= 1 && bt.requests[0].id == d && bt.requests[0].count == 1);
            pattern.push_back(prefill_tokens(s, bt));
            if (bt.requests.size() > 1) {
                CHECK(bt.requests[1].id == a); // older prompt first
                CHECK(bt.requests[1].count == 64);
            }
            if (bt.requests.size() > 2)
                CHECK(bt.requests[2].id == b && bt.requests[2].count == 36); // cap 100
            finish_step(s, bt);
        }
        // first mixed step prefills at once, then two decode-only steps per prefill step
        CHECK((pattern == std::vector<size_t>{100, 0, 0, 100, 0, 0, 100, 0, 0}));
    }
    {
        // Request cap bounds sampled rows; default policy keeps the old behavior.
        SchedulerPolicy p;
        p.max_requests = 3;
        Scheduler s(1024, 64, 16, p);
        for (int i = 0; i < 5; ++i)
            s.submit(std::vector<int>(4, 1), 2);
        auto b = s.schedule();
        CHECK(b.requests.size() == 3 && b.tokens == 12);
        Scheduler legacy(1024, 1024, 256);
        auto l1 = legacy.submit(std::vector<int>(2, 1), 10);
        finish_step(legacy, legacy.schedule());
        legacy.submit(std::vector<int>(2000, 1), 1);
        auto lb = legacy.schedule();
        CHECK(lb.requests.size() == 2 && lb.requests[0].id == l1 && lb.tokens == 257);
        rejects([] { SchedulerPolicy bad; bad.prefill_interval = 0; Scheduler x(4, 4, 4, bad); });
    }
}

// Prefix cache index (PREFIX_CACHE_REPORT.md): longest-prefix matching, superseding/extension,
// page sharing, LRU slot eviction, the host page cap, leases, GPU tier, abandon.
static void prefix_cache_tests() {
    auto seq = [](size_t n, int base) {
        std::vector<int> v(n);
        for (size_t i = 0; i < n; ++i)
            v[i] = base + int(i % 1000);
        return v;
    };
    auto cat = [](std::vector<int> a, const std::vector<int> &b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    {
        PrefixCache c({4, 1000, 16, true});
        std::vector<int> release;
        auto a = seq(100, 1);
        CHECK(!c.lookup(a));
        CHECK(c.stats().misses == 1);
        auto plan = c.insert(a, 0, nullptr, release);
        CHECK(plan.slot && plan.first_page == 0 && plan.slot->host.size() == 7);
        CHECK(!plan.slot->ready && c.slots() == 1 && c.host_pages_used() == 7);
        // a request may match the slot while its save is still in flight
        auto early = c.lookup(cat(a, seq(5, 5000)));
        CHECK(early && early->tokens == 100 && !early->slot->ready);
        c.release(*early);
        std::vector<int> gpu{10, 11, 12, 13, 14, 15, 16, 17};
        c.saved(plan, gpu, release);
        CHECK(plan.slot->ready && plan.slot->gpu.size() == 7);
        CHECK(release == std::vector<int>{17}); // pages beyond ceil(100/16)
        CHECK(c.gpu_pages() == 7);
        release.clear();
        // longest common prefix, capped at prompt.size() - 1
        auto hit = c.lookup(cat(a, seq(20, 7000)));
        CHECK(hit && hit->tokens == 100 && hit->host.size() == 7);
        auto partial = c.lookup(cat(seq(50, 1), seq(30, 9000)));
        CHECK(partial && partial->tokens == 50 && partial->host.size() == 4);
        c.release(*partial);
        auto same = c.lookup(a);
        CHECK(same && same->tokens == 99);
        c.release(*same);
        CHECK(!c.lookup(cat(seq(10, 1), seq(90, 4000)))); // 10 < min_tokens
        // GPU-tier hit takes the resident pages over; the rest goes back to the pool
        auto taken = c.take_gpu(hit->slot, 7, release);
        CHECK(taken == (std::vector<int>{10, 11, 12, 13, 14, 15, 16}) && release.empty());
        CHECK(c.gpu_pages() == 0 && c.take_gpu(hit->slot, 7, release).empty());
        // next turn: a + reply extends the slot; pages fully inside the restored 100 tokens
        // (6 of them) are shared, the partial 7th and the new ones are copied
        auto b = cat(a, seq(30, 3000));
        auto plan_b = c.insert(b, 0, &*hit, release);
        CHECK(plan_b.slot && plan_b.first_page == 6 && plan_b.slot->host.size() == 9);
        CHECK(c.slots() == 1 && !plan.slot->indexed); // a superseded
        for (int k = 0; k < 6; ++k)
            CHECK(plan_b.slot->host[size_t(k)] == plan.slot->host[size_t(k)]);
        CHECK(c.host_pages_used() == 10); // 9 + a's partial page held by the lease
        c.release(*hit);
        CHECK(c.host_pages_used() == 9);
        c.saved(plan_b, {20, 21, 22, 23, 24, 25, 26, 27, 28}, release);
        // a shorter or equal sequence is already covered
        CHECK(!c.insert(seq(80, 1), 0, nullptr, release).slot && c.stats().covered == 1);
        // shared system prompt: two conversations, a third one matches the common part
        auto sys = seq(64, 20000);
        auto p1 = c.insert(cat(sys, seq(40, 1)), 0, nullptr, release);
        auto p2 = c.insert(cat(sys, seq(40, 500)), 0, nullptr, release);
        CHECK(p1.slot && p2.slot && c.slots() == 3);
        c.saved(p1, {}, release);
        c.saved(p2, {}, release);
        auto third = c.lookup(cat(sys, seq(40, 900)));
        CHECK(third && third->tokens == 64 && third->slot == p2.slot); // tie: most recent
        c.release(*third);
        // slot limit 4: inserting two more evicts the least recently used slot (b: touched by
        // the covered insert before p1/p2 were inserted)
        auto q1 = c.insert(seq(32, 30000), 0, nullptr, release);
        c.saved(q1, {}, release);
        CHECK(c.slots() == 4 && c.stats().evictions == 0);
        auto q2 = c.insert(seq(32, 31000), 0, nullptr, release);
        c.saved(q2, {}, release);
        CHECK(c.slots() == 4 && c.stats().evictions == 1 && !plan_b.slot->indexed);
        CHECK(c.cached_tokens() == 104 + 104 + 32 + 32);
        // abandon drops a slot
        auto q3 = c.insert(seq(48, 32000), 0, nullptr, release);
        c.abandon(q3);
        CHECK(q3.slot->failed && !q3.slot->indexed);
        CHECK(!c.lookup(seq(48, 32000)));
    }
    {
        // host page cap: 20 pages, 7-page sequences -> the third evicts the oldest; a lease
        // keeps evicted pages alive (still counted) until released
        PrefixCache c({10, 20, 16, false});
        std::vector<int> release;
        auto s1 = c.insert(seq(112, 1), 0, nullptr, release);
        c.saved(s1, {1, 2, 3, 4, 5, 6, 7}, release);
        CHECK(release.size() == 7); // no GPU tier
        auto lease = c.lookup(cat(seq(112, 1), seq(3, 7777)));
        CHECK(lease && lease->tokens == 112);
        auto s2 = c.insert(seq(112, 2000), 0, nullptr, release);
        c.saved(s2, {}, release);
        CHECK(c.host_pages_used() == 14 && c.host_high_water() == 14);
        auto s3 = c.insert(seq(112, 4000), 0, nullptr, release);
        // 6 pages left under the cap; evicting s1 frees nothing (its pages are leased), so s2
        // is evicted as well
        CHECK(s3.slot && c.stats().evictions == 2 && !s1.slot->indexed && !s2.slot->indexed);
        CHECK(c.host_pages_used() == 14 && c.host_high_water() == 20);
        c.saved(s3, {}, release);
        c.release(*lease);
        CHECK(c.host_pages_used() == 7 * (c.slots()));
        // a sequence larger than the cap is skipped without evicting anything
        CHECK(!c.insert(seq(400, 9000), 0, nullptr, release).slot && c.stats().skipped == 1);
        CHECK(c.slots() == 1 && c.stats().evictions == 2);
    }
    {
        // reclaim: GPU tiers released least recently used first
        PrefixCache c({10, 100, 16, true});
        std::vector<int> release;
        auto a = c.insert(seq(32, 1), 0, nullptr, release);
        c.saved(a, {1, 2}, release);
        auto b = c.insert(seq(32, 500), 0, nullptr, release);
        c.saved(b, {3, 4}, release);
        auto touch = c.lookup(cat(seq(32, 1), seq(1, 7000)));
        c.release(*touch);
        CHECK(c.reclaim_gpu(1, release) == 2 && release == (std::vector<int>{3, 4}));
        CHECK(c.gpu_pages() == 2 && a.slot->gpu.size() == 2);
    }
    {
        // next turn of a conversation: the previous reply is re-tokenized differently, so only
        // the slot's prompt part matches; the new sequence replaces the slot (no second slot),
        // while a match ending inside the prompt (shared system prompt) keeps it
        PrefixCache c({10, 100, 16, true});
        std::vector<int> release;
        auto prompt = seq(100, 1);
        auto t1 = c.insert(cat(prompt, seq(20, 5000)), 100, nullptr, release);
        c.saved(t1, {}, release);
        auto sys_hit = c.lookup(cat(seq(70, 1), seq(50, 8000)));
        CHECK(sys_hit && sys_hit->tokens == 70);
        auto other = c.insert(cat(seq(70, 1), seq(60, 8000)), 120, &*sys_hit, release);
        c.release(*sys_hit);
        c.saved(other, {}, release);
        CHECK(c.slots() == 2 && t1.slot->indexed && other.first_page == 4);
        auto next = cat(cat(prompt, seq(25, 6000)), seq(10, 7000));
        auto hit = c.lookup(next);
        CHECK(hit && hit->slot == t1.slot && hit->tokens == 100);
        auto t2 = c.insert(cat(next, seq(15, 9000)), next.size(), &*hit, release);
        c.release(*hit);
        CHECK(t2.slot && !t1.slot->indexed && other.slot->indexed && c.slots() == 2);
        CHECK(t2.first_page == 6 && t2.slot->prompt == next.size());
    }
    {
        PrefixCache off({0, 100, 16, true});
        std::vector<int> release;
        CHECK(!off.insert(seq(100, 1), 0, nullptr, release).slot && !off.lookup(seq(100, 1)));
    }
}
// Resume-point mode (Qwen3.5 hybrid models: KV prefix + DeltaNet state snapshots).
static void prefix_cache_points_tests() {
    auto seq = [](size_t n, int base) {
        std::vector<int> v(n);
        for (size_t i = 0; i < n; ++i)
            v[i] = base + int(i % 1000);
        return v;
    };
    auto cat = [](std::vector<int> a, const std::vector<int> &b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    auto head = [](const std::vector<int> &a, size_t n) { return std::vector<int>(a.begin(), a.begin() + long(n)); };
    PrefixCacheOptions o;
    o.slots = 8;
    o.host_pages = 1000;
    o.min_tokens = 64;
    o.page_tokens = 64;
    o.snapshots = 16;
    o.points_per_slot = 6;
    {
        PrefixCache c(o);
        std::vector<int> rel, rel_e;
        auto a = seq(1000, 1);
        rejects([&] { c.insert(a, 0, nullptr, rel); }); // KV-only insert is not valid here
        const std::vector<size_t> pa{256, 512, 1000};
        auto plan = c.insert_points(a, nullptr, pa, rel);
        CHECK(plan.slot && plan.first_page == 0 && plan.slot->host.size() == 16 && plan.new_points.size() == 3);
        CHECK(plan.slot->points.size() == 3 && !plan.slot->ready && c.snaps_used() == 3);
        CHECK(!c.snap_ready(plan.new_points[0].snap));
        const std::vector<int> ent{5, 6, 7};
        c.saved_points(plan, ent, rel, rel_e);
        CHECK(plan.slot->ready && rel_e.empty() && c.snap_gpu_count() == 3);
        CHECK(c.snap_gpu(plan.slot->points[2].snap) == 7 && c.snap_ready(plan.slot->points[2].snap));
        // next turn: resumes at the deepest point; a match inside resumes at the point below it
        auto hit = c.lookup(cat(a, seq(50, 5000)));
        CHECK(hit && hit->tokens == 1000 && hit->point.pos == 1000 && hit->host.size() == 16);
        auto mid = c.lookup(cat(head(a, 700), seq(40, 8000)));
        CHECK(mid && mid->tokens == 512 && mid->point.pos == 512 && mid->host.size() == 8);
        c.release(*mid);
        auto same = c.lookup(a); // capped at prompt - 1: the point at 1000 is not usable
        CHECK(same && same->tokens == 512);
        c.release(*same);
        CHECK(!c.lookup(cat(head(a, 200), seq(40, 8000)))); // no point <= 200
        CHECK(c.longest_prefix(cat(head(a, 200), seq(40, 8000))) == 200);
        // GPU-tier pages attach once the sequence ended
        c.attach_gpu(plan.slot, {40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57}, rel);
        CHECK(c.gpu_pages() == 16 && rel == (std::vector<int>{56, 57}));
        rel.clear();
        auto taken = c.take_gpu(hit->slot, 16, rel);
        CHECK(taken.size() == 16 && taken[0] == 40 && c.gpu_pages() == 0);
        // next turn supersedes the slot, inherits its points, copies only the new point and the
        // pages from the partial page on
        auto b = cat(a, seq(300, 3000));
        const std::vector<size_t> pb{1300};
        auto plan_b = c.insert_points(b, &*hit, pb, rel);
        CHECK(plan_b.slot && !plan.slot->indexed && c.slots() == 1);
        CHECK(plan_b.first_page == 15 && plan_b.slot->host.size() == 21 && plan_b.new_points.size() == 1);
        CHECK(plan_b.slot->points.size() == 4 && plan_b.slot->points[3].pos == 1300);
        CHECK(plan_b.slot->points[0].snap == plan.slot->points[0].snap); // shared, not copied
        c.release(*hit);
        c.saved_points(plan_b, std::vector<int>{8}, rel, rel_e);
        CHECK(c.snaps_used() == 4 && c.snap_gpu_count() == 4);
        // covered: the same prompt again
        CHECK(!c.insert_points(b, nullptr, pb, rel).slot && c.stats().covered == 1);
        // another conversation sharing 600 tokens, prefilled cold: points at the same positions
        // with the same tokens share the snapshots
        auto cc = cat(head(a, 600), seq(500, 9000));
        const std::vector<size_t> pc{256, 512, 1100};
        auto plan_c = c.insert_points(cc, nullptr, pc, rel);
        CHECK(plan_c.slot && plan_c.new_points.size() == 1 && plan_c.new_points[0].pos == 1100);
        CHECK(plan_c.slot->points.size() == 3 && c.slots() == 2 && plan_b.slot->indexed);
        c.saved_points(plan_c, std::vector<int>{-1}, rel, rel_e);
        // trim: shallowest 4 + deepest 2
        auto d = seq(2000, 20000);
        const std::vector<size_t> pd{64, 128, 192, 256, 320, 400, 1500};
        auto plan_d = c.insert_points(d, nullptr, pd, rel);
        CHECK(plan_d.slot && plan_d.slot->points.size() == 6 && c.stats().trimmed_points == 1);
        CHECK(plan_d.slot->points[3].pos == 256 && plan_d.slot->points[4].pos == 400 &&
              plan_d.slot->tokens.size() == 1500);
        c.saved_points(plan_d, std::vector<int>{}, rel, rel_e);
        // device copies reclaimed LRU
        CHECK(c.reclaim_snap_gpu(1, rel_e) == 1 && rel_e.size() == 1 && c.snap_gpu_count() == 3);
    }
    {
        // snapshot buffer cap: 4 buffers, 2 points per sequence -> the third sequence evicts the
        // least recently used slot; device copies of freed snapshots are handed back
        PrefixCacheOptions q = o;
        q.snapshots = 4;
        PrefixCache c(q);
        std::vector<int> rel, rel_e;
        const std::vector<size_t> pts{100, 200};
        auto s1 = c.insert_points(seq(200, 1), nullptr, pts, rel);
        c.saved_points(s1, std::vector<int>{1, 2}, rel, rel_e);
        auto s2 = c.insert_points(seq(200, 5000), nullptr, pts, rel);
        c.saved_points(s2, std::vector<int>{3, 4}, rel, rel_e);
        CHECK(c.snaps_used() == 4 && rel_e.empty());
        auto s3 = c.insert_points(seq(200, 9000), nullptr, pts, rel);
        CHECK(s3.slot && !s1.slot->indexed && s2.slot->indexed && c.stats().evictions == 1);
        auto freed = c.take_released_entries();
        std::sort(freed.begin(), freed.end());
        CHECK(freed == (std::vector<int>{1, 2}));
        // a lease keeps its snapshot alive after the slot is evicted
        auto l2 = c.lookup(cat(seq(200, 5000), seq(10, 7)));
        CHECK(l2 && l2->point.pos == 200);
        c.abandon(s3);
        auto s4 = c.insert_points(seq(200, 11000), nullptr, pts, rel);
        CHECK(s4.slot && s2.slot->indexed && c.snaps_used() == 4);
        c.saved_points(s4, std::vector<int>{}, rel, rel_e);
        // full: evicting s2 frees only its unleased point, so s4 goes as well
        auto s5 = c.insert_points(seq(200, 13000), nullptr, pts, rel);
        CHECK(s5.slot && !s2.slot->indexed && !s4.slot->indexed && c.snaps_used() == 3);
        c.release(*l2);
        CHECK(c.snaps_used() == 2);
        c.saved_points(s5, std::vector<int>{}, rel, rel_e);
    }
}
// Scheduler hooks used by the prefix cache.
static void scheduler_restore_tests() {
    Scheduler s(16, 64, 64);
    s.set_retain_finished(true);
    auto id = s.submit(std::vector<int>(40, 3), 2);
    s.wait_restore(id);
    CHECK(s.schedule().requests.empty()); // waiting requests are not scheduled
    std::vector<int> pages;
    CHECK(s.allocate_pages(pages, 32) && pages.size() == 2 && s.free_pages() == 14);
    s.begin_restore(id, pages);
    rejects([&] { s.cancel(id); }); // copy in flight
    s.finish_restore(id, 30);
    CHECK(s.request(id).cached == 30 && s.request(id).restored == 30);
    auto b = s.schedule();
    CHECK(b.requests.size() == 1 && b.requests[0].begin == 30 && b.requests[0].count == 10);
    s.complete(b.requests[0], 5);
    auto d = s.schedule();
    CHECK(d.requests.size() == 1 && d.requests[0].count == 1);
    s.complete(d.requests[0], 5);
    CHECK(s.request(id).done && s.free_pages() == 13); // retained until taken
    auto kept = s.take_pages(id);
    CHECK(kept.size() == 3);
    s.erase(id);
    CHECK(s.free_pages() == 13);
    s.release_pages(kept);
    CHECK(s.free_pages() == 16);
    // full prefix restored: the remaining prompt token is a decode-shaped step
    auto full = s.submit(std::vector<int>(33, 3), 1);
    s.wait_restore(full);
    std::vector<int> fp;
    CHECK(s.allocate_pages(fp, 32));
    s.begin_restore(full, fp);
    s.finish_restore(full, 32);
    auto one = s.schedule();
    CHECK(one.requests.size() == 1 && one.requests[0].count == 1 && one.requests[0].sample);
    s.complete(one.requests[0], 9);
    auto fk = s.take_pages(full);
    s.erase(full);
    s.release_pages(fk);
    // abort: pages go back, request prefills from scratch
    auto ab = s.submit(std::vector<int>(20, 3), 1);
    s.wait_restore(ab);
    std::vector<int> ap;
    CHECK(s.allocate_pages(ap, 16));
    s.begin_restore(ab, ap);
    s.abort_restore(ab);
    CHECK(s.free_pages() == 16 && s.request(ab).cached == 0);
    auto abs = s.schedule();
    CHECK(abs.requests.size() == 1 && abs.requests[0].begin == 0 && abs.requests[0].count == 20);
    s.complete(abs.requests[0], 9);
    auto apk = s.take_pages(ab);
    s.erase(ab);
    s.release_pages(apk);
    // reclaim hook: cache-held pages are returned before anything is preempted
    std::vector<int> held;
    CHECK(s.allocate_pages(held, 16 * 16) && s.free_pages() == 0);
    size_t asked = 0;
    s.set_reclaim([&](size_t need) {
        asked = need;
        std::vector<int> give(held.end() - 4, held.end());
        held.resize(held.size() - 4);
        return give;
    });
    auto r = s.submit(std::vector<int>(40, 3), 1);
    auto rb = s.schedule();
    CHECK(rb.requests.size() == 1 && rb.requests[0].id == r && asked == 3 && s.preemptions() == 0);
}
static void reasoning_tests() {
    struct Example { std::string input, content, reasoning; };
    const std::vector<Example> cases = {
        {"plain answer", "plain answer", ""},
        {"<think>plan</think>answer", "answer", "plan"},
        {"<think>first</think>answer<think>again</think>tail", "answertail", "firstagain"},
        {"prefix<think>a<think>b</think>c</think>suffix", "prefixsuffix", "abc"},
        {"<think></think>done", "done", ""},
        {"<think>unfinished", "", "unfinished"},
        {"answer<think>reopened", "answer", "reopened"},
        {"<think>unfinished </thi", "", "unfinished </thi"},
        {"literal <thi", "literal <thi", ""},
        {"stray </think> tag", "stray </think> tag", ""},
        {"&lt;think&gt;quoted", "&lt;think&gt;quoted", ""},
        {"<think>\xe2\x82\xac</think>\xf0\x9f\x98\x80", "\xf0\x9f\x98\x80", "\xe2\x82\xac"},
    };
    for (const auto &c : cases) {
        // Every possible two-piece boundary, including inside either marker.
        for (size_t split = 0; split <= c.input.size(); ++split) {
            ReasoningStream stream;
            std::string content, reasoning;
            auto consume = [&](const auto &parts) {
                for (const auto &part : parts) (part.reasoning ? reasoning : content) += part.text;
            };
            consume(stream.append(std::string_view(c.input).substr(0, split)));
            consume(stream.append(std::string_view(c.input).substr(split)));
            consume(stream.append("", true));
            CHECK(content == c.content && reasoning == c.reasoning);
            CHECK(stream.append("ignored after finish", true).empty());
        }
        // Same production order: UTF-8/stop handling, then reasoning routing.
        TextStream text;
        ReasoningStream stream;
        std::string content, reasoning;
        auto consume = [&](const auto &parts) {
            for (const auto &part : parts) (part.reasoning ? reasoning : content) += part.text;
        };
        for (char ch : c.input) consume(stream.append(text.append(std::string_view(&ch, 1))));
        consume(stream.append(text.append("", true), true));
        CHECK(content == c.content && reasoning == c.reasoning);
    }
    ReasoningStream ordered;
    auto parts = ordered.append("a<think>b</think>c<think>d</think>e", true);
    CHECK(parts.size() == 5);
    for (size_t i = 0; i < parts.size(); ++i) {
        CHECK(parts[i].reasoning == bool(i % 2));
        CHECK(parts[i].text == std::string(1, char('a' + i)));
    }
    for (bool inside : {false, true}) {
        TextStream text({"STOP"});
        ReasoningStream reasoning;
        std::string answer, thoughts;
        auto consume = [&](const auto &parts) {
            for (const auto &p : parts) (p.reasoning ? thoughts : answer) += p.text;
        };
        consume(reasoning.append(text.append(inside ? "<think>plan ST" : "<think>plan</think>answer ST")));
        consume(reasoning.append(text.append("OP trailing text")));
        CHECK(text.stopped());
        consume(reasoning.append(text.append("", true), true));
        CHECK(thoughts == (inside ? "plan " : "plan"));
        CHECK(answer == (inside ? "" : "answer "));
    }
}
// Default fast path (unsorted CDF walk): valid ids, argmax for a dominant logit, and the empirical
// distribution of a 3-way choice within a few percent of softmax (seeded, deterministic).
static void fast_sampler_tests_impl() {
    std::vector<float> x(32768, -30.f);
    x[1234] = 10.f;
    SamplingOptions p;
    p.temperature = .7f;
    std::mt19937_64 rng(7);
    for (int i = 0; i < 50; ++i)
        CHECK(sample_logits(x, p, rng) == 1234);
    std::vector<float> y(513, -1e9f);
    y[5] = 0.f;
    y[100] = float(std::log(2.0));
    y[512] = float(std::log(4.0));
    p.temperature = 1.f;
    std::array<int, 3> counts{};
    for (int i = 0; i < 20000; ++i) {
        const int t = sample_logits(y, p, rng);
        CHECK(t == 5 || t == 100 || t == 512);
        counts[size_t(t == 5 ? 0 : t == 100 ? 1 : 2)]++;
    }
    CHECK(std::abs(counts[0] / 20000. - 1 / 7.) < .015);
    CHECK(std::abs(counts[1] / 20000. - 2 / 7.) < .015);
    CHECK(std::abs(counts[2] / 20000. - 4 / 7.) < .015);
    // split-vocabulary form agrees with the contiguous form for the same seed
    std::span<const float> low(y.data(), 256), high(y.data() + 256, 257);
    std::mt19937_64 a(3), b(3);
    for (int i = 0; i < 100; ++i)
        CHECK(sample_logits(y, p, a) == sample_logits(low, high, p, b));
}
static void sampling_tests() {
    std::thread::id worker_id;
    {
        RankWorker worker;
        auto first = worker.submit([&] { worker_id = std::this_thread::get_id(); });
        first.get();
        for (int i = 0; i < 10; ++i)
            worker.submit([&] { CHECK(worker_id == std::this_thread::get_id()); }).get();
        auto failed = worker.submit([] { throw std::runtime_error("test task failure"); });
        rejects([&] { failed.get(); });
        worker.submit([&] { CHECK(worker_id == std::this_thread::get_id()); }).get();
    }
    int completed = 0;
    {
        RankWorker worker;
        for (int i = 0; i < 10; ++i)
            (void)worker.submit([&] { ++completed; });
    }
    CHECK(completed == 10);
    std::mt19937_64 r(7), r2(7);
    std::array<float, 4> x{1, 3, 2, 0};
    CHECK(sample_logits(x, {}, r) == 1);
    SamplingOptions p;
    p.temperature = 1;
    p.top_k = 2;
    p.top_p = .8f;
    for (int i = 0; i < 100; ++i)
        CHECK(sample_logits(x, p, r) == sample_logits(x, p, r2));
    rejects([&] {
        auto bad = p;
        bad.top_p = NAN;
        sample_logits(x, bad, r);
    });
    TextStream text({"STOP"});
    CHECK(text.append("hello ST") == "hello ");
    CHECK(text.append("OPmore").empty());
    CHECK(text.stopped());
    TextStream utf;
    CHECK(utf.append("\xe2").empty());
    CHECK(utf.append("\x82").empty());
    CHECK(utf.append("\xac!") == "\xe2\x82\xac!");
    TextStream broken;
    CHECK(broken.append("\xe2").empty());
    CHECK(broken.append("", true) == "\xef\xbf\xbd");
    TextStream invalid;
    CHECK(invalid.append("\x80!") == "\xef\xbf\xbd!");
    auto request = parse_chat({{"messages",
                                {{{"role", "system"}, {"content", "S"}},
                                 {{"role", "user"}, {"content", "U"}},
                                 {{"role", "assistant"}, {"content", "A"}}}},
                               {"max_tokens", 7}});
    CHECK(request.rendered == "<s>[SYSTEM_PROMPT] S[/SYSTEM_PROMPT][INST] U[/INST] A</s>");
    CHECK(request.max_new == 7);
    rejects([] { parse_chat({{"messages", nlohmann::json::array()}}); });
    rejects([] { parse_chat({{"messages", {{{"role", "tool"}, {"content", "x"}}}}}); });
    rejects([] {
        parse_chat({{"messages", {{{"role", "user"}, {"content", "x"}}}}, {"max_tokens", -1}});
    });
}
// Reference: the pre-PERF_ROUND3 sampler (fresh vectors, full-vocab
// std::sort per call). The rewritten sampler must draw IDENTICAL tokens
// for the same RNG stream, including temperature/top-k/top-p paths.
static int reference_sample_logits(std::span<const float> logits, const SamplingOptions &p,
                                   std::mt19937_64 &rng) {
    validate_sampling(p);
    if (logits.empty())
        throw std::invalid_argument("Empty logits");
    for (float v : logits)
        if (!std::isfinite(v))
            throw std::runtime_error("Nonfinite model logits");
    if (p.temperature == 0)
        return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::vector<size_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    if (p.top_k > 0 && size_t(p.top_k) < order.size())
        order.resize(size_t(p.top_k));
    std::vector<double> probabilities;
    double total = 0;
    for (size_t i : order) {
        double v = std::exp((double(logits[i]) - double(logits[order[0]])) / p.temperature);
        probabilities.push_back(v);
        total += v;
    }
    double cumulative = 0;
    size_t keep = 0;
    do {
        cumulative += probabilities[keep++];
    } while (keep < order.size() && cumulative < p.top_p * total);
    probabilities.resize(keep);
    std::discrete_distribution<size_t> dist(probabilities.begin(), probabilities.end());
    return int(order[dist(rng)]);
}
static void sampler_equivalence_tests() {
    std::mt19937_64 logits_rng(20261026);
    auto make = [&](size_t n, int flavor) {
        std::vector<float> x(n);
        std::uniform_real_distribution<float> u(-20.f, 20.f);
        for (float &v : x)
            switch (flavor) {
            case 1: // heavy ties: quantise to half-integers
                v = std::round(u(logits_rng) * 2) / 2;
                break;
            case 2: // sharp distribution with outliers
                v = u(logits_rng) * .01f;
                break;
            default:
                v = u(logits_rng);
            }
        if (flavor == 2 && n > 8)
            for (int i : {0, 3, 7})
                x[size_t(i)] += 25.f + float(i);
        return x;
    };
    size_t checked = 0;
    for (int flavor : {0, 1, 2})
        for (double temperature : {0., .7, 1.})
            for (int top_k : {0, 1, 2, 40, 1000, 32768})
                for (double top_p : {.05, .5, .9, 1.}) {
                    SamplingOptions p;
                    p.temperature = float(temperature);
                    p.top_k = top_k;
                    p.top_p = float(top_p);
                    for (size_t n : {size_t(513), size_t(32768)}) {
                        auto logits = make(n, flavor);
                        // Split-vocabulary form: rank halves in device order.
                        size_t half = n / 2;
                        std::span<const float> low(logits.data(), half),
                            high(logits.data() + half, n - half);
                        for (uint64_t seed : {1u, 42u}) {
                            std::mt19937_64 reference(seed), rewritten(seed), split(seed);
                            for (int draw = 0; draw < 3; ++draw) {
                                int a = reference_sample_logits(logits, p, reference);
                                int b = sample_logits(logits, p, rewritten);
                                int c = sample_logits(low, high, p, split);
                                CHECK(a == b);
                                CHECK(a == c);
                                ++checked;
                            }
                        }
                    }
                }
    CHECK(checked == 3 * 3 * 6 * 4 * 2 * 2 * 3);
}
static void tuning_tests() {
    // Identical selection reports must compare equal before serialization.
    nlohmann::json report = {{"blas_ms", timing_json(NAN)},
                             {"candidates",
                              {{{"mode", "unused"}, {"ms", timing_json(NAN)}},
                               {{"mode", "measured"}, {"ms", timing_json(.125)}}}}};
    const auto copy = report;
    CHECK(report["blas_ms"].is_null());
    CHECK(report["candidates"][0]["ms"].is_null());
    CHECK(report["candidates"][1]["ms"].is_number_float());
    CHECK(report["candidates"][1]["ms"] == .125);
    CHECK(report == report);
    CHECK(report == copy);
    CHECK(report == nlohmann::json::parse(report.dump()));
    CHECK(timing_json(INFINITY).is_null());
    CHECK(timing_json(-INFINITY).is_null());
    CHECK(timing_median({3, 1, 2}) == 2);
    CHECK(timing_median({4, 1, 2, 3}) == 2.5);
    rejects([] { timing_median({}); });
    rejects([] { timing_median({1, NAN}); });
    rejects([] { tune_candidates(0, [](size_t) { return 1.; }); });
    rejects([] { tune_candidates(2, [](size_t) { return 0.; }); });
    rejects([] { tune_candidates(2, [](size_t) { return INFINITY; }); });
    CHECK(tune_candidates(1, [](size_t) { return .4; }).selected == 0);
    // A one-percent nominal win must not churn the stable incumbent.
    CHECK(tune_candidates(2, [](size_t c) { return c ? .99 : 1.; }).selected == 0);
    CHECK(tune_candidates(2, [](size_t c) { return c ? .95 : 1.; }).selected == 1);
    for (int outlier_position = 0; outlier_position < 26; ++outlier_position) {
        int calls = 0;
        auto choice = tune_candidates(2, [&](size_t c) {
            const int index = calls++;
            // Simulate a warming GPU and one unrelated scheduling stall.
            const double clock = 1.6 - .008 * index;
            return (c ? .80 : 1.) * clock * (index == outlier_position ? 12. : 1.);
        });
        CHECK(choice.selected == 1);
    }
    int calls = 0;
    auto drift = tune_candidates(2, [&](size_t c) { return (c ? .75 : 1.) + .03 * calls++; });
    CHECK(drift.selected == 1);
    // A wider set must still reject isolated lucky/unlucky measurements.
    calls = 0;
    auto wide = tune_candidates(17, [&](size_t c) {
        const int index = calls++;
        const double nominal = c == 11 ? .4 : .8 + .017 * double(c);
        return nominal * (1.8 - .002 * index) * (index % 23 == 4 ? 8. : 1.);
    });
    CHECK(wide.selected == 11);
}
static void checkpoint_tests() {
    HostProjection matrix;
    matrix.in = 35 * 8;
    matrix.out = 67;
    matrix.codes.resize(size_t(35 * 67));
    for (size_t i = 0; i < matrix.codes.size(); ++i)
        matrix.codes[i] = uint16_t(i * 29);
    matrix.codes[0] = 65535;
    auto transposed = group_major_codes(matrix);
    CHECK(transposed.size() == matrix.codes.size());
    for (size_t o = 0; o < 67; ++o)
        for (size_t g = 0; g < 35; ++g)
            CHECK(transposed[g * 67 + o] == matrix.codes[o * 35 + g]);
    CHECK(parse_code_layout("row-major") == CodeLayout::RowMajor);
    CHECK(parse_code_layout("group-major") == CodeLayout::GroupMajor);
    CHECK(parse_code_layout("sorted") == CodeLayout::Sorted);
    CHECK(parse_code_layout("lane") == CodeLayout::Lane);
    {
        // Codebook-major layouts round-trip exactly (tails in rows and groups,
        // clustered codes forcing gap escapes, several group tiles, drift limiter).
        std::mt19937 rng(5);
        for (auto [in, out, max_groups, drift] : std::vector<std::tuple<int, int, int, int>>{
                 {1032, 37, 2047, 0}, {4104, 129, 300, 0}, {2048, 64, 2047, 1000}, {128, 16, 2047, 0}}) {
            HostProjection q;
            q.in = in;
            q.out = out;
            q.codes.resize(size_t(out) * size_t(in / 8));
            for (size_t i = 0; i < q.codes.size(); ++i)
                q.codes[i] = i % 7 ? uint16_t(rng()) : uint16_t(rng() % 300 + 60000);
            q.codes[0] = 0;
            q.codes[1] = 65535;
            auto lane = lane_layout(in, out, q.codes.data(), max_groups, drift);
            std::vector<uint16_t> back;
            CHECK(lane_layout_decode(lane, in, out, back));
            CHECK(back == q.codes);
            CHECK(lane.entries == q.codes.size());
            CHECK(lane.group_tiles == (in / 8 + max_groups - 1) / max_groups);
            auto sorted = sorted_layout(in, out, q.codes.data(), sorted_rows_per_tile,
                                        sorted_groups_per_tile, sorted_default_delta_bits);
            CHECK(sorted_layout_decode(sorted, in, out, back));
            CHECK(back == q.codes);
        }
        rejects([] {
            uint16_t c[16]{};
            lane_layout(128, 1, c, 4096);
        });
    }
    rejects([] { parse_code_layout("invalid"); });
    auto bad_matrix = matrix;
    bad_matrix.codes.pop_back();
    rejects([&] { group_major_codes(bad_matrix); });
    auto path = std::filesystem::temp_directory_path() /
                ("behemoth-test-" + std::to_string(getpid()) + ".safetensors");
    auto write = [&](nlohmann::json h, std::vector<uint16_t> data) {
        std::string header = h.dump();
        uint64_t n = header.size();
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char *>(&n), 8);
        f.write(header.data(), std::streamsize(header.size()));
        f.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size() * 2));
    };
    write({{"weight", {{"dtype", "F16"}, {"shape", {2}}, {"data_offsets", {0, 4}}}},
           {"codes", {{"dtype", "I16"}, {"shape", {2}}, {"data_offsets", {4, 8}}}}},
          {0x3c00, 0xc000, 0xffff, 0x8000});
    {
        SafeTensorFile f(path);
        CHECK(f.value("weight", 0) == 1);
        CHECK(f.value("weight", 1) == -2);
        CHECK(f.code("codes", 0) == 65535);
        CHECK(f.code("codes", 1) == 32768);
        rejects([&] { f.value("weight", 2); });
    }
    write({{"w", {{"dtype", "F16"}, {"shape", {100}}, {"data_offsets", {0, 4}}}}}, {0, 0});
    rejects([&] { SafeTensorFile f(path); });
    std::filesystem::remove(path);
    HostProjection p;
    p.in = 8;
    p.out = 2;
    p.codes = {65535, 32768};
    p.codebook.assign(65536 * 8, encode_e4m3(1));
    p.row_scale = {2, 3};
    std::array<float, 8> input{1, 1, 1, 1, 1, 1, 1, 1};
    auto y = reference_projection(p, input);
    CHECK(std::abs(y[0] - 16) < 1e-4);
    CHECK(std::abs(y[1] - 24) < 1e-4);
}
static void fp8_checkpoint_tests() {
    namespace fs = std::filesystem;
    using json = nlohmann::json;
    const auto root = fs::temp_directory_path() / ("behemoth-fp8-" + std::to_string(getpid()));
    fs::create_directory(root);
    struct Cleanup { fs::path path; ~Cleanup() { fs::remove_all(path); } } cleanup{root};
    auto write_json = [&](const char *name, const json &j) { std::ofstream(root / name) << j; };
    const std::string base = "model.layers.0.self_attn.k_proj.";
    const size_t count = size_t(1024) * 12288;
    auto tensor = [&](const char *file, const std::string &name, const char *dtype,
                      const json &shape, const void *data, size_t bytes) {
        auto header = json({{name, {{"dtype", dtype}, {"shape", shape}, {"data_offsets", {0, bytes}}}}}).dump();
        uint64_t n = header.size();
        std::ofstream out(root / file, std::ios::binary);
        out.write(reinterpret_cast<const char *>(&n), 8);
        out.write(header.data(), std::streamsize(header.size()));
        out.write(static_cast<const char *>(data), std::streamsize(bytes));
    };
    std::vector<uint8_t> raw(count, encode_e4m3(1));
    std::vector<float> scales(1024, 2.f);
    tensor("weights.safetensors", base + "weight", "F8_E4M3", {1024, 12288}, raw.data(), raw.size());
    tensor("scales.safetensors", base + "weight_scale", "F32", {1024}, scales.data(), scales.size() * 4);
    json index = {{"weight_map", {{base + "weight", "weights.safetensors"},
                                  {base + "weight_scale", "scales.safetensors"}}}};
    json config = {{"hidden_size", 12288}, {"intermediate_size", 28672}, {"num_hidden_layers", 88},
        {"num_attention_heads", 96}, {"num_key_value_heads", 8}, {"head_dim", 128}, {"vocab_size", 32768},
        {"model_type", "llama"}, {"hidden_act", "silu"}, {"tie_word_embeddings", false},
        {"max_position_embeddings", 131072}, {"rms_norm_eps", 1e-5f}, {"rope_theta", 1000000.f},
        {"quip_params", {{"codebook", "bitshift"}, {"L", 16}, {"K", 2}, {"V", 2}, {"tlut_bits", 9},
                         {"decode_mode", "quantlut_sym"}, {"td_x", 16}, {"td_y", 16}}},
        {"qtip_quant", {{"kv_format", "fp8"}}}};
    write_json("config.json", config);
    write_json("model.safetensors.index.json", index);
    {
        Checkpoint checkpoint(root);
        CHECK(checkpoint.config.fp8_kv);
        auto w = qtip::load_linear(checkpoint, 0, "self_attn.k_proj");
        CHECK(w.is_fp8() && w.in == 12288 && w.out == 1024);
        CHECK(w.fp8 == raw && w.fp8_scale == scales && w.trellis.empty());
        auto y = qtip::reference_forward(w, std::vector<float>(12288, .5f), true);
        CHECK(y.size() == 1024 && std::all_of(y.begin(), y.end(), [](float v) { return v == 12288.f; }));
    }
    config["qtip_quant"].erase("kv_format");
    write_json("config.json", config);
    rejects([&] { Checkpoint checkpoint(root); (void)qtip::load_linear(checkpoint, 0, "self_attn.k_proj"); });
    config["qtip_quant"]["kv_format"] = "invalid";
    write_json("config.json", config);
    rejects([&] { Checkpoint checkpoint(root); });
    config["qtip_quant"]["kv_format"] = "fp8";
    write_json("config.json", config);
    index["weight_map"][base + "SU"] = "scales.safetensors";
    write_json("model.safetensors.index.json", index);
    rejects([&] { Checkpoint checkpoint(root); (void)qtip::load_linear(checkpoint, 0, "self_attn.k_proj"); });
    index["weight_map"].erase(base + "SU");
    write_json("model.safetensors.index.json", index);
    scales[0] = -1.f;
    tensor("scales.safetensors", base + "weight_scale", "F32", {1024}, scales.data(), scales.size() * 4);
    rejects([&] { Checkpoint checkpoint(root); (void)qtip::load_linear(checkpoint, 0, "self_attn.k_proj"); });
    scales[0] = 2.f;
    tensor("scales.safetensors", base + "weight_scale", "F32", {1024}, scales.data(), scales.size() * 4);
    raw[0] = 127; // E4M3 NaN.
    tensor("weights.safetensors", base + "weight", "F8_E4M3", {1024, 12288}, raw.data(), raw.size());
    rejects([&] { Checkpoint checkpoint(root); (void)qtip::load_linear(checkpoint, 0, "self_attn.k_proj"); });
}
int main() {
    try {
        // The exact-draw comparison against the reference sampler needs the sorted path; the
        // default O(n) path (top_k 0, top_p 1) is checked separately by fast_sampler_tests.
        unsetenv("BEHEMOTH_SAMPLER_SORTED");
        fast_sampler_tests_impl();
        std::cout << "PASS fast_sampler\n";
        setenv("BEHEMOTH_SAMPLER_SORTED", "1", 1);
        CHECK(qtip_fp32_exchange_bytes == 147456);
        CHECK(qtip_bf16_exchange_bytes == 108544);
        CHECK(qtip_bf16_exchange_bytes * 100 / qtip_fp32_exchange_bytes == 73);
        for (int rows : {1, 4, 8, 16, 63, 64, 256, 512, 1024, 2048, 4096}) {
            CHECK(!qtip_bf16_prefill_enabled(rows, 0, false));
            CHECK(!qtip_bf16_prefill_enabled(rows, 512, true)); // mixed and decode-only
            CHECK(qtip_bf16_prefill_enabled(rows, 512, false) == (rows >= 512));
        }
        std::cout << "PASS prefill_transport_policy\n";
        for (auto [name, fn] : std::vector<std::pair<const char *, std::function<void()>>>{
                 {"numeric", numeric_tests},
                 {"attention", attention_tests},
                 {"scheduler", scheduler_tests},
                 {"scheduler_policy", scheduler_policy_tests},
                 {"prefix_cache", prefix_cache_tests},
                 {"prefix_cache_points", prefix_cache_points_tests},
                 {"scheduler_restore", scheduler_restore_tests},
                  {"sampling", sampling_tests},
                 {"reasoning", reasoning_tests},
                  {"sampler_equivalence", sampler_equivalence_tests},
                  {"tuning", tuning_tests},
                 {"checkpoint", checkpoint_tests},
                 {"fp8_checkpoint", fp8_checkpoint_tests}}) {
            fn();
            std::cout << "PASS " << name << '\n';
        }
        std::cout << "PASS " << assertions << " assertions\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}

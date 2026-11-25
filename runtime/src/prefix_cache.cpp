#include "behemoth/prefix_cache.hpp"
#include "behemoth/attention.hpp"
#include <algorithm>
#include <stdexcept>

namespace behemoth {
PrefixCache::PrefixCache(PrefixCacheOptions o) : options_(o) {
    if (!options_.page_tokens)
        throw std::invalid_argument("PrefixCache: page_tokens must be > 0");
    if (options_.snapshots && options_.points_per_slot < 2)
        throw std::invalid_argument("PrefixCache: points_per_slot must be >= 2");
}
size_t PrefixCache::pages_for(size_t tokens) const {
    return (tokens + options_.page_tokens - 1) / options_.page_tokens;
}
void PrefixCache::snap_ref(int s) {
    if (snap_refs_.at(size_t(s))++ == 0)
        ++snap_used_;
}
void PrefixCache::snap_unref(int s) {
    auto &r = snap_refs_.at(size_t(s));
    if (r <= 0)
        throw std::logic_error("Prefix cache snapshot released twice");
    if (--r == 0) {
        --snap_used_;
        snap_free_.insert(s);
        snap_ready_[size_t(s)] = 0;
        if (snap_gpu_[size_t(s)] >= 0)
            released_entries_.push_back(snap_gpu_[size_t(s)]);
        snap_gpu_[size_t(s)] = -1;
    }
}
int PrefixCache::snap_allocate() {
    if (!snap_free_.empty()) {
        int s = *snap_free_.begin();
        snap_free_.erase(snap_free_.begin());
        return s;
    }
    if (snap_high_ >= options_.snapshots)
        return -1;
    snap_refs_.push_back(0);
    snap_gpu_.push_back(-1);
    snap_ready_.push_back(0);
    snap_use_.push_back(0);
    return int(snap_high_++);
}
void PrefixCache::ref(int page) {
    auto &r = refs_.at(size_t(page));
    if (r++ == 0)
        ++used_;
}
void PrefixCache::unref(int page) {
    auto &r = refs_.at(size_t(page));
    if (r <= 0)
        throw std::logic_error("Prefix cache host page released twice");
    if (--r == 0) {
        --used_;
        free_.insert(page);
    }
}
int PrefixCache::allocate() {
    if (!free_.empty()) {
        int p = *free_.begin();
        free_.erase(free_.begin());
        return p;
    }
    if (high_water_ >= options_.host_pages)
        return -1;
    refs_.push_back(0);
    return int(high_water_++);
}
void PrefixCache::drop(const SlotPtr &s, std::vector<int> &release_gpu) {
    if (!s->indexed)
        return;
    s->indexed = false;
    index_.erase(std::find(index_.begin(), index_.end(), s));
    for (int p : s->host)
        unref(p);
    for (const auto &pt : s->points)
        snap_unref(pt.snap);
    release_gpu.insert(release_gpu.end(), s->gpu.begin(), s->gpu.end());
    s->gpu.clear();
}
bool PrefixCache::evict_one(const Slot *keep, std::vector<int> &release_gpu) {
    SlotPtr victim;
    for (const auto &s : index_)
        if (s.get() != keep && (!victim || s->last_use < victim->last_use))
            victim = s;
    if (!victim)
        return false;
    drop(victim, release_gpu);
    ++stats_.evictions;
    return true;
}
std::optional<PrefixCache::Lease> PrefixCache::lookup(std::span<const int> prompt) {
    if (!options_.slots || prompt.size() < 2)
        return std::nullopt;
    SlotPtr best;
    size_t best_len = 0;
    ResumePoint best_point;
    for (const auto &s : index_) {
        if (s->failed)
            continue;
        const size_t n = std::min(s->tokens.size(), prompt.size());
        size_t l = size_t(
            std::mismatch(prompt.begin(), prompt.begin() + std::ptrdiff_t(n), s->tokens.begin())
                .first -
            prompt.begin());
        ResumePoint pt;
        if (options_.snapshots) { // deepest resume point <= the common prefix (and prompt - 1)
            const size_t cap = std::min(l, prompt.size() - 1);
            l = 0;
            for (const auto &q : s->points)
                if (q.pos <= cap && q.pos > l) {
                    l = q.pos;
                    pt = q;
                }
        }
        if (l > best_len || (l == best_len && best && l &&
                             (s->ready > best->ready ||
                              (s->ready == best->ready && s->last_use > best->last_use)))) {
            best = s;
            best_len = l;
            best_point = pt;
        }
    }
    const size_t m = std::min(best_len, prompt.size() - 1);
    if (!best || !m || m < options_.min_tokens) {
        ++stats_.misses;
        return std::nullopt;
    }
    Lease lease{best, m, {}, {}};
    lease.host.assign(best->host.begin(), best->host.begin() + std::ptrdiff_t(pages_for(m)));
    for (int p : lease.host)
        ref(p);
    if (options_.snapshots) {
        lease.point = best_point;
        snap_ref(best_point.snap);
        snap_use_[size_t(best_point.snap)] = clock_ + 1;
    }
    best->last_use = ++clock_;
    ++stats_.hits;
    return lease;
}
void PrefixCache::release(Lease &lease) {
    for (int p : lease.host)
        unref(p);
    if (lease.point.snap >= 0)
        snap_unref(lease.point.snap);
    lease.point = {};
    lease.host.clear();
    lease.slot.reset();
    lease.tokens = 0;
}
PrefixCache::SavePlan PrefixCache::insert(std::span<const int> tokens, size_t prompt_tokens,
                                          const Lease *restored, std::vector<int> &release_gpu) {
    if (options_.snapshots)
        throw std::logic_error("PrefixCache::insert: resume-point mode uses insert_points");
    if (!options_.slots || tokens.empty() || tokens.size() < options_.min_tokens)
        return {};
    for (const auto &s : index_)
        if (!s->failed && s->tokens.size() >= tokens.size() &&
            std::equal(tokens.begin(), tokens.end(), s->tokens.begin())) {
            s->last_use = ++clock_;
            ++stats_.covered;
            return {};
        }
    const size_t pages = pages_for(tokens.size());
    size_t shared = 0;
    if (restored && restored->slot && restored->tokens <= tokens.size() &&
        restored->tokens <= restored->slot->tokens.size() &&
        std::equal(tokens.begin(), tokens.begin() + std::ptrdiff_t(restored->tokens),
                   restored->slot->tokens.begin()))
        shared = std::min({restored->tokens / options_.page_tokens, restored->host.size(), pages});
    if (pages - shared > options_.host_pages) {
        ++stats_.skipped;
        return {};
    }
    auto slot = std::make_shared<Slot>();
    slot->id = next_id_++;
    slot->tokens.assign(tokens.begin(), tokens.end());
    slot->prompt = std::min(prompt_tokens, tokens.size());
    if (shared)
        slot->host.assign(restored->host.begin(), restored->host.begin() + std::ptrdiff_t(shared));
    for (int p : slot->host)
        ref(p);
    // Indexed slots that are a prefix of the new sequence are superseded by it (any lookup
    // matching them matches the new slot at least as far), and so is the restored-from slot
    // when the restore covered its whole prompt (next turn of the same conversation; a match
    // that ends inside its prompt, e.g. a shared system prompt or an edited earlier message,
    // keeps it).
    const Slot *previous_turn =
        restored && restored->slot && restored->tokens >= restored->slot->prompt &&
                restored->slot->prompt
            ? restored->slot.get()
            : nullptr;
    for (auto it = index_.begin(); it != index_.end();) {
        auto s = *it;
        if (s.get() == previous_turn ||
            (s->tokens.size() <= tokens.size() &&
             std::equal(s->tokens.begin(), s->tokens.end(), tokens.begin()))) {
            drop(s, release_gpu);
            it = index_.begin();
        } else
            ++it;
    }
    while (index_.size() >= options_.slots)
        evict_one(nullptr, release_gpu);
    while (slot->host.size() < pages) {
        int p = allocate();
        while (p < 0 && evict_one(nullptr, release_gpu))
            p = allocate();
        if (p < 0) {
            for (int q : slot->host)
                unref(q);
            ++stats_.skipped;
            return {};
        }
        ref(p);
        slot->host.push_back(p);
    }
    for (size_t k = shared; k < pages; ++k)
        ref(slot->host[k]); // the save's reference, dropped by saved()/abandon()
    slot->ready = shared == pages;
    slot->last_use = ++clock_;
    index_.push_back(slot);
    ++stats_.inserts;
    return {slot, shared};
}
void PrefixCache::saved(const SavePlan &plan, std::vector<int> gpu_pages,
                        std::vector<int> &release_gpu) {
    auto &s = *plan.slot;
    for (size_t k = plan.first_page; k < s.host.size(); ++k)
        unref(s.host[k]);
    s.ready = true;
    if (options_.gpu_tier && s.indexed && s.gpu.empty() && gpu_pages.size() >= s.host.size()) {
        s.gpu.assign(gpu_pages.begin(), gpu_pages.begin() + std::ptrdiff_t(s.host.size()));
        release_gpu.insert(release_gpu.end(), gpu_pages.begin() + std::ptrdiff_t(s.host.size()),
                           gpu_pages.end());
    } else
        release_gpu.insert(release_gpu.end(), gpu_pages.begin(), gpu_pages.end());
}
void PrefixCache::abandon(const SavePlan &plan) {
    auto &s = *plan.slot;
    for (size_t k = plan.first_page; k < s.host.size(); ++k)
        unref(s.host[k]);
    for (const auto &pt : plan.new_points)
        snap_unref(pt.snap);
    s.failed = true;
    std::vector<int> release;
    drop(plan.slot, release);
}
std::vector<int> PrefixCache::take_gpu(const SlotPtr &s, size_t pages,
                                       std::vector<int> &release_gpu) {
    if (!s->indexed || !s->ready || !pages || s->gpu.size() < pages)
        return {};
    std::vector<int> taken(s->gpu.begin(), s->gpu.begin() + std::ptrdiff_t(pages));
    release_gpu.insert(release_gpu.end(), s->gpu.begin() + std::ptrdiff_t(pages), s->gpu.end());
    s->gpu.clear();
    return taken;
}
size_t PrefixCache::reclaim_gpu(size_t need, std::vector<int> &release_gpu) {
    std::vector<SlotPtr> resident;
    for (const auto &s : index_)
        if (!s->gpu.empty())
            resident.push_back(s);
    std::sort(resident.begin(), resident.end(),
              [](const SlotPtr &a, const SlotPtr &b) { return a->last_use < b->last_use; });
    size_t released = 0;
    for (const auto &s : resident) {
        if (released >= need)
            break;
        released += s->gpu.size();
        release_gpu.insert(release_gpu.end(), s->gpu.begin(), s->gpu.end());
        s->gpu.clear();
    }
    stats_.gpu_reclaimed_pages += released;
    return released;
}
namespace {
size_t common_prefix(std::span<const int> a, const std::vector<int> &b) {
    const size_t n = std::min(a.size(), b.size());
    return size_t(std::mismatch(a.begin(), a.begin() + std::ptrdiff_t(n), b.begin()).first - a.begin());
}
} // namespace
PrefixCache::SavePlan PrefixCache::insert_points(std::span<const int> tokens, const Lease *restored,
                                                 std::span<const size_t> positions,
                                                 std::vector<int> &release_gpu) {
    if (!options_.snapshots)
        throw std::logic_error("PrefixCache::insert_points needs resume-point mode");
    if (!options_.slots || tokens.size() < options_.min_tokens || positions.empty())
        return {};
    const size_t n = tokens.size();
    for (const auto &s : index_)
        if (!s->failed && s->tokens.size() >= n && common_prefix(tokens, s->tokens) == n &&
            std::any_of(s->points.begin(), s->points.end(), [&](const ResumePoint &q) { return q.pos == n; })) {
            s->last_use = ++clock_;
            ++stats_.covered;
            return {};
        }
    // candidate points: (pos, existing snapshot or -1 = new copy), deduplicated by position
    std::vector<std::pair<size_t, int>> cand;
    auto add = [&](size_t pos, int snap) {
        for (auto &c : cand)
            if (c.first == pos) {
                if (c.second < 0)
                    c.second = snap;
                return;
            }
        cand.push_back({pos, snap});
    };
    for (size_t p : positions)
        if (p >= 1 && p <= n)
            add(p, -1);
    // supersede: slots that are a prefix of tokens, and the restored-from slot when the lease
    // resumed at its deepest point (the next turn of the same conversation)
    const Slot *previous_turn = nullptr;
    if (restored && restored->slot && !restored->slot->points.empty() &&
        restored->tokens >= restored->slot->points.back().pos)
        previous_turn = restored->slot.get();
    std::vector<SlotPtr> superseded;
    for (const auto &s : index_) {
        const size_t l = common_prefix(tokens, s->tokens);
        const bool sup = s.get() == previous_turn || (s->tokens.size() <= n && l == s->tokens.size());
        for (const auto &q : s->points) {
            if (q.pos > l || !snap_ready_[size_t(q.snap)])
                continue;
            if (sup || (restored && s == restored->slot)) {
                add(q.pos, q.snap); // inherited
            } else {
                for (auto &c : cand) // same position, same tokens before it: share the snapshot
                    if (c.first == q.pos && c.second < 0)
                        c.second = q.snap;
            }
        }
        if (sup)
            superseded.push_back(s);
    }
    if (restored && restored->point.snap >= 0 && restored->point.pos <= n &&
        restored->slot && common_prefix(tokens, restored->slot->tokens) >= restored->point.pos)
        add(restored->point.pos, restored->point.snap);
    std::sort(cand.begin(), cand.end());
    const size_t keep = options_.points_per_slot;
    if (cand.size() > keep) { // shallowest keep-2 (shared prefixes) + deepest 2 (latest turns)
        stats_.trimmed_points += cand.size() - keep;
        std::vector<std::pair<size_t, int>> t(cand.begin(), cand.begin() + std::ptrdiff_t(keep - 2));
        t.insert(t.end(), cand.end() - 2, cand.end());
        cand.swap(t);
    }
    const size_t deepest = cand.back().first;
    // pages: [0, ceil(deepest / page)); full pages inside the restored prefix are shared
    const size_t pages = pages_for(deepest);
    size_t shared = 0;
    if (restored && restored->slot && restored->tokens <= deepest &&
        common_prefix(tokens, restored->slot->tokens) >= restored->tokens)
        shared = std::min({restored->tokens / options_.page_tokens, restored->host.size(), pages});
    if (pages - shared > options_.host_pages) {
        ++stats_.skipped;
        return {};
    }
    auto slot = std::make_shared<Slot>();
    slot->id = next_id_++;
    slot->tokens.assign(tokens.begin(), tokens.begin() + std::ptrdiff_t(deepest));
    slot->prompt = deepest;
    if (shared)
        slot->host.assign(restored->host.begin(), restored->host.begin() + std::ptrdiff_t(shared));
    for (int p : slot->host)
        ref(p);
    for (auto &c : cand) // references taken before superseding drops the old slots
        if (c.second >= 0) {
            snap_ref(c.second);
            slot->points.push_back({c.first, c.second});
        }
    for (const auto &s : superseded)
        drop(s, release_gpu);
    while (index_.size() >= options_.slots && evict_one(nullptr, release_gpu)) {
    }
    auto fail = [&]() {
        for (int q : slot->host)
            unref(q);
        for (const auto &pt : slot->points)
            snap_unref(pt.snap);
        ++stats_.skipped;
        return SavePlan{};
    };
    while (slot->host.size() < pages) {
        int p = allocate();
        while (p < 0 && evict_one(nullptr, release_gpu))
            p = allocate();
        if (p < 0)
            return fail();
        ref(p);
        slot->host.push_back(p);
    }
    SavePlan plan{slot, shared, {}};
    for (auto &c : cand)
        if (c.second < 0) {
            int sn = snap_allocate();
            while (sn < 0 && evict_one(nullptr, release_gpu))
                sn = snap_allocate();
            if (sn < 0) {
                for (const auto &pt : plan.new_points)
                    snap_unref(pt.snap);
                return fail();
            }
            snap_ref(sn); // the slot's reference
            snap_ref(sn); // the save's reference, dropped by saved_points()/abandon()
            plan.new_points.push_back({c.first, sn});
            slot->points.push_back({c.first, sn});
            ++stats_.new_points;
        } else {
            ++stats_.shared_points;
        }
    std::sort(slot->points.begin(), slot->points.end(),
              [](const ResumePoint &a, const ResumePoint &b) { return a.pos < b.pos; });
    for (size_t k = shared; k < pages; ++k)
        ref(slot->host[k]); // the save's reference
    slot->ready = shared == pages && plan.new_points.empty();
    slot->last_use = ++clock_;
    for (const auto &pt : slot->points)
        snap_use_[size_t(pt.snap)] = clock_;
    index_.push_back(slot);
    ++stats_.inserts;
    return plan;
}
void PrefixCache::saved_points(const SavePlan &plan, std::span<const int> snap_entries,
                               std::vector<int> &release_gpu, std::vector<int> &release_entries) {
    (void)release_gpu;
    auto &s = *plan.slot;
    for (size_t k = plan.first_page; k < s.host.size(); ++k)
        unref(s.host[k]);
    for (size_t i = 0; i < plan.new_points.size(); ++i) {
        const int sn = plan.new_points[i].snap;
        const int e = i < snap_entries.size() ? snap_entries[i] : -1;
        snap_ready_[size_t(sn)] = 1;
        if (e >= 0) {
            if (options_.gpu_tier && snap_gpu_[size_t(sn)] < 0 && snap_refs_[size_t(sn)] > 1)
                snap_gpu_[size_t(sn)] = e;
            else
                release_entries.push_back(e);
        }
        snap_unref(sn);
    }
    s.ready = true;
    auto rel = take_released_entries();
    release_entries.insert(release_entries.end(), rel.begin(), rel.end());
}
void PrefixCache::attach_gpu(const SlotPtr &s, std::vector<int> gpu_pages, std::vector<int> &release_gpu) {
    if (options_.gpu_tier && s->indexed && s->ready && s->gpu.empty() && gpu_pages.size() >= s->host.size() &&
        !s->host.empty()) {
        s->gpu.assign(gpu_pages.begin(), gpu_pages.begin() + std::ptrdiff_t(s->host.size()));
        release_gpu.insert(release_gpu.end(), gpu_pages.begin() + std::ptrdiff_t(s->host.size()), gpu_pages.end());
    } else
        release_gpu.insert(release_gpu.end(), gpu_pages.begin(), gpu_pages.end());
}
bool PrefixCache::snap_ready(int snap) const {
    return snap >= 0 && size_t(snap) < snap_ready_.size() && snap_ready_[size_t(snap)];
}
int PrefixCache::snap_gpu(int snap) const {
    return snap >= 0 && size_t(snap) < snap_gpu_.size() ? snap_gpu_[size_t(snap)] : -1;
}
size_t PrefixCache::reclaim_snap_gpu(size_t need, std::vector<int> &release_entries) {
    std::vector<int> resident;
    for (size_t i = 0; i < snap_gpu_.size(); ++i)
        if (snap_gpu_[i] >= 0)
            resident.push_back(int(i));
    std::sort(resident.begin(), resident.end(),
              [&](int a, int b) { return snap_use_[size_t(a)] < snap_use_[size_t(b)]; });
    size_t released = 0;
    for (int i : resident) {
        if (released >= need)
            break;
        release_entries.push_back(snap_gpu_[size_t(i)]);
        snap_gpu_[size_t(i)] = -1;
        ++released;
    }
    stats_.gpu_reclaimed_snaps += released;
    return released;
}
std::vector<int> PrefixCache::take_released_entries() {
    std::vector<int> r;
    r.swap(released_entries_);
    return r;
}
size_t PrefixCache::longest_prefix(std::span<const int> prompt) const {
    size_t best = 0;
    for (const auto &s : index_)
        if (!s->failed)
            best = std::max(best, common_prefix(prompt, s->tokens));
    return prompt.empty() ? 0 : std::min(best, prompt.size() - 1);
}
size_t PrefixCache::snap_gpu_count() const {
    size_t n = 0;
    for (int e : snap_gpu_)
        n += e >= 0;
    return n;
}
size_t PrefixCache::gpu_pages() const {
    size_t n = 0;
    for (const auto &s : index_)
        n += s->gpu.size();
    return n;
}
size_t PrefixCache::cached_tokens() const {
    size_t n = 0;
    for (const auto &s : index_)
        n += s->tokens.size();
    return n;
}
} // namespace behemoth

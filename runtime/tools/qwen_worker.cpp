// Qwen3.5 generation worker for tools/qwen_openai_server.py: loads the model once (tensor parallel
// over 2 GPUs or one GPU), then serves many requests concurrently with continuous batching: new
// requests are admitted between decode steps, prompts are prefilled in chunks interleaved with the
// batched decode steps, finished sequences are retired immediately.
// stdin  (JSON lines): {"id":"r1","tokens":[...],"max_new":N,"temperature":T,"top_p":P,"top_k":K,"seed":S,
//                       "stop":[ids],
//                       "mm":[{"start":i,"n":n,"gh":h,"gw":w,"hash":"..","file":"path of bf16 [n][hidden]"}],"mm_pos":"int32 [N][3] file",
//                       "mm_delta":d (--mm),
//                       "response_format":{...},"gate":"open|wait","think_close":id}   |   {"cancel":"r1"}
//                      |   {"check":"c1","response_format":{...}} -> {"id":"c1","check":"ok|error","error":msg}   |   {"stats":"q1"}
// stdout (JSON lines): {"ready":true,...} once, then {"id":"r1","t":id} per token and
//                      {"id":"r1","done":"stop|length|cancelled|error","prompt":n,"completion":n,"ttft_s":s,
//                       "decode_s":s,"cached":n}   |   {"id":"q1","stats":{...}}
// usage  : qwen_worker --model DIR [--gpus 0,1] [--tp] [--chunk N] [--max-context N] [--max-seqs N]
//          [--kv-tokens N] [--prefill-tokens N (prompt tokens per decode step, default chunk)]
//          [--kv bf16|k8v16|fp8 (KV cache element type; sets QWEN_KV, default fp8)]
//          [--prefix-cache 0|1 (default 1)] [--prefix-cache-host-gb G (pinned host tier, both GPUs, default 96)]
//          [--prefix-cache-slots N (32)] [--prefix-cache-min-tokens N (512)] [--prefix-cache-snaps N (host
//           snapshot buffers, 128)] [--prefix-cache-gpu-snaps N (GPU snapshot entries, 16)]
//          [--prefix-cache-points N (resume points per cached sequence, 8)] [--prefix-cache-gpu 0|1 (GPU tier, 1)]
//          [--step-target-ms T (while sequences decode, each step's prefill pass gets T minus the measured
//           decode time, from a cost model fitted online to the measured prefill passes; default 100;
//           0: the --decode-prefill-cost cap)] [--prefill-min-ms P (prefill time per step at least, 30)]
//          [--prefill-min-rows N (time mode: a prefill pass waits until the accumulated time credit covers a
//           piece of N rows (or the prompt's rest), so the per-pass weight reads are amortised; 256)]
//          [--decode-prefill-cost N (--step-target-ms 0 only: while sequences decode, prefill rows per step
//           are capped at N row equivalents, a row at context c costing 1 + c/16384; 0: --prefill-tokens
//           rows; default 1024)]
//          [--feed-max N (while sequences decode, a prompt whose uncached rest is <= N tokens is fed through the
//           decode step (piggybacked rows of the decode / verify pass) instead of prefill passes; 0: off; 256)]
//          [--feed-cap N (rows of a decode pass carrying fed prompt rows, decode + verify rows included, 64)]
//          [--feed-min N (fed rows per pass at least, even when the decode rows fill the cap, 8)]
//          [--feed-row-ms A,B (cost of a fed row in a decode pass, A + B ms per 1k tokens of context: a prompt is fed
//           only while rest x row cost <= the prefill cost model's time for the rest (one pass); default
//           0.95,0.0064 = TP2 R9700, qwen_eval --bench-feed; A 0: no cost check, --feed-max only)]
//          [--mtp (MTP speculative decoding)] [--mtp-seqs N (spare DeltaNet state entries = max sequences
//           per verify pass at k = 1, default 32)] [--mtp-max N (use MTP only while <= N sequences decode;
//           0 = adaptive, default)] [--mtp-k N (max chained drafts per step, 1..3, default 3)]
// MTP: per step either a verify pass ([last, d1..dk] per sequence; greedy: exact-match acceptance of
// the longest draft prefix, sampling: the speculative acceptance rule min(1, p/q) per position with
// residual resampling at the first rejection, so the output distribution is the plain sampler's) +
// k chained MTP draft passes, or a plain decode pass. Adaptive mode picks k (0..kmax) per step from
// the expected tokens per step (per-depth acceptance EMAs) over the verify/plain step-time ratio of
// (batch size, k) (measured online, a measured TP2 R9700 table until both modes were seen).
// Prefix cache (docs/QWEN35_STATUS.md "Prefix cache"): a request resumes at the deepest DeltaNet state snapshot of a cached
// sequence within its common token prefix (KV pages from the GPU tier or the pinned host tier, the
// snapshot from a GPU entry or host); snapshots are taken at the prompt end, at the branch point (common
// prefix with the cache), at 2048 * 2^k <= 32768 and at a cancel; a prompt is inserted when its prefill
// completes (pages + snapshots copied to host while it decodes), its pages become the GPU tier when it ends.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "behemoth/prefix_cache.hpp"
#include "behemoth/qwen_model.hpp"
#include "behemoth/qwen_spec.hpp"
#include "behemoth/qwen_constraint.hpp"

using json = nlohmann::json;
using behemoth::QwenCand;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Samples from the sorted top-K candidates (K = 64: top_k 0 or > 64 is truncated to 64).
static int sample(const QwenCand *c, int K, float temperature, float top_p, int top_k, std::mt19937_64 &rng) {
    if (temperature <= 0) return c[0].id;
    const int k = top_k > 0 ? std::min(top_k, K) : K;
    std::vector<double> p(static_cast<size_t>(k));
    double sum = 0;
    for (int i = 0; i < k; ++i) sum += p[size_t(i)] = std::exp(double(c[i].logit - c[0].logit) / temperature);
    int keep = k;
    if (top_p > 0 && top_p < 1) {
        double acc = 0;
        for (int i = 0; i < k; ++i) {
            acc += p[size_t(i)] / sum;
            if (acc >= top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[size_t(i)];
    double u = std::uniform_real_distribution<double>(0, tot)(rng);
    for (int i = 0; i < keep; ++i) {
        u -= p[size_t(i)];
        if (u <= 0) return c[i].id;
    }
    return c[keep - 1].id;
}

// The sampler's distribution over the sorted candidates (the same keep set / weights as sample()).
static std::vector<std::pair<int, double>> sampler_dist(const QwenCand *c, int K, float temperature, float top_p, int top_k) {
    std::vector<std::pair<int, double>> d;
    if (temperature <= 0) {
        d.push_back({c[0].id, 1.0});
        return d;
    }
    const int k = top_k > 0 ? std::min(top_k, K) : K;
    std::vector<double> p(static_cast<size_t>(k));
    double sum = 0;
    for (int i = 0; i < k; ++i) sum += p[size_t(i)] = std::exp(double(c[i].logit - c[0].logit) / temperature);
    int keep = k;
    if (top_p > 0 && top_p < 1) {
        double acc = 0;
        for (int i = 0; i < k; ++i) {
            acc += p[size_t(i)] / sum;
            if (acc >= top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[size_t(i)];
    for (int i = 0; i < keep; ++i) d.push_back({c[i].id, p[size_t(i)] / tot});
    return d;
}

struct Req {
    std::string id;
    std::vector<int> toks, stop;
    int max_new = 256, top_k = 0;
    float temperature = 0, top_p = 1;
    std::mt19937_64 rng;
    int slot = -1;
    size_t prefilled = 0;
    int ngen = 0, last = -1;
    bool decoding = false;
    std::vector<int> drafts;                  // MTP drafts for the tokens after `last` (chained)
    std::vector<behemoth::SpecDist> qds;  // their draft distributions
    long nver = 0, nacc = 0;                  // verified / accepted drafts
    double t_arrive = 0, t_first = 0;
    // prefix cache
    std::optional<behemoth::PrefixCache::Lease> lease;
    int rphase = 0;                    // 0 none, 1 waiting for the slot's save, 2 copies in flight
    bool cancel_req = false;           // cancelled while restoring
    std::vector<uint64_t> rtickets;
    std::vector<int> rpages;
    size_t resume = 0, cached = 0;     // resumed at / tokens reused
    size_t lcp = 0;
    bool gpu_hit = false;
    double t_rst = 0, rst_ms = 0;
    std::vector<size_t> points;                 // snapshot positions still ahead (sorted)
    std::vector<std::pair<size_t, int>> taken;  // (position, GPU snapshot entry) not yet inserted
    long save_id = -1;
    // multimodal (images): token ids of the model stay the placeholder id; `key` (cache identity) swaps every image
    // placeholder for an id derived from the image hash and the position inside the image
    std::vector<int> key;
    std::shared_ptr<const std::vector<uint16_t>> mm_emb;
    std::vector<behemoth::QwenModel::MmSpan> mm_spans;
    std::vector<int> mm_pos3;
    int mm_delta = 0;
    bool mm_applied = false;
    double mm_load_ms = 0;
    std::unique_ptr<behemoth::QConstraint> con;  // structured output (response_format), null = unconstrained
    bool feeding = false;  // its last prompt rows went through a decode pass (piggyback)
};

using behemoth::spec_draw;

static const QwenCand *con_filter(const Req &r, const behemoth::QConstraint::State &st, const QwenCand *c, int &K,
                                  std::vector<QwenCand> &tmp) {
    if (!r.con || !r.con->constrained(st)) return c;
    tmp.clear();
    for (int i = 0; i < K; ++i)
        if (r.con->accepts(st, c[i].id)) tmp.push_back(c[i]);
    if (tmp.empty()) {
        const int t = r.con->forced(st);
        if (t < 0) return c;  // dead grammar: unconstrained
        tmp.push_back(QwenCand{c[0].logit, t});
    }
    K = int(tmp.size());
    return tmp.data();
}
static std::vector<QwenCand> g_ctmp;
// sample for r from the row's candidates under its current constraint state
static int sample_r(const Req &r, const QwenCand *c, int K) {
    const QwenCand *p = r.con ? con_filter(r, r.con->state(), c, K, g_ctmp) : c;
    Req &rr = const_cast<Req &>(r);
    return sample(p, K, r.temperature, r.top_p, r.top_k, rr.rng);
}

// rolling event counts in one-second buckets (the last 64 s): generated tokens, prefill rows, decode steps
struct Rolling {
    static constexpr int NB = 64;
    long sec[NB] = {};
    double v[NB][3] = {};
    double t_start = 0;
    void add(double now, int k, double x) {
        const long s = long(now);
        const int b = int(s % NB);
        if (sec[b] != s) {
            sec[b] = s;
            v[b][0] = v[b][1] = v[b][2] = 0;
        }
        v[b][k] += x;
    }
    // rates per second over the last w seconds (the current partial second included; shorter after start)
    std::array<double, 3> rate(double now, int w) const {
        std::array<double, 3> r{0, 0, 0};
        const long s = long(now);
        for (int i = 0; i < NB; ++i)
            if (sec[i] > s - w && sec[i] <= s)
                for (int k = 0; k < 3; ++k) r[size_t(k)] += v[i][k];
        const double span = std::max(1e-3, std::min(double(w) - 1.0 + (now - double(s)), now - t_start));
        for (auto &x : r) x /= span;
        return r;
    }
};

// Prefill pass time model, t_ms = c0 + c1 rows + c2 rowkeys (rowkeys: sum over the pass's rows of the
// context they attend to, in M), least squares over the last 64 measured passes with a ridge pull to
// the prior (TP2 R9700, split-K flash): the scheduler sizes the prefill pieces by predicted time.
struct PrefillCost {
    double c[3] = {25.0, 0.33, 5.0};
    const double prior[3] = {25.0, 0.33, 5.0}, ridge[3] = {4.0, 2000.0, 40.0};  // pull per parameter
    std::deque<std::array<double, 3>> obs;
    long n = 0;
    double pred(double rows, double rk) const { return c[0] + c[1] * rows + c[2] * rk; }
    // rows needed so that a piece of n rows at context p..p+n costs <= ms (first: includes c0)
    double rows_for(double ms, double p, bool first) const {
        if (first) ms -= c[0];
        if (ms <= 0) return 0;
        const double a = c[2] * 0.5e-6, b = c[1] + c[2] * p * 1e-6;
        return a > 0 ? (-b + std::sqrt(b * b + 4 * a * ms)) / (2 * a) : ms / b;
    }
    void add(double rows, double rk, double ms) {
        obs.push_back({rows, rk, ms});
        if (obs.size() > 64) obs.pop_front();
        ++n;
        double A[3][4] = {};
        for (int i = 0; i < 3; ++i) {
            A[i][i] = ridge[i];
            A[i][3] = ridge[i] * prior[i];
        }
        for (const auto &o : obs) {
            const double x[3] = {1.0, o[0], o[1]};
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) A[i][j] += x[i] * x[j];
                A[i][3] += x[i] * o[2];
            }
        }
        for (int i = 0; i < 3; ++i) {  // Gauss-Jordan (A is SPD)
            const double d = A[i][i];
            if (!(d > 0)) return;
            for (int j = 0; j < 4; ++j) A[i][j] /= d;
            for (int r = 0; r < 3; ++r)
                if (r != i) {
                    const double f = A[r][i];
                    for (int j = 0; j < 4; ++j) A[r][j] -= f * A[i][j];
                }
        }
        c[0] = std::max(1.0, A[0][3]);
        c[1] = std::max(0.02, A[1][3]);
        c[2] = std::max(0.1, A[2][3]);
    }
};

struct Inbox {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<json> q;
    bool eof = false;
};

static std::mutex out_mu;
static void emit(const json &j) {
    std::lock_guard<std::mutex> g(out_mu);
    std::cout << j.dump() << '\n';
}
static void flush_out() {
    std::lock_guard<std::mutex> g(out_mu);
    std::cout.flush();
}

int main(int argc, char **argv) {
    bool tp = false;
    std::string model, gpus = "0";
    int chunk = 2048, max_context = 32768, max_seqs = 32;
    long prefill_tokens = -1;
    int vocab_total = 248320;
    int mm_hidden = 2048;  // multimodal: embedding width (hidden size)
    bool mm_on = false;  // structured outputs: ids covered by tiktoken.model + special ids
    long kv_tokens = 0;
    bool use_mtp = false;
    int mtp_seqs = 32, mtp_max = 0, mtp_k = 3;
    bool pc_on = true, pc_gpu = true;
    double pc_host_gb = 96;
    int pc_slots = 32, pc_min = 512, pc_snaps = 128, pc_gpu_snaps = 16, pc_points = 8;
    long decode_prefill_cost = 1024;
    double step_target_ms = 100, prefill_min_ms = 30;
    int prefill_min_rows = 256;
    int feed_max = 256, feed_cap = 64, feed_min = 8;
    double feed_a = 0.95, feed_b = 0.0064;
    for (int i = 1; i < argc; ++i) {
        auto next = [&]() -> std::string { return argv[++i]; };
        if (!std::strcmp(argv[i], "--model")) model = next();
        else if (!std::strcmp(argv[i], "--gpus")) gpus = next();
        else if (!std::strcmp(argv[i], "--tp")) tp = true;
        else if (!std::strcmp(argv[i], "--chunk")) chunk = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--max-context")) max_context = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--max-seqs")) max_seqs = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--kv-tokens")) kv_tokens = std::atol(next().c_str());
        else if (!std::strcmp(argv[i], "--prefill-tokens")) prefill_tokens = std::atol(next().c_str());
        else if (!std::strcmp(argv[i], "--kv")) setenv("QWEN_KV", next().c_str(), 1);
        else if (!std::strcmp(argv[i], "--mtp")) use_mtp = true;
        else if (!std::strcmp(argv[i], "--mtp-seqs")) mtp_seqs = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--mtp-max")) mtp_max = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--mm")) mm_on = true;
        else if (!std::strcmp(argv[i], "--vocab-size")) vocab_total = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--mtp-k")) mtp_k = std::max(1, std::min(3, std::atoi(next().c_str())));
        else if (!std::strcmp(argv[i], "--prefix-cache")) pc_on = std::atoi(next().c_str()) != 0;
        else if (!std::strcmp(argv[i], "--prefix-cache-gpu")) pc_gpu = std::atoi(next().c_str()) != 0;
        else if (!std::strcmp(argv[i], "--prefix-cache-host-gb")) pc_host_gb = std::atof(next().c_str());
        else if (!std::strcmp(argv[i], "--prefix-cache-slots")) pc_slots = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--prefix-cache-min-tokens")) pc_min = std::max(1, std::atoi(next().c_str()));
        else if (!std::strcmp(argv[i], "--prefix-cache-snaps")) pc_snaps = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--prefix-cache-gpu-snaps")) pc_gpu_snaps = std::max(1, std::atoi(next().c_str()));
        else if (!std::strcmp(argv[i], "--prefix-cache-points")) pc_points = std::max(2, std::atoi(next().c_str()));
        else if (!std::strcmp(argv[i], "--decode-prefill-cost")) decode_prefill_cost = std::atol(next().c_str());
        else if (!std::strcmp(argv[i], "--step-target-ms")) step_target_ms = std::atof(next().c_str());
        else if (!std::strcmp(argv[i], "--prefill-min-ms")) prefill_min_ms = std::max(1.0, std::atof(next().c_str()));
        else if (!std::strcmp(argv[i], "--prefill-min-rows")) prefill_min_rows = std::max(16, std::atoi(next().c_str()));
        else if (!std::strcmp(argv[i], "--feed-max")) feed_max = std::max(0, std::atoi(next().c_str()));
        else if (!std::strcmp(argv[i], "--feed-cap")) feed_cap = std::max(1, std::atoi(next().c_str()));
        else if (!std::strcmp(argv[i], "--feed-min")) feed_min = std::max(1, std::atoi(next().c_str()));
        else if (!std::strcmp(argv[i], "--feed-row-ms")) {
            const std::string v = next();
            feed_a = std::atof(v.c_str());
            feed_b = v.find(',') != std::string::npos ? std::atof(v.c_str() + v.find(',') + 1) : 0.0;
        }
        else {
            std::fprintf(stderr, "unknown arg %s\n", argv[i]);
            return 1;
        }
    }
    std::vector<int> devs;
    for (size_t p = 0; p < gpus.size();) {
        size_t q = gpus.find(',', p);
        if (q == std::string::npos) q = gpus.size();
        devs.push_back(std::atoi(gpus.substr(p, q - p).c_str()));
        p = q + 1;
    }
    max_seqs = std::max(1, std::min(64, max_seqs));
    setenv("QWEN_KV", "fp8", 0);  // serving default: e4m3 K+V (2x KV pool, ppl within noise of bf16)
    if (prefill_tokens < 0) prefill_tokens = chunk;
    try {
        double t0 = now_s();
        behemoth::QwenServeOptions so;
        so.max_seqs = max_seqs;
        so.kv_tokens = kv_tokens;
        so.mtp = use_mtp;
        so.mtp_seqs = mtp_seqs;
        if (pc_slots <= 0 || pc_snaps <= 0 || pc_host_gb <= 0) pc_on = false;
        if (pc_on) so.snap_entries = pc_gpu_snaps;
        if (mm_on) ::setenv("QWEN4_MM", "1", 1);
        behemoth::QwenModel m(model, devs, chunk, max_context, tp, so);
        const bool spec_on = use_mtp && m.has_mtp();
        if (use_mtp && !spec_on) std::fprintf(stderr, "qwen_worker: --mtp but the checkpoint has no MTP head\n");
        const int K = m.topk(), PT = m.page_tokens();
        const long pages = m.kv_pages_total();
        std::fprintf(stderr,
                     "qwen_worker: loaded in %.1f s on %zu gpu(s); %d slots, KV pool %ld tokens (%s), max_context %d, "
                     "chunk %d, MTP %s\n",
                     now_s() - t0, devs.size(), max_seqs, pages * PT, std::getenv("QWEN_KV") ? std::getenv("QWEN_KV") : "bf16",
                     max_context, chunk, spec_on ? "on" : "off");
        // ---- prefix cache: index + pinned host arena (allocated in full now: growing pinned memory while
        // the GPUs run triggered MES TLB-invalidation failures, PREFIX_CACHE_REPORT.md)
        std::unique_ptr<behemoth::PrefixCache> cache;
        std::vector<int> free_ent;  // free GPU snapshot entries
        if (pc_on) {
            const double pb = double(m.kv_page_bytes()) * double(devs.size()), sb = double(m.snap_bytes()) * double(devs.size());
            double budget = pc_host_gb * 1e9;
            const size_t nsnaps = size_t(std::min(double(pc_snaps), 0.5 * budget / sb));
            const size_t hpages = size_t((budget - double(nsnaps) * sb) / pb);
            behemoth::PrefixCacheOptions co;
            co.slots = size_t(pc_slots);
            co.host_pages = hpages;
            co.min_tokens = size_t(pc_min);
            co.gpu_tier = pc_gpu;
            co.page_tokens = size_t(PT);
            co.snapshots = nsnaps;
            co.points_per_slot = size_t(pc_points);
            const double th = now_s();
            m.host_reserve(hpages, nsnaps);
            cache = std::make_unique<behemoth::PrefixCache>(co);
            for (int e = m.snap_entries() - 1; e >= 0; --e) free_ent.push_back(e);
            m.set_reclaim([&](long need) {
                std::vector<int> rel;
                cache->reclaim_gpu(size_t(std::max(1L, need)), rel);
                m.pages_free(rel);
            });
            std::fprintf(stderr,
                         "qwen_worker: prefix cache on: %d slots, host %.1f GB pinned in %.1f s (%zu KV pages = %zu tokens, "
                         "%zu snapshots of %.0f MB), %d GPU snapshot entries, min %d tokens, %d points/slot, GPU tier %s\n",
                         pc_slots, (double(hpages) * pb + double(nsnaps) * sb) / 1e9, now_s() - th, hpages, hpages * size_t(PT),
                         nsnaps, sb / 1e6, m.snap_entries(), pc_min, pc_points, pc_gpu ? "on" : "off");
        }
        emit(json{{"ready", true}, {"max_context", max_context}, {"max_seqs", max_seqs}, {"kv_tokens", pages * PT},
                  {"prefix_cache", pc_on}});
        flush_out();

        // structured outputs: compiled grammars by response_format text (reader thread validates, main loop uses)
        std::mutex gmu;
        std::map<std::string, std::shared_ptr<behemoth::QGrammar>> gcache;
        std::deque<std::string> gorder;
        std::shared_ptr<behemoth::QVocab> qvocab;
        auto get_grammar = [&](const std::string &rf) -> std::shared_ptr<behemoth::QGrammar> {
            {
                std::lock_guard<std::mutex> g(gmu);
                auto it = gcache.find(rf);
                if (it != gcache.end() && it->second->m.num_states() < 300000) return it->second;
            }
            auto gr = std::make_shared<behemoth::QGrammar>(behemoth::response_format_gbnf(rf));
            std::lock_guard<std::mutex> g(gmu);
            if (!gcache.count(rf)) gorder.push_back(rf);
            gcache[rf] = gr;
            while (gorder.size() > 16) {
                gcache.erase(gorder.front());
                gorder.pop_front();
            }
            return gr;
        };
        Inbox inbox;
        std::thread reader([&]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                json j;
                try {
                    j = json::parse(line);
                } catch (const std::exception &e) {
                    emit(json{{"id", ""}, {"done", "error"}, {"error", e.what()}});
                    flush_out();
                    continue;
                }
                if (j.contains("check")) {  // validate a response_format now (HTTP 400 before the request is sent)
                    try {
                        get_grammar(j["response_format"].dump());
                        emit(json{{"id", j["check"]}, {"check", "ok"}});
                    } catch (const std::exception &e) {
                        emit(json{{"id", j["check"]}, {"check", "error"}, {"error", e.what()}});
                    }
                    flush_out();
                    continue;
                }
                std::lock_guard<std::mutex> g(inbox.mu);
                inbox.q.push_back(std::move(j));
                inbox.cv.notify_one();
            }
            std::lock_guard<std::mutex> g(inbox.mu);
            inbox.eof = true;
            inbox.cv.notify_one();
        });
        reader.detach();

        std::deque<std::unique_ptr<Req>> waiting;
        std::map<int, std::unique_ptr<Req>> running;  // slot -> request
        std::vector<int> free_slots;
        for (int s = max_seqs - 1; s >= 0; --s) free_slots.push_back(s);
        std::vector<QwenCand> cand(size_t(max_seqs) * K);
        // scheduler: prefill cost model, decode time per step (EMA, ms), prefill pass counters
        PrefillCost pfc;
        double dec_ema = 0, pf_credit = 0;
        struct {
            long passes = 0, rows = 0, shared = 0, steps = 0;
            double ms = 0, shared_ms = 0, dec_ms = 0;
            long feed_passes = 0, feed_rows = 0, feed_prompts = 0;
            double feed_ms = 0;
        } sch;
        Rolling roll;  // /stats throughput: 0 generated tokens, 1 prefill rows (passes + fed), 2 decode steps
        roll.t_start = now_s();

        // ---- prefix cache bookkeeping
        struct Save {
            behemoth::PrefixCache::SavePlan plan;
            std::vector<uint64_t> tickets;
            std::vector<int> entries;  // GPU snapshot entries aligned with plan.new_points
            std::vector<int> park;     // the ended sequence's pages (GPU tier once saved)
            bool saved = false, owner_done = false;
            double t0 = 0, ms = 0;
        };
        std::map<long, Save> saves;
        long next_save = 1;
        struct PcStats {
            long hits = 0, misses = 0, gpu_hits = 0, host_restores = 0, aborted = 0, saves = 0, snapshots = 0,
                 snap_skipped = 0, cancel_saves = 0;
            long tokens_reused = 0, prompt_tokens = 0;
            double restore_ms_last = 0, restore_wall_last = 0, save_ms_last = 0, save_ms_max = 0;
        } pcs;
        auto drain = [&](std::vector<int> &rel) {
            if (!rel.empty()) m.pages_free(rel);
            rel.clear();
            if (cache)
                for (int e : cache->take_released_entries()) free_ent.push_back(e);
        };
        auto take_snapshot = [&](Req &r, int slot) {
            if (free_ent.empty()) {
                std::vector<int> re;
                cache->reclaim_snap_gpu(1, re);
                free_ent.insert(free_ent.end(), re.begin(), re.end());
            }
            if (free_ent.empty()) {
                ++pcs.snap_skipped;
                return;
            }
            const int e = free_ent.back();
            free_ent.pop_back();
            m.snap_save(slot, e);
            r.taken.push_back({size_t(m.seq_len(slot)), e});
            ++pcs.snapshots;
        };
        // r's prompt [0, n) is prefilled (KV on the GPU) with snapshots r.taken: index it, copy to host
        auto do_insert = [&](Req &r, int slot, size_t n) {
            std::vector<size_t> pos;
            for (auto &t : r.taken) pos.push_back(t.first);
            std::sort(pos.begin(), pos.end());
            std::vector<int> rel;
            auto plan = cache->insert_points(std::span<const int>(r.key.empty() ? r.toks.data() : r.key.data(), n), r.lease ? &*r.lease : nullptr, pos, rel);
            drain(rel);
            Save sv;
            sv.t0 = now_s();
            for (auto &np : plan.new_points) {
                int e = -1;
                for (auto &t : r.taken)
                    if (t.first == np.pos && t.second >= 0) {
                        e = t.second;
                        t.second = -1;
                        break;
                    }
                sv.entries.push_back(e);
                if (e >= 0) sv.tickets.push_back(m.xfer_snap_save(e, np.snap));
            }
            for (auto &t : r.taken)
                if (t.second >= 0) free_ent.push_back(t.second);  // shared / trimmed / covered: no copy
            r.taken.clear();
            if (r.lease) {
                cache->release(*r.lease);
                r.lease.reset();
                drain(rel);
            }
            if (!plan.slot) return;
            const auto gp = m.seq_pages(slot);
            std::vector<int> g, h;
            for (size_t k = plan.first_page; k < plan.slot->host.size(); ++k) {
                g.push_back(gp.at(k));
                h.push_back(plan.slot->host[k]);
            }
            if (!g.empty()) sv.tickets.push_back(m.xfer_pages(true, g, h));
            sv.plan = plan;
            r.save_id = next_save;
            saves.emplace(next_save++, std::move(sv));
            ++pcs.saves;
        };
        auto poll_saves = [&]() {
            for (auto it = saves.begin(); it != saves.end();) {
                Save &sv = it->second;
                if (!sv.saved) {
                    for (size_t i = 0; i < sv.tickets.size();) {
                        float ms = 0;
                        if (m.xfer_poll(sv.tickets[i], &ms)) {
                            sv.ms = std::max(sv.ms, double(ms));
                            sv.tickets.erase(sv.tickets.begin() + long(i));
                        } else ++i;
                    }
                    if (!sv.tickets.empty()) {
                        ++it;
                        continue;
                    }
                    std::vector<int> rel, rel_e;
                    cache->saved_points(sv.plan, sv.entries, rel, rel_e);
                    free_ent.insert(free_ent.end(), rel_e.begin(), rel_e.end());
                    drain(rel);
                    sv.saved = true;
                    pcs.save_ms_last = sv.ms;
                    pcs.save_ms_max = std::max(pcs.save_ms_max, sv.ms);
                }
                if (sv.owner_done) {
                    std::vector<int> rel;
                    cache->attach_gpu(sv.plan.slot, sv.park, rel);
                    drain(rel);
                    it = saves.erase(it);
                } else ++it;
            }
        };
        auto finish = [&](Req &r, const std::string &reason) {
            const double t = now_s();
            json j{{"id", r.id}, {"done", reason}, {"prompt", r.toks.size()}, {"completion", r.ngen},
                   {"ttft_s", r.t_first > 0 ? r.t_first - r.t_arrive : 0.0},
                   {"decode_s", r.t_first > 0 ? t - r.t_first : 0.0}, {"cached", r.cached}};
            if (r.nver > 0) j["mtp"] = {r.nacc, r.nver};
            if (r.cached) j["restore"] = {{"gpu_tier", r.gpu_hit}, {"ms", r.rst_ms}};
            emit(j);
        };
        auto retire = [&](int slot, const std::string &reason) {
            auto it = running.find(slot);
            Req &r = *it->second;
            if (r.rphase == 2) {  // copies into the slot in flight: finish when they land
                r.cancel_req = true;
                return;
            }
            if (cache) {
                // cancelled / failed during prefill: cache the prefilled part (snapshot of the state now)
                if (!r.decoding && r.rphase == 0 && r.save_id < 0 && r.prefilled >= size_t(pc_min) &&
                    r.prefilled > r.resume && size_t(m.seq_len(slot)) == r.prefilled) {
                    if (r.taken.empty() || r.taken.back().first != r.prefilled) take_snapshot(r, slot);
                    if (!r.taken.empty()) {
                        do_insert(r, slot, r.prefilled);
                        ++pcs.cancel_saves;
                    }
                }
                for (auto &t : r.taken)
                    if (t.second >= 0) free_ent.push_back(t.second);
                r.taken.clear();
                auto pg = m.seq_take_pages(slot);
                auto sv = r.save_id >= 0 ? saves.find(r.save_id) : saves.end();
                if (sv != saves.end()) {
                    sv->second.park = std::move(pg);
                    sv->second.owner_done = true;
                } else {
                    m.pages_free(pg);
                }
                if (r.lease) {
                    cache->release(*r.lease);
                    r.lease.reset();
                }
                std::vector<int> rel;
                drain(rel);
            }
            finish(r, reason);
            m.seq_free(slot);
            free_slots.push_back(slot);
            running.erase(it);
            if (cache) poll_saves();
        };
        // snapshot positions for a prompt resumed at l: 2048 * 2^k <= 32768, the branch point, the end
        auto set_points = [&](Req &r, size_t l) {
            const size_t n = r.toks.size();
            r.points.clear();
            for (size_t p = 2048; p <= 32768; p *= 2)
                if (p > l && p < n) r.points.push_back(p);
            if (r.lcp >= l + 256 && r.lcp < n) r.points.push_back(r.lcp);
            r.points.push_back(n);
            std::sort(r.points.begin(), r.points.end());
            r.points.erase(std::unique(r.points.begin(), r.points.end()), r.points.end());
            r.points.erase(std::remove_if(r.points.begin(), r.points.end(), [&](size_t p) { return p < size_t(pc_min); }),
                           r.points.end());
        };
        // restore state machine of a request admitted with a lease
        auto start_restore = [&](Req &r, int slot) -> bool {  // false: fall back to a cold prefill
            const size_t l = r.lease->tokens, np = (l + size_t(PT) - 1) / size_t(PT);
            std::vector<int> rel;
            r.rpages = cache->take_gpu(r.lease->slot, np, rel);
            drain(rel);
            r.gpu_hit = !r.rpages.empty();
            r.t_rst = now_s();
            if (r.rpages.empty()) {
                r.rpages = m.pages_alloc(int(np));
                if (r.rpages.empty()) return false;
                std::vector<int> h(r.lease->host.begin(), r.lease->host.begin() + long(np));
                r.rtickets.push_back(m.xfer_pages(false, r.rpages, h));
            }
            const int e = cache->snap_gpu(r.lease->point.snap);
            if (e >= 0) m.snap_load(e, slot, int(l));
            else r.rtickets.push_back(m.xfer_snap_restore(r.lease->point.snap, slot, int(l)));
            r.rphase = 2;
            return true;
        };
        auto cold = [&](Req &r) {
            if (r.lease) {
                cache->release(*r.lease);
                r.lease.reset();
            }
            r.rphase = 0;
            r.resume = 0;
            set_points(r, 0);
        };
        auto poll_restores = [&]() {
            std::vector<int> done_cancel;
            for (auto &kv : running) {
                Req &r = *kv.second;
                if (r.rphase == 1) {
                    if (r.lease->slot->ready && cache->snap_ready(r.lease->point.snap)) {
                        if (!start_restore(r, kv.first)) {
                            ++pcs.aborted;
                            cold(r);
                        }
                    } else if (now_s() - r.t_arrive > 10.0) {
                        ++pcs.aborted;
                        cold(r);
                    }
                }
                if (r.rphase != 2) continue;
                for (size_t i = 0; i < r.rtickets.size();) {
                    float ms = 0;
                    if (m.xfer_poll(r.rtickets[i], &ms)) {
                        r.rst_ms = std::max(r.rst_ms, double(ms));
                        r.rtickets.erase(r.rtickets.begin() + long(i));
                    } else ++i;
                }
                if (!r.rtickets.empty()) continue;
                const size_t l = r.lease->tokens;
                m.seq_resume(kv.first, r.rpages, int(l), r.toks[l]);
                r.rpages.clear();
                r.rphase = 0;
                r.prefilled = r.resume = r.cached = l;
                set_points(r, l);
                ++pcs.hits;
                (r.gpu_hit ? pcs.gpu_hits : pcs.host_restores) += 1;
                pcs.tokens_reused += long(l);
                pcs.restore_ms_last = r.rst_ms;
                pcs.restore_wall_last = (now_s() - r.t_rst) * 1e3;
                if (r.cancel_req) done_cancel.push_back(kv.first);
            }
            for (int s : done_cancel) retire(s, "cancelled");
        };
        auto stats_json = [&]() {
            json j{{"enabled", bool(cache)}};
            j["sched"] = json{{"step_target_ms", step_target_ms}, {"prefill_min_ms", prefill_min_ms},
                              {"prefill_min_rows", prefill_min_rows}, {"prefill_credit_ms", pf_credit},
                              {"decode_ms_ema", dec_ema}, {"prefill_cost_ms", {pfc.c[0], pfc.c[1], pfc.c[2]}},
                              {"prefill_passes", sch.passes}, {"prefill_rows", sch.rows}, {"prefill_ms", sch.ms},
                              {"prefill_passes_shared", sch.shared}, {"prefill_ms_shared", sch.shared_ms},
                              {"decode_steps", sch.steps}, {"decode_ms", sch.dec_ms}, {"feed_max", feed_max},
                              {"feed_cap", feed_cap}, {"feed_row_ms", {feed_a, feed_b}}, {"feed_passes", sch.feed_passes}, {"feed_rows", sch.feed_rows},
                              {"feed_prompts", sch.feed_prompts}, {"feed_pass_ms", sch.feed_ms}};
            {
                int dec = 0, pre = 0, feeding = 0, restoring = 0;
                for (auto &kv : running) {
                    const Req &r = *kv.second;
                    if (r.decoding) ++dec;
                    else {
                        ++pre;
                        if (r.rphase != 0) ++restoring;
                        else if (r.feeding) ++feeding;
                    }
                }
                j["active"] = json{{"decode_streams", dec}, {"prefill_streams", pre}, {"feeding", feeding},
                                   {"restoring", restoring}, {"queued", waiting.size()}, {"slots_total", max_seqs},
                                   {"slots_free", free_slots.size()}};
                const double tn = now_s();
                json th;
                for (int w : {10, 60}) {
                    const auto r = roll.rate(tn, w);
                    th[std::to_string(w) + "s"] = json{{"gen_tok_s", r[0]}, {"prefill_tok_s", r[1]}, {"steps_s", r[2]}};
                }
                j["throughput"] = th;
            }
            if (!cache) return j;
            const auto &cs = cache->stats();
            j.update({{"hits", pcs.hits}, {"misses", pcs.misses}, {"gpu_tier_hits", pcs.gpu_hits},
                      {"host_restores", pcs.host_restores}, {"aborted_restores", pcs.aborted}, {"tokens_reused", pcs.tokens_reused},
                      {"prompt_tokens", pcs.prompt_tokens},
                      {"hit_token_ratio", pcs.prompt_tokens ? double(pcs.tokens_reused) / double(pcs.prompt_tokens) : 0.0},
                      {"restore_gpu_ms_last", pcs.restore_ms_last}, {"restore_wall_ms_last", pcs.restore_wall_last},
                      {"saves", pcs.saves}, {"cancel_saves", pcs.cancel_saves}, {"save_gpu_ms_last", pcs.save_ms_last},
                      {"save_gpu_ms_max", pcs.save_ms_max}, {"saves_in_flight", saves.size()}, {"snapshots_taken", pcs.snapshots},
                      {"snapshots_skipped", pcs.snap_skipped}, {"slots_used", cache->slots()},
                      {"slots_max", cache->options().slots}, {"cached_tokens", cache->cached_tokens()},
                      {"host_pages_used", cache->host_pages_used()}, {"host_pages_cap", cache->options().host_pages},
                      {"host_snaps_used", cache->snaps_used()}, {"host_snaps_cap", cache->options().snapshots},
                      {"gpu_tier_pages", cache->gpu_pages()}, {"gpu_snap_copies", cache->snap_gpu_count()},
                      {"gpu_snap_entries_free", free_ent.size()}, {"kv_pages_free", m.kv_pages_free()},
                      {"evictions", cs.evictions}, {"covered", cs.covered}, {"shared_points", cs.shared_points},
                      {"new_points", cs.new_points}, {"trimmed_points", cs.trimmed_points},
                      {"gpu_reclaimed_pages", cs.gpu_reclaimed_pages}, {"gpu_reclaimed_snaps", cs.gpu_reclaimed_snaps},
                      {"skipped", cs.skipped}});
            return j;
        };
        // accepts token t for r; returns the finish reason if r is done
        auto accept = [&](Req &r, int t) -> std::string {
            if (r.ngen == 0) r.t_first = now_s();
            ++r.ngen;
            roll.add(now_s(), 0, 1.0);
            r.last = t;
            if (r.con) r.con->advance(t);
            emit(json{{"id", r.id}, {"t", t}});
            if (std::find(r.stop.begin(), r.stop.end(), t) != r.stop.end()) return "stop";
            if (r.ngen >= r.max_new) return "length";
            if (m.seq_len(r.slot) + 1 >= max_context) return "length";
            return "";
        };
        // MTP bookkeeping: per-depth conditional acceptance EMAs, measured step times per (batch size,
        // k) (plain = k 0; spec = verify + the draft passes of the step)
        std::vector<QwenCand> vcand, dcand;
        double acc_ema[4] = {0, 0.78, 0.70, 0.68};  // depth j: P(d_j accepted | d_<j accepted), measured init
        long mtp_ver = 0, mtp_acc = 0, mtp_steps = 0, dver[4] = {}, dacc[4] = {};
        unsigned probe = 0;
        std::vector<std::array<double, 4>> t_step(65, std::array<double, 4>{0, 0, 0, 0});
        auto note_step = [&](int n, int k, double dt) {
            if (n < 1 || n > 64) return;
            double &e = t_step[size_t(n)][size_t(k)];
            e = e > 0 ? 0.9 * e + 0.1 * dt : dt;
        };
        // spec(k) / plain step-time ratio: measured (both seen at n) or the TP2 R9700 table
        // (Qwen4-35B-A3B, qwen4_bench decode phase: qwen_eval --bench-ks, QBENCH_DISTINCT=64, ctx 8k medians;
        // QWEN_STEP_TABLE=27b restores the 27B table)
        auto step_ratio = [&](int n, int k) -> double {
            const auto &ts = t_step[size_t(n)];
            if (ts[0] > 0 && ts[size_t(k)] > 0) return ts[size_t(k)] / ts[0];
            // the Qwen4 table for a qwen4_moe checkpoint (config.json model_type), the 27B table otherwise; QWEN_STEP_TABLE=27b|q4 forces one
            static const bool t27 = std::getenv("QWEN_STEP_TABLE") ? std::string(std::getenv("QWEN_STEP_TABLE")) == "27b"
                                                                   : model.find("Qwen4") == std::string::npos && model.find("qwen4") == std::string::npos;
            static const int bn27[] = {1, 4, 8, 16, 24, 32};
            static const double br27[4][6] = {{1, 1, 1, 1, 1, 1},
                                              {1.10, 1.155, 1.215, 1.305, 1.52, 1.58},
                                              {1.19, 1.315, 1.43, 1.785, 1e9, 1e9},
                                              {1.29, 1.45, 1.63, 2.2, 1e9, 1e9}};  // k 3: verify_max 10
            static const int bnq4[] = {1, 2, 4, 8, 16, 32};
            static const double brq4[4][6] = {{1, 1, 1, 1, 1, 1},
                                              {1.229, 1.257, 1.277, 1.340, 1.542, 1.70},
                                              {1.453, 1.486, 1.559, 1.817, 2.403, 1e9},
                                              {1.668, 1.708, 1.826, 2.480, 3.714, 1e9}};
            const int *bn = t27 ? bn27 : bnq4;
            const double (*br)[6] = t27 ? br27 : brq4;
            if (n <= 1) return br[k][0];
            for (int i = 1; i < 6; ++i)
                if (n <= bn[i])
                    return br[k][i - 1] + (br[k][i] - br[k][i - 1]) * double(n - bn[i - 1]) / double(bn[i] - bn[i - 1]);
            return 1e9;
        };
        // drafts per step for n decoding sequences (0 = plain)
        // pf_ms: this step's prefill pass: tokens per (prefill + decode) time, so a step that carries a
        // prefill pass favours deeper drafts (the plain step time t0 measured at n, else the ratio alone)
        auto choose_k = [&](int n, double pf_ms) -> int {
            int best = 0;
            double bv = 1.03;  // plain: 1 token per step (hysteresis for MTP)
            double e = 1, cum = 1;
            const double t0 = n >= 1 && n <= 64 ? t_step[size_t(n)][0] * 1e3 : 0.0;
            for (int k = 1; k <= mtp_k; ++k) {
                cum *= acc_ema[k];
                e += cum;
                if (n > m.verify_max(k)) break;
                double ratio = step_ratio(n, k);
                if (t0 > 0 && pf_ms > 0) ratio = (ratio * t0 + pf_ms) / (t0 + pf_ms);
                const double v = e / ratio;
                if (v > bv) {
                    bv = v;
                    best = k;
                }
            }
            // probes (refresh the EMAs / step times): MTP every 64 steps while plain looks better, one depth
            // deeper than the choice every 256 steps
            ++probe;
            if (best == 0 && (probe % 64) == 0 && n <= m.verify_max(1)) best = 1;
            else if (best > 0 && best < mtp_k && (probe % 256) == 0 && n <= m.verify_max(best + 1)) best += 1;
            return best;
        };
        bool eof = false;
        while (true) {
            {  // inbox
                std::unique_lock<std::mutex> lk(inbox.mu);
                if (inbox.q.empty() && waiting.empty() && running.empty()) {
                    if (inbox.eof) break;
                    inbox.cv.wait(lk, [&] { return !inbox.q.empty() || inbox.eof; });
                }
                eof = inbox.eof;
                while (!inbox.q.empty()) {
                    json j = std::move(inbox.q.front());
                    inbox.q.pop_front();
                    if (j.contains("stats")) {
                        json st = stats_json();
                        st["running"] = running.size();
                        st["waiting"] = waiting.size();
                        emit(json{{"id", j["stats"]}, {"stats", st}});
                        flush_out();
                        continue;
                    }
                    if (j.contains("cancel")) {
                        const std::string id = j["cancel"].get<std::string>();
                        for (auto it = waiting.begin(); it != waiting.end(); ++it)
                            if ((*it)->id == id) {
                                finish(**it, "cancelled");
                                waiting.erase(it);
                                break;
                            }
                        for (auto &kv : running)
                            if (kv.second->id == id) {
                                retire(kv.first, "cancelled");
                                break;
                            }
                        continue;
                    }
                    auto r = std::make_unique<Req>();
                    r->id = j.value("id", std::string(""));
                    r->toks = j.value("tokens", std::vector<int>{});
                    r->max_new = j.value("max_new", 256);
                    r->temperature = j.value("temperature", 0.0f);
                    r->top_p = j.value("top_p", 1.0f);
                    r->top_k = j.value("top_k", 0);
                    r->stop = j.value("stop", std::vector<int>{});
                    r->rng.seed(j.value("seed", uint64_t(std::random_device{}())));
                    if (j.contains("response_format") && !j["response_format"].is_null()) {
                        try {
                            auto gr = get_grammar(j["response_format"].dump());
                            if (!qvocab) qvocab = behemoth::QVocab::load_tiktoken(model + "/tiktoken.model", size_t(vocab_total));
                            r->con = std::make_unique<behemoth::QConstraint>(qvocab, gr, r->stop, j.value("think_close", -1),
                                                                            j.value("gate", std::string("wait")) == "open");
                        } catch (const std::exception &e) {
                            emit(json{{"id", r->id}, {"done", "error"}, {"error", std::string("invalid response_format: ") + e.what()}});
                            continue;
                        }
                    }
                    r->t_arrive = now_s();
                    if (j.contains("mm") && j["mm"].is_array() && !j["mm"].empty()) {
                        try {
                            const double tl = now_s();
                            auto emb = std::make_shared<std::vector<uint16_t>>();
                            const size_t H = size_t(mm_hidden);
                            std::vector<std::array<int, 3>> grids;
                            r->key = r->toks;
                            for (auto &im : j["mm"]) {
                                const int st = im.at("start"), n = im.at("n"), gh = im.at("gh"), gw = im.at("gw");
                                if (n != gh * gw || st < 0 || size_t(st + n) > r->toks.size()) throw std::runtime_error("bad mm span");
                                const std::string file = im.at("file");
                                FILE *f = std::fopen(file.c_str(), "rb");
                                if (!f) throw std::runtime_error("cannot open " + file);
                                const size_t off = emb->size() / H;
                                emb->resize(emb->size() + size_t(n) * H);
                                const size_t got = std::fread(emb->data() + off * H, 2, size_t(n) * H, f);
                                std::fclose(f);
                                ::unlink(file.c_str());
                                if (got != size_t(n) * H) throw std::runtime_error("short embedding file " + file);
                                r->mm_spans.push_back({st, n, int(off)});
                                grids.push_back({gh, gw, st});
                                uint64_t h = 1469598103934665603ull;
                                for (char ch : im.at("hash").get<std::string>()) h = (h ^ uint8_t(ch)) * 1099511628211ull;
                                for (int k = 0; k < n; ++k) {
                                    uint64_t x = (h ^ uint64_t(k)) * 0x9E3779B97F4A7C15ull;
                                    x ^= x >> 29;
                                    r->key[size_t(st + k)] = int(0x40000000u | uint32_t(x & 0x3fffffffu));
                                }
                            }
                            // M-RoPE positions: computed by the server (qwen4_vision.mrope_positions = transformers get_rope_index)
                            const size_t N = r->toks.size();
                            {
                                const std::string pf = j.at("mm_pos").get<std::string>();
                                FILE *f = std::fopen(pf.c_str(), "rb");
                                if (!f) throw std::runtime_error("cannot open " + pf);
                                r->mm_pos3.resize(N * 3);
                                const size_t got = std::fread(r->mm_pos3.data(), 4, N * 3, f);
                                std::fclose(f);
                                ::unlink(pf.c_str());
                                if (got != N * 3) throw std::runtime_error("short position file");
                                r->mm_delta = j.at("mm_delta").get<int>();
                            }
                            r->mm_emb = emb;
                            r->mm_load_ms = (now_s() - tl) * 1e3;
                        } catch (const std::exception &e) {
                            emit(json{{"id", r->id}, {"done", "error"}, {"error", std::string("invalid mm input: ") + e.what()}});
                            continue;
                        }
                    }
                    if (r->toks.empty() || int(r->toks.size()) >= max_context || r->max_new < 1) {
                        emit(json{{"id", r->id}, {"done", "error"},
                                  {"error", "prompt empty or longer than max_context (" + std::to_string(max_context) + ")"}});
                        continue;
                    }
                    r->max_new = std::min(r->max_new, max_context - int(r->toks.size()));
                    waiting.push_back(std::move(r));
                }
            }
            (void)eof;
            if (cache) {
                poll_saves();
                poll_restores();
            }
            // admit: a free slot and KV pages for the prompt + some headroom (GPU-tier pages are free
            // memory: reclaimed on demand)
            while (!waiting.empty() && !free_slots.empty()) {
                Req &r = *waiting.front();
                const long need = long((r.toks.size() + std::min(r.max_new, 256) + PT - 1) / PT) + long(running.size());
                const long avail = m.kv_pages_free() + (cache ? long(cache->gpu_pages()) : 0);
                if (avail < need && !running.empty()) break;
                r.slot = free_slots.back();
                free_slots.pop_back();
                m.seq_start(r.slot);
                if (cache) {
                    pcs.prompt_tokens += long(r.toks.size());
                    r.lcp = cache->longest_prefix(r.key.empty() ? r.toks : r.key);
                    auto lease = cache->lookup(r.key.empty() ? r.toks : r.key);
                    if (lease) {
                        r.lease = std::move(lease);
                        r.rphase = 1;
                        if (r.lease->slot->ready && cache->snap_ready(r.lease->point.snap) && !start_restore(r, r.slot)) {
                            ++pcs.aborted;
                            cold(r);
                        }
                    } else {
                        ++pcs.misses;
                        set_points(r, 0);
                    }
                }
                running[r.slot] = std::move(waiting.front());
                waiting.pop_front();
            }
            if (cache) poll_restores();  // GPU-tier hits complete at once
            // prefill: oldest prefilling sequences first; while sequences are decoding, at most
            // prefill_tokens prompt tokens (whole chunks, >= 1 chunk) between two decode steps, so
            // short prompts are admitted several per step and a long one cannot stall the batch
            bool any_decoding = false;
            for (auto &kv : running) any_decoding |= kv.second->decoding;
            // while sequences decode, a prefill pass is capped (decode priority): time mode (--step-target-ms):
            // the pass gets max(prefill-min, target - decode time EMA) ms by the fitted cost model; else
            // --decode-prefill-cost row equivalents (a row at context c costing 1 + c / 16384) or
            // --prefill-tokens rows. No decodes: whole chunks (full speed). The serving prefill is split
            // invariant, so the cut does not change any result.
            const bool time_cap = any_decoding && step_target_ms > 0;
            const bool cost_cap = any_decoding && !time_cap && decode_prefill_cost > 0;
            double budget = cost_cap ? double(decode_prefill_cost) : double(any_decoding ? prefill_tokens : long(chunk));
            double tbudget = 0, tspent = 0;
            bool pf_skip = false;
            if (time_cap) {
                // time credit: each step adds max(prefill-min, target - decode EMA) ms; a pass runs once the
                // credit covers a piece of >= --prefill-min-rows rows (or the rest of the first prompt in
                // line): fewer, larger passes amortise the per-pass weight reads (c0) at the same decode share
                pf_credit = std::min(pf_credit + std::max(prefill_min_ms, step_target_ms - (dec_ema > 0 ? dec_ema : 0.5 * step_target_ms)),
                                     pfc.pred(double(chunk), 0.0) + pfc.c[2] * double(chunk) * double(max_context) * 1e-6);
                tbudget = pf_credit;
            }
            // piggybacked prompts (--feed-max): while sequences decode, a prompt with a short uncached rest is fed
            // through the decode step (no separate prefill pass, whose weight reads cost ~25 ms per pass)
            // (cost check: the rest fed in decode passes vs one prefill pass for it, both predicted)
            auto feedable = [&](const Req &r) {
                if (feed_max <= 0 || !any_decoding || r.decoding || r.rphase != 0 || !r.mm_spans.empty()) return false;
                const double rest = double(r.toks.size() - r.prefilled), ctx = double(r.prefilled);
                if (rest > double(feed_max)) return false;
                if (feed_a <= 0) return true;
                return rest * (feed_a + feed_b * ctx * 1e-3) <= pfc.pred(rest, rest * (ctx + 0.5 * rest) * 1e-6);
            };
            std::vector<int> pre;
            for (auto &kv : running)
                if (!kv.second->decoding && kv.second->rphase == 0 && !feedable(*kv.second)) pre.push_back(kv.first);
            // alternate shortest-remaining-first (short prompts are not stuck behind a long one) and
            // oldest-first (a long prompt still progresses under a stream of short ones)
            static unsigned iter = 0;
            if (++iter & 1u)
                std::sort(pre.begin(), pre.end(), [&](int a, int b) {
                    const size_t ra = running[a]->toks.size() - running[a]->prefilled;
                    const size_t rb = running[b]->toks.size() - running[b]->prefilled;
                    return ra != rb ? ra < rb : running[a]->t_arrive < running[b]->t_arrive;
                });
            else
                std::sort(pre.begin(), pre.end(), [&](int a, int b) { return running[a]->t_arrive < running[b]->t_arrive; });
            if (time_cap && !pre.empty()) {
                const Req &r0 = *running[pre.front()];
                size_t want = std::min<size_t>(size_t(std::max(16, prefill_min_rows)), r0.toks.size() - r0.prefilled);
                if (!r0.points.empty() && r0.points.front() > r0.prefilled) want = std::min(want, r0.points.front() - r0.prefilled);
                const double p0 = double(r0.prefilled);
                if (pfc.c[0] + pfc.c[1] * double(want) + pfc.c[2] * double(want) * (p0 + 0.5 * double(want)) * 1e-6 > tbudget)
                    pf_skip = true;  // keep the credit for a larger pass
            }
            if (pre.empty()) pf_credit = 0;
            if (pf_skip) pre.clear();
            // pack the next piece of several prompts into one forward pass (<= chunk rows); each
            // prompt is still split at the same chunk boundaries as when prefilled alone
            std::vector<behemoth::QwenModel::PrefillPart> parts;
            std::vector<int> part_slot;
            long rows = 0;
            for (int slot : pre) {
                Req &r = *running[slot];
                if (!r.mm_spans.empty() && !r.mm_applied) {  // images: rope table + embedding overrides (after any resume)
                    m.mm_set(slot, r.mm_emb, r.mm_spans, r.mm_pos3, r.mm_delta);
                    r.mm_applied = true;
                }
                size_t n = std::min<size_t>(size_t(chunk), r.toks.size() - r.prefilled);
                while (!r.points.empty() && r.points.front() <= r.prefilled) r.points.erase(r.points.begin());
                if (!r.points.empty()) n = std::min(n, r.points.front() - r.prefilled);  // snapshot there
                const double rc = cost_cap ? 1.0 + double(r.prefilled) / 16384.0 : 1.0;
                if (time_cap) {
                    const size_t cap = size_t(std::max(0.0, pfc.rows_for(tbudget - tspent, double(r.prefilled), parts.empty())));
                    if (parts.empty()) n = std::min(n, std::max<size_t>(32, cap));  // progress: >= 32 rows a step
                    else if (cap < 16) break;
                    else n = std::min(n, cap);
                    if (!parts.empty() && rows + long(n) > chunk) break;
                    tspent += (parts.empty() ? pfc.c[0] : 0.0) + pfc.c[1] * double(n) +
                              pfc.c[2] * double(n) * (double(r.prefilled) + 0.5 * double(n)) * 1e-6;
                } else if (cost_cap) {
                    const size_t cap = size_t(std::max(0.0, budget / rc));
                    if (parts.empty()) n = std::min(n, std::max<size_t>(64, cap));
                    else if (cap < 16) break;
                    else n = std::min(n, cap);
                }
                if (!time_cap && !parts.empty() && (rows + long(n) > chunk || double(n) * rc > budget)) break;
                const bool fin = r.prefilled + n == r.toks.size();
                parts.push_back({slot, r.toks.data() + r.prefilled, n, fin, fin ? -1 : r.toks[r.prefilled + n]});
                part_slot.push_back(slot);
                rows += long(n);
                budget -= double(n) * rc;
            }
            double pf_ms = 0;  // this step's prefill pass (wall, synchronous)
            if (!parts.empty()) {
                double rk = 0;
                for (auto &pp : parts) rk += double(pp.n) * (double(m.seq_len(pp.slot)) + 0.5 * double(pp.n)) * 1e-6;
                const double tpf0 = now_s();
                const bool pf_ok = m.prefill_multi(parts, cand.data());
                pf_ms = (now_s() - tpf0) * 1e3;
                if (pf_ok) {
                    pfc.add(double(rows), rk, pf_ms);
                    if (time_cap) pf_credit = std::max(0.0, pf_credit - pf_ms);
                    ++sch.passes;
                    sch.rows += rows;
                    roll.add(now_s(), 1, double(rows));
                    sch.ms += pf_ms;
                    if (any_decoding) {
                        ++sch.shared;
                        sch.shared_ms += pf_ms;
                    }
                }
                if (!pf_ok) {
                    retire(part_slot.back(), "error");  // no KV pages for the prompt
                } else {
                    int ci = 0;
                    for (size_t i = 0; i < parts.size(); ++i) {
                        Req &r = *running[part_slot[i]];
                        r.prefilled += parts[i].n;
                        r.feeding = false;
                        if (cache && !r.points.empty() && r.points.front() == r.prefilled) {
                            take_snapshot(r, part_slot[i]);  // stream ordered: before the next pass
                            r.points.erase(r.points.begin());
                        }
                        if (cache && parts[i].want && !r.taken.empty()) do_insert(r, part_slot[i], r.toks.size());
                        if (!parts[i].want) continue;
                        r.decoding = true;
                        const int t = sample_r(r, cand.data() + size_t(ci++) * K, K);
                        const std::string why = accept(r, t);
                        if (!why.empty()) retire(part_slot[i], why);
                    }
                    flush_out();
                }
            }
            // fed prompt pieces for a decode pass with `budget` spare rows (oldest first; each piece ends at the
            // prompt's next snapshot point)
            std::vector<int> feed_slot;
            auto pick_feeds = [&](int budget, std::vector<behemoth::QwenModel::MixedSeq> &q) {
                feed_slot.clear();
                std::vector<int> fs;
                for (auto &kv : running)
                    if (feedable(*kv.second)) fs.push_back(kv.first);
                std::sort(fs.begin(), fs.end(), [&](int a, int b) { return running[a]->t_arrive < running[b]->t_arrive; });
                for (int slot : fs) {
                    if (budget < 1) break;
                    Req &r = *running[slot];
                    while (!r.points.empty() && r.points.front() <= r.prefilled) r.points.erase(r.points.begin());
                    size_t n = std::min<size_t>(size_t(budget), r.toks.size() - r.prefilled);
                    if (!r.points.empty()) n = std::min(n, r.points.front() - r.prefilled);
                    if (n < 1) continue;
                    behemoth::QwenModel::MixedSeq x;
                    x.slot = slot;
                    x.tokens = r.toks.data() + r.prefilled;
                    x.n = int(n);
                    x.feed = true;
                    x.want = r.prefilled + n == r.toks.size();
                    x.next = x.want ? -1 : r.toks[r.prefilled + n];
                    q.push_back(x);
                    feed_slot.push_back(slot);
                    budget -= int(n);
                }
            };
            auto feed_budget = [&](int drows) { return std::min(m.bmax() - drows, std::max(feed_min, feed_cap - drows)); };
            // after a mixed pass: fed pieces advance; a finished prompt is indexed and samples its first token from
            // fc (the want rows' candidates, in order)
            auto after_feeds = [&](const std::vector<behemoth::QwenModel::MixedSeq> &q, size_t q0, const QwenCand *fc, double ms) {
                ++sch.feed_passes;
                sch.feed_ms += ms;
                int ci = 0;
                for (size_t i = q0; i < q.size(); ++i) {
                    const int slot = q[i].slot;
                    Req &r = *running[slot];
                    r.prefilled += size_t(q[i].n);
                    sch.feed_rows += q[i].n;
                    r.feeding = true;
                    roll.add(now_s(), 1, double(q[i].n));
                    if (cache && !r.points.empty() && r.points.front() == r.prefilled) {
                        take_snapshot(r, slot);
                        r.points.erase(r.points.begin());
                    }
                    if (!q[i].want) continue;
                    ++sch.feed_prompts;
                    if (cache && !r.taken.empty()) do_insert(r, slot, r.toks.size());
                    r.decoding = true;
                    const int t = sample_r(r, fc + size_t(ci++) * K, K);
                    const std::string why = accept(r, t);
                    if (!why.empty()) retire(slot, why);
                }
            };
            // batched decode of every decoding sequence
            std::vector<int> slots, toks;
            for (auto &kv : running)
                if (kv.second->decoding) {
                    slots.push_back(kv.first);
                    toks.push_back(kv.second->last);
                }
            const int nd = int(slots.size());
            // kd: draft depth for the next step (0: plain); drafts made last step are verified anyway
            bool spec_ok = spec_on && nd > 0 && nd <= m.verify_max(1) && (mtp_max <= 0 || nd <= mtp_max);
            for (int s : slots)
                if (m.seq_len(s) + mtp_k + 2 >= max_context) spec_ok = false;
            int kd = spec_ok ? mtp_k : 0;
            while (kd > 0 && nd > m.verify_max(kd)) --kd;
            if (kd > 0 && mtp_max <= 0) kd = choose_k(nd, pf_ms);  // adaptive
            bool any_drafts = false;
            for (int s : slots) any_drafts |= !running[s]->drafts.empty();
            bool spec = spec_ok && (kd > 0 || any_drafts);
            if (spec) {
                const double ts0 = now_s();
                std::vector<int> vs, vt, vd;
                int kv = 3;  // drafts verified this step: <= the drafts every verified sequence has
                for (int s : slots) {
                    Req &r = *running[s];
                    if (!r.drafts.empty()) {
                        vs.push_back(s);
                        kv = std::min(kv, int(r.drafts.size()));
                    }
                }
                while (kv > 1 && int(vs.size()) > m.verify_max(kv)) --kv;
                for (int s : vs) {
                    Req &r = *running[s];
                    vt.push_back(r.last);
                    for (int j = 0; j < kv; ++j) vd.push_back(r.drafts[size_t(j)]);
                }
                std::vector<std::pair<int, std::string>> done_now;
                std::vector<behemoth::QwenModel::MixedSeq> mq;
                if (feed_max > 0) {
                    const int T = vs.empty() ? 0 : kv + 1;
                    for (size_t i = 0; i < vs.size(); ++i) {
                        behemoth::QwenModel::MixedSeq x;
                        x.slot = vs[i];
                        x.n = T;
                        x.k = kv;
                        mq.push_back(x);
                    }
                    pick_feeds(feed_budget(int(vs.size()) * T), mq);
                    if (feed_slot.empty()) mq.clear();
                }
                std::vector<int> vtok;  // [last, drafts] per verified sequence (mixed pass rows)
                for (size_t i = 0; i < vs.size(); ++i) {
                    vtok.push_back(vt[i]);
                    for (int j = 0; j < kv; ++j) vtok.push_back(vd[i * size_t(kv) + size_t(j)]);
                }
                for (size_t i = 0; i < vs.size() && !mq.empty(); ++i) mq[i].tokens = vtok.data() + i * size_t(kv + 1);
                const bool mixed = !mq.empty();
                if (mixed && vs.empty()) {  // no drafts to verify this step: the fed rows alone
                    vcand.resize(mq.size() * size_t(K));
                    const double tf = now_s();
                    if (m.decode_mixed(mq, vcand.data())) after_feeds(mq, 0, vcand.data(), (now_s() - tf) * 1e3);
                    flush_out();
                }
                if (!vs.empty()) {
                    const int nv = int(vs.size()), T = kv + 1;
                    vcand.resize(size_t(T * nv + int(mq.size())) * K);
                    const double tf = now_s();
                    bool vok = mixed ? m.decode_mixed(mq, vcand.data())
                                     : m.decode_verify(vs.data(), vt.data(), vd.data(), nv, kv, vcand.data());
                    if (!vok && mixed) vok = m.decode_verify(vs.data(), vt.data(), vd.data(), nv, kv, vcand.data());
                    else if (vok && mixed) after_feeds(mq, vs.size(), vcand.data() + size_t(T * nv) * K, (now_s() - tf) * 1e3);
                    if (!vok) {
                        spec = false;  // out of KV pages: plain step below retires a victim
                    } else {
                        std::vector<int> acc(static_cast<size_t>(nv));
                        std::vector<std::vector<int>> emitted(static_cast<size_t>(nv));
                        for (int i = 0; i < nv; ++i) {
                            Req &r = *running[vs[size_t(i)]];
                            const QwenCand *cr = vcand.data() + size_t(T * i) * K;
                            std::vector<behemoth::SpecDist> p(static_cast<size_t>(T));  // target distributions of rows 0..kv
                            // constrained: row t is filtered under the grammar state advanced over drafts 0..t-1
                            behemoth::QConstraint::State cst;
                            if (r.con) cst = r.con->state();
                            for (int t = 0; t < T; ++t) {
                                int Kt = K;
                                const QwenCand *pt = r.con ? con_filter(r, cst, cr + size_t(t) * K, Kt, g_ctmp) : cr + size_t(t) * K;
                                p[size_t(t)] = sampler_dist(pt, Kt, r.temperature, r.top_p, r.top_k);
                                if (r.con && t < kv && !r.con->advance(cst, r.drafts[size_t(t)])) cst.phase = behemoth::QConstraint::Wait;
                            }
                            const std::vector<int> dk(r.drafts.begin(), r.drafts.begin() + kv);
                            const std::vector<behemoth::SpecDist> qk(r.qds.begin(), r.qds.begin() + kv);
                            std::vector<int> okd;
                            const int j = behemoth::spec_verify(p, dk, qk, r.temperature <= 0, r.rng, emitted[size_t(i)], &okd);
                            for (int t = 0; t < kv && okd[size_t(t)] >= 0; ++t) {
                                acc_ema[t + 1] = 0.98 * acc_ema[t + 1] + 0.02 * double(okd[size_t(t)]);
                                ++dver[t + 1];
                                dacc[t + 1] += okd[size_t(t)];
                            }
                            acc[size_t(i)] = j;
                            ++r.nver;
                            r.nacc += j;
                            ++mtp_ver;
                            mtp_acc += j;
                        }
                        m.spec_accept(acc.data());
                        for (int i = 0; i < nv; ++i) {
                            Req &r = *running[vs[size_t(i)]];
                            r.drafts.clear();
                            r.qds.clear();
                            for (int t : emitted[size_t(i)]) {
                                const std::string why = accept(r, t);
                                if (!why.empty()) {
                                    done_now.push_back({vs[size_t(i)], why});
                                    break;
                                }
                            }
                        }
                    }
                }
                if (spec) {
                    for (auto &d : done_now) retire(d.first, d.second);
                    std::vector<int> ds, dl;  // next drafts (depth kd) of every sequence still decoding
                    for (int s : slots)
                        if (running.count(s)) {
                            ds.push_back(s);
                            dl.push_back(running[s]->last);
                        }
                    if (!ds.empty()) {
                        dcand.resize(ds.size() * size_t(K));
                        m.mtp_draft(ds.data(), dl.data(), int(ds.size()), dcand.data());
                        for (int dep = 0; dep < kd; ++dep) {
                            if (dep > 0) {
                                std::vector<int> pv;
                                for (int s : ds) pv.push_back(running[s]->drafts.back());
                                if (!m.mtp_draft_more(ds.data(), pv.data(), int(ds.size()), dcand.data())) break;
                            }
                            for (size_t i = 0; i < ds.size(); ++i) {
                                Req &r = *running[ds[i]];
                                int Kd = K;
                                const QwenCand *pd = dcand.data() + i * K;
                                if (r.con) {  // draft proposal under the grammar state after the earlier drafts
                                    behemoth::QConstraint::State cst = r.con->state();
                                    for (int d : r.drafts)
                                        if (!r.con->advance(cst, d)) cst.phase = behemoth::QConstraint::Wait;
                                    pd = con_filter(r, cst, pd, Kd, g_ctmp);
                                }
                                r.qds.push_back(sampler_dist(pd, Kd, r.temperature, r.top_p, r.top_k));
                                r.drafts.push_back(r.temperature <= 0 ? r.qds.back()[0].first : spec_draw(r.qds.back(), r.rng));
                            }
                        }
                    }
                    if (!vs.empty() && kv == kd && !mixed) note_step(int(vs.size()), kd, now_s() - ts0);
                    {
                        const double dms = (now_s() - ts0) * 1e3;
                        dec_ema = dec_ema > 0 ? 0.8 * dec_ema + 0.2 * dms : dms;
                        ++sch.steps;
                        roll.add(now_s(), 2, 1.0);
                        sch.dec_ms += dms;
                    }
                    if (++mtp_steps % 500 == 0)
                        std::fprintf(stderr,
                                     "qwen_worker: MTP %ld spec steps, %.3f drafts accepted / step; depth acceptance "
                                     "%.3f %.3f %.3f (ema %.3f %.3f %.3f)\n",
                                     mtp_steps, double(mtp_acc) / double(std::max(1L, mtp_ver)),
                                     double(dacc[1]) / double(std::max(1L, dver[1])),
                                     double(dacc[2]) / double(std::max(1L, dver[2])),
                                     double(dacc[3]) / double(std::max(1L, dver[3])), acc_ema[1], acc_ema[2], acc_ema[3]);
                    flush_out();
                    continue;
                }
            }
            for (int s : slots)
                if (running.count(s)) {
                    running[s]->drafts.clear();
                    running[s]->qds.clear();
                }
            const double tp0 = now_s();
            if (slots.empty() && parts.empty()) std::this_thread::sleep_for(std::chrono::microseconds(200));  // restores in flight
            std::vector<behemoth::QwenModel::MixedSeq> pq;
            if (!slots.empty() && feed_max > 0) {
                for (size_t i = 0; i < slots.size(); ++i) {
                    behemoth::QwenModel::MixedSeq x;
                    x.slot = slots[i];
                    x.tokens = toks.data() + i;
                    pq.push_back(x);
                }
                pick_feeds(feed_budget(int(slots.size())), pq);
                if (feed_slot.empty()) pq.clear();
            }
            bool pmixed = false;
            if (!pq.empty()) {
                if (cand.size() < (pq.size()) * size_t(K)) cand.resize(pq.size() * size_t(K));
                pmixed = m.decode_mixed(pq, cand.data());
            }
            if (!slots.empty()) {
                if (!pmixed && !m.decode_batch(slots.data(), toks.data(), int(slots.size()), cand.data())) {
                    // out of KV pages: finish the longest sequence and retry next iteration
                    int victim = slots[0];
                    for (int s : slots)
                        if (m.seq_len(s) > m.seq_len(victim)) victim = s;
                    retire(victim, "length");
                } else {
                    if (pmixed) after_feeds(pq, slots.size(), cand.data() + slots.size() * size_t(K), (now_s() - tp0) * 1e3);
                    else note_step(nd, 0, now_s() - tp0);
                    const double dms = (now_s() - tp0) * 1e3;
                    dec_ema = dec_ema > 0 ? 0.8 * dec_ema + 0.2 * dms : dms;
                    ++sch.steps;
                    roll.add(now_s(), 2, 1.0);
                    sch.dec_ms += dms;
                    for (size_t i = 0; i < slots.size(); ++i) {
                        Req &r = *running[slots[i]];
                        const int t = sample_r(r, cand.data() + i * K, K);
                        const std::string why = accept(r, t);
                        if (!why.empty()) retire(slots[i], why);
                    }
                }
            }
            flush_out();
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

// Qwen3.5 generation worker for tools/qwen_openai_server.py: loads the model once (tensor parallel
// over 2 GPUs or one GPU), then serves many requests concurrently with continuous batching: new
// requests are admitted between decode steps, prompts are prefilled in chunks interleaved with the
// batched decode steps, finished sequences are retired immediately.
// stdin  (JSON lines): {"id":"r1","tokens":[...],"max_new":N,"temperature":T,"top_p":P,"top_k":K,"seed":S,
//                       "stop":[ids]}   |   {"cancel":"r1"}
// stdout (JSON lines): {"ready":true,...} once, then {"id":"r1","t":id} per token and
//                      {"id":"r1","done":"stop|length|cancelled|error","prompt":n,"completion":n,"ttft_s":s,
//                       "decode_s":s}
// usage  : qwen_worker --model DIR [--gpus 0,1] [--tp] [--chunk N] [--max-context N] [--max-seqs N]
//          [--kv-tokens N] [--prefill-tokens N (prompt tokens per decode step, default chunk)]
//          [--kv bf16|k8v16|fp8 (KV cache element type; sets QWEN_KV, default fp8)]
//          [--mtp (MTP speculative decoding)] [--mtp-seqs N (spare DeltaNet state entries = max sequences
//           per verify pass at k = 1, default 32)] [--mtp-max N (use MTP only while <= N sequences decode;
//           0 = adaptive, default)] [--mtp-k N (max chained drafts per step, 1..3, default 3)]
// MTP: per step either a verify pass ([last, d1..dk] per sequence; greedy: exact-match acceptance of
// the longest draft prefix, sampling: the speculative acceptance rule min(1, p/q) per position with
// residual resampling at the first rejection, so the output distribution is the plain sampler's) +
// k chained MTP draft passes, or a plain decode pass. Adaptive mode picks k (0..kmax) per step from
// the expected tokens per step (per-depth acceptance EMAs) over the verify/plain step-time ratio of
// (batch size, k) (measured online, a measured TP2 R9700 table until both modes were seen).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "behemoth/qwen_model.hpp"
#include "behemoth/qwen_spec.hpp"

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
using behemoth::spec_draw;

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
    long kv_tokens = 0;
    bool use_mtp = false;
    int mtp_seqs = 32, mtp_max = 0, mtp_k = 3;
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
        else if (!std::strcmp(argv[i], "--mtp-k")) mtp_k = std::max(1, std::min(3, std::atoi(next().c_str())));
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
        emit(json{{"ready", true}, {"max_context", max_context}, {"max_seqs", max_seqs}, {"kv_tokens", pages * PT}});
        flush_out();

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

        auto finish = [&](Req &r, const std::string &reason) {
            const double t = now_s();
            json j{{"id", r.id}, {"done", reason}, {"prompt", r.toks.size()}, {"completion", r.ngen},
                   {"ttft_s", r.t_first > 0 ? r.t_first - r.t_arrive : 0.0},
                   {"decode_s", r.t_first > 0 ? t - r.t_first : 0.0}};
            if (r.nver > 0) j["mtp"] = {r.nacc, r.nver};
            emit(j);
        };
        auto retire = [&](int slot, const std::string &reason) {
            auto it = running.find(slot);
            finish(*it->second, reason);
            m.seq_free(slot);
            free_slots.push_back(slot);
            running.erase(it);
        };
        // accepts token t for r; returns the finish reason if r is done
        auto accept = [&](Req &r, int t) -> std::string {
            if (r.ngen == 0) r.t_first = now_s();
            ++r.ngen;
            r.last = t;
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
        // (qwen_eval --bench-batch --mtp-k k, ctx 1k / 8k mean)
        auto step_ratio = [&](int n, int k) -> double {
            const auto &ts = t_step[size_t(n)];
            if (ts[0] > 0 && ts[size_t(k)] > 0) return ts[size_t(k)] / ts[0];
            static const int bn[] = {1, 4, 8, 16, 24, 32};
            static const double br[4][6] = {{1, 1, 1, 1, 1, 1},
                                            {1.10, 1.155, 1.215, 1.305, 1.52, 1.58},
                                            {1.19, 1.315, 1.43, 1.785, 1e9, 1e9},
                                            {1.29, 1.45, 1.63, 2.2, 1e9, 1e9}};  // k 3: verify_max 10
            if (n <= 1) return br[k][0];
            for (int i = 1; i < 6; ++i)
                if (n <= bn[i])
                    return br[k][i - 1] + (br[k][i] - br[k][i - 1]) * double(n - bn[i - 1]) / double(bn[i] - bn[i - 1]);
            return 1e9;
        };
        // drafts per step for n decoding sequences (0 = plain)
        auto choose_k = [&](int n) -> int {
            int best = 0;
            double bv = 1.03;  // plain: 1 token per step (hysteresis for MTP)
            double e = 1, cum = 1;
            for (int k = 1; k <= mtp_k; ++k) {
                cum *= acc_ema[k];
                e += cum;
                if (n > m.verify_max(k)) break;
                const double v = e / step_ratio(n, k);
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
                    r->t_arrive = now_s();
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
            // admit: a free slot and KV pages for the prompt + some headroom
            while (!waiting.empty() && !free_slots.empty()) {
                Req &r = *waiting.front();
                const long need = long((r.toks.size() + std::min(r.max_new, 256) + PT - 1) / PT) + long(running.size());
                if (m.kv_pages_free() < need && !running.empty()) break;
                r.slot = free_slots.back();
                free_slots.pop_back();
                m.seq_start(r.slot);
                running[r.slot] = std::move(waiting.front());
                waiting.pop_front();
            }
            // prefill: oldest prefilling sequences first; while sequences are decoding, at most
            // prefill_tokens prompt tokens (whole chunks, >= 1 chunk) between two decode steps, so
            // short prompts are admitted several per step and a long one cannot stall the batch
            bool any_decoding = false;
            for (auto &kv : running) any_decoding |= kv.second->decoding;
            long budget = any_decoding ? prefill_tokens : long(chunk);
            std::vector<int> pre;
            for (auto &kv : running)
                if (!kv.second->decoding) pre.push_back(kv.first);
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
            // pack the next piece of several prompts into one forward pass (<= chunk rows); each
            // prompt is still split at the same chunk boundaries as when prefilled alone
            std::vector<behemoth::QwenModel::PrefillPart> parts;
            std::vector<int> part_slot;
            long rows = 0;
            for (int slot : pre) {
                Req &r = *running[slot];
                const size_t n = std::min<size_t>(size_t(chunk), r.toks.size() - r.prefilled);
                if (!parts.empty() && (rows + long(n) > chunk || long(n) > budget)) break;
                const bool fin = r.prefilled + n == r.toks.size();
                parts.push_back({slot, r.toks.data() + r.prefilled, n, fin, fin ? -1 : r.toks[r.prefilled + n]});
                part_slot.push_back(slot);
                rows += long(n);
                budget -= long(n);
            }
            if (!parts.empty()) {
                if (!m.prefill_multi(parts, cand.data())) {
                    retire(part_slot.back(), "error");  // no KV pages for the prompt
                } else {
                    int ci = 0;
                    for (size_t i = 0; i < parts.size(); ++i) {
                        Req &r = *running[part_slot[i]];
                        r.prefilled += parts[i].n;
                        if (!parts[i].want) continue;
                        r.decoding = true;
                        const int t = sample(cand.data() + size_t(ci++) * K, K, r.temperature, r.top_p, r.top_k, r.rng);
                        const std::string why = accept(r, t);
                        if (!why.empty()) retire(part_slot[i], why);
                    }
                    flush_out();
                }
            }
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
            if (kd > 0 && mtp_max <= 0) kd = choose_k(nd);  // adaptive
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
                if (!vs.empty()) {
                    const int nv = int(vs.size()), T = kv + 1;
                    vcand.resize(size_t(T * nv) * K);
                    if (!m.decode_verify(vs.data(), vt.data(), vd.data(), nv, kv, vcand.data())) {
                        spec = false;  // out of KV pages: plain step below retires a victim
                    } else {
                        std::vector<int> acc(static_cast<size_t>(nv));
                        std::vector<std::vector<int>> emitted(static_cast<size_t>(nv));
                        for (int i = 0; i < nv; ++i) {
                            Req &r = *running[vs[size_t(i)]];
                            const QwenCand *cr = vcand.data() + size_t(T * i) * K;
                            std::vector<behemoth::SpecDist> p(static_cast<size_t>(T));  // target distributions of rows 0..kv
                            for (int t = 0; t < T; ++t)
                                p[size_t(t)] = sampler_dist(cr + size_t(t) * K, K, r.temperature, r.top_p, r.top_k);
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
                                r.qds.push_back(sampler_dist(dcand.data() + i * K, K, r.temperature, r.top_p, r.top_k));
                                r.drafts.push_back(r.temperature <= 0 ? r.qds.back()[0].first : spec_draw(r.qds.back(), r.rng));
                            }
                        }
                    }
                    if (!vs.empty() && kv == kd) note_step(int(vs.size()), kd, now_s() - ts0);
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
            if (!slots.empty()) {
                if (!m.decode_batch(slots.data(), toks.data(), int(slots.size()), cand.data())) {
                    // out of KV pages: finish the longest sequence and retry next iteration
                    int victim = slots[0];
                    for (int s : slots)
                        if (m.seq_len(s) > m.seq_len(victim)) victim = s;
                    retire(victim, "length");
                } else {
                    note_step(nd, 0, now_s() - tp0);
                    for (size_t i = 0; i < slots.size(); ++i) {
                        Req &r = *running[slots[i]];
                        const int t = sample(cand.data() + i * K, K, r.temperature, r.top_p, r.top_k, r.rng);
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

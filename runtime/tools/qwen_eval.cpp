// Qwen3.5 eval: greedy generation + perplexity from a token file (int32 raw).
// usage: qwen_eval --model DIR [--tokens FILE] [--prompt FILE] [--greedy N] [--ppl FILE]
//          [--chunk N] [--device N] [--max-context N] [--window W [--stride S]] [--kv bf16|k8v16|fp8]
// --window: score W-token windows (state reset per window) every S tokens (default S = W - 64), the
// same windows as qwen35_ref / qwen_qt_ref --ppl (512 / 448), so the numbers are directly comparable.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include <hip/hip_runtime.h>
#include <unistd.h>

#include "behemoth/qwen_batch.hpp"
#include "behemoth/qwen_model.hpp"

static double behemoth_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::vector<int> load_tokens(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    size_t sz = size_t(f.tellg()) / 4;
    std::vector<int> t(sz);
    f.seekg(0);
    f.read(reinterpret_cast<char *>(t.data()), std::streamsize(sz * 4));
    return t;
}

// Greedy speculative decoding (MTP, k chained drafts per verify) of n prefilled sequences: last[i] =
// the token sampled from the prefill, generates until every sequence has >= G tokens (out[i] starts
// with last[i]). depth >= k: chained drafts computed per step (depth > k: measured only, not verified);
// per-depth conditional acceptance against the produced (greedy) output -> dv / da.
struct SpecStats {
    long verified = 0, accepted = 0, steps = 0;
    long dv[8] = {}, da[8] = {};  // depth j: drafts whose depths < j all matched / of those, j matched
    double t_verify = 0, t_draft = 0, t_more = 0;  // wall time in decode_verify / mtp_draft / mtp_draft_more
    void print_depths(const char *what) const {
        std::printf("  depth acceptance (%s):", what);
        double cum = 1;
        for (int j = 1; j < 8 && dv[j] > 0; ++j) {
            const double a = double(da[j]) / double(dv[j]);
            cum *= a;
            std::printf(" d%d %.3f (%ld/%ld, cum %.3f)", j, a, da[j], dv[j], cum);
        }
        std::printf("\n");
    }
};
static int g_mtp_k = 1, g_mtp_depth = 0;
static void spec_greedy(behemoth::QwenModel &m, const std::vector<int> &slots, std::vector<int> last, int G,
                        std::vector<std::vector<int>> &out, SpecStats &ss, int k = -1, int depth = -1) {
    if (k < 0) k = g_mtp_k;
    if (depth < 0) depth = g_mtp_depth;
    depth = std::max(depth, k);
    const int K = m.topk(), T = k + 1;
    const size_t n = slots.size();
    out.assign(n, {});
    for (size_t i = 0; i < n; ++i) out[i].push_back(last[i]);
    std::vector<behemoth::QwenCand> dc(n * K), vc(size_t(T) * n * K);
    std::vector<std::vector<int>> draft(n);
    struct Rec {
        size_t seq, o;
        std::vector<int> d;
    };
    std::vector<Rec> recs;
    auto make_drafts = [&](const std::vector<size_t> &act) {
        std::vector<int> s, l;
        for (size_t i : act) {
            s.push_back(slots[i]);
            l.push_back(last[i]);
            draft[i].clear();
        }
        double t0 = behemoth_now();
        m.mtp_draft(s.data(), l.data(), int(act.size()), dc.data());
        ss.t_draft += behemoth_now() - t0;
        for (size_t j = 0; j < act.size(); ++j) draft[act[j]].push_back(dc[j * K].id);
        t0 = behemoth_now();
        for (int d = 1; d < depth; ++d) {
            std::vector<int> pv;
            for (size_t i : act) pv.push_back(draft[i].back());
            if (!m.mtp_draft_more(s.data(), pv.data(), int(act.size()), dc.data()))
                throw std::runtime_error("mtp_draft_more: out of KV pages");
            for (size_t j = 0; j < act.size(); ++j) draft[act[j]].push_back(dc[j * K].id);
        }
        ss.t_more += behemoth_now() - t0;
        for (size_t i : act) recs.push_back({i, out[i].size() - 1, draft[i]});
    };
    {
        std::vector<size_t> all;
        for (size_t i = 0; i < n; ++i) all.push_back(i);
        make_drafts(all);
    }
    while (true) {
        std::vector<size_t> act;
        for (size_t i = 0; i < n; ++i)
            if (int(out[i].size()) < G) act.push_back(i);
        if (act.empty()) break;
        std::vector<int> s, t, d;
        for (size_t i : act) {
            s.push_back(slots[i]);
            t.push_back(last[i]);
            for (int j = 0; j < k; ++j) d.push_back(draft[i][size_t(j)]);
        }
        const int na = int(act.size()), vm = m.verify_max(k);
        for (int j0 = 0; j0 < na; j0 += vm) {  // verify passes of <= verify_max(k) sequences
            const int nj = std::min(vm, na - j0);
            const double tv = behemoth_now();
            if (!m.decode_verify(s.data() + j0, t.data() + j0, d.data() + size_t(j0) * k, nj, k, vc.data()))
                throw std::runtime_error("decode_verify: out of KV pages");
            ss.t_verify += behemoth_now() - tv;
            std::vector<int> a(static_cast<size_t>(nj));
            for (int j = 0; j < nj; ++j) {
                const size_t i = act[size_t(j0 + j)];
                const behemoth::QwenCand *c = vc.data() + size_t(T) * j * K;
                int acc = 0;
                while (acc < k && c[size_t(acc) * K].id == draft[i][size_t(acc)]) ++acc;
                a[size_t(j)] = acc;
                ++ss.verified;
                ss.accepted += acc;
                for (int q = 0; q < acc; ++q) out[i].push_back(draft[i][size_t(q)]);
                last[i] = c[size_t(acc) * K].id;
                out[i].push_back(last[i]);
            }
            m.spec_accept(a.data());
        }
        ++ss.steps;
        make_drafts(act);
    }
    for (const Rec &r : recs)
        for (int j = 1; j <= int(r.d.size()) && j < 8; ++j) {
            if (r.o + size_t(j) >= out[r.seq].size()) break;
            ++ss.dv[j];
            if (r.d[size_t(j - 1)] != out[r.seq][r.o + size_t(j)]) break;
            ++ss.da[j];
        }
}

int main(int argc, char **argv) {
    bool tp = false, mtp = false;
    int mtp_test = 0, mtp_seqs = 16;
    int prefix_test = 0, prefix_split = 0;
    struct PTest {
        int n, p;
        std::string file;
    };
    std::vector<PTest> ptests;
    std::string prefix_file;
    std::string mtp_file, bench_file;
    std::string model, prompt_file, tokens_file, ppl_file;
    std::string gpus;
    std::vector<int> bench;
    int bench_decode = 0;
    int serve_seqs = 0, bench_ctx = 1024, bench_steps = 32, btest_n = 0, btest_gen = 32;
    std::vector<int> bench_batch, bench_ks, bench_ctxs;
    struct SPpl {
        int p = 0, n = 0, cnt = 0;
        std::string file;
    };
    std::vector<SPpl> sppl;  // --serve-ppl (repeatable)
    std::vector<int> tail_ctxs, tail_rows, flash_impls{0};  // --bench-tail ctxs rows, --bench-flash impls
    int tail_cold_max = 32768;
    auto int_list = [](const std::string &v) {
        std::vector<int> r;
        for (size_t p = 0; p < v.size();) {
            size_t q = v.find(',', p);
            if (q == std::string::npos) q = v.size();
            r.push_back(std::atoi(v.substr(p, q - p).c_str()));
            p = q + 1;
        }
        return r;
    };
    std::string btest_file;
    int decode_ppl = 0;  // --window scoring through decode steps after a decode_ppl-token prefill
    int greedy = 0, chunk = 256, device = 0, max_context = 8192, window = 0, stride = 0;
    for (int i = 1; i < argc; ++i) {
        auto next = [&]() -> std::string { return argv[++i]; };
        if (!std::strcmp(argv[i], "--model")) model = next();
        else if (!std::strcmp(argv[i], "--prompt")) prompt_file = next();
        else if (!std::strcmp(argv[i], "--tokens")) tokens_file = next();
        else if (!std::strcmp(argv[i], "--ppl")) ppl_file = next();
        else if (!std::strcmp(argv[i], "--greedy")) greedy = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--chunk")) chunk = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--device")) device = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--gpus")) gpus = next();
        else if (!std::strcmp(argv[i], "--tp")) tp = true;
        else if (!std::strcmp(argv[i], "--bench-prefill")) bench.push_back(std::atoi(next().c_str()));
        else if (!std::strcmp(argv[i], "--bench-decode")) bench_decode = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--max-context")) max_context = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--serve-seqs")) serve_seqs = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--bench-batch")) {
            std::string v = next();
            for (size_t p = 0; p < v.size();) {
                size_t q = v.find(',', p);
                if (q == std::string::npos) q = v.size();
                bench_batch.push_back(std::atoi(v.substr(p, q - p).c_str()));
                p = q + 1;
            }
        }
        else if (!std::strcmp(argv[i], "--bench-ctx")) bench_ctx = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--bench-ks")) bench_ks = int_list(next());
        else if (!std::strcmp(argv[i], "--serve-ppl")) {
            SPpl sp;
            sp.p = std::atoi(next().c_str());
            sp.n = std::atoi(next().c_str());
            sp.cnt = std::atoi(next().c_str());
            sp.file = next();
            sppl.push_back(sp);
        }
        else if (!std::strcmp(argv[i], "--bench-ctxs")) bench_ctxs = int_list(next());
        else if (!std::strcmp(argv[i], "--bench-tail")) { tail_ctxs = int_list(next()); tail_rows = int_list(next()); }
        else if (!std::strcmp(argv[i], "--bench-flash")) flash_impls = int_list(next());
        else if (!std::strcmp(argv[i], "--bench-tail-cold-max")) tail_cold_max = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--bench-steps")) bench_steps = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--batch-test")) { btest_n = std::atoi(next().c_str()); btest_file = next(); }
        else if (!std::strcmp(argv[i], "--batch-test-gen")) btest_gen = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--window")) window = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--stride")) stride = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--kv")) setenv("QWEN_KV", next().c_str(), 1);
        else if (!std::strcmp(argv[i], "--decode-ppl")) decode_ppl = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--mtp")) mtp = true;
        else if (!std::strcmp(argv[i], "--mtp-seqs")) mtp_seqs = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--mtp-test")) { mtp_test = std::atoi(next().c_str()); mtp_file = next(); }
        else if (!std::strcmp(argv[i], "--bench-file")) bench_file = next();
        else if (!std::strcmp(argv[i], "--prefix-test")) {  // repeatable
            PTest t;
            t.n = std::atoi(next().c_str());
            t.p = std::atoi(next().c_str());
            t.file = next();
            ptests.push_back(t);
            prefix_test = t.n;
        }
        else if (!std::strcmp(argv[i], "--mtp-k")) g_mtp_k = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--mtp-depth")) g_mtp_depth = std::atoi(next().c_str());
        else { std::fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
    if (model.empty()) {
        std::fprintf(stderr,
                     "usage: qwen_eval --model DIR [--prompt FILE] [--greedy N] [--ppl FILE] "
                     "[--chunk N] [--device N]\n");
        return 1;
    }
    try {
        std::vector<int> devs{device};
        if (!gpus.empty()) {
            devs.clear();
            for (size_t p = 0; p < gpus.size();) {
                size_t q = gpus.find(',', p);
                if (q == std::string::npos) q = gpus.size();
                devs.push_back(std::atoi(gpus.substr(p, q - p).c_str()));
                p = q + 1;
            }
        }
        double tl = behemoth_now();
        behemoth::QwenServeOptions so;
        so.max_seqs = serve_seqs;
        so.mtp = mtp;
        so.mtp_seqs = mtp_seqs;
        if (prefix_test > 0) so.snap_entries = 4;
        behemoth::QwenModel m(model, devs, chunk, max_context, tp, so);
        if (mtp) std::printf("MTP head %s (verify <= %d seqs)\n", m.has_mtp() ? "loaded" : "NOT FOUND", m.mtp_seqs());
        std::printf("load %.1f s on %zu gpu(s)\n", behemoth_now() - tl, devs.size());
        if (serve_seqs > 0) {
            const long pages = m.kv_pages_total();
            std::printf("serving: %d slots, KV pool %ld pages = %ld tokens; max concurrent seqs @8k %ld, @32k %ld\n",
                        m.max_seqs(), pages, pages * m.page_tokens(),
                        std::min<long>(m.max_seqs(), pages / ((8192 + 63) / 64)),
                        std::min<long>(m.max_seqs(), pages / ((32768 + 63) / 64)));
            const int K = m.topk();
            // --bench-tail ctxs rows: serving prefill (prefill_multi, one part) of a cold ctx-token prompt (timed
            // per chunk), then tails of R rows at that context (forked copies, best of 3); per flash impl
            // (--bench-flash 0,1: v2 / v1)
            for (int bctx : tail_ctxs) {
                auto bt = bench_file.empty() ? std::vector<int>{} : load_tokens(bench_file);
                int maxr = 0;
                for (int r : tail_rows) maxr = std::max(maxr, r);
                std::vector<int> toks(size_t(bctx + maxr));
                for (size_t i = 0; i < toks.size(); ++i) toks[i] = bt.empty() ? 1000 + int(i * 7919 % 100000) : bt[i % bt.size()];
                std::vector<behemoth::QwenCand> c0(static_cast<size_t>(K));
                const int src = m.max_seqs() - 1;
                // cold prefill: the first impl always, the others up to --bench-tail-cold-max tokens
                for (size_t ii = flash_impls.size(); ii-- > 0;) {
                    const int impl = flash_impls[ii];
                    if (ii > 0 && bctx > tail_cold_max) continue;
                    behemoth::q_flash_impl(impl);
                    m.seq_start(src);
                    const double t0 = behemoth_now();
                    double tl = t0;
                    int pl = 0;
                    for (int p = 0; p < bctx;) {
                        const int n = std::min(m.chunk(), bctx - p);
                        std::vector<behemoth::QwenModel::PrefillPart> parts{{src, toks.data() + p, size_t(n), p + n == bctx,
                                                                              p + n == bctx ? -1 : toks[size_t(p + n)]}};
                        if (!m.prefill_multi(parts, c0.data())) throw std::runtime_error("bench-tail: out of pages");
                        p += n;
                        if (p - pl >= 16384 || p == bctx) {
                            const double tn = behemoth_now();
                            std::printf("tail impl %d cold ctx %6d: rows %6d..%6d %.0f tok/s (cum %.2f s)\n", impl, bctx, pl, p,
                                        (p - pl) / (tn - tl), tn - t0);
                            tl = tn;
                            pl = p;
                        }
                    }
                    std::printf("tail impl %d cold ctx %6d: %.2f s, %.0f tok/s\n", impl, bctx, behemoth_now() - t0,
                                bctx / (behemoth_now() - t0));
                    std::fflush(stdout);
                    if (ii > 0) m.seq_free(src);
                }
                for (int impl : flash_impls) {
                    behemoth::q_flash_impl(impl);
                    for (int R : tail_rows) {
                        double best = 1e9;
                        for (int rep = 0; rep < 3; ++rep) {
                            m.seq_fork(src, 0);
                            for (int d : devs) {  // the fork's copies are not part of the timing
                                (void)hipSetDevice(d);
                                (void)hipDeviceSynchronize();
                            }
                            usleep(20000);  // gap: separates the passes in a kernel trace
                            std::vector<behemoth::QwenModel::PrefillPart> parts{{0, toks.data() + bctx, size_t(R), true, -1}};
                            const double ts = behemoth_now();
                            if (!m.prefill_multi(parts, c0.data())) throw std::runtime_error("bench-tail: out of pages");
                            best = std::min(best, behemoth_now() - ts);
                            m.seq_free(0);
                        }
                        std::printf("tail impl %d ctx %6d rows %5d: %.1f ms, %.0f tok/s\n", impl, bctx, R, best * 1e3, R / best);
                        std::fflush(stdout);
                    }
                }
                m.seq_free(src);
            }
            if (!tail_ctxs.empty()) behemoth::q_flash_impl(std::getenv("QWEN_FLASH_V1") ? 1 : 0);  // back to the env choice
            // --bench-ks k,..: per context (--bench-ctxs) one prefill into the last slot, forked to slots
            // 0..B-1 per (B, k) run; k = 0 plain decode, k >= 1 MTP greedy with k drafts per verify
            for (int bctx : bench_ctxs.empty() || bench_ks.empty() ? std::vector<int>{} : bench_ctxs) {
                const int src = m.max_seqs() - 1;
                std::vector<int> ctx(static_cast<size_t>(bctx));
                auto bt = bench_file.empty() ? std::vector<int>{} : load_tokens(bench_file);
                for (int i = 0; i < bctx; ++i) ctx[size_t(i)] = bt.empty() ? 1000 + (i * 7919) % 100000 : bt[size_t(i) % bt.size()];
                std::vector<behemoth::QwenCand> c0(static_cast<size_t>(K));
                m.seq_start(src);
                const double tp0 = behemoth_now();
                m.seq_prefill(src, ctx.data(), ctx.size(), c0.data());
                std::printf("kbench ctx %d: prefill %.2f s\n", bctx, behemoth_now() - tp0);
                for (int B : bench_batch) {
                    if (B > src) continue;
                    for (int k : bench_ks) {
                        const long need = long(B) * ((bctx + 4 * bench_steps + 8 + 63) / 64);
                        if (need > m.kv_pages_free() || (k > 0 && (!m.has_mtp() || m.verify_max(k) < 1))) {
                            std::printf("kbench ctx %d B %2d k %d: skipped\n", bctx, B, k);
                            continue;
                        }
                        std::vector<int> slots(static_cast<size_t>(B));
                        for (int b = 0; b < B; ++b) {
                            slots[size_t(b)] = b;
                            m.seq_fork(src, b);
                        }
                        std::vector<behemoth::QwenCand> cand(size_t(B) * K);
                        double dt = 0, tps = 1;
                        long steps = 0;
                        if (k == 0) {
                            std::vector<int> toks(static_cast<size_t>(B), c0[0].id);
                            m.decode_batch(slots.data(), toks.data(), B, cand.data());  // warm (graph capture)
                            const double t0 = behemoth_now();
                            for (int i = 0; i < bench_steps; ++i) {
                                for (int b = 0; b < B; ++b) toks[size_t(b)] = cand[size_t(b) * K].id;
                                if (!m.decode_batch(slots.data(), toks.data(), B, cand.data())) throw std::runtime_error("out of pages");
                            }
                            dt = behemoth_now() - t0;
                            steps = bench_steps;
                        } else {
                            std::vector<int> last(size_t(B), c0[0].id);
                            std::vector<std::vector<int>> out;
                            SpecStats warm, ss;
                            spec_greedy(m, slots, last, 4, out, warm, k, k);
                            for (int b = 0; b < B; ++b) last[size_t(b)] = out[size_t(b)].back();
                            const double t0 = behemoth_now();
                            spec_greedy(m, slots, last, bench_steps, out, ss, k, k);
                            dt = behemoth_now() - t0;
                            steps = ss.steps;
                            long toks_out = 0;
                            for (auto &o : out) toks_out += long(o.size()) - 1;
                            tps = double(toks_out) / double(B) / double(steps);
                        }
                        const double step = dt / double(steps);
                        std::printf("kbench ctx %6d B %2d k %d: step %.2f ms, %.2f tok/step/seq, %.1f tok/s/seq, agg %.1f tok/s\n",
                                    bctx, B, k, step * 1e3, tps, tps / step, B * tps / step);
                        std::fflush(stdout);
                        for (int b = 0; b < B; ++b) m.seq_free(b);
                    }
                }
                m.seq_free(src);
            }
            for (int B : bench_ks.empty() ? bench_batch : std::vector<int>{}) {  // aggregate decode throughput: one prefilled context forked to B slots
                if (B > m.max_seqs()) continue;
                const long need = long(B) * ((bench_ctx + bench_steps + 2 + 63) / 64);
                if (need > m.kv_pages_free()) {
                    std::printf("batch %2d ctx %d: skipped (needs %ld KV pages, %ld free)\n", B, bench_ctx, need, m.kv_pages_free());
                    continue;
                }
                std::vector<int> ctx(static_cast<size_t>(bench_ctx));
                for (int i = 0; i < bench_ctx; ++i) ctx[size_t(i)] = 1000 + (i * 7919) % 100000;
                if (!bench_file.empty()) {  // real text context (meaningful MTP acceptance)
                    auto bt = load_tokens(bench_file);
                    for (int i = 0; i < bench_ctx; ++i) ctx[size_t(i)] = bt[size_t(i) % bt.size()];
                }
                std::vector<behemoth::QwenCand> cand(size_t(B) * K);
                m.seq_start(0);
                double t0 = behemoth_now();
                m.seq_prefill(0, ctx.data(), ctx.size(), cand.data());
                double t1 = behemoth_now();
                for (int b = 1; b < B; ++b) m.seq_fork(0, b);
                std::vector<int> slots(static_cast<size_t>(B)), toks(static_cast<size_t>(B), 11);
                for (int b = 0; b < B; ++b) slots[size_t(b)] = b;
                m.decode_batch(slots.data(), toks.data(), B, cand.data());  // warm (graph capture)
                double t2 = behemoth_now();
                for (int i = 0; i < bench_steps; ++i) {
                    for (int b = 0; b < B; ++b) toks[size_t(b)] = cand[size_t(b) * K].id;
                    if (!m.decode_batch(slots.data(), toks.data(), B, cand.data())) throw std::runtime_error("out of pages");
                }
                double t3 = behemoth_now();
                const double step = (t3 - t2) / bench_steps;
                std::printf("batch %2d ctx %d: prefill %.2f s, step %.2f ms, %.1f tok/s/seq, aggregate %.1f tok/s\n", B,
                            bench_ctx, t1 - t0, step * 1e3, 1.0 / step, B / step);
                std::fflush(stdout);
                for (int b = 0; b < B; ++b) m.seq_free(b);
                if (m.has_mtp()) {  // same context, speculative greedy decoding
                    m.seq_start(0);
                    m.seq_prefill(0, ctx.data(), ctx.size(), cand.data());
                    for (int b = 1; b < B; ++b) m.seq_fork(0, b);
                    std::vector<int> last(size_t(B), cand[0].id);
                    std::vector<std::vector<int>> out;
                    SpecStats warm, ss;
                    spec_greedy(m, slots, last, 4, out, warm);  // graph capture
                    for (int b = 0; b < B; ++b) last[size_t(b)] = out[size_t(b)].back();
                    // continue from where the warm-up stopped: rebuild drafts inside spec_greedy
                    const double t4 = behemoth_now();
                    spec_greedy(m, slots, last, bench_steps, out, ss);
                    const double t5 = behemoth_now();
                    long toks_out = 0;
                    for (auto &o : out) toks_out += long(o.size()) - 1;
                    const double sstep = (t5 - t4) / double(ss.steps);
                    std::printf("batch %2d ctx %d MTP: step %.2f ms, accept %.3f (%.2f tok/step/seq), %.1f tok/s/seq, "
                                "aggregate %.1f tok/s (%.2fx)\n",
                                B, bench_ctx, sstep * 1e3, double(ss.accepted) / double(std::max(1L, ss.verified)),
                                double(toks_out) / double(B) / double(ss.steps), double(toks_out) / B / (t5 - t4),
                                double(toks_out) / (t5 - t4), double(toks_out) / (t5 - t4) / (B / step));
                    ss.print_depths("bench");
                    std::printf("  per step: verify %.2f ms, draft %.2f ms, chained drafts %.2f ms\n",
                                ss.t_verify * 1e3 / double(ss.steps), ss.t_draft * 1e3 / double(ss.steps + 1),
                                ss.t_more * 1e3 / double(ss.steps + 1));
                    std::fflush(stdout);
                    for (int b = 0; b < B; ++b) m.seq_free(b);
                }
            }
            // --serve-ppl P N n file: teacher-forced decode through the serving path (decode_batch, batched
            // decode attention): n sequences at evenly spaced offsets, P-token prefill, N scored decode steps.
            // NLL from the merged top-K candidates: lse(top K) - logit(target); a target outside the top K
            // counts as lse - (K-th logit) (lower bound; misses reported)
            for (const SPpl &sp : sppl) {
                auto toks = load_tokens(sp.file);
                const int P = sp.p, N = sp.n, n = std::min(sp.cnt, m.max_seqs());
                const size_t span = size_t(P) + N + 1;
                if (toks.size() < span) throw std::runtime_error("--serve-ppl: file too short");
                const size_t stride = n > 1 ? (toks.size() - span) / size_t(n - 1) : 0;
                std::vector<behemoth::QwenCand> cand(size_t(n) * K);
                std::vector<int> slots(static_cast<size_t>(n)), cur(static_cast<size_t>(n));
                double nll = 0;
                long cnt = 0, miss = 0;
                auto score = [&](int b, int target) {
                    const behemoth::QwenCand *c = cand.data() + size_t(b) * K;
                    double mx = c[0].logit, se = 0, lt = c[K - 1].logit;
                    for (int i = 0; i < K; ++i) se += std::exp(double(c[i].logit) - mx);
                    bool hit = false;
                    for (int i = 0; i < K; ++i)
                        if (c[i].id == target) { lt = c[i].logit; hit = true; break; }
                    miss += !hit;
                    nll += mx + std::log(se) - lt;
                    ++cnt;
                };
                const double t0 = behemoth_now();
                for (int b = 0; b < n; ++b) {
                    slots[size_t(b)] = b;
                    m.seq_start(b);
                    m.seq_prefill(b, toks.data() + size_t(b) * stride, size_t(P), cand.data() + size_t(b) * K);
                }
                for (int t = 0; t < N; ++t) {
                    for (int b = 0; b < n; ++b) {
                        const size_t o = size_t(b) * stride + size_t(P) + size_t(t);
                        score(b, toks[o]);
                        cur[size_t(b)] = toks[o];
                    }
                    if (t + 1 < N && !m.decode_batch(slots.data(), cur.data(), n, cand.data())) throw std::runtime_error("out of pages");
                }
                std::printf("serve ppl (top-%d) %zu-token prefill + %d decode steps x %d seqs: %.4f (%ld predictions, %ld outside top-%d, %.1f s)\n",
                            K, size_t(P), N, n, std::exp(nll / double(cnt)), cnt, miss, K, behemoth_now() - t0);
                for (int b = 0; b < n; ++b) m.seq_free(b);
            }
            // greedy through the serving path (B = 1); --prompt a,b,c: one line per file
            for (size_t p0 = 0; greedy > 0 && p0 < prompt_file.size();) {
                size_t p1 = prompt_file.find(',', p0);
                if (p1 == std::string::npos) p1 = prompt_file.size();
                const std::string pf = prompt_file.substr(p0, p1 - p0);
                p0 = p1 + 1;
                auto toks = load_tokens(pf);
                std::vector<behemoth::QwenCand> cand(static_cast<size_t>(K));
                m.seq_start(0);
                m.seq_prefill(0, toks.data(), toks.size(), cand.data());
                int slot = 0;
                std::printf("serve greedy %d %s:", greedy, pf.c_str());
                for (int g = 0; g < greedy; ++g) {
                    int t = cand[0].id;
                    std::printf(" %d", t);
                    if (g + 1 < greedy) m.decode_batch(&slot, &t, 1, cand.data());
                }
                std::printf("\n");
                std::fflush(stdout);
                m.seq_free(0);
            }
            if (btest_n > 0) {  // batch invariance: greedy alone vs together
                auto src = load_tokens(btest_file);
                std::vector<std::vector<int>> prompts;
                size_t off = 0;
                for (int i = 0; i < btest_n; ++i) {
                    const size_t len = size_t(17 + (i * 97) % 900);
                    if (off + len > src.size()) off = 0;
                    prompts.emplace_back(src.begin() + long(off), src.begin() + long(off + len));
                    off += len;
                }
                const int G = btest_gen;
                std::vector<std::vector<int>> alone(prompts.size()), batch(prompts.size());
                std::vector<std::vector<float>> gaps(prompts.size());
                std::vector<behemoth::QwenCand> cand(size_t(btest_n) * K);
                for (size_t i = 0; i < prompts.size(); ++i) {
                    m.seq_start(0);
                    m.seq_prefill(0, prompts[i].data(), prompts[i].size(), cand.data());
                    int slot = 0;
                    for (int g = 0; g < G; ++g) {
                        int t = cand[0].id;
                        alone[i].push_back(t);
                        gaps[i].push_back(cand[0].logit - cand[1].logit);
                        if (g + 1 < G) m.decode_batch(&slot, &t, 1, cand.data());
                    }
                }
                double t0 = behemoth_now();
                std::vector<int> slots, toks(prompts.size());
                {  // prefill packed several prompts per pass (prefill_multi), as the worker does
                    size_t i = 0;
                    std::vector<size_t> done(prompts.size(), 0);
                    for (size_t p = 0; p < prompts.size(); ++p) {
                        m.seq_start(int(p));
                        slots.push_back(int(p));
                    }
                    std::vector<behemoth::QwenCand> pc(prompts.size() * K);
                    while (i < prompts.size()) {
                        std::vector<behemoth::QwenModel::PrefillPart> parts;
                        std::vector<size_t> who;
                        long rows = 0;
                        for (size_t p = i; p < prompts.size(); ++p) {
                            const size_t n = std::min<size_t>(size_t(m.chunk()), prompts[p].size() - done[p]);
                            if (!parts.empty() && rows + long(n) > m.chunk()) break;
                            parts.push_back({int(p), prompts[p].data() + done[p], n, done[p] + n == prompts[p].size()});
                            who.push_back(p);
                            rows += long(n);
                        }
                        m.prefill_multi(parts, pc.data());
                        int ci = 0;
                        for (size_t q = 0; q < parts.size(); ++q) {
                            done[who[q]] += parts[q].n;
                            if (parts[q].want) {
                                std::copy(pc.begin() + long(ci) * K, pc.begin() + long(ci + 1) * K, cand.begin() + long(who[q]) * K);
                                ++ci;
                            }
                        }
                        while (i < prompts.size() && done[i] == prompts[i].size()) ++i;
                    }
                }
                for (int g = 0; g < G; ++g) {
                    for (size_t i = 0; i < prompts.size(); ++i) {
                        toks[i] = cand[i * K].id;
                        batch[i].push_back(toks[i]);
                    }
                    if (g + 1 < G) m.decode_batch(slots.data(), toks.data(), int(prompts.size()), cand.data());
                }
                if (const char *dp = std::getenv("QWEN_BTEST_DUMP")) {
                    FILE *f = std::fopen(dp, "w");
                    for (auto &v : alone) {
                        for (int t : v) std::fprintf(f, "%d ", t);
                        std::fprintf(f, "\n");
                    }
                    std::fclose(f);
                }
                int same = 0;
                for (size_t i = 0; i < prompts.size(); ++i) {
                    int d = -1;
                    for (int g = 0; g < G; ++g)
                        if (alone[i][size_t(g)] != batch[i][size_t(g)]) {
                            d = g;
                            break;
                        }
                    if (d < 0) ++same;
                    else std::printf("  prompt %zu (len %zu): diverges at %d (alone top1-top2 gap %.4f)\n", i,
                                     prompts[i].size(), d, gaps[i][size_t(d)]);
                }
                std::printf("batch test: %d prompts x %d greedy tokens: %d identical alone vs batched (%.1f s batched)\n",
                            btest_n, G, same, behemoth_now() - t0);
            }
            int pt_maxp = 0;
            for (const PTest &t : ptests) pt_maxp = std::max(pt_maxp, (t.p + m.page_tokens() - 1) / m.page_tokens());
            if (!ptests.empty()) m.host_reserve(size_t(pt_maxp), 2);
            for (const PTest &pt : ptests) {  // prefix cache: restored state + KV + tail prefill == cold prefill (bits)
                // --prefix-test N P FILE: prompt = first N tokens of FILE, resume point P
                const auto src = load_tokens(pt.file);
                const int N = pt.n, P = pt.p, G = btest_gen;
                if (N > int(src.size()) || P < 1 || P >= N) throw std::runtime_error("--prefix-test: bad N / P");
                std::vector<int> prompt(src.begin(), src.begin() + N);
                std::vector<behemoth::QwenCand> cand(static_cast<size_t>(K));
                // prefill [from, to) of slot in pieces cut at `cuts` (absolute positions) and the chunk size
                auto prefill = [&](int slot, int from, int to, std::vector<int> cuts) {
                    cuts.push_back(to);
                    std::sort(cuts.begin(), cuts.end());
                    int at = from;
                    for (int c : cuts) {
                        while (at < std::min(c, to)) {
                            const int n = std::min(m.chunk(), std::min(c, to) - at);
                            const bool fin = at + n == N;
                            behemoth::QwenModel::PrefillPart pp{slot, prompt.data() + at, size_t(n), fin, fin ? -1 : prompt[size_t(at + n)]};
                            if (!m.prefill_multi({pp}, cand.data())) throw std::runtime_error("prefix test: out of pages");
                            at += n;
                        }
                    }
                };
                auto greedy_from = [&](int slot) {
                    std::vector<int> out;
                    std::vector<behemoth::QwenCand> c = cand;
                    for (int g = 0; g < G; ++g) {
                        int t = c[0].id;
                        out.push_back(t);
                        if (g + 1 < G) m.decode_batch(&slot, &t, 1, c.data());
                    }
                    return out;
                };
                auto same_cand = [&](const std::vector<behemoth::QwenCand> &a, const std::vector<behemoth::QwenCand> &b) {
                    for (int i = 0; i < K; ++i)
                        if (a[size_t(i)].id != b[size_t(i)].id || std::memcmp(&a[size_t(i)].logit, &b[size_t(i)].logit, 4)) return false;
                    return true;
                };
                int fails = 0;
                auto report = [&](const char *what, bool ok) {
                    std::printf("prefix test %s: %s\n", what, ok ? "PASS" : "FAIL");
                    std::fflush(stdout);
                    fails += !ok;
                };
                // A: cold, chunk split from 0
                m.seq_start(0);
                prefill(0, 0, N, {});
                const auto cA = cand;
                const auto gA = greedy_from(0);
                m.seq_free(0);
                // B: cold, split at P and odd places (incl. pieces < 16 rows)
                m.seq_start(0);
                prefill(0, 0, N, {P, P + 5, P + 13, std::min(N - 1, P + 777)});
                report("split invariance (cold split at P, P+5, P+13, P+777 vs chunk split): logits bits", same_cand(cA, cand));
                m.seq_free(0);
                // C: GPU tier: prefill [0, P) in slot 0, snapshot, hand the pages to slot 1, tail there
                m.seq_start(0);
                prefill(0, 0, P, {});
                m.snap_save(0, 0);
                auto pages = m.seq_take_pages(0);
                m.seq_free(0);
                m.seq_start(1);
                m.snap_load(0, 1, P);
                m.seq_resume(1, pages, P, prompt[size_t(P)]);
                prefill(1, P, N, {});
                report("GPU snapshot + pages, tail prefill vs cold: logits bits", same_cand(cA, cand));
                report("GPU restore: greedy tokens identical", greedy_from(1) == gA);
                m.seq_free(1);
                // D: host tier: prefill [0, P), save pages + snapshot to host, free, restore into other
                // pages of another slot
                const int np = (P + m.page_tokens() - 1) / m.page_tokens();
                std::printf("host arena %d of %d pages + 2 snapshots (page %zu B, snapshot %zu B per GPU)\n", np, pt_maxp,
                            m.kv_page_bytes(), m.snap_bytes());
                std::vector<int> hostp(static_cast<size_t>(np));
                for (int i = 0; i < np; ++i) hostp[size_t(i)] = i;
                auto hog = m.pages_alloc(7);  // restore lands on different physical pages
                m.seq_start(0);
                prefill(0, 0, P, {});
                m.snap_save(0, 1);
                float ms1 = 0, ms2 = 0;
                const uint64_t x1 = m.xfer_pages(true, m.seq_pages(0), hostp), x2 = m.xfer_snap_save(1, 1);
                while (!m.xfer_poll(x1, &ms1)) {}
                while (!m.xfer_poll(x2, &ms2)) {}
                std::printf("save %d pages: %.2f ms GPU (%.1f GB/s per GPU), snapshot %.2f ms\n", np, ms1,
                            double(np) * double(m.kv_page_bytes()) / (ms1 * 1e6), ms2);
                m.seq_free(0);
                m.pages_free(hog);
                m.seq_start(2);
                auto rp = m.pages_alloc(np);
                std::reverse(rp.begin(), rp.end());
                const uint64_t y1 = m.xfer_pages(false, rp, hostp), y2 = m.xfer_snap_restore(1, 2, P);
                while (!m.xfer_poll(y1, &ms1)) {}
                while (!m.xfer_poll(y2, &ms2)) {}
                std::printf("restore %d pages: %.2f ms GPU (%.1f GB/s per GPU), snapshot %.2f ms\n", np, ms1,
                            double(np) * double(m.kv_page_bytes()) / (ms1 * 1e6), ms2);
                m.seq_resume(2, rp, P, prompt[size_t(P)]);
                prefill(2, P, N, {});
                report("host restore (permuted pages), tail prefill vs cold: logits bits", same_cand(cA, cand));
                if (m.has_mtp()) {  // MTP after a restore: greedy spec == plain greedy of the cold run
                    std::vector<std::vector<int>> o;
                    SpecStats ss;
                    spec_greedy(m, {2}, {cand[0].id}, G, o, ss);
                    o[0].resize(size_t(G));
                    report("MTP speculative greedy after host restore == cold plain greedy", o[0] == gA);
                    std::printf("  (MTP accept %.3f)\n", double(ss.accepted) / double(std::max(1L, ss.verified)));
                } else {
                    report("host restore: greedy tokens identical", greedy_from(2) == gA);
                }
                m.seq_free(2);
                std::printf("prefix test N %d P %d: %s\n", N, P, fails ? "FAILED" : "all passed");
            }
            if (mtp_test > 0 && m.has_mtp()) {  // greedy MTP speculative == greedy plain (alone and batched)
                std::vector<behemoth::QwenCand> cand(static_cast<size_t>(K));
                std::vector<std::vector<int>> prompts;
                if (mtp_file.find(',') != std::string::npos) {  // a,b,c: each file is one prompt (chat)
                    for (size_t p0 = 0; p0 < mtp_file.size() && int(prompts.size()) < mtp_test;) {
                        size_t p1 = mtp_file.find(',', p0);
                        if (p1 == std::string::npos) p1 = mtp_file.size();
                        prompts.push_back(load_tokens(mtp_file.substr(p0, p1 - p0)));
                        p0 = p1 + 1;
                    }
                } else {
                    auto src = load_tokens(mtp_file);
                    size_t off = 0;
                    for (int i = 0; i < mtp_test; ++i) {
                        const size_t len = size_t(17 + (i * 97) % 900);
                        if (off + len > src.size()) off = 0;
                        prompts.emplace_back(src.begin() + long(off), src.begin() + long(off + len));
                        off += len;
                    }
                }
                const int G = btest_gen;
                std::vector<std::vector<int>> plain(prompts.size());
                for (size_t i = 0; i < prompts.size(); ++i) {
                    m.seq_start(0);
                    m.seq_prefill(0, prompts[i].data(), prompts[i].size(), cand.data());
                    int slot = 0;
                    for (int g = 0; g < G; ++g) {
                        int t = cand[0].id;
                        plain[i].push_back(t);
                        if (g + 1 < G) m.decode_batch(&slot, &t, 1, cand.data());
                    }
                    m.seq_free(0);
                }
                auto compare = [&](const std::vector<std::vector<int>> &spec, const char *what, const SpecStats &ss, double dt) {
                    int same = 0;
                    for (size_t i = 0; i < prompts.size(); ++i) {
                        int d = -1;
                        for (int g = 0; g < G; ++g)
                            if (plain[i][size_t(g)] != spec[i][size_t(g)]) {
                                d = g;
                                break;
                            }
                        if (d < 0) ++same;
                        else std::printf("  %s prompt %zu: MTP diverges from plain at %d\n", what, i, d);
                    }
                    std::printf("mtp test (%s): %zu prompts x %d greedy tokens: %d identical to plain decode; accept %.3f "
                                "(%ld / %ld), %.2f tok/step (%.1f s)\n",
                                what, prompts.size(), G, same, double(ss.accepted) / double(std::max(1L, ss.verified)),
                                ss.accepted, ss.verified, double(ss.verified + ss.accepted) / double(std::max(1L, ss.verified)), dt);
                    ss.print_depths(what);
                };
                {  // alone: one sequence at a time
                    std::vector<std::vector<int>> spec(prompts.size());
                    SpecStats ss;
                    const double t0 = behemoth_now();
                    for (size_t i = 0; i < prompts.size(); ++i) {
                        m.seq_start(0);
                        m.seq_prefill(0, prompts[i].data(), prompts[i].size(), cand.data());
                        std::vector<std::vector<int>> o;
                        spec_greedy(m, {0}, {cand[0].id}, G, o, ss);
                        spec[i] = o[0];
                        m.seq_free(0);
                    }
                    compare(spec, "alone", ss, behemoth_now() - t0);
                }
                {  // batched: packed prefill (next tokens set), all sequences speculative together
                    const int n = int(prompts.size());
                    std::vector<int> slots(static_cast<size_t>(n)), first(static_cast<size_t>(n));
                    std::vector<behemoth::QwenCand> pc(static_cast<size_t>(n) * K);
                    std::vector<size_t> done(static_cast<size_t>(n), 0);
                    for (int p = 0; p < n; ++p) {
                        m.seq_start(p);
                        slots[size_t(p)] = p;
                    }
                    const double t0 = behemoth_now();
                    size_t i = 0;
                    while (i < size_t(n)) {
                        std::vector<behemoth::QwenModel::PrefillPart> parts;
                        std::vector<size_t> who;
                        long rows = 0;
                        for (size_t p = i; p < size_t(n); ++p) {
                            const size_t len = std::min<size_t>(size_t(m.chunk()), prompts[p].size() - done[p]);
                            if (!parts.empty() && rows + long(len) > m.chunk()) break;
                            const bool fin = done[p] + len == prompts[p].size();
                            parts.push_back({int(p), prompts[p].data() + done[p], len, fin, fin ? -1 : prompts[p][done[p] + len]});
                            who.push_back(p);
                            rows += long(len);
                        }
                        m.prefill_multi(parts, pc.data());
                        int ci = 0;
                        for (size_t q = 0; q < parts.size(); ++q) {
                            done[who[q]] += parts[q].n;
                            if (parts[q].want) first[who[q]] = pc[size_t(ci++) * K].id;
                        }
                        while (i < size_t(n) && done[i] == prompts[i].size()) ++i;
                    }
                    std::vector<std::vector<int>> spec;
                    SpecStats ss;
                    spec_greedy(m, slots, first, G, spec, ss);
                    compare(spec, "batched", ss, behemoth_now() - t0);
                    for (int p = 0; p < n; ++p) m.seq_free(p);
                }
            }
            return 0;
        }
        const auto &c = m.config();
        std::printf("model: %d layers (hidden %d, %d full-attn), vocab %d, inter %d, rot %d\n", c.layers,
                    c.hidden, int(std::count(c.full_attn.begin(), c.full_attn.end(), 1)), c.vocab, c.inter,
                    c.rot_dim);
        if (!ppl_file.empty()) {
            auto toks = load_tokens(ppl_file);
            double t0 = behemoth_now();
            if (window > 1 && decode_ppl > 0) {  // teacher-forced decode steps (decode attention path)
                const size_t W = size_t(window), S = size_t(stride > 0 ? stride : std::max(1, window - 64));
                const size_t P = size_t(decode_ppl);
                std::vector<float> lg(size_t(c.vocab));
                double nll = 0;
                long cnt = 0;
                for (size_t i = 0; i + W + 1 < toks.size(); i += S) {
                    m.reset();
                    m.prefill(toks.data() + i, P, lg.data());
                    for (size_t t = P; t < W; ++t) {
                        double mx = -1e30, se = 0;
                        for (float v : lg) mx = std::max(mx, double(v));
                        for (float v : lg) se += std::exp(double(v) - mx);
                        nll += mx + std::log(se) - double(lg[size_t(toks[i + t])]);
                        ++cnt;
                        if (t + 1 < W) m.decode(toks[i + t], lg.data());
                    }
                }
                std::printf("decode ppl over %ld predictions (%zu-token windows, %zu-token prefill, stride %zu): %.4f (%.1f tok/s)\n",
                            cnt, W, P, S, std::exp(nll / double(cnt)), double(cnt) / (behemoth_now() - t0));
            } else if (window > 1) {
                const size_t W = size_t(window), S = size_t(stride > 0 ? stride : std::max(1, window - 64));
                double nll = 0;
                long cnt = 0;
                for (size_t i = 0; i + W + 1 < toks.size(); i += S) {
                    double p = m.perplexity(toks.data() + i, W);  // W - 1 predictions, fresh state
                    nll += std::log(p) * double(W - 1);
                    cnt += long(W - 1);
                }
                std::printf("ppl over %ld predictions (%zu-token windows, stride %zu): %.4f (%.1f tok/s)\n", cnt,
                            W, S, std::exp(nll / double(cnt)), double(cnt) / (behemoth_now() - t0));
            } else {
                double ppl = m.perplexity(toks.data(), toks.size());
                std::printf("ppl %zu tokens: %.4f (%.1f tok/s)\n", toks.size(), ppl,
                            double(toks.size()) / (behemoth_now() - t0));
            }
        }
        for (int np : bench) {  // prefill throughput on synthetic tokens (+ optional decode steps)
            std::vector<int> toks(static_cast<size_t>(np));
            for (int i = 0; i < np; ++i) toks[size_t(i)] = 1000 + (i * 7919) % 100000;
            std::vector<float> lg(size_t(c.vocab));
            m.reset();
            double t0 = behemoth_now();
            m.prefill(toks.data(), toks.size(), lg.data());
            double t1 = behemoth_now();
            std::printf("prefill %d tokens: %.3f s (%.1f tok/s)\n", np, t1 - t0, np / (t1 - t0));
            if (bench_decode > 0) {
                int tok = 11;
                m.decode(tok, lg.data());  // warm
                double t2 = behemoth_now();
                for (int i = 0; i < bench_decode; ++i) m.decode(tok, lg.data());
                double t3 = behemoth_now();
                std::printf("decode after %d: %d steps %.3f s (%.2f tok/s)\n", np, bench_decode, t3 - t2,
                            bench_decode / (t3 - t2));
            }
            std::fflush(stdout);
        }
        if (greedy > 0 && !prompt_file.empty()) {
            auto toks = load_tokens(prompt_file);
            double t0 = behemoth_now();
            auto out = m.generate(toks.data(), toks.size(), size_t(greedy));
            std::fprintf(stderr, "generate: %.3f s\n", behemoth_now() - t0);
            std::printf("prompt: %zu tokens; greedy %d:", toks.size(), greedy);
            for (int t : out) std::printf(" %d", t);
            std::printf("\n");
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

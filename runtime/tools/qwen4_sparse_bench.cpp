// Benchmarks of the Qwen4 QSA sparse-attention kernels (one TP2 rank: 8 Q / 1 KV head, synthetic data, timing is data independent
// except the top-k, which sees random scores).
// usage: qwen4_sparse_bench [decode|prefill|all]    env: BENCH_CTX="8192,32768,..." BENCH_B="1,4,16" BENCH_PF_ROWS=2048
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen4_sparse.hpp"

using namespace behemoth;

static std::vector<int> parse_list(const char *s, std::vector<int> def) {
    if (!s) return def;
    std::vector<int> v;
    for (const char *p = s; *p;) {
        v.push_back(std::atoi(p));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    return v;
}
static uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
template <class F> static double timeit(F f, int iters = 20) {
    hipEvent_t a, b;
    HIP_CHECK(hipEventCreate(&a));
    HIP_CHECK(hipEventCreate(&b));
    for (int i = 0; i < 3; ++i) f();
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipEventRecord(a, nullptr));
    for (int i = 0; i < iters; ++i) f();
    HIP_CHECK(hipEventRecord(b, nullptr));
    HIP_CHECK(hipEventSynchronize(b));
    float ms;
    HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    HIP_CHECK(hipEventDestroy(a));
    HIP_CHECK(hipEventDestroy(b));
    return double(ms) * 1000.0 / iters;  // us
}

struct World {
    int slots, maxctx, maxpages, nq = 8, nkv = 1;
    DeviceBuffer<int> ptab;
    DeviceBuffer<uint16_t> kidx, qk, qidx, q, gate, out, ring, qln, kln;
    DeviceBuffer<uint8_t> k8, v8;
    DeviceBuffer<float> ks, vs;
    std::vector<int> ptab_h;
    World(int slots_, int maxctx_, int rows) : slots(slots_), maxctx(maxctx_) {
        maxpages = (maxctx + 63) / 64 + 1;
        const size_t pages = size_t(slots) * maxpages;
        ptab_h.resize(pages);
        std::iota(ptab_h.begin(), ptab_h.end(), 0);
        std::mt19937 rng(3);
        std::shuffle(ptab_h.begin(), ptab_h.end(), rng);
        ptab.upload(ptab_h);
        std::vector<uint16_t> h(size_t(1) << 22);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto &x : h) x = f2bf(nd(rng));
        auto fill16 = [&](DeviceBuffer<uint16_t> &d, size_t n) {
            d.resize(n);
            for (size_t o = 0; o < n; o += h.size()) HIP_CHECK(hipMemcpy(d.data() + o, h.data(), std::min(h.size(), n - o) * 2, hipMemcpyHostToDevice));
        };
        fill16(kidx, pages * Q4S_GROUPS_PER_PAGE * 128);
        fill16(qidx, size_t(rows) * 512);
        fill16(qk, size_t(rows) * 640);
        fill16(q, size_t(rows) * nq * 256);
        fill16(gate, size_t(rows) * nq * 256);
        out.resize(size_t(rows) * nq * 256);
        ring.resize(size_t(slots) * Q4S_RING * 128);
        HIP_CHECK(hipMemset(ring.data(), 0, ring.bytes()));
        std::vector<uint16_t> ln(128, f2bf(0.1f));
        qln.upload(ln);
        kln.upload(ln);
        std::vector<uint8_t> hb(size_t(1) << 24);
        for (auto &x : hb) x = uint8_t(rng()) & 0x77;
        const size_t rows_pool = pages * 64;
        k8.resize(rows_pool * nkv * 256);
        v8.resize(rows_pool * nkv * 256);
        for (size_t o = 0; o < k8.size(); o += hb.size()) {
            const size_t n = std::min(hb.size(), k8.size() - o);
            HIP_CHECK(hipMemcpy(k8.data() + o, hb.data(), n, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(v8.data() + o, hb.data() + 17, std::min(n, hb.size() - 17), hipMemcpyHostToDevice));
        }
        std::vector<float> sc(rows_pool * nkv, 0.01f);
        ks.upload(sc);
        vs.upload(sc);
    }
    QKvCache kv() {
        QKvCache c;
        c.k = k8.data();
        c.v = v8.data();
        c.ks = ks.data();
        c.vs = vs.data();
        return c;
    }
    Q4sQView qv() {
        Q4sQView v;
        v.q = q.data();
        v.q_row = nq * 256;
        v.q_head = 256;
        v.gate = gate.data();
        v.g_row = nq * 256;
        v.g_head = 256;
        return v;
    }
};

static void decode(const std::vector<int> &ctxs, const std::vector<int> &Bs) {
    std::printf("== decode (one QSA layer, one TP2 rank: 8Q/1KV; us per launch set)\n");
    std::printf("%8s %3s | %8s %8s %8s %8s %8s | %8s | %8s %8s %8s\n", "ctx", "B", "append", "score", "topk", "attn", "TOTAL", "x10 lyr", "score GB/s", "attn GB/s", "topk GB/s");
    const int maxB = *std::max_element(Bs.begin(), Bs.end());
    const int maxctx = *std::max_element(ctxs.begin(), ctxs.end());
    World w(maxB, maxctx, maxB);
    for (int ctx : ctxs)
        for (int B : Bs) {
            std::vector<int> sl(B), ps(B);
            for (int r = 0; r < B; ++r) {
                sl[r] = r;
                ps[r] = ctx - 1 - 7 * r;
            }
            DeviceBuffer<int> dsl, dps, dsel(size_t(B) * 512);
            dsl.upload(sl);
            dps.upload(ps);
            HIP_CHECK(hipMemset(dsel.data(), 0, dsel.bytes()));
            const size_t sbytes = q4s_select_scratch_bytes(B, ctx);
            DeviceBuffer<float> scr(sbytes / 4);
            const size_t abytes = q4s_attn_scratch_bytes(B, w.nq);
            DeviceBuffer<float> ascr(abytes / 4);
            const long ld = (long(ctx / 4) + 16 + 15) / 16 * 16;
            const bool sparse = ctx > Q4S_DENSE_MAX_POS + 1;
            // selection must exist for the attention: run once
            q4s_select(w.qidx.data(), dsl.data(), dps.data(), B, 1, w.ptab.data(), w.maxpages, w.kidx.data(), ctx, scr.data(), sbytes, dsel.data(), nullptr);
            const double t_app = timeit([&] { q4s_index_append(w.qk.data(), 640, dsl.data(), dps.data(), B, w.qln.data(), w.kln.data(), 1e-6f, 1e7f, w.ptab.data(), w.maxpages, w.kidx.data(), w.ring.data(), w.qidx.data(), nullptr); });
            const double t_sc = timeit([&] { q4s_score(w.qidx.data(), dsl.data(), dps.data(), 0, B, 1, w.ptab.data(), w.maxpages, w.kidx.data(), ctx, scr.data(), ld, nullptr); });
            const double t_tk = timeit([&] { q4s_topk(scr.data(), ld, dps.data(), 0, B, dsel.data(), nullptr); });
            const double t_at = timeit([&] { q4s_attn(w.qv(), w.kv(), dsl.data(), dps.data(), B, dsel.data(), w.ptab.data(), w.maxpages, w.nq, w.nkv, 0.0625f, ascr.data(), abytes, w.out.data(), nullptr); });
            const double tot = (sparse ? t_sc + t_tk : 0) + t_at + t_app;
            const double V = double(ctx / 4);
            const double keys = sparse ? 2051 : ctx;
            std::printf("%8d %3d | %8.1f %8.1f %8.1f %8.1f %8.1f | %7.2fms | %8.0f %8.0f %8.0f\n", ctx, B, t_app, sparse ? t_sc : 0, sparse ? t_tk : 0, t_at, tot, tot * 10 / 1000,
                        sparse ? B * V * 256 / (t_sc * 1e3) : 0, B * keys * 520 / (t_at * 1e3), sparse ? B * V * 4 * 4 / (t_tk * 1e3) : 0);
        }
}

static void prefill(const std::vector<int> &ctxs, int rows) {
    std::printf("== prefill chunk of %d rows ending at ctx (one QSA layer, one TP2 rank; ms)\n", rows);
    std::printf("%8s | %8s | %9s %9s %9s %9s | %8s | %s\n", "ctx", "append", "score T16", "score T32", "topk", "attn", "TOTAL", "x10 layers (ms)");
    const int maxctx = *std::max_element(ctxs.begin(), ctxs.end());
    World w(1, maxctx, rows);
    DeviceBuffer<int> dsl(rows), dps(rows), dsel(size_t(rows) * 512);
    HIP_CHECK(hipMemset(dsel.data(), 0, dsel.bytes()));
    for (int ctx : ctxs) {
        const int p0 = ctx - rows;
        if (p0 < 0) continue;
        q4s_fill_rows(dsl.data(), dps.data(), rows, 0, p0, nullptr);
        const bool sparse = ctx > Q4S_DENSE_MAX_POS + 1;
        const long ld = (long(ctx / 4) + 16 + 15) / 16 * 16;
        const int rsub = int(std::min<long>(rows, (size_t(256) << 20) / (ld * 4) / 32 * 32));
        DeviceBuffer<float> scr(size_t(rsub) * ld);
        const size_t abytes = std::min<size_t>(q4s_attn_scratch_bytes(rows, w.nq), size_t(256) << 20);
        DeviceBuffer<float> ascr(abytes / 4);
        const double t_app = timeit([&] { q4s_index_append(w.qk.data(), 640, dsl.data(), dps.data(), rows, w.qln.data(), w.kln.data(), 1e-6f, 1e7f, w.ptab.data(), w.maxpages, w.kidx.data(), w.ring.data(), w.qidx.data(), nullptr); }, 5);
        double t16 = 0, t32 = 0, tk = 0;
        if (sparse) {
            auto score = [&](int T) {
                for (int r0 = 0; r0 < rows; r0 += rsub) q4s_score(w.qidx.data(), dsl.data(), dps.data(), r0, std::min(rsub, rows - r0), T, w.ptab.data(), w.maxpages, w.kidx.data(), ctx, scr.data(), ld, nullptr);
            };
            t16 = timeit([&] { score(16); }, 3);
            t32 = timeit([&] { score(32); }, 3);
            tk = timeit([&] { for (int r0 = 0; r0 < rows; r0 += rsub) q4s_topk(scr.data(), ld, dps.data(), r0, std::min(rsub, rows - r0), dsel.data(), nullptr); }, 3);
            q4s_select(w.qidx.data(), dsl.data(), dps.data(), rows, 32, w.ptab.data(), w.maxpages, w.kidx.data(), ctx, scr.data(), scr.bytes(), dsel.data(), nullptr);
        }
        const double ta = timeit([&] { q4s_attn(w.qv(), w.kv(), dsl.data(), dps.data(), rows, dsel.data(), w.ptab.data(), w.maxpages, w.nq, w.nkv, 0.0625f, ascr.data(), abytes, w.out.data(), nullptr); }, 3);
        const double tot = (std::min(t16, t32) + tk) / 1000 + ta / 1000 + t_app / 1000;
        std::printf("%8d | %8.2f | %9.2f %9.2f %9.2f %9.2f | %8.2f | %.1f\n", ctx, t_app / 1000, t16 / 1000, t32 / 1000, tk / 1000, ta / 1000, tot, tot * 10);
    }
}

int main(int argc, char **argv) {
    const std::string what = argc > 1 ? argv[1] : "all";
    const auto ctxs = parse_list(std::getenv("BENCH_CTX"), {2048, 8192, 32768, 100000, 200000});
    const auto Bs = parse_list(std::getenv("BENCH_B"), {1, 4, 16});
    if (what == "decode" || what == "all") decode(ctxs, Bs);
    if (what == "prefill" || what == "all") prefill(ctxs, std::getenv("BENCH_PF_ROWS") ? std::atoi(std::getenv("BENCH_PF_ROWS")) : 2048);
    return 0;
}

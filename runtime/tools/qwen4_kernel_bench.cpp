// Benchmarks of the Qwen4 MoE / hyper-connection kernels with synthetic weights (constant fill: timing is data independent).
// usage: qwen4_kernel_bench [moe|ep|hc|all] [layers]   (env BENCH_T="1,4,16,..." token counts)
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen4_kernels.hpp"
#include "behemoth/qwen_batch.hpp"

using namespace behemoth;

struct Stage {
    const char *name;
    double ms = 0;
};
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

struct Layer {
    DeviceBuffer<uint8_t> wgu, wd;
    DeviceBuffer<float> sgu, sd;
};

// E local experts, Il local intermediate, E_global router experts; ep: expert-parallel rank 0 (experts [0, E) of E_global, plus shared)
static void bench_moe(int E, int Il, int E_global, int nlayers, const std::vector<int> &Ts, bool ep) {
    std::printf("== MoE %s: local experts %d (of %d), Il %d, %d weight layers cycled (%.2f GB)\n", ep ? "EP rank (experts 0..E/2 + shared)" : "TP2 shard", E,
                E_global, Il, nlayers, double(nlayers) * (double(E + 1) * 3 * Il * 2048) / 1e9);
    std::vector<Layer> L(size_t(nlayers) + 0);
    for (auto &l : L) {
        l.wgu.resize(size_t(E) * 2 * Il * 2048);
        l.wd.resize(size_t(E) * 2048 * Il);
        l.sgu.resize(size_t(E) * 2 * Il / 128 * 16);
        l.sd.resize(size_t(E) * 16 * (Il / 128));
        HIP_CHECK(hipMemset(l.wgu.data(), 0x30, l.wgu.bytes()));
        HIP_CHECK(hipMemset(l.wd.data(), 0x30, l.wd.bytes()));
        l.sgu.upload(std::vector<float>(l.sgu.size(), 0.01f));
        l.sd.upload(std::vector<float>(l.sd.size(), 0.01f));
    }
    Layer sh;
    sh.wgu.resize(size_t(2) * Il * 2048);
    sh.wd.resize(size_t(2048) * Il);
    sh.sgu.upload(std::vector<float>(size_t(2) * Il / 128 * 16, 0.01f));
    sh.sd.upload(std::vector<float>(size_t(16) * (Il / 128), 0.01f));
    HIP_CHECK(hipMemset(sh.wgu.data(), 0x30, sh.wgu.bytes()));
    HIP_CHECK(hipMemset(sh.wd.data(), 0x30, sh.wd.bytes()));
    std::vector<uint16_t> rw(size_t(272) * 2048);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 0.05f);
    for (auto &v : rw) v = f2bf(nd(rng));
    DeviceBuffer<uint16_t> drw;
    drw.upload(rw);
    const char *force = std::getenv("BENCH_PATH");  // "small" / "big"
    hipEvent_t ev[16];
    for (auto &e : ev) HIP_CHECK(hipEventCreate(&e));
    for (int T : Ts) {
        const int slots = 9, P = T * slots;
        const bool big = force ? std::string(force) == "big" : T >= 1024;
        const int mt = T <= 16 ? 1 : (T <= 32 ? 2 : 4), tm = big ? 128 : 16 * mt;
        std::vector<uint16_t> x(size_t(T) * 2048);
        for (auto &v : x) v = f2bf(nd(rng) * 20.f);
        DeviceBuffer<uint16_t> dx;
        dx.upload(x);
        // routing sets: 8 distinct global experts per token (uniform); EP drops the non-local ones; slot 8 = shared (rank 0)
        const int NS = 8;
        std::vector<DeviceBuffer<int>> idxs(NS);
        std::vector<int> distinct(NS), npairs(NS);
        for (int s = 0; s < NS; ++s) {
            std::vector<int> idx(size_t(P) + 0);
            std::vector<char> used(size_t(E) + 1, 0);
            int nd_ = 0, np = 0;
            for (int t = 0; t < T; ++t) {
                std::vector<int> pick;
                while (int(pick.size()) < 8) {
                    int e = int(rng() % unsigned(E_global));
                    if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                }
                for (int k = 0; k < 8; ++k) {
                    const int e = pick[size_t(k)] < E ? pick[size_t(k)] : -1;
                    idx[size_t(t) * slots + size_t(k)] = e;
                    if (e >= 0) {
                        ++np;
                        if (!used[size_t(e)]) used[size_t(e)] = 1, ++nd_;
                    }
                }
                idx[size_t(t) * slots + 8] = E;
                ++np;
            }
            distinct[size_t(s)] = nd_;
            npairs[size_t(s)] = np;
            idxs[size_t(s)].upload(idx);
        }
        DeviceBuffer<uint8_t> x8{size_t(T) * 2048}, h8{size_t(P) * Il};
        DeviceBuffer<float> xs{size_t(T) * 16}, logits{size_t(T) * 272}, wgt{size_t(P)}, hs{size_t(P) * Il / 128};
        DeviceBuffer<int> ridx{size_t(P)};
        DeviceBuffer<uint16_t> h{size_t(P) * Il}, y{size_t(P) * 2048}, out{size_t(T) * 2048};
        DeviceBuffer<char> pw{q4_moe_plan_bytes(T, slots, E + 1, tm)};
        Q4MoePlan pl;
        q4_moe_plan_layout(pl, pw.data(), T, slots, E + 1, tm);
        Q4Experts qs;
        qs.wgu = sh.wgu.data();
        qs.wd = sh.wd.data();
        qs.sgu = sh.sgu.data();
        qs.sd = sh.sd.data();
        qs.E = 1;
        qs.Il = Il;
        enum { AQ, RT, PLAN, GU, QH, DN, COMB, NST };
        double tot[NST] = {0}, wall = 0, npairs_avg = 0, dsum = 0;
        for (int d : distinct) dsum += d;
        for (int d : npairs) npairs_avg += d;
        dsum /= NS;
        npairs_avg /= NS;
        const int iters = 24, warm = 6;
        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        auto qexp = [&](int li) {
            Layer &l = L[size_t(li)];
            Q4Experts qr;
            qr.wgu = l.wgu.data();
            qr.wd = l.wd.data();
            qr.sgu = l.sgu.data();
            qr.sd = l.sd.data();
            qr.E = E;
            qr.Il = Il;
            return qr;
        };
        const int rows_h = int(npairs_avg + 0.5);  // pairs that carry a row (EP: the dropped ones are not quantised / read)
        for (int it = 0; it < iters + warm; ++it) {
            const Q4Experts qr = qexp(it % nlayers);
            HIP_CHECK(hipMemcpy(ridx.data(), idxs[size_t(it) % NS].data(), size_t(P) * 4, hipMemcpyDeviceToDevice));
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipEventRecord(e0, nullptr));
            auto mark = [&](int k) { HIP_CHECK(hipEventRecord(ev[k], nullptr)); };
            mark(0);
            q_act_quant(dx.data(), 2048, T, 2048, x8.data(), xs.data(), nullptr);
            mark(1);
            q4_router_logits(dx.data(), 2048, T, drw.data(), 272, logits.data(), nullptr);
            q4_router_topk(logits.data(), 272, E_global, T, slots, 0, ep ? E : 0, ridx.data() /*overwritten*/, wgt.data(), nullptr);
            HIP_CHECK(hipMemcpyAsync(ridx.data(), idxs[size_t(it) % NS].data(), size_t(P) * 4, hipMemcpyDeviceToDevice, nullptr));
            mark(2);
            q4_moe_plan(ridx.data(), pl, nullptr);
            mark(3);
            if (big) q4_gateup_big(qr, qs, x8.data(), xs.data(), pl, slots, h.data(), nullptr);
            else q4_gateup_small(qr, qs, x8.data(), xs.data(), pl, slots, mt, h.data(), nullptr);
            mark(4);
            if (big) q_act_quant(h.data(), Il, rows_h, Il, h8.data(), hs.data(), nullptr);
            mark(5);
            if (big) q4_down_big(qr, qs, h8.data(), hs.data(), pl, y.data(), nullptr);
            else q4_down_small_fq(qr, qs, h.data(), pl, mt, y.data(), nullptr);
            mark(6);
            q4_moe_combine(y.data(), wgt.data(), slots, T, out.data(), nullptr);
            HIP_CHECK(hipEventRecord(e1, nullptr));
            HIP_CHECK(hipEventSynchronize(e1));
            if (it < warm) continue;
            float a;
            for (int k = 0; k < NST; ++k) {
                HIP_CHECK(hipEventElapsedTime(&a, ev[k], k + 1 < NST ? ev[k + 1] : e1));
                tot[k] += a;
            }
            HIP_CHECK(hipEventElapsedTime(&a, e0, e1));
            wall += a;
        }
        for (int k = 0; k < NST; ++k) tot[k] /= iters;
        wall /= iters;
        const double gu_dn_ms = tot[GU] + tot[DN];
        // bytes: distinct experts touched (incl. the shared expert) x (gate + up + down) + scales
        const double bytes = (dsum + 1) * (3.0 * Il * 2048 + 3.0 * Il * 2048 / 16384 * 4);
        const double flop = 2.0 * npairs_avg * 3.0 * Il * 2048;
        // whole layer through q4_moe_forward as a HIP graph (real router, ~uniform routing), layers cycled
        double gms = 0;
        {
            std::vector<hipGraphExec_t> ge(size_t(nlayers) + 0);
            DeviceBuffer<char> wsb{q4_moe_workspace_bytes(T, E, Il, true)};
            hipStream_t cs;
            HIP_CHECK(hipStreamCreate(&cs));
            for (int li = 0; li < nlayers; ++li) {
                Q4MoeWeights mw;
                mw.router = drw.data();
                mw.router_rows = 272;
                mw.E_global = E_global;
                mw.routed = qexp(li);
                mw.shared = qs;
                mw.ep_base = 0;
                HIP_CHECK(hipStreamBeginCapture(cs, hipStreamCaptureModeGlobal));
                q4_moe_forward(mw, dx.data(), T, wsb.data(), out.data(), big ? 2 : 1, cs);
                hipGraph_t g;
                HIP_CHECK(hipStreamEndCapture(cs, &g));
                HIP_CHECK(hipGraphInstantiate(&ge[size_t(li)], g, nullptr, nullptr, 0));
                HIP_CHECK(hipGraphDestroy(g));
            }
            const int reps = 4 * nlayers * 6;
            for (int i = 0; i < nlayers * 2; ++i) HIP_CHECK(hipGraphLaunch(ge[size_t(i % nlayers)], cs));
            HIP_CHECK(hipStreamSynchronize(cs));
            HIP_CHECK(hipEventRecord(e0, cs));
            for (int i = 0; i < reps; ++i) HIP_CHECK(hipGraphLaunch(ge[size_t(i % nlayers)], cs));
            HIP_CHECK(hipEventRecord(e1, cs));
            HIP_CHECK(hipEventSynchronize(e1));
            float a;
            HIP_CHECK(hipEventElapsedTime(&a, e0, e1));
            gms = a / reps;
            for (auto &g : ge) HIP_CHECK(hipGraphExecDestroy(g));
            HIP_CHECK(hipStreamDestroy(cs));
        }
        std::printf("T %4d %s distinct experts %.0f, pairs %.0f: gateup %.1f + down %.1f us -> %.0f GB/s (%.1f MB), %.1f TF/s | quant %.1f plan %.1f router %.1f actq %.1f comb %.1f us (event "
                    "total %.1f) | GRAPH whole layer %.1f us\n",
                    T, big ? "big  " : "small", dsum, npairs_avg, tot[GU] * 1e3, tot[DN] * 1e3, bytes / (gu_dn_ms * 1e-3) / 1e9, bytes / 1e6,
                    flop / (gu_dn_ms * 1e-3) / 1e12, tot[QH] * 1e3, tot[PLAN] * 1e3, tot[RT] * 1e3, tot[AQ] * 1e3, tot[COMB] * 1e3, wall * 1e3, gms * 1e3);
        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
    }
}

static void bench_hc(const std::vector<int> &Ts) {
    std::printf("== hyper-connection (bf16 weights 8.4 MB read + xn rows)\n");
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> down(size_t(256) * 8192), up(size_t(8192) * 256), inj(size_t(4) * 8192), gain(8192);
    for (auto &v : down) v = f2bf(nd(rng) * 0.01f);
    for (auto &v : up) v = f2bf(nd(rng) * 0.03f);
    for (auto &v : inj) v = f2bf(nd(rng) * 0.01f);
    for (auto &v : gain) v = f2bf(nd(rng) * 0.1f);
    const int NL = 6;  // distinct modules cycled (defeats the 64 MB MALL)
    std::vector<DeviceBuffer<uint16_t>> dd(NL), du(NL), di(NL), dg(NL);
    for (int i = 0; i < NL; ++i) {
        dd[size_t(i)].upload(down);
        du[size_t(i)].upload(up);
        di[size_t(i)].upload(inj);
        dg[size_t(i)].upload(gain);
    }
    for (int T : Ts) {
        std::vector<uint16_t> r(size_t(T) * 8192);
        for (auto &v : r) v = f2bf(nd(rng));
        DeviceBuffer<uint16_t> dr, xn{size_t(T) * 8192}, mixed{size_t(T) * 2048}, own{size_t(T) * 2048}, peer{size_t(T) * 2048};
        dr.upload(r);
        HIP_CHECK(hipMemset(own.data(), 0, own.bytes()));
        HIP_CHECK(hipMemset(peer.data(), 0, peer.bytes()));
        DeviceBuffer<float> injv{size_t(T) * 4};
        injv.upload(std::vector<float>(size_t(T) * 4, 1.0f));
        DeviceBuffer<char> ws{q4_hc_workspace_bytes(T)};
        q4_hc_norm(dr.data(), dg[0].data(), T, xn.data(), nullptr);
        hipEvent_t a, b, c;
        HIP_CHECK(hipEventCreate(&a));
        HIP_CHECK(hipEventCreate(&b));
        HIP_CHECK(hipEventCreate(&c));
        double tr = 0, tw = 0;
        const int iters = 30;
        for (int it = 0; it < iters + 5; ++it) {
            Q4Hc hc;
            const size_t k = size_t(it % NL);
            hc.gain = dg[k].data();
            hc.down = dd[k].data();
            hc.up = du[k].data();
            hc.inject = di[k].data();
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipEventRecord(a, nullptr));
            q4_hc_read(hc, xn.data(), T, ws.data(), mixed.data(), injv.data(), nullptr);
            HIP_CHECK(hipEventRecord(b, nullptr));
            q4_hc_write(dr.data(), own.data(), peer.data(), 0, injv.data(), dg[k].data(), T, xn.data(), nullptr);
            HIP_CHECK(hipEventRecord(c, nullptr));
            HIP_CHECK(hipEventSynchronize(c));
            if (it < 5) continue;
            float x, y;
            HIP_CHECK(hipEventElapsedTime(&x, a, b));
            HIP_CHECK(hipEventElapsedTime(&y, b, c));
            tr += x;
            tw += y;
        }
        tr /= iters;
        tw /= iters;
        // graph: read + write back to back
        double gms = 0;
        {
            hipStream_t cs;
            HIP_CHECK(hipStreamCreate(&cs));
            hipGraph_t g;
            hipGraphExec_t ge;
            Q4Hc hc;
            hc.gain = dg[0].data();
            hc.down = dd[0].data();
            hc.up = du[0].data();
            hc.inject = di[0].data();
            HIP_CHECK(hipStreamBeginCapture(cs, hipStreamCaptureModeGlobal));
            q4_hc_read(hc, xn.data(), T, ws.data(), mixed.data(), injv.data(), cs);
            q4_hc_write(dr.data(), own.data(), peer.data(), 0, injv.data(), dg[0].data(), T, xn.data(), cs);
            HIP_CHECK(hipStreamEndCapture(cs, &g));
            HIP_CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            for (int i = 0; i < 5; ++i) HIP_CHECK(hipGraphLaunch(ge, cs));
            HIP_CHECK(hipStreamSynchronize(cs));
            HIP_CHECK(hipEventRecord(a, cs));
            for (int i = 0; i < 40; ++i) HIP_CHECK(hipGraphLaunch(ge, cs));
            HIP_CHECK(hipEventRecord(b, cs));
            HIP_CHECK(hipEventSynchronize(b));
            float x;
            HIP_CHECK(hipEventElapsedTime(&x, a, b));
            gms = x / 40;  // weights stay in the 64 MB MALL here: an upper bound on the bandwidth, see the event numbers
            HIP_CHECK(hipStreamDestroy(cs));
        }
        std::printf("T %4d read (down + act + mix) %.1f us (%.0f GB/s of 8.4 MB weights + xn rows), write+norm %.1f us (%.0f GB/s) | graph read+write (one module, warm L2/MALL) %.1f us\n", T,
                    tr * 1e3, (8.4e6 + T * 32768.0) / (tr * 1e-3) / 1e9, tw * 1e3, T * (8192.0 * 6 + 2048 * 4) / (tw * 1e-3) / 1e9, gms * 1e3);
    }
}

static void bench_gemm() {
    std::printf("== decode bf16 GEMM (K=2048, weights cycled beyond the 64 MB MALL): old bf16_gemv_any (f32 out) vs q4_gemm_bf16 (f32 / bf16 out)\n");
    struct Sh {
        const char *name;
        int m;
    } shapes[] = {{"dn qkvz", 6144}, {"dn out", 2048}, {"qsa qkv", 4608}, {"indexer", 640}, {"ple key", 8192}, {"lm_head", 124160}};
    std::mt19937 rng(9);
    for (auto &sh : shapes) {
        const size_t bytes = size_t(sh.m) * 2048 * 2;
        const int nc = int(std::min<size_t>(8, std::max<size_t>(1, (size_t(160) << 20) / bytes + 1)));
        std::vector<DeviceBuffer<uint16_t>> w(size_t(nc) + 0);
        for (auto &b : w) {
            b.resize(size_t(sh.m) * 2048);
            HIP_CHECK(hipMemset(b.data(), 0x3c, b.bytes()));
        }
        std::vector<uint16_t> xh(size_t(64) * 2048);
        for (auto &v : xh) v = f2bf(float(rng() % 100) / 50.f - 1.f);
        DeviceBuffer<uint16_t> x, yb{size_t(64) * sh.m};
        x.upload(xh);
        DeviceBuffer<float> y{size_t(64) * sh.m};
        std::vector<DeviceBuffer<uint8_t>> w8(size_t(nc) + 0);
        DeviceBuffer<uint8_t> x8b{size_t(64) * 2048};
        DeviceBuffer<float> xsb{size_t(64) * 16};
        xsb.upload(std::vector<float>(size_t(64) * 16, 0.01f));
        DeviceBuffer<float> sc8{size_t(sh.m / 128) * 16};
        sc8.upload(std::vector<float>(size_t(sh.m / 128) * 16, 0.01f));
        for (auto &b : w8) {
            b.resize(size_t(sh.m) * 2048);
            HIP_CHECK(hipMemset(b.data(), 0x30, b.bytes()));
        }
        for (int B : {1, 4, 8, 16, 32, 64}) {
            {   // fp8 weights (half the bytes), bf16 out
                hipEvent_t a, b2;
                HIP_CHECK(hipEventCreate(&a));
                HIP_CHECK(hipEventCreate(&b2));
                const int iters = sh.m > 50000 ? 10 : 40;
                for (int it = 0; it < iters + 4; ++it) {
                    if (it == 4) HIP_CHECK(hipDeviceSynchronize());
                    if (it == 4) HIP_CHECK(hipEventRecord(a, nullptr));
                    q4_gemm_fp8(w8[size_t(it % nc)].data(), sc8.data(), sh.m, 2048, x.data(), 2048, B, yb.data(), sh.m, true, nullptr);
                }
                HIP_CHECK(hipEventRecord(b2, nullptr));
                HIP_CHECK(hipEventSynchronize(b2));
                float ms;
                HIP_CHECK(hipEventElapsedTime(&ms, a, b2));
                const double us = ms / iters * 1e3;
                HIP_CHECK(hipMemset(x8b.data(), 0x30, x8b.bytes()));
                for (int it = 0; it < iters + 4; ++it) {
                    if (it == 4) HIP_CHECK(hipDeviceSynchronize());
                    if (it == 4) HIP_CHECK(hipEventRecord(a, nullptr));
                    q4_gemm_fp8q(w8[size_t(it % nc)].data(), sc8.data(), sh.m, 2048, x8b.data(), xsb.data(), 2048, B, yb.data(), sh.m, true, nullptr);
                }
                HIP_CHECK(hipEventRecord(b2, nullptr));
                HIP_CHECK(hipEventSynchronize(b2));
                float ms2;
                HIP_CHECK(hipEventElapsedTime(&ms2, a, b2));
                const double us2 = ms2 / iters * 1e3;
                std::printf("%-8s m %6d B %2d: fp8 weights + fused act quant, bf16 out %7.1f us (%3.0f GB/s of %.1f MB) | pre-quantised x %7.1f us (%3.0f GB/s)\n", sh.name, sh.m, B, us, double(bytes) / 2 / (us * 1e-6) / 1e9, double(bytes) / 2e6, us2, double(bytes) / 2 / (us2 * 1e-6) / 1e9);
            }
            double t[3] = {0, 0, 0};
            hipEvent_t a, b2;
            HIP_CHECK(hipEventCreate(&a));
            HIP_CHECK(hipEventCreate(&b2));
            for (int v = 0; v < 3; ++v) {
                const int iters = sh.m > 50000 ? 10 : 40;
                for (int it = 0; it < iters + 4; ++it) {
                    const uint16_t *wp = w[size_t(it % nc)].data();
                    if (it == 4) HIP_CHECK(hipDeviceSynchronize());
                    if (it == 4) HIP_CHECK(hipEventRecord(a, nullptr));
                    if (v == 0) q_bf16_gemv_any(wp, sh.m, 2048, x.data(), 2048, B, y.data(), sh.m, nullptr);
                    else q4_gemm_bf16(wp, sh.m, 2048, x.data(), 2048, B, v == 1 ? static_cast<void *>(y.data()) : static_cast<void *>(yb.data()), sh.m, v == 2, nullptr);
                }
                HIP_CHECK(hipEventRecord(b2, nullptr));
                HIP_CHECK(hipEventSynchronize(b2));
                float ms;
                HIP_CHECK(hipEventElapsedTime(&ms, a, b2));
                t[v] = ms / iters * 1e3;
            }
            std::printf("%-8s m %6d B %2d: old %7.1f us (%3.0f GB/s) | new f32 %7.1f us (%3.0f GB/s) | new bf16 %7.1f us (%3.0f GB/s)\n", sh.name, sh.m, B, t[0],
                        double(bytes) / (t[0] * 1e-6) / 1e9, t[1], double(bytes) / (t[1] * 1e-6) / 1e9, t[2], double(bytes) / (t[2] * 1e-6) / 1e9);
        }
    }
}

int main(int argc, char **argv) {
    const std::string what = argc > 1 ? argv[1] : "all";
    const int nl = argc > 2 ? std::atoi(argv[2]) : 4;
    const std::vector<int> Ts = parse_list(std::getenv("BENCH_T"), {1, 2, 4, 8, 16, 32, 64, 128, 512, 2048, 4096});
    if (what == "gemm") bench_gemm();
    if (what == "moe" || what == "all") bench_moe(256, 256, 256, nl, Ts, false);
    if (what == "ep" || what == "all") bench_moe(128, 512, 256, nl, Ts, true);
    if (what == "hc" || what == "all") bench_hc(parse_list(std::getenv("BENCH_T"), {1, 4, 16, 64, 2048}));
    return 0;
}

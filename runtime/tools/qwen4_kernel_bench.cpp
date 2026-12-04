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

// E local experts, Il local intermediate; pair_frac: fraction of the 8 slots that are local (EP: ~0.5)
static void bench_moe(int E, int Il, int E_global, double pair_frac, int nlayers, const std::vector<int> &Ts, bool ep) {
    std::printf("== MoE %s: local experts %d (of %d), Il %d, %d weight layers cycled (%.2f GB), pairs/token %.1f\n", ep ? "EP" : "TP2 shard", E, E_global, Il,
                nlayers, double(nlayers) * (double(E) * 3 * Il * 2048) / 1e9, 8 * pair_frac);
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
    DeviceBuffer<uint8_t> sg, sd8;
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
    hipEvent_t ev[16];
    for (auto &e : ev) HIP_CHECK(hipEventCreate(&e));
    for (int T : Ts) {
        const int P = T * 8, mt = T <= 16 ? 1 : (T <= 32 ? 2 : 4);
        std::vector<uint16_t> x(size_t(T) * 2048);
        for (auto &v : x) v = f2bf(nd(rng) * 20.f);
        DeviceBuffer<uint16_t> dx;
        dx.upload(x);
        // routing sets (distinct experts per token, uniform over the global experts, local ones kept: EP drops the rest by
        // remapping them to nothing -> pairs with non-local experts are given to local experts only with prob pair_frac)
        const int NS = 8;
        std::vector<DeviceBuffer<int>> idxs(NS);
        std::vector<int> distinct(NS);
        for (int s = 0; s < NS; ++s) {
            std::vector<int> idx(size_t(P) + 0);
            std::vector<char> used(size_t(E), 0);
            int nd_ = 0;
            for (int t = 0; t < T; ++t) {
                std::vector<int> pick;
                while (int(pick.size()) < 8) {
                    int e = int(rng() % unsigned(E_global));
                    if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                }
                for (int k = 0; k < 8; ++k) {
                    int e = pick[size_t(k)];
                    if (e >= E) e = int(rng() % unsigned(E));  // EP: non-local pairs are processed by the other GPU: modelled as a duplicate local pick (cost ~ equal tile counts)
                    if (pair_frac < 1.0 && (rng() % 1000) / 1000.0 >= pair_frac) e = -1;
                    idx[size_t(t) * 8 + size_t(k)] = e;
                    if (e >= 0 && !used[size_t(e)]) used[size_t(e)] = 1, ++nd_;
                }
            }
            distinct[size_t(s)] = nd_;
            // dropped pairs (-1): point them at expert 0 of a dummy token slot is not possible; keep the pair count exact instead
            for (auto &e : idx)
                if (e < 0) e = int(rng() % unsigned(E));
            idxs[size_t(s)].upload(idx);
        }
        const bool big = T >= 1024;
        const int tm = big ? 128 : 16 * mt;
        DeviceBuffer<uint8_t> x8(size_t(T) * 2048), h8(size_t(P) * Il), h8s(size_t(T) * Il);
        DeviceBuffer<float> xs(size_t(T) * 16), logits(size_t(T) * 272), wgt{size_t(P)}, sgt{size_t(T)}, hs(size_t(P) * Il / 128), hss(size_t(T) * Il / 128);
        DeviceBuffer<int> ridx{size_t(P)};
        DeviceBuffer<uint16_t> h(size_t(P) * Il), y(size_t(P) * 2048), hS(size_t(T) * Il), yS(size_t(T) * 2048), out(size_t(T) * 2048);
        DeviceBuffer<char> pw(q4_moe_plan_bytes(T, E, tm)), ps(q4_moe_plan_bytes(T, 1, tm));
        DeviceBuffer<int> sperm{size_t(T)};
        Q4MoePlan pr, pls;
        q4_moe_plan_layout(pr, pw.data(), T, E, tm);
        q4_moe_plan_layout(pls, ps.data(), T, 1, tm);
        pls.perm = sperm.data();
        Q4Experts qs;
        qs.wgu = sh.wgu.data();
        qs.wd = sh.wd.data();
        qs.sgu = sh.sgu.data();
        qs.sd = sh.sd.data();
        qs.E = 1;
        qs.Il = Il;
        enum { AQ, RT, PLAN, GU, QH, DN, SGU, SQ, SDN, COMB, NST };
        const char *names[NST] = {"actq", "router", "plan", "gateup", "quant h", "down", "sh gateup", "sh quant", "sh down", "combine"};
        double tot[NST] = {0}, gu_dn_ms = 0;
        const int iters = 24, warm = 6;
        double wall = 0;
        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        for (int it = 0; it < iters + warm; ++it) {
            Layer &l = L[size_t(it) % size_t(nlayers)];
            Q4Experts qr;
            qr.wgu = l.wgu.data();
            qr.wd = l.wd.data();
            qr.sgu = l.sgu.data();
            qr.sd = l.sd.data();
            qr.E = E;
            qr.Il = Il;
            HIP_CHECK(hipMemcpy(ridx.data(), idxs[size_t(it) % NS].data(), size_t(P) * 4, hipMemcpyDeviceToDevice));
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipEventRecord(e0, nullptr));
            auto mark = [&](int k) { HIP_CHECK(hipEventRecord(ev[k], nullptr)); };
            mark(0);
            q_act_quant(dx.data(), 2048, T, 2048, x8.data(), xs.data(), nullptr);
            mark(1);
            q4_router_logits(dx.data(), 2048, T, drw.data(), 272, logits.data(), nullptr);
            q4_router_topk(logits.data(), 272, E, T, ridx.data() /*overwritten below*/ , wgt.data(), sgt.data(), nullptr);
            HIP_CHECK(hipMemcpyAsync(ridx.data(), idxs[size_t(it) % NS].data(), size_t(P) * 4, hipMemcpyDeviceToDevice, nullptr));
            mark(2);
            q4_moe_plan(ridx.data(), pr, nullptr);
            q4_moe_plan_identity(pls, nullptr);
            mark(3);
            if (big) q4_gateup_big(qr, x8.data(), xs.data(), pr, 8, h.data(), nullptr);
            else q4_gateup_small(qr, x8.data(), xs.data(), pr, 8, mt, h.data(), nullptr);
            mark(4);
            q_act_quant(h.data(), Il, P, Il, h8.data(), hs.data(), nullptr);
            mark(5);
            if (big) q4_down_big(qr, h8.data(), hs.data(), pr, y.data(), nullptr);
            else q4_down_small(qr, h8.data(), hs.data(), pr, mt, y.data(), nullptr);
            mark(6);
            if (big) q4_gateup_big(qs, x8.data(), xs.data(), pls, 1, hS.data(), nullptr);
            else q4_gateup_small(qs, x8.data(), xs.data(), pls, 1, mt, hS.data(), nullptr);
            mark(7);
            q_act_quant(hS.data(), Il, T, Il, h8s.data(), hss.data(), nullptr);
            mark(8);
            if (big) q4_down_big(qs, h8s.data(), hss.data(), pls, yS.data(), nullptr);
            else q4_down_small(qs, h8s.data(), hss.data(), pls, mt, yS.data(), nullptr);
            mark(9);
            q4_moe_combine(y.data(), wgt.data(), yS.data(), sgt.data(), T, out.data(), nullptr);
            HIP_CHECK(hipEventRecord(e1, nullptr));
            HIP_CHECK(hipEventSynchronize(e1));
            if (it < warm) continue;
            float a;
            for (int k = 0; k < NST; ++k) {
                HIP_CHECK(hipEventElapsedTime(&a, ev[k], k + 1 < 10 ? ev[k + 1] : e1));
                tot[k] += a;
            }
            HIP_CHECK(hipEventElapsedTime(&a, e0, e1));
            wall += a;
        }
        for (int k = 0; k < NST; ++k) tot[k] /= iters;
        wall /= iters;
        gu_dn_ms = tot[GU] + tot[DN];
        // bytes: distinct experts of the routing sets (avg) x (gate+up+down) + scales
        double dsum = 0;
        for (int d : distinct) dsum += d;
        dsum /= NS;
        const double bytes = dsum * (3.0 * Il * 2048 + 3.0 * Il * 2048 / 16384 * 4);
        const double flop = 2.0 * P * 3.0 * Il * 2048;
        std::printf("T %4d %s  distinct experts %.0f: gateup %.1f us, down %.1f us -> %.0f GB/s (routed weights %.1f MB), %.1f TF/s; "
                    "other: actq %.1f router %.1f plan %.1f quant %.1f shared %.1f comb %.1f us; total %.1f us\n",
                    T, big ? "big  " : "small", dsum, tot[GU] * 1e3, tot[DN] * 1e3, bytes / (gu_dn_ms * 1e-3) / 1e9, bytes / 1e6, flop / (gu_dn_ms * 1e-3) / 1e12,
                    tot[AQ] * 1e3, tot[RT] * 1e3, tot[PLAN] * 1e3, (tot[QH]) * 1e3, (tot[SGU] + tot[SQ] + tot[SDN]) * 1e3, tot[COMB] * 1e3, wall * 1e3);
        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
    }
}

static void bench_hc(const std::vector<int> &Ts) {
    std::printf("== hyper-connection (bf16 weights 8.4 MB read + r rows)\n");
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
        DeviceBuffer<uint16_t> dr, mixed(size_t(T) * 2048), own(size_t(T) * 2048), peer(size_t(T) * 2048);
        dr.upload(r);
        HIP_CHECK(hipMemset(own.data(), 0, own.bytes()));
        HIP_CHECK(hipMemset(peer.data(), 0, peer.bytes()));
        DeviceBuffer<float> inv(size_t(T) * 4), invo(size_t(T) * 4), injv{size_t(T) * 4};
        std::vector<float> ones(size_t(T) * 4, 1.0f);
        injv.upload(ones);
        DeviceBuffer<char> ws(q4_hc_workspace_bytes(T));
        q4_hc_stats(dr.data(), T, inv.data(), nullptr);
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
            q4_hc_read(hc, dr.data(), inv.data(), T, ws.data(), mixed.data(), injv.data(), nullptr);
            HIP_CHECK(hipEventRecord(b, nullptr));
            q4_hc_write(dr.data(), own.data(), peer.data(), 0, injv.data(), T, invo.data(), nullptr);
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
        const double rb = 8.0e6 + double(T) * 8192 * 2 * 2;
        std::printf("T %4d read (down + act + mix) %.1f us (%.0f GB/s of 8.4 MB weights + rows), write+stats %.1f us (%.0f GB/s)\n", T, tr * 1e3,
                    (8.4e6 + T * 32768.0) / (tr * 1e-3) / 1e9, tw * 1e3, T * (8192.0 * 4 + 2048 * 4) / (tw * 1e-3) / 1e9);
        (void)rb;
    }
}

int main(int argc, char **argv) {
    const std::string what = argc > 1 ? argv[1] : "all";
    const int nl = argc > 2 ? std::atoi(argv[2]) : 4;
    const std::vector<int> Ts = parse_list(std::getenv("BENCH_T"), {1, 2, 4, 8, 16, 32, 64, 128, 512, 2048, 4096});
    if (what == "moe" || what == "all") bench_moe(256, 256, 256, 1.0, nl, Ts, false);
    if (what == "ep" || what == "all") bench_moe(128, 512, 256, 0.5, nl, Ts, true);
    if (what == "hc" || what == "all") bench_hc(parse_list(std::getenv("BENCH_T"), {1, 4, 16, 64, 2048}));
    return 0;
}

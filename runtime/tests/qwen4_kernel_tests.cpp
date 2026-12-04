// GPU tests for the Qwen4-35B-A3B kernels (src/qwen4_moe.hip, src/qwen4_hc.hip) and the 16 QK / 32 V head DeltaNet with the
// sigmoid output gate (src/qwen_batch.hip): random weights / tensors, double-precision CPU references built from the same
// quantised operands, plus bit-invariance checks (a token's result does not depend on the other tokens / the tile shape).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <thread>
#include <vector>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen4_kernels.hpp"
#include "behemoth/qwen_batch.hpp"

using namespace behemoth;

static int fails = 0;
#define CHECK(c, ...)                                      \
    do {                                                   \
        if (!(c)) {                                        \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                      \
            std::printf("\n");                             \
            ++fails;                                       \
        }                                                  \
    } while (0)

static uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
static float bf2f(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static double rbf(double x) { return double(bf2f(f2bf(float(x)))); }
static float e4m3_dec(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    float v = e == 0 ? std::ldexp(float(m) / 8.f, -6) : std::ldexp(1.f + float(m) / 8.f, e - 7);
    return s ? -v : v;
}
static uint8_t e4m3_enc(float v) {
    const uint8_t sg = v < 0 ? 0x80 : 0;
    float a = std::fabs(v);
    if (a >= 448.f) return sg | 0x7e;
    if (a < std::ldexp(1.f, -10)) return sg;
    if (a < std::ldexp(1.f, -6)) return sg | uint8_t(std::lrintf(a / std::ldexp(1.f, -9)));
    int ex;
    const float f = std::frexp(a, &ex);
    int e = ex - 1, m = int(std::lrintf((f * 2.f - 1.f) * 8.f));
    if (m == 8) m = 0, ++e;
    if (e > 8 || (e == 8 && m > 6)) return sg | 0x7e;
    return sg | uint8_t(((e + 7) << 3) | m);
}
static float g_e4[256];
static void init_tab() {
    for (int i = 0; i < 256; ++i) g_e4[i] = (i & 0x7f) == 0x7f ? 0.f : e4m3_dec(uint8_t(i));
}
static void parfor(long n, const std::function<void(long)> &f) {
    const int nt = int(std::min<long>(std::max(1u, std::thread::hardware_concurrency()), std::max<long>(1, n)));
    std::atomic<long> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&] {
            for (long i; (i = next.fetch_add(1)) < n;) f(i);
        });
    for (auto &t : th) t.join();
}

struct Err {
    double maxabs = 0, maxref = 0, num = 0, den = 0;
    void add(double got, double ref) {
        maxabs = std::max(maxabs, std::fabs(got - ref));
        maxref = std::max(maxref, std::fabs(ref));
        num += (got - ref) * (got - ref);
        den += ref * ref;
    }
    double rel_max() const { return maxabs / (maxref + 1e-30); }
    double rel_rms() const { return std::sqrt(num / (den + 1e-30)); }
};

// ------------------------------------------------------------------------------------------------ experts on the host
struct HostExperts {
    int E = 0, Il = 0;
    std::vector<uint8_t> wgu, wd;
    std::vector<float> sgu, sd;
};
// random weights ~ N(0, sd) quantised to e4m3 with an amax/448 scale per 128x128 block (like the checkpoint)
static void gen_matrix(std::vector<uint8_t> &w, std::vector<float> &s, size_t rows, size_t cols, float sd, uint32_t seed) {
    w.resize(rows * cols);
    s.resize(rows / 128 * (cols / 128));
    parfor(long(rows / 128), [&](long rb) {
        std::mt19937 rng(seed * 7919u + uint32_t(rb));
        std::normal_distribution<float> nd(0.f, sd);
        for (size_t cb = 0; cb < cols / 128; ++cb) {
            std::vector<float> v(128 * 128);
            float am = 0;
            for (auto &x : v) am = std::max(am, std::fabs(x = nd(rng)));
            const float sc = am / 448.f * (0.7f + 0.6f * float((rb + cb) % 5) / 4.f);
            s[size_t(rb) * (cols / 128) + cb] = sc;
            for (int i = 0; i < 128; ++i)
                for (int j = 0; j < 128; ++j)
                    w[(rb * 128 + i) * cols + cb * 128 + j] = e4m3_enc(std::min(448.f, std::max(-448.f, v[i * 128 + j] / sc)));
        }
    });
}
static HostExperts gen_experts(int E, int Il, uint32_t seed) {
    HostExperts h;
    h.E = E;
    h.Il = Il;
    h.wgu.resize(size_t(E) * 2 * Il * 2048);
    h.wd.resize(size_t(E) * 2048 * Il);
    h.sgu.resize(size_t(E) * 2 * Il / 128 * 16);
    h.sd.resize(size_t(E) * 16 * (Il / 128));
    parfor(E, [&](long e) {
        std::vector<uint8_t> a, b;
        std::vector<float> sa, sb;
        gen_matrix(a, sa, size_t(2) * Il, 2048, 0.02f, seed + uint32_t(e) * 2);
        gen_matrix(b, sb, 2048, size_t(Il), 0.02f, seed + uint32_t(e) * 2 + 1);
        std::memcpy(&h.wgu[size_t(e) * a.size()], a.data(), a.size());
        std::memcpy(&h.wd[size_t(e) * b.size()], b.data(), b.size());
        std::memcpy(&h.sgu[size_t(e) * sa.size()], sa.data(), sa.size() * 4);
        std::memcpy(&h.sd[size_t(e) * sb.size()], sb.data(), sb.size() * 4);
    });
    return h;
}
struct DevExperts {
    DeviceBuffer<uint8_t> wgu, wd;
    DeviceBuffer<float> sgu, sd;
    Q4Experts view(int E, int Il) const {
        Q4Experts q;
        q.wgu = wgu.data();
        q.wd = wd.data();
        q.sgu = sgu.data();
        q.sd = sd.data();
        q.E = E;
        q.Il = Il;
        return q;
    }
};
static void upload(DevExperts &d, const HostExperts &h) {
    d.wgu.upload(h.wgu);
    d.wd.upload(h.wd);
    d.sgu.upload(h.sgu);
    d.sd.upload(h.sd);
}

// dequantised row dot products (double): sum_kb xs[kb] * ws[kb] * sum_k e4m3(x) e4m3(w)
static double qdot(const uint8_t *x, const float *xs, const uint8_t *w, const float *ws, int K) {
    double a = 0;
    for (int kb = 0; kb < K / 128; ++kb) {
        double s = 0;
        for (int k = 0; k < 128; ++k) s += double(g_e4[x[kb * 128 + k]]) * double(g_e4[w[kb * 128 + k]]);
        a += s * double(xs[kb]) * double(ws[kb]);
    }
    return a;
}
static double silu_d(double x) { return x / (1.0 + std::exp(-x)); }

// ------------------------------------------------------------------------------------------------------ router + plan
static void test_router_plan(int T, int E, std::mt19937 &rng) {
    const int m = 272;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x(size_t(T) * 2048), w(size_t(m) * 2048, 0);
    for (auto &v : x) v = f2bf(nd(rng) * 2.f);
    for (size_t i = 0; i < size_t(E + 1) * 2048; ++i) w[i] = f2bf(nd(rng) * 0.03f);
    DeviceBuffer<uint16_t> dx, dw;
    DeviceBuffer<float> dl(size_t(T) * m), dwg(size_t(T) * 8), dsg{size_t(T)};
    DeviceBuffer<int> didx(size_t(T) * 8);
    dx.upload(x);
    dw.upload(w);
    q4_router_logits(dx.data(), 2048, T, dw.data(), m, dl.data(), nullptr);
    q4_router_topk(dl.data(), m, E, T, didx.data(), dwg.data(), dsg.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto lg = dl.download();
    auto idx = didx.download();
    auto wg = dwg.download();
    auto sg = dsg.download();
    Err el, ew, es;
    int setbad = 0, ordbad = 0;
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e <= E; ++e) {
            double a = 0;
            for (int k = 0; k < 2048; ++k) a += double(bf2f(x[size_t(t) * 2048 + k])) * double(bf2f(w[size_t(e) * 2048 + k]));
            const double g = lg[size_t(t) * m + e];
            // fp32-accumulated then bf16-rounded: within one bf16 ulp of the exact value
            el.add(g, rbf(a));
            if (std::fabs(g - a) > std::fabs(a) * 0.0079 + 1e-6) ++setbad;  // > 1 bf16 ulp (2^-7)
        }
        // top-8 from the GPU logits in double
        std::vector<double> p(E);
        double mx = -1e30, sum = 0;
        for (int e = 0; e < E; ++e) mx = std::max(mx, double(lg[size_t(t) * m + e]));
        for (int e = 0; e < E; ++e) sum += (p[size_t(e)] = std::exp(double(lg[size_t(t) * m + e]) - mx));
        for (auto &v : p) v /= sum;
        std::vector<int> ord(E);
        for (int e = 0; e < E; ++e) ord[size_t(e)] = e;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return p[size_t(a)] > p[size_t(b)]; });
        double tot = 0;
        for (int k = 0; k < 8; ++k) tot += p[size_t(ord[size_t(k)])];
        for (int k = 0; k < 8; ++k) {
            ordbad += idx[size_t(t) * 8 + k] != ord[size_t(k)];
            ew.add(wg[size_t(t) * 8 + k], p[size_t(ord[size_t(k)])] / tot);
        }
        es.add(sg[size_t(t)], 1.0 / (1.0 + std::exp(-double(lg[size_t(t) * m + E]))));
    }
    CHECK(setbad == 0, "router T %d: %d logits further than 1 bf16 ulp from the double reference", T, setbad);
    CHECK(ordbad == 0, "router T %d: %d top-8 slots differ from the CPU softmax/top-k of the same logits", T, ordbad);
    CHECK(ew.maxabs < 2e-6, "router T %d: weight error %.3g", T, ew.maxabs);
    CHECK(es.maxabs < 2e-6, "router T %d: shared gate error %.3g", T, es.maxabs);
    std::printf("router T %d E %d: logit err %.3g (max rel %.2e), top-8 ids exact, weight err %.2g, shared gate err %.2g\n", T, E, el.maxabs,
                el.rel_max(), ew.maxabs, es.maxabs);
}
// plan: counting sort vs std::stable_sort; tiles. skew: fraction of pairs drawn from 4 hot experts
static void test_plan(int T, int E, int tm, double skew, std::mt19937 &rng) {
    std::vector<int> idx(size_t(T) * 8);
    for (int t = 0; t < T; ++t) {
        std::vector<int> pick;
        while (pick.size() < 8) {
            const int e = (std::uniform_real_distribution<double>(0, 1)(rng) < skew) ? int(rng() % std::min(4, E)) : int(rng() % E);
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        for (int k = 0; k < 8; ++k) idx[size_t(t) * 8 + k] = pick[size_t(k)];
    }
    DeviceBuffer<int> didx;
    didx.upload(idx);
    DeviceBuffer<char> dws(q4_moe_plan_bytes(T, E, tm));
    Q4MoePlan p;
    q4_moe_plan_layout(p, dws.data(), T, E, tm);
    q4_moe_plan(didx.data(), p, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto dl = [&](const int *d, size_t n) {
        std::vector<int> v(n);
        HIP_CHECK(hipMemcpy(v.data(), d, n * 4, hipMemcpyDeviceToHost));
        return v;
    };
    auto counts = dl(p.counts, size_t(E)), offs = dl(p.offs, size_t(E) + 1), perm = dl(p.perm, size_t(T) * 8);
    auto nt = dl(p.ntiles, 1);
    auto te = dl(p.tile_e, size_t(p.maxtiles)), ts = dl(p.tile_s, size_t(p.maxtiles)), tn = dl(p.tile_n, size_t(p.maxtiles));
    std::vector<int> ord(idx.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = int(i);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return idx[size_t(a)] < idx[size_t(b)]; });
    bool ok = true;
    for (size_t i = 0; i < ord.size(); ++i) ok = ok && perm[i] == ord[i];
    CHECK(ok, "plan T %d E %d: sorted permutation differs from stable sort", T, E);
    int ntile_ref = 0, bad = 0, pos = 0;
    for (int e = 0; e < E; ++e) {
        const int c = int(std::count(idx.begin(), idx.end(), e));
        bad += counts[size_t(e)] != c || offs[size_t(e)] != pos;
        for (int i = 0; i * tm < c; ++i, ++ntile_ref) {
            const int k = ntile_ref;
            if (k >= p.maxtiles || te[size_t(k)] != e || ts[size_t(k)] != pos + i * tm || tn[size_t(k)] != std::min(tm, c - i * tm)) ++bad;
        }
        pos += c;
    }
    bad += offs[size_t(E)] != pos || nt[0] != ntile_ref;
    CHECK(bad == 0, "plan T %d E %d tm %d: %d counts / offsets / tiles wrong", T, E, tm, bad);
    std::printf("plan T %d E %d tm %d skew %.1f: %d tiles (max %d) matches the stable counting sort\n", T, E, tm, skew, nt[0], p.maxtiles);
}

// ------------------------------------------------------------------------------------------------------------- MoE
struct MoeCase {
    int T, E, Il, path;  // path: 1 small, 2 big
    bool check_all;
};
static void test_moe(const MoeCase &c, const HostExperts &re, const HostExperts &se, const DevExperts &dre, const DevExperts &dse,
                     std::mt19937 &rng) {
    const int T = c.T, E = c.E, Il = c.Il, P = T * 8, m = 272;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x(size_t(T) * 2048), rw(size_t(m) * 2048, 0);
    for (auto &v : x) v = f2bf(nd(rng) * 1.5f);
    for (size_t i = 0; i < size_t(E + 1) * 2048; ++i) rw[i] = f2bf(nd(rng) * 0.05f);
    DeviceBuffer<uint16_t> dx, drw;
    dx.upload(x);
    drw.upload(rw);
    const bool big = c.path == 2;
    const int mt = T <= 16 ? 1 : (T <= 32 ? 2 : 4), tm = big ? 128 : 16 * mt;
    // manual pipeline with all intermediates
    DeviceBuffer<uint8_t> x8(size_t(T) * 2048), h8(size_t(P) * Il), h8s(size_t(T) * Il);
    DeviceBuffer<float> xs(size_t(T) * 16), logits(size_t(T) * m), wgt{size_t(P)}, sg{size_t(T)}, hs(size_t(P) * Il / 128),
        hss(size_t(T) * Il / 128);
    DeviceBuffer<int> idx{size_t(P)};
    DeviceBuffer<uint16_t> h(size_t(P) * Il), y(size_t(P) * 2048), hS(size_t(T) * Il), yS(size_t(T) * 2048), out(size_t(T) * 2048),
        out2(size_t(T) * 2048);
    DeviceBuffer<char> pw(q4_moe_plan_bytes(T, E, tm)), ps(q4_moe_plan_bytes(T, 1, tm));
    DeviceBuffer<int> sperm{size_t(T)};
    Q4MoePlan pr, pls;
    q4_moe_plan_layout(pr, pw.data(), T, E, tm);
    q4_moe_plan_layout(pls, ps.data(), T, 1, tm);
    pls.perm = sperm.data();
    const Q4Experts qr = dre.view(E, Il), qs = dse.view(1, Il);
    q_act_quant(dx.data(), 2048, T, 2048, x8.data(), xs.data(), nullptr);
    q4_router_logits(dx.data(), 2048, T, drw.data(), m, logits.data(), nullptr);
    q4_router_topk(logits.data(), m, E, T, idx.data(), wgt.data(), sg.data(), nullptr);
    q4_moe_plan(idx.data(), pr, nullptr);
    q4_moe_plan_identity(pls, nullptr);
    if (big) {
        q4_gateup_big(qr, x8.data(), xs.data(), pr, 8, h.data(), nullptr);
        q_act_quant(h.data(), Il, P, Il, h8.data(), hs.data(), nullptr);
        q4_down_big(qr, h8.data(), hs.data(), pr, y.data(), nullptr);
        q4_gateup_big(qs, x8.data(), xs.data(), pls, 1, hS.data(), nullptr);
        q_act_quant(hS.data(), Il, T, Il, h8s.data(), hss.data(), nullptr);
        q4_down_big(qs, h8s.data(), hss.data(), pls, yS.data(), nullptr);
    } else {
        q4_gateup_small(qr, x8.data(), xs.data(), pr, 8, mt, h.data(), nullptr);
        q_act_quant(h.data(), Il, P, Il, h8.data(), hs.data(), nullptr);
        q4_down_small(qr, h8.data(), hs.data(), pr, mt, y.data(), nullptr);
        q4_gateup_small(qs, x8.data(), xs.data(), pls, 1, mt, hS.data(), nullptr);
        q_act_quant(hS.data(), Il, T, Il, h8s.data(), hss.data(), nullptr);
        q4_down_small(qs, h8s.data(), hss.data(), pls, mt, yS.data(), nullptr);
    }
    q4_moe_combine(y.data(), wgt.data(), yS.data(), sg.data(), T, out.data(), nullptr);
    // the library entry point must give the same bits
    Q4MoeWeights mw;
    mw.router = drw.data();
    mw.router_rows = m;
    mw.routed = qr;
    mw.shared = qs;
    DeviceBuffer<char> ws(q4_moe_workspace_bytes(T, E, Il));
    q4_moe_forward(mw, dx.data(), T, ws.data(), out2.data(), c.path, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto o1 = out.download(), o2 = out2.download();
    CHECK(std::memcmp(o1.data(), o2.data(), o1.size() * 2) == 0, "moe T %d: q4_moe_forward != manual pipeline", T);

    auto X8 = x8.download();
    auto XS = xs.download();
    auto IDX = idx.download();
    auto WGT = wgt.download();
    auto SG = sg.download();
    auto Hh = h.download();
    auto H8 = h8.download();
    auto HS = hs.download();
    auto Y = y.download();
    auto HSh = hS.download();
    auto H8s = h8s.download();
    auto HSs = hss.download();
    auto YS = yS.download();
    std::vector<int> perm(size_t(P) + 0), offs(size_t(E) + 1);
    HIP_CHECK(hipMemcpy(perm.data(), pr.perm, size_t(P) * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(offs.data(), pr.offs, size_t(E + 1) * 4, hipMemcpyDeviceToHost));
    // stage references on sampled sorted rows
    std::vector<int> rows;
    if (c.check_all || P <= 600)
        for (int i = 0; i < P; ++i) rows.push_back(i);
    else
        for (int i = 0; i < 300; ++i) rows.push_back(int(rng() % P));
    std::vector<int> row_e(size_t(P) + 0);
    for (int e = 0; e < E; ++e)
        for (int i = offs[size_t(e)]; i < offs[size_t(e) + 1]; ++i) row_e[size_t(i)] = e;
    std::vector<Err> eg(rows.size()), ed(rows.size());
    parfor(long(rows.size()), [&](long ri) {
        const int pos = rows[size_t(ri)], e = row_e[size_t(pos)], tok = perm[size_t(pos)] / 8, pair = perm[size_t(pos)];
        const uint8_t *xr = &X8[size_t(tok) * 2048];
        const float *xsr = &XS[size_t(tok) * 16];
        for (int f = 0; f < Il; ++f) {
            const double g = qdot(xr, xsr, &re.wgu[(size_t(e) * 2 * Il + f) * 2048], &re.sgu[(size_t(e) * 2 * Il / 128 + f / 128) * 16], 2048);
            const double u = qdot(xr, xsr, &re.wgu[(size_t(e) * 2 * Il + Il + f) * 2048], &re.sgu[(size_t(e) * 2 * Il / 128 + (Il + f) / 128) * 16], 2048);
            eg[size_t(ri)].add(bf2f(Hh[size_t(pos) * Il + f]), rbf(silu_d(rbf(g)) * rbf(u)));
        }
        for (int j = 0; j < 2048; ++j) {  // down from the GPU's quantised h
            const double v = qdot(&H8[size_t(pos) * Il], &HS[size_t(pos) * (Il / 128)], &re.wd[(size_t(e) * 2048 + j) * Il],
                                  &re.sd[(size_t(e) * 16 + j / 128) * (Il / 128)], Il);
            ed[size_t(ri)].add(bf2f(Y[size_t(pair) * 2048 + j]), rbf(v));
        }
    });
    Err g1, d1;
    for (size_t i = 0; i < rows.size(); ++i) {
        g1.maxabs = std::max(g1.maxabs, eg[i].maxabs), g1.maxref = std::max(g1.maxref, eg[i].maxref), g1.num += eg[i].num, g1.den += eg[i].den;
        d1.maxabs = std::max(d1.maxabs, ed[i].maxabs), d1.maxref = std::max(d1.maxref, ed[i].maxref), d1.num += ed[i].num, d1.den += ed[i].den;
    }
    CHECK(g1.rel_max() < 1e-2, "moe T %d path %d: gate/up max err / max|ref| %.3g", T, c.path, g1.rel_max());
    CHECK(d1.rel_max() < 1e-2, "moe T %d path %d: down max err / max|ref| %.3g", T, c.path, d1.rel_max());
    // shared expert (all tokens, identity plan)
    Err gs, ds;
    const int nsh = std::min(T, 64);
    for (int t = 0; t < nsh; ++t) {
        for (int f = 0; f < Il; ++f) {
            const double g = qdot(&X8[size_t(t) * 2048], &XS[size_t(t) * 16], &se.wgu[size_t(f) * 2048], &se.sgu[size_t(f / 128) * 16], 2048);
            const double u = qdot(&X8[size_t(t) * 2048], &XS[size_t(t) * 16], &se.wgu[(size_t(Il) + f) * 2048], &se.sgu[size_t((Il + f) / 128) * 16], 2048);
            gs.add(bf2f(HSh[size_t(t) * Il + f]), rbf(silu_d(rbf(g)) * rbf(u)));
        }
        for (int j = 0; j < 2048; ++j)
            ds.add(bf2f(YS[size_t(t) * 2048 + j]),
                   rbf(qdot(&H8s[size_t(t) * Il], &HSs[size_t(t) * (Il / 128)], &se.wd[size_t(j) * Il], &se.sd[size_t(j / 128) * (Il / 128)], Il)));
    }
    CHECK(gs.rel_max() < 1e-2 && ds.rel_max() < 1e-2, "moe T %d: shared expert err %.3g / %.3g", T, gs.rel_max(), ds.rel_max());
    // combine (double from the GPU's y)
    Err cb;
    for (int t = 0; t < std::min(T, 256); ++t)
        for (int j = 0; j < 2048; ++j) {
            double a = 0;
            for (int k = 0; k < 8; ++k) a += double(WGT[size_t(t) * 8 + k]) * bf2f(Y[(size_t(t) * 8 + k) * 2048 + j]);
            a += double(SG[size_t(t)]) * bf2f(YS[size_t(t) * 2048 + j]);
            cb.add(bf2f(o1[size_t(t) * 2048 + j]), rbf(a));
        }
    CHECK(cb.rel_max() < 6e-3, "moe T %d: combine err %.3g", T, cb.rel_max());
    // end to end: exact fp8 weights dequantised, bf16-free double math, no activation quantisation (the semantic error of W8A8)
    Err e2e;
    const int ne = std::min(T, 12);
    for (int t = 0; t < ne; ++t) {
        std::vector<double> acc(2048, 0.0);
        auto expert = [&](const HostExperts &he, int e, double scale) {
            std::vector<double> hh(size_t(Il) + 0);
            for (int f = 0; f < Il; ++f) {
                double g = 0, u = 0;
                for (int k = 0; k < 2048; ++k) {
                    const double xv = bf2f(x[size_t(t) * 2048 + k]);
                    g += xv * g_e4[he.wgu[(size_t(e) * 2 * Il + f) * 2048 + k]] * double(he.sgu[(size_t(e) * 2 * Il / 128 + f / 128) * 16 + k / 128]);
                    u += xv * g_e4[he.wgu[(size_t(e) * 2 * Il + Il + f) * 2048 + k]] * double(he.sgu[(size_t(e) * 2 * Il / 128 + (Il + f) / 128) * 16 + k / 128]);
                }
                hh[size_t(f)] = silu_d(g) * u;
            }
            for (int j = 0; j < 2048; ++j) {
                double a = 0;
                for (int f = 0; f < Il; ++f)
                    a += hh[size_t(f)] * g_e4[he.wd[(size_t(e) * 2048 + j) * Il + f]] * double(he.sd[(size_t(e) * 16 + j / 128) * (Il / 128) + f / 128]);
                acc[size_t(j)] += scale * a;
            }
        };
        for (int k = 0; k < 8; ++k) expert(re, IDX[size_t(t) * 8 + k], double(WGT[size_t(t) * 8 + k]));
        expert(se, 0, double(SG[size_t(t)]));
        for (int j = 0; j < 2048; ++j) e2e.add(bf2f(o1[size_t(t) * 2048 + j]), acc[size_t(j)]);
    }
    std::printf("moe T %d E %d Il %d %s: gate/up err %.2e, down err %.2e (max/max|ref|; rms %.1e / %.1e), shared %.2e/%.2e, combine %.2e; e2e vs exact-weight double "
                "(%d tokens): rms rel %.3f max rel %.3f\n",
                T, E, Il, big ? "big" : "small", g1.rel_max(), d1.rel_max(), g1.rel_rms(), d1.rel_rms(), gs.rel_max(), ds.rel_max(), cb.rel_max(), ne,
                e2e.rel_rms(), e2e.rel_max());
    CHECK(e2e.rel_rms() < 0.06, "moe T %d: end-to-end rms error %.3f", T, e2e.rel_rms());
}
// per-token bits do not depend on the other tokens / tile shape (small path: T = 8 vs the first 8 rows of T = 48; MT = 1 vs 4)
static void test_moe_invariance(const DevExperts &dre, const DevExperts &dse, int E, int Il, std::mt19937 &rng) {
    const int m = 272, T1 = 8, T2 = 48;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x(size_t(T2) * 2048), rw(size_t(m) * 2048, 0);
    for (auto &v : x) v = f2bf(nd(rng) * 1.5f);
    for (size_t i = 0; i < size_t(E + 1) * 2048; ++i) rw[i] = f2bf(nd(rng) * 0.05f);
    DeviceBuffer<uint16_t> dx, drw, o1(size_t(T1) * 2048), o2(size_t(T2) * 2048);
    dx.upload(x);
    drw.upload(rw);
    Q4MoeWeights mw;
    mw.router = drw.data();
    mw.router_rows = m;
    mw.routed = dre.view(E, Il);
    mw.shared = dse.view(1, Il);
    DeviceBuffer<char> w1(q4_moe_workspace_bytes(T1, E, Il)), w2(q4_moe_workspace_bytes(T2, E, Il));
    q4_moe_forward(mw, dx.data(), T1, w1.data(), o1.data(), 1, nullptr);
    q4_moe_forward(mw, dx.data(), T2, w2.data(), o2.data(), 1, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto a = o1.download(), b = o2.download();
    CHECK(std::memcmp(a.data(), b.data(), a.size() * 2) == 0, "moe invariance: token rows differ between T = %d and T = %d", T1, T2);
    std::printf("moe invariance: rows of T=%d (MT 1) bit-identical to the first %d rows of T=%d (MT 4)\n", T1, T1, T2);
}

// -------------------------------------------------------------------------------------------------------------- HC
static void test_hc(int T, bool final_mixer, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int W = 8192;
    std::vector<uint16_t> r(size_t(T) * W), gain(W), down(size_t(256) * W), up(size_t(W) * 256), inj_w(size_t(4) * W);
    for (size_t i = 0; i < r.size(); ++i) r[i] = f2bf(nd(rng) * (1.f + float(i % W) / 2048.f));
    for (int i = 0; i < W; ++i) gain[size_t(i)] = f2bf(final_mixer ? 2.4f + 0.3f * nd(rng) : 0.1f * nd(rng));
    for (auto &v : down) v = f2bf(nd(rng) / std::sqrt(8192.f));
    for (auto &v : up) v = f2bf(nd(rng) * 0.5f / 16.f);
    for (auto &v : inj_w) v = f2bf(nd(rng) / std::sqrt(8192.f) * 3.f);
    DeviceBuffer<uint16_t> dr, dg, dd, du, di, dmixed(size_t(T) * 2048);
    DeviceBuffer<float> dinv(size_t(T) * 4), dinj(size_t(T) * 4);
    dr.upload(r);
    dg.upload(gain);
    dd.upload(down);
    du.upload(up);
    di.upload(inj_w);
    DeviceBuffer<char> ws(q4_hc_workspace_bytes(T));
    Q4Hc hc;
    hc.gain = dg.data();
    hc.down = dd.data();
    hc.up = du.data();
    hc.inject = final_mixer ? nullptr : di.data();
    q4_hc_stats(dr.data(), T, dinv.data(), nullptr);
    q4_hc_read(hc, dr.data(), dinv.data(), T, ws.data(), dmixed.data(), dinj.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto inv = dinv.download();
    auto mixed = dmixed.download();
    auto inj = dinj.download();
    Err einv, emix, einj;
    for (int t = 0; t < T; ++t) {
        std::vector<double> xn(W);
        for (int s = 0; s < 4; ++s) {
            double ss = 0;
            for (int d = 0; d < 2048; ++d) ss += double(bf2f(r[size_t(t) * W + s * 2048 + d])) * bf2f(r[size_t(t) * W + s * 2048 + d]);
            const double iv = 1.0 / std::sqrt(ss / 2048 + 1e-6);
            einv.add(inv[size_t(t) * 4 + s], iv);
            for (int d = 0; d < 2048; ++d) xn[size_t(s * 2048 + d)] = rbf(double(bf2f(r[size_t(t) * W + s * 2048 + d])) * iv * (1.0 + bf2f(gain[size_t(s * 2048 + d)])));
        }
        std::vector<double> lo(256);
        for (int j = 0; j < 256; ++j) {
            double a = 0;
            for (int k = 0; k < W; ++k) a += xn[size_t(k)] * bf2f(down[size_t(j) * W + k]);
            lo[size_t(j)] = rbf(silu_d(a / 4.0));
        }
        for (int d = 0; d < 2048; ++d) {
            double mix = 0;
            for (int s = 0; s < 4; ++s) {
                double a = 0;
                for (int j = 0; j < 256; ++j) a += lo[size_t(j)] * bf2f(up[size_t(s * 2048 + d) * 256 + j]);
                mix += xn[size_t(s * 2048 + d)] / (1.0 + std::exp(-a));
            }
            emix.add(bf2f(mixed[size_t(t) * 2048 + d]), rbf(mix / 4.0));
        }
        if (!final_mixer)
            for (int s = 0; s < 4; ++s) {
                double a = 0;
                for (int k = 0; k < W; ++k) a += xn[size_t(k)] * bf2f(inj_w[size_t(s) * W + k]);
                einj.add(inj[size_t(t) * 4 + s], 2.0 / (1.0 + std::exp(-a / 4.0)));
            }
    }
    CHECK(einv.rel_max() < 1e-6, "hc stats T %d err %.3g", T, einv.rel_max());
    CHECK(emix.rel_max() < 1.2e-2, "hc mixed T %d err %.3g (rms %.3g)", T, emix.rel_max(), emix.rel_rms());
    CHECK(final_mixer || einj.maxabs < 2e-3, "hc inj T %d err %.3g", T, einj.maxabs);
    // write: r' = bf16(r + y * inj), with y = own + peer
    std::vector<uint16_t> own(size_t(T) * 2048), peer(size_t(T) * 2048);
    for (auto &v : own) v = f2bf(nd(rng));
    for (auto &v : peer) v = f2bf(nd(rng));
    DeviceBuffer<uint16_t> dow, dpe;
    dow.upload(own);
    dpe.upload(peer);
    DeviceBuffer<float> dinv2(size_t(T) * 4);
    q4_hc_write(dr.data(), dow.data(), dpe.data(), 0, dinj.data(), T, dinv2.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto r2 = dr.download();
    auto inv2 = dinv2.download();
    size_t badw = 0;
    Err einv2;
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < 4; ++s) {
            double ss = 0;
            for (int d = 0; d < 2048; ++d) {
                const size_t i = size_t(t) * W + s * 2048 + d;
                const float y = bf2f(own[size_t(t) * 2048 + d]) + bf2f(peer[size_t(t) * 2048 + d]);
                const uint16_t ref = f2bf(bf2f(r[i]) + y * (final_mixer ? 0.f : inj[size_t(t) * 4 + s]));
                if (!final_mixer) badw += ref != r2[i];
                ss += double(bf2f(r2[i])) * bf2f(r2[i]);
            }
            einv2.add(inv2[size_t(t) * 4 + s], 1.0 / std::sqrt(ss / 2048 + 1e-6));
        }
    CHECK(badw == 0, "hc write T %d: %zu elements differ from bf16(r + y*inj)", T, badw);
    CHECK(einv2.rel_max() < 1e-6, "hc write stats T %d err %.3g", T, einv2.rel_max());
    std::printf("hc %s T %d: inv err %.1e, mixed err %.2e (rms %.1e), inj err %.1e, write exact, write-stats err %.1e\n",
                final_mixer ? "final" : "block", T, einv.rel_max(), emix.rel_max(), emix.rel_rms(), einj.maxabs, einv2.rel_max());
}

// ---------------------------------------------------------------------------------------- DeltaNet 16/32, sigmoid gate
// CPU reference (double) of docs/QWEN4_MODEL_MATH.md section 7 for one sequence starting from S, ring
struct DeltaCfg {
    int nk, nv, K = 4;
    int conv_dim() const { return 2 * nk * 128 + nv * 128; }
    int value_dim() const { return nv * 128; }
    long W() const { return long(conv_dim()) + value_dim() + 2 * nv; }
};
static void delta_ref(const DeltaCfg &c, bool sigmoid_gate, const std::vector<float> &qkvz, int T, int pos0, std::vector<float> &ring,
                      std::vector<double> &S, const std::vector<uint16_t> &cw, const std::vector<uint16_t> &dn, const std::vector<float> &adt,
                      std::vector<double> &out) {
    const int cd = c.conv_dim(), K = c.K, nk = c.nk, nv = c.nv, V = c.value_dim();
    const long W = c.W();
    out.assign(size_t(T) * V, 0.0);
    for (int t = 0; t < T; ++t) {
        const int tp = pos0 + t;
        std::vector<double> cv(size_t(cd) + 0);
        for (int ch = 0; ch < cd; ++ch) {
            double a = 0;
            for (int k = 0; k < K; ++k) {
                const int p = tp - K + 1 + k;
                double xv = 0;
                if (p >= pos0) xv = qkvz[size_t(p - pos0) * size_t(W) + size_t(ch)];
                else if (p >= 0) xv = ring[size_t(ch) * K + size_t(p % K)];
                a += xv * bf2f(cw[size_t(ch) * K + size_t(k)]);
            }
            cv[size_t(ch)] = silu_d(a);
        }
        for (int ch = 0; ch < cd; ++ch) ring[size_t(ch) * K + size_t(tp % K)] = qkvz[size_t(t) * size_t(W) + size_t(ch)];
        std::vector<double> q(size_t(nk) * 128), k(size_t(nk) * 128);
        for (int h = 0; h < nk; ++h) {
            double qs = 0, ks = 0;
            for (int d = 0; d < 128; ++d) {
                qs += cv[size_t(h * 128 + d)] * cv[size_t(h * 128 + d)];
                ks += cv[size_t(nk * 128 + h * 128 + d)] * cv[size_t(nk * 128 + h * 128 + d)];
            }
            for (int d = 0; d < 128; ++d) {
                q[size_t(h * 128 + d)] = cv[size_t(h * 128 + d)] / std::sqrt(qs + 1e-6) / std::sqrt(128.0);
                k[size_t(h * 128 + d)] = cv[size_t(nk * 128 + h * 128 + d)] / std::sqrt(ks + 1e-6);
            }
        }
        const float *row = &qkvz[size_t(t) * size_t(W)];
        for (int hv = 0; hv < nv; ++hv) {
            const int kh = hv / (nv / nk);
            const double beta = 1.0 / (1.0 + std::exp(-double(row[cd + V + hv])));
            const double a = double(row[cd + V + nv + hv]) + adt[size_t(nv + hv)];
            const double sp = a > 20 ? a : std::log1p(std::exp(a));
            const double decay = std::exp(-std::exp(double(adt[size_t(hv)])) * sp);
            double *St = &S[size_t(hv) * 128 * 128];  // [kdim][vdim]
            std::vector<double> o(128, 0.0), mem(128, 0.0);
            for (int i = 0; i < 128; ++i)
                for (int j = 0; j < 128; ++j) {
                    St[i * 128 + j] *= decay;
                    mem[size_t(j)] += St[i * 128 + j] * k[size_t(kh * 128 + i)];
                }
            for (int j = 0; j < 128; ++j) {
                const double dlt = (cv[size_t(2 * nk * 128 + hv * 128 + j)] - mem[size_t(j)]) * beta;
                for (int i = 0; i < 128; ++i) St[i * 128 + j] += k[size_t(kh * 128 + i)] * dlt;
            }
            for (int i = 0; i < 128; ++i)
                for (int j = 0; j < 128; ++j) o[size_t(j)] += St[i * 128 + j] * q[size_t(kh * 128 + i)];
            double ss = 0;
            for (int j = 0; j < 128; ++j) ss += o[size_t(j)] * o[size_t(j)];
            const double inv = 1.0 / std::sqrt(ss / 128 + 1e-6);
            for (int j = 0; j < 128; ++j) {
                const double z = row[cd + hv * 128 + j];
                const double g = sigmoid_gate ? 1.0 / (1.0 + std::exp(-z)) : silu_d(z);
                out[size_t(t) * V + size_t(hv * 128 + j)] = o[size_t(j)] * inv * bf2f(dn[size_t(j)]) * g;
            }
        }
    }
}
static void test_delta_qwen4(int nk, int nv, bool sig, int T, std::mt19937 &rng) {
    DeltaCfg c{nk, nv};
    const int cd = c.conv_dim(), V = c.value_dim(), K = 4;
    const long W = c.W();
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> qkvz(size_t(T + 1) * size_t(W)), adt(size_t(2 * nv));
    for (auto &x : qkvz) x = nd(rng);
    for (int i = 0; i < nv; ++i) adt[size_t(i)] = -0.5f + 0.4f * nd(rng), adt[size_t(nv + i)] = 0.2f * nd(rng);
    std::vector<uint16_t> cw(size_t(cd) * K), dn(128);
    for (auto &x : cw) x = f2bf(nd(rng) * 0.4f);
    for (auto &x : dn) x = f2bf(0.95f + nd(rng) * 0.1f);
    std::vector<float> ring_ref(size_t(cd) * K, 0.f);
    std::vector<double> S(size_t(nv) * 128 * 128, 0.0), out_ref;
    delta_ref(c, sig, qkvz, T, 0, ring_ref, S, cw, dn, adt, out_ref);
    // GPU whole-chunk
    q_delta_gate_sigmoid(sig);
    DeviceBuffer<float> dq, dring, dS, dadt, cv(size_t(T) * cd);
    DeviceBuffer<uint16_t> dcw, ddn, out(size_t(T) * V);
    std::vector<float> zr(size_t(cd) * K, 0.f), zs(size_t(nv) * 128 * 128, 0.f);
    dq.upload(qkvz);
    dring.upload(zr);
    dS.upload(zs);
    dadt.upload(adt);
    dcw.upload(cw);
    ddn.upload(dn);
    q_delta_chunk2(dq.data(), dcw.data(), ddn.data(), dadt.data(), dring.data(), dS.data(), out.data(), cv.data(), T, 0, cd, V, nk, nv, K, 1e-6f, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto o = out.download();
    auto sg = dS.download();
    Err eo, es;
    for (size_t i = 0; i < o.size(); ++i) eo.add(bf2f(o[i]), out_ref[i]);
    for (size_t i = 0; i < sg.size(); ++i) es.add(sg[i], S[i]);
    CHECK(eo.rel_max() < 2e-2, "delta chunk %d/%d %s: out err %.3g", nk, nv, sig ? "sigmoid" : "silu", eo.rel_max());
    CHECK(es.rel_max() < 3e-3, "delta chunk %d/%d: state err %.3g", nk, nv, es.rel_max());
    // decode step (q_delta_b) continuing from the chunk's state and ring: row T of qkvz at position T
    std::vector<double> out1;
    delta_ref(c, sig, std::vector<float>(qkvz.begin() + long(T) * W, qkvz.end()), 1, T, ring_ref, S, cw, dn, adt, out1);
    const int bmax = 8;
    std::vector<int> meta(size_t(8) * bmax, 0);
    meta[size_t(bmax)] = 0;
    meta[size_t(2 * bmax)] = T;
    meta[size_t(3 * bmax)] = 0;
    DeviceBuffer<int> dmeta;
    dmeta.upload(meta);
    DeviceBuffer<float> drow;
    drow.upload(std::vector<float>(qkvz.begin() + long(T) * W, qkvz.end()));
    DeviceBuffer<uint16_t> o1{size_t(V)};
    q_delta_b(drow.data(), dcw.data(), ddn.data(), dadt.data(), dring.data(), dS.data(), o1.data(), dmeta.data(), bmax, 1, cd, V, nk, nv, K, 1e-6f, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto ob = o1.download();
    auto sg2 = dS.download();
    Err eb, esb;
    for (size_t i = 0; i < ob.size(); ++i) eb.add(bf2f(ob[i]), out1[i]);
    for (size_t i = 0; i < sg2.size(); ++i) esb.add(sg2[i], S[i]);
    CHECK(eb.rel_max() < 2e-2, "delta decode %d/%d %s: out err %.3g", nk, nv, sig ? "sigmoid" : "silu", eb.rel_max());
    CHECK(esb.rel_max() < 3e-3, "delta decode %d/%d: state err %.3g", nk, nv, esb.rel_max());
    q_delta_gate_sigmoid(false);
    std::printf("delta %d QK / %d V %s: chunk T %d out err %.2e state err %.2e; decode step out err %.2e state err %.2e (max/max|ref|)\n", nk, nv,
                sig ? "sigmoid" : "silu", T, eo.rel_max(), es.rel_max(), eb.rel_max(), esb.rel_max());
}

int main(int argc, char **argv) {
    init_tab();
    std::mt19937 rng(1234);
    const std::string only = argc > 1 ? argv[1] : "";
    auto want = [&](const char *n) { return only.empty() || only == n; };
    if (want("delta")) {
        test_delta_qwen4(8, 16, true, 70, rng);  // TP2 shard
        test_delta_qwen4(16, 32, true, 70, rng);
        test_delta_qwen4(16, 32, true, 200, rng);
        test_delta_qwen4(16, 32, false, 70, rng);  // silu path still the old behaviour
        test_delta_qwen4(8, 24, false, 70, rng);   // 27B TP shard shape
    }
    if (want("hc")) {
        test_hc(1, false, rng);
        test_hc(5, false, rng);
        test_hc(33, false, rng);
        test_hc(64, true, rng);
    }
    if (want("router")) {
        test_router_plan(1, 256, rng);
        test_router_plan(7, 256, rng);
        test_router_plan(200, 256, rng);
        test_router_plan(64, 128, rng);
        test_plan(1, 256, 16, 0, rng);
        test_plan(64, 256, 64, 0, rng);
        test_plan(64, 256, 64, 0.6, rng);
        test_plan(2048, 256, 128, 0, rng);
        test_plan(2048, 256, 128, 0.5, rng);
        test_plan(5000, 256, 16, 0.3, rng);
        test_plan(100, 128, 32, 0, rng);
    }
    if (want("moe")) {
        std::printf("generating experts...\n");
        std::fflush(stdout);
        // TP2 shard: 256 experts, Il = 256
        const HostExperts re = gen_experts(256, 256, 11), se = gen_experts(1, 256, 5000);
        DevExperts dre, dse;
        upload(dre, re);
        upload(dse, se);
        for (int T : {1, 3, 16}) test_moe({T, 256, 256, 1, true}, re, se, dre, dse, rng);
        for (int T : {17, 32, 64}) test_moe({T, 256, 256, 1, T <= 32}, re, se, dre, dse, rng);
        for (int T : {64, 300, 2048}) test_moe({T, 256, 256, 2, false}, re, se, dre, dse, rng);
        test_moe({200, 256, 256, 1, false}, re, se, dre, dse, rng);
        test_moe_invariance(dre, dse, 256, 256, rng);
        // expert-parallel shape: 128 local experts, Il = 512
        const HostExperts re2 = gen_experts(128, 512, 77), se2 = gen_experts(1, 512, 6000);
        DevExperts dre2, dse2;
        upload(dre2, re2);
        upload(dse2, se2);
        for (int T : {4, 64}) test_moe({T, 128, 512, 1, false}, re2, se2, dre2, dse2, rng);
        test_moe({512, 128, 512, 2, false}, re2, se2, dre2, dse2, rng);
    }
    std::printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}

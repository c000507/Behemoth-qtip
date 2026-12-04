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
    const int m = 272, slots = 9;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x(size_t(T) * 2048), w(size_t(m) * 2048, 0);
    for (auto &v : x) v = f2bf(nd(rng) * 2.f);
    for (size_t i = 0; i < size_t(E + 1) * 2048; ++i) w[i] = f2bf(nd(rng) * 0.03f);
    DeviceBuffer<uint16_t> dx, dw;
    DeviceBuffer<float> dl(size_t(T) * m), dwg(size_t(T) * slots);
    DeviceBuffer<int> didx(size_t(T) * slots), didx_ep(size_t(T) * 8);
    DeviceBuffer<float> dwg_ep(size_t(T) * 8);
    dx.upload(x);
    dw.upload(w);
    q4_router_logits(dx.data(), 2048, T, dw.data(), m, dl.data(), nullptr);
    q4_router_topk(dl.data(), m, E, T, slots, 0, 0, didx.data(), dwg.data(), nullptr);
    q4_router_topk(dl.data(), m, E, T, 8, E / 2, E / 2, didx_ep.data(), dwg_ep.data(), nullptr);  // expert-parallel rank 1
    HIP_CHECK(hipDeviceSynchronize());
    auto lg = dl.download();
    auto idx = didx.download();
    auto wg = dwg.download();
    auto idx_ep = didx_ep.download();
    Err el, ew, es;
    int setbad = 0, ordbad = 0, epbad = 0;
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e <= E; ++e) {
            double a = 0;
            for (int k = 0; k < 2048; ++k) a += double(bf2f(x[size_t(t) * 2048 + k])) * double(bf2f(w[size_t(e) * 2048 + k]));
            const double g = lg[size_t(t) * m + e];
            el.add(g, rbf(a));
            if (std::fabs(g - a) > std::fabs(a) * 0.0079 + 1e-6) ++setbad;  // > 1 bf16 ulp (2^-7)
        }
        std::vector<double> p(size_t(E) + 0);
        double mx = -1e30, sum = 0;
        for (int e = 0; e < E; ++e) mx = std::max(mx, double(lg[size_t(t) * m + e]));
        for (int e = 0; e < E; ++e) sum += (p[size_t(e)] = std::exp(double(lg[size_t(t) * m + e]) - mx));
        for (auto &v : p) v /= sum;
        std::vector<int> ord(size_t(E) + 0);
        for (int e = 0; e < E; ++e) ord[size_t(e)] = e;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return p[size_t(a)] > p[size_t(b)]; });
        double tot = 0;
        for (int k = 0; k < 8; ++k) tot += p[size_t(ord[size_t(k)])];
        for (int k = 0; k < 8; ++k) {
            ordbad += idx[size_t(t) * slots + k] != ord[size_t(k)];
            ew.add(wg[size_t(t) * slots + k], p[size_t(ord[size_t(k)])] / tot);
            const int e = ord[size_t(k)] - E / 2;
            epbad += idx_ep[size_t(t) * 8 + k] != (e >= 0 && e < E / 2 ? e : -1);
        }
        ordbad += idx[size_t(t) * slots + 8] != E;
        es.add(wg[size_t(t) * slots + 8], 1.0 / (1.0 + std::exp(-double(lg[size_t(t) * m + E]))));
    }
    CHECK(setbad == 0, "router T %d: %d logits further than 1 bf16 ulp from the double reference", T, setbad);
    CHECK(ordbad == 0, "router T %d: %d top-8 slots differ from the CPU softmax/top-k of the same logits", T, ordbad);
    CHECK(epbad == 0, "router T %d: %d expert-parallel ids wrong", T, epbad);
    CHECK(ew.maxabs < 2e-6, "router T %d: weight error %.3g", T, ew.maxabs);
    CHECK(es.maxabs < 2e-6, "router T %d: shared gate error %.3g", T, es.maxabs);
    std::printf("router T %d E %d: logit err %.3g (max rel %.2e), top-8 ids exact (+ shared slot, EP remap), weight err %.2g, shared gate err %.2g\n", T,
                E, el.maxabs, el.rel_max(), ew.maxabs, es.maxabs);
}
// plan: counting sort vs std::stable_sort; tiles. E experts in the plan (slots 9: the last one is the shared expert), skew: fraction of
// routed pairs drawn from 4 hot experts, drop: fraction of pairs set to -1
static void test_plan(int T, int slots, int E, int tm, double skew, double drop, std::mt19937 &rng) {
    const int P = T * slots, Er = slots == 9 ? E - 1 : E;
    std::vector<int> idx(size_t(P) + 0);
    for (int t = 0; t < T; ++t) {
        std::vector<int> pick;
        while (pick.size() < 8) {
            const int e = (std::uniform_real_distribution<double>(0, 1)(rng) < skew) ? int(rng() % std::min(4, Er)) : int(rng() % Er);
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        for (int k = 0; k < 8; ++k) idx[size_t(t) * slots + k] = pick[size_t(k)];
        if (slots == 9) idx[size_t(t) * slots + 8] = Er;
    }
    for (auto &e : idx)
        if (std::uniform_real_distribution<double>(0, 1)(rng) < drop) e = -1;
    DeviceBuffer<int> didx;
    didx.upload(idx);
    DeviceBuffer<char> dws(q4_moe_plan_bytes(T, slots, E, tm));
    Q4MoePlan p;
    q4_moe_plan_layout(p, dws.data(), T, slots, E, tm);
    q4_moe_plan(didx.data(), p, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto dl = [&](const int *d, size_t n) {
        std::vector<int> v(n);
        HIP_CHECK(hipMemcpy(v.data(), d, n * 4, hipMemcpyDeviceToHost));
        return v;
    };
    auto counts = dl(p.counts, size_t(E)), offs = dl(p.offs, size_t(E) + 1), perm = dl(p.perm, size_t(P));
    auto nt = dl(p.ntiles, 1);
    auto te = dl(p.tile_e, size_t(p.maxtiles)), ts = dl(p.tile_s, size_t(p.maxtiles)), tn = dl(p.tile_n, size_t(p.maxtiles));
    std::vector<int> ord;
    for (int i = 0; i < P; ++i)
        if (idx[size_t(i)] >= 0) ord.push_back(i);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return idx[size_t(a)] < idx[size_t(b)]; });
    bool ok = true;  // order inside an expert is arbitrary (atomics): compare each expert's segment as a set
    {
        size_t b = 0;
        for (int e = 0; e < E; ++e) {
            size_t c = 0;
            while (b + c < ord.size() && idx[size_t(ord[b + c])] == e) ++c;
            std::vector<int> seg(perm.begin() + long(b), perm.begin() + long(b + c));
            std::sort(seg.begin(), seg.end());
            for (size_t i = 0; i < c; ++i) ok = ok && seg[i] == ord[b + i];
            b += c;
        }
    }
    CHECK(ok, "plan T %d E %d: permutation differs from the stable sort (as per-expert sets)", T, E);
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
    std::printf("plan T %d slots %d E %d tm %d skew %.1f drop %.1f (%s): %d tiles (max %d) matches the stable counting sort\n", T, slots, E, tm, skew, drop,
                P <= 2048 ? "1 launch" : "3 launches", nt[0], p.maxtiles);
}

// ------------------------------------------------------------------------------------------------------------- MoE
struct MoeCase {
    int T, E, Il, path;  // path: 1 small, 2 big
    bool check_all;
};
static void test_moe(const MoeCase &c, const HostExperts &re, const HostExperts &se, const DevExperts &dre, const DevExperts &dse,
                     std::mt19937 &rng) {
    const int T = c.T, E = c.E, Il = c.Il, slots = 9, P = T * slots, m = 272;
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
    DeviceBuffer<uint8_t> x8{size_t(T) * 2048}, h8{size_t(P) * Il};
    DeviceBuffer<float> xs{size_t(T) * 16}, logits{size_t(T) * m}, wgt{size_t(P)}, hs{size_t(P) * Il / 128};
    DeviceBuffer<int> idx{size_t(P)};
    DeviceBuffer<uint16_t> h{size_t(P) * Il}, y{size_t(P) * 2048}, out{size_t(T) * 2048}, out2{size_t(T) * 2048};
    DeviceBuffer<char> pw{q4_moe_plan_bytes(T, slots, E + 1, tm)};
    Q4MoePlan pl;
    q4_moe_plan_layout(pl, pw.data(), T, slots, E + 1, tm);
    const Q4Experts qr = dre.view(E, Il), qs = dse.view(1, Il);
    q_act_quant(dx.data(), 2048, T, 2048, x8.data(), xs.data(), nullptr);
    q4_router_logits(dx.data(), 2048, T, drw.data(), m, logits.data(), nullptr);
    q4_router_topk(logits.data(), m, E, T, slots, 0, 0, idx.data(), wgt.data(), nullptr);
    q4_moe_plan(idx.data(), pl, nullptr);
    if (big) {
        q4_gateup_big(qr, qs, x8.data(), xs.data(), pl, slots, h.data(), nullptr);
        q_act_quant(h.data(), Il, P, Il, h8.data(), hs.data(), nullptr);
        q4_down_big(qr, qs, h8.data(), hs.data(), pl, y.data(), nullptr);
    } else {
        q4_gateup_small(qr, qs, x8.data(), xs.data(), pl, slots, mt, h.data(), nullptr);
        q_act_quant(h.data(), Il, P, Il, h8.data(), hs.data(), nullptr);
        q4_down_small(qr, qs, h8.data(), hs.data(), pl, mt, y.data(), nullptr);
    }
    q4_moe_combine(y.data(), wgt.data(), slots, T, out.data(), nullptr);
    // the library entry point must give the same bits
    Q4MoeWeights mw;
    mw.router = drw.data();
    mw.router_rows = m;
    mw.E_global = E;
    mw.routed = qr;
    mw.shared = qs;
    DeviceBuffer<char> ws{q4_moe_workspace_bytes(T, E, Il, true)};
    q4_moe_forward(mw, dx.data(), T, ws.data(), out2.data(), c.path, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto o1 = out.download(), o2 = out2.download();
    CHECK(std::memcmp(o1.data(), o2.data(), o1.size() * 2) == 0, "moe T %d: q4_moe_forward != manual pipeline", T);

    auto X8 = x8.download();
    auto XS = xs.download();
    auto IDX = idx.download();
    auto WGT = wgt.download();
    auto Hh = h.download();
    auto H8 = h8.download();
    auto HS = hs.download();
    auto Y = y.download();
    std::vector<int> perm(size_t(P) + 0), offs(size_t(E) + 2);
    HIP_CHECK(hipMemcpy(perm.data(), pl.perm, size_t(P) * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(offs.data(), pl.offs, size_t(E + 2) * 4, hipMemcpyDeviceToHost));
    std::vector<int> rows;
    if (c.check_all || P <= 700)
        for (int i = 0; i < P; ++i) rows.push_back(i);
    else {
        for (int i = 0; i < 300; ++i) rows.push_back(int(rng() % P));
        for (int i = 0; i < 40; ++i) rows.push_back(offs[size_t(E)] + int(rng() % T));  // shared expert rows
    }
    std::vector<int> row_e(size_t(P) + 0);
    for (int e = 0; e <= E; ++e)
        for (int i = offs[size_t(e)]; i < offs[size_t(e) + 1]; ++i) row_e[size_t(i)] = e;
    auto exp_of = [&](int e) -> std::pair<const HostExperts *, int> { return e == E ? std::make_pair(&se, 0) : std::make_pair(&re, e); };
    std::vector<Err> eg(rows.size()), ed(rows.size());
    parfor(long(rows.size()), [&](long ri) {
        const int pos = rows[size_t(ri)], e = row_e[size_t(pos)], pair = perm[size_t(pos)], tok = pair / slots;
        const auto [he, el] = exp_of(e);
        const uint8_t *xr = &X8[size_t(tok) * 2048];
        const float *xsr = &XS[size_t(tok) * 16];
        for (int f = 0; f < Il; ++f) {
            const double g = qdot(xr, xsr, &he->wgu[(size_t(el) * 2 * Il + f) * 2048], &he->sgu[(size_t(el) * 2 * Il / 128 + f / 128) * 16], 2048);
            const double u = qdot(xr, xsr, &he->wgu[(size_t(el) * 2 * Il + Il + f) * 2048], &he->sgu[(size_t(el) * 2 * Il / 128 + (Il + f) / 128) * 16], 2048);
            eg[size_t(ri)].add(bf2f(Hh[size_t(pos) * Il + f]), rbf(silu_d(rbf(g)) * rbf(u)));
        }
        for (int j = 0; j < 2048; ++j) {  // down from the GPU's quantised h
            const double v = qdot(&H8[size_t(pos) * Il], &HS[size_t(pos) * (Il / 128)], &he->wd[(size_t(el) * 2048 + j) * Il],
                                  &he->sd[(size_t(el) * 16 + j / 128) * (Il / 128)], Il);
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
    Err cb;  // combine (double from the GPU's y)
    for (int t = 0; t < std::min(T, 256); ++t)
        for (int j = 0; j < 2048; ++j) {
            double a = 0;
            for (int k = 0; k < slots; ++k) a += double(WGT[size_t(t) * slots + k]) * bf2f(Y[(size_t(t) * slots + k) * 2048 + j]);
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
        for (int k = 0; k < 8; ++k) expert(re, IDX[size_t(t) * slots + k], double(WGT[size_t(t) * slots + k]));
        expert(se, 0, double(WGT[size_t(t) * slots + 8]));
        for (int j = 0; j < 2048; ++j) e2e.add(bf2f(o1[size_t(t) * 2048 + j]), acc[size_t(j)]);
    }
    std::printf("moe T %d E %d Il %d %s: gate/up err %.2e, down err %.2e (max/max|ref|; rms %.1e / %.1e), combine %.2e; e2e vs exact-weight double "
                "(%d tokens, routed + shared): rms rel %.3f max rel %.3f\n",
                T, E, Il, big ? "big" : "small", g1.rel_max(), d1.rel_max(), g1.rel_rms(), d1.rel_rms(), cb.rel_max(), ne, e2e.rel_rms(), e2e.rel_max());
    CHECK(e2e.rel_rms() < 0.06, "moe T %d: end-to-end rms error %.3f", T, e2e.rel_rms());
}
// per-token bits do not depend on the other tokens / tile shape (small path: T = 8 vs the first 8 rows of T = 48; MT = 1 vs 4)
static void test_moe_invariance(const DevExperts &dre, const DevExperts &dse, int E, int Il, std::mt19937 &rng) {
    const int m = 272, T1 = 8, T2 = 48;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x(size_t(T2) * 2048), rw(size_t(m) * 2048, 0);
    for (auto &v : x) v = f2bf(nd(rng) * 1.5f);
    for (size_t i = 0; i < size_t(E + 1) * 2048; ++i) rw[i] = f2bf(nd(rng) * 0.05f);
    DeviceBuffer<uint16_t> dx, drw, o1{size_t(T1) * 2048}, o2{size_t(T2) * 2048};
    dx.upload(x);
    drw.upload(rw);
    Q4MoeWeights mw;
    mw.router = drw.data();
    mw.router_rows = m;
    mw.E_global = E;
    mw.routed = dre.view(E, Il);
    mw.shared = dse.view(1, Il);
    DeviceBuffer<char> w1{q4_moe_workspace_bytes(T1, E, Il, true)}, w2{q4_moe_workspace_bytes(T2, E, Il, true)};
    q4_moe_forward(mw, dx.data(), T1, w1.data(), o1.data(), 1, nullptr);
    q4_moe_forward(mw, dx.data(), T2, w2.data(), o2.data(), 1, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto a = o1.download(), b = o2.download();
    CHECK(std::memcmp(a.data(), b.data(), a.size() * 2) == 0, "moe invariance: token rows differ between T = %d and T = %d", T1, T2);
    std::printf("moe invariance: rows of T=%d (MT 1) bit-identical to the first %d rows of T=%d (MT 4)\n", T1, T1, T2);
}
// expert-parallel pair of ranks: the two partial outputs (local experts only, shared expert on rank 0) sum to the TP result
static void test_moe_ep(int T, const HostExperts &re, const HostExperts &se, const DevExperts &dre, const DevExperts &dse, int E, int Il,
                        std::mt19937 &rng) {
    const int m = 272, h2 = E / 2;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x(size_t(T) * 2048), rw(size_t(m) * 2048, 0);
    for (auto &v : x) v = f2bf(nd(rng) * 1.5f);
    for (size_t i = 0; i < size_t(E + 1) * 2048; ++i) rw[i] = f2bf(nd(rng) * 0.05f);
    DeviceBuffer<uint16_t> dx, drw;
    dx.upload(x);
    drw.upload(rw);
    // full model on one "GPU" (reference result)
    Q4MoeWeights full;
    full.router = drw.data();
    full.router_rows = m;
    full.E_global = E;
    full.routed = dre.view(E, Il);
    full.shared = dse.view(1, Il);
    DeviceBuffer<uint16_t> o_full{size_t(T) * 2048}, o0{size_t(T) * 2048}, o1{size_t(T) * 2048};
    DeviceBuffer<char> wf{q4_moe_workspace_bytes(T, E, Il, true)}, w0{q4_moe_workspace_bytes(T, h2, Il, true)}, w1{q4_moe_workspace_bytes(T, h2, Il, false)};
    q4_moe_forward(full, dx.data(), T, wf.data(), o_full.data(), 1, nullptr);
    // rank r holds experts [r*h2, (r+1)*h2): views into the same arrays
    auto view = [&](int base) {
        Q4Experts q = dre.view(h2, Il);
        q.wgu += size_t(base) * 2 * Il * 2048;
        q.wd += size_t(base) * 2048 * Il;
        q.sgu += size_t(base) * 2 * Il / 128 * 16;
        q.sd += size_t(base) * 16 * (Il / 128);
        return q;
    };
    Q4MoeWeights r0 = full, r1 = full;
    r0.routed = view(0);
    r0.ep_base = 0;
    r1.routed = view(h2);
    r1.ep_base = h2;
    r1.with_shared = false;
    q4_moe_forward(r0, dx.data(), T, w0.data(), o0.data(), 1, nullptr);
    q4_moe_forward(r1, dx.data(), T, w1.data(), o1.data(), 1, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto a = o_full.download(), b = o0.download(), c = o1.download();
    Err e;
    for (size_t i = 0; i < a.size(); ++i) e.add(double(bf2f(b[i])) + double(bf2f(c[i])), bf2f(a[i]));
    CHECK(e.rel_max() < 1.5e-2, "moe EP T %d: rank0 + rank1 != TP/full result (%.3g)", T, e.rel_max());
    std::printf("moe EP T %d: rank0 (experts 0..%d + shared) + rank1 vs full single-GPU result: max err / max|ref| %.2e (bf16 rounding of the two partials)\n", T,
                h2 - 1, e.rel_max());
}

// -------------------------------------------------------------------------------------------------------------- HC
static void test_hc(int T, bool final_mixer, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int W = 8192;
    std::vector<uint16_t> r(size_t(T) * W), gain(W), gain2(W), down(size_t(256) * W), up(size_t(W) * 256), inj_w(size_t(4) * W);
    for (size_t i = 0; i < r.size(); ++i) r[i] = f2bf(nd(rng) * (1.f + float(i % W) / 2048.f));
    for (int i = 0; i < W; ++i) gain[size_t(i)] = f2bf(final_mixer ? 2.4f + 0.3f * nd(rng) : 0.1f * nd(rng)), gain2[size_t(i)] = f2bf(0.1f * nd(rng) - 0.05f);
    for (auto &v : down) v = f2bf(nd(rng) / std::sqrt(8192.f));
    for (auto &v : up) v = f2bf(nd(rng) * 0.5f / 16.f);
    for (auto &v : inj_w) v = f2bf(nd(rng) / std::sqrt(8192.f) * 3.f);
    DeviceBuffer<uint16_t> dr, dg, dg2, dd, du, di, dxn{size_t(T) * W}, dmixed{size_t(T) * 2048};
    DeviceBuffer<float> dinj{size_t(T) * 4};
    dr.upload(r);
    dg.upload(gain);
    dg2.upload(gain2);
    dd.upload(down);
    du.upload(up);
    di.upload(inj_w);
    DeviceBuffer<char> ws{q4_hc_workspace_bytes(T)};
    Q4Hc hc;
    hc.gain = dg.data();
    hc.down = dd.data();
    hc.up = du.data();
    hc.inject = final_mixer ? nullptr : di.data();
    const bool hc8 = std::getenv("QWEN4_HC_FP8") != nullptr && T <= 64;
    DeviceBuffer<uint8_t> dd8{size_t(256) * 8192}, du8{size_t(8192) * 256};
    DeviceBuffer<float> dds{size_t(2) * 64}, dus{size_t(64) * 2};
    DeviceBuffer<uint8_t> hx8{size_t(T) * 2048};
    DeviceBuffer<float> hxs{size_t(T) * 16};
    if (hc8) {  // fp8 weights (load-time 128x128 quantisation of the bf16 ones) + quantising mix
        q_quant_weight_bf16(dd.data(), 256, 8192, dd8.data(), dds.data(), nullptr);
        q_quant_weight_bf16(du.data(), 8192, 256, du8.data(), dus.data(), nullptr);
        hc.down8 = dd8.data();
        hc.down_s = dds.data();
        hc.up8 = du8.data();
        hc.up_s = dus.data();
    }
    q4_hc_norm(dr.data(), dg.data(), T, dxn.data(), nullptr);
    if (hc8) q4_hc_read(hc, dxn.data(), T, ws.data(), dmixed.data(), dinj.data(), nullptr, hx8.data(), hxs.data());
    else q4_hc_read(hc, dxn.data(), T, ws.data(), dmixed.data(), dinj.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    if (T <= 64) {  // fused activation quantisation of the mixed rows (128-feature blocks): same bytes as q_act_quant of the bf16 mixed rows
        DeviceBuffer<uint16_t> m2{size_t(T) * 2048};
        DeviceBuffer<uint8_t> x8{size_t(T) * 2048}, x8r{size_t(T) * 2048};
        DeviceBuffer<float> xs{size_t(T) * 16}, xsr{size_t(T) * 16}, inj2{size_t(T) * 4};
        q4_hc_read(hc, dxn.data(), T, ws.data(), m2.data(), inj2.data(), nullptr, x8.data(), xs.data());
        q_act_quant(m2.data(), 2048, T, 2048, x8r.data(), xsr.data(), nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto A = m2.download(), B0 = dmixed.download();
        auto P = x8.download(), Q = x8r.download();
        auto S1 = xs.download(), S2 = xsr.download();
        auto I1 = inj2.download(), I0 = dinj.download();
        CHECK(std::memcmp(A.data(), B0.data(), A.size() * 2) == 0, "hc T %d: mixed rows differ between the plain and the quantising mix kernel", T);
        CHECK(std::memcmp(P.data(), Q.data(), P.size()) == 0 && std::memcmp(S1.data(), S2.data(), S1.size() * 4) == 0, "hc T %d: fused fp8 activations differ from q_act_quant", T);
        CHECK(final_mixer || std::memcmp(I1.data(), I0.data(), I1.size() * 4) == 0, "hc T %d: inj differs", T);
    }
    auto xnh = dxn.download();
    auto mixed = dmixed.download();
    auto inj = dinj.download();
    Err exn, emix, einj;
    for (int t = 0; t < T; ++t) {
        std::vector<double> xn(W);
        for (int s = 0; s < 4; ++s) {
            double ss = 0;
            for (int d = 0; d < 2048; ++d) ss += double(bf2f(r[size_t(t) * W + s * 2048 + d])) * bf2f(r[size_t(t) * W + s * 2048 + d]);
            const double iv = 1.0 / std::sqrt(ss / 2048 + 1e-6);
            for (int d = 0; d < 2048; ++d) {
                xn[size_t(s * 2048 + d)] = rbf(double(bf2f(r[size_t(t) * W + s * 2048 + d])) * iv * (1.0 + bf2f(gain[size_t(s * 2048 + d)])));
                exn.add(bf2f(xnh[size_t(t) * W + s * 2048 + d]), xn[size_t(s * 2048 + d)]);
            }
        }
        std::vector<double> lo(256);
        for (int j = 0; j < 256; ++j) {
            double a = 0;
            for (int k = 0; k < W; ++k) a += double(bf2f(xnh[size_t(t) * W + k])) * bf2f(down[size_t(j) * W + k]);  // from the GPU's xn
            lo[size_t(j)] = rbf(silu_d(a / 4.0));
        }
        for (int d = 0; d < 2048; ++d) {
            double mix = 0;
            for (int s = 0; s < 4; ++s) {
                double a = 0;
                for (int j = 0; j < 256; ++j) a += lo[size_t(j)] * bf2f(up[size_t(s * 2048 + d) * 256 + j]);
                mix += double(bf2f(xnh[size_t(t) * W + s * 2048 + d])) / (1.0 + std::exp(-a));
            }
            emix.add(bf2f(mixed[size_t(t) * 2048 + d]), rbf(mix / 4.0));
        }
        if (!final_mixer)
            for (int s = 0; s < 4; ++s) {
                double a = 0;
                for (int k = 0; k < W; ++k) a += double(bf2f(xnh[size_t(t) * W + k])) * bf2f(inj_w[size_t(s) * W + k]);
                einj.add(inj[size_t(t) * 4 + s], 2.0 / (1.0 + std::exp(-a / 4.0)));
            }
    }
    CHECK(exn.rel_max() < 4.1e-3, "hc norm T %d err %.3g", T, exn.rel_max());  // <= 1 bf16 ulp
    CHECK(emix.rel_max() < (hc8 ? 0.15 : 1.2e-2), "hc mixed T %d err %.3g (rms %.3g)", T, emix.rel_max(), emix.rel_rms());
    CHECK(final_mixer || einj.maxabs < (hc8 ? 5e-2 : 2e-3), "hc inj T %d err %.3g", T, einj.maxabs);
    if (hc8) std::printf("  (fp8 hyper-connection weights: mixed err max %.3g rms %.3g, inj err %.3g)\n", emix.rel_max(), emix.rel_rms(), einj.maxabs);
    // write: r' = bf16(r + y * inj) (y = own + peer), xn' = norm(r'; gain2)
    std::vector<uint16_t> own(size_t(T) * 2048), peer(size_t(T) * 2048);
    for (auto &v : own) v = f2bf(nd(rng));
    for (auto &v : peer) v = f2bf(nd(rng));
    DeviceBuffer<uint16_t> dow, dpe, dxn2{size_t(T) * W};
    dow.upload(own);
    dpe.upload(peer);
    std::vector<float> ones(size_t(T) * 4, 1.f);
    DeviceBuffer<float> dones;
    dones.upload(final_mixer ? ones : inj);
    q4_hc_write(dr.data(), dow.data(), dpe.data(), 0, dones.data(), dg2.data(), T, dxn2.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto r2 = dr.download();
    auto xn2 = dxn2.download();
    Err ew, ex2;
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < 4; ++s) {
            double ss = 0;
            for (int d = 0; d < 2048; ++d) {
                const size_t i = size_t(t) * W + s * 2048 + d;
                const double y = double(bf2f(own[size_t(t) * 2048 + d])) + double(bf2f(peer[size_t(t) * 2048 + d]));
                const double ij = final_mixer ? 1.0 : double(inj[size_t(t) * 4 + s]);
                const double exact = double(bf2f(r[i])) + y * ij;
                ew.add(bf2f(r2[i]), exact);  // within one bf16 ulp (rounding of the fp32 sum, fma or not)
                ss += double(bf2f(r2[i])) * bf2f(r2[i]);
            }
            const double iv = 1.0 / std::sqrt(ss / 2048 + 1e-6);
            for (int d = 0; d < 2048; ++d) {
                const size_t i = size_t(t) * W + s * 2048 + d;
                ex2.add(bf2f(xn2[i]), double(bf2f(r2[i])) * iv * (1.0 + bf2f(gain2[size_t(s * 2048 + d)])));
            }
        }
    CHECK(ew.rel_max() < 4.1e-3, "hc write T %d: r err %.3g", T, ew.rel_max());
    CHECK(ex2.rel_max() < 4.1e-3, "hc write T %d: xn err %.3g", T, ex2.rel_max());
    std::printf("hc %s T %d: xn err %.1e, mixed err %.2e (rms %.1e), inj err %.1e; write: r err %.1e, next xn err %.1e (max/max|ref|; bf16 ulp = 3.9e-3)\n",
                final_mixer ? "final" : "block", T, exn.rel_max(), emix.rel_max(), emix.rel_rms(), einj.maxabs, ew.rel_max(), ex2.rel_max());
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

// ------------------------------------------------------------------------------------------------ decode bf16 GEMM
static void test_gemm(int m, int m2, int n, int rows, bool bf, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int ldx = n + 8;  // strided input rows
    std::vector<uint16_t> w(size_t(m) * n), w2(size_t(std::max(m2, 16)) * n), x(size_t(rows) * ldx);
    for (auto &v : w) v = f2bf(nd(rng) * 0.03f);
    for (auto &v : w2) v = f2bf(nd(rng) * 0.03f);
    for (auto &v : x) v = f2bf(nd(rng));
    DeviceBuffer<uint16_t> dw, dw2, dx;
    dw.upload(w);
    dw2.upload(w2);
    dx.upload(x);
    const int ldy = m + 16, ldy2 = std::max(m2, 16) + 8;
    DeviceBuffer<float> yf{size_t(rows) * ldy}, yf2{size_t(rows) * ldy2};
    DeviceBuffer<uint16_t> yb{size_t(rows) * ldy}, yb2{size_t(rows) * ldy2};
    if (bf) q4_gemm_bf16(dw.data(), m, n, dx.data(), ldx, rows, yb.data(), ldy, true, nullptr, m2 ? dw2.data() : nullptr, m2, yb2.data(), ldy2);
    else q4_gemm_bf16(dw.data(), m, n, dx.data(), ldx, rows, yf.data(), ldy, false, nullptr, m2 ? dw2.data() : nullptr, m2, yf2.data(), ldy2);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> a, a2;
    std::vector<uint16_t> b, b2;
    if (bf) b = yb.download(), b2 = yb2.download();
    else a = yf.download(), a2 = yf2.download();
    Err e;
    for (int seg = 0; seg < (m2 ? 2 : 1); ++seg) {
        const int mm = seg ? m2 : m, lly = seg ? ldy2 : ldy;
        const std::vector<uint16_t> &ww = seg ? w2 : w;
        std::vector<Err> er(size_t(rows) + 0);
        parfor(rows, [&](long r) {
            for (int j = 0; j < mm; ++j) {
                double acc = 0;
                for (int k = 0; k < n; ++k) acc += double(bf2f(ww[size_t(j) * n + k])) * double(bf2f(x[size_t(r) * ldx + k]));
                const double got = bf ? bf2f((seg ? b2 : b)[size_t(r) * lly + j]) : (seg ? a2 : a)[size_t(r) * lly + j];
                er[size_t(r)].add(got, bf ? rbf(acc) : acc);
            }
        });
        for (auto &q : er) e.maxabs = std::max(e.maxabs, q.maxabs), e.maxref = std::max(e.maxref, q.maxref);
    }
    CHECK(e.rel_max() < (bf ? 4.1e-3 : 1e-5), "gemm m %d+%d n %d rows %d %s: err %.3g", m, m2, n, rows, bf ? "bf16" : "f32", e.rel_max());
    std::printf("gemm m %d + %d n %d rows %d out %s: max err / max|ref| %.2e\n", m, m2, n, rows, bf ? "bf16" : "f32", e.rel_max());
}

// ------------------------------------------------------------------------------------- fused exchange (2 GPUs)
// producer (skinny GEMM or MoE combine, mirroring into the host slot) + q4_hc_write_ar on two devices, 24 rounds (slots wrap)
struct ArRank {
    int dev;
    char *host = nullptr;
    unsigned *flags = nullptr;
    unsigned *seq = nullptr, *ctr = nullptr;
    uint16_t *r = nullptr, *own = nullptr, *xn = nullptr, *w = nullptr, *x = nullptr, *y = nullptr, *gain = nullptr;
    float *inj = nullptr, *wgt = nullptr;
    hipStream_t st = nullptr;
};
static void test_ar(int T, std::mt19937 &rng) {
    int ndev = 0;
    HIP_CHECK(hipGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("ar: needs 2 GPUs, skipped\n");
        return;
    }
    const int W = 8192, H = 2048, NSLOT = 4, ROUNDS = 24;
    const long slot_bytes = long(64) * H * 4;
    std::normal_distribution<float> nd(0.f, 1.f);
    ArRank rk[2];
    std::vector<uint16_t> r0(size_t(T) * W), gain(W), wh[2], xh[2][ROUNDS], yh[2][ROUNDS];
    std::vector<float> inj(size_t(T) * 4), wgt[2][ROUNDS];
    for (auto &v : r0) v = f2bf(nd(rng));
    for (auto &v : gain) v = f2bf(0.1f * nd(rng));
    for (auto &v : inj) v = 0.5f + std::uniform_real_distribution<float>(0, 1)(rng);
    for (int k = 0; k < 2; ++k) {
        wh[k].resize(size_t(H) * H);
        for (auto &v : wh[k]) v = f2bf(nd(rng) * 0.03f);
        for (int q = 0; q < ROUNDS; ++q) {
            xh[k][q].resize(size_t(T) * H);
            for (auto &v : xh[k][q]) v = f2bf(nd(rng));
            yh[k][q].resize(size_t(T) * 9 * H);
            for (auto &v : yh[k][q]) v = f2bf(nd(rng));
            wgt[k][q].resize(size_t(T) * 9);
            for (auto &v : wgt[k][q]) v = std::uniform_real_distribution<float>(0.05f, 0.5f)(rng);
        }
    }
    for (int k = 0; k < 2; ++k) {
        rk[k].dev = k;
        HIP_CHECK(hipSetDevice(1 - k));  // slots live on the READER's NUMA node: allocated while the peer is current
        HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&rk[k].host), size_t(slot_bytes) * NSLOT, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
        HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&rk[k].flags), NSLOT * 16 * 4, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
        std::memset(rk[k].flags, 0, NSLOT * 16 * 4);
        HIP_CHECK(hipSetDevice(k));
        auto up = [&](void *&p, const void *src, size_t n) {
            HIP_CHECK(hipMalloc(&p, n));
            if (src) HIP_CHECK(hipMemcpy(p, src, n, hipMemcpyHostToDevice));
            else HIP_CHECK(hipMemset(p, 0, n));
        };
        up(reinterpret_cast<void *&>(rk[k].seq), nullptr, 16);
        up(reinterpret_cast<void *&>(rk[k].ctr), nullptr, 16);
        up(reinterpret_cast<void *&>(rk[k].r), r0.data(), r0.size() * 2);
        up(reinterpret_cast<void *&>(rk[k].own), nullptr, size_t(T) * H * 2);
        up(reinterpret_cast<void *&>(rk[k].xn), nullptr, size_t(T) * W * 2);
        up(reinterpret_cast<void *&>(rk[k].w), wh[k].data(), wh[k].size() * 2);
        up(reinterpret_cast<void *&>(rk[k].x), nullptr, size_t(T) * H * 2);
        up(reinterpret_cast<void *&>(rk[k].y), nullptr, size_t(T) * 9 * H * 2);
        up(reinterpret_cast<void *&>(rk[k].gain), gain.data(), gain.size() * 2);
        up(reinterpret_cast<void *&>(rk[k].inj), inj.data(), inj.size() * 4);
        up(reinterpret_cast<void *&>(rk[k].wgt), nullptr, size_t(T) * 9 * 4);
        HIP_CHECK(hipStreamCreate(&rk[k].st));
    }
    std::vector<std::vector<uint16_t>> own_log[2], r_log[2];
    std::vector<std::thread> th;
    for (int k = 0; k < 2; ++k)
        th.emplace_back([&, k] {
            HIP_CHECK(hipSetDevice(k));
            ArRank &me = rk[k], &pe = rk[1 - k];
            Q4ArMirror mir;
            mir.hbase = me.host;  // allocated for the peer's reads (slot of THIS rank's partial)
            mir.slot_bytes = slot_bytes;
            mir.seq = me.seq;
            mir.nslot = NSLOT;
            for (int q = 0; q < ROUNDS; ++q) {
                if (q % 2 == 0) {
                    HIP_CHECK(hipMemcpy(me.x, xh[k][q].data(), size_t(T) * H * 2, hipMemcpyHostToDevice));
                    q4_gemm_bf16(me.w, H, H, me.x, H, T, me.own, H, true, me.st, nullptr, 0, nullptr, 0, &mir);
                } else {
                    HIP_CHECK(hipMemcpy(me.y, yh[k][q].data(), size_t(T) * 9 * H * 2, hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(me.wgt, wgt[k][q].data(), size_t(T) * 9 * 4, hipMemcpyHostToDevice));
                    if (T > 32 || q % 4 == 1) q4_moe_combine(me.y, me.wgt, 9, T, me.own, me.st, &mir);
                }
                const bool rawr = q % 2 == 1 && T <= 32 && q % 4 != 1;  // rounds 3, 7, ..: the combine runs inside the exchange kernel
                Q4MoeRaw raw{me.y, me.wgt, 9};
                q4_hc_write_ar(me.r, me.own, pe.host, slot_bytes, pe.flags, me.flags, me.seq, me.ctr + 0, NSLOT, k, me.inj, me.gain, T, me.xn, me.st,
                               rawr ? &raw : nullptr, rawr ? &mir : nullptr, me.ctr + 1);
                HIP_CHECK(hipStreamSynchronize(me.st));
                std::vector<uint16_t> o(size_t(T) * H), rr(size_t(T) * W);
                if (rawr) {  // the kernel does not write `own`: same fp32 fma chain on the CPU
                    for (int t = 0; t < T; ++t)
                        for (int d = 0; d < H; ++d) {
                            float acc = 0.f;
                            for (int kk = 0; kk < 9; ++kk) acc = std::fmaf(wgt[k][q][size_t(t) * 9 + kk], bf2f(yh[k][q][(size_t(t) * 9 + kk) * H + d]), acc);
                            o[size_t(t) * H + d] = f2bf(acc);
                        }
                } else
                    HIP_CHECK(hipMemcpy(o.data(), me.own, o.size() * 2, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(rr.data(), me.r, rr.size() * 2, hipMemcpyDeviceToHost));
                own_log[k].push_back(std::move(o));
                r_log[k].push_back(std::move(rr));
            }
        });
    for (auto &t : th) t.join();
    // reference: r_q = bf16(r_{q-1} + (own0 + own1) * inj), identical on both ranks
    std::vector<uint16_t> cur = r0;
    size_t badr = 0, badx = 0, same = 0;
    Err ex;
    for (int q = 0; q < ROUNDS; ++q) {
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < 4; ++s)
                for (int d = 0; d < H; ++d) {
                    const size_t i = size_t(t) * W + s * H + d;
                    const double y = double(bf2f(own_log[0][size_t(q)][size_t(t) * H + d])) + double(bf2f(own_log[1][size_t(q)][size_t(t) * H + d]));
                    const double exact = double(bf2f(cur[i])) + y * inj[size_t(t) * 4 + s];
                    ex.add(bf2f(r_log[0][size_t(q)][i]), exact);
                    badr += std::fabs(bf2f(r_log[0][size_t(q)][i]) - exact) > 0.0079 * std::fabs(exact) + 1e-30;
                }
        same += std::memcmp(r_log[0][size_t(q)].data(), r_log[1][size_t(q)].data(), r_log[0][size_t(q)].size() * 2) != 0;
        cur = r_log[0][size_t(q)];
    }
    // the GEMM / combine outputs themselves (first round of each kind)
    Err eo;
    for (int t = 0; t < std::min(T, 8); ++t)
        for (int d = 0; d < 64; ++d) {
            double a = 0;
            for (int k = 0; k < H; ++k) a += double(bf2f(wh[0][size_t(d) * H + k])) * double(bf2f(xh[0][0][size_t(t) * H + k]));
            eo.add(bf2f(own_log[0][0][size_t(t) * H + d]), rbf(a));
            double c = 0;
            for (int k = 0; k < 9; ++k) c += double(wgt[0][1][size_t(t) * 9 + k]) * bf2f(yh[0][1][(size_t(t) * 9 + k) * H + d]);
            eo.add(bf2f(own_log[0][1][size_t(t) * H + d]), rbf(c));
        }
    CHECK(badr == 0, "ar T %d: %zu residual elements off by more than 1 bf16 ulp", T, badr);
    CHECK(same == 0, "ar T %d: the two ranks' residuals differ in %zu rounds", T, same);
    CHECK(eo.rel_max() < 4.1e-3, "ar T %d: producer output err %.3g", T, eo.rel_max());
    std::printf("ar T %d: %d rounds on 2 GPUs (GEMM / combine producers mirroring into the host slot + fused exchange): residual err %.2e, ranks identical, producer err %.2e\n", T,
                ROUNDS, ex.rel_max(), eo.rel_max());
    HIP_CHECK(hipSetDevice(0));
}

// ------------------------------------------------------------------------- fp8-weight decode GEMM (bf16 activations quantised in registers)
static void test_gemm8(int m, int n, int rows, bool bf, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> w;
    std::vector<float> ws;
    gen_matrix(w, ws, size_t(m), size_t(n), 0.03f, 4242u + uint32_t(m));
    const int ldx = n + 8;
    std::vector<uint16_t> x(size_t(rows) * ldx);
    for (auto &v : x) v = f2bf(nd(rng) * (1.f + float(rng() % 5)));
    DeviceBuffer<uint8_t> dw;
    DeviceBuffer<float> dws;
    DeviceBuffer<uint16_t> dx;
    dw.upload(w);
    dws.upload(ws);
    dx.upload(x);
    const int ldy = m + 16;
    DeviceBuffer<float> yf{size_t(rows) * ldy};
    DeviceBuffer<uint16_t> yb{size_t(rows) * ldy};
    q4_gemm_fp8(dw.data(), dws.data(), m, n, dx.data(), ldx, rows, bf ? static_cast<void *>(yb.data()) : static_cast<void *>(yf.data()), ldy, bf, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    {   // pre-quantised activations (q_act_quant): bit-identical to the fused-quant kernel
        DeviceBuffer<uint8_t> x8{size_t(rows) * n};
        DeviceBuffer<float> xs{size_t(rows) * (n / 128)};
        DeviceBuffer<float> yf2{size_t(rows) * ldy};
        DeviceBuffer<uint16_t> yb2{size_t(rows) * ldy};
        q_act_quant(dx.data(), ldx, rows, n, x8.data(), xs.data(), nullptr);
        q4_gemm_fp8q(dw.data(), dws.data(), m, n, x8.data(), xs.data(), n, rows, bf ? static_cast<void *>(yb2.data()) : static_cast<void *>(yf2.data()), ldy, bf, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        bool same = true;
        if (bf) {
            auto u = yb.download(), v = yb2.download();
            for (int r = 0; r < rows; ++r) same = same && std::memcmp(&u[size_t(r) * ldy], &v[size_t(r) * ldy], size_t(m) * 2) == 0;
        } else {
            auto u = yf.download(), v = yf2.download();
            for (int r = 0; r < rows; ++r) same = same && std::memcmp(&u[size_t(r) * ldy], &v[size_t(r) * ldy], size_t(m) * 4) == 0;
        }
        CHECK(same, "gemm8 m %d n %d rows %d: pre-quantised variant differs from the fused-quant kernel", m, n, rows);
    }
    std::vector<float> a;
    std::vector<uint16_t> b;
    if (bf) b = yb.download();
    else a = yf.download();
    std::vector<Err> er(size_t(rows) + 0), eq(size_t(rows) + 0);
    parfor(rows, [&](long r) {
        std::vector<uint8_t> q(size_t(n) + 0);
        std::vector<float> sc(size_t(n / 128) + 0);
        for (int ch = 0; ch < n / 128; ++ch) {
            float am = 0;
            for (int k = 0; k < 128; ++k) am = std::max(am, std::fabs(bf2f(x[size_t(r) * ldx + ch * 128 + k])));
            sc[size_t(ch)] = am > 0 ? am / 448.f : 1.f;
            for (int k = 0; k < 128; ++k) q[size_t(ch * 128 + k)] = e4m3_enc(std::min(448.f, std::max(-448.f, bf2f(x[size_t(r) * ldx + ch * 128 + k]) / sc[size_t(ch)])));
        }
        for (int j = 0; j < m; ++j) {
            double acc = 0, ex = 0;
            for (int ch = 0; ch < n / 128; ++ch) {
                double sd = 0, se = 0;
                for (int k = 0; k < 128; ++k) {
                    const double wv = g_e4[w[size_t(j) * n + ch * 128 + k]];
                    sd += double(g_e4[q[size_t(ch * 128 + k)]]) * wv;
                    se += double(bf2f(x[size_t(r) * ldx + ch * 128 + k])) * wv;
                }
                const double sw = ws[size_t(j / 128) * (n / 128) + ch];
                acc += sd * sw * sc[size_t(ch)];
                ex += se * sw;
            }
            const double got = bf ? bf2f(b[size_t(r) * ldy + j]) : a[size_t(r) * ldy + j];
            er[size_t(r)].add(got, bf ? rbf(acc) : acc);
            eq[size_t(r)].add(acc, ex);  // semantic error of the activation quantisation itself
        }
    });
    Err e, q;
    for (size_t i = 0; i < er.size(); ++i) {
        e.maxabs = std::max(e.maxabs, er[i].maxabs), e.maxref = std::max(e.maxref, er[i].maxref);
        q.num += eq[i].num, q.den += eq[i].den;
    }
    CHECK(e.rel_max() < (bf ? 4.1e-3 : 2e-4), "gemm8 m %d n %d rows %d %s: err %.3g", m, n, rows, bf ? "bf16" : "f32", e.rel_max());
    std::printf("gemm8 m %d n %d rows %d out %s: max err / max|ref| %.2e (act-quant semantic rms %.3f)\n", m, n, rows, bf ? "bf16" : "f32", e.rel_max(), q.rel_rms());
}

// repeat determinism: the same input through q4_moe_forward many times must give the same bits (plan order is atomic-arbitrary, rows must not care)
static void test_moe_repeat(const DevExperts &dre, const DevExperts &dse, int E, int Il, int T, int path, int reps, std::mt19937 &rng) {
    const int m = 272;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x(size_t(T) * 2048), rw(size_t(m) * 2048, 0);
    for (auto &v : x) v = f2bf(nd(rng) * 1.5f);
    for (size_t i = 0; i < size_t(E + 1) * 2048; ++i) rw[i] = f2bf(nd(rng) * 0.05f);
    DeviceBuffer<uint16_t> dx, drw, o{size_t(T) * 2048};
    dx.upload(x);
    drw.upload(rw);
    Q4MoeWeights mw;
    mw.router = drw.data();
    mw.router_rows = m;
    mw.E_global = E;
    mw.routed = dre.view(E, Il);
    mw.shared = dse.view(1, Il);
    DeviceBuffer<char> ws{q4_moe_workspace_bytes(T, E, Il, true)};
    std::vector<uint16_t> ref;
    int diff = 0;
    for (int r = 0; r < reps; ++r) {
        q4_moe_forward(mw, dx.data(), T, ws.data(), o.data(), path, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto h = o.download();
        if (r == 0) ref = h;
        else if (std::memcmp(ref.data(), h.data(), h.size() * 2) != 0) ++diff;
    }
    CHECK(diff == 0, "moe repeat T %d path %d: %d of %d repeats differ from the first", T, path, diff, reps - 1);
    std::printf("moe repeat T %d path %d: %d repeats, %d differ\n", T, path, reps - 1, diff);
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
    if (want("gemm")) {
        for (int rows : {1, 3, 16, 17, 40, 64}) {
            test_gemm(640, 0, 2048, rows, false, rng);
            test_gemm(2048, 0, 2048, rows, true, rng);
            test_gemm(6144, 64, 2048, rows, false, rng);
        }
        test_gemm(4608, 0, 2048, 8, true, rng);
        test_gemm(2048, 0, 4096, 5, false, rng);
        test_gemm(8192, 0, 2048, 33, false, rng);
    }
    if (want("ar")) {
        test_ar(1, rng);
        test_ar(5, rng);
        test_ar(64, rng);
    }
    if (want("gemm8")) {
        for (int rows : {1, 3, 16, 17, 40, 64}) {
            test_gemm8(640, 2048, rows, false, rng);
            test_gemm8(2048, 2048, rows, true, rng);
            test_gemm8(4608, 2048, rows, false, rng);
        }
        test_gemm8(2048, 4096, 5, false, rng);
    }
    if (want("repeat")) {
        const HostExperts re = gen_experts(256, 256, 11), se = gen_experts(1, 256, 5000);
        DevExperts dre, dse;
        upload(dre, re);
        upload(dse, se);
        for (int T : {1, 16, 64, 179, 700}) test_moe_repeat(dre, dse, 256, 256, T, 0, 200, rng);
        test_moe_repeat(dre, dse, 256, 256, 179, 2, 200, rng);
        test_moe_repeat(dre, dse, 256, 256, 1500, 0, 100, rng);
    }
    if (want("hc")) {
        test_hc(1, false, rng);
        test_hc(5, false, rng);
        test_hc(33, false, rng);
        test_hc(64, true, rng);
        test_hc(300, false, rng);
    }
    if (want("router")) {
        test_router_plan(1, 256, rng);
        test_router_plan(7, 256, rng);
        test_router_plan(200, 256, rng);
        test_router_plan(64, 128, rng);
        test_plan(1, 9, 257, 16, 0, 0, rng);
        test_plan(64, 9, 257, 64, 0, 0, rng);
        test_plan(64, 9, 257, 64, 0.6, 0, rng);
        test_plan(200, 9, 257, 64, 0.2, 0, rng);
        test_plan(2048, 9, 257, 128, 0, 0, rng);
        test_plan(2048, 9, 257, 128, 0.5, 0, rng);
        test_plan(5000, 9, 257, 16, 0.3, 0, rng);
        test_plan(100, 8, 128, 32, 0, 0.5, rng);
        test_plan(3000, 8, 129, 128, 0, 0.5, rng);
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
        for (int T : {1, 24, 200}) test_moe_ep(T, re, se, dre, dse, 256, 256, rng);
        test_moe_ep(2048, re, se, dre, dse, 256, 256, rng);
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

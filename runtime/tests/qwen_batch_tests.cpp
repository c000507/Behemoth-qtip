// GPU tests for src/qwen_batch.hip: activation fp8 quantisation and the W8A8 WMMA GEMMs against a
// double-precision CPU reference built from the same quantised operands; batch invariance of the
// decode GEMM (a row's bits do not depend on the other rows / the row count).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <cstdint>
#include <vector>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen_batch.hpp"
#include "behemoth/qwen_kernels.hpp"
#include "behemoth/qwen_spec.hpp"

using namespace behemoth;

static float e4m3(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    float v = e == 0 ? std::ldexp(float(m) / 8.f, -6) : std::ldexp(1.f + float(m) / 8.f, e - 7);
    return s ? -v : v;
}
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

static int fails = 0;
#define CHECK(c, ...)                                                                                              \
    do {                                                                                                           \
        if (!(c)) {                                                                                                \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                       \
            std::printf(__VA_ARGS__);                                                                              \
            std::printf("\n");                                                                                     \
            ++fails;                                                                                               \
        }                                                                                                          \
    } while (0)

static void test_gemm(int m, int n, int rows, std::mt19937 &rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.5f, 2.f);
    std::vector<uint8_t> w(size_t(m) * n);
    for (auto &b : w) {
        b = uint8_t(byte(rng));
        if ((b & 0x7f) == 0x7f) b = 0x7e;
    }
    std::vector<float> ws(size_t(m / 128) * (n / 128));
    for (auto &s : ws) s = ud(rng) * 1e-3f;
    const int prow = std::max(rows, 64);
    std::vector<uint16_t> x(size_t(prow) * n);
    for (size_t i = 0; i < x.size(); ++i) x[i] = f2bf(nd(rng) * (1 + (i % 7)));
    DeviceBuffer<uint8_t> dw, dq;
    DeviceBuffer<float> dws, dxs, dy, dy2, dp;
    DeviceBuffer<uint16_t> dx;
    dw.upload(w);
    dws.upload(ws);
    dx.upload(x);
    dq.resize(size_t(prow) * n);
    dxs.resize(size_t(prow) * (n / 128));
    dy.resize(size_t(rows) * m);
    dy2.resize(size_t(rows) * m);
    dp.resize(std::max<size_t>(1, q_w8a8_small_scratch(m, n, 64)));
    q_act_quant(dx.data(), n, prow, n, dq.data(), dxs.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto q = dq.download();
    auto xs = dxs.download();
    // quantisation error bound (e4m3: 3 mantissa bits)
    double qerr = 0;
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < n; ++k) {
            const float xv = bf2f(x[size_t(r) * n + k]), s = xs[size_t(r) * (n / 128) + k / 128];
            const float dv = e4m3(q[size_t(r) * n + k]) * s;
            qerr = std::max(qerr, double(std::fabs(dv - xv)) / (std::fabs(xv) / 16 + s / 64));
        }
    CHECK(qerr <= 1.0, "act quant error ratio %.3f", qerr);
    if (rows <= 64) q_w8a8_small(dw.data(), dws.data(), m, n, dq.data(), dxs.data(), rows, dy.data(), m, dp.data(), nullptr);
    else q_w8a8_big(dw.data(), dws.data(), m, n, dq.data(), dxs.data(), rows, dy.data(), m, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto y = dy.download();
    double maxrel = 0;
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < m; ++j) {
            double ref = 0, mag = 0;
            for (int k = 0; k < n; ++k) {
                const double a = double(e4m3(q[size_t(r) * n + k])) * xs[size_t(r) * (n / 128) + k / 128];
                const double b = double(e4m3(w[size_t(j) * n + k])) * ws[size_t(j / 128) * (n / 128) + k / 128];
                ref += a * b;
                mag += std::fabs(a * b);
            }
            maxrel = std::max(maxrel, std::fabs(ref - y[size_t(r) * m + j]) / (mag + 1e-30));
        }
    CHECK(maxrel < 1e-5, "gemm m %d n %d rows %d: max err / sum|ab| %.3g", m, n, rows, maxrel);
    if (rows > 64) {  // bf16 epilogue: bf16(acc) of the fp32 result, bit for bit
        DeviceBuffer<uint16_t> dyb;
        dyb.resize(size_t(rows) * m);
        q_w8a8_big_bf16(dw.data(), dws.data(), m, n, dq.data(), dxs.data(), rows, dyb.data(), m, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto yb = dyb.download();
        size_t bad = 0;
        for (size_t i = 0; i < yb.size(); ++i) bad += yb[i] != f2bf(y[i]);
        CHECK(bad == 0, "bf16-epilogue gemm m %d n %d rows %d: %zu elements differ from bf16(fp32)", m, n, rows, bad);
    }
    if (rows > 64 && m % 256 == 0) {  // fused gate|up epilogue == GEMM + q_gateup, bit for bit
        const int F = m / 2;
        DeviceBuffer<uint16_t> g1, g2;
        DeviceBuffer<float> ones;
        g1.resize(size_t(rows) * F);
        g2.resize(size_t(rows) * F);
        std::vector<float> o1(size_t(m), 1.f);
        ones.upload(o1);
        q_gateup(dy.data(), dy.data() + F, ones.data(), ones.data(), g1.data(), rows, F, m, nullptr);
        q_w8a8_gateup(dw.data(), dws.data(), m, n, dq.data(), dxs.data(), rows, g2.data(), F, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto h1 = g1.download(), h2 = g2.download();
        CHECK(std::memcmp(h1.data(), h2.data(), h1.size() * 2) == 0, "fused gate|up gemm m %d n %d rows %d differs from gemm + q_gateup", m, n, rows);
    }
    std::printf("gemm m %d n %d rows %d: err %.3g, quant err ratio %.3f\n", m, n, rows, maxrel, qerr);
    if (rows > 1 && rows <= 64) {  // batch invariance: rows 0..r1 alone give the same bits
        const int r1 = std::max(1, rows / 3);
        q_w8a8_small(dw.data(), dws.data(), m, n, dq.data(), dxs.data(), r1, dy2.data(), m, dp.data(), nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto y2 = dy2.download();
        CHECK(std::memcmp(y2.data(), y.data(), size_t(r1) * m * 4) == 0, "batch invariance rows %d vs %d", r1, rows);
    }
}


// round-to-nearest-even to OCP e4m3 (no saturation needed here)
static double round_e4m3(double v) {
    if (v == 0) return 0;
    const double a = std::fabs(v);
    int e;
    std::frexp(a, &e);  // a = f * 2^e, f in [0.5, 1)
    const int ex = std::max(e - 1, -6);
    const double step = std::ldexp(1.0, ex - 3);
    return std::copysign(std::nearbyint(a / step) * step, v);
}
// NVFP4 W4A8 GEMM vs a double CPU reference from the same quantised operands. rows <= 64: small kernel (exact product);
// rows > 64: exact kernel (exact) + v2 kernel (e4m3-prescaled weights: reference with round_e4m3(c * s / 8) * 8) incl. its
// bf16 / gate|up epilogues.
static void test_w4a8(int m, int n, int rows, std::mt19937 &rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> pk(size_t(m) * n / 2), sc(size_t(m) * n / 16);
    for (auto &b : pk) b = uint8_t(byte(rng));
    for (auto &b : sc) b = uint8_t(0x20 + byte(rng) % 0x30);  // positive e4m3 scales
    std::vector<float> gs(size_t(m / 128));
    for (auto &g : gs) g = 1e-3f * (1 + byte(rng) % 5);
    const int prow = std::max(rows, 64);
    std::vector<uint16_t> x(size_t(prow) * n);
    for (size_t i = 0; i < x.size(); ++i) x[i] = f2bf(nd(rng) * (1 + (i % 7)));
    DeviceBuffer<uint8_t> dpk, dw4, dsc, dq;
    DeviceBuffer<float> dgs, dxs, dy, dp, dye;
    DeviceBuffer<uint16_t> dx;
    dpk.upload(pk);
    dsc.upload(sc);
    dgs.upload(gs);
    dx.upload(x);
    dq.resize(size_t(prow) * n);
    dxs.resize(size_t(prow) * (n / 128));
    dy.resize(size_t(rows) * m);
    dye.resize(size_t(rows) * m);
    dp.resize(std::max<size_t>(1, std::max(q_w8a8_small_scratch(m, n, 64), q_w4a8_small_scratch(m, n, 64))));
    dw4.resize(size_t(m) * n / 16 * 9);
    q_w4_repack(dpk.data(), dsc.data(), dw4.data(), m, n, nullptr);
    q_act_quant(dx.data(), n, prow, n, dq.data(), dxs.data(), nullptr);
    if (rows <= 64) {
        q_w4a8_small_exact(dw4.data(), dgs.data(), m, n, dq.data(), dxs.data(), rows, dy.data(), m, dp.data(), nullptr);
        q_w4a8_small(dw4.data(), dgs.data(), m, n, dq.data(), dxs.data(), rows, dye.data(), m, dp.data(), nullptr);
    } else {
        q_w4a8_big_exact(dw4.data(), dgs.data(), m, n, dq.data(), dxs.data(), rows, dy.data(), m, nullptr);
        q_w4a8_big(dw4.data(), dgs.data(), m, n, dq.data(), dxs.data(), rows, dye.data(), m, nullptr);
    }
    HIP_CHECK(hipDeviceSynchronize());
    auto q = dq.download();
    auto xs = dxs.download();
    auto y = dy.download();
    auto y2 = dye.download();
    static const float lv[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    double maxrel = 0, maxrel2 = 0, maxdiff = 0;
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < m; ++j) {
            double ref = 0, ref2 = 0, mag = 0;
            for (int k = 0; k < n; ++k) {
                const double a = double(e4m3(q[size_t(r) * n + k])) * xs[size_t(r) * (n / 128) + k / 128];
                const uint8_t byt = pk[size_t(j) * n / 2 + k / 2];
                const int code = (k & 1) ? byt >> 4 : byt & 15;
                const double sg = code & 8 ? -1 : 1, s = e4m3(sc[size_t(j) * (n / 16) + k / 16]), g = gs[size_t(j / 128)];
                const double b = sg * lv[code & 7] * s * g;
                ref += a * b;
                mag += std::fabs(a * b);
                ref2 += a * (round_e4m3(sg * lv[code & 7] * s / 8.0) * 8.0 * g);
            }
            maxrel = std::max(maxrel, std::fabs(ref - y[size_t(r) * m + j]) / (mag + 1e-30));
            maxrel2 = std::max(maxrel2, std::fabs(ref2 - y2[size_t(r) * m + j]) / (mag + 1e-30));
            maxdiff = std::max(maxdiff, std::fabs(ref - y2[size_t(r) * m + j]) / (mag + 1e-30));
        }
    CHECK(maxrel < 1e-5, "w4a8 m %d n %d rows %d: max err / sum|ab| %.3g", m, n, rows, maxrel);
    std::printf("w4a8 m %d n %d rows %d: err %.3g\n", m, n, rows, maxrel);
    CHECK(maxrel2 < 1e-5, "w4a8 v2 m %d n %d rows %d: max err vs rounded-weight reference / sum|ab| %.3g", m, n, rows, maxrel2);
    std::printf("w4a8 v2 m %d n %d rows %d: err vs rounded-weight ref %.3g (vs exact product %.3g)\n", m, n, rows, maxrel2, maxdiff);
    if (rows > 1 && rows <= 64) {  // batch invariance: rows 0..r1 alone give the same bits (both kernels)
        const int r1 = std::max(1, rows / 3);
        DeviceBuffer<float> d1, d2;
        d1.resize(size_t(r1) * m);
        d2.resize(size_t(r1) * m);
        q_w4a8_small_exact(dw4.data(), dgs.data(), m, n, dq.data(), dxs.data(), r1, d1.data(), m, dp.data(), nullptr);
        q_w4a8_small(dw4.data(), dgs.data(), m, n, dq.data(), dxs.data(), r1, d2.data(), m, dp.data(), nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto a1 = d1.download(), a2 = d2.download();
        CHECK(std::memcmp(a1.data(), y.data(), size_t(r1) * m * 4) == 0, "w4a8 exact small batch invariance rows %d vs %d", r1, rows);
        CHECK(std::memcmp(a2.data(), y2.data(), size_t(r1) * m * 4) == 0, "w4a8 v2 small batch invariance rows %d vs %d", r1, rows);
    }
    if (rows > 64) {
        DeviceBuffer<uint16_t> dyb;
        dyb.resize(size_t(rows) * m);
        q_w4a8_big_bf16(dw4.data(), dgs.data(), m, n, dq.data(), dxs.data(), rows, dyb.data(), m, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto yb = dyb.download();
        size_t bad = 0;
        for (size_t i = 0; i < yb.size(); ++i) bad += yb[i] != f2bf(y2[i]);
        CHECK(bad == 0, "w4a8 bf16 epilogue m %d n %d rows %d: %zu elements differ from bf16(fp32)", m, n, rows, bad);
        if (m % 256 == 0) {
            const int F = m / 2;
            DeviceBuffer<uint16_t> g1, g2;
            DeviceBuffer<float> ones;
            g1.resize(size_t(rows) * F);
            g2.resize(size_t(rows) * F);
            std::vector<float> o1(size_t(m), 1.f);
            ones.upload(o1);
            q_gateup(dye.data(), dye.data() + F, ones.data(), ones.data(), g1.data(), rows, F, m, nullptr);
            q_w4a8_gateup(dw4.data(), dgs.data(), m, n, dq.data(), dxs.data(), rows, g2.data(), F, nullptr);
            HIP_CHECK(hipDeviceSynchronize());
            auto h1 = g1.download(), h2 = g2.download();
            CHECK(std::memcmp(h1.data(), h2.data(), h1.size() * 2) == 0, "w4a8 fused gate|up m %d n %d rows %d differs from gemm + q_gateup", m, n, rows);
        }
    }
}

// flash prefill attention vs the scalar split-K kernel (same paged bf16 cache)
static void test_flash(int rows, int pos0, std::mt19937 &rng) {
    const int nq = 12, nkv = 2, hd = 256, len = pos0 + rows;
    const int pages = (len + 63) / 64 + 1;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> q(size_t(rows) * nq * 2 * hd), g(size_t(rows) * nq * hd), kc(size_t(pages) * 64 * nkv * hd),
        vc(kc.size());
    for (auto &x : q) x = f2bf(nd(rng));
    for (auto &x : g) x = f2bf(nd(rng));
    for (auto &x : kc) x = f2bf(nd(rng));
    for (auto &x : vc) x = f2bf(nd(rng));
    std::vector<int> pt;
    for (int i = 0; i < pages; ++i) pt.push_back((i * 7 + 3) % pages);  // shuffled pages
    DeviceBuffer<uint16_t> dq, dg, dk, dv, o1(size_t(rows) * nq * hd), o2(size_t(rows) * nq * hd);
    DeviceBuffer<int> dpt;
    DeviceBuffer<float> scr(q_attn_split_scratch(rows, nq, nkv, hd, len) + 16);
    dq.upload(q);
    dg.upload(g);
    dk.upload(kc);
    dv.upload(vc);
    dpt.upload(pt);
    const float sc = 1.0f / 16.0f;
    q_attn_split(dq.data(), dk.data(), dv.data(), dg.data(), o1.data(), rows, pos0, nq, nkv, hd, sc, scr.data(), scr.size(),
                 nullptr, dpt.data());
    q_flash_prefill(dq.data(), dk.data(), dv.data(), dg.data(), o2.data(), rows, pos0, nq, nkv, hd, sc, dpt.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto a = o1.download(), b = o2.download();
    double md = 0, mm = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, double(std::fabs(bf2f(a[i]) - bf2f(b[i]))));
        mm = std::max(mm, double(std::fabs(bf2f(a[i]))));
    }
    CHECK(md < 0.02 * mm + 1e-3, "flash rows %d pos0 %d: max diff %.4g (max |o| %.3g)", rows, pos0, md, mm);
    std::printf("flash rows %d pos0 %d: max diff %.4g (max |o| %.3g)\n", rows, pos0, md, mm);
}

// ---- fp8 KV cache (QKvCache with scales): random e4m3 caches with power-of-two scales, so the
// dequantised values are exact in bf16 and every fp8 read path can be compared with its bf16 twin.
struct KvPair {
    std::vector<uint8_t> k8, v8;
    std::vector<float> ks, vs;
    std::vector<uint16_t> kb, vb;  // bf16 of e4m3 * scale (exact)
};
static KvPair make_kv(size_t rows, int nkv, int hd, std::mt19937 &rng) {
    std::uniform_int_distribution<int> sign(0, 1), ex(4, 8), man(0, 7), sc(-3, 2);
    KvPair p;
    const size_t n = rows * nkv * hd;
    p.k8.resize(n);
    p.v8.resize(n);
    p.kb.resize(n);
    p.vb.resize(n);
    p.ks.resize(rows * nkv);
    p.vs.resize(rows * nkv);
    for (size_t i = 0; i < rows * nkv; ++i) {
        p.ks[i] = std::ldexp(1.f, sc(rng));
        p.vs[i] = std::ldexp(1.f, sc(rng));
    }
    for (size_t i = 0; i < n; ++i) {
        p.k8[i] = uint8_t(sign(rng) << 7 | ex(rng) << 3 | man(rng));
        p.v8[i] = uint8_t(sign(rng) << 7 | ex(rng) << 3 | man(rng));
        p.kb[i] = f2bf(e4m3(p.k8[i]) * p.ks[i / hd]);
        p.vb[i] = f2bf(e4m3(p.v8[i]) * p.vs[i / hd]);
    }
    return p;
}
static double max_abs_diff(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, double *mag = nullptr) {
    double md = 0, mm = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, double(std::fabs(bf2f(a[i]) - bf2f(b[i]))));
        mm = std::max(mm, double(std::fabs(bf2f(a[i]))));
    }
    if (mag) *mag = mm;
    return md;
}
// prefill read paths: flash + split-K on e4m3 K (and V) vs the same kernels on the exact bf16 twin
static void test_flash_fp8(int rows, int pos0, bool v8, std::mt19937 &rng) {
    const int nq = 12, nkv = 2, hd = 256, len = pos0 + rows;
    const int pages = (len + 63) / 64 + 1;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> q(size_t(rows) * nq * 2 * hd), g(size_t(rows) * nq * hd);
    for (auto &x : q) x = f2bf(nd(rng) * 0.25f);
    for (auto &x : g) x = f2bf(nd(rng));
    KvPair kv = make_kv(size_t(pages) * 64, nkv, hd, rng);
    std::vector<int> pt;
    for (int i = 0; i < pages; ++i) pt.push_back((i * 5 + 1) % pages);
    DeviceBuffer<uint16_t> dq, dg, dkb, dvb, o[4];
    DeviceBuffer<uint8_t> dk8, dv8;
    DeviceBuffer<float> dks, dvs;
    DeviceBuffer<int> dpt;
    for (auto &x : o) x.resize(size_t(rows) * nq * hd);
    DeviceBuffer<float> scr(q_attn_split_scratch(rows, nq, nkv, hd, len) + 16);
    dq.upload(q);
    dg.upload(g);
    dkb.upload(kv.kb);
    dvb.upload(kv.vb);
    dk8.upload(kv.k8);
    dv8.upload(kv.v8);
    dks.upload(kv.ks);
    dvs.upload(kv.vs);
    dpt.upload(pt);
    QKvCache cb, c8;
    cb.k = dkb.data();
    cb.v = dvb.data();
    c8.k = dk8.data();
    c8.ks = dks.data();
    c8.v = v8 ? static_cast<void *>(dv8.data()) : static_cast<void *>(dvb.data());
    c8.vs = v8 ? dvs.data() : nullptr;
    const float sc = 1.0f / 16.0f;
    q_flash_prefill(dq.data(), cb, dg.data(), o[0].data(), rows, pos0, nq, nkv, hd, sc, dpt.data(), nullptr);
    q_flash_prefill(dq.data(), c8, dg.data(), o[1].data(), rows, pos0, nq, nkv, hd, sc, dpt.data(), nullptr);
    q_attn_split(dq.data(), cb, dg.data(), o[2].data(), rows, pos0, nq, nkv, hd, sc, scr.data(), scr.size(), nullptr, dpt.data());
    q_attn_split(dq.data(), c8, dg.data(), o[3].data(), rows, pos0, nq, nkv, hd, sc, scr.data(), scr.size(), nullptr, dpt.data());
    HIP_CHECK(hipDeviceSynchronize());
    const auto a = o[0].download(), b = o[1].download(), c = o[2].download(), d = o[3].download();
    CHECK(std::memcmp(a.data(), b.data(), a.size() * 2) == 0, "flash fp8 (v8 %d) rows %d pos0 %d: not bit-identical to bf16 twin",
          int(v8), rows, pos0);
    double mm = 0;
    const double d1 = max_abs_diff(c, d, &mm), d2 = max_abs_diff(a, d);
    CHECK(d1 < 4e-3 * mm + 1e-4, "split fp8 (v8 %d) vs bf16 twin: %.4g (max |o| %.3g)", int(v8), d1, mm);
    CHECK(d2 < 0.02 * mm + 1e-3, "flash fp8 vs split fp8 (v8 %d): %.4g (max |o| %.3g)", int(v8), d2, mm);
    std::printf("kv fp8 (v8 %d) rows %d pos0 %d: split vs twin %.3g, flash vs split %.3g (max |o| %.3g)\n", int(v8), rows,
                pos0, d1, d2, mm);
}
// decode read path: attn_b on e4m3 caches vs attn_b on the bf16 twin and vs split-K (1 row per
// sequence); B rows of different slots / lengths; batch invariance (B = 1 row 0 == B row 0, bits)
static void test_attn_b_fp8(int B, bool v8, std::mt19937 &rng) {
    const int nq = 12, nkv = 2, hd = 256, maxctx = 4096, maxpages = maxctx / 64;
    const int slots = B, pages = slots * maxpages;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> lenu(1, maxctx - 1);
    KvPair kv = make_kv(size_t(pages) * 64, nkv, hd, rng);
    std::vector<int> ptab(size_t(slots) * maxpages);
    for (int i = 0; i < slots * maxpages; ++i) ptab[size_t(i)] = (i * 37 + 11) % pages;  // permutation (gcd 1)
    std::vector<int> meta(size_t(3) * B);
    for (int b = 0; b < B; ++b) {
        meta[size_t(b)] = 0;
        meta[size_t(B + b)] = (b * 3 + 1) % slots;
        meta[size_t(2 * B + b)] = b == 0 ? 600 : lenu(rng);  // position (length - 1)
    }
    std::vector<uint16_t> q(size_t(B) * nq * hd), g(size_t(B) * nq * hd);
    for (auto &x : q) x = f2bf(nd(rng) * 0.25f);
    for (auto &x : g) x = f2bf(nd(rng));
    DeviceBuffer<uint16_t> dq, dg, dkb, dvb, o0, o1, o2;
    DeviceBuffer<uint8_t> dk8, dv8;
    DeviceBuffer<float> dks, dvs, scr(q_attn_b_scratch(B, nq, maxctx));
    DeviceBuffer<int> dptab, dmeta, dmeta1;
    dq.upload(q);
    dg.upload(g);
    dkb.upload(kv.kb);
    dvb.upload(kv.vb);
    dk8.upload(kv.k8);
    dv8.upload(kv.v8);
    dks.upload(kv.ks);
    dvs.upload(kv.vs);
    dptab.upload(ptab);
    dmeta.upload(meta);
    std::vector<int> meta1 = {meta[0], meta[size_t(B)], meta[size_t(2 * B)]};
    dmeta1.upload(meta1);
    o0.resize(q.size());
    o1.resize(q.size());
    o2.resize(size_t(nq) * hd);
    QKvCache cb, c8;
    cb.k = dkb.data();
    cb.v = dvb.data();
    c8.k = dk8.data();
    c8.ks = dks.data();
    c8.v = v8 ? static_cast<void *>(dv8.data()) : static_cast<void *>(dvb.data());
    c8.vs = v8 ? dvs.data() : nullptr;
    const float sc = 1.0f / 16.0f;
    q_attn_b(dq.data(), cb, dg.data(), o0.data(), dmeta.data(), B, B, dptab.data(), maxpages, nq, nkv, maxctx, sc, scr.data(), nullptr);
    q_attn_b(dq.data(), c8, dg.data(), o1.data(), dmeta.data(), B, B, dptab.data(), maxpages, nq, nkv, maxctx, sc, scr.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    q_attn_b(dq.data(), c8, dg.data(), o2.data(), dmeta1.data(), 1, 1, dptab.data(), maxpages, nq, nkv, maxctx, sc, scr.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    const auto a = o0.download(), b = o1.download(), b1 = o2.download();
    double mm = 0;
    const double d1 = max_abs_diff(a, b, &mm);
    // e4m3 K + V: grouped WMMA kernel (P in bf16) vs the fp32 kernel on the twin: <= ~1 bf16 ulp of the output
    CHECK(d1 < 8e-3 * mm + 1e-4, "attn_b fp8 (v8 %d) B %d vs bf16 twin: %.4g (max |o| %.3g)", int(v8), B, d1, mm);
    CHECK(std::memcmp(b.data(), b1.data(), b1.size() * 2) == 0, "attn_b fp8 batch invariance B %d", B);
    // row b vs split-K on the same fp8 cache (one row at position pos, the slot's page table)
    double d2 = 0;
    for (int r = 0; r < B; ++r) {
        const int slot = meta[size_t(B + r)], pos = meta[size_t(2 * B + r)];
        DeviceBuffer<uint16_t> q2, g2, os(size_t(nq) * hd);
        std::vector<uint16_t> qq(size_t(nq) * 2 * hd), gg(g.begin() + size_t(r) * nq * hd, g.begin() + size_t(r + 1) * nq * hd);
        for (int h = 0; h < nq; ++h)
            for (int d = 0; d < hd; ++d) qq[size_t(h) * 2 * hd + d] = q[(size_t(r) * nq + h) * hd + d];
        q2.upload(qq);
        g2.upload(gg);
        DeviceBuffer<float> s2(q_attn_split_scratch(1, nq, nkv, hd, pos + 1) + 16);
        q_attn_split(q2.data(), c8, g2.data(), os.data(), 1, pos, nq, nkv, hd, sc, s2.data(), s2.size(), nullptr,
                     dptab.data() + size_t(slot) * maxpages);
        HIP_CHECK(hipDeviceSynchronize());
        const auto o = os.download();
        for (int i = 0; i < nq * hd; ++i)
            d2 = std::max(d2, double(std::fabs(bf2f(o[size_t(i)]) - bf2f(b[size_t(r) * nq * hd + i]))));
    }
    CHECK(d2 < 8e-3 * mm + 1e-4, "attn_b fp8 vs split fp8 (v8 %d): %.4g", int(v8), d2);
    std::printf("attn_b fp8 (v8 %d) B %d: vs twin %.3g, vs split %.3g (max |o| %.3g)\n", int(v8), B, d1, d2, mm);
}
// grouped decode attention (q_attn_bt, e4m3 K + V): nseq sequences x T consecutive positions (verify
// rows). Grouped == ungrouped (T = 1 on the same rows) == one-row launches, bit for bit; vs the per-row
// fp32 kernel (q_attn_b_v1) within bf16-P tolerance.
static void test_attn_bt(int nseq, int T, std::mt19937 &rng) {
    const int nq = 12, nkv = 2, hd = 256, maxctx = 4096, maxpages = maxctx / 64;
    const int slots = nseq, pages = slots * maxpages, B = nseq * T;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> posu(0, maxctx - T - 1);
    KvPair kv = make_kv(size_t(pages) * 64, nkv, hd, rng);
    std::vector<int> ptab(size_t(slots) * maxpages);
    for (int i = 0; i < slots * maxpages; ++i) ptab[size_t(i)] = (i * 37 + 11) % pages;
    std::vector<int> meta(size_t(3) * B);
    const int fixed[] = {0, 510, 63, 1022, 4000};  // first position: split / page / step edges
    for (int s = 0; s < nseq; ++s) {
        const int p0 = s < 5 ? std::min(fixed[s], maxctx - T - 1) : posu(rng);
        for (int j = 0; j < T; ++j) {
            const int b = s * T + j;
            meta[size_t(B + b)] = (s * 3 + 1) % slots;
            meta[size_t(2 * B + b)] = p0 + j;
        }
    }
    std::vector<uint16_t> q(size_t(B) * nq * hd), g(size_t(B) * nq * hd);
    for (auto &x : q) x = f2bf(nd(rng) * 0.25f);
    for (auto &x : g) x = f2bf(nd(rng));
    DeviceBuffer<uint16_t> dq, dg, oa(q.size()), ob(q.size()), oc(q.size()), o1(size_t(nq) * hd);
    DeviceBuffer<uint8_t> dk8, dv8;
    DeviceBuffer<float> dks, dvs, scr(q_attn_b_scratch(B, nq, maxctx));
    DeviceBuffer<int> dptab, dmeta, dmeta1;
    dq.upload(q);
    dg.upload(g);
    dk8.upload(kv.k8);
    dv8.upload(kv.v8);
    dks.upload(kv.ks);
    dvs.upload(kv.vs);
    dptab.upload(ptab);
    dmeta.upload(meta);
    QKvCache c8;
    c8.k = dk8.data();
    c8.ks = dks.data();
    c8.v = dv8.data();
    c8.vs = dvs.data();
    const float sc = 1.0f / 16.0f;
    q_attn_bt(dq.data(), c8, dg.data(), oa.data(), dmeta.data(), B, B, T, dptab.data(), maxpages, nq, nkv, maxctx, sc, scr.data(), nullptr);
    q_attn_bt(dq.data(), c8, dg.data(), ob.data(), dmeta.data(), B, B, 1, dptab.data(), maxpages, nq, nkv, maxctx, sc, scr.data(), nullptr);
    q_attn_b_v1(dq.data(), c8, dg.data(), oc.data(), dmeta.data(), B, B, dptab.data(), maxpages, nq, nkv, maxctx, sc, scr.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    const auto a = oa.download(), b = ob.download(), cc = oc.download();
    CHECK(std::memcmp(a.data(), b.data(), a.size() * 2) == 0, "attn_bt nseq %d T %d: grouped != ungrouped", nseq, T);
    int bad1 = 0;
    for (int r : {0, B - 1, B / 2}) {  // one-row launches (bmax 1)
        std::vector<int> m1 = {meta[size_t(r)], meta[size_t(B + r)], meta[size_t(2 * B + r)]};
        dmeta1.upload(m1);
        DeviceBuffer<uint16_t> q1, g1;
        q1.upload(std::vector<uint16_t>(q.begin() + size_t(r) * nq * hd, q.begin() + size_t(r + 1) * nq * hd));
        g1.upload(std::vector<uint16_t>(g.begin() + size_t(r) * nq * hd, g.begin() + size_t(r + 1) * nq * hd));
        q_attn_bt(q1.data(), c8, g1.data(), o1.data(), dmeta1.data(), 1, 1, 1, dptab.data(), maxpages, nq, nkv, maxctx, sc,
                  scr.data(), nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        const auto x = o1.download();
        bad1 += std::memcmp(x.data(), a.data() + size_t(r) * nq * hd, x.size() * 2) != 0;
    }
    CHECK(bad1 == 0, "attn_bt nseq %d T %d: %d one-row launches differ", nseq, T, bad1);
    double mm = 0;
    const double d = max_abs_diff(a, cc, &mm);
    CHECK(d < 8e-3 * mm + 2e-4, "attn_bt nseq %d T %d vs v1: %.4g (max |o| %.3g)", nseq, T, d, mm);
    std::printf("attn_bt nseq %d T %d: grouped == ungrouped == one-row; vs v1 %.3g (max |o| %.3g)\n", nseq, T, d, mm);
}
// variable groups (mixed passes): groups of 1..5 consecutive rows of one sequence through grp1 (MT 1, <= 2
// rows at GQ 6) / grp2 (MT 2, <= 5 rows), unused table entries 0 == the ungrouped launch, bit for bit
static void test_attn_grp(const std::vector<int> &sizes, std::mt19937 &rng) {
    const int nq = 12, nkv = 2, hd = 256, maxctx = 4096, maxpages = maxctx / 64, GQ = nq / nkv;
    const int nseq = int(sizes.size()), slots = nseq, pages = slots * maxpages;
    int B = 0;
    for (int n : sizes) B += n;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> posu(0, maxctx - 8);
    KvPair kv = make_kv(size_t(pages) * 64, nkv, hd, rng);
    std::vector<int> ptab(size_t(slots) * maxpages);
    for (int i = 0; i < slots * maxpages; ++i) ptab[size_t(i)] = (i * 37 + 11) % pages;
    const int ng = B + 3;  // spare entries
    std::vector<int> meta(size_t(3) * B), g1(size_t(ng), 0), g2(size_t(ng), 0);
    int b = 0, n1 = 0, n2 = 0;
    for (int s = 0; s < nseq; ++s) {
        const int p0 = s == 0 ? 0 : s == 1 ? 1020 : posu(rng);
        for (int j = 0; j < sizes[size_t(s)]; ++j) {
            meta[size_t(B + b + j)] = (s * 3 + 1) % slots;
            meta[size_t(2 * B + b + j)] = p0 + j;
        }
        const int d = b | (sizes[size_t(s)] << 16);
        if (sizes[size_t(s)] * GQ <= 16) g1[size_t(n1++)] = d;
        else g2[size_t(n2++)] = d;
        b += sizes[size_t(s)];
    }
    std::vector<uint16_t> q(size_t(B) * nq * hd), g(size_t(B) * nq * hd);
    for (auto &x : q) x = f2bf(nd(rng) * 0.25f);
    for (auto &x : g) x = f2bf(nd(rng));
    DeviceBuffer<uint16_t> dq, dg, oa(q.size()), ob(q.size());
    DeviceBuffer<uint8_t> dk8, dv8;
    DeviceBuffer<float> dks, dvs, scr(q_attn_b_scratch(B, nq, maxctx));
    DeviceBuffer<int> dptab, dmeta, dg1, dg2;
    dq.upload(q);
    dg.upload(g);
    dk8.upload(kv.k8);
    dv8.upload(kv.v8);
    dks.upload(kv.ks);
    dvs.upload(kv.vs);
    dptab.upload(ptab);
    dmeta.upload(meta);
    dg1.upload(g1);
    dg2.upload(g2);
    QKvCache c8;
    c8.k = dk8.data();
    c8.ks = dks.data();
    c8.v = dv8.data();
    c8.vs = dvs.data();
    const float sc = 1.0f / 16.0f;
    q_attn_bt(dq.data(), c8, dg.data(), oa.data(), dmeta.data(), B, B, 1, dptab.data(), maxpages, nq, nkv, maxctx, sc,
              scr.data(), nullptr, n1 ? dg1.data() : nullptr, n2 ? dg2.data() : nullptr, ng);
    q_attn_bt(dq.data(), c8, dg.data(), ob.data(), dmeta.data(), B, B, 1, dptab.data(), maxpages, nq, nkv, maxctx, sc, scr.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    const auto a = oa.download(), bb = ob.download();
    CHECK(std::memcmp(a.data(), bb.data(), a.size() * 2) == 0, "attn grp (%d groups, %d rows): grouped != ungrouped", nseq, B);
    std::printf("attn grp %d groups (%d MT1, %d MT2), %d rows: == ungrouped\n", nseq, n1, n2, B);
}
// write paths: q_rope_b / q_qk_norm_rope into e4m3 caches == e4m3 quantisation of the bf16 cache rows
// (scale = amax / 448, |deq - x| <= |x| / 16 + scale / 64), same rows in both kernels
static void check_quant_rows(const std::vector<uint16_t> &ref, const std::vector<uint8_t> &q8, const std::vector<float> &qs,
                             int hd, const std::vector<long> &rows_idx, const char *what) {
    double worst = 0, sworst = 0;
    for (long idx : rows_idx) {
        float am = 0;
        for (int d = 0; d < hd; ++d) am = std::max(am, std::fabs(bf2f(ref[size_t(idx) * hd + d])));
        const float s = qs[size_t(idx)];
        sworst = std::max(sworst, double(std::fabs(s - am / 448.f)) / (am / 448.f + 1e-30));
        for (int d = 0; d < hd; ++d) {
            const float x = bf2f(ref[size_t(idx) * hd + d]), dq = e4m3(q8[size_t(idx) * hd + d]) * s;
            worst = std::max(worst, double(std::fabs(dq - x)) / (std::fabs(x) / 16 + s / 64 + 1e-30));
        }
    }
    CHECK(worst <= 1.0 && sworst < 1e-6, "%s: quant err ratio %.3f, scale err %.3g", what, worst, sworst);
    std::printf("%s: quant err ratio %.3f, scale rel err %.3g (%zu rows)\n", what, worst, sworst, rows_idx.size());
}
static void test_kv_write_fp8(std::mt19937 &rng) {
    const int nq = 12, nkv = 2, hd = 256, rot = 64, B = 5, maxpages = 4, pages = 8;
    const int Wf = nq * 2 * hd + 2 * nkv * hd;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> z(size_t(B) * Wf);
    for (size_t i = 0; i < z.size(); ++i) z[i] = nd(rng) * (1.f + float(i % 13));
    std::vector<uint16_t> qn(hd), kn(hd);
    for (auto &x : qn) x = f2bf(nd(rng) * 0.1f);
    for (auto &x : kn) x = f2bf(nd(rng) * 0.1f);
    std::vector<int> ptab(size_t(B) * maxpages), meta(size_t(3) * B);
    for (size_t i = 0; i < ptab.size(); ++i) ptab[i] = int(i % pages);
    for (int b = 0; b < B; ++b) {
        meta[size_t(B + b)] = b;
        meta[size_t(2 * B + b)] = 7 * b + 3;
    }
    const size_t n = size_t(pages) * 64 * nkv * hd;
    DeviceBuffer<float> dz, dks(size_t(pages) * 64 * nkv), dvs(size_t(pages) * 64 * nkv);
    DeviceBuffer<uint16_t> dqn, dkn, bq(size_t(B) * nq * hd), bG(size_t(B) * nq * hd), kb(n), vb(n);
    DeviceBuffer<uint8_t> k8(n), v8(n);
    DeviceBuffer<int> dptab, dmeta;
    dz.upload(z);
    dqn.upload(qn);
    dkn.upload(kn);
    dptab.upload(ptab);
    dmeta.upload(meta);
    QKvCache cb, c8;
    cb.k = kb.data();
    cb.v = vb.data();
    c8.k = k8.data();
    c8.v = v8.data();
    c8.ks = dks.data();
    c8.vs = dvs.data();
    q_rope_b(dz.data(), Wf, bq.data(), bG.data(), cb, dmeta.data(), B, B, dptab.data(), maxpages, nq, nkv, hd, rot, 1e7f,
             dqn.data(), dkn.data(), 1e-6f, nullptr);
    q_rope_b(dz.data(), Wf, bq.data(), bG.data(), c8, dmeta.data(), B, B, dptab.data(), maxpages, nq, nkv, hd, rot, 1e7f,
             dqn.data(), dkn.data(), 1e-6f, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<long> idx;
    for (int b = 0; b < B; ++b) {
        const int pos = meta[size_t(2 * B + b)];
        const long row = long(ptab[size_t(b) * maxpages + pos / 64]) * 64 + pos % 64;
        for (int h = 0; h < nkv; ++h) idx.push_back(row * nkv + h);
    }
    check_quant_rows(kb.download(), k8.download(), dks.download(), hd, idx, "rope_b K e4m3");
    check_quant_rows(vb.download(), v8.download(), dvs.download(), hd, idx, "rope_b V e4m3");
    // prefill append: rows consecutive positions 0.. of one sequence (contiguous)
    const int rows = 70;
    std::vector<uint16_t> q(size_t(rows) * nq * 2 * hd), k(size_t(rows) * nkv * hd), v(k.size());
    for (auto &x : q) x = f2bf(nd(rng));
    for (auto &x : k) x = f2bf(nd(rng) * 3.f);
    for (auto &x : v) x = f2bf(nd(rng) * 2.f);
    DeviceBuffer<uint16_t> dq1, dk1, dv1, dq2, dk2, dv2, G(size_t(rows) * nq * hd);
    dq1.upload(q);
    dk1.upload(k);
    dv1.upload(v);
    dq2.upload(q);
    dk2.upload(k);
    dv2.upload(v);
    q_qk_norm_rope(dq1.data(), dk1.data(), dv1.data(), G.data(), cb, rows, 0, nq, nkv, hd, rot, 1e7f, dqn.data(), dkn.data(),
                   1e-6f, nullptr);
    q_qk_norm_rope(dq2.data(), dk2.data(), dv2.data(), G.data(), c8, rows, 0, nq, nkv, hd, rot, 1e7f, dqn.data(), dkn.data(),
                   1e-6f, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    idx.clear();
    for (long i = 0; i < long(rows) * nkv; ++i) idx.push_back(i);
    check_quant_rows(kb.download(), k8.download(), dks.download(), hd, idx, "qk_norm_rope K e4m3");
    check_quant_rows(vb.download(), v8.download(), dvs.download(), hd, idx, "qk_norm_rope V e4m3");
}

// speculative verify DeltaNet: q_delta_bt (T rows per sequence, snapshots) is bit-identical to T
// single q_delta_b steps (outputs, final ring + state and the intermediate ring + state snapshots; the
// ring is indexed by state entry)
static void test_delta_bt(int nseq, int T, std::mt19937 &rng) {
    const int nk = 8, nv = 24, conv_dim = 2 * nk * 128 + nv * 128, value_dim = nv * 128, K = 4;
    const long W = long(conv_dim) + value_dim + 2 * nv;
    const int slots = nseq + 2, entries = slots + nseq * (T - 1) + 1, bmax = 64;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> qkvz(size_t(nseq) * T * W), ring(size_t(entries) * conv_dim * K), S(size_t(entries) * nv * 128 * 128),
        adt(size_t(2 * nv));
    for (auto &x : qkvz) x = nd(rng);
    for (auto &x : ring) x = nd(rng);
    for (auto &x : S) x = nd(rng) * 0.05f;
    for (auto &x : adt) x = nd(rng) * 0.5f;
    std::vector<uint16_t> cw(size_t(conv_dim) * K), dn(128);
    for (auto &x : cw) x = f2bf(nd(rng) * 0.5f);
    for (auto &x : dn) x = f2bf(1.f + nd(rng) * 0.1f);
    // sequence g: slot g + 1, state entry g + 1, snapshots slots + g*(T-1) + t; positions start at 1 (conv
    // taps before position 0) or later
    std::vector<int> meta(size_t(8) * bmax, 0);
    for (int g = 0; g < nseq; ++g)
        for (int t = 0; t < T; ++t) {
            const int b = g * T + t;
            meta[size_t(bmax + b)] = g + 1;
            meta[size_t(2 * bmax + b)] = (g == 0 ? 1 : 17 * g + 3) + t;
            meta[size_t(3 * bmax + b)] = g + 1;
            meta[size_t(4 * bmax + b)] = slots + g * (T - 1) + t;
        }
    DeviceBuffer<float> dq, dring, dS, dadt, cv(size_t(nseq) * T * conv_dim);
    DeviceBuffer<uint16_t> dcw, ddn, out(size_t(nseq) * T * value_dim);
    DeviceBuffer<int> dmeta;
    dq.upload(qkvz);
    dcw.upload(cw);
    ddn.upload(dn);
    dadt.upload(adt);
    dring.upload(ring);
    dS.upload(S);
    dmeta.upload(meta);
    q_delta_bt(dq.data(), dcw.data(), ddn.data(), dadt.data(), dring.data(), dS.data(), out.data(), cv.data(), dmeta.data(),
               bmax, nseq, T, conv_dim, value_dim, nk, nv, K, 1e-6f, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    const auto o_bt = out.download();
    const auto r_bt = dring.download();
    const auto s_bt = dS.download();
    // reference: step t of every sequence as one q_delta_b call (rows = sequences); after each step the
    // state of entry g+1 is copied aside (the snapshot the T kernel writes)
    dring.upload(ring);
    dS.upload(S);
    std::vector<uint16_t> o_ref(size_t(nseq) * T * value_dim);
    std::vector<float> s_ref = S, r_ref = ring;
    DeviceBuffer<float> dqt(size_t(nseq) * W);
    DeviceBuffer<uint16_t> ot(size_t(nseq) * value_dim);
    for (int t = 0; t < T; ++t) {
        std::vector<int> m1(size_t(8) * bmax, 0);
        std::vector<float> qt(size_t(nseq) * W);
        for (int g = 0; g < nseq; ++g) {
            const int b = g * T + t;
            for (int c = 0; c < 3; ++c) m1[size_t(c * bmax + g)] = meta[size_t(c * bmax + b)];
            m1[size_t(3 * bmax + g)] = g + 1;
            std::copy(qkvz.begin() + long(b) * W, qkvz.begin() + long(b + 1) * W, qt.begin() + long(g) * W);
        }
        dmeta.upload(m1);
        dqt.upload(qt);
        q_delta_b(dqt.data(), dcw.data(), ddn.data(), dadt.data(), dring.data(), dS.data(), ot.data(), dmeta.data(), bmax,
                  nseq, conv_dim, value_dim, nk, nv, K, 1e-6f, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        const auto o = ot.download();
        const auto sn = dS.download();
        const auto rn = dring.download();
        for (int g = 0; g < nseq; ++g) {
            std::copy(o.begin() + long(g) * value_dim, o.begin() + long(g + 1) * value_dim,
                      o_ref.begin() + long(g * T + t) * value_dim);
            const size_t E = size_t(nv) * 128 * 128;
            const size_t dst = t + 1 < T ? size_t(slots + g * (T - 1) + t) : size_t(g + 1);
            std::copy(sn.begin() + long(size_t(g + 1) * E), sn.begin() + long(size_t(g + 2) * E), s_ref.begin() + long(dst * E));
            const size_t RE = size_t(conv_dim) * K;
            std::copy(rn.begin() + long(size_t(g + 1) * RE), rn.begin() + long(size_t(g + 2) * RE), r_ref.begin() + long(dst * RE));
        }
    }
    CHECK(std::memcmp(o_bt.data(), o_ref.data(), o_ref.size() * 2) == 0, "delta_bt T %d out != q_delta_b steps", T);
    CHECK(std::memcmp(r_bt.data(), r_ref.data(), r_ref.size() * 4) == 0, "delta_bt T %d ring != q_delta_b steps", T);
    CHECK(std::memcmp(s_bt.data(), s_ref.data(), s_ref.size() * 4) == 0, "delta_bt T %d states != q_delta_b steps", T);
    std::printf("delta_bt nseq %d T %d: bit-identical to %d q_delta_b steps\n", nseq, T, T);
}
// variable groups (mixed passes): sizes[g] consecutive rows per sequence (any length), snapshots only for
// groups with snap[g] (entry < 0 otherwise: skipped) == q_delta_b steps, bit for bit
static void test_delta_grp(const std::vector<int> &sizes, const std::vector<int> &snap, std::mt19937 &rng) {
    const int nk = 8, nv = 24, conv_dim = 2 * nk * 128 + nv * 128, value_dim = nv * 128, K = 4;
    const long W = long(conv_dim) + value_dim + 2 * nv;
    const int nseq = int(sizes.size());
    int B = 0, nsn = 0, Tm = 0;
    for (int g = 0; g < nseq; ++g) {
        B += sizes[size_t(g)];
        Tm = std::max(Tm, sizes[size_t(g)]);
        if (snap[size_t(g)]) nsn += sizes[size_t(g)] - 1;
    }
    const int slots = nseq + 2, entries = slots + nsn + 1, bmax = 64;
    if (B > bmax) throw std::runtime_error("test_delta_grp: rows > bmax");
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> qkvz(size_t(B) * W), ring(size_t(entries) * conv_dim * K), S(size_t(entries) * nv * 128 * 128),
        adt(size_t(2 * nv));
    for (auto &x : qkvz) x = nd(rng);
    for (auto &x : ring) x = nd(rng);
    for (auto &x : S) x = nd(rng) * 0.05f;
    for (auto &x : adt) x = nd(rng) * 0.5f;
    std::vector<uint16_t> cw(size_t(conv_dim) * K), dn(128);
    for (auto &x : cw) x = f2bf(nd(rng) * 0.5f);
    for (auto &x : dn) x = f2bf(1.f + nd(rng) * 0.1f);
    const int ngrp = nseq + 5;  // spare (empty) table entries
    std::vector<int> meta(size_t(8) * bmax, 0), grp(size_t(ngrp), 0), row0(static_cast<size_t>(nseq));
    int b = 0, e = slots;
    for (int g = 0; g < nseq; ++g) {
        row0[size_t(g)] = b;
        grp[size_t(g)] = b | (sizes[size_t(g)] << 16);
        for (int t = 0; t < sizes[size_t(g)]; ++t, ++b) {
            meta[size_t(bmax + b)] = g + 1;
            meta[size_t(2 * bmax + b)] = (g == 0 ? 0 : 29 * g + 1) + t;
            meta[size_t(3 * bmax + b)] = g + 1;
            meta[size_t(4 * bmax + b)] = snap[size_t(g)] && t + 1 < sizes[size_t(g)] ? e++ : -1;
        }
    }
    DeviceBuffer<float> dq, dring, dS, dadt, cv(size_t(B) * conv_dim);
    DeviceBuffer<uint16_t> dcw, ddn, out(size_t(B) * value_dim);
    DeviceBuffer<int> dmeta, dgrp;
    dq.upload(qkvz);
    dcw.upload(cw);
    ddn.upload(dn);
    dadt.upload(adt);
    dring.upload(ring);
    dS.upload(S);
    dmeta.upload(meta);
    dgrp.upload(grp);
    q_delta_bt(dq.data(), dcw.data(), ddn.data(), dadt.data(), dring.data(), dS.data(), out.data(), cv.data(), dmeta.data(),
               bmax, ngrp, 1, conv_dim, value_dim, nk, nv, K, 1e-6f, nullptr, dgrp.data());
    HIP_CHECK(hipDeviceSynchronize());
    const auto o_bt = out.download();
    const auto r_bt = dring.download();
    const auto s_bt = dS.download();
    dring.upload(ring);
    dS.upload(S);
    std::vector<uint16_t> o_ref(size_t(B) * value_dim);
    std::vector<float> s_ref = S, r_ref = ring;
    DeviceBuffer<float> dqt(size_t(nseq) * W);
    DeviceBuffer<uint16_t> ot(size_t(nseq) * value_dim);
    const size_t E = size_t(nv) * 128 * 128, RE = size_t(conv_dim) * K;
    for (int t = 0; t < Tm; ++t) {
        std::vector<int> m1(size_t(8) * bmax, 0), gi;
        std::vector<float> qt;
        for (int g = 0; g < nseq; ++g) {
            if (t >= sizes[size_t(g)]) continue;
            const int r = row0[size_t(g)] + t, i = int(gi.size());
            for (int c = 0; c < 3; ++c) m1[size_t(c * bmax + i)] = meta[size_t(c * bmax + r)];
            m1[size_t(3 * bmax + i)] = g + 1;
            qt.insert(qt.end(), qkvz.begin() + long(r) * W, qkvz.begin() + long(r + 1) * W);
            gi.push_back(g);
        }
        const int n = int(gi.size());
        dmeta.upload(m1);
        dqt.upload(qt);
        q_delta_b(dqt.data(), dcw.data(), ddn.data(), dadt.data(), dring.data(), dS.data(), ot.data(), dmeta.data(), bmax, n,
                  conv_dim, value_dim, nk, nv, K, 1e-6f, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        const auto o = ot.download();
        const auto sn = dS.download();
        const auto rn = dring.download();
        for (int i = 0; i < n; ++i) {
            const int g = gi[size_t(i)], r = row0[size_t(g)] + t;
            std::copy(o.begin() + long(i) * value_dim, o.begin() + long(i + 1) * value_dim, o_ref.begin() + long(r) * value_dim);
            const int sn_e = meta[size_t(4 * bmax + r)];
            const size_t dst = t + 1 < sizes[size_t(g)] ? (sn_e >= 0 ? size_t(sn_e) : SIZE_MAX) : size_t(g + 1);
            if (dst == SIZE_MAX) continue;
            std::copy(sn.begin() + long(size_t(g + 1) * E), sn.begin() + long(size_t(g + 2) * E), s_ref.begin() + long(dst * E));
            std::copy(rn.begin() + long(size_t(g + 1) * RE), rn.begin() + long(size_t(g + 2) * RE), r_ref.begin() + long(dst * RE));
        }
    }
    CHECK(std::memcmp(o_bt.data(), o_ref.data(), o_ref.size() * 2) == 0, "delta grp out != q_delta_b steps");
    CHECK(std::memcmp(r_bt.data(), r_ref.data(), r_ref.size() * 4) == 0, "delta grp ring != q_delta_b steps");
    CHECK(std::memcmp(s_bt.data(), s_ref.data(), s_ref.size() * 4) == 0, "delta grp states != q_delta_b steps");
    std::printf("delta grp %d groups, %d rows (max %d per group, %d snapshots): bit-identical to q_delta_b steps\n", nseq, B, Tm,
                nsn);
}
// split top-K (few rows: segments + merge) returns the same candidate set as one block per row

// chunked-parallel prefill DeltaNet scan (q_dseq_nq(99)): within f16-WMMA noise of the sequential scan (q_dseq_nq(2)), split
// invariant bit for bit when the split point is a multiple of 64 absolute positions (chunk grid), close (not bit-exact) for
// other split points
static void test_delta_chunk(int T, int pos0, int split, std::mt19937 &rng) {
    const int nk = 8, nv = 24, conv_dim = 2 * nk * 128 + nv * 128, V = nv * 128, K = 4;
    const long W = long(conv_dim) + V + 2 * nv;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> qkvz(size_t(T) * W), ring(size_t(conv_dim) * K), S(size_t(nv) * 128 * 128), adt(size_t(2 * nv));
    for (auto &x : qkvz) x = nd(rng);
    for (auto &x : ring) x = nd(rng);
    for (auto &x : S) x = nd(rng) * 0.05f;
    for (int i = 0; i < nv; ++i) adt[size_t(i)] = -1.f + 0.3f * nd(rng), adt[size_t(nv + i)] = 0.1f * nd(rng);
    std::vector<uint16_t> cw(size_t(conv_dim) * K), dn(128);
    for (auto &x : cw) x = f2bf(nd(rng) * 0.3f);
    for (auto &x : dn) x = f2bf(1.f + nd(rng) * 0.1f);
    DeviceBuffer<float> dq(qkvz.size()), dring(ring.size()), dS(S.size()), dadt, cv(size_t(T) * conv_dim);
    DeviceBuffer<uint16_t> dcw, ddn, out(size_t(T) * V);
    dcw.upload(cw);
    ddn.upload(dn);
    dadt.upload(adt);
    hipStream_t st;
    HIP_CHECK(hipStreamCreate(&st));
    auto run = [&](int nq, int sp, std::vector<uint16_t> &o, std::vector<float> &so) {
        q_dseq_nq(nq);
        dq.upload(qkvz);
        dring.upload(ring);
        dS.upload(S);
        if (sp <= 0 || sp >= T)
            q_delta_chunk2(dq.data(), dcw.data(), ddn.data(), dadt.data(), dring.data(), dS.data(), out.data(), cv.data(), T, pos0,
                           conv_dim, V, nk, nv, K, 1e-6f, st);
        else {
            q_delta_chunk2(dq.data(), dcw.data(), ddn.data(), dadt.data(), dring.data(), dS.data(), out.data(), cv.data(), sp, pos0,
                           conv_dim, V, nk, nv, K, 1e-6f, st);
            q_delta_chunk2(dq.data() + size_t(sp) * W, dcw.data(), ddn.data(), dadt.data(), dring.data(), dS.data(),
                           out.data() + size_t(sp) * V, cv.data(), T - sp, pos0 + sp, conv_dim, V, nk, nv, K, 1e-6f, st);
        }
        HIP_CHECK(hipStreamSynchronize(st));
        o.resize(out.size());
        so.resize(dS.size());
        HIP_CHECK(hipMemcpy(o.data(), out.data(), out.bytes(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(so.data(), dS.data(), dS.bytes(), hipMemcpyDeviceToHost));
    };
    std::vector<uint16_t> oseq, ochunk, osplit;
    std::vector<float> sseq, schunk, ssplit;
    run(2, 0, oseq, sseq);
    run(99, 0, ochunk, schunk);
    double mo = 0, mag = 0, ms = 0, sm = 0;
    for (size_t i = 0; i < oseq.size(); ++i) {
        mo = std::max(mo, double(std::fabs(bf2f(oseq[i]) - bf2f(ochunk[i]))));
        mag = std::max(mag, double(std::fabs(bf2f(oseq[i]))));
    }
    for (size_t i = 0; i < sseq.size(); ++i) {
        ms = std::max(ms, double(std::fabs(sseq[i] - schunk[i])));
        sm = std::max(sm, double(std::fabs(sseq[i])));
    }
    bool ok = mo <= 0.02 * mag + 1e-3 && ms <= 2e-3 * sm + 1e-6;
    char msg[256];
    std::snprintf(msg, sizeof msg, "delta chunk T %d pos0 %d: |out diff| %.3g (max %.3g), |state diff| %.3g (max %.3g)", T, pos0, mo, mag, ms, sm);
    if (split > 0 && split < T) {
        run(99, split, osplit, ssplit);
        size_t no = 0, ns = 0;
        double md = 0;
        for (size_t i = 0; i < ochunk.size(); ++i) {
            no += ochunk[i] != osplit[i];
            md = std::max(md, double(std::fabs(bf2f(ochunk[i]) - bf2f(osplit[i]))));
        }
        for (size_t i = 0; i < schunk.size(); ++i) ns += schunk[i] != ssplit[i];
        const bool aligned = (pos0 + split) % 64 == 0;
        if (aligned) ok = ok && no == 0 && ns == 0;
        else ok = ok && md <= 0.02 * mag + 1e-3;
        std::snprintf(msg + std::strlen(msg), sizeof msg - std::strlen(msg), "; split %d (%s): %zu out / %zu state words differ", split,
                      aligned ? "aligned: must be 0" : "unaligned", no, ns);
    }
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++fails;
    q_dseq_nq(std::getenv("QWEN_DSEQ_NQ") ? std::atoi(std::getenv("QWEN_DSEQ_NQ")) : 99);
    HIP_CHECK(hipStreamDestroy(st));
}

static void test_topk_split(int rows, std::mt19937 &rng) {
    const int V = 124160, K = 64, voff = 1000;
    std::normal_distribution<float> nd(0.f, 3.f);
    std::vector<float> x(size_t(rows) * V);
    for (auto &v : x) v = nd(rng);
    DeviceBuffer<float> dx, ov1(size_t(rows) * K), ov2(size_t(rows) * K), sv(size_t(q_topk_scratch(K)));
    DeviceBuffer<int> oi1(size_t(rows) * K), oi2(size_t(rows) * K), si(size_t(q_topk_scratch(K)));
    dx.upload(x);
    q_topk(dx.data(), rows, V, K, voff, ov1.data(), oi1.data(), K, nullptr);
    q_topk(dx.data(), rows, V, K, voff, ov2.data(), oi2.data(), K, sv.data(), si.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto a = oi1.download(), b = oi2.download();
    auto va = ov1.download(), vb = ov2.download();
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
        std::vector<std::pair<int, float>> pa, pb;
        for (int k = 0; k < K; ++k) {
            pa.push_back({a[size_t(r * K + k)], va[size_t(r * K + k)]});
            pb.push_back({b[size_t(r * K + k)], vb[size_t(r * K + k)]});
        }
        std::sort(pa.begin(), pa.end());
        std::sort(pb.begin(), pb.end());
        for (int k = 0; k < K; ++k) {
            const int id = pa[size_t(k)].first;
            if (id != pb[size_t(k)].first || pa[size_t(k)].second != pb[size_t(k)].second ||
                x[size_t(r) * V + size_t(id - voff)] != pa[size_t(k)].second)
                ++bad;
        }
    }
    CHECK(bad == 0, "topk split rows %d: %d candidates differ", rows, bad);
    std::printf("topk split rows %d: same candidates as the one-block top-K\n", rows);
}
// chained-draft speculative sampling (qwen_spec.hpp): Monte Carlo on a toy autoregressive target / draft
// pair over 4 tokens; the emitted sequence (completed to k+1 tokens by plain target sampling after an
// early stop) must follow the target's joint distribution
static void test_spec_sampling(int k) {
    const int V = 4, N = 400000;
    auto dist = [&](unsigned salt, const std::vector<int> &pre, bool draft) {
        unsigned h = salt * 2654435761u + (draft ? 977u : 0u);
        for (int t : pre) h = (h ^ unsigned(t + 1)) * 16777619u;
        std::mt19937 g(h);
        SpecDist d;
        double tot = 0;
        for (int i = 0; i < V; ++i) {
            double w = std::uniform_real_distribution<double>(0.05, 1.0)(g);
            if (draft && (g() % 4) == 0) w = 0;  // draft misses some tokens (residual path)
            if (!draft && (g() % 6) == 0) w = 0;  // target excludes some (top-k / top-p cuts)
            d.push_back({i, w});
            tot += w;
        }
        if (tot <= 0) d[0].second = tot = 1;
        SpecDist o;
        for (auto &e : d)
            if (e.second > 0) o.push_back({e.first, e.second / tot});
        return o;
    };
    const int L = k + 1;
    std::vector<double> cnt(size_t(std::pow(V, L)), 0.0), ref(cnt.size(), 0.0);
    std::mt19937_64 rng(1234 + k);
    long accepted = 0;
    for (int n = 0; n < N; ++n) {
        std::vector<int> d, pre;
        std::vector<SpecDist> q, p;
        for (int t = 0; t < k; ++t) {
            q.push_back(dist(1, d, true));
            d.push_back(spec_draw(q.back(), rng));
        }
        for (int t = 0; t <= k; ++t) p.push_back(dist(1, std::vector<int>(d.begin(), d.begin() + t), false));
        std::vector<int> out;
        accepted += spec_verify(p, d, q, false, rng, out);
        while (int(out.size()) < L) out.push_back(spec_draw(dist(1, out, false), rng));
        size_t idx = 0;
        for (int t = 0; t < L; ++t) idx = idx * V + size_t(out[size_t(t)]);
        cnt[idx] += 1;
    }
    double maxz = 0;
    for (size_t idx = 0; idx < ref.size(); ++idx) {
        std::vector<int> seq(static_cast<size_t>(L));
        size_t x = idx;
        for (int t = L - 1; t >= 0; --t) {
            seq[size_t(t)] = int(x % V);
            x /= V;
        }
        double pr = 1;
        for (int t = 0; t < L; ++t) pr *= spec_prob(dist(1, std::vector<int>(seq.begin(), seq.begin() + t), false), seq[size_t(t)]);
        const double f = cnt[idx] / N, sd = std::sqrt(std::max(pr * (1 - pr), 1e-12) / N);
        if (pr == 0 && cnt[idx] > 0) maxz = 1e9;
        else if (pr > 0) maxz = std::max(maxz, std::fabs(f - pr) / sd);
    }
    CHECK(maxz < 5.0, "spec sampling k %d: emitted joint deviates from the target (max z %.2f)", k, maxz);
    std::printf("spec sampling k %d: %d trials, %.2f drafts accepted / step, joint of %d tokens == target (max z %.2f)\n",
                k, N, double(accepted) / N, L, maxz);
}
// prefix cache: flash prefill is split invariant (rows of one call == the same rows computed in
// pieces of any size, incl. < 16 rows), so a restored prefix + tail prefill == a cold prefill
static void test_flash_split(int rows, int pos0, std::mt19937 &rng) {
    const int nq = 12, nkv = 2, hd = 256, len = pos0 + rows;
    const int pages = (len + 63) / 64 + 1;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> q(size_t(rows) * nq * 2 * hd), g(size_t(rows) * nq * hd);
    for (auto &x : q) x = f2bf(nd(rng) * 0.25f);
    for (auto &x : g) x = f2bf(nd(rng));
    KvPair kv = make_kv(size_t(pages) * 64, nkv, hd, rng);
    std::vector<int> pt;
    for (int i = 0; i < pages; ++i) pt.push_back((i * 5 + 1) % pages);
    DeviceBuffer<uint16_t> dq, dg, o1(size_t(rows) * nq * hd), o2(size_t(rows) * nq * hd);
    DeviceBuffer<uint8_t> dk8, dv8;
    DeviceBuffer<float> dks, dvs;
    DeviceBuffer<int> dpt;
    dq.upload(q);
    dg.upload(g);
    dk8.upload(kv.k8);
    dv8.upload(kv.v8);
    dks.upload(kv.ks);
    dvs.upload(kv.vs);
    dpt.upload(pt);
    QKvCache c8;
    c8.k = dk8.data();
    c8.ks = dks.data();
    c8.v = dv8.data();
    c8.vs = dvs.data();
    const float sc = 1.0f / 16.0f;
    q_flash_prefill(dq.data(), c8, dg.data(), o1.data(), rows, pos0, nq, nkv, hd, sc, dpt.data(), nullptr);
    const int cuts[] = {1, 7, 16, 33, 3, 100, 64};
    int r = 0, ci = 0;
    while (r < rows) {
        const int n = std::min(rows - r, cuts[ci++ % 7]);
        q_flash_prefill(dq.data() + size_t(r) * nq * 2 * hd, c8, dg.data() + size_t(r) * nq * hd,
                        o2.data() + size_t(r) * nq * hd, n, pos0 + r, nq, nkv, hd, sc, dpt.data(), nullptr);
        r += n;
    }
    HIP_CHECK(hipDeviceSynchronize());
    const auto a = o1.download(), b = o2.download();
    CHECK(std::memcmp(a.data(), b.data(), a.size() * 2) == 0, "flash split rows %d pos0 %d: pieces differ from one call",
          rows, pos0);
    std::printf("flash split invariance rows %d pos0 %d: %s\n", rows, pos0,
                std::memcmp(a.data(), b.data(), a.size() * 2) == 0 ? "bit-identical" : "DIFFERS");
}
// flash v2 (split-K over absolute key ranges, e4m3 K + V): one call == pieces of any size (crossing split
// boundaries) == row batches forced by a small scratch, bit for bit; vs v1 and the fp32 split-K kernel
// within bf16-P tolerance (v1's own distance to the fp32 kernel printed alongside)
// impl 2 flash2 bf16, 0 flash3 fp8 QK + PV, 3 flash3 fp8 QK + bf16 PV (tol: max diff / max |o| vs fp32)
static void test_flash2(int rows, int pos0, int ksplit, std::mt19937 &rng, int impl = 2, double tol = 0.02) {
    const int nq = 12, nkv = 2, hd = 256, len = pos0 + rows;
    const int pages = (len + 63) / 64 + 1;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> q(size_t(rows) * nq * 2 * hd), g(size_t(rows) * nq * hd);
    for (auto &x : q) x = f2bf(nd(rng) * 0.25f);
    for (auto &x : g) x = f2bf(nd(rng));
    KvPair kv = make_kv(size_t(pages) * 64, nkv, hd, rng);
    std::vector<int> pt;
    for (int i = 0; i < pages; ++i) pt.push_back((i * 5 + 1) % pages);
    DeviceBuffer<uint16_t> dq, dg, o[5];
    for (auto &x : o) x.resize(size_t(rows) * nq * hd);
    DeviceBuffer<uint8_t> dk8, dv8;
    DeviceBuffer<float> dks, dvs;
    DeviceBuffer<int> dpt;
    dq.upload(q);
    dg.upload(g);
    dk8.upload(kv.k8);
    dv8.upload(kv.v8);
    dks.upload(kv.ks);
    dvs.upload(kv.vs);
    dpt.upload(pt);
    QKvCache c8;
    c8.k = dk8.data();
    c8.ks = dks.data();
    c8.v = dv8.data();
    c8.vs = dvs.data();
    const float sc = 1.0f / 16.0f;
    const int old = q_flash_ksplit();
    q_flash_ksplit(ksplit);
    q_flash_impl(impl);
    const size_t big = q_flash_scratch(rows, nq, len) + 16, small = size_t(32) * nq * ((len - 1) / ksplit + 1) * 258 + 64;
    DeviceBuffer<float> sbig(big), ssmall(small), scr(q_attn_split_scratch(rows, nq, nkv, hd, len) + 16);
    q_flash_prefill(dq.data(), c8, dg.data(), o[0].data(), rows, pos0, nq, nkv, hd, sc, dpt.data(), sbig.data(), big, nullptr);
    const int cuts[] = {1, 7, 16, 33, 3, 100, 64, 250};
    int r = 0, ci = 0;
    while (r < rows) {
        const int n = std::min(rows - r, cuts[ci++ % 8]);
        q_flash_prefill(dq.data() + size_t(r) * nq * 2 * hd, c8, dg.data() + size_t(r) * nq * hd,
                        o[1].data() + size_t(r) * nq * hd, n, pos0 + r, nq, nkv, hd, sc, dpt.data(), sbig.data(), big, nullptr);
        r += n;
    }
    q_flash_prefill(dq.data(), c8, dg.data(), o[2].data(), rows, pos0, nq, nkv, hd, sc, dpt.data(), ssmall.data(), small, nullptr);
    q_flash_impl(q_flash_impl_env());
    q_flash_prefill(dq.data(), c8, dg.data(), o[3].data(), rows, pos0, nq, nkv, hd, sc, dpt.data(), nullptr);  // v1
    q_attn_split(dq.data(), c8, dg.data(), o[4].data(), rows, pos0, nq, nkv, hd, sc, scr.data(), scr.size(), nullptr, dpt.data());
    HIP_CHECK(hipDeviceSynchronize());
    q_flash_ksplit(old);
    const auto a = o[0].download(), b = o[1].download(), c = o[2].download(), v1 = o[3].download(), ref = o[4].download();
    const bool same_p = !std::memcmp(a.data(), b.data(), a.size() * 2), same_b = !std::memcmp(a.data(), c.data(), a.size() * 2);
    CHECK(same_p, "flash impl %d rows %d pos0 %d split %d: pieces differ from one call", impl, rows, pos0, ksplit);
    CHECK(same_b, "flash impl %d rows %d pos0 %d split %d: row batches differ from one call", impl, rows, pos0, ksplit);
    double mm = 0;
    const double d2 = max_abs_diff(ref, a, &mm), d1 = max_abs_diff(ref, v1), d21 = max_abs_diff(v1, a);
    double se = 0, sr = 0;  // relative rms error vs the fp32 kernel
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = bf2f(a[i]), y = bf2f(ref[i]);
        se += (x - y) * (x - y);
        sr += y * y;
    }
    CHECK(d2 < tol * mm + 1e-3, "flash impl %d vs fp32 split-K rows %d pos0 %d: %.4g (max |o| %.3g)", impl, rows, pos0, d2, mm);
    std::printf("flash impl %d rows %d pos0 %d split %d: pieces %s, batches %s; vs fp32 split-K max %.3g rel rms %.4f (v1 %.3g), vs v1 %.3g (max |o| %.3g)\n",
                impl, rows, pos0, ksplit, same_p ? "bit-identical" : "DIFFER", same_b ? "bit-identical" : "DIFFER", d2,
                std::sqrt(se / std::max(sr, 1e-30)), d1, d21, mm);
}
// flash3: 64-key LDS tiles == 32-key tiles, bit for bit
static void test_flash3_kt(int rows, int pos0, std::mt19937 &rng) {
    const int nq = 12, nkv = 2, hd = 256, len = pos0 + rows, pages = (len + 63) / 64 + 1;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> q(size_t(rows) * nq * 2 * hd), g(size_t(rows) * nq * hd);
    for (auto &x : q) x = f2bf(nd(rng) * 0.25f);
    for (auto &x : g) x = f2bf(nd(rng));
    KvPair kv = make_kv(size_t(pages) * 64, nkv, hd, rng);
    std::vector<int> pt;
    for (int i = 0; i < pages; ++i) pt.push_back((i * 7 + 3) % pages);
    DeviceBuffer<uint16_t> dq, dg, o[2];
    for (auto &x : o) x.resize(size_t(rows) * nq * hd);
    DeviceBuffer<uint8_t> dk8, dv8;
    DeviceBuffer<float> dks, dvs;
    DeviceBuffer<int> dpt;
    dq.upload(q);
    dg.upload(g);
    dk8.upload(kv.k8);
    dv8.upload(kv.v8);
    dks.upload(kv.ks);
    dvs.upload(kv.vs);
    dpt.upload(pt);
    QKvCache c8;
    c8.k = dk8.data();
    c8.ks = dks.data();
    c8.v = dv8.data();
    c8.vs = dvs.data();
    const size_t big = q_flash_scratch(rows, nq, len) + 16;
    DeviceBuffer<float> sbig(big);
    q_flash_impl(0);
    for (int i = 0; i < 2; ++i) {
        q_flash_kt(i ? 64 : 32);
        q_flash_prefill(dq.data(), c8, dg.data(), o[i].data(), rows, pos0, nq, nkv, hd, 1.0f / 16.0f, dpt.data(), sbig.data(), big, nullptr);
    }
    HIP_CHECK(hipDeviceSynchronize());
    q_flash_kt(32);
    q_flash_impl(q_flash_impl_env());
    const auto a = o[0].download(), b = o[1].download();
    const bool same = !std::memcmp(a.data(), b.data(), a.size() * 2);
    CHECK(same, "flash3 kt64 rows %d pos0 %d: differs from kt32", rows, pos0);
    std::printf("flash3 kt64 vs kt32 rows %d pos0 %d: %s\n", rows, pos0, same ? "bit-identical" : "DIFFER");
}
// prefix cache: pack pages (2 layers, fp8 K/V + scales) -> staging -> unpack into other pages
static void test_kv_pack(std::mt19937 &rng) {
    const int nl = 3, pages = 40;
    const size_t kb = 64 * 2 * 256, vb = kb, sb = 64 * 2 * 4;
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<DeviceBuffer<uint8_t>> k(nl), v(nl), ks(nl), vs(nl);
    std::vector<std::vector<uint8_t>> hk(nl), hv(nl), hks(nl), hvs(nl);
    std::vector<QPageLayer> tab(nl);
    for (int l = 0; l < nl; ++l) {
        hk[l].resize(kb * pages);
        hv[l].resize(vb * pages);
        hks[l].resize(sb * pages);
        hvs[l].resize(sb * pages);
        for (auto *x : {&hk[l], &hv[l], &hks[l], &hvs[l]})
            for (auto &b : *x) b = uint8_t(byte(rng));
        k[l].upload(hk[l]);
        v[l].upload(hv[l]);
        ks[l].upload(hks[l]);
        vs[l].upload(hvs[l]);
        tab[l] = {k[l].data(), v[l].data(), ks[l].data(), vs[l].data()};
    }
    DeviceBuffer<QPageLayer> dtab;
    dtab.resize(nl);
    HIP_CHECK(hipMemcpy(dtab.data(), tab.data(), sizeof(QPageLayer) * nl, hipMemcpyHostToDevice));
    QPageList src, dst;
    src.n = dst.n = 13;
    for (int i = 0; i < 13; ++i) {
        src.ids[i] = (i * 3 + 1) % 20;   // pages 0..19
        dst.ids[i] = 20 + (i * 7) % 13;  // pages 20..32
    }
    const size_t lpb = kb + vb + 2 * sb;
    DeviceBuffer<uint8_t> stg(size_t(13) * nl * lpb);
    q_kv_pack_pages(dtab.data(), nl, src, kb, vb, sb, stg.data(), false, nullptr);
    q_kv_pack_pages(dtab.data(), nl, dst, kb, vb, sb, stg.data(), true, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    const auto packed = stg.download();
    bool ok = true;
    for (int l = 0; l < nl; ++l) {
        const auto ak = k[l].download(), av = v[l].download(), aks = ks[l].download(), avs = vs[l].download();
        for (int i = 0; i < 13; ++i) {
            const size_t s = size_t(src.ids[i]), d = size_t(dst.ids[i]);
            ok &= !std::memcmp(ak.data() + d * kb, hk[l].data() + s * kb, kb);
            ok &= !std::memcmp(av.data() + d * vb, hv[l].data() + s * vb, vb);
            ok &= !std::memcmp(aks.data() + d * sb, hks[l].data() + s * sb, sb);
            ok &= !std::memcmp(avs.data() + d * sb, hvs[l].data() + s * sb, sb);
            ok &= !std::memcmp(packed.data() + (size_t(i) * nl + l) * lpb, hk[l].data() + s * kb, kb);
            ok &= !std::memcmp(packed.data() + (size_t(i) * nl + l) * lpb + kb + vb + sb, hvs[l].data() + s * sb, sb);
        }
        for (int p = 0; p < 20; ++p) ok &= !std::memcmp(ak.data() + size_t(p) * kb, hk[l].data() + size_t(p) * kb, kb);
    }
    CHECK(ok, "kv page pack / unpack round trip");
    std::printf("kv page pack/unpack round trip: %s\n", ok ? "ok" : "MISMATCH");
}
// bf16 all-reduce add of the split prefill pass == the fp32-partial kernel (q_ar_add_local, bf16 mode); b|a WMMA vs double ref
static void test_ar_add_bf16(int rank, std::mt19937 &rng) {
    const long n = 8 * 1237;
    std::normal_distribution<float> nd(0.f, 3.f);
    std::vector<uint16_t> st(static_cast<size_t>(n)), own(static_cast<size_t>(n)), peer(static_cast<size_t>(n));
    std::vector<float> ownf(static_cast<size_t>(n));
    for (long i = 0; i < n; ++i) {
        st[size_t(i)] = f2bf(nd(rng));
        ownf[size_t(i)] = bf2f(f2bf(nd(rng)));
        own[size_t(i)] = f2bf(ownf[size_t(i)]);
        peer[size_t(i)] = f2bf(nd(rng));
    }
    DeviceBuffer<uint16_t> ds1, ds2, dpeer, down;
    DeviceBuffer<float> downf;
    DeviceBuffer<unsigned> ctr;
    ds1.upload(st);
    ds2.upload(st);
    dpeer.upload(peer);
    down.upload(own);
    downf.upload(ownf);
    std::vector<unsigned> c0(4, 0);
    ctr.upload(c0);
    q_ar_add_bf16(ds1.data(), down.data(), dpeer.data(), n, rank, nullptr);
    q_ar_add_local(ds2.data(), downf.data(), dpeer.data(), true, n, rank, ctr.data(), ctr.data() + 2, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto a = ds1.download(), b = ds2.download();
    CHECK(std::memcmp(a.data(), b.data(), size_t(n) * 2) == 0, "ar add bf16 (rank %d) differs from q_ar_add_local", rank);
    std::printf("ar add bf16 rank %d: identical to q_ar_add_local\n", rank);
}

static void test_ba_wmma(int rows, std::mt19937 &rng) {
    const int n = 5120, m = 48, ldy = 8240;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x(size_t(rows) * n), w(size_t(m) * n);
    for (auto &v : x) v = f2bf(nd(rng));
    for (auto &v : w) v = f2bf(0.05f * nd(rng));
    DeviceBuffer<uint16_t> dx, dw;
    DeviceBuffer<float> dy;
    dx.upload(x);
    dw.upload(w);
    dy.resize(size_t(rows) * ldy);
    q_ba_wmma(dw.data(), n, dx.data(), n, rows, dy.data(), ldy, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto y = dy.download();
    double maxrel = 0;
    for (int r = 0; r < rows; ++r)
        for (int f = 0; f < m; ++f) {
            double ref = 0, mag = 0;
            for (int k = 0; k < n; ++k) {
                const double t = double(bf2f(x[size_t(r) * n + k])) * bf2f(w[size_t(f) * n + k]);
                ref += t;
                mag += std::fabs(t);
            }
            maxrel = std::max(maxrel, std::fabs(ref - y[size_t(r) * ldy + f]) / (mag + 1e-30));
        }
    CHECK(maxrel < 1e-5, "b|a wmma rows %d: max err / sum|xw| %.3g", rows, maxrel);
    // row-count invariance: the first r1 rows alone give the same bits
    const int r1 = std::max(1, rows / 3);
    DeviceBuffer<float> dy2;
    dy2.resize(size_t(r1) * ldy);
    q_ba_wmma(dw.data(), n, dx.data(), n, r1, dy2.data(), ldy, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto y2 = dy2.download();
    for (int r = 0; r < r1; ++r)
        CHECK(std::memcmp(&y2[size_t(r) * ldy], &y[size_t(r) * ldy], m * 4) == 0, "b|a wmma row %d differs when run with %d rows", r, r1);
    std::printf("b|a wmma rows %d: err %.3g, row-count invariant\n", rows, maxrel);
}

int main() {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
        std::printf("no GPU, skipped\n");
        return 0;
    }
    std::mt19937 rng(1234);
    if (std::getenv("QWEN_TEST_W4A8_ONLY")) {
        test_w4a8(128, 2048, 1, rng);
        test_w4a8(128, 5120, 16, rng);
        test_w4a8(256, 640, 37, rng);
        test_w4a8(256, 3072, 50, rng);
        test_w4a8(512, 384, 64, rng);
        test_w4a8(256, 512, 100, rng);
        test_w4a8(384, 768, 300, rng);
        test_w4a8(256, 1280, 129, rng);
    test_w4a8(512, 4096, 140, rng);
        return fails ? 1 : 0;
    }
    test_gemm(256, 512, 1, rng);
    test_gemm(512, 384, 300, rng);
    test_gemm(1024, 256, 129, rng);
    test_ar_add_bf16(0, rng);
    test_ar_add_bf16(1, rng);
    test_ba_wmma(300, rng);
    test_ba_wmma(5, rng);
    test_gemm(384, 1024, 5, rng);
    test_gemm(128, 2048, 16, rng);
    test_gemm(256, 640, 37, rng);
    test_gemm(512, 384, 64, rng);
    test_gemm(256, 512, 100, rng);
    test_gemm(384, 768, 300, rng);
    test_w4a8(128, 2048, 1, rng);
    test_w4a8(256, 640, 37, rng);
    test_w4a8(512, 384, 64, rng);
    test_w4a8(256, 512, 100, rng);
    test_w4a8(384, 768, 300, rng);
    test_w4a8(256, 1280, 129, rng);
    test_w4a8(512, 4096, 140, rng);
    test_flash(16, 0, rng);
    test_flash(37, 5, rng);
    test_flash(200, 300, rng);
    test_flash_fp8(16, 0, false, rng);
    test_flash_fp8(37, 5, true, rng);
    test_flash_fp8(200, 300, true, rng);
    test_attn_b_fp8(1, true, rng);
    test_attn_b_fp8(7, false, rng);
    test_attn_b_fp8(16, true, rng);
    for (int T = 1; T <= 4; ++T) test_attn_bt(7, T, rng);
    test_attn_bt(16, 3, rng);
    q_attn_b_split(256);
    test_attn_bt(7, 4, rng);
    q_attn_b_split(512);
    test_attn_bt(5, 3, rng);
    q_attn_b_split(1024);
    test_kv_write_fp8(rng);
    test_delta_bt(3, 2, rng);
    test_delta_bt(5, 3, rng);
    test_delta_bt(4, 4, rng);
    test_delta_grp({1, 3, 1, 17, 2, 1}, {0, 1, 0, 0, 1, 0}, rng);
    test_delta_grp({40, 4, 1}, {0, 1, 0}, rng);
    test_delta_grp({1}, {0}, rng);
    test_delta_chunk(512, 0, 192, rng);
    test_delta_chunk(300, 17, 111, rng);
    test_delta_chunk(300, 17, 47, rng);
    test_delta_chunk(64, 0, 0, rng);
    test_delta_chunk(1, 0, 0, rng);
    test_delta_chunk(5, 63, 0, rng);
    test_delta_chunk(130, 100, 28, rng);
    test_delta_chunk(2048, 4096, 1024, rng);
    test_attn_grp({1, 2, 5, 3, 1, 4, 4, 2}, rng);
    test_attn_grp({5, 5, 5, 5, 5, 2}, rng);
    test_attn_grp({1, 1, 1}, rng);
    for (int r : {1, 3, 8, 16, 31, 40}) test_topk_split(r, rng);
    for (int k = 1; k <= 3; ++k) test_spec_sampling(k);
    test_flash_split(200, 0, rng);
    test_flash_split(300, 4097, rng);
    test_flash_split(5, 20000, rng);
    test_flash2(200, 0, 8192, rng);
    test_flash2(33, 0, 32, rng);
    test_flash2(300, 4097, 256, rng);
    test_flash2(130, 1000, 96, rng);
    test_flash2(64, 8150, 8192, rng);
    test_flash2(5, 20000, 8192, rng);
    test_flash2(700, 7900, 8192, rng);
    test_flash2(513, 30000, 4096, rng);
    // flash3: fp8 QK (+ fp8 PV); random q / K give near-uniform attention, whose output (an average of
    // random V) is small next to the e4m3 Q rounding: ~4% relative rms here (bf16 flash2 0.2%), quality
    // is judged on model perplexity (docs/QWEN35_STATUS.md)
    for (int impl : {0, 3}) {
        test_flash2(200, 0, 8192, rng, impl, 0.15);
        test_flash2(33, 0, 32, rng, impl, 0.15);
        test_flash2(300, 4097, 256, rng, impl, 0.15);
        test_flash2(130, 1000, 96, rng, impl, 0.15);
        test_flash2(5, 20000, 8192, rng, impl, 0.15);
        test_flash2(700, 7900, 8192, rng, impl, 0.15);
        test_flash2(513, 30000, 4096, rng, impl, 0.15);
    }
    q_flash_kt(64);  // 64-key LDS tiles: same contract, same bits as 32-key tiles
    test_flash2(300, 4097, 256, rng, 0, 0.15);
    test_flash2(700, 7900, 8192, rng, 0, 0.15);
    test_flash2(513, 30000, 4096, rng, 0, 0.15);
    q_flash_kt(32);
    test_flash3_kt(300, 4097, rng);
    test_flash3_kt(77, 20000, rng);
    test_flash3_kt(1, 0, rng);
    test_kv_pack(rng);
    std::printf(fails ? "%d FAILURES\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}

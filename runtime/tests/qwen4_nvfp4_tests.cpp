// GPU tests of the Qwen4 NVFP4 routed-expert kernels (src/qwen4_moe_nvfp4.hip) and the host packer (qwen4/qwen4_pack.cpp):
//   - q4n layout round trip and GPU dequantisation, bit-exact against the host decode of the natural checkpoint layout
//     (random tensors, odd shapes, zeros, saturated codes, scale edge values: 448, subnormals, zero)
//   - grouped gate|up / down GEMMs (decode tiles 16/32/64, fused quantisation, prefill exact + prescaled) against a double
//     reference built from the same quantised operands; shared-expert rows bit-identical to the FP8 kernels
//   - q4_moe_forward with NVFP4 routed experts == manual pipeline
//   - --ref DIR: tensors dumped by tools/qwen4_nvfp4_ref_dump.py (real checkpoint tensors + the dequantisation of
//     nmoe-tp/tools/nvfp4_ref.py): GPU dequant must match bit for bit
//   - --ckpt DIR [--experts E]: pack_experts_nvfp4 of a (mini) checkpoint, every TP shard vs the host decode
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen4_kernels.hpp"
#include "behemoth/qwen_batch.hpp"
#include "qwen4_pack.hpp"

using namespace behemoth;

static int fails = 0;
#define CHECK(c, ...)                                        \
    do {                                                     \
        if (!(c)) {                                          \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                        \
            std::printf("\n");                               \
            ++fails;                                         \
        }                                                    \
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
static double round_e4m3(double v) {  // RNE to OCP e4m3 (|v| <= 448)
    if (v == 0) return 0;
    const double a = std::fabs(v);
    int e;
    std::frexp(a, &e);
    const int ex = std::max(e - 1, -6);
    const double step = std::ldexp(1.0, ex - 3);
    return std::copysign(std::nearbyint(a / step) * step, v);
}
static float g_e4[256];
static const float kLev[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
static float lev(uint8_t code) { return (code & 8 ? -1.f : 1.f) * kLev[code & 7]; }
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
    void merge(const Err &o) { maxabs = std::max(maxabs, o.maxabs), maxref = std::max(maxref, o.maxref), num += o.num, den += o.den; }
    double rel_max() const { return maxabs / (maxref + 1e-30); }
    double rel_rms() const { return std::sqrt(num / (den + 1e-30)); }
};

// ------------------------------------------------------------------------------------------------ natural NVFP4 matrix
struct Nat {
    int m = 0, n = 0;
    std::vector<uint8_t> packed, scale;  // [m][n/2], [m][n/16]
    float g = 1;
    uint8_t code(int r, int c) const { return (packed[size_t(r) * (n / 2) + c / 2] >> (4 * (c & 1))) & 15; }
    float sc(int r, int c) const { return g_e4[scale[size_t(r) * (n / 16) + c / 16]]; }
    float deq(int r, int c, int order) const { return order ? lev(code(r, c)) * (sc(r, c) * g) : (lev(code(r, c)) * sc(r, c)) * g; }
};
// edge: 0 none, 1 scale edge values / zero rows / saturated codes sprinkled in
static Nat gen_nat(int m, int n, uint32_t seed, int edge, float g = 3e-4f) {
    Nat t;
    t.m = m, t.n = n, t.g = g;
    t.packed.resize(size_t(m) * n / 2);
    t.scale.resize(size_t(m) * n / 16);
    std::mt19937 rng(seed);
    // code distribution of a rounded gaussian block: mostly small magnitudes, one 6 per window
    static const uint8_t mags[16] = {0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 0, 3};
    for (auto &b : t.packed) {
        const uint32_t r = rng();
        const uint8_t lo = mags[r & 15] | ((r >> 4) & 8), hi = mags[(r >> 8) & 15] | ((r >> 12) & 8);
        b = uint8_t(lo | (hi << 4));
    }
    for (auto &s : t.scale) s = uint8_t(0x28 + rng() % 0x30);  // 2^-2 .. 2^3.9
    if (edge) {
        const uint8_t edges[] = {0x7e, 0x00, 0x01, 0x07, 0x08, 0x7d, 0x78};  // 448, 0, min subnormal, max subnormal, min normal, 416, 256
        for (int i = 0; i < m * (n / 16) / 7 + 1; ++i) t.scale[rng() % t.scale.size()] = edges[rng() % 7];
        for (int i = 0; i < std::max(1, m / 16); ++i) {  // all-zero rows (codes +0 / -0), saturated rows (+-6 with scale 448)
            const int r = int(rng() % m), kind = int(rng() % 3);
            for (int c = 0; c < n / 2; ++c) t.packed[size_t(r) * (n / 2) + c] = kind == 0 ? 0x00 : (kind == 1 ? 0x80 : (c & 1 ? 0x7f : 0xf7));
            if (kind == 2)
                for (int c = 0; c < n / 16; ++c) t.scale[size_t(r) * (n / 16) + c] = 0x7e;
        }
    }
    return t;
}
struct Q4n {
    std::vector<uint8_t> w, c;
};
static Q4n repack(const Nat &t, int r0 = 0, int rows = -1, int c0 = 0, int cols = -1) {
    if (rows < 0) rows = t.m;
    if (cols < 0) cols = t.n;
    Q4n q;
    q.w.resize(size_t(rows) * cols / 2);
    q.c.resize(size_t(rows) * cols / 16);
    q4::nvfp4_repack_codes(t.packed.data() + size_t(r0) * (t.n / 2), size_t(t.n / 2), c0, rows, cols, q.w.data());
    q4::nvfp4_repack_scales(t.scale.data() + size_t(r0) * (t.n / 16), size_t(t.n / 16), c0 / 16, rows, cols, q.c.data());
    return q;
}

// GPU dequant of the q4n layout == host decode of the natural layout, both multiplication orders, bit for bit
static long test_dequant(const Nat &t, const char *what, int r0 = 0, int rows = -1, int c0 = 0, int cols = -1, const float *ref1 = nullptr) {
    if (rows < 0) rows = t.m;
    if (cols < 0) cols = t.n;
    const Q4n q = repack(t, r0, rows, c0, cols);
    long bad_layout = 0;
    for (int r = 0; r < rows; r += std::max(1, rows / 61))
        for (int c = 0; c < cols; ++c)
            bad_layout += q4::q4n_code(q.w.data(), cols, r, c) != t.code(r0 + r, c0 + c) ||
                          q4::q4n_scale(q.c.data(), cols, r, c) != t.scale[size_t(r0 + r) * (t.n / 16) + (c0 + c) / 16];
    CHECK(bad_layout == 0, "%s: q4n layout lookups differ from the natural layout (%ld)", what, bad_layout);
    DeviceBuffer<uint8_t> dw, dc;
    dw.upload(q.w);
    dc.upload(q.c);
    DeviceBuffer<float> out{size_t(rows) * cols};
    long bad_total = 0;
    for (int order = 0; order < 2; ++order) {
        q4n_dequant(dw.data(), dc.data(), t.g, rows, cols, out.data(), order, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        const auto o = out.download();
        std::atomic<long> bad{0};
        parfor(rows, [&](long r) {
            long b = 0;
            for (int c = 0; c < cols; ++c) {
                const float ref = (order == 1 && ref1) ? ref1[size_t(r) * cols + c] : t.deq(r0 + int(r), c0 + c, order);
                b += std::memcmp(&ref, &o[size_t(r) * cols + c], 4) != 0 && !(ref == 0.f && o[size_t(r) * cols + c] == 0.f);
            }
            bad += b;
        });
        CHECK(bad == 0, "%s: GPU dequant order %d differs from the %s in %ld of %ld values", what, order, (order == 1 && ref1) ? "python reference" : "host decode",
              bad.load(), long(rows) * cols);
        bad_total += bad;
    }
    std::printf("dequant %-44s [%d x %d]%s: bit-exact (%ld mismatches)\n", what, rows, cols, ref1 ? " vs nvfp4_ref.py" : "", bad_total);
    return bad_total;
}

// ------------------------------------------------------------------------------------------------ experts
struct HostN {  // natural NVFP4 experts
    int E = 0, Il = 0;
    std::vector<Nat> gate, up, down;
};
struct DevN {
    DeviceBuffer<uint8_t> wgu, wd, cgu, cd;
    DeviceBuffer<float> sgu, sd;
    Q4Experts view(int E, int Il) const {
        Q4Experts q;
        q.wgu = wgu.data(), q.wd = wd.data(), q.cgu = cgu.data(), q.cd = cd.data(), q.sgu = sgu.data(), q.sd = sd.data();
        q.E = E, q.Il = Il, q.fmt = Q4_FMT_NVFP4;
        return q;
    }
};
static HostN gen_n(int E, int Il, uint32_t seed, int edge) {
    HostN h;
    h.E = E, h.Il = Il;
    h.gate.resize(size_t(E)), h.up.resize(size_t(E)), h.down.resize(size_t(E));
    parfor(E, [&](long e) {
        h.gate[size_t(e)] = gen_nat(Il, 2048, seed + uint32_t(e) * 3, edge, 2.5e-4f * (1.f + float(e % 3)));
        h.up[size_t(e)] = gen_nat(Il, 2048, seed + uint32_t(e) * 3 + 1, edge, 3.5e-4f);
        h.down[size_t(e)] = gen_nat(2048, Il, seed + uint32_t(e) * 3 + 2, edge, 3e-4f * (1.f + float(e % 2)));
    });
    return h;
}
static void upload_n(DevN &d, const HostN &h) {
    const int E = h.E, Il = h.Il;
    const size_t wg1 = size_t(Il) * 1024, cg1 = size_t(Il) * 128, wd1 = size_t(2048) * (Il / 2), cd1 = size_t(2048) * (Il / 16);
    std::vector<uint8_t> wgu(size_t(E) * 2 * wg1), cgu(size_t(E) * 2 * cg1), wd(size_t(E) * wd1), cd(size_t(E) * cd1);
    std::vector<float> sgu(size_t(E) * 2), sd(size_t(E) + 0);
    parfor(E, [&](long e) {
        const Q4n g = repack(h.gate[size_t(e)]), u = repack(h.up[size_t(e)]), dn = repack(h.down[size_t(e)]);
        std::memcpy(&wgu[size_t(e) * 2 * wg1], g.w.data(), wg1);
        std::memcpy(&wgu[size_t(e) * 2 * wg1 + wg1], u.w.data(), wg1);
        std::memcpy(&cgu[size_t(e) * 2 * cg1], g.c.data(), cg1);
        std::memcpy(&cgu[size_t(e) * 2 * cg1 + cg1], u.c.data(), cg1);
        std::memcpy(&wd[size_t(e) * wd1], dn.w.data(), wd1);
        std::memcpy(&cd[size_t(e) * cd1], dn.c.data(), cd1);
        sgu[size_t(e) * 2] = h.gate[size_t(e)].g, sgu[size_t(e) * 2 + 1] = h.up[size_t(e)].g, sd[size_t(e)] = h.down[size_t(e)].g;
    });
    d.wgu.upload(wgu), d.cgu.upload(cgu), d.wd.upload(wd), d.cd.upload(cd), d.sgu.upload(sgu), d.sd.upload(sd);
}
struct HostF {  // FP8 experts (shared expert / FP8 routed twin for the bit-identity check)
    std::vector<uint8_t> wgu, wd;
    std::vector<float> sgu, sd;
};
struct DevF {
    DeviceBuffer<uint8_t> wgu, wd;
    DeviceBuffer<float> sgu, sd;
    Q4Experts view(int E, int Il) const { return Q4Experts{wgu.data(), wd.data(), sgu.data(), sd.data(), E, Il}; }
};
static void gen_f(HostF &h, DevF &d, int E, int Il, uint32_t seed) {
    std::mt19937 rng(seed);
    h.wgu.resize(size_t(E) * 2 * Il * 2048), h.wd.resize(size_t(E) * 2048 * Il);
    h.sgu.resize(size_t(E) * 2 * Il / 128 * 16), h.sd.resize(size_t(E) * 16 * (Il / 128));
    std::normal_distribution<float> nd(0.f, 120.f);
    for (auto &b : h.wgu) b = e4m3_enc(std::min(448.f, std::max(-448.f, nd(rng))));
    for (auto &b : h.wd) b = e4m3_enc(std::min(448.f, std::max(-448.f, nd(rng))));
    for (auto &s : h.sgu) s = 1.5e-4f * (0.7f + float(rng() % 100) / 150.f);
    for (auto &s : h.sd) s = 1.5e-4f * (0.7f + float(rng() % 100) / 150.f);
    d.wgu.upload(h.wgu), d.wd.upload(h.wd), d.sgu.upload(h.sgu), d.sd.upload(h.sd);
}
// sum_kb xs[kb] * sum_window sf * sum_k e4m3(x) * level   (pre: round_e4m3(level * sf / 8) * 8)
static double ndot(const uint8_t *x, const float *xs, const Nat &w, int row, bool pre, double *mag = nullptr) {
    double a = 0, am = 0;
    for (int kb = 0; kb < w.n / 128; ++kb) {
        double s = 0;
        for (int q = 0; q < 8; ++q) {
            const double sf = w.sc(row, kb * 128 + q * 16);
            double sw = 0;
            for (int k = 0; k < 16; ++k) {
                const int col = kb * 128 + q * 16 + k;
                const double lv = lev(w.code(row, col));
                sw += double(g_e4[x[col]]) * (pre ? round_e4m3(lv * sf / 8.0) * 8.0 : lv);
                am += std::fabs(double(g_e4[x[col]]) * lv * sf * double(xs[kb]));
            }
            s += pre ? sw : sw * sf;
        }
        a += s * double(xs[kb]);
    }
    if (mag) *mag = am * double(w.g);
    return a * double(w.g);
}
static double qdot(const uint8_t *x, const float *xs, const uint8_t *w, const float *ws, int K, double *mag = nullptr) {
    double a = 0, am = 0;
    for (int kb = 0; kb < K / 128; ++kb) {
        double s = 0, sm = 0;
        for (int k = 0; k < 128; ++k) {
            const double v = double(g_e4[x[kb * 128 + k]]) * double(g_e4[w[kb * 128 + k]]);
            s += v, sm += std::fabs(v);
        }
        a += s * double(xs[kb]) * double(ws[kb]);
        am += sm * double(xs[kb]) * double(ws[kb]);
    }
    if (mag) *mag = am;
    return a;
}
static double silu_d(double x) { return x / (1.0 + std::exp(-x)); }

// mode: 0 small (down unfused), 1 small (down with fused quantisation), 2 big exact, 3 big prescaled
static void test_moe(int T, int E, int Il, int mode, const HostN &hn, const DevN &dn, const HostF &hs_, const DevF &ds, const DevF &dtwin,
                     std::mt19937 &rng) {
    const int slots = 9, P = T * slots, m = 272;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x(size_t(T) * 2048), rw(size_t(m) * 2048, 0);
    for (auto &v : x) v = f2bf(nd(rng) * 1.5f);
    for (size_t i = 0; i < size_t(E + 1) * 2048; ++i) rw[i] = f2bf(nd(rng) * 0.05f);
    DeviceBuffer<uint16_t> dx, drw;
    dx.upload(x), drw.upload(rw);
    const bool big = mode >= 2, pre = mode == 3;
    const int mt = T <= 16 ? 1 : (T <= 32 ? 2 : 4), tm = big ? 128 : 16 * mt;
    DeviceBuffer<uint8_t> x8{size_t(T) * 2048}, h8{size_t(P) * Il};
    DeviceBuffer<float> xs{size_t(T) * 16}, logits{size_t(T) * m}, wgt{size_t(P)}, hs{size_t(P) * Il / 128};
    DeviceBuffer<int> idx{size_t(P)};
    DeviceBuffer<uint16_t> h{size_t(P) * Il}, y{size_t(P) * 2048}, hf{size_t(P) * Il}, yf{size_t(P) * 2048}, out{size_t(T) * 2048}, out2{size_t(T) * 2048};
    DeviceBuffer<char> pw{q4_moe_plan_bytes(T, slots, E + 1, tm)};
    Q4MoePlan pl;
    q4_moe_plan_layout(pl, pw.data(), T, slots, E + 1, tm);
    const Q4Experts qr = dn.view(E, Il), qs = ds.view(1, Il), qtw = dtwin.view(E, Il);
    q_act_quant(dx.data(), 2048, T, 2048, x8.data(), xs.data(), nullptr);
    q4_router_logits(dx.data(), 2048, T, drw.data(), m, logits.data(), nullptr);
    q4_router_topk(logits.data(), m, E, T, slots, 0, 0, idx.data(), wgt.data(), nullptr);
    q4_moe_plan(idx.data(), pl, nullptr);
    HIP_CHECK(hipMemsetAsync(h.data(), 0xFF, size_t(P) * Il * 2, nullptr));
    HIP_CHECK(hipMemsetAsync(y.data(), 0xFF, size_t(P) * 2048 * 2, nullptr));
    if (big) {
        q4n_gateup_big(qr, qs, x8.data(), xs.data(), pl, slots, h.data(), nullptr, pre);
        q_act_quant(h.data(), Il, P, Il, h8.data(), hs.data(), nullptr);
        q4n_down_big(qr, qs, h8.data(), hs.data(), pl, y.data(), nullptr, pre);
        // FP8 twin with the same plan and the same quantised h: shared rows must be bit-identical
        q4_gateup_big(qtw, qs, x8.data(), xs.data(), pl, slots, hf.data(), nullptr);
        q4_down_big(qtw, qs, h8.data(), hs.data(), pl, yf.data(), nullptr);
    } else {
        q4_gateup_small(qr, qs, x8.data(), xs.data(), pl, slots, mt, h.data(), nullptr);  // dispatches on fmt
        q_act_quant(h.data(), Il, P, Il, h8.data(), hs.data(), nullptr);
        if (mode == 1) q4_down_small_fq(qr, qs, h.data(), pl, mt, y.data(), nullptr);
        else q4_down_small(qr, qs, h8.data(), hs.data(), pl, mt, y.data(), nullptr);
        q4_gateup_small(qtw, qs, x8.data(), xs.data(), pl, slots, mt, hf.data(), nullptr);
        q4_down_small(qtw, qs, h8.data(), hs.data(), pl, mt, yf.data(), nullptr);
    }
    q4_moe_combine(y.data(), wgt.data(), slots, T, out.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    auto X8 = x8.download();
    auto XS = xs.download();
    auto WGT = wgt.download();
    auto Hh = h.download(), Hf = hf.download();
    auto H8 = h8.download();
    auto HS = hs.download();
    auto Y = y.download(), Yf = yf.download();
    auto o1 = out.download();
    std::vector<int> perm(size_t(P) + 0), offs(size_t(E) + 2);
    HIP_CHECK(hipMemcpy(perm.data(), pl.perm, size_t(P) * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(offs.data(), pl.offs, size_t(E + 2) * 4, hipMemcpyDeviceToHost));
    // library entry point (auto dispatch): same bits as the manual pipeline when it takes the same kernels
    const bool env_pre = std::getenv("QWEN4_NVFP4_PRE") && std::getenv("QWEN4_NVFP4_PRE")[0] == '1';
    if (mode == 0 ? mt == 4 : mode == 1 ? mt <= 2 : pre == env_pre) {
        Q4MoeWeights mw;
        mw.router = drw.data(), mw.router_rows = m, mw.E_global = E, mw.routed = qr, mw.shared = qs;
        DeviceBuffer<char> ws{q4_moe_workspace_bytes(T, E, Il, true)};
        q4_moe_forward(mw, dx.data(), T, ws.data(), out2.data(), big ? 2 : 1, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto o2 = out2.download();
        CHECK(std::memcmp(o1.data(), o2.data(), o1.size() * 2) == 0, "nvfp4 moe T %d mode %d: q4_moe_forward != manual pipeline", T, mode);
    }
    if (!big) {  // 8- and 16-wave decode gate|up: same bits for every row
        DeviceBuffer<uint16_t> h8w{size_t(P) * Il}, h16w{size_t(P) * Il};
        q4n_gateup_small(qr, qs, x8.data(), xs.data(), pl, slots, mt, h8w.data(), nullptr, 8);
        q4n_gateup_small(qr, qs, x8.data(), xs.data(), pl, slots, mt, h16w.data(), nullptr, 16);
        HIP_CHECK(hipDeviceSynchronize());
        auto a = h8w.download(), b = h16w.download();
        long nd = 0;
        for (int pos = 0; pos < offs[size_t(E) + 1]; ++pos) nd += std::memcmp(&a[size_t(pos) * Il], &b[size_t(pos) * Il], size_t(Il) * 2) != 0;
        CHECK(nd == 0, "nvfp4 moe T %d: %ld rows of the 16-wave gate|up differ from the 8-wave kernel", T, nd);
    }
    // shared-expert rows: bit-identical to the FP8 kernels
    long sh_bad = 0;
    for (int pos = offs[size_t(E)]; pos < offs[size_t(E) + 1]; ++pos) {
        sh_bad += std::memcmp(&Hh[size_t(pos) * Il], &Hf[size_t(pos) * Il], size_t(Il) * 2) != 0;
        const int pair = perm[size_t(pos)];
        if (mode != 1) sh_bad += std::memcmp(&Y[size_t(pair) * 2048], &Yf[size_t(pair) * 2048], 4096) != 0;
    }
    CHECK(offs[size_t(E) + 1] - offs[size_t(E)] == T, "shared expert rows %d != T", offs[size_t(E) + 1] - offs[size_t(E)]);
    CHECK(sh_bad == 0, "nvfp4 moe T %d mode %d: %ld shared-expert rows differ from the FP8 kernels", T, mode, sh_bad);
    std::vector<int> rows;
    if (P <= 700)
        for (int i = 0; i < P; ++i) rows.push_back(i);
    else {
        for (int i = 0; i < 400; ++i) rows.push_back(int(rng() % P));
        for (int e = 0; e < E; ++e)  // last row of every expert (partial tiles)
            if (offs[size_t(e) + 1] > offs[size_t(e)]) rows.push_back(offs[size_t(e) + 1] - 1);
    }
    std::vector<int> row_e(size_t(P) + 0);
    for (int e = 0; e <= E; ++e)
        for (int i = offs[size_t(e)]; i < offs[size_t(e) + 1]; ++i) row_e[size_t(i)] = e;
    std::vector<Err> eg(rows.size()), ed(rows.size());
    std::atomic<long> ulp_g{0}, ulp_d{0}, ng{0}, ndn{0};
    parfor(long(rows.size()), [&](long ri) {
        const int pos = rows[size_t(ri)], e = row_e[size_t(pos)], pair = perm[size_t(pos)], tok = pair / slots;
        const uint8_t *xr = &X8[size_t(tok) * 2048];
        const float *xsr = &XS[size_t(tok) * 16];
        long bg = 0, bd = 0;
        for (int f = 0; f < Il; ++f) {
            double g, u, mg, mu;
            if (e < E) g = ndot(xr, xsr, hn.gate[size_t(e)], f, pre, &mg), u = ndot(xr, xsr, hn.up[size_t(e)], f, pre, &mu);
            else g = qdot(xr, xsr, &hs_.wgu[size_t(f) * 2048], &hs_.sgu[size_t(f / 128) * 16], 2048, &mg),
                 u = qdot(xr, xsr, &hs_.wgu[size_t(Il + f) * 2048], &hs_.sgu[size_t((Il + f) / 128) * 16], 2048, &mu);
            const double ref = rbf(silu_d(rbf(g)) * rbf(u)), got = bf2f(Hh[size_t(pos) * Il + f]);
            eg[size_t(ri)].add(got, ref);
            // per value: the fp32 sums carry ~1e-6 of sum|terms| (cancellation) and round to bf16 before the silu (which amplifies
            // an ulp of a negative g): accept the range of silu(g') * u' over g' / u' within that error, +-1% of the result
            const double dg = std::fabs(g) / 128.0 + 4e-6 * mg, du = std::fabs(u) / 128.0 + 4e-6 * mu;
            double lo = ref, hi = ref;
            for (int a = -4; a <= 4; ++a)
                for (int b = -1; b <= 1; ++b) {
                    const double v = silu_d(g + dg * a / 4.0) * (u + du * b);
                    lo = std::min(lo, v), hi = std::max(hi, v);
                }
            const double tol = std::max(std::fabs(lo), std::fabs(hi)) / 100.0 + 1e-30;
            bg += got < lo - tol || got > hi + tol;
        }
        for (int j = 0; j < 2048; ++j) {
            double v;
            if (mode == 1 && e < E) {  // fused quantisation: same arithmetic as q_act_quant -> use the separately quantised h
                v = ndot(&H8[size_t(pos) * Il], &HS[size_t(pos) * (Il / 128)], hn.down[size_t(e)], j, false);
            } else if (e < E) v = ndot(&H8[size_t(pos) * Il], &HS[size_t(pos) * (Il / 128)], hn.down[size_t(e)], j, pre);
            else v = qdot(&H8[size_t(pos) * Il], &HS[size_t(pos) * (Il / 128)], &hs_.wd[size_t(j) * Il], &hs_.sd[size_t(j / 128) * (Il / 128)], Il);
            const double ref = rbf(v), got = bf2f(Y[size_t(pair) * 2048 + j]);
            ed[size_t(ri)].add(got, ref);
            bd += std::fabs(got - ref) > 0.01 * std::fabs(ref) + 2e-5;
        }
        ulp_g += bg, ulp_d += bd, ng += Il, ndn += 2048;
    });
    Err g1, d1;
    for (size_t i = 0; i < rows.size(); ++i) g1.merge(eg[i]), d1.merge(ed[i]);
    CHECK(g1.rel_max() < 5e-3 && g1.rel_rms() < 2e-3, "nvfp4 moe T %d mode %d: gate/up err max %.3g rms %.3g", T, mode, g1.rel_max(), g1.rel_rms());
    CHECK(d1.rel_max() < 5e-3 && d1.rel_rms() < 2e-3, "nvfp4 moe T %d mode %d: down err max %.3g rms %.3g", T, mode, d1.rel_max(), d1.rel_rms());
    CHECK(ulp_g == 0 && ulp_d == 0, "nvfp4 moe T %d mode %d: %ld gate|up values outside the rounding range / %ld down values off by more than 1%%", T, mode, ulp_g.load(), ulp_d.load());
    Err cb;
    for (int t = 0; t < std::min(T, 128); ++t)
        for (int j = 0; j < 2048; ++j) {
            double a = 0;
            for (int k = 0; k < slots; ++k) a += double(WGT[size_t(t) * slots + k]) * bf2f(Y[(size_t(t) * slots + k) * 2048 + j]);
            cb.add(bf2f(o1[size_t(t) * 2048 + j]), rbf(a));
        }
    CHECK(cb.rel_max() < 6e-3, "nvfp4 moe T %d: combine err %.3g", T, cb.rel_max());
    static const char *mn[] = {"small", "small+fq", "big exact", "big prescaled"};
    std::printf("nvfp4 moe T %4d E %3d Il %3d %-13s: gate|up err %.2e (rms %.1e), down err %.2e (rms %.1e) over %zu rows, combine %.2e, shared rows == FP8 kernels\n",
                T, E, Il, mn[mode], g1.rel_max(), g1.rel_rms(), d1.rel_max(), d1.rel_rms(), rows.size(), cb.rel_max());
}

// per-token bits do not depend on the batch (T = 8 vs the first 8 tokens of T = 48: MT 1 vs 4 tiles)
static void test_invariance(const DevN &dn, const DevF &ds, int E, int Il, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int m = 272;
    std::vector<uint16_t> x(size_t(48) * 2048), rw(size_t(m) * 2048, 0);
    for (auto &v : x) v = f2bf(nd(rng) * 1.5f);
    for (size_t i = 0; i < size_t(E + 1) * 2048; ++i) rw[i] = f2bf(nd(rng) * 0.05f);
    DeviceBuffer<uint16_t> dx, drw;
    dx.upload(x), drw.upload(rw);
    Q4MoeWeights mw;
    mw.router = drw.data(), mw.router_rows = m, mw.E_global = E, mw.routed = dn.view(E, Il), mw.shared = ds.view(1, Il);
    std::vector<uint16_t> ref;
    for (int T : {8, 48, 24}) {
        DeviceBuffer<char> ws{q4_moe_workspace_bytes(T, E, Il, true)};
        DeviceBuffer<uint16_t> out{size_t(T) * 2048};
        q4_moe_forward(mw, dx.data(), T, ws.data(), out.data(), 1, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto o = out.download();
        if (ref.empty()) ref = o;
        else CHECK(std::memcmp(ref.data(), o.data(), size_t(8) * 2048 * 2) == 0, "nvfp4 moe: tokens 0..7 differ between T 8 and T %d", T);
    }
    std::printf("nvfp4 moe invariance: tokens 0..7 bit-identical for T = 8 / 24 / 48 (16 / 32 / 64-row tiles, fused / unfused down quantisation)\n");
}

// One arithmetic per token and kernel family (exact mode): a token gets the same bits whatever else is in the pass and whatever tile shape runs.
// Manual pipeline: kind 0 small (mt from T, fused down quantisation up to 32 rows), 1 big with tm rows.
static std::vector<uint16_t> moe_manual(const Q4MoeWeights &mw, const DeviceBuffer<uint16_t> &dx, int T, int kind, int tm, int Il, int pre = 0) {
    const int slots = 9, P = T * slots, E = mw.routed.E;
    const int mt = T <= 16 ? 1 : (T <= 32 ? 2 : 4);
    if (kind == 0) tm = 16 * mt;
    DeviceBuffer<uint8_t> x8{size_t(T) * 2048}, h8{size_t(P) * Il};
    DeviceBuffer<float> xs{size_t(T) * 16}, logits{size_t(T) * 272}, wgt{size_t(P)}, hs{size_t(P) * Il / 128};
    DeviceBuffer<int> idx{size_t(P)};
    DeviceBuffer<uint16_t> h{size_t(P) * Il}, y{size_t(P) * 2048}, out{size_t(T) * 2048};
    DeviceBuffer<char> pw{q4_moe_plan_bytes(T, slots, E + 1, 16)};
    Q4MoePlan pl;
    q4_moe_plan_layout(pl, pw.data(), T, slots, E + 1, tm);
    q_act_quant(dx.data(), 2048, T, 2048, x8.data(), xs.data(), nullptr);
    q4_router_logits(dx.data(), 2048, T, mw.router, mw.router_rows, logits.data(), nullptr);
    q4_route_plan(logits.data(), mw.router_rows, E, slots, 0, 0, idx.data(), wgt.data(), pl, nullptr);
    if (kind == 1) {
        q4n_gateup_big(mw.routed, mw.shared, x8.data(), xs.data(), pl, slots, h.data(), nullptr, pre);
        q_act_quant(h.data(), Il, P, Il, h8.data(), hs.data(), nullptr);
        q4n_down_big(mw.routed, mw.shared, h8.data(), hs.data(), pl, y.data(), nullptr, pre);
    } else {
        q4n_gateup_small(mw.routed, mw.shared, x8.data(), xs.data(), pl, slots, mt, h.data(), nullptr);
        if (mt <= 2) q4n_down_small_fq(mw.routed, mw.shared, h.data(), pl, mt, y.data(), nullptr);
        else {
            q_act_quant(h.data(), Il, P, Il, h8.data(), hs.data(), nullptr);
            q4n_down_small(mw.routed, mw.shared, h8.data(), hs.data(), pl, mt, y.data(), nullptr);
        }
    }
    q4_moe_combine(y.data(), wgt.data(), slots, T, out.data(), nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    return out.download();
}
static void test_invariance_all(const DevN &dn, const DevF &ds, int E, int Il, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int m = 272, TMAX = 1100, NREF = 8;
    std::vector<uint16_t> x(size_t(TMAX) * 2048), rw(size_t(m) * 2048, 0);
    for (auto &v : x) v = f2bf(nd(rng) * 1.5f);
    for (size_t i = 0; i < size_t(E + 1) * 2048; ++i) rw[i] = f2bf(nd(rng) * 0.05f);
    DeviceBuffer<uint16_t> dx, drw;
    dx.upload(x), drw.upload(rw);
    Q4MoeWeights mw;
    mw.router = drw.data(), mw.router_rows = m, mw.E_global = E, mw.routed = dn.view(E, Il), mw.shared = ds.view(1, Il);
    // decode-shaped kernels (16 / 32 / 64-row tiles) agree with each other, prefill-shaped ones (32 / 64 / 128-row tiles) with each
    // other; the two families sum the K blocks in different orders (decode: 8-wave K split, prefill: sequential)
    const auto ref = moe_manual(mw, dx, NREF, 0, 0, Il), refb = moe_manual(mw, dx, NREF, 1, 128, Il);
    int n = 0;
    for (int T : {8, 9, 16, 17, 33, 64, 300, TMAX})
        for (int kind = 0; kind < 2; ++kind)
            for (int tm : {16, 32, 64, 128}) {
                if (kind == 0 && tm != 32) continue;
                auto o = moe_manual(mw, dx, T, kind, tm, Il);
                CHECK(std::memcmp((kind ? refb : ref).data(), o.data(), size_t(NREF) * 2048 * 2) == 0, "nvfp4 moe invariance Il %d: tokens 0..7 of T %d (%s, tm %d) differ from T 8",
                      Il, T, kind ? "big" : "small", kind ? tm : 16 * (T <= 16 ? 1 : (T <= 32 ? 2 : 4)));
                ++n;
            }
    {  // prescaled prefill kernels: one arithmetic too
        const auto refp = moe_manual(mw, dx, NREF, 1, 128, Il, 1);
        for (int T : {8, 33, 300, TMAX})
            for (int tm : {16, 32, 64, 128}) {
                auto o = moe_manual(mw, dx, T, 1, tm, Il, 1);
                CHECK(std::memcmp(refp.data(), o.data(), size_t(NREF) * 2048 * 2) == 0, "nvfp4 moe invariance Il %d: prescaled tokens 0..7 of T %d tm %d differ", Il, T, tm);
                ++n;
            }
    }
    {  // fused router (T <= 16) vs router GEMM: same logits (QWEN4_ROUTER_INV default)
        if (!(std::getenv("QWEN4_ROUTER_INV") && std::getenv("QWEN4_ROUTER_INV")[0] == '0')) {
            const int T = 13, slots = 9, P = T * slots;
            DeviceBuffer<float> l1{size_t(T) * m}, l2{size_t(T) * m}, wg{size_t(P)};
            DeviceBuffer<int> id{size_t(P)};
            DeviceBuffer<char> pw{q4_moe_plan_bytes(T, slots, E + 1, 16)};
            Q4MoePlan pl;
            q4_moe_plan_layout(pl, pw.data(), T, slots, E + 1, 16);
            q4_router_fused(dx.data(), 2048, drw.data(), m, l1.data(), E, slots, 0, 0, id.data(), wg.data(), pl, nullptr);
            q4_router_logits(dx.data(), 2048, T, drw.data(), m, l2.data(), nullptr);
            HIP_CHECK(hipDeviceSynchronize());
            auto a = l1.download(), b = l2.download();
            CHECK(std::memcmp(a.data(), b.data(), a.size() * 4) == 0, "fused router logits differ from the router GEMM");
            ++n;
        }
    }
    for (int path : {0, 1, 2, 3}) {  // library entry point (exact unless QWEN4_NVFP4_PRE is set: then the big kernels are prescaled)
        if (path >= 2 && std::getenv("QWEN4_NVFP4_PRE") && std::getenv("QWEN4_NVFP4_PRE")[0] == '1') continue;
        for (int T : {8, 40, 300}) {
            DeviceBuffer<char> ws{q4_moe_workspace_bytes(T, E, Il, true)};
            DeviceBuffer<uint16_t> out{size_t(T) * 2048};
            q4_moe_forward(mw, dx.data(), T, ws.data(), out.data(), path, nullptr);
            HIP_CHECK(hipDeviceSynchronize());
            auto o = out.download();
            // path 1 and 0 (T < Q4_MOE_BIG_MIN): decode kernels; 2 and 3 (NVFP4 prefill pass): prefill kernels at every T
            CHECK(std::memcmp((path >= 2 ? refb : ref).data(), o.data(), size_t(NREF) * 2048 * 2) == 0, "nvfp4 moe invariance Il %d: q4_moe_forward path %d T %d differs", Il, path, T);
            ++n;
        }
    }
    std::printf("nvfp4 moe invariance Il %d: tokens 0..7 bit-identical in %d runs (T 8 .. %d; decode kernels 16/32/64-row tiles, prefill kernels 16/32/64/128-row tiles (register-direct and LDS), q4_moe_forward paths 0-3)\n",
                Il, n, TMAX);
}

static std::vector<uint8_t> slurp(const std::string &p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
// DIR/list.txt: lines "name m n" with name.packed / name.scale / name.global / name.ref (f32 [m][n], nvfp4_ref.py dequant)
static void test_ref_dir(const std::string &dir) {
    std::ifstream lf(dir + "/list.txt");
    if (!lf) throw std::runtime_error("no list.txt in " + dir);
    std::string name;
    int m, n, cnt = 0;
    while (lf >> name >> m >> n) {
        Nat t;
        t.m = m, t.n = n;
        t.packed = slurp(dir + "/" + name + ".packed");
        t.scale = slurp(dir + "/" + name + ".scale");
        const auto g = slurp(dir + "/" + name + ".global"), rf = slurp(dir + "/" + name + ".ref");
        CHECK(t.packed.size() == size_t(m) * n / 2 && t.scale.size() == size_t(m) * n / 16 && g.size() == 4 && rf.size() == size_t(m) * n * 4,
              "%s: dump sizes do not match [%d x %d]", name.c_str(), m, n);
        std::memcpy(&t.g, g.data(), 4);
        test_dequant(t, name.c_str(), 0, -1, 0, -1, reinterpret_cast<const float *>(rf.data()));
        ++cnt;
    }
    CHECK(cnt > 0, "empty list.txt");
}
// pack_experts_nvfp4 of a checkpoint directory: every TP shard of every expert vs the host decode of the checkpoint tensors
static void test_ckpt(const std::string &dir, int E, int layer) {
    q4::Checkpoint ck = q4::Checkpoint::open(dir);
    q4::Config c;
    c.experts = E, c.hidden = 2048, c.moe_inter = 512;
    CHECK(q4::expert_format(ck, layer, false) == q4::ExpertFormat::NVFP4, "%s layer %d: experts not detected as NVFP4", dir.c_str(), layer);
    const std::string base = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
    auto nat = [&](const std::string &mod, int m, int n) {
        Nat t;
        t.m = m, t.n = n;
        const q4::TensorInfo *p = ck.find(mod + ".weight_packed"), *g = ck.find(mod + ".weight_global_scale");
        if (!p) p = ck.find(mod + ".weight"), g = ck.find(mod + ".weight_scale_2");
        const q4::TensorInfo *s = ck.find(mod + ".weight_scale");
        t.packed.assign(ck.data(*p), ck.data(*p) + p->nbytes());
        t.scale.assign(ck.data(*s), ck.data(*s) + s->nbytes());
        std::memcpy(&t.g, ck.data(*g), 4);
        return t;
    };
    long bad = 0, vals = 0;
    for (int tp : {1, 2})
        for (int rank = 0; rank < tp; ++rank) {
            const q4::ExpertPackNvfp4 pk = q4::pack_experts_nvfp4(ck, c, layer, false, rank, tp, 8);
            const int F = pk.F;
            DeviceBuffer<uint8_t> blob;
            blob.upload(pk.blob);
            DeviceBuffer<float> out{size_t(2048) * 2048};
            for (int e = 0; e < E; e += std::max(1, E / 6)) {
                const std::string n = base + std::to_string(e) + ".";
                const Nat mats[3] = {nat(n + "gate_proj", 512, 2048), nat(n + "up_proj", 512, 2048), nat(n + "down_proj", 2048, 512)};
                for (int k = 0; k < 3; ++k) {
                    const bool dn = k == 2;
                    const int rows = dn ? 2048 : F, cols = dn ? F : 2048, r0 = dn ? 0 : rank * F, c0 = dn ? rank * F : 0;
                    const uint8_t *b = blob.data();
                    const uint8_t *w = dn ? b + pk.w2_off + size_t(e) * pk.w2_stride : b + pk.w13_off + size_t(e) * pk.w13_stride + (k == 1 ? pk.w13_stride / 2 : 0);
                    const uint8_t *cc = dn ? b + pk.c2_off + size_t(e) * pk.c2_stride : b + pk.c13_off + size_t(e) * pk.c13_stride + (k == 1 ? pk.c13_stride / 2 : 0);
                    float g;
                    std::memcpy(&g, pk.blob.data() + (dn ? pk.g2_off + size_t(e) * 4 : pk.g13_off + size_t(e) * 8 + (k == 1 ? 4 : 0)), 4);
                    bad += g != mats[k].g;
                    q4n_dequant(w, cc, g, rows, cols, out.data(), 0, nullptr);
                    HIP_CHECK(hipDeviceSynchronize());
                    const auto o = out.download();
                    for (int r = 0; r < rows; ++r)
                        for (int col = 0; col < cols; ++col) {
                            const float ref = mats[k].deq(r0 + r, c0 + col, 0), got = o[size_t(r) * cols + col];
                            bad += !(ref == got);
                        }
                    vals += long(rows) * cols;
                }
            }
        }
    CHECK(bad == 0, "%s: %ld packed / dequantised values differ from the checkpoint", dir.c_str(), bad);
    std::printf("ckpt %s layer %d: pack_experts_nvfp4 TP1 + TP2 ranks 0/1, %ld values dequantised on the GPU == checkpoint decode (%ld mismatches)\n", dir.c_str(), layer,
                vals, bad);
}

int main(int argc, char **argv) {
    for (int i = 0; i < 256; ++i) g_e4[i] = (i & 0x7f) == 0x7f ? 0.f : e4m3_dec(uint8_t(i));
    std::string ref_dir, ckpt_dir;
    int ck_e = 4, ck_layer = 0;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ref" && i + 1 < argc) ref_dir = argv[++i];
        else if (a == "--ckpt" && i + 1 < argc) ckpt_dir = argv[++i];
        else if (a == "--experts" && i + 1 < argc) ck_e = std::atoi(argv[++i]);
        else if (a == "--layer" && i + 1 < argc) ck_layer = std::atoi(argv[++i]);
        else if (a == "--quick") quick = true;
    }
    try {
        HIP_CHECK(hipSetDevice(0));
        std::mt19937 rng(1234);
        // ---- dequant: shapes, shards, edge values
        test_dequant(gen_nat(512, 2048, 1, 0), "gate 512x2048 random");
        test_dequant(gen_nat(2048, 512, 2, 1), "down 2048x512 edges (448 / subnormal / 0 / sat)");
        test_dequant(gen_nat(16, 128, 3, 1), "16x128 minimal");
        test_dequant(gen_nat(48, 384, 4, 1), "48x384 (3 K blocks)");
        test_dequant(gen_nat(752, 1152, 5, 1), "752x1152");
        {
            const Nat t = gen_nat(512, 2048, 6, 1);
            test_dequant(t, "gate rows [256, 512) (TP2 rank 1)", 256, 256, 0, 2048);
            const Nat d = gen_nat(2048, 512, 7, 1);
            test_dequant(d, "down columns [256, 512) (TP2 rank 1)", 0, 2048, 256, 256);
            test_dequant(d, "down columns [128, 512) (K = 384)", 0, 2048, 128, 384);
        }
        {  // exhaustive: every code x every valid scale byte
            Nat t;
            t.m = 16, t.n = 128 * 16, t.g = 1.7e-3f;
            t.packed.resize(size_t(16) * t.n / 2), t.scale.resize(size_t(16) * t.n / 16);
            for (int r = 0; r < 16; ++r)
                for (int wdw = 0; wdw < t.n / 16; ++wdw) {
                    const int sb = (r * (t.n / 16) + wdw) % 127;  // 0 .. 0x7e
                    t.scale[size_t(r) * (t.n / 16) + wdw] = uint8_t(sb);
                    for (int k = 0; k < 8; ++k) t.packed[size_t(r) * (t.n / 2) + wdw * 8 + k] = uint8_t((2 * k) | ((2 * k + 1) << 4));
                }
            test_dequant(t, "all 16 codes x all 127 scale bytes");
        }
        if (!ref_dir.empty()) test_ref_dir(ref_dir);
        if (!ckpt_dir.empty()) test_ckpt(ckpt_dir, ck_e, ck_layer);
        // ---- grouped GEMMs
        for (int Il : {256, 512, 384}) {
            if (quick && Il != 256) continue;
            const int E = Il == 256 ? 64 : 24;
            const HostN hn = gen_n(E, Il, 100 + uint32_t(Il), Il != 512);
            DevN dn;
            upload_n(dn, hn);
            HostF hs, htw;
            DevF ds, dtw;
            gen_f(hs, ds, 1, Il, 7 + uint32_t(Il));
            gen_f(htw, dtw, E, Il, 9 + uint32_t(Il));
            for (int T : {1, 5, 16, 17, 32, 33, 64}) {
                test_moe(T, E, Il, 0, hn, dn, hs, ds, dtw, rng);
                test_moe(T, E, Il, 1, hn, dn, hs, ds, dtw, rng);
            }
            for (int T : {40, 300, 1500}) {
                if (quick && T > 300) continue;
                test_moe(T, E, Il, 2, hn, dn, hs, ds, dtw, rng);
                test_moe(T, E, Il, 3, hn, dn, hs, ds, dtw, rng);
            }
            if (Il == 256) test_invariance(dn, ds, E, Il, rng);
            test_invariance_all(dn, ds, E, Il, rng);
        }
    } catch (const std::exception &ex) {
        std::printf("FAIL exception: %s\n", ex.what());
        ++fails;
    }
    std::printf(fails ? "qwen4_nvfp4_tests: %d FAILURES\n" : "qwen4_nvfp4_tests: all passed\n", fails);
    return fails ? 1 : 0;
}

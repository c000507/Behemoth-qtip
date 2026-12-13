// NVFP4 vs FP8 benchmark of the Qwen4 MoE layer (q4_moe_forward: router + plan + gate|up + down + combine) and of the dense
// decode GEMV (q_w4a8_small vs q_w8a8_small). Random weights (timing only), weight sets cycled so the experts are read from DRAM.
//   qwen4_nvfp4_bench [--il 256] [--experts 256] [--layers 8] [--iters 200] [--ts 1,8,16,32,64,1024,4096] [--no-dense] [--no-moe]
// Output: one line per (format, T): ms per layer, tokens/s, and for the two expert GEMMs alone: ms and GB/s of weight bytes read.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen4_kernels.hpp"
#include "behemoth/qwen_batch.hpp"

using namespace behemoth;
using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
static uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
static void fill_fp8(std::vector<uint8_t> &v, std::mt19937 &rng) {  // valid e4m3 bytes, |value| <= 240
    for (size_t i = 0; i + 4 <= v.size(); i += 4) {
        uint32_t r = rng();
        r &= 0xf7f7f7f7u;  // exponent bit 6 clear in some, never 0x7f
        std::memcpy(&v[i], &r, 4);
    }
    for (auto &b : v)
        if ((b & 0x7f) >= 0x78) b &= 0xbf;
}
static void fill_scale(std::vector<uint8_t> &v, std::mt19937 &rng) {
    for (auto &b : v) b = uint8_t(0x30 + rng() % 0x20);
}

struct Layer {
    DeviceBuffer<uint8_t> wgu, wd, cgu, cd;
    DeviceBuffer<float> sgu, sd;
};

int main(int argc, char **argv) {
    int Il = 256, E = 256, layers = 8, iters = 200;
    std::vector<int> Ts = {1, 8, 16, 32, 64, 1024, 4096};
    bool dense = true, moe = true;
    int big_min = 1024;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? argv[++i] : "0"; };
        if (a == "--il") Il = std::atoi(next());
        else if (a == "--experts") E = std::atoi(next());
        else if (a == "--layers") layers = std::atoi(next());
        else if (a == "--iters") iters = std::atoi(next());
        else if (a == "--no-dense") dense = false;
        else if (a == "--no-moe") moe = false;
        else if (a == "--big-min") big_min = std::atoi(next());
        else if (a == "--ts") {
            Ts.clear();
            std::stringstream ss(next());
            for (std::string t; std::getline(ss, t, ',');) Ts.push_back(std::atoi(t.c_str()));
        }
    }
    HIP_CHECK(hipSetDevice(0));
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);

    if (dense) {
        std::printf("== dense decode GEMV / small-batch GEMM: FP8 (q_w8a8_small) vs NVFP4 (q_w4a8_small v2 / exact), weights cycled over 6 copies\n");
        std::printf("%-12s %5s | %10s %8s | %10s %8s %7s | %10s %8s\n", "m x n", "rows", "fp8 ms", "GB/s", "nvfp4 ms", "GB/s", "vs fp8", "exact ms", "GB/s");
        const int shapes[][2] = {{2048, 8192}, {8192, 2048}, {768, 2048}, {2048, 768}, {512, 2048}, {2048, 512}};
        for (const auto &sh : shapes) {
            const int m = sh[0], n = sh[1], NC = 6;
            std::vector<uint8_t> w8(size_t(m) * n), pk(size_t(m) * n / 2), sc(size_t(m) * n / 16);
            fill_fp8(w8, rng);
            for (auto &b : pk) b = uint8_t(rng());
            fill_scale(sc, rng);
            std::vector<DeviceBuffer<uint8_t>> d8(NC), d4(NC);
            DeviceBuffer<uint8_t> dpk, dsc;
            dpk.upload(pk), dsc.upload(sc);
            for (int c = 0; c < NC; ++c) {
                d8[size_t(c)].upload(w8);
                d4[size_t(c)].resize(size_t(m) * n * 9 / 16);
                q_w4_repack(dpk.data(), dsc.data(), d4[size_t(c)].data(), m, n, nullptr);
            }
            DeviceBuffer<float> ws, gs;
            ws.upload(std::vector<float>(size_t(m / 128) * (n / 128), 1e-3f));
            gs.upload(std::vector<float>(size_t(m / 128), 1e-3f));
            for (int rows : {1, 16, 64}) {
                std::vector<uint16_t> x(size_t(64) * n);
                for (auto &v : x) v = f2bf(nd(rng));
                DeviceBuffer<uint16_t> dx;
                dx.upload(x);
                DeviceBuffer<uint8_t> x8{size_t(64) * n};
                DeviceBuffer<float> xs{size_t(64) * (n / 128)}, y{size_t(64) * m};
                q_act_quant(dx.data(), n, 64, n, x8.data(), xs.data(), nullptr);
                DeviceBuffer<float> p8{std::max<size_t>(1, q_w8a8_small_scratch(m, n, rows))}, p4{std::max<size_t>(1, q_w4a8_small_scratch(m, n, rows))};
                auto run = [&](int kind) {
                    double best = 1e30;
                    for (int rep = 0; rep < 3; ++rep) {
                        HIP_CHECK(hipDeviceSynchronize());
                        const auto t0 = Clock::now();
                        for (int it = 0; it < iters; ++it) {
                            const int c = it % NC;
                            if (kind == 0) q_w8a8_small(d8[size_t(c)].data(), ws.data(), m, n, x8.data(), xs.data(), rows, y.data(), m, p8.data(), nullptr);
                            else if (kind == 1) q_w4a8_small(d4[size_t(c)].data(), gs.data(), m, n, x8.data(), xs.data(), rows, y.data(), m, p4.data(), nullptr);
                            else q_w4a8_small_exact(d4[size_t(c)].data(), gs.data(), m, n, x8.data(), xs.data(), rows, y.data(), m, p4.data(), nullptr);
                        }
                        HIP_CHECK(hipDeviceSynchronize());
                        best = std::min(best, ms_since(t0) / iters);
                    }
                    return best;
                };
                const double t8 = run(0), t4 = run(1), t4e = run(2);
                const double b8 = double(m) * n, b4 = b8 * 9 / 16;
                char nm[32];
                std::snprintf(nm, sizeof nm, "%dx%d", m, n);
                std::printf("%-12s %5d | %10.4f %8.1f | %10.4f %8.1f %6.2fx | %10.4f %8.1f\n", nm, rows, t8, b8 / t8 / 1e6, t4, b4 / t4 / 1e6, t8 / t4, t4e, b4 / t4e / 1e6);
            }
        }
    }
    if (!moe) return 0;

    // ---- MoE layer
    std::printf("\n== Qwen4 MoE layer, E %d routed experts (Il %d shard) + FP8 shared expert, %d weight sets cycled\n", E, Il, layers);
    const size_t wg8 = size_t(E) * 2 * Il * 2048, wd8 = size_t(E) * 2048 * Il;
    std::vector<Layer> L8(size_t(layers) + 0), L4(size_t(layers) + 0);
    {
        std::vector<uint8_t> a(wg8), b(wd8);
        fill_fp8(a, rng), fill_fp8(b, rng);
        std::vector<uint8_t> na(wg8 / 2), nb(wd8 / 2), ca(wg8 / 16), cb(wd8 / 16);
        for (size_t i = 0; i + 4 <= na.size(); i += 4) {
            const uint32_t r = rng();
            std::memcpy(&na[i], &r, 4);
        }
        for (size_t i = 0; i + 4 <= nb.size(); i += 4) {
            const uint32_t r = rng();
            std::memcpy(&nb[i], &r, 4);
        }
        fill_scale(ca, rng), fill_scale(cb, rng);
        for (int l = 0; l < layers; ++l) {
            L8[size_t(l)].wgu.upload(a), L8[size_t(l)].wd.upload(b);
            L8[size_t(l)].sgu.upload(std::vector<float>(size_t(E) * 2 * Il / 128 * 16, 2e-4f));
            L8[size_t(l)].sd.upload(std::vector<float>(size_t(E) * 16 * (Il / 128), 2e-4f));
            L4[size_t(l)].wgu.upload(na), L4[size_t(l)].wd.upload(nb), L4[size_t(l)].cgu.upload(ca), L4[size_t(l)].cd.upload(cb);
            L4[size_t(l)].sgu.upload(std::vector<float>(size_t(E) * 2, 1e-3f));
            L4[size_t(l)].sd.upload(std::vector<float>(size_t(E) + 0, 1e-3f));
        }
    }
    Layer sh;
    {
        std::vector<uint8_t> a(size_t(2) * Il * 2048), b(size_t(2048) * Il);
        fill_fp8(a, rng), fill_fp8(b, rng);
        sh.wgu.upload(a), sh.wd.upload(b);
        sh.sgu.upload(std::vector<float>(size_t(2) * Il / 128 * 16, 2e-4f));
        sh.sd.upload(std::vector<float>(size_t(16) * (Il / 128), 2e-4f));
    }
    const Q4Experts qs{sh.wgu.data(), sh.wd.data(), sh.sgu.data(), sh.sd.data(), 1, Il};
    auto view = [&](int fmt, int l) {
        const Layer &y = fmt ? L4[size_t(l)] : L8[size_t(l)];
        Q4Experts q{y.wgu.data(), y.wd.data(), y.sgu.data(), y.sd.data(), E, Il};
        if (fmt) q.fmt = Q4_FMT_NVFP4, q.cgu = y.cgu.data(), q.cd = y.cd.data();
        return q;
    };
    std::vector<uint16_t> rw(size_t(272) * 2048, 0);
    for (size_t i = 0; i < size_t(E + 1) * 2048; ++i) rw[i] = f2bf(nd(rng) * 0.05f);
    DeviceBuffer<uint16_t> drw;
    drw.upload(rw);
    std::printf("%5s %-14s | %9s %10s | %9s %9s %8s | %9s\n", "T", "format", "layer ms", "tok/s", "gu ms", "down ms", "GB/s", "vs fp8");
    for (int T : Ts) {
        const int slots = 9, P = T * slots, NX = 4;
        const bool big = T >= big_min;
        const int mt = T <= 16 ? 1 : (T <= 32 ? 2 : 4), tm = big ? 128 : 16 * mt, tm4 = big ? q4n_big_tm(T, slots, E) : tm;
        const int it_n = big ? std::max(3, iters / std::max(1, T / 64)) : iters;
        std::vector<DeviceBuffer<uint16_t>> dx(NX);
        for (auto &d : dx) {
            std::vector<uint16_t> x(size_t(T) * 2048);
            for (auto &v : x) v = f2bf(nd(rng) * 1.5f);
            d.upload(x);
        }
        DeviceBuffer<char> ws{q4_moe_workspace_bytes(T, E, Il, true)};
        DeviceBuffer<uint16_t> out{size_t(T) * 2048};
        // kernel-only buffers (plan of x[0])
        DeviceBuffer<uint8_t> x8{size_t(T) * 2048}, h8{size_t(P) * Il};
        DeviceBuffer<float> xs{size_t(T) * 16}, logits{size_t(T) * 272}, wgt{size_t(P)}, hs{size_t(P) * Il / 128};
        DeviceBuffer<int> idx{size_t(P)};
        DeviceBuffer<uint16_t> h{size_t(P) * Il}, y{size_t(P) * 2048};
        DeviceBuffer<char> pw{q4_moe_plan_bytes(T, slots, E + 1, tm)};
        DeviceBuffer<char> pw4{q4_moe_plan_bytes(T, slots, E + 1, 16)};
        Q4MoePlan pl8, pl4;
        q4_moe_plan_layout(pl8, pw.data(), T, slots, E + 1, tm);
        q4_moe_plan_layout(pl4, pw4.data(), T, slots, E + 1, tm4);
        Q4MoePlan &pl = pl8;
        q_act_quant(dx[0].data(), 2048, T, 2048, x8.data(), xs.data(), nullptr);
        q4_router_logits(dx[0].data(), 2048, T, drw.data(), 272, logits.data(), nullptr);
        q4_router_topk(logits.data(), 272, E, T, slots, 0, 0, idx.data(), wgt.data(), nullptr);
        q4_moe_plan(idx.data(), pl8, nullptr);
        q4_moe_plan(idx.data(), pl4, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<int> counts(size_t(E) + 1);
        HIP_CHECK(hipMemcpy(counts.data(), pl.counts, size_t(E + 1) * 4, hipMemcpyDeviceToHost));
        int distinct = 0;
        for (int e = 0; e < E; ++e) distinct += counts[size_t(e)] > 0;
        double base_ms = 0;
        for (int mode = 0; mode < (big ? 3 : 2); ++mode) {  // 0 fp8, 1 nvfp4 (exact), 2 nvfp4 prescaled (big only)
            const int fmt = mode ? 1 : 0, pre = mode == 2;
            double layer_ms = 1e30, gu_ms = 1e30, dn_ms = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                Q4MoeWeights mw;
                mw.router = drw.data(), mw.router_rows = 272, mw.E_global = E, mw.shared = qs;
                HIP_CHECK(hipDeviceSynchronize());
                auto t0 = Clock::now();
                for (int it = 0; it < it_n; ++it) {
                    mw.routed = view(fmt, it % layers);
                    if (mode == 2) {  // q4_moe_forward reads QWEN4_NVFP4_PRE once: the same launches by hand
                        Q4MoePlan p2 = pl4;
                        const uint16_t *xv = dx[size_t(it % NX)].data();
                        q_act_quant(xv, 2048, T, 2048, x8.data(), xs.data(), nullptr);
                        q4_router_logits(xv, 2048, T, drw.data(), 272, logits.data(), nullptr);
                        q4_route_plan(logits.data(), 272, E, slots, 0, 0, idx.data(), wgt.data(), p2, nullptr);
                        q4n_gateup_big(mw.routed, qs, x8.data(), xs.data(), p2, slots, h.data(), nullptr, 1);
                        q_act_quant(h.data(), Il, P, Il, h8.data(), hs.data(), nullptr);
                        q4n_down_big(mw.routed, qs, h8.data(), hs.data(), p2, y.data(), nullptr, 1);
                        q4_moe_combine(y.data(), wgt.data(), slots, T, out.data(), nullptr);
                    } else {
                        q4_moe_forward(mw, dx[size_t(it % NX)].data(), T, ws.data(), out.data(), big ? 2 : 1, nullptr);
                    }
                    if (!big) HIP_CHECK(hipDeviceSynchronize());  // decode: one layer at a time (latency)
                }
                HIP_CHECK(hipDeviceSynchronize());
                layer_ms = std::min(layer_ms, ms_since(t0) / it_n);
                t0 = Clock::now();
                for (int it = 0; it < it_n; ++it) {
                    const Q4Experts qr = view(fmt, it % layers);
                    const Q4MoePlan &pl = fmt ? pl4 : pl8;
                    if (big) fmt ? q4n_gateup_big(qr, qs, x8.data(), xs.data(), pl, slots, h.data(), nullptr, pre) : q4_gateup_big(qr, qs, x8.data(), xs.data(), pl, slots, h.data(), nullptr);
                    else q4_gateup_small(qr, qs, x8.data(), xs.data(), pl, slots, mt, h.data(), nullptr);
                }
                HIP_CHECK(hipDeviceSynchronize());
                gu_ms = std::min(gu_ms, ms_since(t0) / it_n);
                q_act_quant(h.data(), Il, P, Il, h8.data(), hs.data(), nullptr);
                HIP_CHECK(hipDeviceSynchronize());
                t0 = Clock::now();
                for (int it = 0; it < it_n; ++it) {
                    const Q4Experts qr = view(fmt, it % layers);
                    const Q4MoePlan &pl = fmt ? pl4 : pl8;
                    if (big) fmt ? q4n_down_big(qr, qs, h8.data(), hs.data(), pl, y.data(), nullptr, pre) : q4_down_big(qr, qs, h8.data(), hs.data(), pl, y.data(), nullptr);
                    else if (mt <= 2) q4_down_small_fq(qr, qs, h.data(), pl, mt, y.data(), nullptr);
                    else q4_down_small(qr, qs, h8.data(), hs.data(), pl, mt, y.data(), nullptr);
                }
                HIP_CHECK(hipDeviceSynchronize());
                dn_ms = std::min(dn_ms, ms_since(t0) / it_n);
            }
            if (mode == 0) base_ms = layer_ms;
            // weight bytes of the distinct routed experts + the shared expert (FP8) read by gate|up + down
            const double per = 3.0 * Il * 2048, bytes = distinct * per * (fmt ? 9.0 / 16 : 1.0) + per;
            static const char *nm[] = {"fp8", "nvfp4 exact", "nvfp4 prescale"};
            std::printf("%5d %-14s | %9.4f %10.0f | %9.4f %9.4f %8.1f | %8.2fx   (%d distinct experts, tm %d)\n", T, nm[mode], layer_ms, T / layer_ms * 1e3, gu_ms, dn_ms,
                        bytes / (gu_ms + dn_ms) / 1e6, base_ms / layer_ms, distinct, fmt ? tm4 : tm);
        }
    }
    return 0;
}

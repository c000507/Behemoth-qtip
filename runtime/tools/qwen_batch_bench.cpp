// Micro-benchmark of the W8A8 GEMMs (src/qwen_batch.hip) vs the fp8 GEMV, on TP2 shard shapes.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen_batch.hpp"
#include "behemoth/qwen_kernels.hpp"

using namespace behemoth;
// all-reduce microbenchmark between devices 0 and 1 (device-flag protocol, zero-copy vs DMA pull)
static void ar_bench() {
    const int H = 5120;
    struct R {
        hipStream_t s;
        DeviceBuffer<float> part, recv;
        DeviceBuffer<uint16_t> state;
        DeviceBuffer<unsigned> ctr;
        char *host = nullptr;
        unsigned *flags = nullptr;
    } r[2];
    const long slot = 64L * H * 4;
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipStreamCreateWithFlags(&r[d].s, hipStreamNonBlocking));
        r[d].part.resize(64 * H);
        r[d].recv.resize(64 * H);
        r[d].state.resize(64 * H);
        r[d].ctr.resize(4);
        HIP_CHECK(hipMemset(r[d].ctr.data(), 0, 16));
        HIP_CHECK(hipMemset(r[d].part.data(), 0, r[d].part.bytes()));
        HIP_CHECK(hipMemset(r[d].state.data(), 0, r[d].state.bytes()));
    }
    for (int d = 0; d < 2; ++d) {
        HIP_CHECK(hipSetDevice(std::getenv("AR_LOCAL") ? d : 1 - d));
        HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&r[d].host), size_t(slot) * 4,
                                hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
        HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&r[d].flags), 4 * 64, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
        std::memset(r[d].flags, 0, 256);
    }
    for (int rows : {1, 8, 16, 32, 64})
        for (int bf = 0; bf < 2; ++bf)
            for (int dma = 0; dma < 2; ++dma) {
                const long n = long(rows) * H;
                const int it = 200;
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < it; ++i)
                    for (int d = 0; d < 2; ++d) {
                        HIP_CHECK(hipSetDevice(d));
                        R &a = r[d], &b = r[1 - d];
                        q_ar_push(a.part.data(), n, a.host, slot, bf, a.flags, a.ctr.data(), a.ctr.data() + 1, 4, a.s);
                        if (!dma) {
                            q_ar_pull_add(a.state.data(), a.part.data(), b.host, slot, bf, n, d, b.flags, a.ctr.data(),
                                          a.ctr.data() + 2, 4, a.s);
                        } else {
                            q_ar_wait(b.flags, a.ctr.data(), 4, a.s);
                            HIP_CHECK(hipMemcpyAsync(a.recv.data(), b.host + (i % 4) * slot, size_t(n) * (bf ? 2 : 4),
                                                     hipMemcpyHostToDevice, a.s));
                            q_ar_add_local(a.state.data(), a.part.data(), a.recv.data(), bf, n, d, a.ctr.data(),
                                           a.ctr.data() + 2, a.s);
                        }
                    }
                for (int d = 0; d < 2; ++d) {
                    HIP_CHECK(hipSetDevice(d));
                    HIP_CHECK(hipStreamSynchronize(r[d].s));
                }
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
                std::printf("ar rows %2d %s %s: %.1f us/exchange\n", rows, bf ? "bf16" : "fp32", dma ? "dma " : "zc  ", us);
            }
}

// decode attention: one layer's q_attn_bt (grouped, T rows per sequence) vs the per-row fp32 kernel on a
// synthetic e4m3 cache (TP2 shard: 12 q / 2 kv heads); attn <ctx,...> <nseq,...> <T,...>
static std::vector<int> ilist(const char *s) {
    std::vector<int> v;
    for (const char *p = s; *p;) {
        v.push_back(std::atoi(p));
        while (*p && *p != ',') ++p;
        if (*p) ++p;
    }
    return v;
}
static void attn_bench(const std::vector<int> &ctxs, const std::vector<int> &seqs, const std::vector<int> &Ts) {
    const int nq = 12, nkv = 2, hd = 256;
    int maxctx = 0, maxseq = 0, maxT = 0;
    for (int c : ctxs) maxctx = std::max(maxctx, c + 8);
    for (int n : seqs) maxseq = std::max(maxseq, n);
    for (int t : Ts) maxT = std::max(maxT, t);
    const int maxpages = (maxctx + 63) / 64, pages = maxseq * maxpages;
    const size_t rows = size_t(pages) * 64;
    DeviceBuffer<uint8_t> k8(rows * nkv * hd), v8(rows * nkv * hd);
    DeviceBuffer<float> ks(rows * nkv), vs(rows * nkv);
    HIP_CHECK(hipMemset(k8.data(), 0x31, k8.bytes()));
    HIP_CHECK(hipMemset(v8.data(), 0x2a, v8.bytes()));
    std::vector<float> one(rows * nkv, 0.01f);
    ks.upload(one);
    vs.upload(one);
    std::vector<int> ptab(size_t(maxseq) * maxpages);
    for (size_t i = 0; i < ptab.size(); ++i) ptab[i] = int((i * 37 + 11) % size_t(pages));
    DeviceBuffer<int> dptab, dmeta;
    dptab.upload(ptab);
    const int bmax = maxseq * maxT;
    DeviceBuffer<uint16_t> q(size_t(bmax) * nq * hd), G(size_t(bmax) * nq * hd), out(size_t(bmax) * nq * hd);
    HIP_CHECK(hipMemset(q.data(), 0x3c, q.bytes()));
    HIP_CHECK(hipMemset(G.data(), 0, G.bytes()));
    DeviceBuffer<float> scr(q_attn_b_scratch(bmax, nq, maxctx));
    QKvCache kv;
    kv.k = k8.data();
    kv.v = v8.data();
    kv.ks = ks.data();
    kv.vs = vs.data();
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    for (int ctx : ctxs)
        for (int n : seqs)
            for (int T : Ts) {
                const int B = n * T;
                std::vector<int> meta(size_t(3) * B);
                for (int s = 0; s < n; ++s)
                    for (int j = 0; j < T; ++j) {
                        meta[size_t(B + s * T + j)] = s;
                        meta[size_t(2 * B + s * T + j)] = ctx - T + j;  // last row: length ctx
                    }
                dmeta.upload(meta);
                double ms[5];
                const int splits[5] = {0, 0, 256, 512, 2048};
                for (int impl = 0; impl < 5; ++impl) {
                    q_attn_b_split(impl <= 1 ? 1024 : splits[impl]);
                    auto run = [&] {
                        if (impl == 1)
                            q_attn_b_v1(q.data(), kv, G.data(), out.data(), dmeta.data(), B, B, dptab.data(), maxpages, nq, nkv,
                                        maxctx, 0.0625f, scr.data(), nullptr);
                        else
                            q_attn_bt(q.data(), kv, G.data(), out.data(), dmeta.data(), B, B, T, dptab.data(), maxpages, nq,
                                      nkv, maxctx, 0.0625f, scr.data(), nullptr);
                    };
                    run();
                    const int it = 20;
                    HIP_CHECK(hipEventRecord(e0, nullptr));
                    for (int i = 0; i < it; ++i) run();
                    HIP_CHECK(hipEventRecord(e1, nullptr));
                    HIP_CHECK(hipEventSynchronize(e1));
                    float t;
                    HIP_CHECK(hipEventElapsedTime(&t, e0, e1));
                    ms[impl] = double(t) / it;
                }
                const double kvb = double(n) * ctx * nkv * (2 * hd + 8);  // unique K+V bytes (+ scales)
                std::printf("attn ctx %6d seqs %2d T %d: v1 %8.1f us (%4.0f GB/s uniq, %4.0f GB/s rows) | bt %8.1f us (%4.0f GB/s) %.2fx"
                            " | split 256 %.1f 512 %.1f 2048 %.1f us\n",
                            ctx, n, T, ms[1] * 1e3, kvb / ms[1] / 1e6, kvb * T / ms[1] / 1e6, ms[0] * 1e3,
                            kvb / ms[0] / 1e6, ms[1] / ms[0], ms[2] * 1e3, ms[3] * 1e3, ms[4] * 1e3);
                q_attn_b_split(1024);
                std::fflush(stdout);
            }
}

// prefill attention: one layer's flash prefill of `rows` rows at positions ctx .. ctx + rows - 1 (TP2 shard,
// e4m3 cache): v1 vs v2 (split-K) at several splits / tile sizes; flash <ctx,...> <rows,...>
static void flash_bench(const std::vector<int> &ctxs, const std::vector<int> &rowsl) {
    const int nq = 12, nkv = 2, hd = 256;
    int maxlen = 0, maxrows = 0;
    for (int c : ctxs)
        for (int r : rowsl) maxlen = std::max(maxlen, c + r), maxrows = std::max(maxrows, r);
    const int pages = (maxlen + 63) / 64 + 1;
    const size_t prow = size_t(pages) * 64;
    DeviceBuffer<uint8_t> k8(prow * nkv * hd), v8(prow * nkv * hd);
    DeviceBuffer<float> ks(prow * nkv), vs(prow * nkv);
    {
        std::vector<uint8_t> b(prow * nkv * hd);
        for (size_t i = 0; i < b.size(); ++i) b[i] = uint8_t(((i * 2654435761u) >> 13) & 0x77);  // finite e4m3
        k8.upload(b);
        v8.upload(b);
        std::vector<float> one(prow * nkv, 0.01f);
        ks.upload(one);
        vs.upload(one);
    }
    std::vector<int> pt(static_cast<size_t>(pages));
    for (int i = 0; i < pages; ++i) pt[size_t(i)] = int((size_t(i) * 37 + 11) % size_t(pages));
    DeviceBuffer<int> dpt;
    dpt.upload(pt);
    DeviceBuffer<uint16_t> q(size_t(maxrows) * nq * 2 * hd), G(size_t(maxrows) * nq * hd), out(size_t(maxrows) * nq * hd);
    {
        std::vector<uint16_t> b(q.size());
        for (size_t i = 0; i < b.size(); ++i) b[i] = uint16_t(0x3c00 + ((i * 40503u) >> 7) % 0x200);  // ~[0.0078, 0.03)
        q.upload(b);
    }
    HIP_CHECK(hipMemset(G.data(), 0, G.bytes()));
    QKvCache kv;
    kv.k = k8.data();
    kv.v = v8.data();
    kv.ks = ks.data();
    kv.vs = vs.data();
    const size_t scn = size_t(2048) * nq * 8 * 258;  // the model's attn_part
    DeviceBuffer<float> scr(scn);
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    struct Cfg {
        const char *name;
        int impl, split, mt, kt;
    };
    const Cfg cfgs[] = {{"v1", 1, 8192, 2, 32},          {"bf16 s4k mt2", 2, 4096, 2, 32}, {"fp8 s4k mt2", 0, 4096, 2, 32},
                        {"fp8 kt64 s4k", 0, 4096, 2, 64}, {"qk8 s4k mt2", 3, 4096, 2, 32},  {"fp8 s8k mt2", 0, 8192, 2, 32},
                        {"fp8 kt64 s8k", 0, 8192, 2, 64}, {"fp8 s2k mt2", 0, 2048, 2, 32}};
    for (int ctx : ctxs)
        for (int rows : rowsl) {
            // causal flops: QK + PV, 2 * 2 * hd per (row, head, key)
            const double fl = 4.0 * hd * nq * (double(rows) * ctx + 0.5 * double(rows) * (rows + 1));
            std::printf("flash ctx %6d rows %4d:", ctx, rows);
            for (const Cfg &c : cfgs) {
                q_flash_impl(c.impl);
                q_flash_ksplit(c.split);
                q_flash_mt(c.mt);
                q_flash_kt(c.kt);
                auto run = [&] {
                    q_flash_prefill(q.data(), kv, G.data(), out.data(), rows, ctx, nq, nkv, hd, 0.0625f, dpt.data(),
                                    scr.data(), scn, nullptr);
                };
                run();
                const int it = std::max(2, std::min(50, int(4e11 / fl)));
                HIP_CHECK(hipEventRecord(e0, nullptr));
                for (int i = 0; i < it; ++i) run();
                HIP_CHECK(hipEventRecord(e1, nullptr));
                HIP_CHECK(hipEventSynchronize(e1));
                float t;
                HIP_CHECK(hipEventElapsedTime(&t, e0, e1));
                const double ms = double(t) / it;
                std::printf(" | %s %.3f ms %.1f TF", c.name, ms, fl / ms / 1e9);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
    q_flash_impl(q_flash_impl_env());
    q_flash_ksplit(4096);
    q_flash_mt(2);
    q_flash_kt(32);
}

int main(int argc, char **argv) {
    if (argc > 1 && !std::strcmp(argv[1], "attn")) {
        attn_bench(ilist(argc > 2 ? argv[2] : "8192,32768,100000"), ilist(argc > 3 ? argv[3] : "1,4,16"),
                   ilist(argc > 4 ? argv[4] : "1,2,3,4"));
        return 0;
    }
    if (argc > 1 && !std::strcmp(argv[1], "flash")) {
        flash_bench(ilist(argc > 2 ? argv[2] : "0,8192,32768,100000"), ilist(argc > 3 ? argv[3] : "64,512,2048"));
        return 0;
    }
    if (argc > 1 && !std::strcmp(argv[1], "add")) {  // q_ar_add_local at prefill size
        const long n = (argc > 2 ? std::atol(argv[2]) : 2048L) * 5120;
        DeviceBuffer<uint16_t> st(static_cast<size_t>(n)), pe(static_cast<size_t>(n) * 2);
        DeviceBuffer<float> own(static_cast<size_t>(n));
        DeviceBuffer<unsigned> ctr(4);
        HIP_CHECK(hipMemset(st.data(), 0, st.bytes()));
        HIP_CHECK(hipMemset(pe.data(), 0, pe.bytes()));
        HIP_CHECK(hipMemset(own.data(), 0, own.bytes()));
        HIP_CHECK(hipMemset(ctr.data(), 0, 16));
        hipEvent_t a, b;
        HIP_CHECK(hipEventCreate(&a));
        HIP_CHECK(hipEventCreate(&b));
        for (int bf = 1; bf >= 0; --bf) {
            HIP_CHECK(hipEventRecord(a, nullptr));
            for (int i = 0; i < 20; ++i) q_ar_add_local(st.data(), own.data(), pe.data(), bf, n, 0, ctr.data(), ctr.data() + 2, nullptr);
            HIP_CHECK(hipEventRecord(b, nullptr));
            HIP_CHECK(hipEventSynchronize(b));
            float ms;
            HIP_CHECK(hipEventElapsedTime(&ms, a, b));
            std::printf("add_local bf16 %d: %.3f ms\n", bf, ms / 20);
        }
        return 0;
    }
    if (argc > 1 && !std::strcmp(argv[1], "dseq")) {  // prefill DeltaNet chunk (q_delta_chunk2): scan variants, T rows
        const int T = argc > 2 ? std::atoi(argv[2]) : 2048, nk = 8, nv = 24, K = 4, conv_dim = 2 * nk * 128 + nv * 128, V = nv * 128;
        const long W = long(conv_dim) + V + 2 * nv;
        std::vector<float> hq(size_t(T) * W), hring(size_t(conv_dim) * K), hs(size_t(nv) * 128 * 128), hadt(2 * nv);
        uint32_t x = 99u;
        auto rnd = [&]() { x = x * 1664525u + 1013904223u; return (float(x >> 8) / 8388608.0f - 1.0f); };
        for (auto &v : hq) v = rnd();
        for (auto &v : hring) v = rnd();
        for (auto &v : hs) v = 0.05f * rnd();
        for (int i = 0; i < nv; ++i) hadt[size_t(i)] = -1.0f + 0.3f * rnd(), hadt[size_t(nv + i)] = 0.1f * rnd();
        std::vector<uint16_t> hcw(size_t(conv_dim) * K), hnn(128);
        auto tobf = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); };
        for (auto &v : hcw) v = tobf(0.3f * rnd());
        for (auto &v : hnn) v = tobf(0.1f * rnd());
        DeviceBuffer<float> dq(hq.size()), dring(hring.size()), ds(hs.size()), dadt(hadt.size()), dconv(size_t(T) * conv_dim);
        DeviceBuffer<uint16_t> dcw(hcw.size()), dnn(128), dout(size_t(T) * V);
        dcw.upload(hcw);
        dnn.upload(hnn);
        dadt.upload(hadt);
        hipStream_t st;
        HIP_CHECK(hipStreamCreate(&st));
        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        std::vector<uint16_t> ref;
        std::vector<float> sref;
        for (int nq : {1, 12, 2, 99}) {
            q_dseq_nq(nq);
            auto run = [&]() {
                dq.upload(hq);
                dring.upload(hring);
                ds.upload(hs);
                q_delta_chunk2(dq.data(), dcw.data(), dnn.data(), dadt.data(), dring.data(), ds.data(), dout.data(), dconv.data(), T, 0,
                               conv_dim, V, nk, nv, K, 1e-6f, st);
            };
            run();
            HIP_CHECK(hipStreamSynchronize(st));
            std::vector<uint16_t> o(dout.size());
            std::vector<float> so(ds.size());
            HIP_CHECK(hipMemcpy(o.data(), dout.data(), dout.bytes(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(so.data(), ds.data(), ds.bytes(), hipMemcpyDeviceToHost));
            double md = 0, ms = 0, mx = 0;
            if (nq == 1) {
                ref = o;
                sref = so;
            } else {
                auto bf2 = [](uint16_t b) { uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; };
                for (size_t i = 0; i < o.size(); ++i) md = std::max(md, double(std::fabs(bf2(o[i]) - bf2(ref[i]))));
                for (size_t i = 0; i < so.size(); ++i) ms = std::max(ms, double(std::fabs(so[i] - sref[i])));
            }
            for (size_t i = 0; i < so.size(); ++i) mx = std::max(mx, double(std::fabs(so[i])));
            HIP_CHECK(hipEventRecord(e0, st));
            for (int i = 0; i < 5; ++i) q_delta_chunk2(dq.data(), dcw.data(), dnn.data(), dadt.data(), dring.data(), ds.data(), dout.data(), dconv.data(), T, 0, conv_dim, V, nk, nv, K, 1e-6f, st);
            HIP_CHECK(hipEventRecord(e1, st));
            HIP_CHECK(hipEventSynchronize(e1));
            float ms_t;
            HIP_CHECK(hipEventElapsedTime(&ms_t, e0, e1));
            std::printf("dseq nq %d T %d: %.3f ms per delta chunk (5 chained calls) | vs nq 1 (original kernel): max |out diff| %.3g, max |state diff| %.3g (max |state| %.3g)\n", nq, T, ms_t / 5, md, ms, mx);
            if (nq == 99) {  // split invariance: T rows in one call vs [0, s) + [s, T) (state / ring carried)
                auto runsplit = [&](int s0) {
                    dq.upload(hq);
                    dring.upload(hring);
                    ds.upload(hs);
                    if (s0 <= 0 || s0 >= T) {
                        q_delta_chunk2(dq.data(), dcw.data(), dnn.data(), dadt.data(), dring.data(), ds.data(), dout.data(), dconv.data(), T, 0,
                                       conv_dim, V, nk, nv, K, 1e-6f, st);
                    } else {
                        q_delta_chunk2(dq.data(), dcw.data(), dnn.data(), dadt.data(), dring.data(), ds.data(), dout.data(), dconv.data(), s0, 0,
                                       conv_dim, V, nk, nv, K, 1e-6f, st);
                        q_delta_chunk2(dq.data() + size_t(s0) * W, dcw.data(), dnn.data(), dadt.data(), dring.data(), ds.data(),
                                       dout.data() + size_t(s0) * V, dconv.data(), T - s0, s0, conv_dim, V, nk, nv, K, 1e-6f, st);
                    }
                    HIP_CHECK(hipStreamSynchronize(st));
                    std::vector<uint16_t> o2(dout.size());
                    std::vector<float> s2(ds.size());
                    HIP_CHECK(hipMemcpy(o2.data(), dout.data(), dout.bytes(), hipMemcpyDeviceToHost));
                    HIP_CHECK(hipMemcpy(s2.data(), ds.data(), ds.bytes(), hipMemcpyDeviceToHost));
                    return std::make_pair(o2, s2);
                };
                const auto whole = runsplit(0);
                for (int s0 : {1024, 64, 1000, 777}) {
                    const auto sp = runsplit(s0);
                    size_t no = 0, ns = 0;
                    for (size_t i = 0; i < whole.first.size(); ++i) no += whole.first[i] != sp.first[i];
                    for (size_t i = 0; i < whole.second.size(); ++i) ns += whole.second[i] != sp.second[i];
                    std::printf("  split at %d (%s): out words differing %zu / %zu, state words differing %zu / %zu\n", s0,
                                s0 % 64 ? "unaligned" : "aligned", no, whole.first.size(), ns, whole.second.size());
                }
            }
        }
        return 0;
    }
    if (argc > 1 && !std::strcmp(argv[1], "wmma")) {  // fp8 WMMA peak probe (register operands)
        DeviceBuffer<float> o(4);
        hipStream_t st;
        HIP_CHECK(hipStreamCreate(&st));
        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        for (int bpc : {1, 2, 3, 4}) {  // blocks per CU (64 CUs)
            const int blocks = 64 * bpc, iters = 4000;
            q_wmma_peak(o.data(), blocks, 10, st);
            HIP_CHECK(hipEventRecord(e0, st));
            q_wmma_peak(o.data(), blocks, iters, st);
            HIP_CHECK(hipEventRecord(e1, st));
            HIP_CHECK(hipEventSynchronize(e1));
            float ms;
            HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            const double flop = double(blocks) * 8 /*waves*/ * iters * 8 /*acc*/ * 2.0 * 16 * 16 * 16;
            std::printf("wmma fp8 peak probe: %d blocks/CU: %.3f ms, %.1f TFLOPS\n", bpc, ms, flop / ms / 1e9);
        }
        return 0;
    }
    if (argc > 1 && !std::strcmp(argv[1], "ba")) {  // DeltaNet b|a projection: WMMA vs row-invariant GEMV
        const int n = 5120, m = 48, ldy = 8240;
        for (int rows : {2048, 1024, 512, 77, 1}) {
            std::vector<uint16_t> hx(size_t(rows) * n), hw(size_t(m) * n);
            uint32_t x = 5u;
            auto tobf = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); };
            for (auto &v : hx) { x = x * 1664525u + 1013904223u; v = tobf((float(x >> 8) / 8388608.0f - 1.0f)); }
            for (auto &v : hw) { x = x * 1664525u + 1013904223u; v = tobf(0.05f * (float(x >> 8) / 8388608.0f - 1.0f)); }
            DeviceBuffer<uint16_t> dx(hx.size()), dw(hw.size());
            DeviceBuffer<float> y1(size_t(rows) * ldy), y2(size_t(rows) * ldy);
            dx.upload(hx);
            dw.upload(hw);
            hipStream_t st;
            HIP_CHECK(hipStreamCreate(&st));
            hipEvent_t e0, e1;
            HIP_CHECK(hipEventCreate(&e0));
            HIP_CHECK(hipEventCreate(&e1));
            auto timeit = [&](auto fn) {
                fn();
                HIP_CHECK(hipEventRecord(e0, st));
                for (int i = 0; i < 20; ++i) fn();
                HIP_CHECK(hipEventRecord(e1, st));
                HIP_CHECK(hipEventSynchronize(e1));
                float ms;
                HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
                return ms / 20;
            };
            const double t1 = timeit([&] { q_bf16_gemv_any(dw.data(), m, n, dx.data(), n, rows, y1.data(), ldy, st); });
            const double t2 = timeit([&] { q_ba_wmma(dw.data(), n, dx.data(), n, rows, y2.data(), ldy, st); });
            std::vector<float> h1(y1.size()), h2(y2.size());
            HIP_CHECK(hipMemcpy(h1.data(), y1.data(), y1.bytes(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h2.data(), y2.data(), y2.bytes(), hipMemcpyDeviceToHost));
            double md = 0, mx = 0;
            for (int r = 0; r < rows; ++r)
                for (int f = 0; f < m; ++f) {
                    md = std::max(md, double(std::fabs(h1[size_t(r) * ldy + f] - h2[size_t(r) * ldy + f])));
                    mx = std::max(mx, double(std::fabs(h1[size_t(r) * ldy + f])));
                }
            std::printf("ba rows %5d: gemv %.3f ms, wmma %.3f ms, max |diff| %.3g (max |y| %.3g)\n", rows, t1, t2, md, mx);
        }
        return 0;
    }
    if (argc > 1 && !std::strcmp(argv[1], "ar")) {
        ar_bench();
        return 0;
    }
    struct Shape { int m, n; const char *name; };
    const Shape shapes[] = {{17408, 5120, "gateup"}, {5120, 8704, "down"}, {8192, 5120, "qkvz"}, {5120, 3072, "out"},
                            {7168, 5120, "qkv"}, {124160, 5120, "lm_head"}};
    hipStream_t s;
    HIP_CHECK(hipStreamCreate(&s));
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    int nshape = std::getenv("BENCH_W4_SHAPES") ? std::atoi(std::getenv("BENCH_W4_SHAPES")) : 99;
    const bool w4only = std::getenv("BENCH_W4_ONLY") != nullptr, big_only = std::getenv("BENCH_BIG_ONLY") != nullptr;
    for (const Shape &sh : shapes) {
        if (nshape-- <= 0) break;
        const int maxr = 4096;
        DeviceBuffer<uint8_t> w(size_t(sh.m) * sh.n), xq(size_t(maxr) * sh.n);
        DeviceBuffer<float> ws(size_t(sh.m / 128) * (sh.n / 128)), xs(size_t(maxr) * (sh.n / 128)), y(size_t(maxr) * sh.m),
            part(std::max<size_t>(1, std::max(q_w8a8_small_scratch(sh.m, sh.n, 64), q_w4a8_small_scratch(sh.m, sh.n, 64) * 4)));
        DeviceBuffer<uint16_t> xb(size_t(maxr) * sh.n);
        HIP_CHECK(hipMemset(w.data(), 0x22, w.bytes()));
        HIP_CHECK(hipMemset(xq.data(), 0x22, xq.bytes()));
        if (std::getenv("BENCH_RANDOM")) {  // random e4m3 operands (constant data runs cooler / at higher clocks)
            auto fill = [&](DeviceBuffer<uint8_t> &b) {
                std::vector<uint8_t> h(b.size());
                uint32_t x = 12345u;
                for (auto &v : h) {
                    x = x * 1664525u + 1013904223u;
                    v = uint8_t(x >> 24);
                    if ((v & 0x7f) == 0x7f) v ^= 0x40;
                }
                HIP_CHECK(hipMemcpy(b.data(), h.data(), h.size(), hipMemcpyHostToDevice));
            };
            fill(w);
            fill(xq);
        }
        const bool brand = std::getenv("BENCH_RANDOM") != nullptr;
        HIP_CHECK(hipMemset(xb.data(), 0x22, xb.bytes()));
        std::vector<float> one(ws.size(), 1.f), onex(xs.size(), 1.f);
        if (brand) {  // varied scales (exercise the per-block / per-token scaling)
            uint32_t x = 777u;
            for (auto &v : one) { x = x * 1664525u + 1013904223u; v = 0.0005f * (1.0f + float(x >> 24) / 128.0f); }
            for (auto &v : onex) { x = x * 1664525u + 1013904223u; v = 0.0005f * (1.0f + float(x >> 24) / 128.0f); }
        }
        ws.upload(one);
        xs.upload(onex);
        const double wbytes = double(sh.m) * sh.n;
        auto timeit = [&](auto fn, int it) {
            fn();
            HIP_CHECK(hipEventRecord(e0, s));
            for (int i = 0; i < it; ++i) fn();
            HIP_CHECK(hipEventRecord(e1, s));
            HIP_CHECK(hipEventSynchronize(e1));
            float ms;
            HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            return double(ms) / it;
        };
        if (!w4only && !big_only) {
        double g1 = timeit([&] { q_fp8_gemv(w.data(), ws.data(), sh.m, sh.n, xb.data(), sh.n, 1, y.data(), sh.m, s); }, 20);
        double g8 = timeit([&] { q_fp8_gemv(w.data(), ws.data(), sh.m, sh.n, xb.data(), sh.n, 8, y.data(), sh.m, s); }, 20);
        std::printf("%-8s %6dx%-5d gemv r1 %.3f ms (%.0f GB/s)  r8 %.3f ms | splits %d\n", sh.name, sh.m, sh.n, g1,
                    wbytes / g1 / 1e6, g8, q_w8a8_splits(sh.m, sh.n));
        }
        if (std::getenv("BENCH_W4")) {  // NVFP4 W4A8 on the same shape (weights = 0.5625 B/element incl. scales)
            // ROT weight copies, cycled per launch (the 64 MB infinity cache would otherwise serve repeated launches)
            const double w4bytes = double(sh.m) * sh.n * 0.5625;
            const int ROT = std::getenv("BENCH_ROT") ? std::atoi(std::getenv("BENCH_ROT")) : std::max(1, std::min(8, int(400e6 / w4bytes)));
            std::vector<DeviceBuffer<uint8_t>> w4(ROT), w8r(ROT);
            std::vector<DeviceBuffer<float>> g4(ROT), ws8(ROT);
            for (int i = 0; i < ROT; ++i) {
                w4[i].resize(size_t(sh.m) * sh.n / 16 * 9);
                g4[i].resize(size_t(sh.m / 128));
                if (brand) {  // random codes, e4m3 scales in 0x28..0x4f (last 128 bytes of every 1152-byte chunk)
                    std::vector<uint8_t> hw(w4[i].size());
                    uint32_t xr = 99u + i;
                    for (size_t k = 0; k < hw.size(); ++k) {
                        xr = xr * 1664525u + 1013904223u;
                        hw[k] = (k % 1152 >= 1024) ? uint8_t(0x28 + (xr >> 24) % 0x28) : uint8_t(xr >> 24);
                    }
                    HIP_CHECK(hipMemcpy(w4[i].data(), hw.data(), hw.size(), hipMemcpyHostToDevice));
                } else {  // constant codes, scale 0x30
                    std::vector<uint8_t> hw(w4[i].size(), uint8_t(0x22 + i));
                    for (size_t k = 0; k < hw.size(); ++k) if (k % 1152 >= 1024) hw[k] = 0x30;
                    HIP_CHECK(hipMemcpy(w4[i].data(), hw.data(), hw.size(), hipMemcpyHostToDevice));
                }
                std::vector<float> g1v(g4[i].size(), 1.f);
                g4[i].upload(g1v);
                w8r[i].resize(size_t(sh.m) * sh.n);
                HIP_CHECK(hipMemset(w8r[i].data(), 0x22 + i, w8r[i].bytes()));
                ws8[i].resize(ws.size());
                ws8[i].upload(one);
            }
            auto timeit_rot = [&](auto fn, int it) {  // fn(i): launch with weight copy i
                for (int i = 0; i < ROT; ++i) fn(i);
                HIP_CHECK(hipEventRecord(e0, s));
                for (int i = 0; i < it; ++i) fn(i % ROT);
                HIP_CHECK(hipEventRecord(e1, s));
                HIP_CHECK(hipEventSynchronize(e1));
                float ms;
                HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
                return double(ms) / it;
            };
            std::printf("  (%d rotating weight copies)\n", ROT);
            for (int r : {1, 4, 8, 16, 24, 32, 40, 48, 56, 64}) {
                const double t4 = timeit_rot([&](int i) { q_w4a8_small(w4[i].data(), g4[i].data(), sh.m, sh.n, xq.data(), xs.data(), r, y.data(), sh.m, part.data(), s); }, 40);
                const double te = timeit_rot([&](int i) { q_w4a8_small_exact(w4[i].data(), g4[i].data(), sh.m, sh.n, xq.data(), xs.data(), r, y.data(), sh.m, part.data(), s); }, 40);
                const double t8 = timeit_rot([&](int i) { q_w8a8_small(w8r[i].data(), ws8[i].data(), sh.m, sh.n, xq.data(), xs.data(), r, y.data(), sh.m, part.data(), s); }, 40);
                std::printf("   rows %3d: W8 %.3f ms (%.0f GB/s)  W4 v2 %.3f ms (%.0f GB/s, %.2fx of W8 time)  W4 exact %.3f ms (%.0f GB/s)\n", r, t8, wbytes / t8 / 1e6, t4, w4bytes / t4 / 1e6, t4 / t8, te, w4bytes / te / 1e6);
            }
            for (int r : {128, 512, 2048, 4096}) {
                const int it = 6;
                const double t8 = timeit_rot([&](int i) { q_w8a8_big(w8r[i].data(), ws8[i].data(), sh.m, sh.n, xq.data(), xs.data(), r, y.data(), sh.m, s); }, it);
                const double te = timeit_rot([&](int i) { q_w4a8_big_exact(w4[i].data(), g4[i].data(), sh.m, sh.n, xq.data(), xs.data(), r, y.data(), sh.m, s); }, it);
                const double t2 = timeit_rot([&](int i) { q_w4a8_big(w4[i].data(), g4[i].data(), sh.m, sh.n, xq.data(), xs.data(), r, y.data(), sh.m, s); }, it);
                const double fl = 2.0 * double(sh.m) * sh.n * r;
                std::printf("   big rows %4d: W8A8 %.3f ms (%.1f TF)  W4A8 exact %.3f ms (%.1f TF)  W4A8 v2 %.3f ms (%.1f TF)\n", r, t8, fl / t8 / 1e9, te, fl / te / 1e9, t2, fl / t2 / 1e9);
            }
        }
        if (!w4only) {
        for (int r : {1, 8, 16, 24, 32, 40, 48, 56, 64}) {
            if (big_only) break;
            double t = timeit([&] { q_w8a8_small(w.data(), ws.data(), sh.m, sh.n, xq.data(), xs.data(), r, y.data(), sh.m, part.data(), s); }, 20);
            std::printf("   small rows %3d: %.3f ms (%.0f GB/s, %.1f TFLOPS)\n", r, t, wbytes / t / 1e6,
                        2.0 * wbytes * r / t / 1e9);
        }
        for (int r : {128, 512, 2048, 4096}) {
            const int it = std::getenv("BENCH_ITERS") ? std::atoi(std::getenv("BENCH_ITERS")) : 5;
            double t = timeit([&] { q_w8a8_big(w.data(), ws.data(), sh.m, sh.n, xq.data(), xs.data(), r, y.data(), sh.m, s); }, it);
            std::vector<float> ref(size_t(r) * sh.m);
            HIP_CHECK(hipMemcpy(ref.data(), y.data(), ref.size() * 4, hipMemcpyDeviceToHost));
            DeviceBuffer<uint16_t> yb(size_t(r) * sh.m);
            double tb = timeit([&] { q_w8a8_big_bf16(w.data(), ws.data(), sh.m, sh.n, xq.data(), xs.data(), r, yb.data(), sh.m, s); }, it);
            std::vector<uint16_t> hb(yb.size());
            HIP_CHECK(hipMemcpy(hb.data(), yb.data(), yb.bytes(), hipMemcpyDeviceToHost));
            size_t bad = 0;
            for (size_t i = 0; i < hb.size(); ++i) {  // bf16(fp32 result): round to nearest even like f2bf
                uint32_t u;
                std::memcpy(&u, &ref[i], 4);
                if ((u & 0x7fffffffu) > 0x7f800000u) continue;
                u += 0x7fffu + ((u >> 16) & 1u);
                bad += uint16_t(u >> 16) != hb[i];
            }
            double tq = timeit([&] { q_act_quant(xb.data(), sh.n, r, sh.n, xq.data(), xs.data(), s); }, 5);
            std::printf("   big rows %4d: %.3f ms (%.1f TFLOPS)  bf16 out %.3f ms (%zu mismatches vs bf16(fp32))  act quant %.3f ms\n", r, t,
                        2.0 * wbytes * r / t / 1e9, tb, bad, tq);
        }
        if (std::strcmp(sh.name, "gateup") == 0 && brand) {  // fused gate|up epilogue vs GEMM + q_gateup
            const int F = sh.m / 2;
            for (int r : {2048, 4096}) {
                DeviceBuffer<uint16_t> gref(size_t(r) * F), gfu(size_t(r) * F);
                DeviceBuffer<float> ones(size_t(sh.m));
                std::vector<float> o1(ones.size(), 1.f);
                ones.upload(o1);
                q_w8a8_big(w.data(), ws.data(), sh.m, sh.n, xq.data(), xs.data(), r, y.data(), sh.m, s);
                q_gateup(y.data(), y.data() + F, ones.data(), ones.data(), gref.data(), r, F, sh.m, s);
                std::vector<uint16_t> href(gref.size());
                HIP_CHECK(hipMemcpy(href.data(), gref.data(), gref.bytes(), hipMemcpyDeviceToHost));
                for (int v = 0; v < 1; ++v) {
                    double t = timeit([&] { q_w8a8_gateup(w.data(), ws.data(), sh.m, sh.n, xq.data(), xs.data(), r, gfu.data(), F, s); }, 10);
                    std::vector<uint16_t> hg(gfu.size());
                    HIP_CHECK(hipMemcpy(hg.data(), gfu.data(), gfu.bytes(), hipMemcpyDeviceToHost));
                    double tsep = timeit([&] {
                        q_w8a8_big(w.data(), ws.data(), sh.m, sh.n, xq.data(), xs.data(), r, y.data(), sh.m, s);
                        q_gateup(y.data(), y.data() + F, ones.data(), ones.data(), gref.data(), r, F, sh.m, s);
                    }, 10);
                    std::printf("   gateup fused v%d rows %4d: %.3f ms vs GEMM+q_gateup %.3f ms  [%s]\n", v, r, t, tsep,
                                std::memcmp(href.data(), hg.data(), hg.size() * 2) == 0 ? "bits identical" : "DIFFERS");
                }
            }
        }
            }
    }
    return 0;
}

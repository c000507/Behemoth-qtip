// H2D staging through the real HIP copier: correctness (readback == gathered rows) and throughput of the stager ring on a
// synthetic table (no checkpoint needed) or the real one. Needs ~16 MB of free VRAM on GPU 0.
// usage: qwen4_hip_stage_bench [MODEL_DIR]
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>

#include "../qwen4_hip_copier.hpp"

using namespace behemoth::q4;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char **argv) {
    try {
        Config c;
        c.vocab = 248320, c.eos = 248044, c.ngram = 3, c.heads_per_ngram = 8, c.seed = 1234, c.ngram_vocab_base = 10000000;
        NgramHash h = NgramHash::derive(c, 0);
        std::shared_ptr<NgramTable> t;
        if (argc > 1) {
            Config cc = Config::load(argv[1]);
            Checkpoint ck = Checkpoint::open(argv[1]);
            NgramTable::Options o;
            t = NgramTable::open(ck, cc, 1, o);
        } else {
            t = NgramTable::synthetic(h.total_rows(), 128, 1.f);
            std::mt19937_64 r(1);
            for (size_t i = 0; i < size_t(t->rows()) * 128; i += 8) {
                uint64_t v = r();
                std::memcpy(t->data() + i, &v, 8);
            }
        }
        NgramHost host(h, t);
        const int N = 2048;
        const size_t TB = host.token_bytes();
        uint8_t *dev;
        hipStream_t st;
        HipCopier::ck(hipSetDevice(0), "setdevice");
        HipCopier::ck(hipMalloc(&dev, 2 * size_t(N) * TB), "hipMalloc");
        HipCopier::ck(hipStreamCreate(&st), "stream");
        HipCopier cp;
        NgramStager stg(host, cp, 4, N, 8);
        std::mt19937_64 r(5);
        std::vector<int32_t> tok(size_t(N) * 33);
        for (auto &x : tok) x = int32_t(r() % uint64_t(c.vocab));
        PleSeqState s(h), ref(h);
        double t0 = now();
        bool ok = true;
        std::vector<uint8_t> back(size_t(N) * TB), want(size_t(N) * TB);
        for (int ch = 0; ch < 32; ++ch) {
            auto tk = stg.submit(s, tok.data() + size_t(ch) * N, N, dev + size_t(ch & 1) * N * TB, st);
            if (ch % 8 == 7) {  // verify a few chunks (readback syncs)
                stg.wait_enqueued(tk);
                HipCopier::ck(hipStreamSynchronize(st), "sync");
                HipCopier::ck(hipMemcpy(back.data(), dev + size_t(ch & 1) * N * TB, size_t(N) * TB, hipMemcpyDeviceToHost), "readback");
                PleSeqState rs = PleSeqState::from_tokens(h, tok.data(), size_t(ch) * N);
                host.stage(rs, tok.data() + size_t(ch) * N, size_t(N), want.data(), false, 4);
                ok &= back == want;
            }
        }
        HipCopier::ck(hipStreamSynchronize(st), "sync");
        const double dt = (now() - t0);
        std::printf("32 chunks x %d tokens (%.1f MB each) through stager+HIP: %.3f ms/chunk = %.2f M tok/s, %.2f GB/s H2D; readback %s\n", N,
                    double(N) * double(TB) / 1e6, dt / 32 * 1e3, 32.0 * N / dt / 1e6, 32.0 * double(N) * double(TB) / dt / 1e9, ok ? "OK" : "MISMATCH");
        // decode-sized: 1..64 tokens, round trip latency of submit -> enqueued
        for (int B : {1, 8, 64}) {
            double a = now();
            for (int i = 0; i < 500; ++i) {
                auto tk = stg.submit(s, tok.data(), B, dev, st);
                stg.wait_enqueued(tk);
            }
            std::printf("decode B=%2d: submit->enqueued %.1f us\n", B, (now() - a) / 500 * 1e6);
        }
        HipCopier::ck(hipStreamSynchronize(st), "sync");
        return ok ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}

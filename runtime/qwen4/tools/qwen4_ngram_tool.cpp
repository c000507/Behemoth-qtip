// N-gram host tool.
//   qwen4_ngram_tool dump  MODEL --layer L --tokens f.i32 --out PREFIX [--backing huge|mmap] [--chunks SEED] [--derive]
//        writes PREFIX.rows (uint32 [T][heads]) and PREFIX.emb (float32 [T][heads*row]) -- compare with qwen4_ngram_ref_check.py
//   qwen4_ngram_tool bench MODEL --layer L [--backing huge|mmap] [--threads 1,4,8,16] [--numa -1|-2|N] [--lock]
//        load time, hash / gather throughput (prefill chunk 2048, decode batches), end-to-end stager
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../qwen4_ngram.hpp"

using namespace behemoth::q4;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::vector<int32_t> read_i32(const std::string &p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    std::vector<int32_t> v(size_t(f.tellg()) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char *>(v.data()), std::streamsize(v.size() * 4));
    return v;
}

int main(int argc, char **argv) {
    if (argc < 3) return std::fprintf(stderr, "usage: %s dump|bench MODEL ...\n", argv[0]), 2;
    const std::string mode = argv[1], dir = argv[2];
    int layer = 1, numa = -1;
    std::string tokens, out, backing = "huge", threads_s = "1,4,8,16";
    bool derive = false, lock = false;
    unsigned seed = 0;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&] { return std::string(argv[++i]); };
        if (a == "--layer") layer = std::stoi(nx());
        else if (a == "--tokens") tokens = nx();
        else if (a == "--out") out = nx();
        else if (a == "--backing") backing = nx();
        else if (a == "--chunks") seed = unsigned(std::stoul(nx()));
        else if (a == "--derive") derive = true;
        else if (a == "--threads") threads_s = nx();
        else if (a == "--numa") numa = std::stoi(nx());
        else if (a == "--lock") lock = true;
    }
    try {
        Config c = Config::load(dir);
        Checkpoint ck = Checkpoint::open(dir);
        NgramTable::Options o;
        o.backing = backing == "mmap" ? NgramTable::Backing::Mmap : NgramTable::Backing::HugeCopy;
        o.numa = numa;
        o.lock = lock;
        auto t = NgramTable::open(ck, c, layer, o);
        std::printf("table: %lld rows x %d B, scale %.6g, backing %s, load %.2f s (%.2f GB/s)\n", (long long)t->rows(), t->row_bytes(), t->scale(),
                    backing.c_str(), t->load_seconds, double(t->resident_bytes()) / 1e9 / t->load_seconds);
        int k = 0;
        for (size_t i = 0; i < c.ple_layers_1based.size(); ++i)
            if (c.ple_layer(i) == layer) k = int(i);
        NgramHash h = ck.find("model.language_model.layers." + std::to_string(layer) + ".ple.ple_embedding.layer_multipliers") && !derive
                          ? NgramHash::from_checkpoint(ck, c, layer)
                          : NgramHash::derive(c, k);
        NgramHost host(h, t);
        if (mode == "dump") {
            auto tok = read_i32(tokens);
            std::mt19937 rng(seed);
            PleSeqState st(h);
            std::vector<uint32_t> rows;
            std::vector<float> emb;
            size_t pos = 0;
            while (pos < tok.size()) {  // arbitrary chunking exercises the state carry (prefill chunks / decode steps)
                size_t n = seed ? std::min<size_t>(tok.size() - pos, 1 + rng() % 37) : tok.size();
                std::vector<uint8_t> buf(n * host.token_bytes());
                const size_t r0 = rows.size();
                rows.resize(r0 + n * size_t(h.nheads));
                host.hash_rows(st, tok.data() + pos, n, rows.data() + r0);
                host.stage(st, tok.data() + pos, n, buf.data(), true, 4);
                const size_t e0 = emb.size();
                emb.resize(e0 + n * host.token_bytes());
                host.dequant(buf.data(), n, emb.data() + e0);
                pos += n;
            }
            std::ofstream(out + ".rows", std::ios::binary).write(reinterpret_cast<char *>(rows.data()), std::streamsize(rows.size() * 4));
            std::ofstream(out + ".emb", std::ios::binary).write(reinterpret_cast<char *>(emb.data()), std::streamsize(emb.size() * 4));
            std::printf("dumped %zu tokens\n", tok.size());
            return 0;
        }
        // ---- bench
        std::vector<int> thr;
        std::stringstream ss(threads_s);
        for (std::string x; std::getline(ss, x, ',');) thr.push_back(std::stoi(x));
        std::mt19937_64 rng(7);
        // realistic-ish tokens: Zipf-like over the vocab (hot rows stay cached) and uniform (worst case)
        auto make = [&](size_t n, bool zipf) {
            std::vector<int32_t> v(n);
            for (auto &x : v) {
                if (zipf) {
                    double u = std::uniform_real_distribution<double>(0, 1)(rng);
                    x = int32_t(std::pow(double(c.vocab), u)) % c.vocab;
                } else x = int32_t(rng() % uint64_t(c.vocab));
            }
            return v;
        };
        const size_t TB = host.token_bytes();
        std::printf("per token: %d heads x %d B = %zu B\n", h.nheads, t->row_bytes(), TB);
        for (bool zipf : {false, true}) {
            auto tok = make(2048 * 64, zipf);
            std::printf("--- tokens %s\n", zipf ? "zipf" : "uniform");
            std::vector<uint32_t> rows(tok.size() * size_t(h.nheads));
            PleSeqState st(h);
            double t0 = now();
            host.hash_rows(st, tok.data(), tok.size(), rows.data());
            double th = now() - t0;
            std::printf("hash only: %.2f M tokens/s (single thread)\n", double(tok.size()) / th / 1e6);
            std::vector<uint8_t> buf(2048 * TB);
            for (int nt : thr) {
                // prefill chunk: 2048 tokens
                t0 = now();
                for (int ch = 0; ch < 64; ++ch) t->gather(rows.data() + size_t(ch) * 2048 * size_t(h.nheads), 2048 * size_t(h.nheads), buf.data(), nt);
                double dt = (now() - t0) / 64;
                std::printf("gather prefill chunk 2048 tok, %2d thr: %.3f ms/chunk = %.2f M tok/s (%.2f GB/s staged)\n", nt, dt * 1e3,
                            2048.0 / dt / 1e6, double(2048 * TB) / dt / 1e9);
            }
            for (int B : {1, 4, 16, 64}) {
                const int reps = 2000;
                t0 = now();
                for (int r = 0; r < reps; ++r) {
                    const size_t off = size_t(r % 1000) * 64 * size_t(h.nheads);
                    t->gather(rows.data() + off, size_t(B) * size_t(h.nheads), buf.data(), 1);
                }
                double dt = (now() - t0) / reps;
                std::printf("gather decode B=%2d (1 thr): %.2f us/step = %.2f us/token\n", B, dt * 1e6, dt * 1e6 / B);
            }
        }
        // end-to-end: hash + gather + (host memcpy as H2D) through the stager ring
        {
            HostCopier cp;
            std::vector<uint8_t> dev(2048 * TB);
            NgramStager stg(host, cp, 4, 2048, 8);
            auto tok = make(2048 * 64, false);
            PleSeqState st(h);
            double t0 = now();
            for (int ch = 0; ch < 64; ++ch) {
                auto tk = stg.submit(st, tok.data() + size_t(ch) * 2048, 2048, dev.data(), nullptr);
                stg.wait_enqueued(tk);
            }
            double dt = (now() - t0) / 64;
            std::printf("stager end-to-end (8 gather thr, serialised): %.3f ms / 2048-token chunk = %.2f M tok/s\n", dt * 1e3, 2048.0 / dt / 1e6);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}

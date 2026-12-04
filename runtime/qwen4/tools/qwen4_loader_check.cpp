// Opens every shard of a Qwen4 checkpoint and verifies every expected tensor (name, dtype, shape, byte size), that no tensor is
// unclaimed (vision excluded), that the n-gram hash constants equal the formulas, and prints the TP memory plan.
// usage: qwen4_loader_check MODEL_DIR [--headers-json FILE] [--tp 2]
#include <cstdio>
#include <cstring>
#include <string>

#include "../qwen4_ngram.hpp"
#include "../qwen4_spec.hpp"

using namespace behemoth::q4;

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s MODEL_DIR [--headers-json FILE] [--tp N]\n", argv[0]);
        return 2;
    }
    std::string dir = argv[1], hj;
    int tp = 2;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--headers-json") && i + 1 < argc) hj = argv[++i];
        else if (!std::strcmp(argv[i], "--tp") && i + 1 < argc) tp = std::atoi(argv[++i]);
    }
    try {
        Config c = Config::load(dir);
        Checkpoint ck = hj.empty() ? Checkpoint::open(dir) : Checkpoint::from_headers_json(dir, hj);
        std::printf("config: %d layers (%d QSA, %d DeltaNet), hidden %d, %d experts top-%d, hc %d, ple layers", c.layers,
                    c.num_full(), c.layers - c.num_full(), c.hidden, c.experts, c.topk, c.hc);
        for (int id : c.ple_layers_1based) std::printf(" %d(0-based layer %d)", id, id - 1);
        std::printf(", fp8=%d block=%d, %zu not-converted modules\n", int(c.fp8), c.block, c.not_converted.size());
        std::printf("files: %zu present, %zu missing, %zu tensors with headers\n", ck.files.size(), ck.missing.size(), ck.tensors.size());
        CheckReport r = check_checkpoint(ck, c, tp);
        std::printf("expected %zu, found %zu, verified ok %zu, unverified (shard missing) %zu, vision (ignored) %zu\n", r.expected,
                    r.found, r.ok, r.unverified.size(), r.vision);
        for (size_t i = 0; i < r.problems.size() && i < 50; ++i) std::printf("PROBLEM %s\n", r.problems[i].c_str());
        for (size_t i = 0; i < r.unclaimed.size() && i < 50; ++i) std::printf("UNCLAIMED %s\n", r.unclaimed[i].c_str());
        std::printf("problems %zu, unclaimed %zu\n", r.problems.size(), r.unclaimed.size());
        // hash constants vs formulas
        int hash_bad = 0;
        if (hj.empty())
            for (size_t k = 0; k < c.ple_layers_1based.size(); ++k) {
                const int l = c.ple_layer(k);
                const std::string b = "model.language_model.layers." + std::to_string(l) + ".ple.ple_embedding.";
                if (!ck.find(b + "layer_multipliers")) {
                    std::printf("hash constants of layer %d: shard not present, skipped\n", l);
                    continue;
                }
                NgramHash a = NgramHash::from_checkpoint(ck, c, l), d = NgramHash::derive(c, int(k));
                std::printf("hash constants layer %d: checkpoint == derived: %s (mult0 %lld, vocab0 %lld, rows %lld)\n", l, a == d ? "yes" : "NO",
                            (long long)a.mult[0], (long long)a.vocab[0], (long long)a.total_rows());
                hash_bad += a == d ? 0 : 1;
            }
        const double GB = 1e9;
        std::printf("bytes (GB): total %.3f, host (n-gram table) %.3f, GPU rank0 %.3f rank1 %.3f (TP%d, vision excluded)\n", double(r.bytes_total) / GB,
                    double(r.host_bytes) / GB, double(r.rank_bytes[0]) / GB, double(r.rank_bytes[1]) / GB, tp);
        std::printf("by part (full / rank0 GB):\n");
        for (auto &kv : r.part_bytes)
            std::printf("  %-14s %8.3f / %8.3f\n", kv.first.c_str(), double(kv.second) / GB,
                        double(r.rank_part_bytes0.count(kv.first) ? r.rank_part_bytes0.at(kv.first) : 0) / GB);
        const bool ok = r.problems.empty() && r.unclaimed.empty() && !hash_bad;
        std::printf("%s\n", ok ? "LOADER CHECK PASSED" : "LOADER CHECK FAILED");
        return ok ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}

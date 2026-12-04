// Packs the experts of a layer for rank 0/1 (TP2) from a real checkpoint, re-verifies every byte against the source tensors
// with independent loops, and reports pack time. usage: qwen4_pack_check MODEL_DIR [--layer 0] [--mtp] [--threads 16]
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

#include "../qwen4_pack.hpp"

using namespace behemoth::q4;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    int layer = 0, threads = 16;
    bool mtp = false;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--layer")) layer = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads")) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--mtp")) mtp = true;
    }
    try {
        Config c = Config::load(argv[1]);
        Checkpoint ck = Checkpoint::open(argv[1]);
        const int B = c.block, tp = 2, H = c.hidden, I = c.moe_inter;
        long bad = 0, checked = 0;
        for (int rank = 0; rank < tp; ++rank) {
            const double t0 = now();
            ExpertPack p = pack_experts(ck, c, layer, mtp, rank, tp, threads);
            const double dt = now() - t0;
            std::printf("rank %d: pack layer %d%s: %.1f MiB in %.2f s (%.2f GB/s); F=%d, strides w13 %zu s13 %zu w2 %zu s2 %zu\n", rank, layer,
                        mtp ? " (mtp)" : "", double(p.blob.size()) / 1048576, dt, double(p.blob.size()) / 1e9 / dt, p.F, p.w13_stride, p.s13_stride,
                        p.w2_stride, p.s2_stride);
            const std::string base = (mtp ? "mtp.layers." : "model.language_model.layers.") + std::to_string(layer) + ".mlp.experts.";
            const int F = p.F;
            for (int e = 0; e < c.experts; ++e) {
                const std::string n = base + std::to_string(e) + ".";
                const uint8_t *g = ck.data(*ck.find(n + "gate_proj.weight")), *u = ck.data(*ck.find(n + "up_proj.weight")),
                              *d = ck.data(*ck.find(n + "down_proj.weight"));
                const float *gs = reinterpret_cast<const float *>(ck.data(*ck.find(n + "gate_proj.weight_scale_inv"))),
                            *us = reinterpret_cast<const float *>(ck.data(*ck.find(n + "up_proj.weight_scale_inv"))),
                            *ds = reinterpret_cast<const float *>(ck.data(*ck.find(n + "down_proj.weight_scale_inv")));
                const uint8_t *w13 = p.w13(e), *w2 = p.w2(e);
                const float *s13 = p.s13(e), *s2 = p.s2(e);
                for (int r = 0; r < F; ++r)
                    for (int k = 0; k < H; ++k) {
                        bad += w13[size_t(r) * H + k] != g[size_t(rank * F + r) * H + k];
                        bad += w13[size_t(F + r) * H + k] != u[size_t(rank * F + r) * H + k];
                        checked += 2;
                    }
                for (int r = 0; r < H; ++r)
                    for (int k = 0; k < F; ++k) {
                        bad += w2[size_t(r) * F + k] != d[size_t(r) * I + size_t(rank * F + k)];
                        ++checked;
                    }
                const int fb = F / B, hb = H / B;
                for (int r = 0; r < fb; ++r)
                    for (int k = 0; k < hb; ++k) {
                        bad += s13[r * hb + k] != gs[(rank * fb + r) * hb + k];
                        bad += s13[(fb + r) * hb + k] != us[(rank * fb + r) * hb + k];
                        checked += 2;
                    }
                for (int r = 0; r < hb; ++r)
                    for (int k = 0; k < fb; ++k) {
                        bad += s2[r * fb + k] != ds[r * (I / B) + rank * fb + k];
                        ++checked;
                    }
            }
        }
        std::printf("%ld values checked, %ld mismatches: %s\n", checked, bad, bad ? "FAILED" : "PASSED");
        return bad ? 1 : 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}

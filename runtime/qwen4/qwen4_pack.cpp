#include "qwen4_pack.hpp"

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace behemoth::q4 {

static std::vector<uint8_t> extract_raw(Checkpoint &ck, const std::string &name, const std::vector<int64_t> &shape, DType dt,
                                        const std::vector<Slice> &sl, bool cols_concat) {
    const TensorInfo *t = ck.find(name);
    if (!t) throw std::runtime_error("missing tensor " + name);
    const uint8_t *src = ck.data(*t);
    const size_t eb = dtype_bytes(dt);
    int64_t cols = 1;
    for (size_t i = 1; i < shape.size(); ++i) cols *= shape[i];
    std::vector<uint8_t> out;
    if (!cols_concat) {  // row slices: concatenated along dim 0; column slices (single) -> [rows][c1-c0]
        size_t total = 0;
        for (auto &s : sl) total += size_t(s.r1 - s.r0) * size_t(s.c1 - s.c0) * eb;
        out.resize(total);
        size_t o = 0;
        for (auto &s : sl) {
            const size_t rowb = size_t(s.c1 - s.c0) * eb;
            for (int64_t r = s.r0; r < s.r1; ++r, o += rowb)
                std::memcpy(out.data() + o, src + (size_t(r) * size_t(cols) + size_t(s.c0)) * eb, rowb);
        }
    }
    return out;
}

std::vector<uint8_t> extract(Checkpoint &ck, const Expected &e, const Config &c, int rank, int tp) {
    return extract_raw(ck, e.name, e.shape, e.dtype, tp_slices(e, c, rank, tp), false);
}

ExpertPack pack_experts(Checkpoint &ck, const Config &c, int layer, bool mtp, int rank, int tp, int threads) {
    ExpertPack p;
    p.E = c.experts, p.H = c.hidden;
    if (c.moe_inter % tp) throw std::runtime_error("moe_inter not divisible by tp");
    p.F = c.moe_inter / tp;
    const int B = c.block;
    if (p.F % B || p.H % B) throw std::runtime_error("expert shard not block aligned");
    auto up = [](size_t x) { return (x + 255) & ~size_t(255); };
    p.w13_stride = size_t(2 * p.F) * size_t(p.H);
    p.s13_stride = size_t(2 * p.F / B) * size_t(p.H / B) * 4;
    p.w2_stride = size_t(p.H) * size_t(p.F);
    p.s2_stride = size_t(p.H / B) * size_t(p.F / B) * 4;
    p.w13_off = 0;
    p.s13_off = up(p.w13_off + size_t(p.E) * p.w13_stride);
    p.w2_off = up(p.s13_off + size_t(p.E) * p.s13_stride);
    p.s2_off = up(p.w2_off + size_t(p.E) * p.w2_stride);
    p.blob.assign(up(p.s2_off + size_t(p.E) * p.s2_stride), 0);
    const std::string base = (mtp ? "mtp.layers." : "model.language_model.layers.") + std::to_string(layer) + ".mlp.experts.";
    const int64_t I = c.moe_inter, H = c.hidden;
    // slices of the rank in weight / scale (block) units
    const Slice gu_w{rank * p.F, (rank + 1) * p.F, 0, H}, gu_s{rank * p.F / B, (rank + 1) * p.F / B, 0, H / B};
    const Slice dn_w{0, H, rank * p.F, (rank + 1) * p.F}, dn_s{0, H / B, rank * p.F / B, (rank + 1) * p.F / B};
    std::atomic<int> next{0};
    std::atomic<bool> err{false};
    std::string msg;
    auto work = [&] {
        try {
            for (;;) {
                const int e = next.fetch_add(1);
                if (e >= p.E) return;
                const std::string n = base + std::to_string(e) + ".";
                auto put = [&](uint8_t *dst, const std::string &name, std::vector<int64_t> shape, DType dt, Slice s) {
                    auto v = extract_raw(ck, name, shape, dt, {s}, false);
                    std::memcpy(dst, v.data(), v.size());
                    return v.size();
                };
                uint8_t *w13 = p.w13(e);
                const size_t gb = put(w13, n + "gate_proj.weight", {I, H}, DType::F8E4M3, gu_w);
                put(w13 + gb, n + "up_proj.weight", {I, H}, DType::F8E4M3, gu_w);
                uint8_t *s13 = reinterpret_cast<uint8_t *>(p.s13(e));
                const size_t gsb = put(s13, n + "gate_proj.weight_scale_inv", {I / B, H / B}, DType::F32, gu_s);
                put(s13 + gsb, n + "up_proj.weight_scale_inv", {I / B, H / B}, DType::F32, gu_s);
                put(p.w2(e), n + "down_proj.weight", {H, I}, DType::F8E4M3, dn_w);
                put(reinterpret_cast<uint8_t *>(p.s2(e)), n + "down_proj.weight_scale_inv", {H / B, I / B}, DType::F32, dn_s);
            }
        } catch (const std::exception &ex) {
            if (!err.exchange(true)) msg = ex.what();
        }
    };
    std::vector<std::thread> th;
    for (int i = 1; i < threads; ++i) th.emplace_back(work);
    work();
    for (auto &t : th) t.join();
    if (err) throw std::runtime_error(msg);
    return p;
}

}  // namespace behemoth::q4

#include "qwen4_pack.hpp"

#include <atomic>
#include <cmath>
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

// ------------------------------------------------------------------------------------------------ NVFP4 routed experts
namespace {
struct Nvfp4Names {
    const TensorInfo *packed = nullptr, *scale = nullptr, *global = nullptr;
};
// mod = "...experts.<e>.gate_proj"; null packed: not an NVFP4 module
Nvfp4Names nvfp4_find(const Checkpoint &ck, const std::string &mod) {
    Nvfp4Names n;
    if (const TensorInfo *p = ck.find(mod + ".weight_packed")) {
        n.packed = p;
        n.global = ck.find(mod + ".weight_global_scale");
    } else if (const TensorInfo *w = ck.find(mod + ".weight"); w && w->dtype == DType::U8) {
        n.packed = w;
        n.global = ck.find(mod + ".weight_scale_2");
    }
    if (n.packed) n.scale = ck.find(mod + ".weight_scale");
    return n;
}
std::string shape_str(const TensorInfo &t) {
    std::string s = t.dtype_str + " [";
    for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? "," : "") + std::to_string(t.shape[i]);
    return s + "]";
}
}  // namespace

ExpertFormat expert_format(const Checkpoint &ck, int layer, bool mtp) {
    const std::string mod = (mtp ? "mtp.layers." : "model.language_model.layers.") + std::to_string(layer) + ".mlp.experts.0.gate_proj";
    if (nvfp4_find(ck, mod).packed) return ExpertFormat::NVFP4;
    const TensorInfo *w = ck.find(mod + ".weight");
    if (!w) throw std::runtime_error("missing tensor " + mod + ".weight (and no NVFP4 " + mod + ".weight_packed)");
    if (w->dtype == DType::F8E4M3) return ExpertFormat::FP8;
    throw std::runtime_error("unsupported routed expert format: " + mod + ".weight is " + shape_str(*w) +
                             " (supported: F8_E4M3 + weight_scale_inv, NVFP4 U8 weight_packed / weight + weight_scale + global scale)");
}

void nvfp4_repack_codes(const uint8_t *src, size_t stride, int c0, int rows, int n, uint8_t *dst) {
    if (n % 128 || c0 % 16) throw std::runtime_error("nvfp4_repack_codes: n % 128, c0 % 16");
    for (int r = 0; r < rows; ++r) {
        const uint8_t *s = src + size_t(r) * stride + c0 / 2;
        uint8_t *d = dst + size_t(r) * (n / 2);
        for (int kb = 0; kb < n / 128; ++kb)
            for (int hh = 0; hh < 2; ++hh)
                for (int q = 0; q < 8; ++q) {
                    uint32_t in;  // 8 consecutive elements: nibble e at bits 4e
                    std::memcpy(&in, s + kb * 64 + q * 8 + hh * 4, 4);
                    uint32_t out = 0;
                    for (int j = 0; j < 4; ++j) out |= (((in >> (4 * j)) & 15u) | (((in >> (4 * (4 + j))) & 15u) << 4)) << (8 * j);
                    std::memcpy(d + kb * 64 + hh * 32 + q * 4, &out, 4);
                }
    }
}
void nvfp4_repack_scales(const uint8_t *src, size_t stride, int w0, int rows, int n, uint8_t *dst) {
    if (n % 128 || rows % 16) throw std::runtime_error("nvfp4_repack_scales: n % 128, rows % 16");
    const int nkb = n / 128;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *s = src + size_t(r) * stride + w0;
        uint8_t *d = dst + size_t(r >> 4) * nkb * 128 + ((r >> 3) & 1) * 64 + (r & 7);
        for (int kb = 0; kb < nkb; ++kb)
            for (int q = 0; q < 8; ++q) d[size_t(kb) * 128 + q * 8] = s[kb * 8 + q];
    }
}

ExpertPackNvfp4 pack_experts_nvfp4(Checkpoint &ck, const Config &c, int layer, bool mtp, int rank, int tp, int threads) {
    ExpertPackNvfp4 p;
    p.E = c.experts, p.H = c.hidden;
    if (c.moe_inter % tp) throw std::runtime_error("moe_inter not divisible by tp");
    p.F = c.moe_inter / tp;
    if (p.F % 128 || p.H % 128) throw std::runtime_error("NVFP4 expert shard not a multiple of 128");
    auto up = [](size_t x) { return (x + 255) & ~size_t(255); };
    const int H = p.H, F = p.F, I = c.moe_inter;
    p.w13_stride = size_t(2 * F) * (H / 2);
    p.c13_stride = size_t(2 * F) * (H / 16);
    p.w2_stride = size_t(H) * (F / 2);
    p.c2_stride = size_t(H) * (F / 16);
    p.w13_off = 0;
    p.c13_off = up(p.w13_off + size_t(p.E) * p.w13_stride);
    p.w2_off = up(p.c13_off + size_t(p.E) * p.c13_stride);
    p.c2_off = up(p.w2_off + size_t(p.E) * p.w2_stride);
    p.g13_off = up(p.c2_off + size_t(p.E) * p.c2_stride);
    p.g2_off = up(p.g13_off + size_t(p.E) * 8);
    p.blob.assign(up(p.g2_off + size_t(p.E) * 4), 0);
    const std::string base = (mtp ? "mtp.layers." : "model.language_model.layers.") + std::to_string(layer) + ".mlp.experts.";
    std::atomic<int> next{0};
    std::atomic<bool> err{false};
    std::string msg;
    // one matrix [m][n]: rows [r0, r0 + rows), columns [c0, c0 + cols) -> dst nibbles / scales, returns the global scale
    auto put = [&](const std::string &mod, int m, int n, int r0, int rows, int c0, int cols, uint8_t *dw, uint8_t *dc) {
        const Nvfp4Names t = nvfp4_find(ck, mod);
        if (!t.packed) throw std::runtime_error("NVFP4 expert tensor missing: " + mod + ".weight_packed (or U8 .weight)");
        if (!t.scale || !t.global) throw std::runtime_error("NVFP4 expert " + mod + ": weight_scale / global scale tensor missing");
        if (t.packed->dtype != DType::U8 || t.packed->shape != std::vector<int64_t>{m, n / 2})
            throw std::runtime_error("NVFP4 " + mod + " packed weights: " + shape_str(*t.packed) + ", expected U8 [" + std::to_string(m) + "," +
                                     std::to_string(n / 2) + "]");
        if (t.scale->dtype != DType::F8E4M3 || t.scale->shape != std::vector<int64_t>{m, n / 16})
            throw std::runtime_error("NVFP4 " + mod + ".weight_scale: " + shape_str(*t.scale) + ", expected F8_E4M3 [" + std::to_string(m) + "," +
                                     std::to_string(n / 16) + "]");
        int64_t gel = 1;
        for (int64_t d : t.global->shape) gel *= d;
        if (t.global->dtype != DType::F32 || gel != 1) throw std::runtime_error("NVFP4 " + mod + " global scale: " + shape_str(*t.global) + ", expected one F32");
        float g;
        std::memcpy(&g, ck.data(*t.global), 4);
        if (!(g > 0.f) || !std::isfinite(g)) throw std::runtime_error("NVFP4 " + mod + ": global scale not finite / positive");
        const uint8_t *pw = ck.data(*t.packed), *ps = ck.data(*t.scale);
        for (int r = r0; r < r0 + rows; ++r) {
            const uint8_t *s = ps + size_t(r) * (n / 16) + c0 / 16;
            for (int i = 0; i < cols / 16; ++i)
                if (s[i] & 0x80 || (s[i] & 0x7f) == 0x7f) throw std::runtime_error("NVFP4 " + mod + ".weight_scale: negative / NaN e4m3 scale");
        }
        nvfp4_repack_codes(pw + size_t(r0) * (n / 2), size_t(n / 2), c0, rows, cols, dw);
        nvfp4_repack_scales(ps + size_t(r0) * (n / 16), size_t(n / 16), c0 / 16, rows, cols, dc);
        return g;
    };
    auto work = [&] {
        try {
            for (;;) {
                const int e = next.fetch_add(1);
                if (e >= p.E || err) return;
                const std::string n = base + std::to_string(e) + ".";
                uint8_t *b = p.blob.data();
                uint8_t *w13 = b + p.w13_off + size_t(e) * p.w13_stride, *c13 = b + p.c13_off + size_t(e) * p.c13_stride;
                float g[2];
                g[0] = put(n + "gate_proj", I, H, rank * F, F, 0, H, w13, c13);
                g[1] = put(n + "up_proj", I, H, rank * F, F, 0, H, w13 + p.w13_stride / 2, c13 + p.c13_stride / 2);
                std::memcpy(b + p.g13_off + size_t(e) * 8, g, 8);
                const float gd = put(n + "down_proj", H, I, 0, H, rank * F, F, b + p.w2_off + size_t(e) * p.w2_stride,
                                     b + p.c2_off + size_t(e) * p.c2_stride);
                std::memcpy(b + p.g2_off + size_t(e) * 4, &gd, 4);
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

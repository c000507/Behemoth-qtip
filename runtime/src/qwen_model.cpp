// Qwen3.5 single-GPU QTIP runtime model. Loads the qtip_quant output (trellis linears + bf16 small
// tensors), runs hybrid Gated DeltaNet / gated full attention layers with a bf16 KV cache and
// per-layer fp32 delta state. Correctness-first: every projection goes through the trellis GEMV/WMMA
// kernels (rotate -> matmul -> slice sum -> hadU -> SV), the lm_head is a bf16 GEMM on the embedding.
#include "behemoth/qwen_model.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <map>
#include <mutex>
#include <thread>
#include <cctype>
#include <functional>
#include <sys/syscall.h>
#include <unistd.h>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "behemoth/checkpoint.hpp"
#include "behemoth/qtip.hpp"
#include "behemoth/qtip_gpu.hpp"
#include "behemoth/qwen_kernels.hpp"
#include "behemoth/qwen_batch.hpp"
#include "behemoth/qwen_hess.hpp"
#include "behemoth/qwen4_kernels.hpp"
#include "qwen4_spec.hpp"
#include "qwen4_pack.hpp"
#include "qwen4_ngram.hpp"
#include "behemoth/qwen4_ple.hpp"
#include "behemoth/qwen4_sparse.hpp"

static bool env_zero(const char *name) {  // opt-out switch: QWEN_X=0 disables, unset / anything else enables
    const char *e = std::getenv(name);
    return e && e[0] == '0';
}
namespace behemoth {
// Minimal safetensors-directory reader for the qwen path (behemoth::Checkpoint validates the
// Mistral config and cannot load qwen3_5 checkpoints).
using json = nlohmann::json;
struct QwenCheckpoint {
    std::filesystem::path root;
    std::map<std::string, std::string> index;
    mutable std::map<std::string, std::shared_ptr<SafeTensorFile>> files;

    explicit QwenCheckpoint(std::filesystem::path p) : root(std::move(p)) {
        std::ifstream f(root / "model.safetensors.index.json");
        if (!f) throw std::runtime_error("no model.safetensors.index.json in " + root.string());
        json idx = json::parse(f);
        for (auto it = idx["weight_map"].begin(); it != idx["weight_map"].end(); ++it)
            index[it.key()] = it.value();
    }
    const SafeTensorFile &tensor(const std::string &name) const {
        auto it = index.find(name);
        if (it == index.end()) throw std::runtime_error("tensor not found: " + name);
        auto &ptr = files[it->second];
        if (!ptr) ptr = std::make_shared<SafeTensorFile>(root / it->second);
        return *ptr;
    }
    std::vector<BFloat16> bf16(const std::string &name) const {
        auto v = tensor(name).floats(name);
        std::vector<BFloat16> r(v.size());
        for (size_t i = 0; i < v.size(); ++i) r[i] = BFloat16(v[i]);
        return r;
    }
};
}  // namespace behemoth

namespace behemoth {
namespace {

json read_json(const std::filesystem::path &p) {
    std::ifstream f(p);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    return json::parse(f);
}

std::vector<uint16_t> bf16_raw(const QwenCheckpoint &ck, const std::string &name) {
    auto v = ck.bf16(name);
    std::vector<uint16_t> r(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        float x = float(v[i]);
        uint32_t u;
        std::memcpy(&u, &x, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        r[i] = uint16_t(u >> 16);
    }
    return r;
}
// Row ranges x column window of a row-major [*][ncols] tensor of esz-byte elements (tensor parallel
// weight shards). rows empty -> all rows (nrows); nc < 0 -> all columns.
struct Slice {
    std::vector<std::pair<int, int>> rows;  // (first, count)
    int c0 = 0, nc = -1;
    int nrows(int full) const {
        if (rows.empty()) return full;
        int n = 0;
        for (auto &r : rows) n += r.second;
        return n;
    }
    int ncols(int full) const { return nc < 0 ? full : nc; }
    bool whole() const { return rows.empty() && nc < 0; }
    Slice blocks(int b) const {  // the same slice in units of b x b blocks (fp8 scales)
        Slice o;
        auto chk = [&](int v) {
            if (v % b) throw std::runtime_error("tensor-parallel slice not aligned to fp8 scale blocks");
            return v / b;
        };
        for (auto &r : rows) o.rows.push_back({chk(r.first), chk(r.second)});
        o.c0 = nc < 0 ? 0 : chk(c0);
        o.nc = nc < 0 ? -1 : chk(nc);
        return o;
    }
};
template <class T>
std::vector<T> slice2d(const T *src, int nrows, int ncols, const Slice &sl) {
    const int oc = sl.ncols(ncols);
    std::vector<std::pair<int, int>> rr = sl.rows.empty() ? std::vector<std::pair<int, int>>{{0, nrows}} : sl.rows;
    std::vector<T> out;
    out.reserve(size_t(sl.nrows(nrows)) * oc);
    for (auto &r : rr) {
        if (r.first < 0 || r.first + r.second > nrows || sl.c0 + oc > ncols)
            throw std::runtime_error("tensor-parallel slice out of range");
        for (int i = r.first; i < r.first + r.second; ++i)
            out.insert(out.end(), src + size_t(i) * ncols + sl.c0, src + size_t(i) * ncols + sl.c0 + oc);
    }
    return out;
}
}  // namespace

QwenRuntimeConfig QwenRuntimeConfig::read(const std::filesystem::path &dir) {
    json j = read_json(dir / "config.json");
    const json &t = j.contains("text_config") ? j["text_config"] : j;
    std::string mt = j.value("model_type", std::string(""));
    const bool is_q4 = mt == "qwen4_moe" || t.value("model_type", "") == "qwen4_moe_text";
    if (!is_q4 && mt != "qwen3_5" && mt != "qwen3_5_moe" && t.value("model_type", "") != "qwen3_5_text")
        throw std::runtime_error("not a qwen3_5 / qwen4 checkpoint: " + dir.string());
    QwenRuntimeConfig c;
    c.q4 = is_q4;
    c.hidden = t.at("hidden_size");
    c.layers = t.at("num_hidden_layers");
    c.vocab = t.at("vocab_size");
    c.eps = t.value("rms_norm_eps", 1e-6f);
    c.nq = t.at("num_attention_heads");
    c.nkv = t.at("num_key_value_heads");
    c.hd = t.value("head_dim", c.hidden / c.nq);
    c.attn_output_gate = t.value("attn_output_gate", true);
    c.lin_nk = t.at("linear_num_key_heads");
    c.lin_kd = t.at("linear_key_head_dim");
    c.lin_nv = t.at("linear_num_value_heads");
    c.lin_vd = t.at("linear_value_head_dim");
    c.conv_k = t.value("linear_conv_kernel_dim", 4);
    c.tied = t.value("tie_word_embeddings", false);
    float partial = 0.25f, theta = 1e7f;
    if (t.contains("rope_parameters")) {
        partial = t["rope_parameters"].value("partial_rotary_factor", partial);
        theta = t["rope_parameters"].value("rope_theta", theta);
    }
    partial = t.value("partial_rotary_factor", partial);
    theta = t.value("rope_theta", theta);
    c.theta = theta;
    c.rot_dim = int(float(c.hd) * partial) & ~1;
    c.num_experts = t.value("num_experts", t.value("n_routed_experts", 0));
    c.inter = t.value("intermediate_size", t.value("moe_intermediate_size", 0));
    if (c.num_experts > 0) {
        c.topk = t.value("num_experts_per_tok", t.value("n_experts_per_tok", 8));
        c.moe_inter = t.value("moe_intermediate_size", c.inter);
        c.inter = c.moe_inter;
        c.shared_inter = t.value("shared_expert_intermediate_size", c.moe_inter);
        c.shared_gate = t.value("shared_expert_gated", true);
        std::string scoring = t.value("scoring_func", "softmax");
        if (scoring != "softmax")
            throw std::runtime_error("only softmax router scoring supported (got " + scoring + ")");
    }
    if (c.q4) {
        c.hc = t.value("hc_count", 4);
        c.hc_lr = t.value("hc_lowrank", 256);
        c.idx_nh = t.value("indexer_n_heads", 4);
        c.idx_dim = t.value("indexer_head_dim", 128);
        c.idx_ratio = t.value("indexer_compress_ratio", 4);
        c.idx_budget = t.value("indexer_budget", 2048);
        c.gate_sigmoid = t.value("output_gate_type", std::string("silu")) == "sigmoid";
        if (t.contains("ple_layer_ids") && !t["ple_layer_ids"].empty()) c.ple_layer = int(t["ple_layer_ids"][0]) - 1;
        c.shared_gate = true;
    }
    c.full_attn.assign(size_t(c.layers), 0);
    if (t.contains("layer_types") && !t["layer_types"].is_null()) {
        for (int i = 0; i < c.layers; ++i)
            c.full_attn[size_t(i)] = (t["layer_types"][size_t(i)] == "full_attention") ? 1 : 0;
    } else {
        int interval = t.value("full_attention_interval", 4);
        for (int i = 0; i < c.layers; ++i) c.full_attn[size_t(i)] = ((i + 1) % interval == 0) ? 1 : 0;
    }
    return c;
}

// ------------------------------------------------------------------ impl
struct QwenStage {
    // One linear: either a QTIP trellis (rotate -> matmul -> slice sum -> hadU -> SV epilogue) or a
    // plain bf16 [out][in] weight (unquantized checkpoints; the bf16-vs-quantized comparison then
    // runs the identical surrounding code).
    struct Linear {
        qtip::GpuLinear lin;
        DeviceBuffer<float> sv;  // [out]
        bool bf16 = false;
        int m = 0, n = 0;               // bf16 dims
        DeviceBuffer<uint16_t> w;       // bf16 weights [m][n]
        DeviceBuffer<float> su;         // trellis: input SU (per-Hessian-group shared)
        bool fp8 = false;               // E4M3 [m][n] + 128x128 block scales (bf16 flag also set)
        DeviceBuffer<uint8_t> w8;
        DeviceBuffer<float> ws;
        // NVFP4 (W4A8): tile16 repack of the e2m1 codes [m][n/2] and e4m3 scales [m][n/16] (q_w4_repack: m * n * 0.5625 bytes), f32 global scale per 128 rows
        bool fp4 = false;
        DeviceBuffer<uint8_t> w4;
        DeviceBuffer<float> g4;
        // row-wise concatenation of linears sharing the input (output rows [off, off + part.m) of each part); `own`
        // holds parts built at load, `view` points at them (or, in sweep mode, at the layer's own linears)
        std::vector<Linear> own;
        std::vector<const Linear *> view;
        int rows() const { return bf16 ? m : lin.rows; }
        int in_dim() const { return bf16 ? n : lin.in; }
    };
    struct LayerW {
        bool full = false;
        bool moe = false;
        Linear lq, lk, lv, lo, lgate, lup, ldown;   // full attention + dense mlp
        Linear l_in_qkv, l_in_z, l_out;                 // linear attention (b/a stay bf16)
        // fp8 checkpoints: input-sharing linears fused row-wise (one W8A8 GEMM): q|k|v, qkv|z, gate|up
        Linear f_qkv, f_qkvz, f_gu;
        bool fused = false;
        // NVFP4 sweep mode (QWEN_NVFP4_SIDE): the fp4 alternates of the linears above; set_fp4 swaps a tensor's
        // active (in the l* slot, which f_* view) and alternate versions
        Linear lq4, lk4, lv4, lo4, lgate4, lup4, ldown4, l_in_qkv4, l_in_z4, l_out4;
        bool sweep = false;
        unsigned fp4_mask = 0;
        std::vector<Linear> e_gate, e_up, e_down;       // MoE routed experts
        Linear sh_gate, sh_up, sh_down;                 // MoE shared expert
        DeviceBuffer<uint16_t> w_router;                // MoE router bf16 [E][H]
        DeviceBuffer<uint16_t> w_sg;                    // shared_expert_gate bf16 [H]
        DeviceBuffer<uint16_t> w_ba;                     // [2*nv][hidden] bf16 in_proj_b|a
        DeviceBuffer<uint16_t> ln_in, ln_post;      // raw zc weights (kernels add 1)
        DeviceBuffer<uint16_t> q_norm, k_norm;      // full attention (raw zc)
        DeviceBuffer<uint16_t> conv_w, dn_norm;     // linear attention
        DeviceBuffer<float> a_dt;                   // [2nv] = A_log | dt_bias
        DeviceBuffer<float> ring, dstate;           // per-layer delta state (f32)
        // KV cache [pool rows][nkv][hd]: bf16, or e4m3 bytes + fp32 scale per (row, kv head) (kv_k8 / kv_v8)
        DeviceBuffer<uint8_t> kc, vc;
        DeviceBuffer<float> ksc, vsc;
        // ---- Qwen4 (cfg.q4): hyper-connections (attn / mlp), router (+ shared gate row), packed FP8 experts (TP shard), indexer
        DeviceBuffer<uint16_t> hca_g, hca_d, hca_u, hca_i, hcm_g, hcm_d, hcm_u, hcm_i;
        DeviceBuffer<uint8_t> hca_d8, hca_u8, hcm_d8, hcm_u8;  // QWEN4_HC_FP8: fp8 copies (128x128 block scales below)
        DeviceBuffer<float> hca_ds, hca_us, hcm_ds, hcm_us;
        DeviceBuffer<uint16_t> q4_router;                       // [272][2048]: router rows, shared_expert_gate row, zero pad
        DeviceBuffer<uint8_t> q4_ex;                            // one blob: w13 | s13 | w2 | s2 (ExpertPack layout)
        DeviceBuffer<uint8_t> q4_sh_w;                          // shared expert fp8: wgu [2Il][2048] | wd [2048][Il]
        DeviceBuffer<float> q4_sh_s;                            // scales: sgu [2Il/128][16] | sd [16][Il/128]
        Q4MoeWeights q4_moe;
        DeviceBuffer<uint16_t> idx_qln, idx_kln;                // indexer norms (replicated)
        Linear idx_lin;                                         // indexer qk projection [640][2048] bf16
        DeviceBuffer<uint16_t> kidx, idx_ring;                  // compressed group-key pool [pages*16][128], raw-key ring [slots][8][128]
    };
    // KV cache element types (QWEN_KV = bf16 | k8v16 | fp8 (K and V e4m3) | k16v8), read once at pool setup
    bool kv_k8 = false, kv_v8 = false;
    void read_kv_mode() {
        const char *e = std::getenv("QWEN_KV");
        const std::string m = e ? e : "bf16";
        if (m == "bf16") kv_k8 = kv_v8 = false;
        else if (m == "fp8" || m == "k8v8") kv_k8 = kv_v8 = true;
        else if (m == "k8v16" || m == "k8") kv_k8 = true, kv_v8 = false;
        else if (m == "k16v8") kv_k8 = false, kv_v8 = true;
        else throw std::runtime_error("QWEN_KV: expected bf16 | k8v16 | fp8 | k16v8, got " + m);
    }
    QKvCache kvc(LayerW &w) {
        QKvCache c;
        c.k = w.kc.data();
        c.v = w.vc.data();
        c.ks = kv_k8 ? w.ksc.data() : nullptr;
        c.vs = kv_v8 ? w.vsc.data() : nullptr;
        return c;
    }
    // bytes of one pool row (all kv heads) of K / V
    size_t k_row_bytes() const { return size_t(cfg.nkv) * (kv_k8 ? cfg.hd + 4 : cfg.hd * 2); }
    size_t v_row_bytes() const { return size_t(cfg.nkv) * (kv_v8 ? cfg.hd + 4 : cfg.hd * 2); }
    QwenRuntimeConfig cfg;
    int device = 0, chunk = 256;
    // pipeline stage: layers [l_begin, l_end); first stage embeds, last stage owns norm + lm_head
    int l_begin = 0, l_end = 0;
    bool first = true, last = true;
    QwenStage *prev = nullptr, *next = nullptr;
    // done_ev: this stage's chunk finished (next stage may read `state`); took_ev: this stage has
    // copied the previous stage's state (previous stage may overwrite it). No host syncs.
    hipEvent_t done_ev{}, took_ev{};
    bool p2p = false;            // this device can read the peer / previous stage's memory
    int *tok_pinned = nullptr;   // pinned host staging for decode tokens
    DeviceBuffer<uint16_t> wtmp;  // fp8 prefill (legacy path): dequantised weight of the current linear
    DeviceBuffer<uint8_t> xq8;    // W8A8: fp8 activations [chunk][max in] + per-128 scales
    DeviceBuffer<float> xqs, gpart;
    Linear lm8;                   // fp8 lm_head (block-quantised at load) unless QWEN_LMHEAD_BF16
    // qwen4 MTP drafts over the vocabulary prefix [0, 2 * dlm_n) only (QWEN4_DRAFT_VOCAB = dlm_n): rank 0 its own lm8 rows [0, dlm_n),
    // rank 1 a copy of rows [dlm_n, 2 * dlm_n) (from rank 0's shard). Drafts only: verification uses the full head.
    int dlm_n = 0, dlm_voff = 0;
    const uint8_t *dlm_p = nullptr;
    const float *dlm_s = nullptr;
    DeviceBuffer<uint8_t> dlm_w8;
    DeviceBuffer<float> dlm_ws;
    // ---- MTP speculative decoding (mtp.* weights; loaded when want_mtp)
    bool want_mtp = false, has_mtp = false, mtp_prefill = false;
    LayerW mtpw;                  // the MTP decoder layer (gated full attention + dense MLP, own KV pages)
    Linear mtp_fc;                // fp8 [H][2H]: [enorm(embed(t+1)) | hnorm(h_t)] -> H
    DeviceBuffer<uint16_t> mtp_norm, mtp_enorm, mtp_hnorm;
    static constexpr int HS = 4;   // hidden rows kept per slot (>= max draft depth + 1)
    DeviceBuffer<uint16_t> hslot;  // [slots*HS][H] post-final-norm hidden of position p at row slot*HS + p % HS
    DeviceBuffer<uint16_t> mchain; // [slots][H] post-norm MTP output of the slot's last draft row (chained drafts)
    DeviceBuffer<uint16_t> mstate, mx, mh;  // MTP residual [R][H], fc input [R][2H], post-norm hidden [R][H]
    DeviceBuffer<int> mtok_d;     // prefill: next tokens of the chunk rows
    std::vector<int> seg_next;    // prefill: next prompt token after each segment (-1: not known yet)
    int next0 = -1;               // same for a single-segment chunk
    const std::vector<int> *phys = nullptr;  // slot -> DeltaNet state entry (host, owned by Impl)
    int sent(int slot) const { return phys ? (*phys)[size_t(slot)] : slot; }
    void mtp_input(int rows, const int *tok_d, const uint16_t *h, uint16_t *out);

    // device-flag all-reduce (q_ar_push / q_ar_pull_add)
    char *ar_host = nullptr;      // [AR_SLOTS][ar_slot_bytes] pinned
    unsigned *ar_flags = nullptr; // [AR_SLOTS][16] pinned
    unsigned *ar_cons = nullptr;  // [AR_SLOTS][16] pinned: round s + 1 once this rank's H2D consumed the peer's slot of round s (QWEN4_PF_AR2)
    DeviceBuffer<unsigned> ar_ctr;  // [0] seq, [1] push ctr, [2] pull ctr
    long ar_slot_bytes = 0;
    unsigned ar_hseq = 0;         // host mirror of the device exchange counter (slot of DMA pulls)
    static constexpr int AR_SLOTS = 4;
    hipStream_t stream{};
    qtip::DenseMatmul dense;
    qtip::GpuCodebook codebook;
    std::vector<LayerW> layers;
    DeviceBuffer<uint16_t> embed, final_norm, lm_head_w;  // lm_head_w empty -> tied (use embed)
    // scratch (sized for chunk rows)
    DeviceBuffer<uint16_t> state, h_norm, u, q, k, v, gate, attn_out, o_in, gu, eX;
    DeviceBuffer<float> partial, z, z2, logits_d;
    DeviceBuffer<float> attn_part;  // split-K attention partials
    DeviceBuffer<float> ones_f;  // all-1 "SV" for every bf16 linear epilogue (widest output, incl. q_proj)
    // MoE scratch
    DeviceBuffer<float> rlog, rwts, y_moe, sg_logit, slot_w;
    DeviceBuffer<int> rids, rcnt, rbase, rrun, slot_tok;
    DeviceBuffer<int> tokens_d;
    std::vector<float> logits_h, logits_all;
    size_t max_slices = 0;
    // "model.layers." (quantized checkpoints written by qtip_quant) or "model.language_model.layers."
    // (original HF Qwen3.5 checkpoints, loaded through the bf16-linear fallback)
    std::string layer_prefix = "model.layers.";

    void load(const std::filesystem::path &dir);
    qtip::HostLinear load_host(const QwenCheckpoint &ck, int layer, const std::string &name, int in, int out);
    void upload_linear(Linear &L, const qtip::HostLinear &h);
    // dst = row-wise concatenation of fp8 linears sharing the input (parts released)
    static void fuse_fp8(Linear &dst, std::initializer_list<Linear *> parts) {
        size_t wb = 0, sb = 0;
        dst.bf16 = dst.fp8 = true;
        dst.m = 0;
        dst.n = (*parts.begin())->n;
        for (Linear *p : parts) {
            if (!p->fp8 || p->n != dst.n || p->m % 128) throw std::runtime_error("fuse_fp8: incompatible parts");
            wb += p->w8.size();
            sb += p->ws.size();
            dst.m += p->m;
        }
        dst.w8.resize(wb);
        dst.ws.resize(sb);
        size_t ow = 0, os = 0;
        for (Linear *p : parts) {
            HIP_CHECK(hipMemcpy(dst.w8.data() + ow, p->w8.data(), p->w8.bytes(), hipMemcpyDeviceToDevice));
            HIP_CHECK(hipMemcpy(dst.ws.data() + os, p->ws.data(), p->ws.bytes(), hipMemcpyDeviceToDevice));
            ow += p->w8.size();
            os += p->ws.size();
            *p = Linear{};
        }
    }
    static void fuse_fp4(Linear &dst, std::initializer_list<Linear *> parts) {
        size_t wb = 0, gb = 0;
        dst.fp4 = dst.bf16 = true;
        dst.m = 0;
        dst.n = (*parts.begin())->n;
        for (Linear *p : parts) {
            if (!p->fp4 || p->n != dst.n || p->m % 128) throw std::runtime_error("fuse_fp4: incompatible parts");
            wb += p->w4.size();
            gb += p->g4.size();
            dst.m += p->m;
        }
        dst.w4.resize(wb);
        dst.g4.resize(gb);
        size_t ow = 0, og = 0;
        for (Linear *p : parts) {
            HIP_CHECK(hipMemcpy(dst.w4.data() + ow, p->w4.data(), p->w4.bytes(), hipMemcpyDeviceToDevice));
            HIP_CHECK(hipMemcpy(dst.g4.data() + og, p->g4.data(), p->g4.bytes(), hipMemcpyDeviceToDevice));
            ow += p->w4.size();
            og += p->g4.size();
            *p = Linear{};
        }
    }
    // dst = the parts as ONE input-sharing linear. All fp8 / all fp4: one fused GEMM; mixed: runs of equal
    // kind are fused, a run per launch (dst.own / dst.view). `borrow`: sweep mode, the parts stay in place and dst
    // only views them.
    static void fuse_any(Linear &dst, std::vector<Linear *> parts, bool borrow) {
        dst = Linear{};
        dst.bf16 = true;
        dst.n = parts[0]->n;
        for (Linear *p : parts) dst.m += p->m;
        if (borrow) {
            for (Linear *p : parts) dst.view.push_back(p);
            return;
        }
        bool all8 = true, all4 = true;
        for (Linear *p : parts) {
            all8 = all8 && p->fp8;
            all4 = all4 && p->fp4;
        }
        const int m = dst.m;
        if (all8) {
            Linear d;
            if (parts.size() == 3) fuse_fp8(d, {parts[0], parts[1], parts[2]});
            else fuse_fp8(d, {parts[0], parts[1]});
            dst = std::move(d);
            return;
        }
        if (all4) {
            Linear d;
            if (parts.size() == 3) fuse_fp4(d, {parts[0], parts[1], parts[2]});
            else fuse_fp4(d, {parts[0], parts[1]});
            dst = std::move(d);
            return;
        }
        // mixed kinds: merge adjacent runs
        std::vector<Linear> runs;
        for (size_t i = 0; i < parts.size();) {
            size_t j = i + 1;
            while (j < parts.size() && parts[j]->fp4 == parts[i]->fp4) ++j;
            Linear r;
            if (j - i == 1) r = std::move(*parts[i]);
            else if (parts[i]->fp4) {
                if (j - i == 3) fuse_fp4(r, {parts[i], parts[i + 1], parts[i + 2]});
                else fuse_fp4(r, {parts[i], parts[i + 1]});
            } else {
                if (j - i == 3) fuse_fp8(r, {parts[i], parts[i + 1], parts[i + 2]});
                else fuse_fp8(r, {parts[i], parts[i + 1]});
            }
            runs.push_back(std::move(r));
            i = j;
        }
        dst.own = std::move(runs);
        for (auto &r : dst.own) dst.view.push_back(&r);
        dst.m = m;
    }
    void load_linear(Linear &L, const QwenCheckpoint &ck, int layer, const std::string &name, int in,
                     int out, const Slice &sl = Slice{});  // trellis, fp8 or bf16; in/out: full dims
    // NVFP4 tensors <base>weight_packed / weight_scale / weight_global_scale (src/nvfp4.cpp layout)
    void load_fp4(Linear &L, const QwenCheckpoint &ck, const std::string &base, int in, int out, const Slice &sl);
    // sweep groups (kind): 0 q 1 k 2 v 3 o | 4 delta qkv 5 z 6 out | 7 gate 8 up 9 down
    enum { KQ, KK, KV, KO, KQKV, KZ, KOUT, KGATE, KUP, KDOWN, NKIND };
    bool sweep_mode = false;
    // ---- GPTQ calibration: H = sum x x^T of the bf16 inputs of every linear group of the chosen layers
    // slots per layer: 0 attention-block input (q|k|v or qkv|z), 1 o_proj / out_proj input, 2 mlp input (gate|up), 3 down input
    struct HessCap {
        std::map<const Linear *, std::pair<int, int>> key;  // linear -> (layer, slot)
        std::map<std::pair<int, int>, DeviceBuffer<float>> H;
        std::map<std::pair<int, int>, long> tokens;
        HessGemm gemm;
    };
    std::unique_ptr<HessCap> hcap;
    void hess_begin(int l0, int l1) {
        hcap = std::make_unique<HessCap>();
        for (int l = std::max(l0, l_begin); l < std::min(l1, l_end); ++l) {
            LayerW &w = layers[size_t(l)];
            if (!w.fused) continue;
            // TP: slots 0 / 2 (replicated inputs) from rank 0 only; slots 1 / 3 (K-sharded inputs) per rank = the block-diagonal
            // (per-shard) Hessian, cross-shard terms are not captured
            if (tp_rank == 0) {
                hcap->key[w.full ? &w.f_qkv : &w.f_qkvz] = {l, 0};
                hcap->key[&w.f_gu] = {l, 2};
            }
            hcap->key[w.full ? &w.lo : &w.l_out] = {l, 1};
            hcap->key[&w.ldown] = {l, 3};
            const size_t Ks[4] = {size_t(cfg.hidden), size_t(w.full ? cfg.nq * cfg.hd : cfg.value_dim()), size_t(cfg.hidden), size_t(cfg.inter)};
            for (int s = 0; s < 4; ++s) {
                if (tp_rank != 0 && (s == 0 || s == 2)) continue;
                auto &b = hcap->H[{l, s}];
                b.resize(Ks[s] * Ks[s]);
                HIP_CHECK(hipMemset(b.data(), 0, b.bytes()));
                hcap->tokens[{l, s}] = 0;
            }
        }
    }
    void hess_hit(const Linear &L, const uint16_t *x, int ldx, int rows) {
        auto it = hcap->key.find(&L);
        if (it == hcap->key.end()) return;
        hcap->gemm.acc(x, ldx, rows, L.n, hcap->H[it->second].data(), stream);
        hcap->tokens[it->second] += rows;
    }
    void hess_dump(const std::string &dir) {
        if (!hcap) return;
        HIP_CHECK(hipStreamSynchronize(stream));
        for (auto &kv : hcap->H) {
            const size_t n2 = kv.second.size();
            std::vector<float> h(n2);
            HIP_CHECK(hipMemcpy(h.data(), kv.second.data(), n2 * 4, hipMemcpyDeviceToHost));
            const int64_t hdr[2] = {int64_t(std::llround(std::sqrt(double(n2)))), int64_t(hcap->tokens[kv.first])};
            std::ofstream f(dir + "/h_L" + std::to_string(kv.first.first) + "_" + std::to_string(kv.first.second) + "_r" + std::to_string(tp_rank) + ".bin", std::ios::binary);
            f.write(reinterpret_cast<const char *>(hdr), sizeof hdr);
            f.write(reinterpret_cast<const char *>(h.data()), std::streamsize(n2 * 4));
        }
        hcap.reset();
    }
    // true if the layer has the tensor kind; on/off applied (stage owns the layer)
    bool set_fp4(int layer, int kind, bool on) {
        if (layer < l_begin || layer >= l_end) return false;
        LayerW &w = layers[size_t(layer)];
        if (!w.sweep) return false;
        Linear *a = nullptr, *b = nullptr;
        switch (kind) {
        case KQ: if (w.full) a = &w.lq, b = &w.lq4; break;
        case KK: if (w.full) a = &w.lk, b = &w.lk4; break;
        case KV: if (w.full) a = &w.lv, b = &w.lv4; break;
        case KO: if (w.full) a = &w.lo, b = &w.lo4; break;
        case KQKV: if (!w.full) a = &w.l_in_qkv, b = &w.l_in_qkv4; break;
        case KZ: if (!w.full) a = &w.l_in_z, b = &w.l_in_z4; break;
        case KOUT: if (!w.full) a = &w.l_out, b = &w.l_out4; break;
        case KGATE: a = &w.lgate, b = &w.lgate4; break;
        case KUP: a = &w.lup, b = &w.lup4; break;
        case KDOWN: a = &w.ldown, b = &w.ldown4; break;
        default: break;
        }
        if (!a) return false;
        const bool is_on = (w.fp4_mask >> kind) & 1u;
        if (is_on != on) {
            std::swap(*a, *b);
            w.fp4_mask ^= 1u << kind;
        }
        return true;
    }
    // tensor parallel: rank tp_rank of tp_size holds a head / intermediate / vocab shard of every
    // layer (cfg = local dims, gcfg = checkpoint dims); row-parallel outputs are summed over ranks
    int tp_rank = 0, tp_size = 1;
    QwenRuntimeConfig gcfg;
    QwenStage *tp_peer = nullptr;
    std::barrier<> *tp_bar = nullptr;
    DeviceBuffer<float> zsend[2], zrecv;
    hipEvent_t send_ev[2]{}, pulled_ev[2]{};
    hipStream_t ar_cs{};                  // pipelined prefill all-reduce: piece waits + DMA pulls
    hipStream_t ar_cs2{};                 // QWEN4_PF_AR2: peer-flag waits + H2D pulls (ar_cs: D2H pushes + flags)
    unsigned ar_pass0 = 0;                // first exchange round of the current split pass
    hipEvent_t ar_ev_go{}, ar_ev_done{};  // main -> copy stream (round start), copy stream -> main (pulled)
    unsigned ar_round = 0;
    int voff = 0;  // first vocab row of this rank's lm_head shard
    // state += sum over ranks of zpart; n32_rows (device, decode only): rows past *n32_rows travel as bf16
    void residual_reduce(const float *zpart, int rows, bool decode = false, const int *n32_rows = nullptr);
    // pinned host slots of the all-reduce, allocated while the PEER device is current: the runtime
    // places them on the peer's NUMA node, so the latency-bound zero-copy reads stay socket-local
    void alloc_ar_host() {
        HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&ar_host), size_t(ar_slot_bytes) * AR_SLOTS,
                                hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
        HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&ar_flags), AR_SLOTS * 16 * sizeof(unsigned),
                                hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
        std::memset(ar_flags, 0, AR_SLOTS * 16 * sizeof(unsigned));
        HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&ar_cons), AR_SLOTS * 16 * sizeof(unsigned),
                                hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
        std::memset(ar_cons, 0, AR_SLOTS * 16 * sizeof(unsigned));
        if (cfg.q4) {  // LL (flag-in-data) decode slots, QWEN4_AR_LL: <= 64 rows x 2048 x 4 bytes each
            HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&ar_ll), size_t(AR_LL_SLOT) * AR_SLOTS,
                                    hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
            std::memset(ar_ll, 0, size_t(AR_LL_SLOT) * AR_SLOTS);
        }
    }
    char *ar_ll = nullptr;
    static constexpr long AR_LL_SLOT = 64L * 2048 * 4;
    // output buffer for a row-parallel linear whose result goes to residual_reduce (TP: the round's
    // send buffer, after the peer finished reading it two rounds ago)
    float *rr_buf(float *fallback, int rows) {
        if (tp_size == 1) return fallback;
        (void)rows;
        return zsend[0].data();
    }
    float *hsend[2]{};  // no P2P: pinned coherent host buffers both ranks' kernels read directly
    void lm_head_enqueue(int row0, int nrows);
    void run_linear(const Linear &L, const uint16_t *x, int ldx, int rows, float *out, int ldy = 0);
    // W8A8 linear on activations already quantised into xq8 / xqs (q_norm_quant)
    void run_linear_q(const Linear &L, int rows, float *y, int ldy = 0) {
        if (!L.view.empty()) {
            int off = 0;
            for (const Linear *p : L.view) {
                run_linear_q(*p, rows, y + off, ldy ? ldy : L.m);
                off += p->m;
            }
            return;
        }
        if (L.fp4) {
            q_w4a8(L.w4.data(), L.g4.data(), L.m, L.n, xq8.data(), xqs.data(), rows, y, ldy ? ldy : L.m, gpart.data(), stream);
            return;
        }
        q_w8a8(L.w8.data(), L.ws.data(), L.m, L.n, xq8.data(), xqs.data(), rows, y, ldy ? ldy : L.m, gpart.data(), stream);
    }
    // prefill-sized GEMM on activations already quantised into xq8 / xqs, any non-view fp8 / fp4 linear (big kernels always)
    void big_q(const Linear &L, int rows, float *y, int ldy) {
        if (L.fp4) q_w4a8_big(L.w4.data(), L.g4.data(), L.m, L.n, xq8.data(), xqs.data(), rows, y, ldy, stream);
        else q_w8a8_big(L.w8.data(), L.ws.data(), L.m, L.n, xq8.data(), xqs.data(), rows, y, ldy, stream);
    }
    static bool w4_exact() { return std::getenv("QWEN_W4_EXACT") && std::getenv("QWEN_W4_EXACT")[0] == '1'; }
    // fused norm + activation quantisation feeds a plain fp8 or fp4 linear (QWEN_W4_EXACT=1: fp4 as before, unfused)
    static bool nq_ok(const Linear &L) {
        static const bool on = !env_zero("QWEN_NQ_FUSED");
        return on && L.view.empty() && (L.fp8 != L.fp4) && !(L.fp4 && w4_exact());
    }
    void forward_chunk(const int *tokens_h, int rows, int slot, int pos0);
    // ---- Qwen4 (qwen4_stage.inc)
    void load_q4(const std::filesystem::path &dir);
    void forward_chunk_q4(const int *tokens_h, int rows, int slot, int pos0);
    void q4_ar(const uint16_t *own, uint16_t *peer, int rows);
    int q4_split_parts(int rows) const;                               // qwen4_prefill.inc: split prefill pass (0 = single pass)
    void q4_alloc_slots(int slots);
    void q4_decode_prepare(int B, int pass, int T);
    // MTP (hybrid QSA + MoE layer on the 4-stream residual)
    Linear mtp_fce, mtp_fch;
    DeviceBuffer<uint16_t> mtp_ne, mtp_nh, mtp_fg, mtp_fd, mtp_fu, q4_mr, q4_hg, ple_pend;
    DeviceBuffer<float> mtp_ee, mtp_hh;
    Q4Hc mtp_hc_final;
    std::vector<std::vector<int>> ple_pend_tok;
    void q4_mtp_build(int rows, const int *tok_d, const uint16_t *h_src, bool graph);
    void q4_dec_lin(const Linear &Lw, const uint16_t *x, int ldx, int rows, float *y, int ldy);  // capturable decode linear: fp8 or bf16 weights, 64-row blocks
    void q4_mtp_layer_decode(int B, bool kv_only);
    void q4_ar_write(uint16_t *r, const float *inj, const uint16_t *gain_next, int rows, bool fused = false, const Q4Prefetch *pf = nullptr);
    // QWEN4_PF=blocks (QWEN4_PF_KB budget): weights of the kernels after a decode exchange, warmed by the exchange kernel
    Q4Prefetch q4_pf_after_attn(int L) const;
    int q4_trace_n = 0;
    Q4Prefetch q4_pf_after_moe(int L) const;
    DeviceBuffer<uint8_t> q4_x8;  // fp8 activations of the mixed rows (q4_hc_read QO), QWEN4_HC_QUANT
    DeviceBuffer<float> q4_xs;
    void q4_spec_commit(int slot, int nacc);
    void decode_enqueue_q4(int B, int pass, int T);
    DeviceBuffer<uint16_t> q4_qkb, q4_qidx;                     // sparse attention scratch: indexer qk bf16 [R][640], queries [R][4][128]
    DeviceBuffer<float> q4_zidx, q4_sel_scr, q4_attn_scr;
    DeviceBuffer<int> q4_sel, q4_rslot, q4_rpos;
    size_t q4_sel_scr_bytes = 0, q4_attn_scr_bytes = 0;
    DeviceBuffer<uint16_t> q4_r, q4_mixed, q4_own, q4_peer;     // hc residual [R][8192], block input [R][2048], partials
    DeviceBuffer<uint16_t> q4_xn;                               // normalised hc residual [R][8192] (v2 HC API)
    DeviceBuffer<float> q4_inj;                                 // [R][4]
    DeviceBuffer<uint8_t> q4_hc_ws, q4_moe_ws;
    uint8_t *q4_hbuf = nullptr;                                 // pinned host staging of the partial exchange
    Q4Hc q4_hc_final;
    // PLE (layer cfg.ple_layer): replicated projections, host n-gram table (shared by the ranks), per-sequence hash state + conv history
    Linear ple_key, ple_val;
    DeviceBuffer<uint16_t> ple_nk, ple_nq, ple_nc, ple_cw, ple_emb, ple_gv, ple_hist, ple_hnext;
    DeviceBuffer<uint8_t> ple_fp8;
    DeviceBuffer<float> ple_keyf, ple_valf;
    std::unique_ptr<q4::NgramHost> ple_host;
    std::vector<q4::PleSeqState> ple_sts;                       // per slot
    DeviceBuffer<uint16_t> ple_hslots, ple_gvn;                 // per-slot conv history [slots][9][8192]; decode gvn rows
    uint8_t *ple_pin = nullptr;
    hipEvent_t ple_ev{};
    bool ple_on = false;
    void q4_ple_reset(int slot);
    // multimodal (QWEN4_MM=1): M-RoPE map + per-slot embedding overrides
    QRopeMap rmap;
    DeviceBuffer<int> rope_tab, rope_len, rope_delta;
    struct MmSlot {
        std::shared_ptr<const std::vector<uint16_t>> emb;
        std::vector<std::array<int, 3>> spans;
    };
    std::vector<MmSlot> mm_slots;
    void mm_set(int slot, std::shared_ptr<const std::vector<uint16_t>> emb, const std::vector<std::array<int, 3>> &spans, const int *pos3,
                int n, int delta);
    void mm_reset(int slot);
    DeviceBuffer<uint16_t> q4_fg, q4_fd, q4_fu;                 // final mixer weights
    DeviceBuffer<uint8_t> q4_fd8, q4_fu8;                       // fp8 copies (QWEN4_HC_FP8)
    DeviceBuffer<float> q4_fds, q4_fus;
    // multi-sequence prefill: rows [row0, row0 + n) belong to (slot, positions pos0..). Empty: one
    // segment (slot, pos0) of all rows. Linears / all-reduce run over all rows at once.
    struct Seg {
        int slot, pos0, row0, n;
    };
    std::vector<Seg> segs;
    void q4_ple_apply(const int *tokens_h, int rows, const std::vector<Seg> &sv);
    void q4_mtp_prefill_rows(const int *tokens_h, int rows, const std::vector<Seg> &sv);
    // split prefill pass (prefill_big, TP2): the rows run as parts, software-pipelined so that the all-reduce of one
    // part (bf16 round kernel, D2H DMA, flag, peer H2D DMA on ar_cs) overlaps the compute of the other parts
    struct ArRnd {
        int r0 = 0, nr = 0;
        bool pend = false;
        hipEvent_t ready{}, done{};
    };
    std::vector<ArRnd> arr;
    hipStream_t side_s{};                 // DeltaNet scans of the split pass (overlap with the GEMMs of the next part)
    std::vector<hipEvent_t> ev_a, ev_d;   // projections done -> scan, scan done -> out-projection (per part)
    int split_parts(int rows) const;
    void ar_round_start(ArRnd &r, int r0, int nr);
    void q4_round_start(ArRnd &r, int r0, int nr);
    void forward_layers_q4_split(const int *tokens_h, int rows, const std::vector<Seg> &sv, int parts);
    // fuse_ln: zero-centred norm weight of the NEXT op (fp8 / fp4 fused linears): the add and norm + quant run as one kernel
    // (returns true: h_norm / xq8 / xqs hold the part's normalised + quantised rows)
    bool ar_round_finish(ArRnd &r, const uint16_t *fuse_ln = nullptr);
    void forward_layers_split(int rows, const std::vector<Seg> &sv, int parts);
    // gu[rows][F] = silu(gate) * up of the (already norm'ed) hidden rows: one fused W8A8 GEMM with the epilogue
    // (default; QWEN_GU_FUSED=0: GEMM + q_gateup, identical bits)
    // DeltaNet b|a rows of a prefill pass: bf16 WMMA kernel (default; QWEN_BA_WMMA=0: the GEMV)
    void ba_proj(LayerW &w, const uint16_t *hn, int rows, float *y, int ldy) {
        static const bool wmma = !env_zero("QWEN_BA_WMMA");
        if (wmma && cfg.lin_nv == 24) q_ba_wmma(w.w_ba.data(), cfg.hidden, hn, cfg.hidden, rows, y, ldy, stream);
        else q_bf16_gemv_any(w.w_ba.data(), 2 * cfg.lin_nv, cfg.hidden, hn, cfg.hidden, rows, y, ldy, stream);
    }
    // quantised: hn was already quantised into xq8 / xqs (q_norm_quant)
    void gate_up(LayerW &w, int rows, const uint16_t *hn, bool quantised = false) {
        static const bool fused_gu = !env_zero("QWEN_GU_FUSED");
        const int F = cfg.inter, H = cfg.hidden;
        if (fused_gu && prefill_big && w.f_gu.fp8 && w.f_gu.view.empty() && w.f_gu.m == 2 * F && F % 128 == 0) {
            if (!quantised) q_act_quant(hn, H, rows, H, xq8.data(), xqs.data(), stream);
            q_w8a8_gateup(w.f_gu.w8.data(), w.f_gu.ws.data(), w.f_gu.m, w.f_gu.n, xq8.data(), xqs.data(), rows, gu.data(), F, stream);
            return;
        }
        static const bool exact4 = w4_exact();
        if (fused_gu && prefill_big && w.f_gu.fp4 && !exact4 && w.f_gu.view.empty() && w.f_gu.m == 2 * F && F % 128 == 0 && (2 * F) % 256 == 0) {
            if (!quantised) q_act_quant(hn, H, rows, H, xq8.data(), xqs.data(), stream);
            q_w4a8_gateup(w.f_gu.w4.data(), w.f_gu.g4.data(), w.f_gu.m, w.f_gu.n, xq8.data(), xqs.data(), rows, gu.data(), F, stream);
            return;
        }
        if (quantised) big_q(w.f_gu, rows, z.data(), w.f_gu.m);
        else
        run_linear(w.f_gu, hn, H, rows, z.data());
        q_gateup(z.data(), z.data() + F, ones_f.data(), ones_f.data(), gu.data(), rows, F, 2 * F, stream);
    }
    void mtp_prefill_rows(const int *tokens_h, int rows, const std::vector<Seg> &sv);
    bool prefill_big = false;  // serving prefill: always the 128x128-tile GEMM + bf16 all-reduce (row-count invariant)
    // ---- sequence pools: KV in 64-token pages (pool rows [n_pages * 64]), DeltaNet ring / state per slot
    static constexpr int PAGE = 64;
    int n_slots = 1, n_pages = 0, maxpages = 0;
    DeviceBuffer<int> ptab_d;  // [n_slots][maxpages]
    size_t slot_bytes() const {  // DeltaNet state per slot (all layers of this stage)
        size_t b = 0;
        for (int L = l_begin; L < l_end; ++L)
            if (!cfg.is_full(L))
                b += (size_t(cfg.conv_dim()) * cfg.conv_k + size_t(cfg.lin_nv) * cfg.lin_kd * cfg.lin_vd) * 4;
        return b;
    }
    size_t page_bytes() const {
        size_t b = 0;
        for (int L = l_begin; L < l_end; ++L)
            if (cfg.is_full(L)) b += size_t(PAGE) * (k_row_bytes() + v_row_bytes());
        if (has_mtp) b += size_t(PAGE) * (k_row_bytes() + v_row_bytes());
        if (cfg.q4) {
            for (int L = l_begin; L < l_end; ++L)
                if (cfg.is_full(L)) b += q4s_kidx_page_bytes();
            if (has_mtp) b += q4s_kidx_page_bytes();
        }
        return b;
    }
    // full-attention layers with KV pages (the MTP layer included)
    std::vector<LayerW *> kv_layers() {
        std::vector<LayerW *> v;
        for (int L = l_begin; L < l_end; ++L)
            if (layers[size_t(L)].full) v.push_back(&layers[size_t(L)]);
        if (has_mtp) v.push_back(&mtpw);
        return v;
    }
    // slots: ring / page-table rows; entries: DeltaNet state entries (slots + speculative snapshots)
    void alloc_pools(int slots, int entries, int pages, int mp) {
        if (cfg.q4) q4_alloc_slots(slots);
        n_slots = slots;
        n_pages = pages;
        maxpages = mp;
        for (LayerW *wp : kv_layers()) {
            LayerW &w = *wp;
            const size_t rows = size_t(pages) * PAGE, n = rows * cfg.nkv * cfg.hd;
            w.kc.resize(n * (kv_k8 ? 1 : 2));
            w.vc.resize(n * (kv_v8 ? 1 : 2));
            HIP_CHECK(hipMemset(w.kc.data(), 0, w.kc.bytes()));
            HIP_CHECK(hipMemset(w.vc.data(), 0, w.vc.bytes()));
            w.ksc.resize(kv_k8 ? rows * cfg.nkv : 0);
            w.vsc.resize(kv_v8 ? rows * cfg.nkv : 0);
            if (kv_k8) HIP_CHECK(hipMemset(w.ksc.data(), 0, w.ksc.bytes()));
            if (kv_v8) HIP_CHECK(hipMemset(w.vsc.data(), 0, w.vsc.bytes()));
            if (cfg.q4) {  // sparse attention: compressed group keys (16 groups per KV page) and the open-group raw-key ring per slot
                w.kidx.resize(size_t(pages) * 16 * 128);
                w.idx_ring.resize(size_t(slots) * 8 * 128);
                HIP_CHECK(hipMemset(w.kidx.data(), 0, w.kidx.bytes()));
                HIP_CHECK(hipMemset(w.idx_ring.data(), 0, w.idx_ring.bytes()));
            }
        }
        for (int L = l_begin; L < l_end; ++L) {
            LayerW &w = layers[size_t(L)];
            if (w.full) continue;
            w.ring.resize(size_t(entries) * cfg.conv_dim() * cfg.conv_k);  // ring follows the state entry
            w.dstate.resize(size_t(entries) * cfg.lin_nv * cfg.lin_kd * cfg.lin_vd);
        }
        if (has_mtp) {
            const size_t hw = cfg.q4 ? size_t(4) * cfg.hidden : size_t(cfg.hidden);
            hslot.resize(size_t(slots) * HS * hw);
            HIP_CHECK(hipMemset(hslot.data(), 0, hslot.bytes()));
            mchain.resize(size_t(slots) * hw);
            HIP_CHECK(hipMemset(mchain.data(), 0, mchain.bytes()));
        }
        ptab_d.resize(size_t(slots) * mp);
        HIP_CHECK(hipMemset(ptab_d.data(), 0, ptab_d.bytes()));
    }
    void reset_slot(int slot) {
        if (cfg.q4) {
            q4_ple_reset(slot);
            mm_reset(slot);
            for (int L = l_begin; L < l_end; ++L)
                if (layers[size_t(L)].full && layers[size_t(L)].idx_ring.size())
                    HIP_CHECK(hipMemsetAsync(layers[size_t(L)].idx_ring.data() + size_t(slot) * 8 * 128, 0, size_t(8) * 128 * 2, stream));
        }
        for (int L = l_begin; L < l_end; ++L) {
            LayerW &w = layers[size_t(L)];
            if (w.full) continue;
            const size_t rn = size_t(cfg.conv_dim()) * cfg.conv_k, sn = size_t(cfg.lin_nv) * cfg.lin_kd * cfg.lin_vd;
            HIP_CHECK(hipMemsetAsync(w.ring.data() + size_t(sent(slot)) * rn, 0, rn * 4, stream));
            const size_t es = std::getenv("QWEN_DSTATE_BF16") ? 2 : 4;  // bf16 state: entry e at byte e * sn * 2
            HIP_CHECK(hipMemsetAsync(reinterpret_cast<char *>(w.dstate.data()) + size_t(sent(slot)) * sn * es, 0, sn * es,
                                     stream));
        }
    }
    void copy_slot(int src, int dst, const std::vector<int> &sp, const std::vector<int> &dp) {
        const size_t rn = size_t(cfg.conv_dim()) * cfg.conv_k, sn = size_t(cfg.lin_nv) * cfg.lin_kd * cfg.lin_vd;
        const size_t pe = size_t(PAGE) * cfg.nkv * cfg.hd;  // elements per page
        const size_t pk = pe * (kv_k8 ? 1 : 2), pv = pe * (kv_v8 ? 1 : 2), ps = size_t(PAGE) * cfg.nkv;
        if (has_mtp)
            HIP_CHECK(hipMemcpyAsync(hslot.data() + size_t(dst) * HS * cfg.hidden * (cfg.q4 ? 4 : 1), hslot.data() + size_t(src) * HS * cfg.hidden * (cfg.q4 ? 4 : 1),
                                     size_t(HS) * cfg.hidden * (cfg.q4 ? 4 : 1) * 2, hipMemcpyDeviceToDevice, stream));
        std::vector<LayerW *> all;
        for (int L = l_begin; L < l_end; ++L) all.push_back(&layers[size_t(L)]);
        if (has_mtp) all.push_back(&mtpw);
        for (LayerW *wp : all) {
            LayerW &w = *wp;
            if (w.full) {
                for (size_t i = 0; i < dp.size(); ++i) {
                    HIP_CHECK(hipMemcpyAsync(w.kc.data() + dp[i] * pk, w.kc.data() + sp[i] * pk, pk,
                                             hipMemcpyDeviceToDevice, stream));
                    HIP_CHECK(hipMemcpyAsync(w.vc.data() + dp[i] * pv, w.vc.data() + sp[i] * pv, pv,
                                             hipMemcpyDeviceToDevice, stream));
                    if (kv_k8)
                        HIP_CHECK(hipMemcpyAsync(w.ksc.data() + dp[i] * ps, w.ksc.data() + sp[i] * ps, ps * 4,
                                                 hipMemcpyDeviceToDevice, stream));
                    if (kv_v8)
                        HIP_CHECK(hipMemcpyAsync(w.vsc.data() + dp[i] * ps, w.vsc.data() + sp[i] * ps, ps * 4,
                                                 hipMemcpyDeviceToDevice, stream));
                    if (cfg.q4 && w.kidx.size())
                        HIP_CHECK(hipMemcpyAsync(w.kidx.data() + dp[i] * 16 * 128, w.kidx.data() + sp[i] * 16 * 128, size_t(16) * 128 * 2,
                                                 hipMemcpyDeviceToDevice, stream));
                }
                if (cfg.q4 && w.idx_ring.size())
                    HIP_CHECK(hipMemcpyAsync(w.idx_ring.data() + size_t(dst) * 8 * 128, w.idx_ring.data() + size_t(src) * 8 * 128,
                                             size_t(8) * 128 * 2, hipMemcpyDeviceToDevice, stream));
            } else {
                HIP_CHECK(hipMemcpyAsync(w.ring.data() + size_t(sent(dst)) * rn, w.ring.data() + size_t(sent(src)) * rn, rn * 4,
                                         hipMemcpyDeviceToDevice, stream));
                const size_t es = std::getenv("QWEN_DSTATE_BF16") ? 2 : 4;
                char *db = reinterpret_cast<char *>(w.dstate.data());
                HIP_CHECK(hipMemcpyAsync(db + size_t(sent(dst)) * sn * es, db + size_t(sent(src)) * sn * es, sn * es,
                                         hipMemcpyDeviceToDevice, stream));
            }
        }
        if (cfg.q4 && ple_on) {  // PLE: hash context + 9-row conv history of the slot
            ple_sts[size_t(dst)] = ple_sts[size_t(src)];
            HIP_CHECK(hipMemcpyAsync(ple_hslots.data() + size_t(dst) * 9 * 4 * cfg.hidden, ple_hslots.data() + size_t(src) * 9 * 4 * cfg.hidden,
                                     size_t(9) * 4 * cfg.hidden * 2, hipMemcpyDeviceToDevice, stream));
        }
        HIP_CHECK(hipStreamSynchronize(stream));
    }
    // ---- batched decode (serving): one token per row, rows padded to a graph bucket
    int bmax = 0;
    // meta rows (qwen_batch.hpp): tokens | slots | pos | state | snapshot | hsrc | hdst | - | MIXED pass: DeltaNet
    // groups | attention groups MT 1 | attention groups MT 2 | [0]: fp32 all-reduce rows (rest bf16) | -; meta2 rows 8.. (MIXED): MTP K/V rows of prompt
    // rows (next token | slot | pos)
    static constexpr int NMETA = 16;
    DeviceBuffer<int> meta_d, meta2_d;  // [NMETA][bmax]: main rows / MTP rows
    int *meta_h = nullptr, *meta2_h = nullptr;  // pinned
    DeviceBuffer<float> dconv;   // verify: DeltaNet conv outputs [bmax][conv_dim]
    DeviceBuffer<uint16_t> bq, bG, battn;
    DeviceBuffer<float> battn_scr, cand_v;
    DeviceBuffer<int> cand_i, topk_si;
    DeviceBuffer<float> topk_sv;  // split top-K scratch (few rows)
    float *cand_vh = nullptr;    // pinned [bmax][TOPK]
    int *cand_ih = nullptr;
    static constexpr int TOPK = 64;
    struct Graph {
        hipGraphExec_t exec{};
        unsigned exchanges = 0;
    };
    std::map<int, Graph> graphs;  // key (pass * 8 + T) * 1024 + rows
    void alloc_batch(int bm);
    // decode passes: PLAIN one token per row (+ MTP KV of the previous position when has_mtp), VERIFY
    // T rows per sequence (last token, T-1 drafts) with DeltaNet snapshots, MTP draft rows (meta2;
    // hidden from hslot), MTPC chained draft rows (meta2; hidden = the slot's previous MTP output)
    // MIXED: variable row groups (decode rows, verify groups, prompt rows fed through the decode pass) from the
    // group tables in meta rows 8..10, MTP K/V of the prompt rows from meta2 rows 8..
    enum Pass { PLAIN = 0, VERIFY = 1, MTP = 2, MTPC = 3, MIXED = 4 };
    void decode_layer(LayerW &w, int B, const int *meta, int T, bool grp = false);
    void decode_enqueue(int B, int pass, int T);
    void decode_launch(int B, int pass = PLAIN, int T = 1);  // graph per (pass, T, bucket) unless QWEN_NO_GRAPH
    void topk_rows(int nrows, int n = 0, int vo = -1);  // logits_d rows ([nrows][n], default the vocab shard) -> cand (device) -> host
    // candidates of the given state rows (gathered into eX): final norm, lm_head, top-k -> host
    void cand_rows(const std::vector<int> &rows) {
        const int H = cfg.hidden;
        for (size_t i = 0; i < rows.size(); ++i)
            HIP_CHECK(hipMemcpyAsync(eX.data() + i * H, state.data() + size_t(rows[i]) * H, size_t(H) * 2,
                                     hipMemcpyDeviceToDevice, stream));
        const int nr = int(rows.size());
        if (!cfg.q4) q_zc_norm(eX.data(), nr, H, final_norm.data(), cfg.eps, stream);
        if (lm8.fp8) run_linear(lm8, eX.data(), H, nr, logits_d.data());
        else q_bf16_gemv_any(lm_head_w.size() ? lm_head_w.data() : embed.data(), cfg.vocab, H, eX.data(), H, nr,
                             logits_d.data(), cfg.vocab, stream);
        topk_rows(nr);
    }
    void moe_block(LayerW &w, int rows);
    void lm_head_rows(int row0, int nrows);  // logits_all[row0..] from state rows
    void reset();

    // ---- prefix cache (docs/QWEN35_STATUS.md "Prefix cache"): DeltaNet state snapshots in spare state entries
    // [snap_e0, snap_e0 + n_snap) (+ the MTP hidden row of the snapshot position - 1 in snap_h),
    // KV page / snapshot transfers to a pinned host arena (pack kernel + copy engine)
    int n_snap = 0, snap_e0 = 0;
    DeviceBuffer<uint16_t> snap_h;  // [n_snap][H]
    size_t dstate_es() const { return std::getenv("QWEN_DSTATE_BF16") ? 2 : 4; }
    size_t ring_n() const { return size_t(cfg.conv_dim()) * cfg.conv_k; }
    size_t dstate_n() const { return size_t(cfg.lin_nv) * cfg.lin_kd * cfg.lin_vd; }
    size_t hrow() const { return cfg.q4 ? size_t(4) * cfg.hidden : size_t(cfg.hidden); }  // hslot / snap_h row width (elements)
    // qwen4 extra snapshot state (device block): PLE conv ring [9][4H] + the indexer raw-key ring [8][128] of every KV layer (MTP included)
    DeviceBuffer<uint8_t> snap_x, xstg_x;
    std::vector<q4::PleSeqState> snap_ple;  // hash context of the GPU snapshot entries
    size_t snap_xbytes() const {
        if (!cfg.q4) return 0;
        size_t b = ple_on ? size_t(9) * 4 * cfg.hidden * 2 : 0;
        for (int L = l_begin; L < l_end; ++L)
            if (cfg.is_full(L)) b += size_t(8) * 128 * 2;
        if (has_mtp) b += size_t(8) * 128 * 2;
        return b;
    }
    size_t pg_xb() const { return cfg.q4 ? q4s_kidx_page_bytes() : 0; }
    size_t snap_bytes() const {  // host layout: per DeltaNet layer [ring f32 | state] + MTP hidden row (+ qwen4: extra block + 2 hash ids)
        size_t b = 0;
        for (int L = l_begin; L < l_end; ++L)
            if (!cfg.is_full(L)) b += ring_n() * 4 + dstate_n() * dstate_es();
        if (has_mtp) b += hrow() * 2;
        if (cfg.q4) b += snap_xbytes() + 8;
        return b;
    }
    // qwen4 extra state of `slot` <-> block at `blk` (device); dir 0: slot -> block, 1: block -> slot
    void q4_slot_extra(int slot, uint8_t *blk, bool to_slot, hipStream_t s) {
        size_t off = 0;
        auto cp = [&](uint8_t *slot_p, size_t n) {
            if (to_slot) HIP_CHECK(hipMemcpyAsync(slot_p, blk + off, n, hipMemcpyDeviceToDevice, s));
            else HIP_CHECK(hipMemcpyAsync(blk + off, slot_p, n, hipMemcpyDeviceToDevice, s));
            off += n;
        };
        if (ple_on) cp(reinterpret_cast<uint8_t *>(ple_hslots.data()) + size_t(slot) * 9 * 4 * cfg.hidden * 2, size_t(9) * 4 * cfg.hidden * 2);
        for (int L = l_begin; L < l_end; ++L)
            if (cfg.is_full(L)) cp(reinterpret_cast<uint8_t *>(layers[size_t(L)].idx_ring.data()) + size_t(slot) * 8 * 128 * 2, size_t(8) * 128 * 2);
        if (has_mtp) cp(reinterpret_cast<uint8_t *>(mtpw.idx_ring.data()) + size_t(slot) * 8 * 128 * 2, size_t(8) * 128 * 2);
    }
    // pieces of a snapshot: (device address of state entry `e`, bytes), host order
    template <class F> void snap_pieces(int e, F f) {
        for (int L = l_begin; L < l_end; ++L) {
            LayerW &w = layers[size_t(L)];
            if (w.full) continue;
            f(reinterpret_cast<char *>(w.ring.data()) + size_t(e) * ring_n() * 4, ring_n() * 4);
            f(reinterpret_cast<char *>(w.dstate.data()) + size_t(e) * dstate_n() * dstate_es(), dstate_n() * dstate_es());
        }
    }
    // slot state (entry sent(slot)) + hidden of position pos-1 -> snapshot entry e (stream ordered)
    void snap_save(int slot, int e, int pos) {
        std::vector<char *> dst;
        snap_pieces(snap_e0 + e, [&](char *p, size_t) { dst.push_back(p); });
        size_t i = 0;
        snap_pieces(sent(slot), [&](char *p, size_t n) {
            HIP_CHECK(hipMemcpyAsync(dst[i++], p, n, hipMemcpyDeviceToDevice, stream));
        });
        if (has_mtp && pos > 0)
            HIP_CHECK(hipMemcpyAsync(snap_h.data() + size_t(e) * hrow(),
                                     hslot.data() + (size_t(slot) * HS + size_t((pos - 1) % HS)) * hrow(),
                                     hrow() * 2, hipMemcpyDeviceToDevice, stream));
        if (cfg.q4) {
            q4_slot_extra(slot, snap_x.data() + size_t(e) * snap_xbytes(), false, stream);
            if (ple_on) snap_ple[size_t(e)] = ple_sts[size_t(slot)];
        }
    }
    void snap_load(int e, int slot, int pos) {
        std::vector<char *> src;
        snap_pieces(snap_e0 + e, [&](char *p, size_t) { src.push_back(p); });
        size_t i = 0;
        snap_pieces(sent(slot), [&](char *p, size_t n) {
            HIP_CHECK(hipMemcpyAsync(p, src[i++], n, hipMemcpyDeviceToDevice, stream));
        });
        if (has_mtp && pos > 0)
            HIP_CHECK(hipMemcpyAsync(hslot.data() + (size_t(slot) * HS + size_t((pos - 1) % HS)) * hrow(),
                                     snap_h.data() + size_t(e) * hrow(), hrow() * 2,
                                     hipMemcpyDeviceToDevice, stream));
        if (cfg.q4) {
            q4_slot_extra(slot, snap_x.data() + size_t(e) * snap_xbytes(), true, stream);
            if (ple_on) ple_sts[size_t(slot)] = snap_ple[size_t(e)];
        }
    }
    // MTP K/V of position pos = (hidden of pos from hslot, token tok): what the prefill writes for
    // a chunk's last row, for a sequence resumed at pos + 1
    void mtp_kv_row(int slot, int pos, int tok) {
        if (cfg.q4) {
            const int H4 = 4 * cfg.hidden;
            HIP_CHECK(hipMemcpyAsync(q4_r.data(), hslot.data() + (size_t(slot) * HS + size_t(pos % HS)) * H4, size_t(H4) * 2, hipMemcpyDeviceToDevice, stream));
            const int old = next0;
            next0 = tok;
            const int dummy_tok = 0;
            q4_mtp_prefill_rows(&dummy_tok, 1, std::vector<Seg>{{slot, pos, 0, 1}});
            next0 = old;
            return;
        }
        const QwenRuntimeConfig &c = cfg;
        const int H = c.hidden, A = c.nq * c.hd, Wq = c.nq * 2 * c.hd, Wk = c.nkv * c.hd, Wf = Wq + 2 * Wk;
        HIP_CHECK(hipMemcpyAsync(mh.data(), hslot.data() + (size_t(slot) * HS + size_t(pos % HS)) * H, size_t(H) * 2,
                                 hipMemcpyDeviceToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(mtok_d.data(), &tok, 4, hipMemcpyHostToDevice, stream));
        mtp_input(1, mtok_d.data(), mh.data(), mstate.data());
        q_zc_norm_to(h_norm.data(), mstate.data(), 1, H, mtpw.ln_in.data(), c.eps, stream);
        run_linear(mtpw.f_qkv, h_norm.data(), H, 1, z.data());
        q_sv_cast(z.data(), ones_f.data(), q.data(), 1, Wq, Wf, stream);
        q_sv_cast(z.data() + Wq, ones_f.data(), k.data(), 1, Wk, Wf, stream);
        q_sv_cast(z.data() + Wq + Wk, ones_f.data(), v.data(), 1, Wk, Wf, stream);
        q_qk_norm_rope(q.data(), k.data(), v.data(), gate.data(), kvc(mtpw), 1, pos, c.nq, c.nkv, c.hd, c.rot_dim, c.theta,
                       mtpw.q_norm.data(), mtpw.k_norm.data(), c.eps, stream, ptab_d.data() + size_t(slot) * maxpages);
        HIP_CHECK(hipStreamSynchronize(stream));  // &tok (pageable) consumed
    }
    // KV page sections of the pool (all KV layers incl. MTP): K / V / scale bytes per page
    size_t pg_kb() const { return size_t(PAGE) * cfg.nkv * cfg.hd * (kv_k8 ? 1 : 2); }
    size_t pg_vb() const { return size_t(PAGE) * cfg.nkv * cfg.hd * (kv_v8 ? 1 : 2); }
    size_t pg_sb() const { return kv_k8 ? size_t(PAGE) * cfg.nkv * 4 : 0; }
    static constexpr int XSTG = 32;   // pages per staging buffer (two per GPU)
    static constexpr int HBLK = 64;   // host pages per pinned block
    hipStream_t xs{}, xc{};           // transfer kernel stream / copy stream
    DeviceBuffer<uint8_t> xstg[2];
    hipEvent_t xready[2]{}, xfree[2]{}, xcev{};
    int xpar = 0;
    DeviceBuffer<QPageLayer> xlayers;
    int n_xlayers = 0;
    std::vector<char *> hblocks, hsnaps;
    void xfer_init() {
        HIP_CHECK(hipStreamCreateWithFlags(&xs, hipStreamNonBlocking));
        HIP_CHECK(hipStreamCreateWithFlags(&xc, hipStreamNonBlocking));
        HIP_CHECK(hipEventCreateWithFlags(&xcev, hipEventDisableTiming));
        for (int b = 0; b < 2; ++b) {
            xstg[b].resize(size_t(XSTG) * page_bytes());
            HIP_CHECK(hipEventCreateWithFlags(&xready[b], hipEventDisableTiming));
            HIP_CHECK(hipEventCreateWithFlags(&xfree[b], hipEventDisableTiming));
            HIP_CHECK(hipEventRecord(xfree[b], xs));
        }
        std::vector<QPageLayer> t;
        for (LayerW *w : kv_layers())
            t.push_back({w->kc.data(), w->vc.data(), reinterpret_cast<uint8_t *>(w->ksc.data()),
                         reinterpret_cast<uint8_t *>(w->vsc.data()), cfg.q4 ? reinterpret_cast<uint8_t *>(w->kidx.data()) : nullptr});
        n_xlayers = int(t.size());
        xlayers.resize(t.size());
        HIP_CHECK(hipMemcpy(xlayers.data(), t.data(), t.size() * sizeof(QPageLayer), hipMemcpyHostToDevice));
        snap_h.resize(size_t(std::max(1, n_snap)) * hrow());
        if (cfg.q4) {
            snap_x.resize(size_t(std::max(1, n_snap)) * std::max<size_t>(1, snap_xbytes()));
            xstg_x.resize(std::max<size_t>(1, snap_xbytes()));
            snap_ple.assign(size_t(std::max(1, n_snap)), q4::PleSeqState{});
        }
    }
    char *host_page(int p) const {
        return hblocks.at(size_t(p) / HBLK) + (size_t(p) % HBLK) * page_bytes();
    }
    // KV pages gpu[i] <-> host page host[i] (save: pool -> host). start / done recorded on this stage.
    void xfer_pages(bool save, const std::vector<int> &gpu, const std::vector<int> &host, hipEvent_t start, hipEvent_t done) {
        const size_t pb = page_bytes(), n = gpu.size();
        HIP_CHECK(hipEventRecord(xcev, stream));  // after the compute work enqueued so far
        HIP_CHECK(hipStreamWaitEvent(xs, xcev, 0));
        HIP_CHECK(hipStreamWaitEvent(xc, xcev, 0));
        HIP_CHECK(hipEventRecord(start, save ? xs : xc));
        for (size_t c0 = 0; c0 < n; c0 += XSTG) {
            const size_t cnt = std::min(n - c0, size_t(XSTG));
            const int b = xpar;
            xpar ^= 1;
            QPageList list;
            list.n = int(cnt);
            for (size_t i = 0; i < cnt; ++i) list.ids[i] = gpu[c0 + i];
            uint8_t *stg = xstg[b].data();
            auto copies = [&]() {  // runs of consecutive host pages in one block -> one copy
                for (size_t i = 0; i < cnt;) {
                    size_t j = i + 1;
                    while (j < cnt && host[c0 + j] == host[c0 + j - 1] + 1 && host[c0 + j] % HBLK != 0) ++j;
                    char *h = host_page(host[c0 + i]);
                    if (save) HIP_CHECK(hipMemcpyAsync(h, stg + i * pb, (j - i) * pb, hipMemcpyDeviceToHost, xc));
                    else HIP_CHECK(hipMemcpyAsync(stg + i * pb, h, (j - i) * pb, hipMemcpyHostToDevice, xc));
                    i = j;
                }
            };
            if (save) {
                HIP_CHECK(hipStreamWaitEvent(xs, xfree[b], 0));
                q_kv_pack_pages(xlayers.data(), n_xlayers, list, pg_kb(), pg_vb(), pg_sb(), stg, false, xs, pg_xb());
                HIP_CHECK(hipEventRecord(xready[b], xs));
                HIP_CHECK(hipStreamWaitEvent(xc, xready[b], 0));
                copies();
                HIP_CHECK(hipEventRecord(xfree[b], xc));
            } else {
                HIP_CHECK(hipStreamWaitEvent(xc, xfree[b], 0));
                copies();
                HIP_CHECK(hipEventRecord(xready[b], xc));
                HIP_CHECK(hipStreamWaitEvent(xs, xready[b], 0));
                q_kv_pack_pages(xlayers.data(), n_xlayers, list, pg_kb(), pg_vb(), pg_sb(), stg, true, xs, pg_xb());
                HIP_CHECK(hipEventRecord(xfree[b], xs));
            }
        }
        if (save) {
            HIP_CHECK(hipEventRecord(done, xc));
        } else {  // done after the last unpack
            HIP_CHECK(hipEventRecord(done, xs));
        }
    }
    // snapshot: save = GPU snapshot entry e -> host snapshot h; restore = host h -> slot's state (+ hslot row)
    void xfer_snap(bool save, int e_or_slot, int h, int pos, hipEvent_t start, hipEvent_t done) {
        HIP_CHECK(hipEventRecord(xcev, stream));
        HIP_CHECK(hipStreamWaitEvent(xc, xcev, 0));
        HIP_CHECK(hipEventRecord(start, xc));
        char *hp = hsnaps.at(size_t(h));
        size_t off = 0;
        snap_pieces(save ? snap_e0 + e_or_slot : sent(e_or_slot), [&](char *p, size_t n) {
            if (save) HIP_CHECK(hipMemcpyAsync(hp + off, p, n, hipMemcpyDeviceToHost, xc));
            else HIP_CHECK(hipMemcpyAsync(p, hp + off, n, hipMemcpyHostToDevice, xc));
            off += n;
        });
        if (has_mtp) {
            const size_t hb = hrow() * 2;
            if (save)
                HIP_CHECK(hipMemcpyAsync(hp + off, snap_h.data() + size_t(e_or_slot) * hrow(), hb, hipMemcpyDeviceToHost, xc));
            else if (pos > 0)
                HIP_CHECK(hipMemcpyAsync(hslot.data() + (size_t(e_or_slot) * HS + size_t((pos - 1) % HS)) * hrow(), hp + off,
                                         hb, hipMemcpyHostToDevice, xc));
            off += hb;
        }
        if (cfg.q4) {
            const size_t xb = snap_xbytes();
            if (save) {
                HIP_CHECK(hipMemcpyAsync(hp + off, snap_x.data() + size_t(e_or_slot) * xb, xb, hipMemcpyDeviceToHost, xc));
                if (ple_on) {
                    int32_t ids[2] = {snap_ple[size_t(e_or_slot)].prev[0], snap_ple[size_t(e_or_slot)].prev[1]};
                    std::memcpy(hp + off + xb, ids, 8);
                }
            } else {
                HIP_CHECK(hipMemcpyAsync(xstg_x.data(), hp + off, xb, hipMemcpyHostToDevice, xc));
                q4_slot_extra(e_or_slot, xstg_x.data(), true, xc);
                if (ple_on) {
                    int32_t ids[2];
                    std::memcpy(ids, hp + off + xb, 8);
                    ple_sts[size_t(e_or_slot)].prev[0] = ids[0];
                    ple_sts[size_t(e_or_slot)].prev[1] = ids[1];
                }
            }
        }
        HIP_CHECK(hipEventRecord(done, xc));
    }
};

qtip::HostLinear QwenStage::load_host(const QwenCheckpoint &ck, int layer, const std::string &name,
                                            int in, int out) {
    const std::string base = layer_prefix + std::to_string(layer) + "." + name + ".";
    ck.tensor(base + "trellis");  // existence + index check
    const SafeTensorFile &f = ck.tensor(base + "trellis");
    qtip::HostLinear l;
    l.in = in;
    l.out = out;
    auto raw = f.bytes(base + "trellis");
    l.trellis.resize(raw.size() / 2);
    std::memcpy(l.trellis.data(), raw.data(), raw.size());
    auto floats = [&](const std::string &n, size_t size) {
        auto v = f.floats(n);
        if (v.size() != size) throw std::runtime_error("invalid QTIP vector " + n);
        std::vector<float> r(size);
        for (size_t i = 0; i < size; ++i) r[i] = v[i];
        return r;
    };
    l.su = floats(base + "SU", size_t(in));
    l.sv = floats(base + "SV", size_t(out));
    auto t = f.bytes(base + "tlut");
    l.tlut.resize(1024);
    std::memcpy(l.tlut.data(), t.data(), t.size());
    return l;
}

void QwenStage::upload_linear(Linear &L, const qtip::HostLinear &h) {
    L.lin.upload({std::span<const uint16_t>(h.trellis)}, h.in);
    L.sv.upload(h.sv);
}

// Loads `model.layers.<layer>.<name>.` as a QTIP trellis linear, or — when the checkpoint stores a
// plain BF16 `weight` tensor there instead (unquantized model) — as a bf16 linear.
void QwenStage::load_linear(Linear &L, const QwenCheckpoint &ck, int layer, const std::string &name,
                                  int in, int out, const Slice &sl) {
    const std::string base = layer_prefix + std::to_string(layer) + "." + name + ".";
    if (ck.index.count(base + "trellis")) {
        if (!sl.whole()) throw std::runtime_error("tensor parallel is not supported for QTIP trellis linears");
        auto h = load_host(ck, layer, name, in, out);
        if (h.in != in || h.out != out)
            throw std::runtime_error("linear dims mismatch for " + base + ": trellis " +
                                     std::to_string(h.out) + "x" + std::to_string(h.in) + " vs config " +
                                     std::to_string(out) + "x" + std::to_string(in));
        upload_linear(L, h);
        L.su.upload(h.su);
        L.bf16 = false;
        L.m = out;
        L.n = in;
    } else if (ck.index.count(base + "weight_packed")) {
        load_fp4(L, ck, base, in, out, sl);
    } else if (ck.index.count(base + "weight_scale_inv")) {
        const SafeTensorFile &f = ck.tensor(base + "weight");
        if (f.dtype(base + "weight") != "F8_E4M3")
            throw std::runtime_error("expected F8_E4M3 weight for " + base);
        auto shp = f.shape(base + "weight");
        if (shp.size() != 2 || int(shp[0]) != out || int(shp[1]) != in)
            throw std::runtime_error("fp8 linear dims mismatch for " + base);
        L.bf16 = L.fp8 = true;
        L.m = sl.nrows(out);
        L.n = sl.ncols(in);
        auto raw = f.bytes(base + "weight");
        const uint8_t *w8 = reinterpret_cast<const uint8_t *>(raw.data());
        if (sl.whole())
            L.w8.upload(std::span<const uint8_t>(w8, raw.size()));
        else
            L.w8.upload(slice2d(w8, out, in, sl));
        const SafeTensorFile &fs = ck.tensor(base + "weight_scale_inv");
        auto sv = fs.floats(base + "weight_scale_inv");
        const int bo = (out + 127) / 128, bi = (in + 127) / 128;
        if (sv.size() != size_t(bo) * bi) throw std::runtime_error("fp8 scale dims mismatch for " + base);
        std::vector<float> sc(sv.size());
        for (size_t i = 0; i < sc.size(); ++i) sc[i] = sv[i];
        L.ws.upload(sl.whole() ? sc : slice2d(sc.data(), bo, bi, sl.blocks(128)));
    } else if (ck.index.count(base + "weight")) {
        L.bf16 = true;
        L.m = sl.nrows(out);
        L.n = sl.ncols(in);
        auto w = bf16_raw(ck, base + "weight");
        L.w.upload(sl.whole() ? w : slice2d(w.data(), out, in, sl));
    } else {
        throw std::runtime_error("no trellis or bf16 weight for " + base);
    }
}

void QwenStage::load_fp4(Linear &L, const QwenCheckpoint &ck, const std::string &base, int in, int out,
                         const Slice &sl) {
    const SafeTensorFile &f = ck.tensor(base + "weight_packed");
    if (f.dtype(base + "weight_packed") != "U8") throw std::runtime_error("expected U8 weight_packed for " + base);
    auto shp = f.shape(base + "weight_packed");
    if (shp.size() != 2 || int(shp[0]) != out || int(shp[1]) * 2 != in) throw std::runtime_error("nvfp4 dims mismatch for " + base);
    const SafeTensorFile &fsc = ck.tensor(base + "weight_scale");
    auto ssh = fsc.shape(base + "weight_scale");
    if (fsc.dtype(base + "weight_scale") != "F8_E4M3" || ssh.size() != 2 || int(ssh[0]) != out || int(ssh[1]) * 16 != in)
        throw std::runtime_error("nvfp4 scale dims mismatch for " + base);
    const float gs = ck.tensor(base + "weight_global_scale").floats(base + "weight_global_scale")[0];
    L.fp4 = true;
    L.bf16 = true;  // 'not a trellis linear' (the fp8 convention: both flags)
    L.m = sl.nrows(out);
    L.n = sl.ncols(in);
    if (L.m % 128 || L.n % 128) throw std::runtime_error("nvfp4 shard not a multiple of 128: " + base);
    auto raw = f.bytes(base + "weight_packed");
    auto rsc = fsc.bytes(base + "weight_scale");
    auto colscale = [&](int d) {  // the slice in units of d elements per byte
        Slice o = sl;
        if (sl.nc >= 0) {
            if (sl.c0 % d || sl.nc % d) throw std::runtime_error("nvfp4 column shard not aligned: " + base);
            o.c0 = sl.c0 / d;
            o.nc = sl.nc / d;
        }
        return o;
    };
    auto fake_match = [&]() {  // QWEN_NVFP4_FAKE = comma list of substrings of the tensor base name
        const char *fk = std::getenv("QWEN_NVFP4_FAKE");
        if (!fk) return false;
        std::string f = fk;
        for (size_t p0 = 0; p0 <= f.size();) {
            size_t p1 = f.find(',', p0);
            if (p1 == std::string::npos) p1 = f.size();
            if (p1 > p0 && base.find(f.substr(p0, p1 - p0)) != std::string::npos) return true;
            p0 = p1 + 1;
        }
        return false;
    };
    if (fake_match()) {
        // fake-quant reference path (diagnostic): the dequantised NVFP4 weights re-quantised to fp8 128x128 blocks and run
        // through the proven W8A8 kernels (adds fp8 weight rounding noise; independent of the W4A8 kernels)
        static const float lv[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
        const uint8_t *rp = reinterpret_cast<const uint8_t *>(raw.data()), *rs = reinterpret_cast<const uint8_t *>(rsc.data());
        std::vector<uint8_t> pks, scs;
        if (sl.whole()) {
            pks.assign(rp, rp + raw.size());
            scs.assign(rs, rs + rsc.size());
        } else {
            pks = slice2d(rp, out, in / 2, colscale(2));
            scs = slice2d(rs, out, in / 16, colscale(16));
        }
        auto e4 = [](uint8_t b) {
            const int e = (b >> 3) & 15, mm = b & 7;
            return e == 0 ? std::ldexp(float(mm) / 8.f, -6) : std::ldexp(1.f + float(mm) / 8.f, e - 7);
        };
        std::vector<uint16_t> bw(size_t(L.m) * L.n);
        for (size_t i = 0; i < bw.size(); ++i) {
            const uint8_t by = pks[i / 2];
            const int code = (i & 1) ? by >> 4 : by & 15;
            const float v = (code & 8 ? -1.f : 1.f) * lv[code & 7] * e4(scs[i / 16]) * gs;
            uint32_t u;
            std::memcpy(&u, &v, 4);
            u += 0x7fffu + ((u >> 16) & 1u);
            bw[i] = uint16_t(u >> 16);
        }
        DeviceBuffer<uint16_t> dbw;
        dbw.upload(bw);
        L.fp4 = false;
        L.fp8 = true;
        L.w8.resize(size_t(L.m) * L.n);
        L.ws.resize(size_t(L.m / 128) * (L.n / 128));
        q_quant_weight_bf16(dbw.data(), L.m, L.n, L.w8.data(), L.ws.data(), stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        return;
    }
    DeviceBuffer<uint8_t> tmp, tsc;
    const uint8_t *pk = reinterpret_cast<const uint8_t *>(raw.data());
    const uint8_t *sp = reinterpret_cast<const uint8_t *>(rsc.data());
    if (sl.whole()) {
        tmp.upload(std::span<const uint8_t>(pk, raw.size()));
        tsc.upload(std::span<const uint8_t>(sp, rsc.size()));
    } else {
        tmp.upload(slice2d(pk, out, in / 2, colscale(2)));
        tsc.upload(slice2d(sp, out, in / 16, colscale(16)));
    }
    L.w4.resize(size_t(L.m) * L.n / 16 * 9);  // 16 rows x 128 columns = 1152 bytes per chunk
    q_w4_repack(tmp.data(), tsc.data(), L.w4.data(), L.m, L.n, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    L.g4.upload(std::vector<float>(size_t(L.m / 128), gs));
    if (std::getenv("QWEN_NVFP4_SELFTEST") && base.find(std::getenv("QWEN_NVFP4_SELFTEST")) != std::string::npos) {
        // load-time check of the repack + slice + kernels on the real tensor: 20 random rows vs a host double reference
        const int R = 20;
        std::vector<uint16_t> xh(size_t(64) * L.n);
        uint32_t st = 12345;
        for (auto &v : xh) {
            st = st * 1664525u + 1013904223u;
            const float f = (float(st >> 8) / 16777216.f - 0.5f) * 4.f;
            uint32_t u;
            std::memcpy(&u, &f, 4);
            v = uint16_t(u >> 16);
        }
        DeviceBuffer<uint16_t> dx;
        dx.upload(xh);
        DeviceBuffer<float> dy, dpar;
        dy.resize(size_t(R) * L.m);
        dpar.resize(std::max<size_t>(1, std::max(q_w8a8_small_scratch(L.m, L.n, 64), q_w4a8_small_scratch(L.m, L.n, 64))));
        DeviceBuffer<uint8_t> q8(size_t(64) * L.n);
        DeviceBuffer<float> qs(size_t(64) * (L.n / 128));
        q_act_quant(dx.data(), L.n, 64, L.n, q8.data(), qs.data(), stream);
        DeviceBuffer<float> dyb(size_t(R) * L.m);
        q_w4a8_small(L.w4.data(), L.g4.data(), L.m, L.n, q8.data(), qs.data(), R, dy.data(), L.m, dpar.data(), stream);
        q_w4a8_big(L.w4.data(), L.g4.data(), L.m, L.n, q8.data(), qs.data(), R, dyb.data(), L.m, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        auto yb = dyb.download();
        auto y = dy.download();
        auto q = q8.download();
        auto xsv = qs.download();
        // slice the checkpoint data like the loader (host copies)
        std::vector<uint8_t> pks, scs;
        if (sl.whole()) {
            pks.assign(pk, pk + raw.size());
            scs.assign(sp, sp + rsc.size());
        } else {
            pks = slice2d(pk, out, in / 2, colscale(2));
            scs = slice2d(sp, out, in / 16, colscale(16));
        }
        auto e4 = [](uint8_t b) {
            const int e = (b >> 3) & 15, m = b & 7;
            return e == 0 ? std::ldexp(float(m) / 8.f, -6) : std::ldexp(1.f + float(m) / 8.f, e - 7);
        };
        static const float lv[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
        double worst = 0;
        for (int j = 0; j < L.m; j += std::max(1, L.m / 64))
            for (int r = 0; r < R; ++r) {
                double ref = 0, mag = 0;
                for (int k = 0; k < L.n; ++k) {
                    const uint8_t by = pks[size_t(j) * L.n / 2 + size_t(k) / 2];
                    const int code = (k & 1) ? by >> 4 : by & 15;
                    const double wv = (code & 8 ? -1.0 : 1.0) * lv[code & 7] * e4(scs[size_t(j) * (L.n / 16) + size_t(k) / 16]) * gs;
                    uint8_t xb = q[size_t(r) * L.n + size_t(k)];
                    const double xv = (xb & 0x80 ? -1.0 : 1.0) * e4(xb & 0x7f) * xsv[size_t(r) * (L.n / 128) + size_t(k) / 128];
                    ref += wv * xv;
                    mag += std::fabs(wv * xv);
                }
                worst = std::max(worst, std::fabs(ref - y[size_t(r) * L.m + size_t(j)]) / (mag + 1e-30));
            }
        double wb = 0;
        for (int j = 0; j < L.m; j += std::max(1, L.m / 64))
            for (int r = 0; r < R; ++r) wb = std::max(wb, double(std::fabs(yb[size_t(r) * L.m + size_t(j)] - y[size_t(r) * L.m + size_t(j)])) / (std::fabs(y[size_t(r) * L.m + size_t(j)]) + 1e-6));
        std::fprintf(stderr, "nvfp4 selftest %s (rank %d, m %d n %d): small-kernel max err/sum|wx| %.3g; big vs small max rel diff %.3g\n", base.c_str(), tp_rank, L.m, L.n, worst, wb);
    }
}

// y[rows][out] = x[rows][ldx] . L^T (fp32 out, contiguous rows; trellis slice-summed or dense bf16
// GEMM).
static bool getenv_q4_hipblaslt() {  // QWEN4_HIPBLASLT_PREFILL=1: the old (row-count dependent) hipBLASLt prefill projections, for benchmarking only
    static const bool on = std::getenv("QWEN4_HIPBLASLT_PREFILL") != nullptr;
    return on;
}
void QwenStage::run_linear(const Linear &L, const uint16_t *x, int ldx, int rows, float *y, int ldy_override) {
    const int ldy = ldy_override ? ldy_override : L.m;
    static const bool legacy = std::getenv("QWEN_FP8_LEGACY") != nullptr;
    if (hcap) hess_hit(L, x, ldx, rows);
    if (!L.view.empty()) {
        int off = 0;
        for (const Linear *p : L.view) {
            run_linear(*p, x, ldx, rows, y + off, ldy);
            off += p->m;
        }
        return;
    }
    if (L.fp4) {
        q_act_quant(x, ldx, rows, L.n, xq8.data(), xqs.data(), stream);
        if (prefill_big)
            q_w4a8_big(L.w4.data(), L.g4.data(), L.m, L.n, xq8.data(), xqs.data(), rows, y, ldy, stream);
        else
            q_w4a8(L.w4.data(), L.g4.data(), L.m, L.n, xq8.data(), xqs.data(), rows, y, ldy, gpart.data(), stream);
        return;
    }
    if (L.fp8 && !legacy && prefill_big) {
        q_act_quant(x, ldx, rows, L.n, xq8.data(), xqs.data(), stream);
        q_w8a8_big(L.w8.data(), L.ws.data(), L.m, L.n, xq8.data(), xqs.data(), rows, y, ldy, stream);
    } else if (L.fp8 && !legacy) {
        q_act_quant(x, ldx, rows, L.n, xq8.data(), xqs.data(), stream);
        q_w8a8(L.w8.data(), L.ws.data(), L.m, L.n, xq8.data(), xqs.data(), rows, y, ldy,
               gpart.data(), stream);
    } else if (L.fp8) {
        if (rows <= 8) {
            q_fp8_gemv(L.w8.data(), L.ws.data(), L.m, L.n, x, ldx, rows, y, ldy, stream);
        } else {
            if (wtmp.size() < size_t(L.m) * L.n) throw std::runtime_error("fp8 scratch too small");
            q_fp8_dequant(L.w8.data(), L.ws.data(), L.m, L.n, wtmp.data(), stream);
            dense.gemm(L.m, L.n, reinterpret_cast<const BFloat16 *>(x), ldx, rows, y, ldy,
                       reinterpret_cast<const BFloat16 *>(wtmp.data()), stream);
        }
    } else if (L.bf16 && cfg.q4 && L.m % 16 == 0 && L.n % 128 == 0 && ldx % 8 == 0 && !getenv_q4_hipblaslt()) {
        // Qwen4: row-invariant bf16 projections for every row count (hipBLASLt / the GEMV give results that depend on the row's position and the pass's
        // row count; the same kernel as decode makes batched == alone and prefill row == decode row). 64-row blocks, weights re-read per block.
        for (int r0 = 0; r0 < rows; r0 += 64)
            q4_gemm_bf16(L.w.data(), L.m, L.n, x + size_t(r0) * ldx, ldx, std::min(64, rows - r0), y + size_t(r0) * ldy, ldy, false, stream);
    } else if (L.bf16) {
        if (rows <= 8)
            q_bf16_gemv(L.w.data(), L.m, L.n, x, ldx, rows, y, ldy, stream);
        else
            dense.gemm(L.m, L.n, reinterpret_cast<const BFloat16 *>(x), ldx, rows, y, ldy,
                       reinterpret_cast<const BFloat16 *>(L.w.data()), stream);
    } else {
        int slices = qtip::matmul_slices(L.lin.view(), rows);
        qtip::matmul(L.lin.view(), codebook.lut.data(), reinterpret_cast<const BFloat16 *>(x), ldx, rows,
                     partial.data(), slices, stream);
        q_sum_slices(partial.data(), slices, size_t(rows) * L.lin.rows, y, stream);
    }
}

#include "qwen4_stage.inc"
#include "qwen4_prefill.inc"

void QwenStage::load(const std::filesystem::path &dir) {
    if (cfg.q4) {
        load_q4(dir);
        return;
    }
    QwenCheckpoint ck(dir);
    // cfg (local dims, max_context) is set by the constructor; gcfg = checkpoint dims
    gcfg = QwenRuntimeConfig::read(dir);
    gcfg.max_context = cfg.max_context;
    const QwenRuntimeConfig &G = gcfg;
    const int r = tp_rank;
    auto rows1 = [](int a, int n) { Slice s; s.rows = {{a, n}}; return s; };
    auto cols1 = [](int a, int n) { Slice s; s.c0 = a; s.nc = n; return s; };
    if (tp_size > 1 && G.num_experts > 0) throw std::runtime_error("tensor parallel: MoE not supported");
    std::unique_ptr<QwenCheckpoint> ck4;
    if (const char *sd = std::getenv("QWEN_NVFP4_SIDE")) {
        ck4 = std::make_unique<QwenCheckpoint>(sd);
        sweep_mode = true;
    }
    layer_prefix = "model.layers.";
    if (!ck.index.count("model.layers.0.input_layernorm.weight") &&
        ck.index.count("model.language_model.layers.0.input_layernorm.weight"))
        layer_prefix = "model.language_model.layers.";
    const bool f0 = cfg.is_full(0);
    const std::string probe_name = f0 ? "self_attn.q_proj" : "linear_attn.in_proj_qkv";
    if (ck.index.count(layer_prefix + "0." + probe_name + ".trellis")) {
        // the codebook comes from the first trellis' tlut; a fully bf16 checkpoint never needs one
        qtip::HostLinear probe =
            load_host(ck, 0, probe_name, cfg.hidden, f0 ? cfg.nq * 2 * cfg.hd : cfg.conv_dim());
        qtip::Codebook cb = qtip::make_codebook(std::span<const uint16_t>(probe.tlut));
        codebook.upload(cb);
    }
    const int H = cfg.hidden, V = cfg.value_dim(), A = cfg.nq * cfg.hd;
    layers.resize(size_t(cfg.layers));
    auto load_layer = [&](int L, LayerW &w, bool full) {
        w.full = full;
        w.moe = cfg.num_experts > 0;
        std::string p = layer_prefix + std::to_string(L) + ".";
        auto up16 = [&](DeviceBuffer<uint16_t> &d, const std::string &name) {
            d.upload(bf16_raw(ck, p + name));
        };
        auto up16s = [&](DeviceBuffer<uint16_t> &d, const std::string &name, int nrows, int ncols,
                         const Slice &sl) {
            auto v = bf16_raw(ck, p + name);
            if (v.size() != size_t(nrows) * ncols) throw std::runtime_error("unexpected size of " + p + name);
            d.upload(sl.whole() ? v : slice2d(v.data(), nrows, ncols, sl));
        };
        const int hq = cfg.nq, hk = cfg.nkv, hd = G.hd;            // local heads
        const int nkl = cfg.lin_nk, nvl = cfg.lin_nv, kd = G.lin_kd, vd = G.lin_vd;
        const int Fl = cfg.inter;
        Slice s_qkv;  // DeltaNet q | k | v channel shards (in_proj_qkv rows, conv channels)
        s_qkv.rows = {{r * nkl * kd, nkl * kd}, {G.key_dim() + r * nkl * kd, nkl * kd},
                      {2 * G.key_dim() + r * nvl * vd, nvl * vd}};
        if (w.full) {
            load_linear(w.lq, ck, L, "self_attn.q_proj", H, G.nq * 2 * hd, rows1(r * hq * 2 * hd, hq * 2 * hd));
            load_linear(w.lk, ck, L, "self_attn.k_proj", H, G.nkv * hd, rows1(r * hk * hd, hk * hd));
            load_linear(w.lv, ck, L, "self_attn.v_proj", H, G.nkv * hd, rows1(r * hk * hd, hk * hd));
            load_linear(w.lo, ck, L, "self_attn.o_proj", G.nq * hd, H, cols1(r * hq * hd, hq * hd));
            up16(w.q_norm, "self_attn.q_norm.weight");
            up16(w.k_norm, "self_attn.k_norm.weight");
        } else {
            load_linear(w.l_in_qkv, ck, L, "linear_attn.in_proj_qkv", H, G.conv_dim(), s_qkv);
            load_linear(w.l_in_z, ck, L, "linear_attn.in_proj_z", H, G.value_dim(), rows1(r * nvl * vd, nvl * vd));
            load_linear(w.l_out, ck, L, "linear_attn.out_proj", G.value_dim(), H, cols1(r * nvl * vd, nvl * vd));
            {  // b|a: raw bf16 rows [2nv][H]
                std::vector<uint16_t> b = bf16_raw(ck, p + "linear_attn.in_proj_b.weight");
                std::vector<uint16_t> a = bf16_raw(ck, p + "linear_attn.in_proj_a.weight");
                if (tp_size > 1) {
                    b = slice2d(b.data(), G.lin_nv, H, rows1(r * nvl, nvl));
                    a = slice2d(a.data(), G.lin_nv, H, rows1(r * nvl, nvl));
                }
                b.insert(b.end(), a.begin(), a.end());
                w.w_ba.upload(b);
            }
            up16s(w.conv_w, "linear_attn.conv1d.weight", G.conv_dim(), G.conv_k, tp_size > 1 ? s_qkv : Slice{});
            up16(w.dn_norm, "linear_attn.norm.weight");
            {
                auto al = ck.tensor(p + "linear_attn.A_log").floats(p + "linear_attn.A_log");
                auto db = ck.tensor(p + "linear_attn.dt_bias").floats(p + "linear_attn.dt_bias");
                std::vector<float> aux;
                for (int i = r * nvl; i < (r + 1) * nvl; ++i) aux.push_back(al[size_t(i)]);
                for (int i = r * nvl; i < (r + 1) * nvl; ++i) aux.push_back(db[size_t(i)]);
                w.a_dt.upload(aux);
            }
        }
        if (w.moe) {
            const int E = cfg.num_experts, F = cfg.moe_inter, S = cfg.shared_inter;
            up16(w.w_router, "mlp.gate.weight");
            if (cfg.shared_gate) up16(w.w_sg, "mlp.shared_expert_gate.weight");
            w.e_gate.resize(size_t(E));
            w.e_up.resize(size_t(E));
            w.e_down.resize(size_t(E));
            for (int e = 0; e < E; ++e) {
                std::string ep = "mlp.experts." + std::to_string(e) + ".";
                load_linear(w.e_gate[size_t(e)], ck, L, ep + "gate_proj", H, F);
                load_linear(w.e_up[size_t(e)], ck, L, ep + "up_proj", H, F);
                load_linear(w.e_down[size_t(e)], ck, L, ep + "down_proj", F, H);
            }
            load_linear(w.sh_gate, ck, L, "mlp.shared_expert.gate_proj", H, S);
            load_linear(w.sh_up, ck, L, "mlp.shared_expert.up_proj", H, S);
            load_linear(w.sh_down, ck, L, "mlp.shared_expert.down_proj", S, H);
        } else {
            load_linear(w.lgate, ck, L, "mlp.gate_proj", H, G.inter, rows1(r * Fl, Fl));
            load_linear(w.lup, ck, L, "mlp.up_proj", H, G.inter, rows1(r * Fl, Fl));
            load_linear(w.ldown, ck, L, "mlp.down_proj", G.inter, H, cols1(r * Fl, Fl));
        }
        up16(w.ln_in, "input_layernorm.weight");
        up16(w.ln_post, "post_attention_layernorm.weight");
        if (ck4 && layer_prefix == "model.language_model.layers.") {  // sweep: fp4 alternates of every linear
            auto ld4 = [&](Linear &L4, const char *name, int in, int out, const Slice &sl) {
                load_fp4(L4, *ck4, p + name + ".", in, out, sl);
            };
            if (w.full) {
                ld4(w.lq4, "self_attn.q_proj", H, G.nq * 2 * hd, rows1(r * hq * 2 * hd, hq * 2 * hd));
                ld4(w.lk4, "self_attn.k_proj", H, G.nkv * hd, rows1(r * hk * hd, hk * hd));
                ld4(w.lv4, "self_attn.v_proj", H, G.nkv * hd, rows1(r * hk * hd, hk * hd));
                ld4(w.lo4, "self_attn.o_proj", G.nq * hd, H, cols1(r * hq * hd, hq * hd));
            } else {
                ld4(w.l_in_qkv4, "linear_attn.in_proj_qkv", H, G.conv_dim(), s_qkv);
                ld4(w.l_in_z4, "linear_attn.in_proj_z", H, G.value_dim(), rows1(r * nvl * vd, nvl * vd));
                ld4(w.l_out4, "linear_attn.out_proj", G.value_dim(), H, cols1(r * nvl * vd, nvl * vd));
            }
            ld4(w.lgate4, "mlp.gate_proj", H, G.inter, rows1(r * Fl, Fl));
            ld4(w.lup4, "mlp.up_proj", H, G.inter, rows1(r * Fl, Fl));
            ld4(w.ldown4, "mlp.down_proj", G.inter, H, cols1(r * Fl, Fl));
            w.sweep = true;
            if (const char *pe = std::getenv("QWEN_NVFP4_PERTURB")) {
                // noise-floor diagnostic: the fp4 alternates become copies of the fp8 weights with every 128x128 block
                // scale multiplied by (1 + eps) (outputs scaled by eps: a tiny, structure-free perturbation)
                const float eps = float(std::atof(pe));
                auto cp = [&](Linear &a, Linear &b) {
                    if (!a.fp8) return;
                    b = Linear{};
                    b.fp8 = b.bf16 = true;
                    b.m = a.m;
                    b.n = a.n;
                    b.w8.resize(a.w8.size());
                    HIP_CHECK(hipMemcpy(b.w8.data(), a.w8.data(), a.w8.bytes(), hipMemcpyDeviceToDevice));
                    auto sc = a.ws.download();
                    for (auto &x : sc) x *= 1.0f + eps;
                    b.ws.upload(sc);
                };
                cp(w.lq, w.lq4); cp(w.lk, w.lk4); cp(w.lv, w.lv4); cp(w.lo, w.lo4);
                cp(w.l_in_qkv, w.l_in_qkv4); cp(w.l_in_z, w.l_in_z4); cp(w.l_out, w.l_out4);
                cp(w.lgate, w.lgate4); cp(w.lup, w.lup4); cp(w.ldown, w.ldown4);
            }
        }
        auto isq = [](const Linear &l) { return l.fp8 || l.fp4; };
        if (!w.moe && isq(w.lgate) && isq(w.ldown) && (w.full ? (isq(w.lq) && isq(w.lk) && isq(w.lv) && isq(w.lo))
                                                              : (isq(w.l_in_qkv) && isq(w.l_in_z) && isq(w.l_out)))) {
            w.fused = true;
            if (w.full) fuse_any(w.f_qkv, {&w.lq, &w.lk, &w.lv}, w.sweep);
            else fuse_any(w.f_qkvz, {&w.l_in_qkv, &w.l_in_z}, w.sweep);
            fuse_any(w.f_gu, {&w.lgate, &w.lup}, w.sweep);
        }
    };
    for (int L = l_begin; L < l_end; ++L) load_layer(L, layers[size_t(L)], cfg.is_full(L));
    // MTP head (mtp.*: fc on [enorm(embed(t+1)) | hnorm(h_t)], one gated full-attention layer + dense
    // MLP, final norm; shares embed / lm_head), sharded like the main full-attention layers
    has_mtp = want_mtp && last && first && ck.index.count("mtp.fc.weight") && G.num_experts == 0;
    if (has_mtp) {
        const std::string keep = layer_prefix;
        layer_prefix = "mtp.layers.";
        load_layer(0, mtpw, true);
        layer_prefix = keep;
        if (!mtpw.fused) throw std::runtime_error("MTP: expected fp8 linears");
        mtp_norm.upload(bf16_raw(ck, "mtp.norm.weight"));
        mtp_enorm.upload(bf16_raw(ck, "mtp.pre_fc_norm_embedding.weight"));
        mtp_hnorm.upload(bf16_raw(ck, "mtp.pre_fc_norm_hidden.weight"));
        DeviceBuffer<uint16_t> fcw;
        fcw.upload(bf16_raw(ck, "mtp.fc.weight"));  // [H][2H] bf16 -> fp8 128x128 blocks (like the lm_head)
        mtp_fc.bf16 = mtp_fc.fp8 = true;
        mtp_fc.m = H;
        mtp_fc.n = 2 * H;
        mtp_fc.w8.resize(size_t(H) * 2 * H);
        mtp_fc.ws.resize(size_t(H / 128) * (2 * H / 128));
        q_quant_weight_bf16(fcw.data(), H, 2 * H, mtp_fc.w8.data(), mtp_fc.ws.data(), stream);
        HIP_CHECK(hipStreamSynchronize(stream));
    }
    std::string embed_name, norm_name;
    for (std::string nm : {"model.language_model.embed_tokens.weight", "model.embed_tokens.weight"})
        if (ck.index.count(nm)) embed_name = nm;
    for (std::string nm : {"model.language_model.norm.weight", "model.norm.weight"})
        if (ck.index.count(nm)) norm_name = nm;
    if (embed_name.empty() || norm_name.empty())
        throw std::runtime_error("cannot find embed_tokens / final norm in the checkpoint index");
    if (first || (last && cfg.tied)) embed.upload(bf16_raw(ck, embed_name));
    if (last) final_norm.upload(bf16_raw(ck, norm_name));
    if (last && !cfg.tied) {
        if (!ck.index.count("lm_head.weight"))
            throw std::runtime_error("tie_word_embeddings=false but no lm_head.weight");
        auto lw = bf16_raw(ck, "lm_head.weight");
        lm_head_w.upload(tp_size > 1 ? slice2d(lw.data(), G.vocab, H, rows1(voff, cfg.vocab)) : lw);
    }
    if (last && lm_head_w.size() && !std::getenv("QWEN_LMHEAD_BF16") && cfg.vocab % 128 == 0 && cfg.hidden % 128 == 0) {
        lm8.bf16 = lm8.fp8 = true;
        lm8.m = cfg.vocab;
        lm8.n = cfg.hidden;
        lm8.w8.resize(size_t(cfg.vocab) * cfg.hidden);
        lm8.ws.resize(size_t(cfg.vocab / 128) * (cfg.hidden / 128));
        q_quant_weight_bf16(lm_head_w.data(), cfg.vocab, cfg.hidden, lm8.w8.data(), lm8.ws.data(), stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        lm_head_w = DeviceBuffer<uint16_t>{};
    }
    if (std::getenv("QWEN_MEMDBG")) {
        size_t fr = 0, tot = 0;
        (void)hipMemGetInfo(&fr, &tot);
        std::fprintf(stderr, "mem after weights (device %d, rank %d): used %.2f GB\n", device, tp_rank, double(tot - fr) / 1e9);
    }
    // scratch
    const int R = chunk;
    const int FS = std::max(cfg.inter, cfg.shared_inter);
    const int Wz = std::max({cfg.nq * 2 * cfg.hd + 2 * cfg.nkv * cfg.hd,
                             cfg.conv_dim() + V + 2 * cfg.lin_nv, 2 * FS});
    state.resize(size_t(R) * H);
    h_norm.resize(size_t(R) * H);
    u.resize(size_t(R) * std::max({H, V, A, FS}));
    q.resize(size_t(R) * cfg.nq * 2 * cfg.hd);
    k.resize(size_t(R) * cfg.nkv * cfg.hd);
    v.resize(size_t(R) * cfg.nkv * cfg.hd);
    gate.resize(size_t(R) * A);
    attn_out.resize(size_t(R) * A);
    o_in.resize(size_t(R) * V);
    gu.resize(size_t(R) * FS);
    eX.resize(size_t(R) * H);
    z.resize(size_t(R) * Wz);
    z2.resize(size_t(R) * Wz);
    tokens_d.resize(size_t(R));
    attn_part.resize(size_t(std::max(R, 1024 / std::max(1, cfg.nkv) + 1)) * cfg.nq * 8 * size_t(cfg.hd + 2));
    // bf16 linears reuse the trellis epilogues with SV = 1: must cover the widest output row, which
    // is q_proj (nq * 2 * hd = 4096 on 0.8B) -- sizing by max(inter, hidden) read past the end
    ones_f.resize(size_t(std::max({FS, H, cfg.nq * 2 * cfg.hd, cfg.nkv * cfg.hd, cfg.conv_dim(), V})));
    {
        std::vector<float> ones(ones_f.size(), 1.0f);
        ones_f.upload(ones);
    }
    rlog.resize(size_t(R) * std::max(1, cfg.num_experts));
    rwts.resize(size_t(R) * std::max(1, cfg.topk));
    y_moe.resize(size_t(R) * H);
    sg_logit.resize(size_t(R));
    slot_w.resize(size_t(R) * std::max(1, cfg.topk));
    rids.resize(size_t(R) * std::max(1, cfg.topk));
    rcnt.resize(size_t(std::max(1, cfg.num_experts)));
    rbase.resize(size_t(std::max(1, cfg.num_experts)));
    rrun.resize(size_t(std::max(1, cfg.num_experts)));
    slot_tok.resize(size_t(R) * std::max(1, cfg.topk));
    for (auto &w : layers) {
        std::vector<const Linear *> lins = {&w.lq, &w.lk,      &w.lv,   &w.lo,   &w.lgate, &w.lup,
                                            &w.ldown, &w.l_in_qkv, &w.l_in_z, &w.l_out, &w.sh_gate,
                                            &w.sh_up, &w.sh_down};
        for (auto &e : w.e_gate) lins.push_back(&e);
        for (auto &e : w.e_up) lins.push_back(&e);
        for (auto &e : w.e_down) lins.push_back(&e);
        for (const Linear *gv : lins)
            if (!gv->bf16 && gv->lin.rows)
                max_slices = std::max<size_t>(max_slices, qtip::matmul_slices(gv->lin.view(), R));
    }
    partial.resize(max_slices * size_t(R) * Wz);
    {
        size_t wmax = 0, nmax = 0, pmax = 0;
        std::function<void(const Linear *)> visit = [&](const Linear *gv) {
            if (!gv->view.empty()) {
                for (const Linear *p : gv->view) visit(p);
                return;
            }
            if (gv->fp8 || gv->fp4) {
                if (gv->fp8) wmax = std::max(wmax, size_t(gv->m) * gv->n);
                nmax = std::max<size_t>(nmax, size_t(gv->n));
                pmax = std::max(pmax, std::max(q_w8a8_small_scratch(gv->m, gv->n, 64), q_w4a8_small_scratch(gv->m, gv->n, 64)));
            }
        };
        for (auto &w : layers)
            for (const Linear *gv : {&w.lq, &w.lk, &w.lv, &w.lo, &w.lgate, &w.lup, &w.ldown, &w.l_in_qkv,
                                     &w.l_in_z, &w.l_out, &w.f_qkv, &w.f_qkvz, &w.f_gu, &lm8, &mtp_fc, &mtpw.f_qkv,
                                     &mtpw.f_gu, &mtpw.lo, &mtpw.ldown, &w.lq4, &w.lk4, &w.lv4, &w.lo4, &w.lgate4,
                                     &w.lup4, &w.ldown4, &w.l_in_qkv4, &w.l_in_z4, &w.l_out4})
                visit(gv);
        if (R > 8 && std::getenv("QWEN_FP8_LEGACY")) wtmp.resize(wmax);
        if (nmax) {
            const size_t rr = size_t(std::max(R, 64));
            xq8.resize(rr * nmax);
            xqs.resize(rr * (nmax / 128));
            gpart.resize(std::max<size_t>(pmax, 1));
        }
    }
    if (tp_size > 1) {
        ar_slot_bytes = long(std::max(R, 64)) * H * 4;  // host slots: alloc_ar_host() (reader's NUMA node)
        ar_ctr.resize(4);
        HIP_CHECK(hipMemset(ar_ctr.data(), 0, ar_ctr.bytes()));
    }
    if (has_mtp) {
        mstate.resize(size_t(R) * H);
        mh.resize(size_t(R) * H);
        mx.resize(size_t(R) * 2 * H);
        mtok_d.resize(size_t(R));
    }
    if (tp_size > 1) {
        for (auto &b : zsend) b.resize(size_t(R) * H);
        zrecv.resize(size_t(R) * H);
        for (int i = 0; i < 2; ++i) {
            HIP_CHECK(hipEventCreateWithFlags(&send_ev[i], hipEventDisableTiming));
            HIP_CHECK(hipEventCreateWithFlags(&pulled_ev[i], hipEventDisableTiming));
            HIP_CHECK(hipEventRecord(send_ev[i], stream));
            HIP_CHECK(hipEventRecord(pulled_ev[i], stream));
        }
    }
    if (!last) return;
    logits_all.resize(size_t(std::min(R, 16)) * cfg.vocab);
    logits_d.resize(size_t(std::min(R, 16)) * cfg.vocab);
    logits_h.resize(size_t(cfg.vocab));
}

// logits of state rows [row0, row0+nrows) -> logits_all (sub-batches of <= 16 rows)
void QwenStage::lm_head_rows(int row0, int nrows) {
    lm_head_enqueue(row0, nrows);
    HIP_CHECK(hipStreamSynchronize(stream));
    if (const char *lp = std::getenv("QWEN_LOGITS_OUT")) {
        static bool once = false;
        if (!once) {
            once = true;
            std::ofstream f(lp, std::ios::binary);
            f.write(reinterpret_cast<const char *>(logits_all.data()), std::streamsize(size_t(nrows) * cfg.vocab * 4));
        }
    }
    if (std::getenv("QWEN_RT_DBG")) {
        float *row = logits_all.data();
        for (int k = 0; k < 3; ++k) {
            int am = 0;
            for (long v = 1; v < cfg.vocab; ++v)
                if (row[size_t(v)] > row[size_t(am)]) am = int(v);
            std::fprintf(stderr, "logit top%d: id %d val %.4f; samples: %.3f %.3f %.3f\n", k, am,
                         row[size_t(am)], row[0], row[1], row[100]);
            row[size_t(am)] = -1e30f;
        }
    }
}

void QwenStage::lm_head_enqueue(int row0, int nrows) {
    const int H = cfg.hidden;
    const uint16_t *head = lm_head_w.size() ? lm_head_w.data() : embed.data();
    if (!cfg.q4) q_zc_norm(state.data() + size_t(row0) * H, nrows, H, final_norm.data(), cfg.eps, stream);  // qwen4: the final HC mixer is the norm
    for (int r0 = 0; r0 < nrows; r0 += 16) {
        int nr = std::min(16, nrows - r0);
        if (lm8.fp8)
            run_linear(lm8, state.data() + size_t(row0 + r0) * H, H, nr, logits_d.data() + size_t(r0) * cfg.vocab);
        else if (nr <= 8)
            q_bf16_gemv(head, cfg.vocab, H, state.data() + size_t(row0 + r0) * H, H, nr,
                        logits_d.data() + size_t(r0) * cfg.vocab, cfg.vocab, stream);
        else
            dense.gemm(cfg.vocab, H,
                       reinterpret_cast<const BFloat16 *>(state.data() + size_t(row0 + r0) * H), H, nr,
                       logits_d.data() + size_t(r0) * cfg.vocab, cfg.vocab,
                       reinterpret_cast<const BFloat16 *>(head), stream);
        HIP_CHECK(hipMemcpyAsync(logits_all.data() + size_t(r0) * cfg.vocab,
                                 logits_d.data() + size_t(r0) * cfg.vocab, size_t(nr) * cfg.vocab * 4,
                                 hipMemcpyDeviceToHost, stream));
    }
}

// MoE MLP block: router (softmax -> top-k -> renorm), routed experts on compact per-expert token
// lists, sigmoid-gated shared expert. Experts are QTIP trellis linears or plain bf16 (same Linear).
void QwenStage::moe_block(LayerW &w, int rows) {
    const QwenRuntimeConfig &c = cfg;
    const int H = c.hidden, E = c.num_experts, K = c.topk, F = c.moe_inter, S = c.shared_inter;
    const bool e16 = !w.e_gate.empty() && w.e_gate[0].bf16;
    // h_norm = zc-norm(state, ln_post): router + shared-gate + bf16-expert input
    q_zc_norm_to(h_norm.data(), state.data(), rows, H, w.ln_post.data(), c.eps, stream);
    dense.gemm(E, H, reinterpret_cast<const BFloat16 *>(h_norm.data()), H, rows, rlog.data(), E,
               reinterpret_cast<const BFloat16 *>(w.w_router.data()), stream);
    HIP_CHECK(hipMemsetAsync(rcnt.data(), 0, rcnt.bytes(), stream));
    q_moe_route(rlog.data(), rows, E, K, rwts.data(), rids.data(), rcnt.data(), stream);
    q_moe_scan(rcnt.data(), rbase.data(), E, stream);
    HIP_CHECK(hipMemsetAsync(rrun.data(), 0, rrun.bytes(), stream));
    q_moe_route_fill(rlog.data(), rows, E, K, rbase.data(), rrun.data(), slot_tok.data(), slot_w.data(),
                     stream);
    std::vector<int> cnt{size_t(E)}, base{size_t(E)};
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(cnt.data(), rcnt.data(), size_t(E) * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(base.data(), rbase.data(), size_t(E) * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemsetAsync(y_moe.data(), 0, size_t(rows) * H * 4, stream));
    // routed experts
    for (int e = 0; e < E; ++e) {
        const int ne = cnt[size_t(e)];
        if (ne <= 0) continue;
        const Linear &lg = w.e_gate[size_t(e)];
        const Linear &lu = w.e_up[size_t(e)];
        const Linear &ld = w.e_down[size_t(e)];
        const int *tok_e = slot_tok.data() + base[size_t(e)];
        const float *w_e = slot_w.data() + base[size_t(e)];
        q_moe_gather(state.data(), H, tok_e, eX.data(), ne, stream);  // raw rows
        if (!e16) {
            q_input_transform(eX.data(), ne, H, w.ln_post.data(), c.eps, lg.su.data(), H, u.data(), H,
                              stream);
            run_linear(lg, u.data(), H, ne, z.data());
            q_hadamard_rows(z.data(), ne, F, F, false, stream);
            run_linear(lu, u.data(), H, ne, z2.data());
            q_hadamard_rows(z2.data(), ne, F, F, false, stream);
            q_gateup(z.data(), z2.data(), lg.sv.data(), lu.sv.data(), gu.data(), ne, F, F, stream);
            q_input_transform(gu.data(), ne, F, nullptr, 0, ld.su.data(), F, u.data(), F, stream);
            run_linear(ld, u.data(), F, ne, z.data());
            q_hadamard_rows(z.data(), ne, H, H, false, stream);
            q_moe_scatter_sv_add(y_moe.data(), z.data(), ld.sv.data(), tok_e, w_e, ne, H, stream);
        } else {
            q_zc_norm(eX.data(), ne, H, w.ln_post.data(), c.eps, stream);
            run_linear(lg, eX.data(), H, ne, z.data());
            run_linear(lu, eX.data(), H, ne, z2.data());
            q_gateup(z.data(), z2.data(), ones_f.data(), ones_f.data(), gu.data(), ne, F, F, stream);
            run_linear(ld, gu.data(), F, ne, z.data());
            q_moe_scatter_sv_add(y_moe.data(), z.data(), ones_f.data(), tok_e, w_e, ne, H, stream);
        }
    }
    // shared expert (+ sigmoid gate)
    const bool s16 = w.sh_gate.bf16;
    if (!s16) {
        q_input_transform(state.data(), rows, H, w.ln_post.data(), c.eps, w.sh_gate.su.data(), H,
                          u.data(), H, stream);
        run_linear(w.sh_gate, u.data(), H, rows, z.data());
        q_hadamard_rows(z.data(), rows, S, S, false, stream);
        run_linear(w.sh_up, u.data(), H, rows, z2.data());
        q_hadamard_rows(z2.data(), rows, S, S, false, stream);
        q_gateup(z.data(), z2.data(), w.sh_gate.sv.data(), w.sh_up.sv.data(), gu.data(), rows, S, S,
                 stream);
        q_input_transform(gu.data(), rows, S, nullptr, 0, w.sh_down.su.data(), S, u.data(), S, stream);
        run_linear(w.sh_down, u.data(), S, rows, z.data());
        q_hadamard_rows(z.data(), rows, H, H, false, stream);
        if (c.shared_gate) {
            dense.gemm(1, H, reinterpret_cast<const BFloat16 *>(h_norm.data()), H, rows, sg_logit.data(),
                       1, reinterpret_cast<const BFloat16 *>(w.w_sg.data()), stream);
            q_moe_sv_add_gated(z.data(), w.sh_down.sv.data(), sg_logit.data(), state.data(), rows, H,
                               stream);
        } else {
            q_moe_sv_add_gated(z.data(), w.sh_down.sv.data(), nullptr, state.data(), rows, H, stream);
        }
    } else {
        run_linear(w.sh_gate, h_norm.data(), H, rows, z.data());
        run_linear(w.sh_up, h_norm.data(), H, rows, z2.data());
        q_gateup(z.data(), z2.data(), ones_f.data(), ones_f.data(), gu.data(), rows, S, S, stream);
        run_linear(w.sh_down, gu.data(), S, rows, z.data());
        if (c.shared_gate) {
            dense.gemm(1, H, reinterpret_cast<const BFloat16 *>(h_norm.data()), H, rows, sg_logit.data(),
                       1, reinterpret_cast<const BFloat16 *>(w.w_sg.data()), stream);
            q_moe_sv_add_gated(z.data(), ones_f.data(), sg_logit.data(), state.data(), rows, H, stream);
        } else {
            q_moe_sv_add_gated(z.data(), ones_f.data(), nullptr, state.data(), rows, H, stream);
        }
    }
    q_moe_residual_add(state.data(), y_moe.data(), rows, H, stream);
}

// 0: the classic layer loop (not eligible: single GPU, trellis / MoE / non-fused layers, debug env, ...); else the number of
// parts of the split pass (1 = same code path without the overlap: every eligible prefill pass takes this path, so the bits
// do not depend on how a prompt is split into passes)
int QwenStage::split_parts(int rows) const {
    if (tp_size != 2 || !tp_peer || !prefill_big || hcap) return 0;
    if (cfg.hd != 256 || cfg.lin_kd != 128 || cfg.lin_vd != 128) return 0;
    static const bool off = std::getenv("QWEN_AR_FP32") || std::getenv("QWEN_ATTN_SPLIT") || std::getenv("QWEN_RT_DBG") ||
                            std::getenv("QWEN_DUMP_LAYERS") || std::getenv("QWEN_DELTA_V1") || std::getenv("QWEN_DELTA_STEP") ||
                            std::getenv("QWEN_FP8_LEGACY") || std::getenv("QWEN_PF_PARTS_OFF");
    if (off) return 0;
    for (int L = l_begin; L < l_end; ++L)
        if (!layers[size_t(L)].fused || layers[size_t(L)].moe) return 0;
    const char *pe = std::getenv("QWEN_PF_PARTS");  // read per pass (benches switch it)
    const int want = pe ? std::atoi(pe) : 2;
    const char *me = std::getenv("QWEN_PF_SPLIT_MIN");
    const int minrows = me ? std::atoi(me) : 512;
    if (want < 2 || rows < minrows) return 1;
    return std::max(1, std::min({want, 4, rows / 128}));
}

void QwenStage::ar_round_start(ArRnd &r, int r0, int nr) {
    const int H = cfg.hidden;
    if (!ar_cs) {
        HIP_CHECK(hipStreamCreateWithFlags(&ar_cs, hipStreamNonBlocking));
        HIP_CHECK(hipEventCreateWithFlags(&ar_ev_go, hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ar_ev_done, hipEventDisableTiming));
    }
    if (!r.ready) {
        HIP_CHECK(hipEventCreateWithFlags(&r.ready, hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&r.done, hipEventDisableTiming));
    }
    const long n = long(nr) * H, off = long(r0) * H * 2;
    const char *stage = reinterpret_cast<const char *>(zsend[0].data()) + off;  // bf16 partial (GEMM epilogue)
    const unsigned s = ar_hseq++;  // explicit round number: several rounds are in flight
    const long slot = long(s % unsigned(AR_SLOTS));
    HIP_CHECK(hipEventRecord(r.ready, stream));
    HIP_CHECK(hipStreamWaitEvent(ar_cs, r.ready, 0));
    HIP_CHECK(hipMemcpyAsync(ar_host + slot * ar_slot_bytes + off, stage, size_t(n) * 2, hipMemcpyDeviceToHost, ar_cs));
    q_ar_flag_s(ar_flags, s, AR_SLOTS, ar_cs);
    q_ar_wait_s(tp_peer->ar_flags, s, AR_SLOTS, ar_cs);
    HIP_CHECK(hipMemcpyAsync(reinterpret_cast<char *>(zrecv.data()) + off, tp_peer->ar_host + slot * ar_slot_bytes + off,
                             size_t(n) * 2, hipMemcpyHostToDevice, ar_cs));
    HIP_CHECK(hipEventRecord(r.done, ar_cs));
    r.r0 = r0;
    r.nr = nr;
    r.pend = true;
}

bool QwenStage::ar_round_finish(ArRnd &r, const uint16_t *fuse_ln) {
    if (!r.pend) return false;
    const int H = cfg.hidden;
    HIP_CHECK(hipStreamWaitEvent(stream, r.done, 0));
    const long off = long(r.r0) * H;
    r.pend = false;
    static const bool fused_on = !env_zero("QWEN_ADDNORM_FUSED");
    if (fuse_ln && fused_on && H <= 8192) {
        q_ar_add_norm_quant(state.data() + off, reinterpret_cast<const uint16_t *>(zsend[0].data()) + off,
                            reinterpret_cast<const uint16_t *>(zrecv.data()) + off, tp_rank, r.nr, H, fuse_ln, cfg.eps, h_norm.data(),
                            xq8.data(), xqs.data(), stream);
        return true;
    }
    q_ar_add_bf16(state.data() + off, reinterpret_cast<const uint16_t *>(zsend[0].data()) + off,
                  reinterpret_cast<const uint16_t *>(zrecv.data()) + off, long(r.nr) * H, tp_rank, stream);
    return false;
}

void QwenStage::forward_layers_split(int rows, const std::vector<Seg> &sv, int parts) {
    const QwenRuntimeConfig &c = cfg;
    const int H = c.hidden, A = c.nq * c.hd, V = c.value_dim(), F = c.inter;
    struct Part {
        int r0, nr;
        std::vector<Seg> sg;
    };
    std::vector<Part> pt;
    const int per = ((rows + parts - 1) / parts + 127) / 128 * 128;  // GEMM row tile
    // part boundaries (multiples of the GEMM row tile) are moved up to the next multiple of 64 ABSOLUTE positions inside a segment:
    // the chunked DeltaNet scan is bit-exact across a split only on its 64-position chunk grid (packed == alone, parts 1 / 2 / 4)
    std::vector<int> bnd{0};
    for (int r = per; r < rows; r += per) {
        int rb = r;
        for (const Seg &sg : sv)
            if (r > sg.row0 && r < sg.row0 + sg.n) {
                const int apos = sg.pos0 + (r - sg.row0);
                rb = std::min(r + (64 - apos % 64) % 64, sg.row0 + sg.n);
            }
        if (rb > bnd.back() && rb < rows) bnd.push_back(rb);
    }
    bnd.push_back(rows);
    for (size_t bi = 0; bi + 1 < bnd.size(); ++bi) {
        const int r0 = bnd[bi];
        Part p{r0, bnd[bi + 1] - r0, {}};
        for (const Seg &sg : sv) {
            const int lo = std::max(sg.row0, p.r0), hi = std::min(sg.row0 + sg.n, p.r0 + p.nr);
            if (hi > lo) p.sg.push_back({sg.slot, sg.pos0 + (lo - sg.row0), lo - p.r0, hi - lo});
        }
        pt.push_back(std::move(p));
    }
    if (arr.size() < pt.size()) arr.resize(pt.size());
    static const bool nq_fused = !env_zero("QWEN_NQ_FUSED");
    const int Wq = c.nq * 2 * c.hd, Wk = c.nkv * c.hd, Wf = Wq + 2 * Wk;
    const int Wc = c.conv_dim(), nv = c.lin_nv, Wz = Wc + V + 2 * nv;
    // row-parallel linear -> bf16 partial of the part (zsend[0] viewed as [rows][H] bf16): the W8A8 GEMM writes bf16(acc)
    // directly (the all-reduce rounds both partials to bf16 anyway); other kinds: fp32 GEMM + conversion
    auto part_linear = [&](const Linear &L, const uint16_t *x, int ldx, const Part &pp) {
        uint16_t *pb = reinterpret_cast<uint16_t *>(zsend[0].data()) + size_t(pp.r0) * H;
        if (L.fp8 && !L.fp4 && L.view.empty() && L.m == H) {
            q_act_quant(x, ldx, pp.nr, L.n, xq8.data(), xqs.data(), stream);
            q_w8a8_big_bf16(L.w8.data(), L.ws.data(), L.m, L.n, xq8.data(), xqs.data(), pp.nr, pb, L.m, stream);
        } else if (L.fp4 && !L.fp8 && L.view.empty() && L.m == H && !w4_exact()) {
            q_act_quant(x, ldx, pp.nr, L.n, xq8.data(), xqs.data(), stream);
            q_w4a8_big_bf16(L.w4.data(), L.g4.data(), L.m, L.n, xq8.data(), xqs.data(), pp.nr, pb, L.m, stream);
        } else {
            run_linear(L, x, ldx, pp.nr, zsend[1].data());
            q_f32_to_bf16(zsend[1].data(), pb, long(pp.nr) * H, stream);
        }
    };
    // attention / DeltaNet half of the layer up to the o_proj / out_proj partial (zsend[0] rows of the part)
    // DeltaNet layer in three steps (z / o_in rows of a part live at r0: the scan of one part may run on the side stream
    // while the next part's projections run on the main stream)
    auto delta_pre = [&](LayerW &w, const Part &pp, bool nq) {
        const int nr = pp.nr;
        const Linear &Lin = w.f_qkvz;
        float *zb = z.data() + size_t(pp.r0) * Wz;
        if (nq) big_q(Lin, nr, zb, Wz);
        else run_linear(w.f_qkvz, h_norm.data(), H, nr, zb, Wz);
        ba_proj(w, h_norm.data(), nr, zb + Wc + V, Wz);
    };
    auto delta_scan = [&](LayerW &w, const Part &pp, hipStream_t strm) {
        float *zb = z.data() + size_t(pp.r0) * Wz;
        for (const Seg &sg : pp.sg)
            q_delta_chunk2(zb + size_t(sg.row0) * Wz, w.conv_w.data(), w.dn_norm.data(), w.a_dt.data(),
                           w.ring.data() + size_t(sent(sg.slot)) * c.conv_dim() * c.conv_k,
                           reinterpret_cast<float *>(reinterpret_cast<char *>(w.dstate.data()) +
                                                     size_t(sent(sg.slot)) * c.lin_nv * c.lin_kd * c.lin_vd *
                                                         (std::getenv("QWEN_DSTATE_BF16") ? 2 : 4)),
                           o_in.data() + size_t(pp.r0 + sg.row0) * V, z2.data(), sg.n, sg.pos0, Wc, V, c.lin_nk, nv, c.conv_k,
                           c.eps, strm);
    };
    auto delta_out = [&](LayerW &w, const Part &pp) { part_linear(w.l_out, o_in.data() + size_t(pp.r0) * V, V, pp); };
    auto stage1 = [&](LayerW &w, const Part &pp, bool pre) {  // pre: the norm (+ quantisation) ran in the all-reduce add
        const int nr = pp.nr;
        uint16_t *st = state.data() + size_t(pp.r0) * H;
        const Linear &Lin = w.full ? w.f_qkv : w.f_qkvz;
        const bool nq = nq_ok(Lin);  // norm + fp8 quantisation in one pass (fp8 / fp4 weights)
        if (pre) {}
        else if (nq) q_norm_quant(st, nr, H, w.ln_in.data(), c.eps, h_norm.data(), xq8.data(), xqs.data(), stream);
        else q_zc_norm_to(h_norm.data(), st, nr, H, w.ln_in.data(), c.eps, stream);
        if (w.full) {
            if (nq) big_q(Lin, nr, z.data(), Lin.m);
            else run_linear(w.f_qkv, h_norm.data(), H, nr, z.data());
            q_sv_cast(z.data(), ones_f.data(), q.data(), nr, Wq, Wf, stream);
            q_sv_cast(z.data() + Wq, ones_f.data(), k.data(), nr, Wk, Wf, stream);
            q_sv_cast(z.data() + Wq + Wk, ones_f.data(), v.data(), nr, Wk, Wf, stream);
            for (const Seg &sg : pp.sg) {
                const int *spt = ptab_d.data() + size_t(sg.slot) * maxpages;
                q_qk_norm_rope(q.data() + size_t(sg.row0) * Wq, k.data() + size_t(sg.row0) * Wk,
                               v.data() + size_t(sg.row0) * Wk, gate.data() + size_t(sg.row0) * A, kvc(w), sg.n, sg.pos0, c.nq,
                               c.nkv, c.hd, c.rot_dim, c.theta, w.q_norm.data(), w.k_norm.data(), c.eps, stream, spt);
                q_flash_prefill(q.data() + size_t(sg.row0) * Wq, kvc(w), gate.data() + size_t(sg.row0) * A,
                                attn_out.data() + size_t(sg.row0) * A, sg.n, sg.pos0, c.nq, c.nkv, c.hd,
                                1.0f / std::sqrt(float(c.hd)), spt, attn_part.data(), attn_part.size(), stream);
            }
            part_linear(w.lo, attn_out.data(), A, pp);
        } else {
            delta_pre(w, pp, nq);
            delta_scan(w, pp, stream);
            delta_out(w, pp);
        }
    };
    auto delta_norm = [&](LayerW &w, const Part &pp) -> bool {
        uint16_t *st = state.data() + size_t(pp.r0) * H;
        const Linear &Lin = w.f_qkvz;
        const bool nq = nq_ok(Lin);
        if (nq) q_norm_quant(st, pp.nr, H, w.ln_in.data(), c.eps, h_norm.data(), xq8.data(), xqs.data(), stream);
        else q_zc_norm_to(h_norm.data(), st, pp.nr, H, w.ln_in.data(), c.eps, stream);
        return nq;
    };
    auto stage2 = [&](LayerW &w, const Part &pp, bool pre) {
        const int nr = pp.nr;
        uint16_t *st = state.data() + size_t(pp.r0) * H;
        const bool nq = nq_ok(w.f_gu);
        if (pre) {}
        else if (nq) q_norm_quant(st, nr, H, w.ln_post.data(), c.eps, h_norm.data(), xq8.data(), xqs.data(), stream);
        else q_zc_norm_to(h_norm.data(), st, nr, H, w.ln_post.data(), c.eps, stream);
        gate_up(w, nr, h_norm.data(), nq);
        part_linear(w.ldown, gu.data(), F, pp);
    };
    const int np = int(pt.size());
    const unsigned h_start = ar_hseq;
    // QWEN_PF_SIDE=1: DeltaNet scans on a side stream (overlap with the next part's GEMMs). Measured slower on this box (the scan
    // blocks wait for CU slots behind the GEMM waves): off by default; read per pass
    const char *se = std::getenv("QWEN_PF_SIDE");
    const bool use_side = np >= 2 && se && se[0] == '1';
    if (use_side && !side_s) {
        HIP_CHECK(hipStreamCreateWithFlags(&side_s, hipStreamNonBlocking));
        for (int i = 0; i < 4; ++i) {
            hipEvent_t a, d;
            HIP_CHECK(hipEventCreateWithFlags(&a, hipEventDisableTiming));
            HIP_CHECK(hipEventCreateWithFlags(&d, hipEventDisableTiming));
            ev_a.push_back(a);
            ev_d.push_back(d);
        }
    }
    for (int L = l_begin; L < l_end; ++L) {
        LayerW &w = layers[size_t(L)];
        if (!w.full && use_side) {
            // DeltaNet layer: projections of all parts on the main stream, each part's scan on the side stream (state
            // order: part 0, 1, ...), the out-projection of a part waits for its scan: the scans overlap the GEMMs
            for (int h = 0; h < np; ++h) {
                ar_round_finish(arr[size_t(h)]);
                const bool nq = delta_norm(w, pt[size_t(h)]);
                delta_pre(w, pt[size_t(h)], nq);
                HIP_CHECK(hipEventRecord(ev_a[size_t(h)], stream));
                HIP_CHECK(hipStreamWaitEvent(side_s, ev_a[size_t(h)], 0));
                delta_scan(w, pt[size_t(h)], side_s);
                HIP_CHECK(hipEventRecord(ev_d[size_t(h)], side_s));
            }
            for (int h = 0; h < np; ++h) {
                HIP_CHECK(hipStreamWaitEvent(stream, ev_d[size_t(h)], 0));
                delta_out(w, pt[size_t(h)]);
                ar_round_start(arr[size_t(h)], pt[size_t(h)].r0, pt[size_t(h)].nr);
            }
        } else
        for (int h = 0; h < np; ++h) {
            const bool pre = ar_round_finish(arr[size_t(h)], nq_ok(w.full ? w.f_qkv : w.f_qkvz) ? w.ln_in.data() : nullptr);  // previous layer's MLP all-reduce of this part
            stage1(w, pt[size_t(h)], pre);
            ar_round_start(arr[size_t(h)], pt[size_t(h)].r0, pt[size_t(h)].nr);
        }
        for (int h = 0; h < np; ++h) {
            const bool pre = ar_round_finish(arr[size_t(h)], nq_ok(w.f_gu) ? w.ln_post.data() : nullptr);
            stage2(w, pt[size_t(h)], pre);
            ar_round_start(arr[size_t(h)], pt[size_t(h)].r0, pt[size_t(h)].nr);
        }
    }
    for (int h = 0; h < np; ++h) ar_round_finish(arr[size_t(h)]);
    q_ar_seq_add(ar_ctr.data(), ar_hseq - h_start, stream);  // these rounds did not advance the device exchange counter
}

void QwenStage::forward_chunk(const int *tokens_h, int rows, int slot, int pos0) {
    if (cfg.q4) {
        forward_chunk_q4(tokens_h, rows, slot, pos0);
        return;
    }
    const QwenRuntimeConfig &c = cfg;
    const int H = c.hidden, A = c.nq * c.hd, V = c.value_dim(), F = c.inter;
    const std::vector<Seg> sv = segs.empty() ? std::vector<Seg>{{slot, pos0, 0, rows}} : segs;
    if (sv.size() > 1 && (c.hd != 256 || std::getenv("QWEN_DELTA_V1") || std::getenv("QWEN_DELTA_STEP")))
        throw std::runtime_error("multi-sequence prefill needs the split attention + DeltaNet v2 kernels");
    const size_t ring_off = size_t(sent(slot)) * c.conv_dim() * c.conv_k;
    const size_t st_off = size_t(sent(slot)) * c.lin_nv * c.lin_kd * c.lin_vd;
    if (next) HIP_CHECK(hipStreamWaitEvent(stream, next->took_ev, 0));  // state free to overwrite
    if (first) {
        if (rows == 1 && tok_pinned) {  // decode: callers sync every step, the pinned slot is free
            *tok_pinned = *tokens_h;
            HIP_CHECK(hipMemcpyAsync(tokens_d.data(), tok_pinned, 4, hipMemcpyHostToDevice, stream));
        } else {
            HIP_CHECK(hipMemcpyAsync(tokens_d.data(), tokens_h, size_t(rows) * 4, hipMemcpyHostToDevice, stream));
        }
        q_embed_gather(embed.data(), tokens_d.data(), state.data(), rows, H, stream);
    } else {  // hidden state from the previous pipeline stage (other GPU)
        HIP_CHECK(hipStreamWaitEvent(stream, prev->done_ev, 0));
        if (p2p)
            q_copy_u16(state.data(), prev->state.data(), long(rows) * H, stream);
        else
            HIP_CHECK(hipMemcpyPeerAsync(state.data(), device, prev->state.data(), prev->device,
                                         size_t(rows) * H * 2, stream));
        HIP_CHECK(hipEventRecord(took_ev, stream));
    }
    if (std::getenv("QWEN_RT_DBG")) {
        HIP_CHECK(hipStreamSynchronize(stream));  // download() is a null-stream copy
        std::vector<uint16_t> h = state.download();
        std::fprintf(stderr, "embed row0: %.4f %.4f %.4f %.4f  raw %04x %04x\n",
                     float(BFloat16::from_bits(h[0])), float(BFloat16::from_bits(h[1])),
                     float(BFloat16::from_bits(h[2])), float(BFloat16::from_bits(h[3])), h[0], h[1]);
    }
    // one trellis projection: rotated input is already in u (row stride n); z <- sum slices (dense f32)
    auto proj = [&](const Linear &lin, int n, float *zdst) {
        int slices = qtip::matmul_slices(lin.lin.view(), rows);
        qtip::matmul(lin.lin.view(), codebook.lut.data(), reinterpret_cast<const BFloat16 *>(u.data()), n,
                     rows, partial.data(), slices, stream);
        q_sum_slices(partial.data(), slices, size_t(rows) * lin.lin.rows, zdst, stream);
    };
    // QWEN_PF_TIMING: host enqueue time per 16 layers (stderr)
    static const bool pf_timing = std::getenv("QWEN_PF_TIMING") != nullptr;
    const auto ht0 = std::chrono::steady_clock::now();
    auto hms = [&]() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count(); };
    std::string htl;
    const int sp_parts = split_parts(rows);
    if (sp_parts >= 1) forward_layers_split(rows, sv, sp_parts);
    else
    for (int L = l_begin; L < l_end; ++L) {
        if (pf_timing && L % 16 == 0) htl += " L" + std::to_string(L) + "@" + std::to_string(int(hms() * 10) / 10.0).substr(0, 6);
        LayerW &w = layers[size_t(L)];
        const bool lin16 = w.fused || (w.full ? w.lq.bf16 : w.l_in_qkv.bf16);  // bf16 / fp8 (non-trellis) linears
        auto zc_hidden = [&]() {  // h_norm = zc-norm(state, ln_in): plain input of bf16 linears
            q_zc_norm_to(h_norm.data(), state.data(), rows, H, w.ln_in.data(), c.eps, stream);
        };
        if (w.full) {
            const int Wq = c.nq * 2 * c.hd, Wk = c.nkv * c.hd;
            if (!lin16) {
                q_input_transform(state.data(), rows, H, w.ln_in.data(), c.eps, w.lq.su.data(), H,
                                  u.data(), H, stream);
                proj(w.lq, H, z.data());
                q_hadamard_rows(z.data(), rows, Wq, Wq, false, stream);
                q_sv_cast(z.data(), w.lq.sv.data(), q.data(), rows, Wq, Wq, stream);
                proj(w.lk, H, z.data());
                q_hadamard_rows(z.data(), rows, Wk, Wk, false, stream);
                q_sv_cast(z.data(), w.lk.sv.data(), k.data(), rows, Wk, Wk, stream);
                proj(w.lv, H, z.data());
                q_hadamard_rows(z.data(), rows, Wk, Wk, false, stream);
                q_sv_cast(z.data(), w.lv.sv.data(), v.data(), rows, Wk, Wk, stream);
            } else if (w.fused) {
                zc_hidden();
                const int Wf = Wq + 2 * Wk;
                run_linear(w.f_qkv, h_norm.data(), H, rows, z.data());
                q_sv_cast(z.data(), ones_f.data(), q.data(), rows, Wq, Wf, stream);
                q_sv_cast(z.data() + Wq, ones_f.data(), k.data(), rows, Wk, Wf, stream);
                q_sv_cast(z.data() + Wq + Wk, ones_f.data(), v.data(), rows, Wk, Wf, stream);
            } else {
                zc_hidden();
                run_linear(w.lq, h_norm.data(), H, rows, z.data());
                q_sv_cast(z.data(), ones_f.data(), q.data(), rows, Wq, Wq, stream);
                run_linear(w.lk, h_norm.data(), H, rows, z.data());
                q_sv_cast(z.data(), ones_f.data(), k.data(), rows, Wk, Wk, stream);
                run_linear(w.lv, h_norm.data(), H, rows, z.data());
                q_sv_cast(z.data(), ones_f.data(), v.data(), rows, Wk, Wk, stream);
            }
            for (const Seg &sg : sv) {
                const int *spt = ptab_d.data() + size_t(sg.slot) * maxpages;
                q_qk_norm_rope(q.data() + size_t(sg.row0) * Wq, k.data() + size_t(sg.row0) * Wk,
                               v.data() + size_t(sg.row0) * Wk, gate.data() + size_t(sg.row0) * A, kvc(w), sg.n, sg.pos0, c.nq, c.nkv, c.hd, c.rot_dim, c.theta, w.q_norm.data(),
                               w.k_norm.data(), c.eps, stream, spt);
                static const bool split_attn = std::getenv("QWEN_ATTN_SPLIT") != nullptr;
                // bf16 WMMA flash attention; serving prefill uses it for pieces of any length: a row's
                // result then does not depend on how the prompt is split (prefix cache resumes)
                if (c.hd == 256 && (sg.n >= 16 || prefill_big) && !split_attn)
                    q_flash_prefill(q.data() + size_t(sg.row0) * Wq, kvc(w),
                                    gate.data() + size_t(sg.row0) * A, attn_out.data() + size_t(sg.row0) * A, sg.n,
                                    sg.pos0, c.nq, c.nkv, c.hd, 1.0f / std::sqrt(float(c.hd)), spt,
                                    attn_part.data(), attn_part.size(), stream);
                else if (c.hd == 256)
                    q_attn_split(q.data() + size_t(sg.row0) * Wq, kvc(w),
                                 gate.data() + size_t(sg.row0) * A, attn_out.data() + size_t(sg.row0) * A, sg.n,
                                 sg.pos0, c.nq, c.nkv, c.hd, 1.0f / std::sqrt(float(c.hd)), attn_part.data(),
                                 attn_part.size(), stream, spt);
            }
            if (c.hd != 256)  // contiguous-cache fallback: single sequence only (identity page table)
                q_attn(q.data(), kvc(w), gate.data(), attn_out.data(), rows, pos0, c.nq,
                       c.nkv, c.hd, 1.0f / std::sqrt(float(c.hd)), stream);
            if (!w.lo.bf16) {
                q_input_transform(attn_out.data(), rows, A, nullptr, 0, w.lo.su.data(), A, u.data(), A,
                                  stream);
                proj(w.lo, A, z.data());
                q_hadamard_rows(z.data(), rows, H, H, false, stream);
                q_sv_add(z.data(), w.lo.sv.data(), state.data(), rows, H, H, H, stream);
            } else {
                float *zr = rr_buf(z.data(), rows);
                run_linear(w.lo, attn_out.data(), A, rows, zr);
                residual_reduce(zr, rows);
            }
        } else {
            const int Wq = c.conv_dim(), nv = c.lin_nv;
            const int Wz = Wq + V + 2 * nv;
            if (!lin16) {
                auto proj_scatter = [&](const Linear &lin, int n, long col_off) {
                    q_input_transform(state.data(), rows, H, w.ln_in.data(), c.eps, lin.su.data(), H,
                                      u.data(), H, stream);
                    proj(lin, n, z2.data());
                    q_hadamard_rows(z2.data(), rows, lin.lin.rows, lin.lin.rows, false, stream);
                    q_sv_cast_f32(z2.data(), lin.sv.data(), z.data() + col_off, rows, lin.lin.rows,
                                  lin.lin.rows, Wz, stream);
                };
                proj_scatter(w.l_in_qkv, H, 0);
                proj_scatter(w.l_in_z, H, Wq);
            } else if (w.fused) {
                zc_hidden();
                run_linear(w.f_qkvz, h_norm.data(), H, rows, z.data(), Wz);
            } else {
                zc_hidden();
                run_linear(w.l_in_qkv, h_norm.data(), H, rows, z2.data());
                q_scatter_f32(z.data(), Wz, 0, z2.data(), Wq, rows, Wq, stream);
                run_linear(w.l_in_z, h_norm.data(), H, rows, z2.data());
                q_scatter_f32(z.data(), Wz, Wq, z2.data(), V, rows, V, stream);
            }
            // b/a: unquantised bf16 GEMMs on the plain (zc-normed) hidden state
            if (!lin16) {
                q_zc_norm_to(h_norm.data(), state.data(), rows, H, w.ln_in.data(), c.eps, stream);
            }
            if (prefill_big) {  // row-count invariant (serving: packed prompts == alone)
                ba_proj(w, h_norm.data(), rows, z.data() + Wq + V, Wz);
            } else if (rows <= 8) {  // b|a rows are contiguous [2nv][H] -> one GEMV into cols Wq+V..
                q_bf16_gemv(w.w_ba.data(), 2 * nv, H, h_norm.data(), H, rows, z.data() + Wq + V, Wz, stream);
            } else {
                dense.gemm(nv, H, reinterpret_cast<const BFloat16 *>(h_norm.data()), H, rows,
                           z.data() + Wq + V, Wz, reinterpret_cast<const BFloat16 *>(w.w_ba.data()), stream);
                dense.gemm(nv, H, reinterpret_cast<const BFloat16 *>(h_norm.data()), H, rows,
                           z.data() + Wq + V + nv, Wz,
                           reinterpret_cast<const BFloat16 *>(w.w_ba.data()) + size_t(cfg.lin_nv) * H,
                           stream);
            }
            static const bool delta_v1 = std::getenv("QWEN_DELTA_V1") != nullptr;
            if (c.lin_kd == 128 && c.lin_vd == 128 && !std::getenv("QWEN_DELTA_STEP") && !delta_v1)
                for (const Seg &sg : sv)
                    q_delta_chunk2(z.data() + size_t(sg.row0) * Wz, w.conv_w.data(), w.dn_norm.data(), w.a_dt.data(),
                                   w.ring.data() + size_t(sent(sg.slot)) * c.conv_dim() * c.conv_k,
                                   reinterpret_cast<float *>(reinterpret_cast<char *>(w.dstate.data()) +
                                                             size_t(sent(sg.slot)) * c.lin_nv * c.lin_kd * c.lin_vd *
                                                                 (std::getenv("QWEN_DSTATE_BF16") ? 2 : 4)),
                                   o_in.data() + size_t(sg.row0) * V, z2.data(), sg.n, sg.pos0, Wq, V, c.lin_nk, nv,
                                   c.conv_k, c.eps, stream);
            else if (c.lin_kd == 128 && c.lin_vd == 128 && !std::getenv("QWEN_DELTA_STEP"))
                q_delta_chunk(z.data(), w.conv_w.data(), w.dn_norm.data(), w.a_dt.data(), w.ring.data() + ring_off,
                              w.dstate.data() + st_off, o_in.data(), z2.data(), rows, pos0, Wq, V, c.lin_kd, c.lin_vd,
                              c.lin_nk, nv, c.conv_k, c.eps, stream);
            else for (int t = 0; t < rows; ++t)
                q_delta_step(z.data(), w.conv_w.data(), w.dn_norm.data(), w.a_dt.data(), w.ring.data() + ring_off,
                             w.dstate.data() + st_off, o_in.data(), rows, t, pos0, Wq, V, c.lin_kd, c.lin_vd,
                             c.lin_nk, nv, c.conv_k, c.eps, stream);
            if (!w.l_out.bf16) {
                q_input_transform(o_in.data(), rows, V, nullptr, 0, w.l_out.su.data(), V, u.data(), V,
                                  stream);
                proj(w.l_out, V, z.data());
                q_hadamard_rows(z.data(), rows, H, H, false, stream);
                q_sv_add(z.data(), w.l_out.sv.data(), state.data(), rows, H, H, H, stream);
            } else {
                float *zr = rr_buf(z.data(), rows);
                run_linear(w.l_out, o_in.data(), V, rows, zr);
                residual_reduce(zr, rows);
            }
        }
        if (std::getenv("QWEN_RT_DBG")) {
            HIP_CHECK(hipStreamSynchronize(stream));  // download() is a null-stream copy
            std::vector<uint16_t> h = state.download();
            double ss = 0;
            for (int i = 0; i < H; ++i) {
                float v;
                uint16_t b = h[size_t(i)];
                uint32_t u = uint32_t(b) << 16;
                std::memcpy(&v, &u, 4);
                ss += double(v) * v;
            }
            std::fprintf(stderr, "L%d %s post-attn norm %.4f\n", L, w.full ? "full" : "lin", std::sqrt(ss / H));
        }
        if (w.moe) {
            moe_block(w, rows);
        } else if (!w.fused && !w.lgate.bf16) {
            q_input_transform(state.data(), rows, H, w.ln_post.data(), c.eps, w.lgate.su.data(), H,
                              u.data(), H, stream);
            proj(w.lgate, H, z.data());
            q_hadamard_rows(z.data(), rows, F, F, false, stream);
            proj(w.lup, H, z2.data());
            q_hadamard_rows(z2.data(), rows, F, F, false, stream);
            q_gateup(z.data(), z2.data(), w.lgate.sv.data(), w.lup.sv.data(), gu.data(), rows, F, F,
                     stream);
            q_input_transform(gu.data(), rows, F, nullptr, 0, w.ldown.su.data(), F, u.data(), F, stream);
            proj(w.ldown, F, z.data());
            q_hadamard_rows(z.data(), rows, H, H, false, stream);
            q_sv_add(z.data(), w.ldown.sv.data(), state.data(), rows, H, H, H, stream);
        } else if (w.fused) {
            q_zc_norm_to(h_norm.data(), state.data(), rows, H, w.ln_post.data(), c.eps, stream);
            gate_up(w, rows, h_norm.data());
            float *zr = rr_buf(z.data(), rows);
            run_linear(w.ldown, gu.data(), F, rows, zr);
            residual_reduce(zr, rows);
        } else {
            q_zc_norm_to(h_norm.data(), state.data(), rows, H, w.ln_post.data(), c.eps, stream);
            run_linear(w.lgate, h_norm.data(), H, rows, z.data());
            run_linear(w.lup, h_norm.data(), H, rows, z2.data());
            q_gateup(z.data(), z2.data(), ones_f.data(), ones_f.data(), gu.data(), rows, F, F, stream);
            float *zr = rr_buf(z.data(), rows);
            run_linear(w.ldown, gu.data(), F, rows, zr);
            residual_reduce(zr, rows);
        }
        if (std::getenv("QWEN_RT_DBG")) {
            HIP_CHECK(hipStreamSynchronize(stream));  // download() is a null-stream copy
            std::vector<uint16_t> h = state.download();
            double ss = 0;
            for (int i = 0; i < H; ++i) {
                float v;
                uint16_t b = h[size_t(i)];
                uint32_t u = uint32_t(b) << 16;
                std::memcpy(&v, &u, 4);
                ss += double(v) * v;
            }
            std::fprintf(stderr, "L%d mlp norm %.4f\n", L, std::sqrt(ss / H));
        }
        if (const char *dbg = std::getenv("QWEN_DUMP_LAYERS")) {
            static int dump_rows = 0;
            if (!dump_rows) dump_rows = rows;
            if (rows == dump_rows && pos0 == 0) {
                HIP_CHECK(hipStreamSynchronize(stream));  // download() is a null-stream copy
                std::vector<uint16_t> h = state.download();
                std::ofstream f(std::string(dbg) + "/rt_layer" + std::to_string(L) + ".bin",
                                std::ios::binary);
                f.write(reinterpret_cast<const char *>(h.data()),
                        std::streamsize(size_t(rows) * H * 2));
            }
        }
    }
    if (pf_timing) std::fprintf(stderr, "pf rank %d rows %d: enqueue%s end@%.1f ms\n", tp_rank, rows, htl.c_str(), hms());
    if (has_mtp && mtp_prefill) mtp_prefill_rows(tokens_h, rows, sv);
    HIP_CHECK(hipEventRecord(done_ev, stream));
}

// MTP KV of a prefill chunk: row i (position p) = (post-norm h_p, token p+1) -> K/V of the MTP layer
// at p (no attention / MLP needed). The last row of a segment uses the next prompt token when known
// (seg_next / next0); otherwise its K/V is rewritten by the first draft pass. hslot <- h of each
// segment's last row.
void QwenStage::mtp_prefill_rows(const int *tokens_h, int rows, const std::vector<Seg> &sv) {
    const QwenRuntimeConfig &c = cfg;
    const int H = c.hidden, A = c.nq * c.hd, Wq = c.nq * 2 * c.hd, Wk = c.nkv * c.hd, Wf = Wq + 2 * Wk;
    q_zc_norm_to(mh.data(), state.data(), rows, H, final_norm.data(), c.eps, stream);
    std::vector<int> nt(size_t(rows), 0);
    for (size_t si = 0; si < sv.size(); ++si) {
        const Seg &sg = sv[si];
        for (int i = 0; i + 1 < sg.n; ++i) nt[size_t(sg.row0 + i)] = tokens_h[sg.row0 + i + 1];
        const int nx = segs.empty() ? next0 : (si < seg_next.size() ? seg_next[si] : -1);
        nt[size_t(sg.row0 + sg.n - 1)] = nx >= 0 ? nx : 0;
        const int p = sg.pos0 + sg.n - 1;
        HIP_CHECK(hipMemcpyAsync(hslot.data() + (size_t(sg.slot) * HS + size_t(p % HS)) * H, mh.data() + size_t(sg.row0 + sg.n - 1) * H,
                                 size_t(H) * 2, hipMemcpyDeviceToDevice, stream));
    }
    HIP_CHECK(hipMemcpyAsync(mtok_d.data(), nt.data(), size_t(rows) * 4, hipMemcpyHostToDevice, stream));
    mtp_input(rows, mtok_d.data(), mh.data(), mstate.data());
    q_zc_norm_to(h_norm.data(), mstate.data(), rows, H, mtpw.ln_in.data(), c.eps, stream);
    run_linear(mtpw.f_qkv, h_norm.data(), H, rows, z.data());
    q_sv_cast(z.data(), ones_f.data(), q.data(), rows, Wq, Wf, stream);
    q_sv_cast(z.data() + Wq, ones_f.data(), k.data(), rows, Wk, Wf, stream);
    q_sv_cast(z.data() + Wq + Wk, ones_f.data(), v.data(), rows, Wk, Wf, stream);
    for (const Seg &sg : sv)
        q_qk_norm_rope(q.data() + size_t(sg.row0) * Wq, k.data() + size_t(sg.row0) * Wk, v.data() + size_t(sg.row0) * Wk,
                       gate.data() + size_t(sg.row0) * A, kvc(mtpw), sg.n, sg.pos0, c.nq, c.nkv, c.hd, c.rot_dim, c.theta,
                       mtpw.q_norm.data(), mtpw.k_norm.data(), c.eps, stream, ptab_d.data() + size_t(sg.slot) * maxpages);
    HIP_CHECK(hipStreamSynchronize(stream));  // nt (pageable) consumed
}

// Tensor parallel all-reduce of a row-parallel linear's output (2 ranks): copy into the round's
// send buffer, barrier (host: every rank has recorded its send event), pull the peer's buffer over
// P2P, add both partials in rank order. Send buffers alternate so a rank only waits for the peer's
// pull of the round before last.
void QwenStage::residual_reduce(const float *zpart, int rows, bool decode, const int *n32_rows) {
    const int H = cfg.hidden;
    if (tp_size == 1) {
        q_moe_residual_add(state.data(), zpart, rows, H, stream);
        return;
    }
    // device-flag exchange through pinned host slots; prefill partials travel as bf16
    static const bool fp32_only = std::getenv("QWEN_AR_FP32") != nullptr;
    // decode partials bf16 by default (2026-11-26: serve-ppl / greedy / MTP == plain unchanged, B16 -2..-5 % step
    // time); QWEN_AR_DECODE_FP32=1 old fp32 decode exchange
    static const bool dec_bf16 = std::getenv("QWEN_AR_DECODE_FP32") == nullptr;
    const bool bf = !fp32_only && (decode ? dec_bf16 : (rows > 8 || prefill_big));
    const long n = long(rows) * H;
    float *part = const_cast<float *>(zpart);
    static const bool dma_push = std::getenv("QWEN_AR_DMA_PUSH") != nullptr;
    const int hslot = int(ar_hseq % unsigned(AR_SLOTS));
    // pipelined prefill exchange (QWEN_AR_PIECES; default 4 pieces from 1024 rows, else one push + one DMA:
    // measured -3..-4 % pass time at 2048 rows, neutral at 512): pieces of >= 64 rows
    const char *pe = std::getenv("QWEN_AR_PIECES");  // read per exchange (benches switch it between passes)
    const int ar_pieces = pe ? std::atoi(pe) : rows >= 1024 ? 4 : 1;
    const bool dma_pull = !((rows <= 8 && !prefill_big) || std::getenv("QWEN_AR_ZC") || decode);
    const int pieces = dma_pull && bf && !dma_push ? std::max(1, std::min({ar_pieces, 8, rows / 64})) : 1;
    if (pieces > 1) {
        if (!ar_cs) {
            HIP_CHECK(hipStreamCreateWithFlags(&ar_cs, hipStreamNonBlocking));
            HIP_CHECK(hipEventCreateWithFlags(&ar_ev_go, hipEventDisableTiming));
            HIP_CHECK(hipEventCreateWithFlags(&ar_ev_done, hipEventDisableTiming));
        }
        HIP_CHECK(hipEventRecord(ar_ev_go, stream));  // round start: seq current, zrecv free
        const long pr = (rows + pieces - 1) / pieces;
        for (int p = 0; p < pieces; ++p) {
            const long r0 = std::min<long>(rows, p * pr), r1 = std::min<long>(rows, (p + 1) * pr);
            if (r1 <= r0) break;
            q_ar_push_piece(part, r0 * H, (r1 - r0) * H, ar_host, ar_slot_bytes, ar_flags, ar_ctr.data(), ar_ctr.data() + 1,
                            AR_SLOTS, p, stream);
        }
    } else if (dma_push && bf && !decode) {
        q_ar_round_bf16(part, zsend[1].data(), n, stream);
        HIP_CHECK(hipMemcpyAsync(ar_host + long(hslot) * ar_slot_bytes, zsend[1].data(), size_t(n) * 2,
                                 hipMemcpyDeviceToHost, stream));
        q_ar_flag(ar_flags, ar_ctr.data(), AR_SLOTS, stream);
    } else {
        if (bf) n32_rows = nullptr;
        q_ar_push(part, n, ar_host, ar_slot_bytes, bf, ar_flags, ar_ctr.data(), ar_ctr.data() + 1, AR_SLOTS, stream,
                  n32_rows, H);
    }
    static const bool zero_copy = std::getenv("QWEN_AR_ZC") != nullptr;
    if ((rows <= 8 && !prefill_big) || zero_copy || decode) {
        q_ar_pull_add(state.data(), part, tp_peer->ar_host, ar_slot_bytes, bf, n, tp_rank, tp_peer->ar_flags,
                      ar_ctr.data(), ar_ctr.data() + 2, AR_SLOTS, stream, n32_rows, H);
    } else if (pieces > 1) {
        // pipelined: the peer's pieces are DMA'd on a copy stream while this rank still pushes its later
        // pieces (push = outbound, pull = inbound PCIe: both directions busy); same bf16 values and sum
        HIP_CHECK(hipStreamWaitEvent(ar_cs, ar_ev_go, 0));
        const long pr = (rows + pieces - 1) / pieces, rb = long(H) * 2;
        for (int p = 0; p < pieces; ++p) {
            const long r0 = std::min<long>(rows, p * pr), r1 = std::min<long>(rows, (p + 1) * pr);
            if (r1 <= r0) break;
            q_ar_wait(tp_peer->ar_flags + 4 + p, ar_ctr.data(), AR_SLOTS, ar_cs);
            HIP_CHECK(hipMemcpyAsync(reinterpret_cast<char *>(zrecv.data()) + r0 * rb,
                                     tp_peer->ar_host + long(hslot) * ar_slot_bytes + r0 * rb, size_t((r1 - r0) * rb),
                                     hipMemcpyHostToDevice, ar_cs));
        }
        HIP_CHECK(hipEventRecord(ar_ev_done, ar_cs));
        HIP_CHECK(hipStreamWaitEvent(stream, ar_ev_done, 0));
        q_ar_add_local(state.data(), part, zrecv.data(), bf, n, tp_rank, ar_ctr.data(), ar_ctr.data() + 2, stream);
    } else {  // prefill: DMA the peer slot (copy engines cope with the cross-socket latency far better)
        q_ar_wait(tp_peer->ar_flags, ar_ctr.data(), AR_SLOTS, stream);
        HIP_CHECK(hipMemcpyAsync(zrecv.data(), tp_peer->ar_host + long(hslot) * ar_slot_bytes, size_t(n) * (bf ? 2 : 4),
                                 hipMemcpyHostToDevice, stream));
        q_ar_add_local(state.data(), part, zrecv.data(), bf, n, tp_rank, ar_ctr.data(), ar_ctr.data() + 2, stream);
    }
    ++ar_hseq;

}

void QwenStage::reset() {
    reset_slot(0);
    HIP_CHECK(hipStreamSynchronize(stream));
}

// ------------------------------------------------------------------ batched decode (serving)
void QwenStage::alloc_batch(int bm) {
    bmax = bm;
    const int H = cfg.hidden;
    if (chunk < bm) {  // per-row scratch must cover a full decode bucket
        state.resize(size_t(bm) * H);
        h_norm.resize(size_t(bm) * H);
    }
    if (size_t(bm) * H > zsend[0].size()) zsend[0].resize(size_t(bm) * H);
    meta_d.resize(size_t(NMETA) * bm);
    meta2_d.resize(size_t(NMETA) * bm);
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&meta_h), size_t(NMETA) * bm * 4, hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&meta2_h), size_t(NMETA) * bm * 4, hipHostMallocDefault));
    std::memset(meta_h, 0, size_t(NMETA) * bm * 4);
    std::memset(meta2_h, 0, size_t(NMETA) * bm * 4);
    dconv.resize(size_t(bm) * cfg.conv_dim());  // multi-row DeltaNet conv outputs (verify, mixed passes)
    bq.resize(size_t(bm) * cfg.nq * cfg.hd);
    bG.resize(size_t(bm) * cfg.nq * cfg.hd);
    battn.resize(size_t(bm) * cfg.nq * cfg.hd);
    battn_scr.resize(q_attn_b_scratch(bm, cfg.nq, cfg.max_context));
    if (logits_d.size() < size_t(bm) * cfg.vocab) logits_d.resize(size_t(bm) * cfg.vocab);
    cand_v.resize(size_t(bm) * TOPK);
    cand_i.resize(size_t(bm) * TOPK);
    topk_sv.resize(size_t(q_topk_scratch(TOPK)));
    topk_si.resize(size_t(q_topk_scratch(TOPK)));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&cand_vh), size_t(bm) * TOPK * 4, hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&cand_ih), size_t(bm) * TOPK * 4, hipHostMallocDefault));
}

void QwenStage::topk_rows(int nrows, int n, int vo) {
    q_topk(logits_d.data(), nrows, n > 0 ? n : cfg.vocab, TOPK, vo >= 0 ? vo : voff, cand_v.data(), cand_i.data(), TOPK, topk_sv.data(),
           topk_si.data(), stream);
    HIP_CHECK(hipMemcpyAsync(cand_vh, cand_v.data(), size_t(nrows) * TOPK * 4, hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipMemcpyAsync(cand_ih, cand_i.data(), size_t(nrows) * TOPK * 4, hipMemcpyDeviceToHost, stream));
}

// One decode layer on rows [0, B) of meta (row stride bmax). T > 1: the rows are groups of T
// consecutive positions of one sequence (speculative verify; DeltaNet through q_delta_bt).
void QwenStage::decode_layer(LayerW &w, int B, const int *meta, int T, bool grp) {
    const QwenRuntimeConfig &c = cfg;
    const int H = c.hidden, A = c.nq * c.hd, V = c.value_dim(), F = c.inter;
    float *zr = zsend[0].data();
    if (!w.fused) throw std::runtime_error("batched decode needs fp8 (fused) linears");
    q_norm_quant(state.data(), B, H, w.ln_in.data(), c.eps, h_norm.data(), xq8.data(), xqs.data(), stream);
    if (w.full) {
        const int Wf = c.nq * 2 * c.hd + 2 * c.nkv * c.hd;
        run_linear_q(w.f_qkv, B, z.data());
        q_rope_b(z.data(), Wf, bq.data(), bG.data(), kvc(w), meta, bmax, B, ptab_d.data(), maxpages, c.nq, c.nkv, c.hd,
                 c.rot_dim, c.theta, w.q_norm.data(), w.k_norm.data(), c.eps, stream);
        q_attn_bt(bq.data(), kvc(w), bG.data(), battn.data(), meta, bmax, B, T, ptab_d.data(), maxpages, c.nq, c.nkv,
                  c.max_context, 1.0f / std::sqrt(float(c.hd)), battn_scr.data(), stream, grp ? meta + 9 * bmax : nullptr,
                  grp ? meta + 10 * bmax : nullptr, B);
        run_linear(w.lo, battn.data(), A, B, zr);
    } else {
        const int Wq = c.conv_dim(), nv = c.lin_nv, Wz = Wq + V + 2 * nv;
        run_linear_q(w.f_qkvz, B, z.data(), Wz);
        q_bf16_gemv_any(w.w_ba.data(), 2 * nv, H, h_norm.data(), H, B, z.data() + Wq + V, Wz, stream);
        if (grp)
            q_delta_bt(z.data(), w.conv_w.data(), w.dn_norm.data(), w.a_dt.data(), w.ring.data(), w.dstate.data(),
                       o_in.data(), dconv.data(), meta, bmax, B, 1, Wq, V, c.lin_nk, nv, c.conv_k, c.eps, stream,
                       meta + 8 * bmax);
        else if (T == 1)
            q_delta_b(z.data(), w.conv_w.data(), w.dn_norm.data(), w.a_dt.data(), w.ring.data(), w.dstate.data(),
                      o_in.data(), meta, bmax, B, Wq, V, c.lin_nk, nv, c.conv_k, c.eps, stream);
        else
            q_delta_bt(z.data(), w.conv_w.data(), w.dn_norm.data(), w.a_dt.data(), w.ring.data(), w.dstate.data(),
                       o_in.data(), dconv.data(), meta, bmax, B / T, T, Wq, V, c.lin_nk, nv, c.conv_k, c.eps, stream);
        run_linear(w.l_out, o_in.data(), V, B, zr);
    }
    // mixed pass: decode rows fp32 (bits as in a plain pass), fed prompt rows bf16 (QWEN_AR_MIXED_FP32: all fp32)
    static const bool mixed_fp32 = std::getenv("QWEN_AR_MIXED_FP32") != nullptr;
    const int *n32 = grp && !mixed_fp32 ? meta + 11 * bmax : nullptr;
    residual_reduce(zr, B, true, n32);
    q_norm_quant(state.data(), B, H, w.ln_post.data(), c.eps, h_norm.data(), xq8.data(), xqs.data(), stream);
    run_linear_q(w.f_gu, B, z.data());
    q_gateup(z.data(), z.data() + F, ones_f.data(), ones_f.data(), gu.data(), B, F, 2 * F, stream);
    run_linear(w.ldown, gu.data(), F, B, zr);
    residual_reduce(zr, B, true, n32);
}

// MTP input: out[r] = bf16(fc([enorm(embed(tok[r])) | hnorm(h[r])])) for rows r < rows (h: bf16 [rows][H])
void QwenStage::mtp_input(int rows, const int *tok_d, const uint16_t *h, uint16_t *out) {
    const int H = cfg.hidden;
    q_embed_gather(embed.data(), tok_d, eX.data(), rows, H, stream);
    q_zc_norm_to(h_norm.data(), eX.data(), rows, H, mtp_enorm.data(), cfg.eps, stream);
    HIP_CHECK(hipMemcpy2DAsync(mx.data(), size_t(2 * H) * 2, h_norm.data(), size_t(H) * 2, size_t(H) * 2, size_t(rows),
                               hipMemcpyDeviceToDevice, stream));
    q_zc_norm_to(h_norm.data(), h, rows, H, mtp_hnorm.data(), cfg.eps, stream);
    HIP_CHECK(hipMemcpy2DAsync(mx.data() + H, size_t(2 * H) * 2, h_norm.data(), size_t(H) * 2, size_t(H) * 2,
                               size_t(rows), hipMemcpyDeviceToDevice, stream));
    run_linear(mtp_fc, mx.data(), 2 * H, rows, z.data());
    q_sv_cast(z.data(), ones_f.data(), out, rows, H, H, stream);
}

// One decode pass on rows [0, B) (B <= bmax): fp8 W8A8 decode GEMMs, paged attention, per-slot
// DeltaNet, fp32 zero-copy all-reduce, fp8 lm_head + top-k candidates -> pinned host.
void QwenStage::decode_enqueue(int B, int pass, int T) {
    if (cfg.q4) {
        decode_enqueue_q4(B, pass, T);
        return;
    }
    struct NoBig {  // decode GEMMs: the split-K decode kernel (prefill_big is for prefill passes)
        bool &f, old;
        explicit NoBig(bool &x) : f(x), old(x) { f = false; }
        ~NoBig() { f = old; }
    } nobig(prefill_big);
    const QwenRuntimeConfig &c = cfg;
    const int H = c.hidden;
    const bool mtp_pass = pass == MTP || pass == MTPC;
    if (!mtp_pass)
        HIP_CHECK(hipMemcpyAsync(meta_d.data(), meta_h, size_t(NMETA) * bmax * 4, hipMemcpyHostToDevice, stream));
    if (has_mtp && pass != VERIFY)
        HIP_CHECK(hipMemcpyAsync(meta2_d.data(), meta2_h, size_t(NMETA) * bmax * 4, hipMemcpyHostToDevice, stream));
    if (mtp_pass) {  // draft rows: (h_p, token p+1) at position p -> candidates for token p+2
        // MTP: h_p from hslot (main model); MTPC: the MTP layer's own output of the previous draft row
        q_moe_gather(pass == MTP ? hslot.data() : mchain.data(), H, meta2_d.data() + 5 * bmax, mh.data(), B, stream);
        mtp_input(B, meta2_d.data(), mh.data(), state.data());
        decode_layer(mtpw, B, meta2_d.data(), 1);
        q_zc_norm(state.data(), B, H, mtp_norm.data(), c.eps, stream);
        q_rows_scatter(state.data(), H, meta2_d.data() + 6 * bmax, mchain.data(), B, stream);  // chain input
    } else {
        if (has_mtp && (pass == PLAIN || pass == MIXED)) {  // MTP KV of position pos-1 (h_{pos-1}, this row's token): K/V only
            const int Wf = c.nq * 2 * c.hd + 2 * c.nkv * c.hd;
            q_moe_gather(hslot.data(), H, meta2_d.data() + 5 * bmax, mh.data(), B, stream);
            mtp_input(B, meta2_d.data(), mh.data(), mstate.data());
            q_norm_quant(mstate.data(), B, H, mtpw.ln_in.data(), c.eps, h_norm.data(), xq8.data(), xqs.data(), stream);
            run_linear_q(mtpw.f_qkv, B, z.data());
            q_rope_b(z.data(), Wf, bq.data(), bG.data(), kvc(mtpw), meta2_d.data(), bmax, B, ptab_d.data(), maxpages, c.nq,
                     c.nkv, c.hd, c.rot_dim, c.theta, mtpw.q_norm.data(), mtpw.k_norm.data(), c.eps, stream);
        }
        q_embed_gather(embed.data(), meta_d.data(), state.data(), B, H, stream);
        for (int L = l_begin; L < l_end; ++L)
            decode_layer(layers[size_t(L)], B, meta_d.data(), pass == VERIFY ? T : 1, pass == MIXED);
        q_zc_norm(state.data(), B, H, final_norm.data(), c.eps, stream);
        if (has_mtp) q_rows_scatter(state.data(), H, meta_d.data() + 6 * bmax, hslot.data(), B, stream);
        if (has_mtp && pass == MIXED) {  // MTP K/V of prompt rows p (h_p of this pass, prompt token p+1): K/V only
            const int Wf = c.nq * 2 * c.hd + 2 * c.nkv * c.hd;
            const int *m3 = meta2_d.data() + 8 * bmax;
            mtp_input(B, m3, state.data(), mstate.data());
            q_norm_quant(mstate.data(), B, H, mtpw.ln_in.data(), c.eps, h_norm.data(), xq8.data(), xqs.data(), stream);
            run_linear_q(mtpw.f_qkv, B, z.data());
            q_rope_b(z.data(), Wf, bq.data(), bG.data(), kvc(mtpw), m3, bmax, B, ptab_d.data(), maxpages, c.nq, c.nkv, c.hd,
                     c.rot_dim, c.theta, mtpw.q_norm.data(), mtpw.k_norm.data(), c.eps, stream);
        }
    }
    if (lm8.fp8)
        run_linear(lm8, state.data(), H, B, logits_d.data());
    else
        q_bf16_gemv_any(lm_head_w.size() ? lm_head_w.data() : embed.data(), c.vocab, H, state.data(), H, B,
                        logits_d.data(), c.vocab, stream);
    topk_rows(B);
}

void QwenStage::decode_launch(int B, int pass, int T) {
    if (cfg.q4) q4_decode_prepare(B, pass, T);
    static const bool no_graph = std::getenv("QWEN_NO_GRAPH") != nullptr;
    if (no_graph) {
        decode_enqueue(B, pass, T);
        return;
    }
    const int key = (pass * 8 + T) * 1024 + B;
    auto it = graphs.find(key);
    if (it == graphs.end()) {
        const unsigned h0 = ar_hseq;
        hipGraph_t g;
        HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        decode_enqueue(B, pass, T);
        HIP_CHECK(hipStreamEndCapture(stream, &g));
        Graph gr;
        HIP_CHECK(hipGraphInstantiate(&gr.exec, g, nullptr, nullptr, 0));
        HIP_CHECK(hipGraphDestroy(g));
        gr.exchanges = ar_hseq - h0;
        ar_hseq = h0;  // capture did not execute the exchanges
        it = graphs.emplace(key, gr).first;
    }
    HIP_CHECK(hipGraphLaunch(it->second.exec, stream));
    ar_hseq += it->second.exchanges;
}

// ------------------------------------------------------------------ pipeline (layer split over GPUs)
struct QwenModel::Impl {
    QwenRuntimeConfig cfg;
    int chunk = 256;
    std::vector<std::unique_ptr<QwenStage>> st;
    std::vector<float> logits_h, logits_all;  // logits_all: [<=16][vocab] of the last lm_head_rows
    int pos = 0;  // legacy single-sequence API: position of slot 0
    bool tp = false;
    std::unique_ptr<std::barrier<>> bar;
    QwenStage &tail() { return *st.back(); }
    // ---- serving pools (host side; identical on every stage)
    int n_slots = 1, maxpages = 0, max_seqs = 0;
    std::vector<int> seq_len;                 // per slot
    std::vector<std::vector<int>> seq_pages;  // per slot
    std::vector<int> free_pages;
    std::vector<int> ptab_h;                  // [n_slots][maxpages]
    int dummy_page = 0;
    // ---- DeltaNet state entries: slot -> entry (phys); spare entries hold verify snapshots
    std::vector<int> phys, sfree;
    // ---- prefix cache: GPU snapshot entries, reclaim hook (pool short), host transfers
    int n_snap = 0;
    std::function<void(long)> reclaim;
    struct Xfer {
        std::vector<hipEvent_t> start, done;  // per stage
    };
    std::map<uint64_t, Xfer> xfers;
    std::vector<Xfer> xpool;
    uint64_t xnext = 1;
    Xfer xget() {
        if (!xpool.empty()) {
            Xfer x = xpool.back();
            xpool.pop_back();
            return x;
        }
        Xfer x;
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            hipEvent_t a, b;
            HIP_CHECK(hipEventCreate(&a));
            HIP_CHECK(hipEventCreate(&b));
            x.start.push_back(a);
            x.done.push_back(b);
        }
        return x;
    }
    template <class F> uint64_t xissue(F f) {
        Xfer x = xget();
        for (size_t i = 0; i < st.size(); ++i) {
            HIP_CHECK(hipSetDevice(st[i]->device));
            f(*st[i], x.start[i], x.done[i]);
        }
        xfers.emplace(xnext, x);
        return xnext++;
    }
    bool xpoll(uint64_t id, float *ms) {
        auto it = xfers.find(id);
        if (it == xfers.end()) throw std::runtime_error("xfer_poll: unknown transfer");
        float mx = 0;
        for (size_t i = 0; i < st.size(); ++i) {
            HIP_CHECK(hipSetDevice(st[i]->device));
            hipError_t e = hipEventQuery(it->second.done[i]);
            if (e == hipErrorNotReady) return false;
            HIP_CHECK(e);
            float t = 0;
            HIP_CHECK(hipEventElapsedTime(&t, it->second.start[i], it->second.done[i]));
            mx = std::max(mx, t);
        }
        if (ms) *ms = mx;
        xpool.push_back(it->second);
        xfers.erase(it);
        return true;
    }
    void host_reserve(size_t pages, size_t snaps) {
        static const bool numa = [] {
            const char *v = std::getenv("BEHEMOTH_KV_NUMA");
            return !v || std::atoi(v) != 0;
        }();
        std::vector<std::exception_ptr> err(st.size());
        auto alloc = [&](size_t r) {
            try {
                QwenStage &s = *st[r];
                HIP_CHECK(hipSetDevice(s.device));
                int node = -1;
                if (numa) {
                    char bus[64]{};
                    if (hipDeviceGetPCIBusId(bus, sizeof(bus), s.device) == hipSuccess) {
                        std::string id(bus);
                        for (auto &ch : id) ch = char(std::tolower(static_cast<unsigned char>(ch)));
                        std::ifstream f("/sys/bus/pci/devices/" + id + "/numa_node");
                        f >> node;
                    }
                }
                unsigned long mask = node >= 0 && node < 64 ? 1UL << node : 0;
                const bool bound = mask && syscall(SYS_set_mempolicy, 2 /* MPOL_BIND */, &mask, 65UL) == 0;
                const unsigned fl = hipHostMallocPortable | (bound ? hipHostMallocNumaUser : 0);
                for (size_t b = 0; b * QwenStage::HBLK < pages; ++b) {
                    void *p = nullptr;
                    HIP_CHECK(hipHostMalloc(&p, size_t(QwenStage::HBLK) * s.page_bytes(), fl));
                    s.hblocks.push_back(static_cast<char *>(p));
                }
                for (size_t i = 0; i < snaps; ++i) {
                    void *p = nullptr;
                    HIP_CHECK(hipHostMalloc(&p, s.snap_bytes(), fl));
                    s.hsnaps.push_back(static_cast<char *>(p));
                }
                if (bound) (void)syscall(SYS_set_mempolicy, 0 /* MPOL_DEFAULT */, nullptr, 0UL);
            } catch (...) {
                err[r] = std::current_exception();
            }
        };
        std::vector<std::thread> th;
        for (size_t r = 1; r < st.size(); ++r) th.emplace_back(alloc, r);
        alloc(0);
        for (auto &t : th) t.join();
        for (auto &e : err)
            if (e) std::rethrow_exception(e);
    }
    void set_slot_pages(int slot) {  // whole page-table row -> every stage
        const auto &pg = seq_pages[size_t(slot)];
        for (size_t i = 0; i < pg.size(); ++i) ptab_h[size_t(slot) * maxpages + i] = pg[i];
        if (pg.empty()) return;
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            HIP_CHECK(hipMemcpy(s->ptab_d.data() + size_t(slot) * maxpages, ptab_h.data() + size_t(slot) * maxpages,
                                pg.size() * 4, hipMemcpyHostToDevice));
        }
    }
    // ---- MTP speculative decoding (host bookkeeping, see decode_verify / spec_accept / mtp_draft)
    bool mtp = false;
    int mtp_seqs = 0;                          // max sequences per verify pass (snapshot entries)
    std::vector<int> mtp_len;                  // MTP KV written for positions [0, mtp_len)
    std::vector<std::array<int, QwenStage::HS>> tok_at;  // input token of position p at [p % HS] (last verify rows)
    std::vector<int> chain_d;                  // draft depth reached since the last mtp_draft (chained drafts)
    int n_spare = 0;                           // spare DeltaNet state entries (verify snapshots)
    struct Pend {
        int slot, L, k;
        std::array<int, 3> snap;  // snapshot entries after rows 0..k-1
    };
    std::vector<Pend> pend;                    // verified, not yet accepted
    static constexpr int NM = QwenStage::NMETA;
    // writes the meta rows of row i (pinned host meta of stage 0, copied to the other stages by sync_meta)
    static void put_meta(int *m, int bm, int i, int tok, int slot, int pos, int sidx, int snap, int hsrc, int hdst) {
        m[i] = tok;
        m[bm + i] = slot;
        m[2 * bm + i] = pos;
        m[3 * bm + i] = sidx;
        m[4 * bm + i] = snap;
        m[5 * bm + i] = hsrc;
        m[6 * bm + i] = hdst;
    }
    void sync_meta() {
        const size_t n = size_t(NM) * st[0]->bmax * 4;
        for (size_t i = 1; i < st.size(); ++i) {
            std::memcpy(st[i]->meta_h, st[0]->meta_h, n);
            std::memcpy(st[i]->meta2_h, st[0]->meta2_h, n);
        }
    }
    int bucket(int n) const {
        static const int buckets[] = {1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64};
        const int bm = st[0]->bmax;
        for (int b : buckets)
            if (b >= n) return std::min(b, bm);
        return bm;
    }
    void launch_all(int B, int pass, int T = 1) {
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            s->decode_launch(B, pass, T);
        }
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            HIP_CHECK(hipStreamSynchronize(s->stream));
        }
    }
    void run_chunk(const int *tokens, int rows, int slot = 0, int pos0 = -1) {
        if (pos0 < 0) pos0 = pos;
        if (!tp) {
            for (auto &s : st) {
                HIP_CHECK(hipSetDevice(s->device));
                s->forward_chunk(tokens, rows, slot, pos0);
            }
        } else {  // one host thread per rank (ranks meet at the all-reduce barriers)
            std::vector<std::thread> th;
            std::exception_ptr err;
            std::mutex mu;
            for (size_t i = 1; i < st.size(); ++i)
                th.emplace_back([&, i]() {
                    try {
                        HIP_CHECK(hipSetDevice(st[i]->device));
                        st[i]->forward_chunk(tokens, rows, slot, pos0);
                    } catch (...) {
                        std::lock_guard<std::mutex> g(mu);
                        err = std::current_exception();
                    }
                });
            try {
                HIP_CHECK(hipSetDevice(st[0]->device));
                st[0]->forward_chunk(tokens, rows, slot, pos0);
            } catch (...) {
                std::lock_guard<std::mutex> g(mu);
                err = std::current_exception();
            }
            for (auto &t : th) t.join();
            if (err) std::rethrow_exception(err);
        }
        if (slot == 0 && max_seqs == 0) pos += rows;
    }
    // page table entry -> every stage's device table
    void set_page(int slot, int idx, int page) {
        ptab_h[size_t(slot) * maxpages + idx] = page;
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            HIP_CHECK(hipMemcpy(s->ptab_d.data() + size_t(slot) * maxpages + idx, &page, 4, hipMemcpyHostToDevice));
        }
    }
    bool ensure_pages(int slot, int len) {  // pages for positions [0, len)
        const int need = (len + QwenStage::PAGE - 1) / QwenStage::PAGE;
        if (need > maxpages) return false;
        auto &pg = seq_pages[size_t(slot)];
        if (need - int(pg.size()) > int(free_pages.size()) && reclaim) reclaim(long(need - int(pg.size())) - long(free_pages.size()));
        if (need - int(pg.size()) > int(free_pages.size())) return false;
        while (int(pg.size()) < need) {
            const int p = free_pages.back();
            free_pages.pop_back();
            set_page(slot, int(pg.size()), p);
            pg.push_back(p);
        }
        return true;
    }
    void setup_pools(int seqs, long kv_tokens, double reserve_gb) {
        max_seqs = seqs;
        for (auto &s : st) s->read_kv_mode();
        const int mp = (cfg.max_context + QwenStage::PAGE - 1) / QwenStage::PAGE;
        int pages = mp;
        n_slots = 1;
        if (seqs > 0) {
            n_slots = seqs + 1;  // + dummy slot for bucket padding rows
            for (auto &s : st) {
                HIP_CHECK(hipSetDevice(s->device));
                s->alloc_batch(s->has_mtp ? 64 : std::min(64, seqs));  // verify: 2 rows per sequence
                s->prefill_big = true;
                s->mtp_prefill = s->has_mtp;
            }
            size_t minfree = SIZE_MAX;
            for (auto &s : st) {
                HIP_CHECK(hipSetDevice(s->device));
                size_t fr = 0, tot = 0;
                HIP_CHECK(hipMemGetInfo(&fr, &tot));
                minfree = std::min(minfree, fr);
            }
            if (std::getenv("QWEN_MEMDBG")) std::fprintf(stderr, "KV sizing: min free GPU memory %.2f GB, reserve %.2f GB, page %zu B\n", double(minfree) / 1e9, reserve_gb, st[0]->page_bytes());
            const size_t reserve = size_t(reserve_gb * 1e9);
            const size_t sb = st[0]->slot_bytes(), pb = st[0]->page_bytes();
            size_t need_slots = sb * size_t(n_slots + (mtp ? mtp_seqs : 0) + n_snap);
            if (n_snap > 0) need_slots += size_t(2 * QwenStage::XSTG) * pb + size_t(n_snap) * cfg.hidden * 2;
            if (minfree < reserve + need_slots + pb * 64)
                throw std::runtime_error("not enough GPU memory for " + std::to_string(seqs) + " sequence slots");
            long avail_pages = long((minfree - reserve - need_slots) / pb);
            if (kv_tokens > 0) avail_pages = std::min(avail_pages, long((kv_tokens + QwenStage::PAGE - 1) / QwenStage::PAGE) + 1);
            pages = int(std::min<long>(avail_pages, long(mp) * seqs + 1));
        }
        if (seqs == 0) n_snap = 0;
        const int spare = seqs > 0 && mtp ? mtp_seqs : 0;
        const int entries = n_slots + spare + n_snap;
        phys.resize(size_t(n_slots));
        for (int i = 0; i < n_slots; ++i) phys[size_t(i)] = i;
        sfree.clear();
        for (int e = n_slots + spare - 1; e >= n_slots; --e) sfree.push_back(e);
        mtp_len.assign(size_t(n_slots), 0);
        tok_at.assign(size_t(n_slots), {});
        chain_d.assign(size_t(n_slots), 0);
        n_spare = spare;
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            s->phys = &phys;
            s->n_snap = n_snap;
            s->snap_e0 = n_slots + spare;
            s->alloc_pools(n_slots, entries, pages, mp);
            if (n_snap > 0) {
                if (s->kv_k8 != s->kv_v8) throw std::runtime_error("prefix cache: KV mode must be bf16 or fp8");
                s->xfer_init();
            }
        }
        maxpages = mp;
        ptab_h.assign(size_t(n_slots) * mp, 0);
        seq_len.assign(size_t(n_slots), 0);
        seq_pages.assign(size_t(n_slots), {});
        free_pages.clear();
        if (seqs == 0) {  // legacy: slot 0 owns every page in order
            for (int i = 0; i < mp; ++i) {
                ptab_h[size_t(i)] = i;
                seq_pages[0].push_back(i);
            }
            for (auto &s : st) {
                HIP_CHECK(hipSetDevice(s->device));
                HIP_CHECK(hipMemcpy(s->ptab_d.data(), ptab_h.data(), size_t(mp) * 4, hipMemcpyHostToDevice));
            }
        } else {
            dummy_page = pages - 1;  // padding rows write their K/V here
            for (int p = pages - 2; p >= 0; --p) free_pages.push_back(p);
            set_page(n_slots - 1, 0, dummy_page);
        }
    }
    // ---- serving API
    void seq_start(int slot) {
        seq_free(slot);
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            s->reset_slot(slot);
        }
    }
    void mm_set(int slot, std::shared_ptr<const std::vector<uint16_t>> emb, const std::vector<QwenModel::MmSpan> &spans,
                const std::vector<int> &pos3, int delta) {
        std::vector<std::array<int, 3>> sp;
        for (const auto &x : spans) sp.push_back({x.start, x.n, x.off});
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            s->mm_set(slot, emb, sp, pos3.data(), int(pos3.size() / 3), delta);
        }
    }
    void seq_free(int slot) {
        for (int p : seq_pages[size_t(slot)]) free_pages.push_back(p);
        seq_pages[size_t(slot)].clear();
        seq_len[size_t(slot)] = 0;
        mtp_len[size_t(slot)] = 0;
    }
    void seq_fork(int src, int dst) {
        seq_start(dst);
        const int len = seq_len[size_t(src)];
        if (!ensure_pages(dst, len)) throw std::runtime_error("seq_fork: out of KV pages");
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            s->copy_slot(src, dst, seq_pages[size_t(src)], seq_pages[size_t(dst)]);
        }
        seq_len[size_t(dst)] = len;
        mtp_len[size_t(dst)] = mtp_len[size_t(src)];
        tok_at[size_t(dst)] = tok_at[size_t(src)];
    }
    // merged top-K candidates of `rows` rows (sorted by logit desc, id asc)
    void merge_cands(int rows, QwenCand *out) {
        const int K = QwenStage::TOPK;
        std::vector<QwenCand> tmp;
        for (int r = 0; r < rows; ++r) {
            tmp.clear();
            for (auto &s : st)
                for (int k = 0; k < K; ++k) tmp.push_back({s->cand_vh[size_t(r) * K + k], s->cand_ih[size_t(r) * K + k]});
            std::partial_sort(tmp.begin(), tmp.begin() + K, tmp.end(), [](const QwenCand &a, const QwenCand &b) {
                return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
            });
            std::copy(tmp.begin(), tmp.begin() + K, out + size_t(r) * K);
        }
    }
    bool seq_prefill(int slot, const int *tokens, size_t n, QwenCand *cand) {
        const int p0 = seq_len[size_t(slot)];
        if (!ensure_pages(slot, p0 + int(n))) return false;
        for (size_t i = 0; i < n; i += size_t(chunk)) {
            const int rows = int(std::min<size_t>(size_t(chunk), n - i));
            for (auto &s : st) s->next0 = i + size_t(rows) < n ? tokens[i + size_t(rows)] : -1;
            run_chunk(tokens + i, rows, slot, p0 + int(i));
            if (cand && i + size_t(rows) == n) {  // candidates of the last token
                for (auto &s : st) {
                    HIP_CHECK(hipSetDevice(s->device));
                    s->lm_head_enqueue(rows - 1, 1);
                    s->topk_rows(1);
                }
                for (auto &s : st) {
                    HIP_CHECK(hipSetDevice(s->device));
                    HIP_CHECK(hipStreamSynchronize(s->stream));
                }
            }
        }
        seq_len[size_t(slot)] = p0 + int(n);
        mtp_len[size_t(slot)] = p0 + int(n) - 1;  // the last row's MTP K/V waits for the sampled token
        if (cand) merge_cands(1, cand);
        return true;
    }
    // teacher-forced scoring prefill: like seq_prefill, then the lm_head of EVERY row (<= 16 rows per call):
    // cb(row0, nrows, logits[nrows][vocab]) with the row's logits (the distribution of the next token)
    bool seq_score(int slot, const int *tokens, size_t n,
                   const std::function<void(size_t, int, const float *)> &cb) {
        const int p0 = seq_len[size_t(slot)];
        if (!ensure_pages(slot, p0 + int(n))) return false;
        for (size_t i = 0; i < n; i += size_t(chunk)) {
            const int rows = int(std::min<size_t>(size_t(chunk), n - i));
            for (auto &s : st) s->next0 = i + size_t(rows) < n ? tokens[i + size_t(rows)] : -1;
            run_chunk(tokens + i, rows, slot, p0 + int(i));
            for (int r0 = 0; r0 < rows; r0 += 16) {
                const int nr = std::min(16, rows - r0);
                lm_head_rows(r0, nr);
                cb(i + size_t(r0), nr, logits_all.data());
            }
        }
        seq_len[size_t(slot)] = p0 + int(n);
        mtp_len[size_t(slot)] = p0 + int(n) - 1;
        return true;
    }
    void hess_begin(int l0, int l1) {
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            s->hess_begin(l0, l1);
        }
    }
    void hess_dump(const std::string &dir) {
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            s->hess_dump(dir);
        }
    }
    bool fp4_set(int layer, int kind, bool on) {
        bool any = false;
        for (auto &s : st) any = s->set_fp4(layer, kind, on) || any;
        return any;
    }
    // several sequences' prompt pieces in one forward pass (rows <= chunk); cand: [parts][K] for the
    // parts with want (packed in order); false: out of KV pages (nothing run)
    bool prefill_multi(const std::vector<QwenModel::PrefillPart> &parts, QwenCand *cand) {
        static const bool pf_timing = std::getenv("QWEN_PF_TIMING") != nullptr;
        const auto ht0 = std::chrono::steady_clock::now();
        auto hms = [&]() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count(); };
        std::vector<int> toks;
        std::vector<QwenStage::Seg> sg;
        std::vector<int> want_rows;
        for (auto &p : parts) {
            const int len = seq_len[size_t(p.slot)];
            if (!ensure_pages(p.slot, len + int(p.n))) return false;
            sg.push_back({p.slot, len, int(toks.size()), int(p.n)});
            toks.insert(toks.end(), p.tokens, p.tokens + p.n);
            if (p.want) want_rows.push_back(int(toks.size()) - 1);
        }
        if (int(toks.size()) > chunk) throw std::runtime_error("prefill_multi: more rows than the chunk");
        const double h_pages = hms();
        std::vector<int> nx;
        for (auto &p : parts) nx.push_back(p.want ? -1 : p.next);
        for (auto &s : st) {
            s->segs = sg;
            s->seg_next = nx;
        }
        try {
            run_chunk(toks.data(), int(toks.size()), sg[0].slot, sg[0].pos0);
        } catch (...) {
            for (auto &s : st) s->segs.clear();
            throw;
        }
        for (auto &s : st) s->segs.clear();
        const double h_run = hms();
        if (!want_rows.empty()) {
            for (auto &s : st) {
                HIP_CHECK(hipSetDevice(s->device));
                s->cand_rows(want_rows);
            }
        }
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            HIP_CHECK(hipStreamSynchronize(s->stream));
        }
        if (pf_timing)
            std::fprintf(stderr, "prefill_multi rows %zu: pages %.1f, enqueue done %.1f, synced %.1f ms\n", toks.size(), h_pages,
                         h_run, hms());
        for (auto &p : parts) {
            seq_len[size_t(p.slot)] += int(p.n);
            mtp_len[size_t(p.slot)] = seq_len[size_t(p.slot)] - ((p.want || p.next < 0) ? 1 : 0);
        }
        if (!want_rows.empty() && cand) merge_cands(int(want_rows.size()), cand);
        return true;
    }
    // one token for each of n sequences; false (nothing run) if a sequence cannot get a KV page.
    // With an MTP head the pass also writes the MTP K/V of each sequence's previous position.
    bool decode_batch(const int *slots, const int *tokens, int n, QwenCand *cand) {
        const int bm = st[0]->bmax;
        if (n < 1 || n > bm) throw std::runtime_error("decode_batch: 1..bmax sequences");
        for (int i = 0; i < n; ++i)
            if (seq_len[size_t(slots[i])] + 1 > cfg.max_context || !ensure_pages(slots[i], seq_len[size_t(slots[i])] + 1))
                return false;
        const int B = bucket(n), dummy = n_slots - 1;
        int *m = st[0]->meta_h, *m2 = st[0]->meta2_h;
        for (int i = 0; i < B; ++i) {
            if (i < n) {
                const int s = slots[i], L = seq_len[size_t(s)];
                constexpr int HS = QwenStage::HS;
                put_meta(m, bm, i, tokens[i], s, L, phys[size_t(s)], 0, 0, HS * s + L % HS);
                put_meta(m2, bm, i, tokens[i], s, L - 1, 0, 0, HS * s + (L + HS - 1) % HS, 0);
            } else {
                put_meta(m, bm, i, 0, dummy, 0, phys[size_t(dummy)], 0, 0, QwenStage::HS * dummy);
                put_meta(m2, bm, i, 0, dummy, 0, 0, 0, QwenStage::HS * dummy, 0);
            }
        }
        sync_meta();
        launch_all(B, QwenStage::PLAIN);
        for (int i = 0; i < n; ++i) {
            seq_len[size_t(slots[i])] += 1;
            mtp_len[size_t(slots[i])] = seq_len[size_t(slots[i])] - 1;
        }
        if (cand) merge_cands(n, cand);
        return true;
    }
    // max sequences of one decode_verify with k drafts each: T = k+1 rows per sequence within the
    // decode rows, k snapshot entries per sequence within the spare entries
    int verify_max(int k) const {
        if (!mtp || k < 1 || k + 1 > QwenStage::HS) return 0;
        return std::min(st[0]->bmax / (k + 1), n_spare / k);
    }
    // speculative verify: rows (tokens[i] at L, drafts[i][0..k) at L+1..L+k) of each sequence (L =
    // seq_len); cand [n*(k+1)][K] (row i*(k+1)+t: candidates for position L+t+1). Nothing is committed
    // until spec_accept. false: out of KV pages / context (nothing run).
    bool decode_verify(const int *slots, const int *tokens, const int *drafts, int n, int k, QwenCand *cand) {
        const int bm = st[0]->bmax, T = k + 1;
        if (!mtp) throw std::runtime_error("decode_verify: no MTP head loaded");
        if (n < 1 || n > verify_max(k)) throw std::runtime_error("decode_verify: 1..verify_max(k) sequences");
        if (!pend.empty()) throw std::runtime_error("decode_verify: previous verify not accepted");
        for (int i = 0; i < n; ++i)
            if (seq_len[size_t(slots[i])] + T > cfg.max_context || !ensure_pages(slots[i], seq_len[size_t(slots[i])] + T))
                return false;
        int nb = bucket(n);
        if (nb > verify_max(k)) nb = verify_max(k);
        const int B = T * nb, dummy = n_slots - 1, HS = QwenStage::HS;
        int *m = st[0]->meta_h;
        for (int g = 0; g < nb; ++g) {
            if (g < n) {
                const int s = slots[g], L = seq_len[size_t(s)];
                Pend pd{s, L, k, {0, 0, 0}};
                for (int t = 0; t < k; ++t) {
                    pd.snap[size_t(t)] = sfree.back();
                    sfree.pop_back();
                }
                for (int t = 0; t < T; ++t) {
                    const int tok = t == 0 ? tokens[g] : drafts[size_t(g) * k + size_t(t - 1)];
                    put_meta(m, bm, T * g + t, tok, s, L + t, phys[size_t(s)], t < k ? pd.snap[size_t(t)] : 0, 0,
                             HS * s + (L + t) % HS);
                    tok_at[size_t(s)][size_t((L + t) % HS)] = tok;
                }
                pend.push_back(pd);
            } else {
                const int e = phys[size_t(dummy)];
                for (int t = 0; t < T; ++t) put_meta(m, bm, T * g + t, 0, dummy, t, e, e, 0, HS * dummy + t % HS);
            }
        }
        sync_meta();
        launch_all(B, QwenStage::VERIFY, T);
        if (cand) merge_cands(T * n, cand);
        return true;
    }
    // candidates of the given pass rows (merged over the TP ranks), in order
    void merge_rows(const std::vector<int> &rows, QwenCand *out) {
        const int K = QwenStage::TOPK;
        std::vector<QwenCand> tmp;
        for (size_t i = 0; i < rows.size(); ++i) {
            const size_t r = size_t(rows[i]);
            tmp.clear();
            for (auto &s : st)
                for (int k = 0; k < K; ++k) tmp.push_back({s->cand_vh[r * K + k], s->cand_ih[r * K + k]});
            std::partial_sort(tmp.begin(), tmp.begin() + K, tmp.end(), [](const QwenCand &a, const QwenCand &b) {
                return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
            });
            std::copy(tmp.begin(), tmp.begin() + K, out + i * K);
        }
    }
    // mixed decode pass (QwenModel::MixedSeq): plain decode rows, verify groups and prompt rows fed through the
    // decode kernels in one pass of <= bmax rows. false: out of KV pages / context (nothing run).
    bool decode_mixed(const std::vector<QwenModel::MixedSeq> &q, QwenCand *cand) {
        const int bm = st[0]->bmax, HS = QwenStage::HS, dummy = n_slots - 1;
        const int GQ = st[0]->cfg.nq / st[0]->cfg.nkv;  // q heads per kv head of a rank
        const int a1 = std::max(1, 16 / GQ), a2 = std::max(1, 32 / GQ);  // rows per attention group (MT 1 / 2)
        if (!pend.empty()) throw std::runtime_error("decode_mixed: previous verify not accepted");
        int R = 0, ns = 0;
        for (auto &x : q) {
            if (x.n < 1 || (x.k > 0 && (x.feed || x.n != x.k + 1 || x.k + 1 > HS)) || (!x.feed && x.k == 0 && x.n != 1))
                throw std::runtime_error("decode_mixed: bad sequence entry");
            if (x.k > 0 && !mtp) throw std::runtime_error("decode_mixed: verify rows without an MTP head");
            R += x.n;
            ns += x.k;
        }
        if (q.empty() || R > bm) throw std::runtime_error("decode_mixed: 1..bmax rows");
        if (ns > int(sfree.size())) throw std::runtime_error("decode_mixed: not enough spare state entries");
        for (auto &x : q) {
            const int L = seq_len[size_t(x.slot)];
            if (L + x.n > cfg.max_context || !ensure_pages(x.slot, L + x.n)) return false;
        }
        const int B = bucket(R);
        int *m = st[0]->meta_h, *m2 = st[0]->meta2_h, *m3 = m2 + 8 * bm;
        for (int r = 0; r < B; ++r) m[8 * bm + r] = m[9 * bm + r] = m[10 * bm + r] = 0;
        int r = 0, ng = 0, n1 = 0, n2 = 0, npre = 0;
        std::vector<int> want;
        for (auto &x : q) {
            const int s = x.slot, L = seq_len[size_t(s)], e = phys[size_t(s)];
            Pend pd{s, L, x.k, {0, 0, 0}};
            for (int t = 0; t < x.k; ++t) {
                pd.snap[size_t(t)] = sfree.back();
                sfree.pop_back();
            }
            for (int t = 0; t < x.n; ++t) {
                const int tok = x.tokens[t], p = L + t;
                const bool hs = !x.feed || t >= x.n - HS;  // hslot keeps the last HS rows of a prompt piece
                put_meta(m, bm, r + t, tok, s, p, e, t < x.k ? pd.snap[size_t(t)] : -1, 0,
                         hs ? HS * s + p % HS : HS * dummy + p % HS);
                if (mtp) tok_at[size_t(s)][size_t(p % HS)] = tok;
                const int nt = !x.feed ? -1 : t + 1 < x.n ? x.tokens[t + 1] : x.next;
                if (nt >= 0) put_meta(m3, bm, r + t, nt, s, p, 0, 0, 0, 0);
                else put_meta(m3, bm, r + t, 0, dummy, 0, 0, 0, 0, 0);
            }
            if (mtp && L > 0 && mtp_len[size_t(s)] == L - 1)  // MTP K/V of position L-1 (h_{L-1}, first row's token)
                put_meta(m2, bm, npre++, x.tokens[0], s, L - 1, 0, 0, HS * s + (L - 1) % HS, 0);
            m[8 * bm + ng++] = r | (x.n << 16);
            const int na = (x.n + a2 - 1) / a2;  // attention groups: balanced pieces of <= a2 rows
            for (int i = 0, o = 0; i < na; ++i) {
                const int c = (x.n - o) / (na - i);
                (c <= a1 ? m[9 * bm + n1++] : m[10 * bm + n2++]) = (r + o) | (c << 16);
                o += c;
            }
            if (x.feed) {
                if (x.want) want.push_back(r + x.n - 1);
            } else {
                for (int t = 0; t < x.n; ++t) want.push_back(r + t);
            }
            if (x.k > 0) pend.push_back(pd);
            r += x.n;
        }
        for (; r < B; ++r) {  // padding rows: one-row groups of the dummy slot (as in the plain pass)
            put_meta(m, bm, r, 0, dummy, 0, phys[size_t(dummy)], -1, 0, HS * dummy);
            put_meta(m3, bm, r, 0, dummy, 0, 0, 0, 0, 0);
            m[8 * bm + ng++] = r | (1 << 16);
            m[9 * bm + n1++] = r | (1 << 16);
        }
        for (int i = npre; i < B; ++i) put_meta(m2, bm, i, 0, dummy, 0, 0, 0, HS * dummy, 0);
        // all-reduce: rows before the first fed row exact (fp32), the fed rows (and padding after them) bf16
        {
            int r32 = 0;
            for (auto &x : q) {
                if (x.feed) break;
                r32 += x.n;
            }
            bool tail_fed = true;  // fp32 rows must be one prefix: a decode row after a fed row keeps it fp32
            int rr = 0;
            for (auto &x : q) {
                if (rr >= r32 && !x.feed) tail_fed = false;
                rr += x.n;
            }
            m[11 * bm] = tail_fed ? r32 : B;
        }
        sync_meta();
        launch_all(B, QwenStage::MIXED);
        for (auto &x : q) {
            const int s = x.slot, L = seq_len[size_t(s)];
            int &ml = mtp_len[size_t(s)];
            if (ml == L - 1) ml = L;  // pre row written
            if (x.k > 0) continue;    // verify: spec_accept commits
            seq_len[size_t(s)] = L + x.n;
            if (x.feed && x.next >= 0) ml = L + x.n;  // every row's MTP K/V written
            else ml = std::max(ml, L + x.n - 1);       // the last row's MTP K/V waits for the next token
        }
        if (cand && !want.empty()) merge_rows(want, cand);
        return true;
    }
    // acc[i] (sequences of the last decode_verify, in order): number of accepted drafts j (0..k); the
    // sequence commits last + j drafts (j + 1 tokens). The DeltaNet state / conv ring after the last
    // committed row is selected by switching the slot's state entry (snapshot j, or the final entry).
    void spec_accept(const int *acc) {
        for (size_t i = 0; i < pend.size(); ++i) {
            const Pend &p = pend[i];
            const int j = std::max(0, std::min(p.k, acc[i]));
            seq_len[size_t(p.slot)] = p.L + 1 + j;
            if (cfg.q4)
                for (auto &s : st) {
                    HIP_CHECK(hipSetDevice(s->device));
                    s->q4_spec_commit(p.slot, j + 1);
                }
            for (int t = 0; t < p.k; ++t) {
                if (t == j) {
                    sfree.push_back(phys[size_t(p.slot)]);
                    phys[size_t(p.slot)] = p.snap[size_t(t)];
                } else {
                    sfree.push_back(p.snap[size_t(t)]);
                }
            }
        }
        pend.clear();
    }
    // MTP drafts: for each sequence (last[i] = newest token, at position seq_len, not yet in the
    // KV), runs the MTP rows of the positions since its last draft (<= HS) and returns the candidates
    // for the token after last[i] (cand [n][K]): draft depth 1.
    bool mtp_draft(const int *slots, const int *last, int n, QwenCand *cand) {
        const int bm = st[0]->bmax, HS = QwenStage::HS;
        if (!mtp) throw std::runtime_error("mtp_draft: no MTP head loaded");
        {  // more catch-up rows than one pass holds: split the sequences
            int rows = 0;
            for (int i = 0; i < n; ++i) {
                const int L = seq_len[size_t(slots[i])];
                rows += L - std::min(std::max(mtp_len[size_t(slots[i])], L - HS), L - 1);
            }
            if (rows > bm && n > 1) {
                const int h = n / 2;
                return mtp_draft(slots, last, h, cand) &&
                       mtp_draft(slots + h, last + h, n - h, cand ? cand + size_t(h) * QwenStage::TOPK : nullptr);
            }
        }
        int *m2 = st[0]->meta2_h;
        std::vector<int> want;
        int R = 0;
        const int dummy = n_slots - 1;
        for (int i = 0; i < n; ++i) {
            const int s = slots[i], L = seq_len[size_t(s)];
            const int p0 = std::min(std::max(mtp_len[size_t(s)], L - HS), L - 1);
            if (R + (L - p0) > bm) throw std::runtime_error("mtp_draft: too many rows");
            for (int p = p0; p < L; ++p) {
                const int tok = p + 1 == L ? last[i] : tok_at[size_t(s)][size_t((p + 1) % HS)];
                put_meta(m2, bm, R++, tok, s, p, 0, 0, HS * s + p % HS, p + 1 == L ? s : dummy);
            }
            want.push_back(R - 1);
            chain_d[size_t(s)] = 1;
        }
        const int B = bucket(R);
        for (int r = R; r < B; ++r) put_meta(m2, bm, r, 0, dummy, 0, 0, 0, HS * dummy, dummy);
        sync_meta();
        launch_all(B, QwenStage::MTP);
        for (int i = 0; i < n; ++i) mtp_len[size_t(slots[i])] = seq_len[size_t(slots[i])];
        if (cand) {
            std::vector<QwenCand> all(size_t(R) * QwenStage::TOPK);
            merge_cands(R, all.data());
            for (int i = 0; i < n; ++i)
                std::copy(all.begin() + long(want[size_t(i)]) * QwenStage::TOPK,
                          all.begin() + long(want[size_t(i)] + 1) * QwenStage::TOPK, cand + size_t(i) * QwenStage::TOPK);
        }
        return true;
    }
    // chained MTP draft (depth d+1 after mtp_draft / mtp_draft_more reached depth d): the MTP layer
    // applied to its own previous output hidden + embed(prev[i]) (prev[i] = the depth-d draft token) at
    // position seq_len + d - 1; cand [n][K]. Its MTP K/V is provisional (rewritten by the next
    // mtp_draft's catch-up rows). false: out of KV pages / context (nothing run).
    bool mtp_draft_more(const int *slots, const int *prev, int n, QwenCand *cand) {
        const int bm = st[0]->bmax, HS = QwenStage::HS, dummy = n_slots - 1;
        if (!mtp) throw std::runtime_error("mtp_draft_more: no MTP head loaded");
        if (n < 1 || n > bm) throw std::runtime_error("mtp_draft_more: 1..bmax sequences");
        for (int i = 0; i < n; ++i) {
            const int s = slots[i], d = chain_d[size_t(s)];
            if (d < 1 || d >= HS) throw std::runtime_error("mtp_draft_more: no draft chain / too deep");
            const int p = seq_len[size_t(s)] + d - 1;
            if (p + 1 > cfg.max_context || !ensure_pages(s, p + 1)) return false;
        }
        int *m2 = st[0]->meta2_h;
        for (int i = 0; i < n; ++i) {
            const int s = slots[i], p = seq_len[size_t(s)] + chain_d[size_t(s)] - 1;
            put_meta(m2, bm, i, prev[i], s, p, 0, 0, s, s);
            ++chain_d[size_t(s)];
        }
        const int B = bucket(n);
        for (int r = n; r < B; ++r) put_meta(m2, bm, r, 0, dummy, 0, 0, 0, dummy, dummy);
        sync_meta();
        launch_all(B, QwenStage::MTPC);
        if (cand) merge_cands(n, cand);
        return true;
    }
    void lm_head_rows(int row0, int nrows) {
        if (!tp) {
            HIP_CHECK(hipSetDevice(tail().device));
            tail().lm_head_rows(row0, nrows);
            std::memcpy(logits_all.data(), tail().logits_all.data(), size_t(std::min(nrows, 16)) * cfg.vocab * 4);
            return;
        }
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            s->lm_head_enqueue(row0, nrows);
        }
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            HIP_CHECK(hipStreamSynchronize(s->stream));
            const int vl = s->cfg.vocab;
            for (int r = 0; r < std::min(nrows, 16); ++r)
                std::memcpy(logits_all.data() + size_t(r) * cfg.vocab + s->voff, s->logits_all.data() + size_t(r) * vl,
                            size_t(vl) * 4);
        }
    }
    void reset() {
        for (auto &s : st) {
            HIP_CHECK(hipSetDevice(s->device));
            s->reset();
        }
        pos = 0;
    }
    void prefill(const int *tokens, size_t n, float *last_logits) {
        for (size_t i = 0; i < n; i += size_t(chunk)) {
            int rows = int(std::min<size_t>(chunk, n - i));
            run_chunk(tokens + i, rows);
            if (last_logits && i + size_t(rows) == n) {
                lm_head_rows(rows - 1, 1);
                std::memcpy(last_logits, logits_all.data(), size_t(cfg.vocab) * 4);
            }
        }
    }
    void decode(int token, float *logits) {
        static const bool timing = std::getenv("QWEN_TIMING") != nullptr;
        auto t0 = std::chrono::steady_clock::now();
        run_chunk(&token, 1);
        if (timing) {
            auto t1 = std::chrono::steady_clock::now();
            for (auto &s : st) {
                HIP_CHECK(hipSetDevice(s->device));
                HIP_CHECK(hipStreamSynchronize(s->stream));
            }
            auto t2 = std::chrono::steady_clock::now();
            std::fprintf(stderr, "decode: host enqueue %.2f ms, gpu tail %.2f ms\n",
                         std::chrono::duration<double, std::milli>(t1 - t0).count(),
                         std::chrono::duration<double, std::milli>(t2 - t1).count());
        }
        if (logits) {
            lm_head_rows(0, 1);
            std::memcpy(logits, logits_all.data(), size_t(cfg.vocab) * 4);
        }
    }
    int argmax() const {
        int next = 0;
        for (size_t i = 0; i < size_t(cfg.vocab); ++i)
            if (logits_h[i] > logits_h[size_t(next)]) next = int(i);
        return next;
    }
    std::vector<int> generate(const int *prompt, size_t n_prompt, size_t n_new) {
        reset();
        std::vector<int> out;
        prefill(prompt, n_prompt, logits_h.data());
        int next = argmax();
        for (size_t g = 0; g < n_new; ++g) {
            out.push_back(next);
            decode(next, logits_h.data());
            next = argmax();
        }
        return out;
    }
    double perplexity(const int *tokens, size_t n) {
        if (n < 2) throw std::runtime_error("perplexity needs at least 2 tokens");
        reset();
        double nll = 0;
        long count = 0;
        struct FileCloser {
            FILE *f = nullptr;
            ~FileCloser() {
                if (f) std::fclose(f);
            }
        } dump_closer;
        if (const char *dp = std::getenv("QWEN_DUMP_TOP")) dump_closer.f = std::fopen(dp, "wb");
        FILE *dump_top = dump_closer.f;
        // chunk [i, i+rows): logits of row r (position i+r) predict token at i+r+1
        for (size_t i = 0; i + 1 < n; i += size_t(chunk)) {
            int rows = int(std::min<size_t>(size_t(chunk), n - i));
            run_chunk(tokens + i, rows);
            int nrows_log = int(std::min<size_t>(size_t(rows), n - 1 - i));  // rows with a target
            for (int r0 = 0; r0 < nrows_log; r0 += 16) {
                int nr = std::min(16, nrows_log - r0);
                lm_head_rows(r0, nr);
                for (int r = 0; r < nr; ++r) {
                    size_t predict_at = i + size_t(r0 + r) + 1;
                    const float *row = logits_all.data() + size_t(r) * cfg.vocab;
                    float mx = -INFINITY;
                    for (long v = 0; v < cfg.vocab; ++v) mx = std::max(mx, row[size_t(v)]);
                    double lse = 0;
                    for (long v = 0; v < cfg.vocab; ++v) lse += std::exp(double(row[size_t(v)]) - mx);
                    lse = std::log(lse) + mx;
                    nll += lse - row[size_t(tokens[predict_at])];
                    count++;
                    if (dump_top) {  // QWEN_DUMP_TOP=file: per position lse (f32), target logit (f32), top-64 (id i32, logit f32), for KLD / top-1 comparisons of builds
                        std::vector<int> idx(size_t(cfg.vocab));
                        for (long v = 0; v < cfg.vocab; ++v) idx[size_t(v)] = int(v);
                        std::partial_sort(idx.begin(), idx.begin() + 64, idx.end(), [&](int a, int b) { return row[size_t(a)] > row[size_t(b)]; });
                        const float l32 = float(lse), tl = row[size_t(tokens[predict_at])];
                        std::fwrite(&l32, 4, 1, dump_top);
                        std::fwrite(&tl, 4, 1, dump_top);
                        for (int k = 0; k < 64; ++k) {
                            std::fwrite(&idx[size_t(k)], 4, 1, dump_top);
                            std::fwrite(&row[size_t(idx[size_t(k)])], 4, 1, dump_top);
                        }
                    }
                }
            }
        }
        return std::exp(nll / double(count));
    }
};

// ------------------------------------------------------------------ public
QwenModel::QwenModel(const std::filesystem::path &dir, int device, int chunk, int max_context)
    : QwenModel(dir, std::vector<int>{device}, chunk, max_context) {}

QwenModel::QwenModel(const std::filesystem::path &dir, const std::vector<int> &devices, int chunk,
                     int max_context, bool tensor_parallel)
    : QwenModel(dir, devices, chunk, max_context, tensor_parallel, QwenServeOptions{}) {}

QwenModel::QwenModel(const std::filesystem::path &dir, const std::vector<int> &devices, int chunk,
                     int max_context, bool tensor_parallel, const QwenServeOptions &opt)
    : impl_(std::make_unique<Impl>()) {
    if (devices.empty()) throw std::runtime_error("QwenModel: no devices");
    impl_->chunk = std::max(opt.max_seqs > 0 ? 64 : 1, chunk);
    impl_->cfg = QwenRuntimeConfig::read(dir);
    impl_->cfg.max_context = max_context;
    const int n = int(devices.size()), NL = impl_->cfg.layers;
    // even layer split; QWEN_SPLIT=a,b,... (first layer of each later stage) overrides
    std::vector<int> bounds;
    for (int s = 0; s <= n; ++s) bounds.push_back(NL * s / n);
    if (const char *sp = std::getenv("QWEN_SPLIT")) {
        std::string str(sp);
        size_t p = 0;
        for (int s = 1; s < n; ++s) {
            size_t q = str.find(',', p);
            bounds[size_t(s)] = std::stoi(str.substr(p, q == std::string::npos ? std::string::npos : q - p));
            p = q == std::string::npos ? str.size() : q + 1;
        }
    }
    impl_->logits_all.resize(size_t(16) * impl_->cfg.vocab);
    impl_->tp = tensor_parallel && n > 1;
    if (impl_->tp) {
        const QwenRuntimeConfig &G = impl_->cfg;
        if (n != 2) throw std::runtime_error("tensor parallel: exactly 2 GPUs supported");
        if (G.tied || (G.num_experts > 0 && !G.q4) || G.nkv % n || G.nq % n || G.lin_nk % n || G.lin_nv % n ||
            G.inter % n || G.vocab % n)
            throw std::runtime_error("tensor parallel: model dims not divisible / tied / MoE");
        impl_->bar = std::make_unique<std::barrier<>>(n);
        for (int s = 0; s < n; ++s) {
            HIP_CHECK(hipSetDevice(devices[size_t(s)]));
            auto stg = std::make_unique<QwenStage>();
            stg->device = devices[size_t(s)];
            stg->chunk = impl_->chunk;
            stg->l_begin = 0;
            stg->l_end = NL;
            stg->tp_rank = s;
            stg->tp_size = n;
            stg->tp_bar = impl_->bar.get();
            stg->cfg = G;
            stg->cfg.nq /= n;
            stg->cfg.nkv /= n;
            stg->cfg.lin_nk /= n;
            stg->cfg.lin_nv /= n;
            stg->cfg.inter /= n;
            stg->cfg.vocab /= n;
            stg->voff = s * stg->cfg.vocab;
            stg->want_mtp = opt.mtp && opt.max_seqs > 0;
            HIP_CHECK(hipStreamCreateWithFlags(&stg->stream, hipStreamNonBlocking));
            HIP_CHECK(hipEventCreateWithFlags(&stg->done_ev, hipEventDisableTiming));
            HIP_CHECK(hipEventCreateWithFlags(&stg->took_ev, hipEventDisableTiming));
            stg->load(dir);
            impl_->st.push_back(std::move(stg));
        }
        impl_->st[0]->tp_peer = impl_->st[1].get();
        impl_->st[1]->tp_peer = impl_->st[0].get();
        for (int a = 0; a < n; ++a) {
            HIP_CHECK(hipSetDevice(devices[size_t(1 - a)]));
            impl_->st[size_t(a)]->alloc_ar_host();
        }
        for (int a = 0; a < n; ++a) {
            HIP_CHECK(hipSetDevice(devices[size_t(a)]));
            int can = 0;
            (void)hipDeviceCanAccessPeer(&can, devices[size_t(a)], devices[size_t(1 - a)]);
            if (can) {
                hipError_t e = hipDeviceEnablePeerAccess(devices[size_t(1 - a)], 0);
                impl_->st[size_t(a)]->p2p = e == hipSuccess || e == hipErrorPeerAccessAlreadyEnabled;
            }
            (void)hipGetLastError();
            if (std::getenv("QWEN_NO_P2P")) impl_->st[size_t(a)]->p2p = false;
            HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&impl_->st[size_t(a)]->tok_pinned), 64));
            HIP_CHECK(hipDeviceSynchronize());
        }
        impl_->logits_h.resize(size_t(impl_->cfg.vocab));
        impl_->mtp = impl_->st[0]->has_mtp;
        impl_->mtp_seqs = std::max(1, std::min(32, opt.mtp_seqs));
        impl_->n_snap = std::max(0, opt.snap_entries);
        impl_->setup_pools(opt.max_seqs, opt.kv_tokens, opt.reserve_gb);
        impl_->reset();
        return;
    }
    if (opt.max_seqs > 0 && n > 1) throw std::runtime_error("serving mode: single GPU or tensor parallel only");
    for (int s = 0; s < n; ++s) {
        HIP_CHECK(hipSetDevice(devices[size_t(s)]));
        auto stg = std::make_unique<QwenStage>();
        stg->device = devices[size_t(s)];
        stg->chunk = impl_->chunk;
        stg->l_begin = bounds[size_t(s)];
        stg->l_end = bounds[size_t(s) + 1];
        stg->first = s == 0;
        stg->last = s == n - 1;
        stg->prev = s ? impl_->st.back().get() : nullptr;
        HIP_CHECK(hipStreamCreateWithFlags(&stg->stream, hipStreamNonBlocking));
        HIP_CHECK(hipEventCreateWithFlags(&stg->done_ev, hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&stg->took_ev, hipEventDisableTiming));
        if (s) impl_->st.back()->next = stg.get();
        stg->cfg = impl_->cfg;
        stg->want_mtp = opt.mtp && opt.max_seqs > 0;
        stg->load(dir);
        impl_->st.push_back(std::move(stg));
        if (s) {  // peer access for the hidden-state hand-off (fall back to staged copies if absent)
            int can = 0;
            (void)hipDeviceCanAccessPeer(&can, devices[size_t(s)], devices[size_t(s) - 1]);
            if (can) {
                hipError_t e = hipDeviceEnablePeerAccess(devices[size_t(s) - 1], 0);
                impl_->st.back()->p2p = e == hipSuccess || e == hipErrorPeerAccessAlreadyEnabled;
            }
            (void)hipGetLastError();
            if (std::getenv("QWEN_NO_P2P")) impl_->st.back()->p2p = false;
        }
    }
    HIP_CHECK(hipSetDevice(devices[0]));
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&impl_->st[0]->tok_pinned), 64));
    impl_->logits_h.resize(size_t(impl_->cfg.vocab));
    impl_->mtp = impl_->st[0]->has_mtp;
    impl_->mtp_seqs = std::max(1, std::min(32, opt.mtp_seqs));
    impl_->n_snap = std::max(0, opt.snap_entries);
    impl_->setup_pools(opt.max_seqs, opt.kv_tokens, opt.reserve_gb);
    impl_->reset();
}
QwenModel::~QwenModel() {
    for (auto &s : impl_->st) {
        (void)hipSetDevice(s->device);
        (void)hipStreamDestroy(s->stream);
    }
}
const QwenRuntimeConfig &QwenModel::config() const { return impl_->cfg; }
void QwenModel::reset() { impl_->reset(); }
int QwenModel::position() const { return impl_->pos; }
void QwenModel::prefill(const int *tokens, size_t n, float *last_logits) {
    impl_->prefill(tokens, n, last_logits);
}
void QwenModel::decode(int token, float *logits) { impl_->decode(token, logits); }
std::vector<int> QwenModel::generate(const int *prompt, size_t n_prompt, size_t n_new) {
    return impl_->generate(prompt, n_prompt, n_new);
}
double QwenModel::perplexity(const int *tokens, size_t n) { return impl_->perplexity(tokens, n); }
int QwenModel::max_seqs() const { return impl_->max_seqs; }
long QwenModel::kv_pages_total() const { return impl_->st[0]->n_pages - 1; }
long QwenModel::kv_pages_free() const { return long(impl_->free_pages.size()); }
int QwenModel::page_tokens() const { return QwenStage::PAGE; }
int QwenModel::topk() const { return QwenStage::TOPK; }
int QwenModel::seq_len(int slot) const { return impl_->seq_len[size_t(slot)]; }
void QwenModel::seq_start(int slot) { impl_->seq_start(slot); }
void QwenModel::mm_set(int slot, std::shared_ptr<const std::vector<uint16_t>> emb, const std::vector<MmSpan> &spans,
                       const std::vector<int> &pos3, int delta) {
    impl_->mm_set(slot, std::move(emb), spans, pos3, delta);
}
void QwenModel::seq_free(int slot) { impl_->seq_free(slot); }
bool QwenModel::seq_prefill(int slot, const int *tokens, size_t n, QwenCand *cand) {
    return impl_->seq_prefill(slot, tokens, n, cand);
}
bool QwenModel::seq_score(int slot, const int *tokens, size_t n,
                          const std::function<void(size_t, int, const float *)> &cb) {
    return impl_->seq_score(slot, tokens, n, cb);
}
bool QwenModel::fp4_set(int layer, int kind, bool on) { return impl_->fp4_set(layer, kind, on); }
void QwenModel::hess_begin(int l0, int l1) { impl_->hess_begin(l0, l1); }
void QwenModel::hess_dump(const std::string &dir) { impl_->hess_dump(dir); }
bool QwenModel::decode_batch(const int *slots, const int *tokens, int n, QwenCand *cand) {
    return impl_->decode_batch(slots, tokens, n, cand);
}
void QwenModel::seq_fork(int src, int dst) { impl_->seq_fork(src, dst); }
bool QwenModel::prefill_multi(const std::vector<PrefillPart> &parts, QwenCand *cand) {
    return impl_->prefill_multi(parts, cand);
}
int QwenModel::chunk() const { return impl_->chunk; }
bool QwenModel::has_mtp() const { return impl_->mtp; }
bool QwenModel::decode_mixed(const std::vector<MixedSeq> &seqs, QwenCand *cand) { return impl_->decode_mixed(seqs, cand); }
int QwenModel::spare_entries() const { return int(impl_->sfree.size()); }
int QwenModel::bmax() const { return impl_->st[0]->bmax; }
int QwenModel::mtp_seqs() const { return impl_->mtp ? impl_->mtp_seqs : 0; }
bool QwenModel::decode_verify(const int *slots, const int *tokens, const int *drafts, int n, QwenCand *cand) {
    return impl_->decode_verify(slots, tokens, drafts, n, 1, cand);
}
bool QwenModel::decode_verify(const int *slots, const int *tokens, const int *drafts, int n, int k, QwenCand *cand) {
    return impl_->decode_verify(slots, tokens, drafts, n, k, cand);
}
int QwenModel::verify_max(int k) const { return impl_->verify_max(k); }
bool QwenModel::mtp_draft_more(const int *slots, const int *prev, int n, QwenCand *cand) {
    return impl_->mtp_draft_more(slots, prev, n, cand);
}
void QwenModel::spec_accept(const int *accepted) { impl_->spec_accept(accepted); }
bool QwenModel::mtp_draft(const int *slots, const int *last, int n, QwenCand *cand) {
    return impl_->mtp_draft(slots, last, n, cand);
}

// ---- prefix cache
int QwenModel::snap_entries() const { return impl_->n_snap; }
size_t QwenModel::kv_page_bytes() const { return impl_->st[0]->page_bytes(); }
size_t QwenModel::snap_bytes() const { return impl_->st[0]->snap_bytes(); }
void QwenModel::snap_save(int slot, int entry) {
    auto &I = *impl_;
    if (entry < 0 || entry >= I.n_snap) throw std::runtime_error("snap_save: bad entry");
    for (auto &s : I.st) {
        HIP_CHECK(hipSetDevice(s->device));
        s->snap_save(slot, entry, I.seq_len[size_t(slot)]);
    }
}
void QwenModel::snap_load(int entry, int slot, int pos) {
    auto &I = *impl_;
    if (entry < 0 || entry >= I.n_snap) throw std::runtime_error("snap_load: bad entry");
    for (auto &s : I.st) {
        HIP_CHECK(hipSetDevice(s->device));
        s->snap_load(entry, slot, pos);
    }
}
std::vector<int> QwenModel::seq_pages(int slot) const { return impl_->seq_pages[size_t(slot)]; }
std::vector<int> QwenModel::seq_take_pages(int slot) {
    auto &I = *impl_;
    std::vector<int> p;
    p.swap(I.seq_pages[size_t(slot)]);
    I.seq_len[size_t(slot)] = 0;
    I.mtp_len[size_t(slot)] = 0;
    return p;
}
void QwenModel::seq_resume(int slot, const std::vector<int> &pages, int len, int next_token) {
    auto &I = *impl_;
    if (!I.seq_pages[size_t(slot)].empty()) throw std::runtime_error("seq_resume: slot has pages");
    if (int(pages.size()) * QwenStage::PAGE < len || int(pages.size()) > I.maxpages)
        throw std::runtime_error("seq_resume: pages do not cover the prefix");
    I.seq_pages[size_t(slot)] = pages;
    I.set_slot_pages(slot);
    I.seq_len[size_t(slot)] = len;
    I.mtp_len[size_t(slot)] = len - 1;
    if (I.mtp && next_token >= 0 && len > 0) {
        for (auto &s : I.st) {
            HIP_CHECK(hipSetDevice(s->device));
            s->mtp_kv_row(slot, len - 1, next_token);
        }
        I.mtp_len[size_t(slot)] = len;
    }
}
std::vector<int> QwenModel::pages_alloc(int n) {
    auto &I = *impl_;
    if (n > int(I.free_pages.size()) && I.reclaim) I.reclaim(long(n) - long(I.free_pages.size()));
    if (n > int(I.free_pages.size())) return {};
    std::vector<int> p;
    for (int i = 0; i < n; ++i) {
        p.push_back(I.free_pages.back());
        I.free_pages.pop_back();
    }
    return p;
}
void QwenModel::pages_free(const std::vector<int> &pages) {
    for (int p : pages) impl_->free_pages.push_back(p);
}
void QwenModel::set_reclaim(std::function<void(long)> f) { impl_->reclaim = std::move(f); }
void QwenModel::host_reserve(size_t pages, size_t snaps) {
    if (impl_->n_snap <= 0) throw std::runtime_error("host_reserve: no snapshot entries (prefix cache off)");
    impl_->host_reserve(pages, snaps);
}
uint64_t QwenModel::xfer_pages(bool save, const std::vector<int> &gpu, const std::vector<int> &host) {
    if (gpu.size() != host.size()) throw std::runtime_error("xfer_pages: list sizes differ");
    return impl_->xissue([&](QwenStage &s, hipEvent_t a, hipEvent_t b) {
        for (int h : host)
            if (h < 0 || size_t(h) >= s.hblocks.size() * QwenStage::HBLK) throw std::runtime_error("xfer_pages: host page outside the arena");
        s.xfer_pages(save, gpu, host, a, b);
    });
}
uint64_t QwenModel::xfer_snap_save(int entry, int host) {
    return impl_->xissue([&](QwenStage &s, hipEvent_t a, hipEvent_t b) { s.xfer_snap(true, entry, host, 0, a, b); });
}
uint64_t QwenModel::xfer_snap_restore(int host, int slot, int pos) {
    return impl_->xissue([&](QwenStage &s, hipEvent_t a, hipEvent_t b) { s.xfer_snap(false, slot, host, pos, a, b); });
}
bool QwenModel::xfer_poll(uint64_t id, float *ms) { return impl_->xpoll(id, ms); }

}  // namespace behemoth

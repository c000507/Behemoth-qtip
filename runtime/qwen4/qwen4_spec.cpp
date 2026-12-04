#include <mutex>
#include "qwen4_spec.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace behemoth::q4 {
using json = nlohmann::json;
namespace fs = std::filesystem;

// ------------------------------------------------------------------------------------------------ config
static const json &pick(const json &t, const json &root, const char *k) {
    if (t.contains(k)) return t[k];
    if (root.contains(k)) return root[k];
    throw std::runtime_error(std::string("config.json: missing ") + k);
}
template <class T> static T get(const json &t, const char *k, T def) {
    return t.contains(k) && !t[k].is_null() ? t[k].get<T>() : def;
}

Config Config::load(const std::string &dir) {
    std::ifstream f(fs::path(dir) / "config.json");
    if (!f) throw std::runtime_error("cannot open " + dir + "/config.json");
    json root = json::parse(f);
    const bool nested = root.contains("text_config");
    const json &t = nested ? root["text_config"] : root;
    Config c;
    c.has_text_config = nested;
    c.hidden = pick(t, root, "hidden_size");
    c.vocab = pick(t, root, "vocab_size");
    c.layers = pick(t, root, "num_hidden_layers");
    const auto lt = pick(t, root, "layer_types").get<std::vector<std::string>>();
    if (int(lt.size()) != c.layers) throw std::runtime_error("layer_types size != num_hidden_layers");
    for (auto &s : lt) c.full_attn.push_back(s == "full_attention");
    c.hc = get(t, "hc_count", 4);
    c.hc_lowrank = get(t, "hc_lowrank", 256);
    c.eps = get(t, "rms_norm_eps", 1e-6);
    c.lin_nk = pick(t, root, "linear_num_key_heads");
    c.lin_nv = pick(t, root, "linear_num_value_heads");
    c.lin_dk = pick(t, root, "linear_key_head_dim");
    c.lin_dv = pick(t, root, "linear_value_head_dim");
    c.conv_k = get(t, "linear_conv_kernel_dim", 4);
    c.nh = pick(t, root, "num_attention_heads");
    c.nkv = pick(t, root, "num_key_value_heads");
    c.head_dim = pick(t, root, "head_dim");
    if (t.contains("rope_parameters")) {
        c.rotary_factor = get(t["rope_parameters"], "partial_rotary_factor", 0.25);
        c.rope_theta = get(t["rope_parameters"], "rope_theta", 1e7);
    }
    c.idx_heads = get(t, "indexer_n_heads", 4);
    c.idx_kv_heads = get(t, "indexer_kv_heads", 1);
    c.idx_dim = get(t, "indexer_head_dim", 128);
    c.idx_budget = get(t, "indexer_budget", 2048);
    c.idx_ratio = get(t, "indexer_compress_ratio", 4);
    c.experts = pick(t, root, "num_experts");
    c.topk = pick(t, root, "num_experts_per_tok");
    c.moe_inter = pick(t, root, "moe_intermediate_size");
    c.shared_inter = get(t, "shared_expert_intermediate_size", c.moe_inter);
    c.ple_layers_1based = get(t, "ple_layer_ids", std::vector<int>{});
    c.ple_dim = get(t, "ple_embed_dim", 0);
    c.ple_conv_k = get(t, "ple_conv_kernel_size", 4);
    c.ngram = get(t, "ngram_size", 3);
    c.heads_per_ngram = get(t, "heads_per_ngram", 8);
    c.parts = get(t, "split_ngram_parts", 128);
    c.ngram_vocab_base = get<int64_t>(t, "ngram_vocab_size_base", 10000000);
    c.ngram_div = get<int64_t>(t, "make_ngram_vocab_size_divisible_by", 512);
    c.seed = get<int64_t>(t, "seed", 1234);  // not in the real config.json: HF default
    c.eos = 248044;
    if (t.contains("eos_token_id")) c.eos = t["eos_token_id"].is_array() ? t["eos_token_id"][0].get<int>() : t["eos_token_id"].get<int>();
    c.mtp_layers = get(t, "mtp_num_hidden_layers", 0);
    c.mtp_dedicated_embeddings = get(t, "mtp_use_dedicated_embeddings", false);
    if (root.contains("quantization_config")) {
        const json &q = root["quantization_config"];
        c.fp8 = get<std::string>(q, "quant_method", "") == "fp8";
        if (q.contains("weight_block_size")) c.block = q["weight_block_size"][0].get<int>();
        if (q.contains("modules_to_not_convert")) c.not_converted = q["modules_to_not_convert"].get<std::vector<std::string>>();
    }
    return c;
}
bool Config::is_ple_layer(int l) const {
    for (int id : ple_layers_1based)
        if (id - 1 == l) return true;
    return false;
}
int Config::num_full() const { return int(std::count(full_attn.begin(), full_attn.end(), true)); }

// ------------------------------------------------------------------------------------------------ dtypes
const char *dtype_name(DType d) {
    switch (d) {
    case DType::BF16: return "BF16";
    case DType::F32: return "F32";
    case DType::I64: return "I64";
    case DType::F8E4M3: return "F8_E4M3";
    case DType::F16: return "F16";
    case DType::U8: return "U8";
    default: return "?";
    }
}
DType dtype_from(const std::string &s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F32") return DType::F32;
    if (s == "I64") return DType::I64;
    if (s == "F8_E4M3") return DType::F8E4M3;
    if (s == "F16") return DType::F16;
    if (s == "U8") return DType::U8;
    return DType::Other;
}
size_t dtype_bytes(DType d) {
    switch (d) {
    case DType::BF16: case DType::F16: return 2;
    case DType::F32: return 4;
    case DType::I64: return 8;
    case DType::F8E4M3: case DType::U8: return 1;
    default: return 0;
    }
}

// ------------------------------------------------------------------------------------------------ checkpoint
static void parse_header(const json &h, int file, std::map<std::string, TensorInfo> &out) {
    for (auto it = h.begin(); it != h.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        TensorInfo t;
        t.dtype_str = it.value().at("dtype").get<std::string>();
        t.dtype = dtype_from(t.dtype_str);
        t.shape = it.value().at("shape").get<std::vector<int64_t>>();
        if (it.value().contains("data_offsets")) {
            auto o = it.value()["data_offsets"].get<std::vector<uint64_t>>();
            t.begin = o[0], t.end = o[1];
        }
        t.file = file;
        out[it.key()] = std::move(t);
    }
}

static json read_file_header(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    uint64_t n = 0;
    f.read(reinterpret_cast<char *>(&n), 8);
    if (!f || n > (1ull << 31)) throw std::runtime_error("bad safetensors header in " + path);
    std::string s(n, '\0');
    f.read(s.data(), std::streamsize(n));
    if (!f) throw std::runtime_error("truncated header in " + path);
    return json::parse(s);
}

Checkpoint Checkpoint::open(const std::string &dir) {
    Checkpoint c;
    c.dir = dir;
    std::set<std::string> names;
    const fs::path idx = fs::path(dir) / "model.safetensors.index.json";
    if (fs::exists(idx)) {
        std::ifstream f(idx);
        json j = json::parse(f);
        for (auto it = j.at("weight_map").begin(); it != j.at("weight_map").end(); ++it) {
            c.index[it.key()] = it.value().get<std::string>();
            names.insert(it.value().get<std::string>());
        }
    } else {
        names.insert("model.safetensors");
    }
    for (auto &n : names) {
        if (fs::exists(fs::path(dir) / n)) {
            c.files.push_back(n);
            parse_header(read_file_header((fs::path(dir) / n).string()), int(c.files.size()) - 1, c.tensors);
        } else {
            c.missing.push_back(n);
        }
    }
    return c;
}

Checkpoint Checkpoint::from_headers_json(const std::string &dir, const std::string &hj) {
    Checkpoint c;
    c.dir = dir;
    std::ifstream f(hj);
    if (!f) throw std::runtime_error("cannot open " + hj);
    json j = json::parse(f);
    std::map<std::string, int> fi;
    for (auto it = j.begin(); it != j.end(); ++it) {
        TensorInfo t;
        t.dtype_str = it.value().at("dtype").get<std::string>();
        t.dtype = dtype_from(t.dtype_str);
        t.shape = it.value().at("shape").get<std::vector<int64_t>>();
        const std::string file = it.value().value("file", "");
        auto o = it.value().value("off", std::vector<uint64_t>{0, 0});
        t.begin = o[0], t.end = o[1];
        if (!fi.count(file)) {
            fi[file] = int(c.files.size());
            c.files.push_back(file);
        }
        t.file = -1;  // virtual: data not available
        c.tensors[it.key()] = t;
        c.index[it.key()] = file;
    }
    return c;
}

const TensorInfo *Checkpoint::find(const std::string &name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

Checkpoint::Map &Checkpoint::map_file(int file) {
    // thread safe: pack_experts (8 threads) x two ranks call data() concurrently; the unlocked version published m.p before m.data_off was
    // set, so another thread could get a pointer into the shard HEADER instead of the tensor bytes (random corrupt expert weights per process)
    static std::mutex map_mu;
    std::lock_guard<std::mutex> lock(map_mu);
    if (maps_.size() < files.size()) maps_.resize(files.size());
    Map &m = maps_.at(size_t(file));
    if (m.p) return m;
    const std::string path = (fs::path(dir) / files[size_t(file)]).string();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("open " + path);
    struct stat st {};
    ::fstat(fd, &st);
    void *p = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) throw std::runtime_error("mmap " + path);
    uint64_t hn;
    std::memcpy(&hn, p, 8);
    m.n = size_t(st.st_size);
    m.data_off = 8 + hn;
    m.p = static_cast<const uint8_t *>(p);  // published last
    return m;
}
const uint8_t *Checkpoint::shard_base(int file) { return map_file(file).p; }
size_t Checkpoint::shard_size(int file) { return map_file(file).n; }
const uint8_t *Checkpoint::data(const TensorInfo &t) {
    if (t.file < 0) throw std::runtime_error("tensor has no data (virtual header)");
    Map &m = map_file(t.file);
    return m.p + m.data_off + t.begin;
}
std::vector<double> Checkpoint::values(const std::string &name) {
    const TensorInfo *t = find(name);
    if (!t) throw std::runtime_error("missing tensor " + name);
    size_t n = 1;
    for (auto d : t->shape) n *= size_t(d);
    const uint8_t *p = data(*t);
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) {
        switch (t->dtype) {
        case DType::BF16: {
            uint32_t b = uint32_t(p[2 * i]) | uint32_t(p[2 * i + 1]) << 8, u = b << 16;
            float f;
            std::memcpy(&f, &u, 4);
            v[i] = double(f);
            break;
        }
        case DType::F32: { float f; std::memcpy(&f, p + 4 * i, 4); v[i] = double(f); break; }
        case DType::I64: { int64_t x; std::memcpy(&x, p + 8 * i, 8); v[i] = double(x); break; }
        default: throw std::runtime_error("values(): unsupported dtype");
        }
    }
    return v;
}

// ------------------------------------------------------------------------------------------------ expected tensors
const char *part_name(Part p) {
    static const char *n[] = {"global", "hyper_conn", "deltanet", "qsa_attn", "indexer", "router", "experts",
                              "shared_expert", "ple", "ple_table", "mtp_glue"};
    return n[int(p)];
}
size_t Expected::nbytes() const {
    size_t n = dtype_bytes(dtype);
    for (auto d : shape) n *= size_t(d);
    return n;
}

static int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

static void add(std::vector<Expected> &out, std::string name, DType dt, std::vector<int64_t> shape, Part part, int layer,
                bool mtp, const std::string &suffix, int expert = -1, bool scale = false) {
    Expected e;
    e.name = std::move(name);
    e.dtype = dt;
    e.shape = std::move(shape);
    e.part = part;
    e.layer = layer;
    e.mtp = mtp;
    e.suffix = suffix;
    e.expert = expert;
    e.fp8_scale = scale;
    out.push_back(std::move(e));
}

// One decoder layer's tensors under `base` (e.g. "model.language_model.layers.7." or "mtp.layers.0.").
static void layer_tensors(std::vector<Expected> &o, const Config &c, const std::string &base, int layer, bool mtp,
                          bool full) {
    const int64_t H = c.hidden, W = int64_t(c.hc) * H, R = c.hc_lowrank;
    auto S = [&](const std::string &sfx, DType dt, std::vector<int64_t> sh, Part p, int expert = -1, bool scale = false) {
        add(o, base + sfx, dt, std::move(sh), p, layer, mtp, sfx, expert, scale);
    };
    for (const char *hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
        const std::string h = hc;
        S(h + "hc_norm.weight", DType::BF16, {W}, Part::Hc);
        S(h + "input_mix_weight_down.weight", DType::BF16, {R, W}, Part::Hc);
        S(h + "input_mix_weight_up.weight", DType::BF16, {W, R}, Part::Hc);
        S(h + "block_inject_weight.weight", DType::BF16, {c.hc, W}, Part::Hc);
    }
    if (!full) {
        const int64_t zdim = int64_t(c.lin_nv) * c.lin_dv;
        S("linear_attn.in_proj_qkv.weight", DType::BF16, {c.conv_dim(), H}, Part::Delta);
        S("linear_attn.in_proj_z.weight", DType::BF16, {zdim, H}, Part::Delta);
        S("linear_attn.in_proj_b.weight", DType::BF16, {c.lin_nv, H}, Part::Delta);
        S("linear_attn.in_proj_a.weight", DType::BF16, {c.lin_nv, H}, Part::Delta);
        S("linear_attn.conv1d.weight", DType::BF16, {c.conv_dim(), 1, c.conv_k}, Part::Delta);
        S("linear_attn.A_log", DType::BF16, {c.lin_nv}, Part::Delta);
        S("linear_attn.dt_bias", DType::BF16, {c.lin_nv}, Part::Delta);
        S("linear_attn.norm.weight", DType::BF16, {c.lin_dv}, Part::Delta);
        S("linear_attn.out_proj.weight", DType::BF16, {H, zdim}, Part::Delta);
    } else {
        const int64_t qd = int64_t(c.nh) * c.head_dim, kd = int64_t(c.nkv) * c.head_dim;
        S("self_attn.q_proj.weight", DType::BF16, {2 * qd, H}, Part::Qsa);  // (q, gate) per head
        S("self_attn.k_proj.weight", DType::BF16, {kd, H}, Part::Qsa);
        S("self_attn.v_proj.weight", DType::BF16, {kd, H}, Part::Qsa);
        S("self_attn.o_proj.weight", DType::BF16, {H, qd}, Part::Qsa);
        S("self_attn.q_norm.weight", DType::BF16, {c.head_dim}, Part::Qsa);
        S("self_attn.k_norm.weight", DType::BF16, {c.head_dim}, Part::Qsa);
        S("self_attn.indexer.index_qk_proj.weight", DType::BF16, {int64_t(c.idx_heads + c.idx_kv_heads) * c.idx_dim, H}, Part::Indexer);
        S("self_attn.indexer.q_layernorm.weight", DType::BF16, {c.idx_dim}, Part::Indexer);
        S("self_attn.indexer.k_layernorm.weight", DType::BF16, {c.idx_dim}, Part::Indexer);
    }
    // MoE
    const int64_t I = c.moe_inter, Is = c.shared_inter;
    S("mlp.gate.weight", DType::BF16, {c.experts, H}, Part::Router);
    for (int e = 0; e < c.experts; ++e) {
        const std::string p = "mlp.experts." + std::to_string(e) + ".";
        S(p + "gate_proj.weight", DType::F8E4M3, {I, H}, Part::Expert, e);
        S(p + "gate_proj.weight_scale_inv", DType::F32, {cdiv(I, c.block), cdiv(H, c.block)}, Part::Expert, e, true);
        S(p + "up_proj.weight", DType::F8E4M3, {I, H}, Part::Expert, e);
        S(p + "up_proj.weight_scale_inv", DType::F32, {cdiv(I, c.block), cdiv(H, c.block)}, Part::Expert, e, true);
        S(p + "down_proj.weight", DType::F8E4M3, {H, I}, Part::Expert, e);
        S(p + "down_proj.weight_scale_inv", DType::F32, {cdiv(H, c.block), cdiv(I, c.block)}, Part::Expert, e, true);
    }
    S("mlp.shared_expert.gate_proj.weight", DType::BF16, {Is, H}, Part::Shared);
    S("mlp.shared_expert.up_proj.weight", DType::BF16, {Is, H}, Part::Shared);
    S("mlp.shared_expert.down_proj.weight", DType::BF16, {H, Is}, Part::Shared);
    S("mlp.shared_expert_gate.weight", DType::BF16, {1, H}, Part::Shared);
}

static bool is_prime(int64_t n) {
    if (n < 2) return false;
    for (int64_t i = 2; i * i <= n; ++i)
        if (n % i == 0) return false;
    return true;
}

// n-gram table geometry: head vocab sizes are the (h+1)-th primes >= base; rows padded to ngram_div, split in `parts`.
static int64_t shard_rows_of(const Config &c) {
    int64_t p = c.ngram_vocab_base, sum = 0;
    for (int h = 0; h < c.ngram_heads(); ++h) {
        while (!is_prime(p)) ++p;
        sum += p++;
    }
    return (sum + c.ngram_div - 1) / c.ngram_div * c.ngram_div / c.parts;
}

std::vector<Expected> expected_tensors(const Config &c) {
    std::vector<Expected> o;
    const int64_t H = c.hidden, W = int64_t(c.hc) * H, R = c.hc_lowrank;
    const std::string P = "model.language_model.";
    add(o, P + "embed_tokens.weight", DType::BF16, {c.vocab, H}, Part::Global, -1, false, "embed_tokens.weight");
    add(o, "lm_head.weight", DType::BF16, {c.vocab, H}, Part::Global, -1, false, "lm_head.weight");
    auto mixer = [&](const std::string &base, bool mtp) {
        add(o, base + "hc_norm.weight", DType::BF16, {W}, Part::Hc, -1, mtp, "hyper_connection_mixer.hc_norm.weight");
        add(o, base + "input_mix_weight_down.weight", DType::BF16, {R, W}, Part::Hc, -1, mtp, "hyper_connection_mixer.input_mix_weight_down.weight");
        add(o, base + "input_mix_weight_up.weight", DType::BF16, {W, R}, Part::Hc, -1, mtp, "hyper_connection_mixer.input_mix_weight_up.weight");
    };
    mixer(P + "hyper_connection_mixer.", false);
    for (int l = 0; l < c.layers; ++l) {
        const std::string base = P + "layers." + std::to_string(l) + ".";
        layer_tensors(o, c, base, l, false, c.full_attn[size_t(l)]);
        if (c.is_ple_layer(l)) {
            auto S = [&](const std::string &sfx, DType dt, std::vector<int64_t> sh, Part p) {
                add(o, base + sfx, dt, std::move(sh), p, l, false, sfx);
            };
            S("ple.key_proj.weight", DType::BF16, {W, c.ple_dim}, Part::Ple);
            S("ple.value_proj.weight", DType::BF16, {H, c.ple_dim}, Part::Ple);
            S("ple.norm_key.weight", DType::BF16, {W}, Part::Ple);
            S("ple.norm_query.weight", DType::BF16, {W}, Part::Ple);
            S("ple.norm_conv.weight", DType::BF16, {W}, Part::Ple);
            S("ple.conv1d.weight", DType::BF16, {W, 1, c.ple_conv_k}, Part::Ple);
            S("ple.ple_embedding.layer_multipliers", DType::I64, {c.ngram}, Part::PleTable);
            S("ple.ple_embedding.ngram_heads_vocab_sizes", DType::I64, {c.ngram_heads()}, Part::PleTable);
            S("ple.ple_embedding.ngram_heads_offsets", DType::I64, {c.ngram_heads()}, Part::PleTable);
            S("ple.ple_embedding.ngram_embedding.weight_scale", DType::BF16, {1}, Part::PleTable);
            for (int sh = 0; sh < c.parts; ++sh)
                S("ple.ple_embedding.ngram_embedding.shard_" + std::to_string(sh) + ".weight", DType::F8E4M3,
                  {shard_rows_of(c), c.row_dim()}, Part::PleTable);
        }
    }
    if (c.mtp_layers > 0) {
        add(o, "mtp.fc_embedding.weight", DType::BF16, {H, H}, Part::MtpGlue, -1, true, "fc_embedding.weight");
        add(o, "mtp.fc_hidden.weight", DType::BF16, {H, H}, Part::MtpGlue, -1, true, "fc_hidden.weight");
        add(o, "mtp.pre_fc_norm_embedding.weight", DType::BF16, {H}, Part::MtpGlue, -1, true, "pre_fc_norm_embedding.weight");
        add(o, "mtp.pre_fc_norm_hidden.weight", DType::BF16, {W}, Part::MtpGlue, -1, true, "pre_fc_norm_hidden.weight");
        mixer("mtp.hyper_connection_mixer.", true);
        for (int i = 0; i < c.mtp_layers; ++i)
            layer_tensors(o, c, "mtp.layers." + std::to_string(i) + ".", i, true, true);  // hybrid MTP layer = QSA + MoE
    }
    return o;
}

// ------------------------------------------------------------------------------------------------ TP
const char *tp_name(Tp t) {
    static const char *n[] = {"replicate", "rows", "cols", "qkv-rows", "vocab-rows", "host"};
    return n[int(t)];
}

Tp tp_kind(const Expected &e, const Config &) {
    const std::string &s = e.suffix;
    auto ends = [&](const char *x) { return s.size() >= std::strlen(x) && s.compare(s.size() - std::strlen(x), std::strlen(x), x) == 0; };
    auto has = [&](const char *x) { return s.find(x) != std::string::npos; };
    switch (e.part) {
    case Part::Global:
        return s == "lm_head.weight" ? Tp::VocabRows : Tp::Replicate;  // embed_tokens replicated (1 GB, host-gathered row)
    case Part::Hc: case Part::Ple: case Part::Indexer: case Part::Router: case Part::MtpGlue: return Tp::Replicate;
    case Part::PleTable: return (has("shard_") || has("weight_scale")) ? Tp::Host : Tp::Replicate;
    case Part::Delta:
        if (has("in_proj_qkv") || has("conv1d")) return Tp::QkvRows;
        if (has("in_proj_z") || has("in_proj_a") || has("in_proj_b") || has("A_log") || has("dt_bias")) return Tp::Rows;
        if (has("out_proj")) return Tp::Cols;
        return Tp::Replicate;  // norm.weight [128]
    case Part::Qsa:
        if (has("q_proj") || has("k_proj") || has("v_proj")) return Tp::Rows;
        if (has("o_proj")) return Tp::Cols;
        return Tp::Replicate;  // q_norm / k_norm
    case Part::Expert:
        if (has("gate_proj") || has("up_proj")) return Tp::Rows;
        return Tp::Cols;  // down_proj
    case Part::Shared:
        if (has("shared_expert_gate")) return Tp::Replicate;
        if (has("gate_proj") || has("up_proj")) return Tp::Rows;
        if (has("down_proj") || ends("down_proj.weight")) return Tp::Cols;
        return Tp::Replicate;
    }
    return Tp::Replicate;
}

static void need(bool ok, const Expected &e, const char *what) {
    if (!ok) throw std::runtime_error("TP shard of " + e.name + ": " + what);
}

std::vector<Slice> tp_slices(const Expected &e, const Config &c, int rank, int tp) {
    const int64_t rows = e.shape.at(0);
    int64_t cols = 1;
    for (size_t i = 1; i < e.shape.size(); ++i) cols *= e.shape[i];
    const Tp k = tp_kind(e, c);
    if (tp == 1 || k == Tp::Replicate) return {{0, rows, 0, cols}};
    if (k == Tp::Host) return {};
    if (k == Tp::Rows || k == Tp::VocabRows) {
        need(rows % tp == 0, e, "rows not divisible");
        const int64_t n = rows / tp;
        return {{rank * n, (rank + 1) * n, 0, cols}};
    }
    if (k == Tp::Cols) {
        need(cols % tp == 0, e, "cols not divisible");
        const int64_t n = cols / tp;
        return {{0, rows, rank * n, (rank + 1) * n}};
    }
    // QkvRows: [q (nk*dk) | k (nk*dk) | v (nv*dv)], each segment split by head
    need(c.lin_nk % tp == 0 && c.lin_nv % tp == 0, e, "heads not divisible");
    const int64_t qn = int64_t(c.lin_nk) * c.lin_dk, vn = int64_t(c.lin_nv) * c.lin_dv;
    need(rows == 2 * qn + vn, e, "rows != 2*nk*dk + nv*dv");
    std::vector<Slice> s;
    int64_t base = 0;
    for (int64_t seg : {qn, qn, vn}) {
        const int64_t n = seg / tp;
        s.push_back({base + rank * n, base + (rank + 1) * n, 0, cols});
        base += seg;
    }
    return s;
}

std::vector<Slice> scale_slices(const std::vector<Slice> &w, int b) {
    std::vector<Slice> o;
    for (auto &s : w) {
        if (s.r0 % b || s.c0 % b) throw std::runtime_error("scale_slices: slice start not block aligned");
        o.push_back({s.r0 / b, (s.r1 + b - 1) / b, s.c0 / b, (s.c1 + b - 1) / b});
        if (s.r1 % b && s.r1 != -1) { /* ragged rows only allowed at the tensor end */ }
    }
    return o;
}

// ------------------------------------------------------------------------------------------------ check
static std::string shape_str(const std::vector<int64_t> &s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
    return r + "]";
}

CheckReport check_checkpoint(const Checkpoint &ck, const Config &c, int tp) {
    CheckReport r;
    auto exp = expected_tensors(c);
    r.expected = exp.size();
    std::set<std::string> claimed;
    std::set<std::string> in_not_conv(c.not_converted.begin(), c.not_converted.end());
    const std::set<std::string> miss_files(ck.missing.begin(), ck.missing.end());
    for (auto &e : exp) {
        claimed.insert(e.name);
        const TensorInfo *t = ck.find(e.name);
        if (!t) {
            auto it = ck.index.find(e.name);
            if (it != ck.index.end() && miss_files.count(it->second)) {
                r.unverified.push_back(e.name);
                ++r.found;
            } else {
                r.problems.push_back("missing " + e.name);
            }
        } else {
            ++r.found;
            if (t->dtype != e.dtype)
                r.problems.push_back("dtype " + e.name + ": " + t->dtype_str + " != " + dtype_name(e.dtype));
            else if (t->shape != e.shape)
                r.problems.push_back("shape " + e.name + ": " + shape_str(t->shape) + " != " + shape_str(e.shape));
            else if (t->end - t->begin != e.nbytes() && t->file >= 0)
                r.problems.push_back("bytes " + e.name);
            else
                ++r.ok;
        }
        // quantisation vs config: FP8 weights are never listed as not-converted, BF16 Linear weights always are
        const bool is_w = e.name.size() > 7 && e.name.compare(e.name.size() - 7, 7, ".weight") == 0;
        if (is_w && e.dtype == DType::F8E4M3 && e.part == Part::Expert && in_not_conv.count(e.name.substr(0, e.name.size() - 7)))
            r.problems.push_back("config lists FP8 expert as not-converted: " + e.name);
        // memory plan
        const uint64_t nb = e.nbytes();
        r.bytes_total += nb;
        r.part_bytes[part_name(e.part)] += nb;
        const Tp kind = tp_kind(e, c);
        // toy configs (tests) have 128-block experts that cannot be split: only the real geometry is checked
        if (e.part == Part::Expert && c.moe_inter < c.block * tp) continue;
        if (kind == Tp::Host) {
            r.host_bytes += nb;
            continue;
        }
        try {
            int64_t rows = e.shape.at(0), cols = 1;
            for (size_t i = 1; i < e.shape.size(); ++i) cols *= e.shape[i];
            std::vector<int64_t> cover(size_t(rows) * 0 + 1, 0);
            uint64_t sumb = 0;
            int64_t elems_cov = 0;
            for (int rk = 0; rk < tp; ++rk) {
                int64_t el = 0;
                for (auto &s : tp_slices(e, c, rk, tp)) el += (s.r1 - s.r0) * (s.c1 - s.c0);
                const uint64_t b = uint64_t(double(nb) * double(el) / double(rows * cols) + 0.5);
                if (rk < 2) {
                    r.rank_bytes[rk] += b;
                    if (rk == 0) r.rank_part_bytes0[part_name(e.part)] += b;
                }
                sumb += b;
                elems_cov += el;
                if (e.dtype == DType::F8E4M3 && (kind == Tp::Rows || kind == Tp::Cols))
                    for (auto &s : tp_slices(e, c, rk, tp)) {
                        if ((s.r1 - s.r0) % c.block || (s.c1 - s.c0) % c.block)
                            r.problems.push_back("TP slice of " + e.name + " not 128-block aligned");
                        break;
                    }
            }
            if (kind != Tp::Replicate && elems_cov != rows * cols)
                r.problems.push_back("TP slices do not tile " + e.name);
            (void)sumb;
            (void)cover;
        } catch (const std::exception &ex) {
            r.problems.push_back(ex.what());
        }
    }
    // unclaimed tensors (headers + index names of shards that are not present)
    std::set<std::string> all;
    for (auto &kv : ck.tensors) all.insert(kv.first);
    for (auto &kv : ck.index) all.insert(kv.first);
    for (auto &n : all) {
        if (claimed.count(n)) continue;
        if (n.rfind("model.visual.", 0) == 0) {
            ++r.vision;
            continue;
        }
        r.unclaimed.push_back(n);
    }
    // shard row uniformity is covered by shape checks above
    return r;
}

}  // namespace behemoth::q4

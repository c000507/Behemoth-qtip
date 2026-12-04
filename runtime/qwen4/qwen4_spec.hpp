#pragma once
// Qwen4-35B-A3B (qwen4_moe) host-side spec: config.json parse, the complete expected tensor list of the checkpoint
// (names, dtypes, shapes), a minimal safetensors shard reader, and the TP sharding rules for every tensor.
// Pure CPU, no GPU/HIP dependency. See docs/QWEN4_HOST.md.
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace behemoth::q4 {

struct Config {
    // trunk
    int hidden = 0, vocab = 0, layers = 0;
    std::vector<bool> full_attn;  // per layer: QSA (full_attention) vs gated DeltaNet
    int hc = 4, hc_lowrank = 256;
    double eps = 1e-6;
    // DeltaNet
    int lin_nk = 0, lin_nv = 0, lin_dk = 0, lin_dv = 0, conv_k = 4;
    // QSA
    int nh = 0, nkv = 0, head_dim = 0;
    double rotary_factor = 0.25, rope_theta = 1e7;
    int idx_heads = 0, idx_kv_heads = 0, idx_dim = 0, idx_budget = 0, idx_ratio = 0;
    // MoE
    int experts = 0, topk = 0, moe_inter = 0, shared_inter = 0;
    // PLE / n-gram
    std::vector<int> ple_layers_1based;  // config ple_layer_ids (1-based!) -> layer index = id - 1
    int ple_dim = 0, ple_conv_k = 4, ngram = 3, heads_per_ngram = 8, parts = 128;
    int64_t ngram_vocab_base = 0, ngram_div = 512, seed = 1234;
    int eos = 0;
    // MTP
    int mtp_layers = 0;
    bool mtp_dedicated_embeddings = false;
    // quantisation
    int block = 128;
    std::vector<std::string> not_converted;  // quantization_config.modules_to_not_convert
    bool fp8 = false;
    bool has_text_config = false;

    int ple_layer(size_t k) const { return ple_layers_1based.at(k) - 1; }
    bool is_ple_layer(int l) const;
    int ngram_heads() const { return (ngram - 1) * heads_per_ngram; }
    int row_dim() const { return ple_dim / ngram_heads(); }  // table row width (elements)
    int conv_dim() const { return 2 * lin_nk * lin_dk + lin_nv * lin_dv; }
    int num_full() const;

    static Config load(const std::string &model_dir);  // config.json (text_config nested or flat)
};

enum class DType { BF16, F32, I64, F8E4M3, F16, U8, Other };
const char *dtype_name(DType);
DType dtype_from(const std::string &);
size_t dtype_bytes(DType);

struct TensorInfo {
    DType dtype = DType::Other;
    std::string dtype_str;
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;  // byte offsets inside the data section
    int file = -1;                // index into Checkpoint::files (-1: header only / virtual)
    size_t nbytes() const { return size_t(end - begin); }
};

// Minimal safetensors checkpoint: model.safetensors.index.json (or one model.safetensors) + shard headers.
class Checkpoint {
  public:
    // Reads headers of every shard that exists. `missing` lists indexed shards whose file is absent.
    static Checkpoint open(const std::string &dir);
    // Virtual headers (name -> dtype/shape/file) from a JSON file written by a header dump ({name:{dtype,shape,file,off}}).
    static Checkpoint from_headers_json(const std::string &dir, const std::string &headers_json);

    std::string dir;
    std::vector<std::string> files;
    std::vector<std::string> missing;
    std::map<std::string, TensorInfo> tensors;
    std::map<std::string, std::string> index;  // weight_map (empty for a single file)

    const TensorInfo *find(const std::string &name) const;
    // Read-only mapping of a shard (cached, lives as long as the Checkpoint). nullptr if the file does not exist.
    const uint8_t *shard_base(int file);  // start of the file
    size_t shard_size(int file);
    const uint8_t *data(const TensorInfo &t);  // tensor bytes (maps the shard)
    // Whole small tensor as host values (BF16/F32/I64/F8 converted to double).
    std::vector<double> values(const std::string &name);

  private:
    struct Map {
        const uint8_t *p = nullptr;
        size_t n = 0;
        uint64_t data_off = 0;
    };
    std::vector<Map> maps_;
    Map &map_file(int file);
};

// ------------------------------------------------------------------------------------------------ expected tensors
enum class Part {
    Global,   // embed_tokens, lm_head, final hc mixer
    Hc,       // hyper connection (attn / mlp / mixer)
    Delta,    // gated DeltaNet
    Qsa,      // attention
    Indexer,  // QSA indexer
    Router,   // mlp.gate
    Expert,   // routed expert weight / scale
    Shared,   // shared expert (+ gate)
    Ple,      // PLE projections / norms / conv
    PleTable, // n-gram table shards / scale / hash constants
    MtpGlue,  // fc_embedding, fc_hidden, pre_fc norms
};
const char *part_name(Part);

struct Expected {
    std::string name;
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;
    Part part = Part::Global;
    int layer = -1;      // trunk layer index, -1 global, 1000+i for MTP layer i... (see mtp)
    bool mtp = false;
    int expert = -1;
    std::string suffix;  // name without "model.language_model.layers.N." / "mtp.layers.N." prefix (rule key)
    bool fp8_scale = false;  // *_scale_inv companion of an FP8 weight
    size_t nbytes() const;
};

// Every non-vision tensor of the checkpoint (64,028 for the real model).
std::vector<Expected> expected_tensors(const Config &);

// ------------------------------------------------------------------------------------------------ TP sharding
enum class Tp {
    Replicate,  // whole tensor on every rank
    Rows,       // split dim 0 into `tp` equal contiguous parts
    Cols,       // split dim 1 into `tp` equal contiguous parts
    QkvRows,    // DeltaNet in_proj_qkv / conv1d: rows = [q | k | v], each segment split by head across ranks
    VocabRows,  // lm_head: dim 0 split in `tp` parts (vocab shard, logits all-gathered / top-k merged)
    Host,       // host-resident (n-gram table), not on any GPU
};
struct Slice {
    int64_t r0, r1, c0, c1;  // [r0,r1) x [c0,c1) in the 2-D view (dim 0 x rest); 1-D tensors: rows only
};
Tp tp_kind(const Expected &, const Config &);
// The slices (in order, concatenated along dim 0 / dim 1 respectively) that rank `rank` of `tp` holds.
std::vector<Slice> tp_slices(const Expected &, const Config &, int rank, int tp);
// Scale-tensor slices of an FP8 weight slice (block units); requires block alignment.
std::vector<Slice> scale_slices(const std::vector<Slice> &w, int block);
const char *tp_name(Tp);

// ------------------------------------------------------------------------------------------------ checks
struct CheckReport {
    size_t expected = 0, found = 0, ok = 0;
    std::vector<std::string> problems;   // missing / wrong dtype / wrong shape / bad scale shape
    std::vector<std::string> unclaimed;  // tensors in the checkpoint that no rule claims (vision excluded)
    size_t vision = 0;
    std::vector<std::string> unverified;  // expected tensors whose shard file is not present (index only)
    uint64_t bytes_total = 0;
    uint64_t rank_bytes[2] = {0, 0};  // TP2 GPU bytes per rank (n-gram table excluded -> host)
    uint64_t host_bytes = 0;
    std::map<std::string, uint64_t> part_bytes;  // by Part name (full tensors)
    std::map<std::string, uint64_t> rank_part_bytes0;  // rank 0, by Part name
};
// tp: sharding used for the memory plan + coverage check (shards must tile each tensor exactly once and be block aligned).
CheckReport check_checkpoint(const Checkpoint &, const Config &, int tp = 2);

}  // namespace behemoth::q4

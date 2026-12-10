// Host test of glm_model.cpp (the GLM-5.3 Neuron runtime) on the fake Neuron runtime (fake_nrt/): the real runtime code
// (bucket selection, launch plan, residual ping-pong, page tables, KDA state slots with LRU spill / restore, head
// readback) against fake graphs whose outputs say exactly which launches ran on which buffers and which state / pages
// they saw (fake_nrt.cpp). Builds a small prepared directory and NEFF directory per case in a temporary directory.
//   neuron/cpp/host_test.sh builds and runs it (glm_model_test).
#include "neuron_model.hpp"
#include "fake_nrt/fake_nrt.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {
int failures = 0, checks = 0;
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        ++checks;                                                                                                      \
        if (!(x)) {                                                                                                    \
            ++failures;                                                                                                \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #x "\n";                                      \
        }                                                                                                              \
    } while (0)

constexpr int HIDDEN = 8, STREAMS = 2, VOCAB = 16, TP = 2, ROW = HIDDEN * STREAMS;

struct LayerKind {
    std::string attn, mlp;
};
struct GraphSpec {
    std::string kind; // kda | mla | dense | moe | layer_<attn>_<mlp> | head
    int R = 1, Q = 1, P = 1, T = 1, S = 1;
};
struct Fixture {
    fs::path root, model, neffs;
    std::vector<LayerKind> layers;
    int pages = 33, slots = 5;
    json geometry, meta_extra = json::object(), prepared_extra = json::object();
};

json geometry() {
    return {{"arch", "glm5_next"}, {"hidden", HIDDEN}, {"streams", STREAMS}, {"intermediate", 32}, {"vocab", VOCAB}, {"layers", 0},
            {"heads", 2}, {"linear_heads", 2}, {"linear_dim", 4}, {"kv_rank", 4}, {"q_rank", 4}, {"experts", 4},
            {"expert_intermediate", 8}, {"tp", TP}, {"ep", TP}, {"page", 16},
            {"constants", {{"index_topk", 2048}, {"index_kpool", 4}, {"routed_scaling_factor", 2.5}, {"rms_norm_eps", 1e-5},
                           {"norm_topk_prob", true}, {"swiglu_limit", 10.0}}}};
}
float layer_weight(int l, bool mlp) { return std::ldexp(1.f, 2 * l + (mlp ? 1 : 0)); }

uint16_t bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t(u >> 16);
}
json write_bin(const fs::path &p, const std::vector<std::pair<std::string, std::vector<uint8_t>>> &tensors, const std::string &dtype,
               std::vector<std::vector<int>> shapes) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    json entries = json::array();
    size_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto &[name, bytes] = tensors[i];
        f.write(reinterpret_cast<const char *>(bytes.data()), std::streamsize(bytes.size()));
        entries.push_back({{"name", name}, {"dtype", dtype}, {"shape", shapes[i]}, {"offset", off}, {"bytes", bytes.size()}});
        off += bytes.size();
    }
    return entries;
}
std::vector<uint8_t> f32bytes(float v) {
    std::vector<uint8_t> b(4);
    std::memcpy(b.data(), &v, 4);
    return b;
}

// The prepared directory: embed (token id in element 3), per-rank head (norm, w) and layer files (attn.w, mlp.w).
void write_model(Fixture &fx) {
    fs::create_directories(fx.model);
    json files;
    std::vector<uint8_t> emb(size_t(VOCAB) * HIDDEN * 2, 0);
    for (int t = 0; t < VOCAB; ++t) {
        const uint16_t b = bf16(float(t));
        std::memcpy(emb.data() + (size_t(t) * HIDDEN + 3) * 2, &b, 2);
    }
    files["embed.bin"] = write_bin(fx.model / "embed.bin", {{"embed", emb}}, "bf16", {{VOCAB, HIDDEN}});
    for (int r = 0; r < TP; ++r) {
        files["r" + std::to_string(r) + "/head.bin"] =
            write_bin(fx.model / ("r" + std::to_string(r)) / "head.bin", {{"norm", f32bytes(1)}, {"w", f32bytes(1)}}, "f32", {{1}, {1}});
        for (size_t l = 0; l < fx.layers.size(); ++l) {
            char name[32];
            std::snprintf(name, sizeof name, "r%d/L%03zu.bin", r, l);
            files[name] = write_bin(fx.model / name, {{"attn.w", f32bytes(layer_weight(int(l), false))}, {"mlp.w", f32bytes(layer_weight(int(l), true))}},
                                    "f32", {{1}, {1}});
        }
    }
    json kinds = json::array();
    for (const auto &k : fx.layers)
        kinds.push_back({{"attn", k.attn}, {"mlp", k.mlp}});
    json prepared = {{"format", "glm53-neuron-prepared"}, {"version", 1}, {"geometry", fx.geometry}, {"weights", "fp8"}, {"layers", kinds},
                     {"eos", {VOCAB - 1}}, {"max_context", 4096}, {"files", files}};
    prepared.update(fx.prepared_extra);
    std::ofstream(fx.model / "prepared.json") << prepared.dump();
}

std::vector<std::string> step_inputs(const std::string &part) {
    if (part == "kda") return {"x", "pos", "slot"};
    if (part == "mla") return {"x", "pos", "wslot", "table"};
    return {"x"};
}
void write_graph(Fixture &fx, const GraphSpec &g, int index) {
    const fs::path dir = fx.neffs / ("g" + std::to_string(index) + "_" + g.kind);
    fs::create_directories(dir);
    json meta, fake;
    std::vector<std::string> inputs, states;
    std::vector<size_t> sizes;
    auto size_of = [&](const std::string &n, int T, int R, int P, int S) -> size_t {
        if (n == "x") return size_t(T) * ROW * 4;
        if (n == "pos" || n == "wslot") return size_t(T) * 8;
        if (n == "slot") return size_t(R) * 8;
        if (n == "table") return size_t(R) * size_t(P) * 8;
        if (n == "rows") return size_t(S) * 8;
        if (n == "kstate") return size_t(fx.slots) * 16;
        if (n == "lat") return size_t(fx.pages) * 16 * 4;
        return 4; // weights: one f32
    };
    if (g.kind == "head") {
        inputs = {"x", "rows", "norm", "w"};
        meta = {{"kind", "glm_head"}, {"T", g.T}, {"S", g.S}};
        for (const auto &n : inputs)
            sizes.push_back(size_of(n, g.T, 0, 0, g.S));
    } else {
        std::vector<std::string> parts;
        if (g.kind.rfind("layer_", 0) == 0) {
            const size_t us = g.kind.find('_', 6);
            parts = {g.kind.substr(6, us - 6), g.kind.substr(us + 1)};
        } else
            parts = {g.kind};
        for (const auto &p : parts)
            for (const auto &n : step_inputs(p))
                if (std::find(inputs.begin(), inputs.end(), n) == inputs.end())
                    inputs.push_back(n);
        if (parts.size() == 1)
            inputs.push_back("w");
        else {
            inputs.push_back("a.w");
            inputs.push_back("m.w");
        }
        if (parts[0] == "kda") states = {"kstate"};
        if (parts[0] == "mla") states = {"lat"};
        for (const auto &n : inputs)
            sizes.push_back(size_of(n, g.R * g.Q, g.R, g.P, 0));
        for (const auto &n : states)
            sizes.push_back(size_of(n, 0, 0, 0, 0));
        meta = {{"kind", "glm_" + g.kind}, {"R", g.R}, {"Q", g.Q}, {"P", g.P}, {"pages", fx.pages}, {"slots", fx.slots}};
    }
    meta["inputs"] = inputs;
    meta["states"] = states;
    meta["geometry"] = fx.geometry;
    meta.update(fx.meta_extra);
    fake = {{"fake_glm", g.kind}, {"inputs", inputs}, {"states", states}, {"sizes", sizes}, {"R", g.R}, {"Q", g.Q}, {"P", g.P},
            {"S", g.S}, {"streams", STREAMS}, {"hidden", HIDDEN}, {"vocab_shard", (VOCAB + TP - 1) / TP}};
    std::ofstream(dir / "meta.json") << meta.dump();
    std::ofstream(dir / "graph.neff") << fake.dump();
}

Fixture make_fixture(const std::string &name, std::vector<LayerKind> layers, const std::vector<GraphSpec> &graphs, int slots = 5,
                     json meta_extra = json::object(), json prepared_extra = json::object()) {
    Fixture fx;
    static int counter = 0;
    fx.root = fs::temp_directory_path() / ("glm_model_test_" + std::to_string(getpid()) + "_" + std::to_string(counter++) + "_" + name);
    fx.model = fx.root / "model";
    fx.neffs = fx.root / "neffs";
    fx.layers = std::move(layers);
    fx.slots = slots;
    fx.geometry = geometry();
    fx.geometry["layers"] = int(fx.layers.size());
    fx.meta_extra = std::move(meta_extra);
    fx.prepared_extra = std::move(prepared_extra);
    write_model(fx);
    int i = 0;
    for (const auto &g : graphs)
        write_graph(fx, g, i++);
    return fx;
}
void cleanup(const Fixture &fx) {
    std::error_code ec;
    if (!fx.root.empty() && fx.root.filename().string().rfind("glm_model_test_", 0) == 0)
        fs::remove_all(fx.root, ec);
}

// graph sets: decode buckets R x P, prefill Q x P, heads for every T with S up to T
std::vector<GraphSpec> buckets(const std::vector<std::string> &kinds, std::vector<int> decode_R, std::vector<int> prefill_Q, std::vector<int> Ps) {
    std::vector<GraphSpec> v;
    std::vector<int> Ts;
    for (const auto &k : kinds) {
        for (int R : decode_R)
            for (int P : Ps)
                v.push_back({k, R, 1, P});
        for (int Q : prefill_Q)
            for (int P : Ps)
                v.push_back({k, 1, Q, P});
    }
    for (int R : decode_R) Ts.push_back(R);
    for (int Q : prefill_Q) Ts.push_back(Q);
    for (int T : Ts)
        for (int S = 1; S <= T; ++S)
            v.push_back({"head", 0, 0, 0, T, S});
    return v;
}

// ---- driver: sequences with their own page lists, a host-side history, InferenceBatch construction ----------------
struct Seq {
    std::vector<int> pages; // physical pages (non-trivial order), pages[0] identifies the sequence
    std::vector<int> history;
};
struct Part {
    Seq *seq;
    std::vector<int> tokens;
    std::vector<bool> sample; // per token (default: the last one)
};
struct Model {
    std::unique_ptr<neuron::Backend> b;
    float total_weight = 0;
    bool kda = false, mla = false; // the model has such layers (else the fake graphs leave x[1], x[4] / x[2] at 0)
};
Model open(const Fixture &fx) {
    neuron::ModelOptions o;
    o.model = fx.model;
    o.neff_dir = fx.neffs;
    o.verbose = false;
    Model m{neuron::make_glm_backend(o), 0.f};
    for (size_t l = 0; l < fx.layers.size(); ++l) {
        m.total_weight += layer_weight(int(l), false) + layer_weight(int(l), true);
        m.kda |= fx.layers[l].attn == "kda";
        m.mla |= fx.layers[l].attn == "mla";
    }
    return m;
}
// Runs one step; returns per sampled token: the 5 logits, and appends the tokens to each sequence's history.
std::vector<std::vector<float>> step(Model &m, std::vector<Part> parts) {
    behemoth::InferenceBatch b;
    auto &l = b.layout;
    int stride = 0;
    for (auto &p : parts)
        stride = std::max(stride, int(p.seq->pages.size()));
    l.table_stride = stride;
    l.query_offsets = {0};
    for (auto &p : parts) {
        const int start = int(p.seq->history.size());
        if (p.sample.empty()) {
            p.sample.assign(p.tokens.size(), false);
            p.sample.back() = true;
        }
        for (size_t i = 0; i < p.tokens.size(); ++i) {
            if (p.sample[i])
                b.sample_rows.push_back(int(b.tokens.size()));
            b.tokens.push_back(p.tokens[i]);
            l.positions.push_back(start + int(i));
        }
        l.query_offsets.push_back(int(b.tokens.size()));
        l.lengths.push_back(start + int(p.tokens.size()));
        for (int j = 0; j < stride; ++j)
            l.page_table.push_back(j < int(p.seq->pages.size()) ? p.seq->pages[size_t(j)] : -1);
    }
    auto logits = m.b->forward(b);
    std::vector<std::vector<float>> out;
    for (size_t s = 0; s < b.sample_rows.size(); ++s)
        out.emplace_back(logits.begin() + std::ptrdiff_t(s * VOCAB), logits.begin() + std::ptrdiff_t(s * VOCAB + 5));
    for (auto &p : parts)
        p.seq->history.insert(p.seq->history.end(), p.tokens.begin(), p.tokens.end());
    return out;
}
// what the fake graphs produce for the token at position p of a sequence whose history (after the step) is h
std::vector<float> expect(const Model &m, const std::vector<int> &h, size_t p) {
    float sum = 0;
    for (size_t i = 0; i <= p; ++i)
        sum += float(h[i]);
    return {m.total_weight, m.kda ? sum : 0.f, m.mla ? sum : 0.f, float(h[p]), m.kda ? float(p + 1) : 0.f};
}
bool same(const std::vector<float> &a, const std::vector<float> &b, const char *what) {
    if (a == b)
        return true;
    std::cerr << "  " << what << ": got [";
    for (float v : a) std::cerr << v << " ";
    std::cerr << "] want [";
    for (float v : b) std::cerr << v << " ";
    std::cerr << "]\n";
    return false;
}

// A prompt in prefill chunks, then `decode` single-token steps; every sampled logit row checked.
void prompt_and_decode(Model &m, Seq &s, std::vector<int> prompt, int decode, const char *what) {
    auto r = step(m, {{&s, prompt, {}}});
    CHECK(r.size() == 1 && same(r[0], expect(m, s.history, s.history.size() - 1), what));
    for (int i = 0; i < decode; ++i) {
        const int tok = 1 + (int(s.history.size()) * 7) % (VOCAB - 2);
        r = step(m, {{&s, {tok}, {}}});
        CHECK(r.size() == 1 && same(r[0], expect(m, s.history, s.history.size() - 1), what));
    }
}

// launches of a fake graph kind since the last fake_nrt::reset() (every rank executes each launch)
int launches(const std::string &kind) { return fake_nrt::stats().executions[kind] / TP; }

// ---- cases -------------------------------------------------------------------------------------------------------
void sub_block_mode() {
    // 4 layers, sub-block NEFFs only (2 launches per layer), non-trivial pages
    auto fx = make_fixture("sub", {{"kda", "dense"}, {"mla", "moe"}, {"kda", "moe"}, {"mla", "dense"}},
                           buckets({"kda", "mla", "dense", "moe"}, {1, 2}, {4}, {2, 4}));
    auto m = open(fx);
    Seq a{{17, 3, 29, 8}, {}};
    prompt_and_decode(m, a, {5, 9, 2, 11, 4, 6}, 30, "sub-block mode");
    cleanup(fx);
}

void fused_parity() {
    // fused layer NEFFs: one launch per layer, so an odd layer count leaves the final residual in buffer 1
    for (int n : {3, 4, 1}) {
        std::vector<LayerKind> layers;
        for (int l = 0; l < n; ++l)
            layers.push_back({l % 2 ? "mla" : "kda", "dense"});
        auto fx = make_fixture("fused" + std::to_string(n), layers, buckets({"layer_kda_dense", "layer_mla_dense"}, {1, 2}, {4}, {2, 4}));
        auto m = open(fx);
        Seq a{{12, 5, 20}, {}};
        fake_nrt::reset();
        prompt_and_decode(m, a, {7, 3, 9, 1, 2}, 6, ("fused layers, " + std::to_string(n) + " layers").c_str());
        CHECK(launches("kda") == 0 && launches("layer_kda_dense") == (n + 1) / 2 * 8);
        cleanup(fx);
    }
    // a mixed plan: layer 0 fused, layer 1 (mla + moe) has no fused NEFF -> 3 launches per step
    auto fx = make_fixture("mixed", {{"kda", "dense"}, {"mla", "moe"}}, buckets({"layer_kda_dense", "mla", "moe"}, {1, 2}, {4}, {2, 4}));
    auto m = open(fx);
    Seq a{{9, 4, 1}, {}};
    prompt_and_decode(m, a, {2, 4, 6, 8, 10, 12}, 5, "mixed fused / sub-block plan");
    cleanup(fx);
    // NEURON_LAYERS=3 on a 4-layer fused model (reduced runs)
    auto fy = make_fixture("fused_env", {{"kda", "dense"}, {"mla", "dense"}, {"kda", "dense"}, {"mla", "dense"}},
                           buckets({"layer_kda_dense", "layer_mla_dense"}, {1}, {4}, {2}));
    setenv("NEURON_LAYERS", "3", 1);
    auto m3 = open(fy);
    unsetenv("NEURON_LAYERS");
    m3.total_weight = 0;
    for (int l = 0; l < 3; ++l)
        m3.total_weight += layer_weight(l, false) + layer_weight(l, true);
    Seq b{{3, 7}, {}};
    prompt_and_decode(m3, b, {1, 5, 3}, 3, "NEURON_LAYERS=3 of 4, fused");
    cleanup(fy);
}

void slots_pages_spill() {
    // 3 sequences decoding as rows of shared steps on 2 usable KDA slots: LRU spill / restore every step; pages
    // interleaved between the sequences (not seq * pages_per_seq + i)
    auto fx = make_fixture("spill", {{"kda", "dense"}, {"mla", "dense"}}, buckets({"kda", "mla", "dense"}, {1, 2}, {4}, {2, 4}), 3);
    auto m = open(fx);
    Seq a{{21, 4, 30, 12}, {}}, b{{6, 27, 1, 15}, {}}, c{{9, 2, 24, 31}, {}};
    for (Seq *s : {&a, &b, &c}) {
        auto r = step(m, {{s, {3, 1 + int(s->pages[0] % 7), 8}, {}}});
        CHECK(r.size() == 1 && same(r[0], expect(m, s->history, s->history.size() - 1), "spill prefill"));
    }
    fake_nrt::reset();
    for (int i = 0; i < 25; ++i) {
        // two rows per step (max_decode_rows = min(R 2, slots - 1 = 2)), rotating which sequence waits
        Seq *x = i % 3 == 0 ? &a : i % 3 == 1 ? &b : &c, *y = i % 3 == 0 ? &b : i % 3 == 1 ? &c : &a;
        const int tx = 1 + (i * 5) % 13, ty = 2 + (i * 3) % 11;
        auto r = step(m, {{x, {tx}, {}}, {y, {ty}, {}}});
        CHECK(r.size() == 2 && same(r[0], expect(m, x->history, x->history.size() - 1), "spill row 0") &&
              same(r[1], expect(m, y->history, y->history.size() - 1), "spill row 1"));
    }
    const auto prof = m.b->last_profile();
    CHECK(prof.at("kda_spills").get<int>() > 10 && prof.at("kda_restores").get<int>() > 10);
    CHECK(launches("kda") == 25); // one launch per step: both rows in one R=2 bucket
    CHECK(m.b->max_decode_rows() == 2);
    cleanup(fx);
}

void state_drop() {
    // finished sequences free their slot and host spill (engine: state_drop on retire, drop_finished_state() = true)
    auto fx = make_fixture("drop", {{"kda", "dense"}, {"mla", "dense"}}, buckets({"kda", "mla", "dense"}, {1, 2}, {4}, {2, 4}), 3);
    auto m = open(fx);
    CHECK(m.b->drop_finished_state());
    Seq a{{21, 4, 30}, {}}, b{{6, 27, 1}, {}}, c{{9, 2, 24}, {}};
    for (Seq *s : {&a, &b, &c}) // 3 sequences, 2 slots: a is spilled when c arrives
        step(m, {{s, {2, 4, 6}, {}}});
    auto p = m.b->last_profile();
    CHECK(p.at("kda_live") == 2 && p.at("kda_spilled") == 1 && p.at("kda_spilled_bytes").get<size_t>() > 0);
    m.b->state_drop(a.pages[0]); // a (spilled) ends
    p = m.b->last_profile();
    CHECK(p.at("kda_live") == 2 && p.at("kda_spilled") == 0 && p.at("kda_spilled_bytes") == 0);
    m.b->state_drop(b.pages[0]); // b (resident) ends: its slot is free again
    p = m.b->last_profile();
    CHECK(p.at("kda_live") == 1 && p.at("kda_spilled") == 0 && p.at("kda_drops") == 2);
    const int spills = p.at("kda_spills");
    Seq d{{a.pages[0], 13, 19}, {}}; // a new sequence on a's old first page, and c continues: no spill needed
    auto r = step(m, {{&d, {5, 3, 1, 7}, {}}});
    CHECK(r.size() == 1 && same(r[0], expect(m, d.history, 3), "new sequence on a dropped first page"));
    r = step(m, {{&c, {8}, {}}, {&d, {9}, {}}});
    CHECK(r.size() == 2 && same(r[0], expect(m, c.history, c.history.size() - 1), "c after drops") &&
          same(r[1], expect(m, d.history, d.history.size() - 1), "d after drops"));
    CHECK(m.b->last_profile().at("kda_spills") == spills && m.b->last_profile().at("kda_live") == 2);
    // a dropped sequence cannot continue (its state is gone): loud error, not a silently zeroed state
    bool threw = false;
    try {
        step(m, {{&b, {1}, {}}});
    } catch (const std::exception &e) {
        threw = std::string(e.what()).find("no KDA state") != std::string::npos;
    }
    CHECK(threw);
    cleanup(fx);
}

void mid_chunk_rows() {
    // prompt logits: sampled rows inside a prefill chunk (not only its last token), across chunks and with padding
    auto fx = make_fixture("rows", {{"kda", "dense"}, {"mla", "dense"}}, buckets({"kda", "mla", "dense"}, {1}, {4}, {2}));
    auto m = open(fx);
    Seq a{{8, 3}, {}};
    const std::vector<int> prompt{4, 7, 1, 9, 2, 6};
    std::vector<bool> sample{true, false, true, true, false, true}; // chunk 0: rows 0, 2, 3; chunk 1 (padded): row 1
    auto r = step(m, {{&a, prompt, sample}});
    CHECK(r.size() == 4);
    size_t k = 0;
    for (size_t i = 0; i < prompt.size(); ++i)
        if (sample[i] && k < r.size())
            CHECK(same(r[k++], expect(m, a.history, i), "sampled prefill row"));
    // every row of a chunk
    Seq b{{5, 11}, {}};
    r = step(m, {{&b, {3, 3, 5, 1}, {true, true, true, true}}});
    CHECK(r.size() == 4);
    for (size_t i = 0; i < r.size(); ++i)
        CHECK(same(r[i], expect(m, b.history, i), "every chunk row"));
    cleanup(fx);
    // head NEFFs for one row only (S = 1): two sampled rows in a chunk fail loudly instead of returning stale logits
    std::vector<GraphSpec> one;
    for (const auto &g : buckets({"kda", "mla", "dense"}, {1}, {4}, {2}))
        if (g.kind != "head" || g.S == 1)
            one.push_back(g);
    auto fy = make_fixture("rows1", {{"kda", "dense"}, {"mla", "dense"}}, one);
    auto m1 = open(fy);
    Seq c{{2, 9}, {}};
    bool threw = false;
    try {
        step(m1, {{&c, {1, 2, 3}, {false, true, true}}});
    } catch (const std::exception &e) {
        threw = std::string(e.what()).find("no head NEFF for 2 rows") != std::string::npos;
    }
    CHECK(threw);
    cleanup(fy);
}

void trace_constants() {
    const std::vector<LayerKind> layers{{"kda", "dense"}, {"mla", "dense"}};
    const auto graphs = buckets({"kda", "mla", "dense"}, {1}, {4}, {2});
    auto geo = [&](auto change) {
        json g = geometry();
        g["layers"] = int(layers.size());
        change(g);
        return json{{"geometry", g}};
    };
    auto opens = [&](const char *name, json meta_extra, json prepared_extra, std::string *error) {
        auto fx = make_fixture(name, layers, graphs, 5, meta_extra, prepared_extra);
        bool ok = true;
        try {
            auto m = open(fx);
            Seq a{{4, 1}, {}};
            prompt_and_decode(m, a, {3, 2}, 1, name);
        } catch (const std::exception &e) {
            ok = false;
            if (error) *error = e.what();
        }
        cleanup(fx);
        return ok;
    };
    std::string error;
    CHECK(opens("same constants", json::object(), json::object(), nullptr));
    // a NEFF traced with another index_topk / routed_scaling_factor (same shapes): refused, naming the constant
    CHECK(!opens("topk differs", geo([](json &g) { g["constants"]["index_topk"] = 512; }), json::object(), &error) &&
          error.find("index_topk 512") != std::string::npos && error.find("2048") != std::string::npos);
    CHECK(!opens("scale differs", geo([](json &g) { g["constants"]["routed_scaling_factor"] = 1.0; }), json::object(), &error) &&
          error.find("routed_scaling_factor") != std::string::npos);
    CHECK(!opens("extra constant", geo([](json &g) { g["constants"]["new_knob"] = 1; }), json::object(), &error) &&
          error.find("new_knob") != std::string::npos);
    // directories from before the constants were recorded: loaded (with a warning on stderr)
    CHECK(opens("old prepared", json::object(), geo([](json &g) { g.erase("constants"); }), nullptr));
    CHECK(opens("old NEFFs", geo([](json &g) { g.erase("constants"); }), json::object(), nullptr));
}

void bucket_selection() {
    // decode R buckets 1 and 4 (no 2 or 3): 3 rows run as one R=4 launch padded with the scratch slot / page; P picks
    // the smallest table covering the longest row; a 9-token prompt with chunk buckets 4 and 8 runs as 8 + 1 (Q=4 padded)
    auto fx = make_fixture("buckets", {{"kda", "dense"}, {"mla", "dense"}}, buckets({"kda", "mla", "dense"}, {1, 4}, {4, 8}, {1, 2, 4}), 6);
    auto m = open(fx);
    Seq a{{5, 7, 2, 30}, {}}, b{{11, 13, 19, 23}, {}}, c{{14, 22, 26, 28}, {}};
    fake_nrt::reset();
    auto r = step(m, {{&a, {1, 2, 3, 4, 5, 6, 7, 8, 9}, {}}});
    CHECK(r.size() == 1 && same(r[0], expect(m, a.history, 8), "prefill 8 + 1"));
    CHECK(launches("kda") == 2 && launches("head") == 1);
    step(m, {{&b, {4, 4}, {}}});
    // c: 20 tokens -> 2 pages; the decode step must use a P >= 2 table (the fake mla throws on a too-small table)
    step(m, {{&c, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 1, 2, 3, 4, 5, 6}, {}}});
    fake_nrt::reset();
    r = step(m, {{&a, {3}, {}}, {&b, {5}, {}}, {&c, {7}, {}}});
    CHECK(r.size() == 3 && same(r[0], expect(m, a.history, a.history.size() - 1), "R=4 row a") &&
          same(r[1], expect(m, b.history, b.history.size() - 1), "R=4 row b") && same(r[2], expect(m, c.history, c.history.size() - 1), "R=4 row c"));
    CHECK(launches("kda") == 1 && launches("mla") == 1 && launches("head") == 1);
    CHECK(m.b->decode_bucket_pages(3) == 4 && m.b->decode_bucket_pages(1) == 1 && m.b->decode_bucket_pages(5) == 0);
    CHECK(m.b->max_context() == 4 * 16);
    cleanup(fx);
}
} // namespace

int main() {
    const std::vector<std::pair<const char *, void (*)()>> cases = {
        {"sub-block mode", sub_block_mode}, {"fused NEFFs: residual parity", fused_parity}, {"slots / pages / spill", slots_pages_spill}, {"bucket selection", bucket_selection}, {"state_drop", state_drop}, {"sampled rows inside a prefill chunk", mid_chunk_rows},
        {"trace-time constants", trace_constants}};
    for (const auto &[name, fn] : cases) {
        const int before = failures;
        try {
            fn();
        } catch (const std::exception &e) {
            ++failures;
            std::cerr << "FAIL " << name << ": exception " << e.what() << "\n";
        }
        std::cerr << (failures == before ? "ok   " : "FAIL ") << name << "\n";
    }
    if (failures) {
        std::cerr << "FAILED glm_model: " << failures << " of " << checks << " checks\n";
        return 1;
    }
    std::cerr << "PASS glm_model: " << checks << " checks\n";
    return 0;
}

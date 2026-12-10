// Host-only stand-in for the Neuron runtime (nrt.h in this directory) with fake GLM graphs, for glm_model_test.cpp.
//
// A fake "NEFF" (graph.neff) is JSON: {"fake_glm": kind, "inputs": [...], "states": [...], "sizes": [bytes of every
// input, states last], "R", "Q", "P", "streams", "hidden", "vocab_shard", "S"}. Tensors are host buffers. Execution is
// a checkable function of the inputs (x: f32 [T][streams * hidden], only stream 0 elements 0..4 are used):
//   attention / MLP sub-block: x[t][0] += w (the layer's weight "w" / "a.w" / "m.w", a distinct power of two per layer
//                              and sub-block, so x[0] at the head says exactly which launches ran, in which buffer)
//   kda: per row r (state slot slot[r], state f32 [slots][4]): zeroed when the row's first token is at position 0;
//        every token with pos >= 0 adds its token id (x[t][3], from the embedding) to state[0] and 1 to state[1];
//        x[t][1] = state[0], x[t][4] = state[1] after the token (padding tokens, pos -1, leave the state alone)
//   mla: cache f32 [pages * 16]: every token with pos >= 0 writes its token id at wslot[t] (all writes first), then
//        x[t][2] = the sum of the cache entries of keys 0..pos through the row's page table (table[r][k / 16])
//   head: logits[s][i] = x[rows[s]][rank * vocab_shard + i] for global vocab ids < 5, else 0
// So a correct runtime makes the head of a sampled token at position p of a sequence return
//   [sum of every layer's weights, sum of the sequence's tokens 0..p (KDA state), same through the MLA pages, token, p+1].
#include "nrt/nrt.h"
#include "fake_nrt.hpp"

#include <cstring>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

struct nrt_tensor {
    std::vector<uint8_t> data;
    std::string name;
    int core = 0;
};
struct nrt_model {
    nlohmann::json meta;
    int rank = 0;
};
struct nrt_tensor_set {
    std::map<std::string, nrt_tensor_t *> t;
};

namespace fake_nrt {
namespace {
std::mutex mutex;
Stats stats_;
} // namespace
Stats &stats() { return stats_; }
void reset() {
    std::lock_guard lock(mutex);
    stats_ = {};
}
} // namespace fake_nrt

using fake_nrt::stats_;

NRT_STATUS nrt_init(nrt_framework_type_t, const char *, const char *) { return NRT_SUCCESS; }
NRT_STATUS nrt_tensor_allocate(nrt_tensor_placement_t, int core, size_t bytes, const char *name, nrt_tensor_t **out) {
    auto *t = new nrt_tensor;
    t->data.assign(bytes, 0xA5); // not zero: the runtime must initialise what it reads
    t->name = name ? name : "";
    t->core = core;
    *out = t;
    std::lock_guard lock(fake_nrt::mutex);
    ++stats_.allocations;
    return NRT_SUCCESS;
}
NRT_STATUS nrt_tensor_write(nrt_tensor_t *t, const void *src, size_t offset, size_t size) {
    if (offset > t->data.size() || size > t->data.size() - offset)
        return NRT_FAILURE;
    std::memcpy(t->data.data() + offset, src, size);
    return NRT_SUCCESS;
}
NRT_STATUS nrt_tensor_read(const nrt_tensor_t *t, void *dst, size_t offset, size_t size) {
    if (offset > t->data.size() || size > t->data.size() - offset)
        return NRT_FAILURE;
    std::memcpy(dst, t->data.data() + offset, size);
    return NRT_SUCCESS;
}
static NRT_STATUS load(const void *neff, size_t size, int rank, nrt_model_t **out) {
    auto *m = new nrt_model;
    m->meta = nlohmann::json::parse(std::string(static_cast<const char *>(neff), size));
    m->rank = rank;
    *out = m;
    return NRT_SUCCESS;
}
NRT_STATUS nrt_load(const void *neff, size_t size, int32_t start_nc, int32_t, nrt_model_t **out) { return load(neff, size, start_nc, out); }
NRT_STATUS nrt_load_collectives(const void *neff, size_t size, int32_t start_nc, int32_t, uint32_t, uint32_t, nrt_model_t **out) {
    return load(neff, size, start_nc, out);
}
NRT_STATUS nrt_get_model_tensor_info(nrt_model_t *m, nrt_tensor_info_array_t **out) {
    const auto &sizes = m->meta.at("sizes");
    auto *a = static_cast<nrt_tensor_info_array_t *>(std::calloc(1, sizeof(nrt_tensor_info_array_t) + (sizes.size() + 1) * sizeof(nrt_tensor_info_t)));
    a->tensor_count = sizes.size() + 1;
    for (size_t i = 0; i < sizes.size(); ++i) {
        std::snprintf(a->tensor_array[i].name, sizeof a->tensor_array[i].name, "input%zu", i);
        a->tensor_array[i].usage = NRT_TENSOR_USAGE_INPUT;
        a->tensor_array[i].size = sizes[i];
    }
    std::snprintf(a->tensor_array[sizes.size()].name, 256, "output0");
    a->tensor_array[sizes.size()].usage = NRT_TENSOR_USAGE_OUTPUT;
    *out = a;
    return NRT_SUCCESS;
}
NRT_STATUS nrt_free_model_tensor_info(nrt_tensor_info_array_t *a) {
    std::free(a);
    return NRT_SUCCESS;
}
NRT_STATUS nrt_allocate_tensor_set(nrt_tensor_set_t **out) {
    *out = new nrt_tensor_set;
    return NRT_SUCCESS;
}
NRT_STATUS nrt_add_tensor_to_tensor_set(nrt_tensor_set_t *s, const char *name, nrt_tensor_t *t) {
    s->t[name] = t;
    return NRT_SUCCESS;
}

namespace {
template <class T> T *as(nrt_tensor_t *t) { return reinterpret_cast<T *>(t->data.data()); }

struct Exec {
    const nlohmann::json &m;
    std::map<std::string, nrt_tensor_t *> in; // by meta name
    int R, Q, T, row;                          // row: floats per token row of x
    std::vector<float> x;                      // the residual being computed

    float weight(const std::string &name) {
        auto it = in.find(name);
        if (it == in.end())
            throw std::runtime_error("fake graph: no weight " + name);
        return *as<float>(it->second);
    }
    void kda(nrt_tensor_t *state_out) {
        const auto *pos = as<int64_t>(in.at("pos"));
        const auto *slot = as<int64_t>(in.at("slot"));
        const auto &src = in.at("kstate")->data;
        std::vector<uint8_t> st = src;
        float *s = reinterpret_cast<float *>(st.data());
        for (int r = 0; r < R; ++r) {
            float *mine = s + slot[r] * 4;
            if (pos[r * Q] == 0)
                mine[0] = mine[1] = 0;
            for (int q = 0; q < Q; ++q) {
                const int t = r * Q + q;
                if (pos[t] < 0)
                    continue;
                mine[0] += x[size_t(t) * row + 3];
                mine[1] += 1;
                x[size_t(t) * row + 1] = mine[0];
                x[size_t(t) * row + 4] = mine[1];
            }
        }
        state_out->data = st;
    }
    void mla(nrt_tensor_t *state_out) {
        const auto *pos = as<int64_t>(in.at("pos"));
        const auto *wslot = as<int64_t>(in.at("wslot"));
        const auto *table = as<int64_t>(in.at("table"));
        const int P = m.at("P");
        std::vector<uint8_t> st = in.at("lat")->data;
        float *cache = reinterpret_cast<float *>(st.data());
        for (int t = 0; t < T; ++t)
            if (pos[t] >= 0)
                cache[wslot[t]] = x[size_t(t) * row + 3];
        for (int t = 0; t < T; ++t) {
            if (pos[t] < 0)
                continue;
            const int r = t / Q;
            if (pos[t] >= P * 16)
                throw std::runtime_error("fake mla: position beyond the bucket's table");
            float sum = 0;
            for (int k = 0; k <= pos[t]; ++k)
                sum += cache[table[r * P + k / 16] * 16 + k % 16];
            x[size_t(t) * row + 2] = sum;
        }
        state_out->data = st;
    }
};
} // namespace

NRT_STATUS nrt_execute(nrt_model_t *model, const nrt_tensor_set_t *ins, nrt_tensor_set_t *outs) {
    const auto &m = model->meta;
    const std::string kind = m.at("fake_glm");
    std::vector<std::string> names = m.at("inputs");
    for (const auto &s : m.at("states"))
        names.push_back(s);
    Exec e{m, {}, 0, 0, 0, 0, {}};
    for (size_t i = 0; i < names.size(); ++i) {
        auto it = ins->t.find("input" + std::to_string(i));
        if (it == ins->t.end())
            throw std::runtime_error("fake nrt: input" + std::to_string(i) + " not bound");
        if (it->second->data.size() != size_t(m.at("sizes")[i]))
            throw std::runtime_error("fake nrt: input " + names[i] + " has the wrong size");
        e.in[names[i]] = it->second;
    }
    nrt_tensor_t *out0 = outs->t.at("output0");
    {
        std::lock_guard lock(fake_nrt::mutex);
        ++stats_.executions[kind];
    }
    const int streams = m.at("streams"), hidden = m.at("hidden");
    e.row = streams * hidden;
    if (kind == "head") {
        const int S = m.at("S"), shard = m.at("vocab_shard");
        const float *x = as<float>(e.in.at("x"));
        const auto *rows = as<int64_t>(e.in.at("rows"));
        std::vector<float> logits(size_t(S) * size_t(shard), 0.f);
        for (int s = 0; s < S; ++s)
            for (int i = 0; i < shard; ++i) {
                const int v = model->rank * shard + i;
                if (v < 5)
                    logits[size_t(s) * shard + i] = x[size_t(rows[s]) * e.row + v];
            }
        if (out0->data.size() != logits.size() * 4)
            throw std::runtime_error("fake head: logits buffer size");
        std::memcpy(out0->data.data(), logits.data(), logits.size() * 4);
        return NRT_SUCCESS;
    }
    e.R = m.at("R");
    e.Q = m.at("Q");
    e.T = e.R * e.Q;
    nrt_tensor_t *xin = e.in.at("x");
    if (xin == out0)
        throw std::runtime_error("fake nrt: residual input and output are the same buffer");
    e.x.assign(as<float>(xin), as<float>(xin) + size_t(e.T) * e.row);
    std::vector<std::string> parts;
    if (kind.rfind("layer_", 0) == 0) {
        const size_t us = kind.find('_', 6);
        parts = {kind.substr(6, us - 6), kind.substr(us + 1)};
    } else
        parts = {kind};
    for (size_t p = 0; p < parts.size(); ++p) {
        const std::string &part = parts[p];
        const std::string w = parts.size() == 1 ? "w" : (p == 0 ? "a.w" : "m.w");
        for (int t = 0; t < e.T; ++t)
            e.x[size_t(t) * e.row] += e.weight(w);
        if (part == "kda")
            e.kda(outs->t.at("output1"));
        else if (part == "mla")
            e.mla(outs->t.at("output1"));
    }
    std::memcpy(out0->data.data(), e.x.data(), e.x.size() * 4);
    return NRT_SUCCESS;
}

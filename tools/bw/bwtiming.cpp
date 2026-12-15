// bwtiming: standalone NEFF bandwidth timing runner (trn1).
// usage: bwtiming graph.neff iters [in0 in1 ...]
// nrt_init once, nrt_load (3 retries), alloc tensors, load inputs,
// warmup exec, time iters execs. Prints: BWRESULT <avg_us> <min_us> <iters>
#include <nrt/nrt.h>
#include <nrt/nrt_experimental.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::string slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s graph.neff iters [in0 ...]\n", argv[0]);
        return 2;
    }
    std::string neff = slurp(argv[1]);
    if (neff.empty()) { std::fprintf(stderr, "cannot read neff %s\n", argv[1]); return 2; }
    long iters = std::atol(argv[2]);
    std::vector<std::string> ins;
    for (int i = 3; i < argc; ++i) ins.push_back(argv[i]);

    NRT_STATUS s = nrt_init(NRT_FRAMEWORK_TYPE_NO_FW, "", "");
    if (s != NRT_SUCCESS) { std::fprintf(stderr, "init_fail %d\n", (int)s); return 3; }
    nrt_model_t* model = nullptr;
    s = nrt_load(neff.data(), neff.size(), 0, 1, &model);
    for (int a = 0; a < 3 && s != NRT_SUCCESS; ++a)
        s = nrt_load(neff.data(), neff.size(), 0, 1, &model);
    if (s != NRT_SUCCESS) { std::fprintf(stderr, "load_fail %d\n", (int)s); return 3; }

    nrt_tensor_info_array_t* info = nullptr;
    if (nrt_get_model_tensor_info(model, &info)) { std::fprintf(stderr, "info_fail\n"); return 3; }
    nrt_tensor_set_t* in = nullptr;
    nrt_tensor_set_t* out = nullptr;
    if (nrt_allocate_tensor_set(&in) || nrt_allocate_tensor_set(&out)) {
        std::fprintf(stderr, "set_fail\n"); return 3;
    }
    int ii = 0;
    for (unsigned long long i = 0; i < info->tensor_count; ++i) {
        const auto& t = info->tensor_array[i];
        nrt_tensor_t* dev = nullptr;
        if (nrt_tensor_allocate(NRT_TENSOR_PLACEMENT_DEVICE, 0, t.size, t.name, &dev)) {
            std::fprintf(stderr, "alloc_fail %s\n", t.name); return 3;
        }
        if (t.usage == NRT_TENSOR_USAGE_INPUT) {
            if (ii >= (int)ins.size()) { std::fprintf(stderr, "missing input %d (%s)\n", ii, t.name); return 3; }
            std::string data = slurp(ins[ii]);
            if ((long)data.size() != (long)t.size) {
                std::fprintf(stderr, "size mismatch in%d %s: file %zu want %zu\n",
                             ii, t.name, data.size(), t.size);
                return 3;
            }
            if (nrt_tensor_write(dev, data.data(), 0, t.size) ||
                nrt_add_tensor_to_tensor_set(in, t.name, dev)) {
                std::fprintf(stderr, "in_fail %s\n", t.name); return 3;
            }
            ++ii;
        } else {
            if (nrt_add_tensor_to_tensor_set(out, t.name, dev)) {
                std::fprintf(stderr, "out_fail %s\n", t.name); return 3;
            }
        }
    }
    s = nrt_execute(model, in, out);
    if (s != NRT_SUCCESS) { std::fprintf(stderr, "warmup_fail %d\n", (int)s); return 3; }
    double total = 0, best = 1e30;
    for (long it = 0; it < iters; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        s = nrt_execute(model, in, out);
        auto t1 = std::chrono::steady_clock::now();
        if (s != NRT_SUCCESS) {
            std::fprintf(stderr, "exec_fail %d at iter %ld\n", (int)s, it);
            return 3;
        }
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        total += us;
        best = std::min(best, us);
    }
    std::printf("BWRESULT %.2f %.2f %ld\n", total / iters, best, iters);
    return 0;
}
// ccmulti: several collective NEFFs on both NeuronCores in one process -
// isolates the "only one collective NEFF per core per process" failure
// (docs/neuron-collectives.md 4).
//
//   ccmulti MODE X0.bin X1.bin NEFF[:REPS] ...
//
// Every NEFF is a cc_synth.py all-reduce graph: input0 [n] f32 -> output0 =
// 2^(REPS-1) * (x0 + x1). Rank r gets Xr.bin. After every execute the output
// is reported as k = median(y / (x0 + x1)) and EXACT / WRONG.
// MODE:
//   all       load every NEFF (in order), then 3 rounds of executing each in order
//   rev       load in order, execute in reverse order
//   onlylast  load all, execute only the last one (never the others)
//   unload    for each NEFF: load, 3 executes, unload
//   reload    load all, execute all, unload all, load all again (reverse order), execute all
// Build: g++ -std=c++20 -O2 -I/opt/aws/neuron/include ccmulti.cpp -L/opt/aws/neuron/lib -lnrt -pthread
#include <nrt/nrt.h>
#include <nrt/nrt_experimental.h>

#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

struct Net { std::string path; int reps; std::vector<char> blob; };
static std::vector<char> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: ccmulti MODE X0 X1 NEFF[:REPS]...\n"); return 1; }
    std::string mode = argv[1];
    auto b0 = slurp(argv[2]), b1 = slurp(argv[3]);
    size_t n = b0.size() / 4;
    std::vector<float> x[2] = {std::vector<float>(n), std::vector<float>(n)}, sum(n);
    std::memcpy(x[0].data(), b0.data(), 4 * n);
    std::memcpy(x[1].data(), b1.data(), 4 * n);
    for (size_t i = 0; i < n; ++i) sum[i] = x[0][i] + x[1][i];
    std::vector<Net> nets;
    for (int a = 4; a < argc; ++a) {
        std::string s = argv[a];
        auto q = s.find(':');
        Net t{q == std::string::npos ? s : s.substr(0, q), q == std::string::npos ? 1 : std::stoi(s.substr(q + 1)), {}};
        t.blob = slurp(t.path);
        nets.push_back(std::move(t));
    }
    setenv("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:62128", 0);
    setenv("NEURON_RT_VISIBLE_CORES", "0-1", 0);
    if (nrt_init(NRT_FRAMEWORK_TYPE_NO_FW, "", "") != NRT_SUCCESS) { std::puts("init failed"); return 2; }
    std::barrier<> sync(2);
    std::vector<std::string> log[2];
    auto worker = [&](int r) {
        std::vector<nrt_model_t*> m(nets.size(), nullptr);
        std::vector<nrt_tensor_set_t*> ins(nets.size()), outs(nets.size());
        std::vector<nrt_tensor_t*> ot(nets.size());
        char buf[256];
        auto load = [&](size_t k) {
            NRT_STATUS st = nrt_load_collectives(nets[k].blob.data(), nets[k].blob.size(), r, -1, uint32_t(r), 2, &m[k]);
            std::snprintf(buf, sizeof buf, "load %s status %d", nets[k].path.c_str(), int(st));
            log[r].push_back(buf);
            nrt_tensor_t *ti = nullptr, *to = nullptr;
            nrt_tensor_allocate(NRT_TENSOR_PLACEMENT_DEVICE, r, 4 * n, "in", &ti);
            nrt_tensor_allocate(NRT_TENSOR_PLACEMENT_DEVICE, r, 4 * n, "out", &to);
            nrt_tensor_write(ti, x[r].data(), 0, 4 * n);
            nrt_tensor_memset(to, 0, 0, 4 * n);
            nrt_allocate_tensor_set(&ins[k]);
            nrt_allocate_tensor_set(&outs[k]);
            nrt_add_tensor_to_tensor_set(ins[k], "input0", ti);
            nrt_add_tensor_to_tensor_set(outs[k], "output0", to);
            ot[k] = to;
            sync.arrive_and_wait();
        };
        auto exec = [&](size_t k, int round) {
            NRT_STATUS st = nrt_execute(m[k], ins[k], outs[k]);
            std::vector<float> y(n);
            nrt_tensor_read(ot[k], y.data(), 0, 4 * n);
            std::vector<float> ratio;
            for (size_t i = 0; i < n; ++i) if (std::fabs(sum[i]) > 0.5f) ratio.push_back(y[i] / sum[i]);
            std::nth_element(ratio.begin(), ratio.begin() + ratio.size() / 2, ratio.end());
            float want = std::ldexp(1.0f, nets[k].reps - 1);
            bool exact = true;
            for (size_t i = 0; i < n; ++i) exact &= y[i] == sum[i] * want;
            std::snprintf(buf, sizeof buf, "round %d exec %s status %d k=%g (want %g) %s", round,
                          nets[k].path.c_str(), int(st), ratio[ratio.size() / 2], want, exact ? "EXACT" : "WRONG");
            log[r].push_back(buf);
            sync.arrive_and_wait();
        };
        auto unload = [&](size_t k) {
            nrt_unload(m[k]);
            m[k] = nullptr;
            log[r].push_back("unload " + nets[k].path);
            sync.arrive_and_wait();
        };
        size_t N = nets.size();
        if (mode == "unload") {
            for (size_t k = 0; k < N; ++k) { load(k); for (int i = 0; i < 3; ++i) exec(k, i); unload(k); }
        } else {
            for (size_t k = 0; k < N; ++k) load(k);
            if (mode == "all") { for (int i = 0; i < 3; ++i) for (size_t k = 0; k < N; ++k) exec(k, i); }
            else if (mode == "rev") { for (int i = 0; i < 3; ++i) for (size_t k = N; k-- > 0;) exec(k, i); }
            else if (mode == "onlylast") { for (int i = 0; i < 3; ++i) exec(N - 1, i); }
            else if (mode == "reload") {
                for (size_t k = 0; k < N; ++k) exec(k, 0);
                for (size_t k = 0; k < N; ++k) unload(k);
                for (size_t k = N; k-- > 0;) load(k);
                for (int i = 1; i < 3; ++i) for (size_t k = 0; k < N; ++k) exec(k, i);
            }
        }
    };
    std::thread t0(worker, 0), t1(worker, 1);
    t0.join(); t1.join();
    for (int r = 0; r < 2; ++r)
        for (auto& s : log[r]) std::printf("rank %d: %s\n", r, s.c_str());
    return 0;
}

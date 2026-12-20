// neffchain: run a chain of NEFF containers on one NeuronCore with
// device-resident buffers (no host round trip between steps).
//
//   neffchain PLAN.txt OUTDIR
//
// PLAN.txt (whitespace separated, one directive per line, '#' comments;
// all paths relative to the plan's directory):
//   buf  NAME BYTES [INITFILE]     device buffer (zeroed, or INITFILE bytes)
//   hostbuf NAME BYTES [INITFILE]  host-placement buffer (NRT_TENSOR_PLACEMENT_HOST)
//   view NAME BUF OFFSET BYTES     slice of BUF (nrt_tensor_allocate_slice)
//                                  (every buf is also a view of itself)
//   step NEFF IN1,IN2,.. OUT1,..   execute; inputs/outputs bound by the
//                                  model's tensor-info order ("-" = none);
//                                  "TNAME=VIEW" binds by model tensor name
//   copy SRC DST                   device->device nrt_tensor_copy (views)
//   out  VIEW                      read back after the run -> OUTDIR/VIEW
//   iters N                        timed chain repetitions (default 20)
//   core N                         NeuronCore for the following buf / step lines
//                                  (NEFFs load once per (file, core))
//   hcopy SRC DST                  copy through host memory (read + write;
//                                  for views on different NeuronCores)
//   par on | par off               steps between run concurrently (one host
//                                  thread each; e.g. one NEFF per NeuronCore)
//   hlin D1,D2 c1*S1,c2*S2,..      host linear combination (f32): every Dk =
//                                  sum ci*Si; views written by hlin keep a host
//                                  copy, so reading them back costs nothing
//   bench N                        additionally time every step alone, N
//                                  back-to-back executes (no model switch)
//   ccload N                       following steps' NEFFs are collective NEFFs:
//                                  loaded with nrt_load_collectives(rank = core,
//                                  N ranks), all ranks in lockstep (one
//                                  thread per core); "ccload off" ends it. A plan
//                                  containing ccload sets NEURON_RT_ROOT_COMM_ID
//                                  (default 127.0.0.1:62128) and
//                                  NEURON_RT_VISIBLE_CORES=0-(N-1) before nrt_init
//   env NAME VALUE                 setenv before nrt_init (e.g. NEURON_RT_* knobs)
//   mark NAME                      name the position between the previous and the next step
//   serve                          after loading and binding, do not run the chain: read commands from
//                                  stdin (one per line, one reply line "OK ..." / "ERR ..." each):
//                                    w VIEW OFF PATH         write the file PATH into VIEW at byte OFF
//                                    r VIEW OFF BYTES PATH   read BYTES at OFF of VIEW into the file PATH
//                                    z VIEW                  zero VIEW
//                                    run MARK1 MARK2         execute the steps between the two marks
//                                                            (par groups must not straddle them); reply = us
//                                    q                       quit
//                                    hash VIEW OFF BYTES     reply "OK <fnv1a-64 hex>" of the bytes (device read, no
//                                                            file): a cheap per-step canary for soaks
//                                    wd MS                   watchdog: a `run` that takes longer than MS ms prints
//                                                            "ERR watchdog ..." and exits the process with code 3
//                                                            (0 = off; the supervisor restarts the daemon)
//                                    keep 0|1                1: a failed `run` replies "ERR exec status=N step=K" and the
//                                                            daemon keeps serving (default 0: it exits with code 2, the
//                                                            safe choice after NRT_EXEC_* errors such as 1203 / 1004)
//                                    mem [trim]              reply "OK rss_kb=.. inuse=.. mmap=.. arena=.." (VmRSS and
//                                                            glibc mallinfo2 of the daemon; `trim` runs malloc_trim(0)
//                                                            first): host-memory growth of nrt_execute, see
//                                                            docs/neuron-loop.md section 17
//   check                          (chain mode) after every timed iteration read the `out` views and compare their
//                                  hash with the warm run's; mismatches are counted, printed and fail the run (the
//                                  read is outside the timed window). Catches intermittent races in timed runs.
//                                  Used by the autoregressive loop (tools/loop_tp.py): weights are written
//                                  once, then every token is one or a few `run` + small `w` / `r` commands.
//
// Semantics: the chain runs once (warm), outputs are read, then the chain
// is re-run N times for timing. Steps must therefore be idempotent (no
// step reads a buffer that a later step of the same chain writes, except
// through identical recomputation). Prints per-step avg/min us and the
// whole-chain avg/min us; writes OUTDIR/timing.txt + OUTDIR/<view>.
//
// Build (box): g++ -std=c++20 -O2 -I/opt/aws/neuron/include -o neffchain
//              neffchain.cpp -L/opt/aws/neuron/lib -lnrt
#include <nrt/nrt.h>
#include <nrt/nrt_experimental.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <atomic>
#include <thread>
#include <vector>
#include <unistd.h>
#include <malloc.h>

namespace fs = std::filesystem;

static uint64_t fnv1a(const char* d, size_t n, uint64_t h = 1469598103934665603ull) {
    for (size_t i = 0; i < n; ++i) { h ^= (unsigned char)d[i]; h *= 1099511628211ull; }
    return h;
}
static std::string slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p.string());
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static std::vector<std::string> split(const std::string& s, char c) {
    std::vector<std::string> out;
    if (s == "-") return out;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, c)) if (!x.empty()) out.push_back(x);
    return out;
}

struct View { nrt_tensor_t* t; size_t bytes; };
struct Step {
    bool is_copy = false;
    bool host = false;
    bool is_lin = false;
    int group = -1;
    std::vector<std::pair<float, std::string>> lsrc;
    std::vector<std::string> ldst;
    int core = 0;
    int cc_ranks = 0;
    std::string neff, src, dst;
    std::vector<std::string> ins, outs;
    nrt_model_t* model = nullptr;
    nrt_tensor_set_t* in = nullptr;
    nrt_tensor_set_t* out = nullptr;
    double total = 0, best = 1e30;
};

#define CHECK(expr, msg)                                                     \
    do {                                                                     \
        NRT_STATUS _s = (expr);                                              \
        if (_s != NRT_SUCCESS) {                                             \
            std::fprintf(stderr, "FAIL %s (status %d)\n", std::string(msg).c_str(), int(_s)); \
            return 2;                                                        \
        }                                                                    \
    } while (0)

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: neffchain PLAN.txt OUTDIR\n");
        return 1;
    }
    fs::path plan(argv[1]), dir = fs::path(argv[1]).parent_path(), outdir(argv[2]);
    fs::create_directories(outdir);
    {   // pre-scan: collectives need the env before nrt_init
        std::ifstream pf0(plan);
        std::string l0;
        while (std::getline(pf0, l0)) {
            std::stringstream ls0(l0);
            std::string k0, a0;
            if ((ls0 >> k0 >> a0) && k0 == "env") {
                std::string v0;
                ls0 >> v0;
                setenv(a0.c_str(), v0.c_str(), 1);
                std::fprintf(stderr, "env %s=%s\n", a0.c_str(), v0.c_str());
            } else if (k0 == "ccload" && a0 != "off") {
                setenv("NEURON_RT_ROOT_COMM_ID", "127.0.0.1:62128", 0);
                std::string vc = "0-" + std::to_string(std::max(1, std::stoi(a0)) - 1);
                setenv("NEURON_RT_VISIBLE_CORES", vc.c_str(), 0);
            }
        }
    }
    // libnrt keeps a debug memory log (a 64 MiB mmap'd buffer, touched ~0.25 KB per nrt_execute): the daemon's RSS grows
    // by 4-7 KB per decode step until the buffer is full (the "leak" of docs/neuron-loop.md section 15). Size 0 = no
    // log, no growth (measured, section 17.4). NEFFCHAIN_KEEP_MEMLOG=1 or an explicit value keeps the runtime default.
    if (!std::getenv("NEFFCHAIN_KEEP_MEMLOG")) setenv("NEURON_RT_DEBUG_MEMLOG_MAX_SIZE", "0", 0);
    CHECK(nrt_init(NRT_FRAMEWORK_TYPE_NO_FW, "", ""), "nrt_init");

    std::map<std::string, View> views;
    std::vector<Step> steps;
    std::vector<std::string> outs;
    long iters = 20, bench = 0;
    bool serve = false;
    bool check_iters = false;
    std::map<std::string, size_t> marks;
    int cur_core = 0, cur_group = -1, ngroups = 0, cur_cc = 0;

    std::ifstream pf(plan);
    std::string line;
    int lineno = 0;
    while (std::getline(pf, line)) {
        ++lineno;
        auto h = line.find('#');
        if (h != std::string::npos) line = line.substr(0, h);
        std::stringstream ls(line);
        std::string kw;
        if (!(ls >> kw)) continue;
        std::string where = "line " + std::to_string(lineno) + ": " + kw;
        if (kw == "buf" || kw == "hostbuf") {
            std::string name, init;
            size_t bytes;
            ls >> name >> bytes >> init;
            nrt_tensor_t* t = nullptr;
            CHECK(nrt_tensor_allocate(kw == "hostbuf" ? NRT_TENSOR_PLACEMENT_HOST : NRT_TENSOR_PLACEMENT_DEVICE,
                                      cur_core, bytes, name.c_str(), &t), where);
            if (!init.empty()) {
                std::string d = slurp(dir / init);
                if (d.size() != bytes) {
                    std::fprintf(stderr, "FAIL %s: init %s is %zu B, want %zu\n",
                                 where.c_str(), init.c_str(), d.size(), bytes);
                    return 2;
                }
                CHECK(nrt_tensor_write(t, d.data(), 0, bytes), where + " write");
            } else {
                CHECK(nrt_tensor_memset(t, 0, 0, bytes), where + " memset");
            }
            views[name] = {t, bytes};
        } else if (kw == "view") {
            std::string name, buf;
            size_t off, bytes;
            ls >> name >> buf >> off >> bytes;
            if (!views.count(buf) || off + bytes > views[buf].bytes) {
                std::fprintf(stderr, "FAIL %s: bad base/range\n", where.c_str());
                return 2;
            }
            nrt_tensor_t* t = nullptr;
            CHECK(nrt_tensor_allocate_slice(views[buf].t, off, bytes, name.c_str(), &t), where);
            views[name] = {t, bytes};
        } else if (kw == "step") {
            Step s;
            std::string ins, outs_;
            ls >> s.neff >> ins >> outs_;
            s.core = cur_core;
            s.group = cur_group;
            s.cc_ranks = cur_cc;
            s.ins = split(ins, ',');
            s.outs = split(outs_, ',');
            steps.push_back(std::move(s));
        } else if (kw == "par") {
            std::string onoff;
            ls >> onoff;
            cur_group = onoff == "on" ? ngroups++ : -1;
        } else if (kw == "hlin") {
            Step s;
            s.is_lin = true;
            std::string d, src;
            ls >> d >> src;
            s.ldst = split(d, ',');
            for (auto& t : split(src, ',')) {
                auto q = t.find('*');
                s.lsrc.push_back({std::stof(t.substr(0, q)), t.substr(q + 1)});
            }
            s.src = s.ldst[0];
            steps.push_back(std::move(s));
        } else if (kw == "mark") {
            std::string m;
            ls >> m;
            marks[m] = steps.size();
        } else if (kw == "check") {
            check_iters = true;
        } else if (kw == "serve") {
            serve = true;
        } else if (kw == "env") {
            // handled by the pre-scan
        } else if (kw == "ccload") {
            std::string a;
            ls >> a;
            cur_cc = a == "off" ? 0 : std::stoi(a);
        } else if (kw == "core") {
            ls >> cur_core;
        } else if (kw == "hcopy") {
            Step s;
            s.is_copy = true;
            s.host = true;
            ls >> s.src >> s.dst;
            steps.push_back(std::move(s));
        } else if (kw == "copy") {
            Step s;
            s.is_copy = true;
            ls >> s.src >> s.dst;
            steps.push_back(std::move(s));
        } else if (kw == "out") {
            std::string v;
            ls >> v;
            outs.push_back(v);
        } else if (kw == "iters") {
            ls >> iters;
        } else if (kw == "bench") {
            ls >> bench;
        } else {
            std::fprintf(stderr, "FAIL unknown directive %s\n", where.c_str());
            return 2;
        }
    }

    // load + bind
    std::map<std::string, nrt_model_t*> loaded;  // one load per distinct NEFF file
    {   // collective NEFFs: every rank's loads run concurrently (the global
        // communicator forms only when all ranks join), in plan order per core
        std::map<int, std::vector<std::pair<std::string, int>>> per_core;
        std::map<std::string, bool> seen;
        for (auto& s : steps) {
            if (s.is_copy || s.is_lin || s.cc_ranks == 0) continue;
            const std::string key = s.neff + "@" + std::to_string(s.core);
            if (seen[key]) continue;
            seen[key] = true;
            per_core[s.core].push_back({s.neff, s.cc_ranks});
        }
        // Lockstep: every rank finishes loading its k-th collective NEFF before
        // any rank starts its (k+1)-th. Free-running per-core load threads let
        // rank 0 load NEFF B while rank 1 still loads NEFF A, and the later NEFF
        // then silently computed with the wrong collective (docs/neuron-collectives.md 4).
        if (std::getenv("NEFFCHAIN_CC_FREE_LOAD"))
            std::fprintf(stderr, "ccload: free-running loads (NEFFCHAIN_CC_FREE_LOAD)\n");
        std::vector<std::string> errs(per_core.size());
        std::vector<std::vector<std::pair<std::string, nrt_model_t*>>> got(per_core.size());
        size_t kmax = 0;
        for (auto& [core, lst] : per_core) kmax = std::max(kmax, lst.size());
        auto load_one = [&](int core, const std::string& neff, int nr, size_t k) {
            std::string blob = slurp(dir / neff);
            nrt_model_t* m = nullptr;
            auto t0 = std::chrono::steady_clock::now();
            NRT_STATUS st = nrt_load_collectives(blob.data(), blob.size(), core, -1,
                                                 uint32_t(core), uint32_t(nr), &m);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "ccload %s core %d ranks %d status %d %.1f ms\n",
                         neff.c_str(), core, nr, int(st), ms);
            if (st != NRT_SUCCESS) { errs[k] = neff + " status " + std::to_string(int(st)); return; }
            got[k].push_back({neff + "@" + std::to_string(core), m});
        };
        if (std::getenv("NEFFCHAIN_CC_FREE_LOAD")) {
            std::vector<std::thread> th;
            size_t k = 0;
            for (auto& [core, lst] : per_core) {
                th.emplace_back([&, core = core, lst = lst, k] {
                    for (auto& [neff, nr] : lst) load_one(core, neff, nr, k);
                });
                ++k;
            }
            for (auto& t : th) t.join();
        } else {
            for (size_t j = 0; j < kmax; ++j) {
                std::vector<std::thread> th;
                size_t k = 0;
                for (auto& [core, lst] : per_core) {
                    if (j < lst.size())
                        th.emplace_back([&, core = core, neff = lst[j].first, nr = lst[j].second, k] {
                            load_one(core, neff, nr, k);
                        });
                    ++k;
                }
                for (auto& t : th) t.join();
            }
        }
        for (auto& e : errs)
            if (!e.empty()) { std::fprintf(stderr, "FAIL ccload %s\n", e.c_str()); return 2; }
        for (auto& g : got) for (auto& [key, m] : g) loaded[key] = m;
    }
    for (size_t si = 0; si < steps.size(); ++si) {
        Step& s = steps[si];
        std::string where = "step " + std::to_string(si) + " " + (s.is_copy ? "copy" : s.neff);
        if (s.is_lin) {
            for (auto& d : s.ldst)
                if (!views.count(d)) { std::fprintf(stderr, "FAIL %s: hlin dst %s\n", where.c_str(), d.c_str()); return 2; }
            for (auto& [c_, v] : s.lsrc)
                if (!views.count(v) || views[v].bytes != views[s.ldst[0]].bytes) {
                    std::fprintf(stderr, "FAIL %s: hlin src %s\n", where.c_str(), v.c_str()); return 2;
                }
            continue;
        }
        if (s.is_copy) {
            if (!views.count(s.src) || !views.count(s.dst) ||
                views[s.src].bytes != views[s.dst].bytes) {
                std::fprintf(stderr, "FAIL %s: bad copy views\n", where.c_str());
                return 2;
            }
            continue;
        }
        const std::string key = s.neff + "@" + std::to_string(s.core);
        if (!loaded.count(key)) {
            std::string blob = slurp(dir / s.neff);
            nrt_model_t* m = nullptr;
            NRT_STATUS st = nrt_load(blob.data(), blob.size(), s.core, 1, &m);
            for (int a = 0; a < 2 && st != NRT_SUCCESS; ++a)
                st = nrt_load(blob.data(), blob.size(), s.core, 1, &m);
            CHECK(st, where + " load");
            loaded[key] = m;
        }
        s.model = loaded[key];
        nrt_tensor_info_array_t* info = nullptr;
        CHECK(nrt_get_model_tensor_info(s.model, &info), where + " info");
        CHECK(nrt_allocate_tensor_set(&s.in), where);
        CHECK(nrt_allocate_tensor_set(&s.out), where);
        // Binding: entries "TENSORNAME=VIEW" bind by model tensor name; plain
        // "VIEW" entries bind positionally (tensor-info order) to the rest.
        auto split_named = [](const std::vector<std::string>& l,
                              std::map<std::string, std::string>& named,
                              std::vector<std::string>& pos) {
            for (auto& e : l) {
                auto q = e.find('=');
                if (q == std::string::npos) pos.push_back(e);
                else named[e.substr(0, q)] = e.substr(q + 1);
            }
        };
        std::map<std::string, std::string> nin, nout;
        std::vector<std::string> pin, pout;
        split_named(s.ins, nin, pin);
        split_named(s.outs, nout, pout);
        size_t ii = 0, oi = 0, used_named = 0;
        for (unsigned long long i = 0; i < info->tensor_count; ++i) {
            const auto& t = info->tensor_array[i];
            bool is_in = t.usage == NRT_TENSOR_USAGE_INPUT;
            if (std::getenv("NEFFCHAIN_VERBOSE"))
                std::fprintf(stderr, "  %s tensor %llu %s %s %zu B\n", where.c_str(), i,
                             is_in ? "in" : "out", t.name, (size_t)t.size);
            auto& named = is_in ? nin : nout;
            auto& lst = is_in ? pin : pout;
            size_t& k = is_in ? ii : oi;
            std::string vname;
            if (named.count(t.name)) { vname = named[t.name]; ++used_named; }
            else if (k < lst.size()) vname = lst[k++];
            if (vname.empty() || !views.count(vname)) {
                std::fprintf(stderr, "FAIL %s: no view for %s %s ('%s')\n", where.c_str(),
                             is_in ? "input" : "output", t.name, vname.c_str());
                return 2;
            }
            View& v = views[vname];
            if (v.bytes != t.size) {
                std::fprintf(stderr, "FAIL %s: view %s %zu B != tensor %s %zu B\n",
                             where.c_str(), vname.c_str(), v.bytes, t.name, (size_t)t.size);
                return 2;
            }
            CHECK(nrt_add_tensor_to_tensor_set(is_in ? s.in : s.out, t.name, v.t), where + " bind");
        }
        if (ii != pin.size() || oi != pout.size() || used_named != nin.size() + nout.size()) {
            std::fprintf(stderr, "FAIL %s: arity mismatch (positional used %zu/%zu of %zu/%zu, named %zu/%zu)\n",
                         where.c_str(), ii, oi, pin.size(), pout.size(), used_named,
                         nin.size() + nout.size());
            return 2;
        }
        // info array intentionally not freed (process-lifetime)
    }

    std::vector<char> hbuf;
    std::map<std::string, std::vector<float>> hcache;   // host copies of hlin-written views
    std::vector<float> tmp;
    auto exec_one = [&](Step& s) -> NRT_STATUS {
        NRT_STATUS st = NRT_SUCCESS;
        if (s.is_lin) {
            size_t nf = views[s.ldst[0]].bytes / 4;
            std::vector<float> acc(nf, 0.f);
            for (auto& [c_, v] : s.lsrc) {
                const float* src;
                if (hcache.count(v)) {
                    src = hcache[v].data();
                } else {
                    tmp.resize(nf);
                    st = nrt_tensor_read(views[v].t, tmp.data(), 0, nf * 4);
                    if (st != NRT_SUCCESS) return st;
                    src = tmp.data();
                }
                for (size_t i = 0; i < nf; ++i) acc[i] += c_ * src[i];
            }
            for (auto& d : s.ldst) {
                st = nrt_tensor_write(views[d].t, acc.data(), 0, nf * 4);
                if (st != NRT_SUCCESS) return st;
                hcache[d] = acc;
            }
        } else if (s.is_copy && s.host) {
            hbuf.resize(views[s.src].bytes);
            st = nrt_tensor_read(views[s.src].t, hbuf.data(), 0, hbuf.size());
            if (st == NRT_SUCCESS) st = nrt_tensor_write(views[s.dst].t, hbuf.data(), 0, hbuf.size());
        } else {
            st = s.is_copy
                ? nrt_tensor_copy(views[s.src].t, 0, views[s.dst].t, 0, views[s.src].bytes)
                : nrt_execute(s.model, s.in, s.out);
        }
        return st;
    };
    // Persistent workers: one spinning thread per NeuronCore runs that core's
    // step of a 'par' group (no thread create/join per group).
    struct Worker {
        std::atomic<long> seq{0}, done{0};
        std::atomic<bool> quit{false};
        size_t job = 0;
        NRT_STATUS st = NRT_SUCCESS;
        double dur = 0;
        std::thread th;
    };
    std::vector<std::unique_ptr<Worker>> workers;
    for (int k = 0; k < 2; ++k) workers.emplace_back(new Worker());
    for (auto& wp : workers) {
        Worker* w = wp.get();
        w->th = std::thread([&, w] {
            long seen = 0;
            while (!w->quit.load(std::memory_order_acquire)) {
                long q = w->seq.load(std::memory_order_acquire);
                if (q == seen) continue;
                auto t0 = std::chrono::steady_clock::now();
                w->st = exec_one(steps[w->job]);
                w->dur = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                seen = q;
                w->done.store(q, std::memory_order_release);
            }
        });
        w->th.detach();      // failure paths return from main without joining
    }
    int fail_status = 0;
    size_t fail_step = 0;
    auto run_range = [&](bool timed, size_t lo, size_t hi) -> int {
        for (size_t si = lo; si < hi;) {
            size_t sj = si + 1;
            if (steps[si].group >= 0)
                while (sj < hi && steps[sj].group == steps[si].group) ++sj;
            std::vector<NRT_STATUS> sts(sj - si, NRT_SUCCESS);
            std::vector<double> dur(sj - si, 0);
            auto work = [&](size_t k) {
                auto t0 = std::chrono::steady_clock::now();
                sts[k - si] = exec_one(steps[k]);
                dur[k - si] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            };
            if (sj - si == 1) {
                work(si);
            } else {
                for (size_t k = si; k < sj; ++k) {
                    Worker* w = workers[size_t(steps[k].core)].get();
                    w->job = k;
                    w->seq.fetch_add(1, std::memory_order_acq_rel);
                }
                for (size_t k = si; k < sj; ++k) {
                    Worker* w = workers[size_t(steps[k].core)].get();
                    long want = w->seq.load(std::memory_order_acquire);
                    while (w->done.load(std::memory_order_acquire) != want) {}
                    sts[k - si] = w->st;
                    dur[k - si] = w->dur;
                }
            }
            for (size_t k = si; k < sj; ++k) {
                Step& s = steps[k];
                if (sts[k - si] != NRT_SUCCESS) {
                    std::fprintf(stderr, "FAIL exec step %zu %s status %d\n", k,
                                 s.is_lin ? "hlin" : s.is_copy ? "copy" : s.neff.c_str(), int(sts[k - si]));
                    fail_status = int(sts[k - si]);
                    fail_step = k;
                    return 2;
                }
                if (timed) {
                    s.total += dur[k - si];
                    s.best = std::min(s.best, dur[k - si]);
                }
            }
            si = sj;
        }
        return 0;
    };
    auto run_once = [&](bool timed) -> int { return run_range(timed, 0, steps.size()); };

    if (serve) {
        std::string cl;
        std::string fbuf;
        auto reply = [&](const std::string& m) { std::printf("%s\n", m.c_str()); std::fflush(stdout); };
        std::printf("READY\n");
        std::fflush(stdout);
        bool keep = std::getenv("NEFFCHAIN_KEEP_ON_ERR") != nullptr;
        // watchdog: run_t0 = start of the run in ms since the daemon's epoch (0 = idle)
        std::atomic<long> wd_ms{0}, run_t0{0};
        auto epoch = std::chrono::steady_clock::now();
        auto now_ms = [&] { return long(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - epoch).count()) + 1; };
        std::thread([&] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                long lim = wd_ms.load(), t0 = run_t0.load();
                if (lim > 0 && t0 > 0 && now_ms() - t0 > lim) {
                    std::printf("ERR watchdog run exceeded %ld ms (%ld ms so far)\n", lim, now_ms() - t0);
                    std::fflush(stdout);
                    std::fprintf(stderr, "FAIL watchdog: run exceeded %ld ms, exiting 3\n", lim);
                    _exit(3);
                }
            }
        }).detach();
        while (std::getline(std::cin, cl)) {
            std::stringstream cs(cl);
            std::string cmd;
            cs >> cmd;
            if (cmd == "q") { reply("OK bye"); return 0; }
            if (cmd == "w") {
                std::string v, path; size_t off;
                cs >> v >> off >> path;
                if (!views.count(v)) { reply("ERR no view " + v); continue; }
                std::string d;
                try { d = slurp(path); } catch (std::exception& e) { reply(std::string("ERR ") + e.what()); continue; }
                if (off + d.size() > views[v].bytes) { reply("ERR write out of range " + v); continue; }
                NRT_STATUS st = nrt_tensor_write(views[v].t, d.data(), off, d.size());
                reply(st == NRT_SUCCESS ? "OK" : "ERR write status " + std::to_string(int(st)));
            } else if (cmd == "r") {
                std::string v, path; size_t off, nb;
                cs >> v >> off >> nb >> path;
                if (!views.count(v)) { reply("ERR no view " + v); continue; }
                if (off + nb > views[v].bytes) { reply("ERR read out of range " + v); continue; }
                fbuf.resize(nb);
                NRT_STATUS st = nrt_tensor_read(views[v].t, fbuf.data(), off, nb);
                if (st != NRT_SUCCESS) { reply("ERR read status " + std::to_string(int(st))); continue; }
                std::ofstream(path, std::ios::binary).write(fbuf.data(), nb);
                reply("OK");
            } else if (cmd == "z") {
                std::string v;
                cs >> v;
                if (!views.count(v)) { reply("ERR no view " + v); continue; }
                NRT_STATUS st = nrt_tensor_memset(views[v].t, 0, 0, views[v].bytes);
                reply(st == NRT_SUCCESS ? "OK" : "ERR memset status " + std::to_string(int(st)));
            } else if (cmd == "run") {
                std::string a, b;
                cs >> a >> b;
                if (!marks.count(a) || !marks.count(b) || marks[a] > marks[b]) { reply("ERR bad marks"); continue; }
                auto t0 = std::chrono::steady_clock::now();
                run_t0.store(now_ms());
                int rc = run_range(false, marks[a], marks[b]);
                run_t0.store(0);
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                char bb[96];
                if (rc) std::snprintf(bb, sizeof bb, "ERR exec status=%d step=%zu", fail_status, fail_step);
                else std::snprintf(bb, sizeof bb, "OK %.1f", us);
                reply(bb);
                if (rc && !keep) return 2;
            } else if (cmd == "hash") {
                std::string v; size_t off, nb;
                cs >> v >> off >> nb;
                if (!views.count(v)) { reply("ERR no view " + v); continue; }
                if (off + nb > views[v].bytes) { reply("ERR hash out of range " + v); continue; }
                fbuf.resize(nb);
                NRT_STATUS st = nrt_tensor_read(views[v].t, fbuf.data(), off, nb);
                if (st != NRT_SUCCESS) { reply("ERR read status " + std::to_string(int(st))); continue; }
                char bb[64];
                std::snprintf(bb, sizeof bb, "OK %016llx", (unsigned long long)fnv1a(fbuf.data(), nb));
                reply(bb);
            } else if (cmd == "mem") {
                std::string opt;
                cs >> opt;
                if (opt == "trim") malloc_trim(0);
                long rss = 0;
                {
                    std::ifstream st("/proc/self/status");
                    std::string ln;
                    while (std::getline(st, ln))
                        if (ln.rfind("VmRSS:", 0) == 0) rss = std::atol(ln.c_str() + 6);
                }
                struct mallinfo2 mi = mallinfo2();
                char bb[160];
                std::snprintf(bb, sizeof bb, "OK rss_kb=%ld inuse=%zu mmap=%zu arena=%zu", rss, size_t(mi.uordblks),
                              size_t(mi.hblkhd), size_t(mi.arena));
                reply(bb);
            } else if (cmd == "wd") {
                long ms = 0;
                cs >> ms;
                wd_ms.store(ms);
                reply("OK");
            } else if (cmd == "keep") {
                int k = 0;
                cs >> k;
                keep = k != 0;
                reply("OK");
            } else {
                reply("ERR unknown command");
            }
        }
        return 0;
    }

    if (run_once(false)) return 2;
    std::vector<uint64_t> warm_hash;
    for (auto& v : outs) {
        if (!views.count(v)) { std::fprintf(stderr, "FAIL out %s unknown\n", v.c_str()); return 2; }
        std::string host(views[v].bytes, '\0');
        CHECK(nrt_tensor_read(views[v].t, host.data(), 0, host.size()), "read " + v);
        std::ofstream(outdir / v, std::ios::binary).write(host.data(), host.size());
        warm_hash.push_back(fnv1a(host.data(), host.size()));
    }
    double ctot = 0, cbest = 1e30;
    long mism = 0;
    std::string chk;
    for (long it = 0; it < iters; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        if (run_once(true)) return 2;
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        ctot += us;
        cbest = std::min(cbest, us);
        if (check_iters) {        // outside the timed window: every timed iteration must reproduce the warm run
            for (size_t oi = 0; oi < outs.size(); ++oi) {
                chk.resize(views[outs[oi]].bytes);
                CHECK(nrt_tensor_read(views[outs[oi]].t, chk.data(), 0, chk.size()), "check read " + outs[oi]);
                if (fnv1a(chk.data(), chk.size()) != warm_hash[oi]) {
                    ++mism;
                    std::fprintf(stderr, "CHECK MISMATCH iter %ld out %s\n", it, outs[oi].c_str());
                }
            }
        }
    }
    if (check_iters) std::printf("CHECK iters=%ld outs=%zu mismatches=%ld\n", iters, outs.size(), mism);
    std::ostringstream rep;
    for (size_t si = 0; si < steps.size(); ++si) {
        auto& s = steps[si];
        char b[256];
        std::snprintf(b, sizeof b, "step %3zu %-28s avg %9.1f us  min %9.1f us\n", si,
                      s.is_lin ? ("hlin " + s.src).c_str()
                      : s.is_copy ? ((s.host ? "hcopy " : "copy ") + s.src).c_str() : s.neff.c_str(),
                      iters ? s.total / iters : 0.0, s.best);
        rep << b;
    }
    for (size_t si = 0; si < steps.size() && bench > 0; ++si) {
        auto& s = steps[si];
        if (s.is_copy || s.is_lin) continue;
        double tot = 0, best = 1e30;
        for (long it = 0; it < bench; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            NRT_STATUS st = nrt_execute(s.model, s.in, s.out);
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (st != NRT_SUCCESS) { std::fprintf(stderr, "FAIL bench step %zu\n", si); return 2; }
            tot += us; best = std::min(best, us);
        }
        char bb[256];
        std::snprintf(bb, sizeof bb, "bench %3zu %-28s avg %9.1f us  min %9.1f us  (%ld back-to-back)\n",
                      si, s.neff.c_str(), tot / bench, best, bench);
        rep << bb;
    }
    char b[256];
    std::snprintf(b, sizeof b, "chain steps=%zu iters=%ld avg %.1f us min %.1f us\n",
                  steps.size(), iters, iters ? ctot / iters : 0.0, cbest);
    rep << b;
    std::ofstream(outdir / "timing.txt") << rep.str();
    std::fputs(rep.str().c_str(), stdout);
    std::printf(mism ? "CHAIN MISMATCH\n" : "CHAIN OK\n");
    for (auto& w : workers) w->quit = true;
    return mism ? 3 : 0;
}

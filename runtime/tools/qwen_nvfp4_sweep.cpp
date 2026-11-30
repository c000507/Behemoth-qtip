// NVFP4 sensitivity sweep / mixed-config evaluation for the Qwen3.8-27B runtime.
//   QWEN_NVFP4_SIDE=<sidecar dir> qwen_nvfp4_sweep --model FP8_DIR --gpus 0,1 --tp --sets sets.txt --ref ref.bin MODE
// sets.txt lines: <split> <name> <token file (int32)> <start> <len>   (each line = one independent window, prefilled from
// position 0; every row from --skip on is scored against the FP8 reference)
// MODE: --write-ref                      FP8 (no group on) over all sets -> ref.bin (top-K logits, lse, nll per row)
//       --single [--max-seconds S]       every (layer, kind) alone -> --out jsonl (resumable: finished groups are skipped)
//       --plan plan.json                 [{"name":..,"groups":["L10.gate",..]}, ..] each evaluated (cumulative paths)
// Metrics per config and split: mean token KLD(ref || cfg) over the ref's top-K (+ tail mass reported), p99 / max token
// KLD, top-1 agreement, perplexity (full-vocab NLL of the next token) of cfg and of the ref.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "behemoth/qwen_model.hpp"

using json = nlohmann::json;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static const char *KIND[] = {"q", "k", "v", "o", "qkv", "z", "out", "gate", "up", "down"};
static const int NKIND = 10;

struct Win {
    std::string split, name;
    std::vector<int> toks;
};
struct RefRow {
    float lse, nll;
};
static constexpr int TOPK = 512;

static std::vector<int> load_tokens(const std::string &path, long start, long len) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const long n = long(f.tellg()) / 4;
    if (start < 0 || start + len > n) throw std::runtime_error("window out of range in " + path);
    std::vector<int> t(static_cast<size_t>(len));
    f.seekg(start * 4);
    f.read(reinterpret_cast<char *>(t.data()), len * 4);
    return t;
}

struct Metrics {
    std::vector<float> kld;
    double bk[7] = {0, 0, 0, 0, 0, 0, 0};  // kld sums by position bucket <32 <128 <512 <1024 <2048 <4096 >=4096
    long bn[7] = {0, 0, 0, 0, 0, 0, 0};
    long rows = 0, top1 = 0;
    double nll = 0, nll_ref = 0, tail = 0;
    void add(double k, bool t1, double n, double nr, double tl, long pos) {
        const int b = pos < 32 ? 0 : pos < 128 ? 1 : pos < 512 ? 2 : pos < 1024 ? 3 : pos < 2048 ? 4 : pos < 4096 ? 5 : 6;
        bk[b] += k;
        ++bn[b];
        kld.push_back(float(k));
        ++rows;
        top1 += t1;
        nll += n;
        nll_ref += nr;
        tail += tl;
    }
    json summary() const {
        std::vector<float> v = kld;
        std::sort(v.begin(), v.end());
        double mean = 0;
        for (float x : v) mean += x;
        mean /= std::max<size_t>(1, v.size());
        json j;
        j["rows"] = rows;
        j["kld"] = mean;
        j["kld_p99"] = v.empty() ? 0.0 : double(v[size_t(0.99 * double(v.size() - 1))]);
        j["kld_max"] = v.empty() ? 0.0 : double(v.back());
        j["top1"] = rows ? double(top1) / double(rows) : 0.0;
        j["ppl"] = std::exp(nll / std::max<long>(1, rows));
        j["ppl_ref"] = std::exp(nll_ref / std::max<long>(1, rows));
        j["tail"] = tail / std::max<long>(1, rows);
        for (int b = 0; b < 7; ++b) j["kld_pos"][b] = bn[b] ? bk[b] / double(bn[b]) : 0.0;
        return j;
    }
};

int main(int argc, char **argv) {
    std::string model, gpus = "0,1", sets_file, ref_file, out_file, plan_file;
    bool tp = false, write_ref = false, single = false;
    int chunk = 2048, skip = 8, K = TOPK;
    double max_seconds = 1e18;
    std::string only_kinds, only_layers, dump_name, dump_file, cur_cfg, hess_dir, hess_layers;
    int hess_pass = 6, hess_max_windows = 1 << 30;
    for (int i = 1; i < argc; ++i) {
        auto next = [&]() -> std::string { return argv[++i]; };
        if (!std::strcmp(argv[i], "--model")) model = next();
        else if (!std::strcmp(argv[i], "--gpus")) gpus = next();
        else if (!std::strcmp(argv[i], "--tp")) tp = true;
        else if (!std::strcmp(argv[i], "--sets")) sets_file = next();
        else if (!std::strcmp(argv[i], "--ref")) ref_file = next();
        else if (!std::strcmp(argv[i], "--out")) out_file = next();
        else if (!std::strcmp(argv[i], "--plan")) plan_file = next();
        else if (!std::strcmp(argv[i], "--write-ref")) write_ref = true;
        else if (!std::strcmp(argv[i], "--single")) single = true;
        else if (!std::strcmp(argv[i], "--max-seconds")) max_seconds = std::atof(next().c_str());
        else if (!std::strcmp(argv[i], "--skip")) skip = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--chunk")) chunk = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--dump")) { dump_name = next(); dump_file = next(); }
        else if (!std::strcmp(argv[i], "--hess")) hess_dir = next();
        else if (!std::strcmp(argv[i], "--hess-layers")) hess_layers = next();
        else if (!std::strcmp(argv[i], "--hess-pass")) hess_pass = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--hess-windows")) hess_max_windows = std::atoi(next().c_str());
        else if (!std::strcmp(argv[i], "--kinds")) only_kinds = next();    // comma list of kind names
        else if (!std::strcmp(argv[i], "--layers")) only_layers = next();  // a-b
        else { std::fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
    if (model.empty() || sets_file.empty() || ref_file.empty()) {
        std::fprintf(stderr, "usage: qwen_nvfp4_sweep --model DIR --sets F --ref F (--write-ref | --single --out F | --plan F --out F)\n");
        return 1;
    }
    try {
        const double t_start = now();
        std::vector<Win> wins;
        {
            std::ifstream f(sets_file);
            std::string line;
            while (std::getline(f, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream ss(line);
                Win w;
                std::string path;
                long st, len;
                ss >> w.split >> w.name >> path >> st >> len;
                w.toks = load_tokens(path, st, len);
                wins.push_back(std::move(w));
            }
        }
        std::vector<int> devs;
        for (size_t p = 0; p < gpus.size();) {
            size_t q = gpus.find(',', p);
            if (q == std::string::npos) q = gpus.size();
            devs.push_back(std::atoi(gpus.substr(p, q - p).c_str()));
            p = q + 1;
        }
        size_t maxlen = 0;
        for (auto &w : wins) maxlen = std::max(maxlen, w.toks.size());
        behemoth::QwenServeOptions so;
        so.max_seqs = 1;
        so.kv_tokens = long(maxlen) + 256;
        behemoth::QwenModel m(model, devs, chunk, int(maxlen) + 64, tp, so);
        const int V = m.config().vocab, NL = m.config().layers;
        std::printf("loaded in %.1f s, vocab %d, %zu windows\n", now() - t_start, V, wins.size());
        std::fflush(stdout);

        if (!hess_dir.empty()) {  // GPTQ calibration: Hessians of the bf16 linear inputs, a few layers per pass over the windows
            int a = 0, b = NL - 1;
            std::sscanf(hess_layers.c_str(), "%d-%d", &a, &b);
            const int nwin = std::min<int>(int(wins.size()), hess_max_windows);
            for (int l0 = a; l0 <= b; l0 += hess_pass) {
                const int l1 = std::min(b + 1, l0 + hess_pass);
                const double t0 = now();
                m.hess_begin(l0, l1);
                size_t ntok = 0;
                for (int w = 0; w < nwin; ++w) {
                    m.seq_start(0);
                    if (!m.seq_prefill(0, wins[size_t(w)].toks.data(), wins[size_t(w)].toks.size(), nullptr)) throw std::runtime_error("out of pages");
                    ntok += wins[size_t(w)].toks.size();
                }
                m.hess_dump(hess_dir);
                std::printf("hessians layers %d-%d: %zu tokens, %.1f s\n", l0, l1 - 1, ntok, now() - t0);
                std::fflush(stdout);
            }
            return 0;
        }
        // reference: per window rows [skip, len-1): lse, nll, top-K ids + logits
        std::vector<std::vector<RefRow>> ref(wins.size());
        std::vector<std::vector<int>> ref_id(wins.size());
        std::vector<std::vector<float>> ref_lg(wins.size());
        auto nrows_of = [&](size_t w) { return std::max<long>(0, long(wins[w].toks.size()) - 1 - skip); };
        if (!write_ref) {
            std::ifstream f(ref_file, std::ios::binary);
            if (!f) throw std::runtime_error("cannot open reference " + ref_file);
            int hdr[4];
            f.read(reinterpret_cast<char *>(hdr), sizeof hdr);
            if (hdr[0] != 0x4b4c4431 || hdr[1] != K || size_t(hdr[2]) != wins.size() || hdr[3] != skip)
                throw std::runtime_error("reference file does not match the sets / K / skip");
            for (size_t w = 0; w < wins.size(); ++w) {
                const size_t n = size_t(nrows_of(w));
                ref[w].resize(n);
                ref_id[w].resize(n * K);
                ref_lg[w].resize(n * K);
                f.read(reinterpret_cast<char *>(ref[w].data()), std::streamsize(n * sizeof(RefRow)));
                f.read(reinterpret_cast<char *>(ref_id[w].data()), std::streamsize(n * K * 4));
                f.read(reinterpret_cast<char *>(ref_lg[w].data()), std::streamsize(n * K * 4));
            }
            if (!f) throw std::runtime_error("short reference file");
        } else {
            for (size_t w = 0; w < wins.size(); ++w) {
                const size_t n = size_t(nrows_of(w));
                ref[w].resize(n);
                ref_id[w].resize(n * K);
                ref_lg[w].resize(n * K);
            }
        }

        // score one configuration: per split Metrics (+ "all")
        auto run_config = [&](std::map<std::string, Metrics> &mt) {
            for (size_t w = 0; w < wins.size(); ++w) {
                const auto &tk = wins[w].toks;
                m.seq_start(0);
                Metrics &ms = mt[wins[w].split];
                Metrics &mn = mt["n:" + wins[w].name + "@" + std::to_string(w)];
                const long nr = nrows_of(w);
                std::vector<double> rk(size_t(nr), 0.0), rn(size_t(nr), 0.0), rt(size_t(nr), 0.0);
                std::vector<char> r1(size_t(nr), 0);
                auto cb = [&](size_t row0, int nrows, const float *lg) {
                    std::vector<std::thread> th;
                    for (int r = 0; r < nrows; ++r) {
                        const long pos = long(row0) + r;       // logits of position pos predict tk[pos+1]
                        if (pos < skip || pos >= long(tk.size()) - 1) continue;
                        const long ri = pos - skip;
                        th.emplace_back([&, r, pos, ri]() {
                            const float *l = lg + size_t(r) * V;
                            float mx = l[0];
                            int am = 0;
                            for (int v = 1; v < V; ++v)
                                if (l[v] > mx) mx = l[v], am = v;
                            double se = 0;
                            for (int v = 0; v < V; ++v) se += std::exp(double(l[v] - mx));
                            const double lse = double(mx) + std::log(se);
                            const double nll = lse - double(l[tk[size_t(pos + 1)]]);
                            if (write_ref) {
                                std::vector<int> idx(static_cast<size_t>(V));
                                for (int v = 0; v < V; ++v) idx[size_t(v)] = v;
                                std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
                                    return l[a] > l[b] || (l[a] == l[b] && a < b);
                                });
                                for (int k = 0; k < K; ++k) {
                                    ref_id[w][size_t(ri) * K + k] = idx[size_t(k)];
                                    ref_lg[w][size_t(ri) * K + k] = l[idx[size_t(k)]];
                                }
                                ref[w][size_t(ri)] = {float(lse), float(nll)};
                                rn[size_t(ri)] = nll;
                                rk[size_t(ri)] = 0;
                                r1[size_t(ri)] = 1;
                                return;
                            }
                            const double lr = ref[w][size_t(ri)].lse;
                            double kl = 0, pm = 0, qm = 0;
                            for (int k = 0; k < K; ++k) {
                                const double lp = double(ref_lg[w][size_t(ri) * K + k]) - lr;
                                const double lq = double(l[ref_id[w][size_t(ri) * K + k]]) - lse;
                                const double p = std::exp(lp);
                                kl += p * (lp - lq);
                                pm += p;
                                qm += std::exp(lq);
                            }
                            // the rest of the vocabulary as one lumped bin: a lower bound of the exact KL, tight when the
                            // tail follows the same shape (the top-K terms alone ignore the tail mass entirely)
                            if (pm < 1.0 - 1e-12 && qm < 1.0 - 1e-12) kl += (1.0 - pm) * std::log((1.0 - pm) / (1.0 - qm));
                            rk[size_t(ri)] = kl;
                            rn[size_t(ri)] = nll;
                            rt[size_t(ri)] = 1.0 - pm;
                            r1[size_t(ri)] = ref_id[w][size_t(ri) * K] == am;
                        });
                    }
                    for (auto &t : th) t.join();
                };
                if (!m.seq_score(0, tk.data(), tk.size(), cb)) throw std::runtime_error("seq_score: out of pages");
                if (!dump_name.empty() && wins[w].name == dump_name && !write_ref && !cur_cfg.empty()) {
                    std::ofstream df(dump_file, std::ios::app);
                    for (long i = 0; i < nr; ++i)
                        df << cur_cfg << ' ' << i + skip << ' ' << tk[size_t(i + skip + 1)] << ' ' << rk[size_t(i)] << ' '
                           << int(r1[size_t(i)]) << ' ' << rn[size_t(i)] << ' ' << ref[w][size_t(i)].nll << "\n";
                }
                for (long i = 0; i < nr; ++i) {
                    const double nr_ = ref[w][size_t(i)].nll;
                    ms.add(rk[size_t(i)], r1[size_t(i)], rn[size_t(i)], nr_, rt[size_t(i)], i + skip);
                    mn.add(rk[size_t(i)], r1[size_t(i)], rn[size_t(i)], nr_, rt[size_t(i)], i + skip);
                    mt["all"].add(rk[size_t(i)], r1[size_t(i)], rn[size_t(i)], nr_, rt[size_t(i)], i + skip);
                }
            }
        };

        if (write_ref) {
            std::map<std::string, Metrics> mt;
            const double t0 = now();
            run_config(mt);
            std::ofstream f(ref_file, std::ios::binary);
            int hdr[4] = {0x4b4c4431, K, int(wins.size()), skip};
            f.write(reinterpret_cast<const char *>(hdr), sizeof hdr);
            for (size_t w = 0; w < wins.size(); ++w) {
                f.write(reinterpret_cast<const char *>(ref[w].data()), std::streamsize(ref[w].size() * sizeof(RefRow)));
                f.write(reinterpret_cast<const char *>(ref_id[w].data()), std::streamsize(ref_id[w].size() * 4));
                f.write(reinterpret_cast<const char *>(ref_lg[w].data()), std::streamsize(ref_lg[w].size() * 4));
            }
            std::printf("reference written (%.1f s): %ld rows, ppl %.4f\n", now() - t0, mt["all"].rows,
                        std::exp(mt["all"].nll / double(mt["all"].rows)));
            return 0;
        }

        auto report = [&](const std::string &name, const std::vector<std::string> &groups,
                          std::map<std::string, Metrics> &mt, double secs) {
            json j;
            j["name"] = name;
            j["groups"] = groups;
            j["secs"] = secs;
            for (auto &kv : mt) j["sets"][kv.first] = kv.second.summary();
            const json &a = j["sets"]["all"];
            std::string per;
            for (auto &kv : mt)
                if (kv.first.rfind("n:", 0) == 0) {
                    char b[96];
                    std::snprintf(b, sizeof b, " %s %.4f", kv.first.c_str() + 2, kv.second.summary()["kld"].get<double>());
                    per += b;
                }
            std::printf("    per window:%s\n", per.c_str());
            std::printf("%-28s kld %.6f p99 %.5f max %.4f top1 %.4f ppl %.4f (ref %.4f) tail %.1e  %.1fs\n", name.c_str(),
                        a["kld"].get<double>(), a["kld_p99"].get<double>(), a["kld_max"].get<double>(), a["top1"].get<double>(),
                        a["ppl"].get<double>(), a["ppl_ref"].get<double>(), a["tail"].get<double>(), secs);
            std::printf("    kld by position <32 %.4f <128 %.4f <512 %.4f <1k %.4f <2k %.4f <4k %.4f >=4k %.4f\n", a["kld_pos"][0].get<double>(), a["kld_pos"][1].get<double>(), a["kld_pos"][2].get<double>(), a["kld_pos"][3].get<double>(), a["kld_pos"][4].get<double>(), a["kld_pos"][5].get<double>(), a["kld_pos"][6].get<double>());
            std::fflush(stdout);
            if (!out_file.empty()) {
                std::ofstream o(out_file, std::ios::app);
                o << j.dump() << "\n";
            }
        };
        auto parse_group = [&](const std::string &g, int &L, int &k) {
            // "L10.gate"
            const size_t dot = g.find('.');
            L = std::atoi(g.substr(1, dot - 1).c_str());
            const std::string kn = g.substr(dot + 1);
            for (k = 0; k < NKIND; ++k)
                if (kn == KIND[k]) return true;
            return false;
        };
        std::set<std::string> on;  // currently enabled groups
        auto apply = [&](const std::vector<std::string> &want) {
            std::set<std::string> w(want.begin(), want.end());
            for (auto it = on.begin(); it != on.end();) {
                if (!w.count(*it)) {
                    int L, k;
                    parse_group(*it, L, k);
                    m.fp4_set(L, k, false);
                    it = on.erase(it);
                } else ++it;
            }
            for (auto &g : w)
                if (!on.count(g)) {
                    int L, k;
                    if (!parse_group(g, L, k) || !m.fp4_set(L, k, true)) throw std::runtime_error("bad group " + g);
                    on.insert(g);
                }
        };
        // baseline (no groups on): kernel noise floor vs the reference file
        {
            std::map<std::string, Metrics> mt;
            const double t0 = now();
            run_config(mt);
            report("BASE_fp8", {}, mt, now() - t0);
        }
        if (single) {
            std::set<std::string> done;
            if (!out_file.empty()) {
                std::ifstream f(out_file);
                std::string line;
                while (std::getline(f, line))
                    if (!line.empty()) done.insert(json::parse(line)["name"].get<std::string>());
            }
            std::set<std::string> kinds;
            for (size_t p = 0; p < only_kinds.size();) {
                size_t q = only_kinds.find(',', p);
                if (q == std::string::npos) q = only_kinds.size();
                kinds.insert(only_kinds.substr(p, q - p));
                p = q + 1;
            }
            int l0 = 0, l1 = NL - 1;
            if (!only_layers.empty()) std::sscanf(only_layers.c_str(), "%d-%d", &l0, &l1);
            int ndone = 0;
            for (int L = l0; L <= l1; ++L)
                for (int k = 0; k < NKIND; ++k) {
                    const std::string g = "L" + std::to_string(L) + "." + KIND[k];
                    if (done.count(g) || (!kinds.empty() && !kinds.count(KIND[k]))) continue;
                    if (now() - t_start > max_seconds) {
                        std::printf("time budget reached after %d groups\n", ndone);
                        return 0;
                    }
                    if (!m.fp4_set(L, k, true)) continue;  // kind not present in this layer
                    m.fp4_set(L, k, false);
                    apply({g});
                    std::map<std::string, Metrics> mt;
                    const double t0 = now();
                    run_config(mt);
                    report(g, {g}, mt, now() - t0);
                    ++ndone;
                }
            apply({});
            std::printf("single sweep complete (%d groups this run)\n", ndone);
        }
        if (!plan_file.empty()) {
            std::ifstream f(plan_file);
            json plan = json::parse(f);
            std::set<std::string> done;
            if (!out_file.empty()) {
                std::ifstream g(out_file);
                std::string line;
                while (std::getline(g, line))
                    if (!line.empty()) done.insert(json::parse(line)["name"].get<std::string>());
            }
            for (auto &c : plan) {
                const std::string name = c["name"];
                if (done.count(name)) continue;
                if (now() - t_start > max_seconds) {
                    std::printf("time budget reached\n");
                    return 0;
                }
                std::vector<std::string> gl = c["groups"].get<std::vector<std::string>>();
                apply(gl);
                cur_cfg = name;
                std::map<std::string, Metrics> mt;
                const double t0 = now();
                run_config(mt);
                report(name, gl, mt, now() - t0);
            }
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

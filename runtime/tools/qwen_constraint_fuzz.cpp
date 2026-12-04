// CPU test of the Qwen4 structured-output constraint: random "model" (64 random candidate ids per step, like the
// sampler's top-K) + the worker's filter/forced logic; prints one generated answer per line.
// usage: qwen_constraint_fuzz tiktoken.model response_format.json N [seed]
#include "behemoth/qwen_constraint.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
using namespace behemoth;
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    std::ifstream f(argv[2]);
    std::stringstream ss;
    ss << f.rdbuf();
    auto vocab = QVocab::load_tiktoken(argv[1], 248320);
    auto gr = std::make_shared<QGrammar>(response_format_gbnf(ss.str()));
    const int n = std::atoi(argv[3]);
    std::mt19937_64 rng(argc > 4 ? std::atoll(argv[4]) : 1);
    const int stop = 248046;
    double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    long steps = 0, forced = 0;
    for (int k = 0; k < n; ++k) {
        QConstraint c(vocab, gr, {248044, 248046}, 248000, true);
        std::string out;
        for (int i = 0; i < 800; ++i) {
            std::vector<int> cand;
            for (int j = 0; j < 64; ++j) cand.push_back(int((rng() % 4 == 0 ? rng() % 150000 : rng() % 3000)));
            std::vector<int> ok;
            for (int id : cand) if (c.accepts(id)) ok.push_back(id);
            // bias: a model that likes closing: include the stop id among candidates
            if (c.accepts(stop)) ok.push_back(stop);
            int t;
            if (ok.empty()) { t = c.forced(c.state()); ++forced; }
            else t = ok[rng() % ok.size()];
            ++steps;
            if (t == stop || t == 248044) { out = "\x01" + out; break; }
            if (!c.advance(t)) { std::cerr << "advance failed\n"; return 1; }
            out += vocab->bytes[size_t(t)];
        }
        if (out.empty() || out[0] != 1) out = "\x02" + out;
        std::cout << out << std::string(1, 0);
    }
    double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    std::cerr << steps << " steps, " << forced << " forced scans, " << (t1 - t0) * 1e6 / double(steps) << " us/step\n";
}

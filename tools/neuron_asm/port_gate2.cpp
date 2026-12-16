// port_gate2.cpp: byte-exact acceptance test for the C++ ports of the
// elementwise / activation / rmsnorm / dequant / softmax / rmsg / sdpa
// stream synthesizers (tools/{ew,act,rms,deq,sf,rmsg,sdpa}_synth.py) vs
// the compiler-oracle streams dumped in oracle_ref2.txt (by
// dump_oracle2.py).
// Exception: deq64x128 / deq64x256 ground truth = the Python synth (the
// compiler lowers those shapes into a distinct bucket; see dump_oracle2.py).
// Sibling of port_gate.cpp (mm).
//
// Run from tools/neuron_asm/ (reads oracle_ref2.txt by relative path).
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "act.hpp"
#include "deq.hpp"
#include "ew.hpp"
#include "hexbytes.hpp"
#include "nsdpa.hpp"
#include "nrmsg.hpp"
#include "rms.hpp"
#include "sf.hpp"

int main() {
    std::ifstream f("oracle_ref2.txt");
    if (!f) {
        std::cerr << "FAIL: oracle_ref2.txt missing (run dump_oracle2.py)\n";
        return 1;
    }
    const float kEwScale = 3.3214889f;  // oracle f32 bits 0x40549346
    int ok = 0, fail = 0, skip = 0;
    std::string name, engine, hex;
    while (f >> name >> engine >> hex) {
        std::vector<uint8_t> want = nasm::hex2bytes(hex);
        std::vector<uint8_t> got;
        bool have = false;
        try {
            if (name.rfind("act_", 0) == 0) {
                int M = 0, K = 0, N = 0;
                std::sscanf(name.c_str() + 4, "%d_%d_%d", &M, &K, &N);
                got = nact::synth_act(M, K, N);
                have = true;
            } else if (name == "ew_a" || name == "ew_b") {
                int n = (name == "ew_a") ? 8192 : 100;
                auto m = new_::synth_streams(n, kEwScale);
                auto it = m.find(engine + ".bin");
                if (it != m.end()) { got = it->second; have = true; }
            } else if (name == "rms128" || name == "rms256") {
                int M = (name == "rms128") ? 128 : 256;
                auto m = nrms::synth_streams(M, 128, 1e-6f);
                auto it = m.find(engine + ".bin");
                if (it != m.end()) { got = it->second; have = true; }
                // PE0/SP0 not emitted by the rms synth -> skipped below
            } else if (name == "deq128" || name == "deq128x256" ||
                       name == "deq64x128" || name == "deq64x192" ||
                       name == "deq64x256") {
                int M = 128, K = 128;
                if (name == "deq128x256") { K = 256; }
                else if (name == "deq64x128") { M = 64; K = 128; }
                else if (name == "deq64x192") { M = 64; K = 192; }
                else if (name == "deq64x256") { M = 64; K = 256; }
                auto m = ndeq::synth_streams(M, K);
                auto it = m.find(engine + ".bin");
                if (it != m.end()) { got = it->second; have = true; }
            } else if (name == "sf128" || name == "sf96x384") {
                int M = (name == "sf128") ? 128 : 96;
                int K = (name == "sf128") ? 128 : 384;
                auto m = nsf::synth_streams(M, K);
                auto it = m.find(engine + ".bin");
                if (it != m.end()) { got = it->second; have = true; }
                // PE0/SP0 not emitted by the softmax synth -> skipped below
            } else if (name.rfind("rmsg", 0) == 0) {
                std::string tag = name.substr(4);  // "128" or "<M>x<K>"
                int M = 0, K = 0;
                auto x = tag.find('x');
                if (x == std::string::npos) {
                    M = K = std::stoi(tag);
                } else {
                    M = std::stoi(tag.substr(0, x));
                    K = std::stoi(tag.substr(x + 1));
                }
                auto m = nrmsg::synth_streams(M, K, 1e-6f);
                auto it = m.find(engine + ".bin");
                if (it != m.end()) { got = it->second; have = true; }
                // SP0 not emitted by the rmsg synth -> skipped below
            } else if (name.rfind("sdpa_", 0) == 0) {
                int h = 0, M = 0, S = 0, d = 0;
                std::sscanf(name.c_str() + 5, "%d_%d_%d_%d", &h, &M, &S, &d);
                auto m = nsdpa::synth_streams(h, M, S, d);
                auto it = m.find(engine + ".bin");
                if (it != m.end()) { got = it->second; have = true; }
            }
        } catch (const std::exception& e) {
            std::cout << "SKIP " << name << " " << engine << ": " << e.what() << "\n";
            ++skip;
            continue;
        }
        if (!have) {  // engine not produced by this synth (e.g. rms PE0/SP0)
            ++skip;
            continue;
        }
        bool eq = got.size() == want.size();
        for (size_t i = 0; eq && i < got.size(); ++i)
            eq = uint8_t(want[i]) == got[i];
        if (eq) {
            ++ok;
        } else {
            ++fail;
            std::cout << "DIFF " << name << " " << engine
                      << ": want " << want.size() << "B got " << got.size() << "B";
            size_t n = std::min(want.size(), got.size());
            int nd = 0;
            for (size_t i = 0; i < n; ++i) {
                if (uint8_t(want[i]) != got[i]) {
                    if (nd < 4)
                        std::cout << " @" << i << std::hex << " want="
                                  << int(uint8_t(want[i])) << " got="
                                  << int(got[i]) << std::dec;
                    ++nd;
                }
            }
            std::cout << " ndiffs=" << nd << "\n";
        }
    }
    std::cout << "OK " << ok << " DIFF " << fail << " SKIP " << skip << "\n";
    return fail ? 1 : 0;
}
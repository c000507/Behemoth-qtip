// test_rmsg.cpp: byte-exact gate for nrmsg vs the 8 frozen rmsg oracles.
//   g++ -std=c++20 -O2 -I. test_rmsg.cpp -o test_rmsg && ./test_rmsg ../oracle_sg00
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "nrmsg.hpp"

static std::vector<uint8_t> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f),
                                std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
    std::string base = argc > 1 ? argv[1] : "../oracle_sg00";
    static const int SH[] = {128, 256, 384, 512, 128, 128, 128, 256};
    static const int KK[] = {128, 128, 128, 128, 256, 384, 512, 256};
    static const char* TAG[] = {"128", "256x128", "384x128", "512x128",
                                "128x256", "128x384", "128x512", "256x256"};
    int ok = 0, bad = 0;
    for (int i = 0; i < 8; ++i) {
        int M = SH[i], K = KK[i];
        std::string dir = base + "/rmsg" + TAG[i];
        struct E { const char* name; std::vector<uint8_t> got; };
        std::vector<E> es = {
            {"DVE0.bin", nrmsg::synth_dve(M, K)},
            {"Pool0.bin", nrmsg::synth_pool(M, K)},
            {"PE0.bin", nrmsg::synth_pe(M, K)},
            {"Activation0.bin", nrmsg::synth_act(M, K)},
        };
        for (const auto& e : es) {
            auto want = slurp(dir + "/" + e.name);
            if (e.got == want) { ++ok; continue; }
            ++bad;
            size_t n = std::min(e.got.size(), want.size());
            std::printf("DIFF %dx%d %s fam=%s len %zu/%zu\n", M, K, e.name,
                        nrmsg::family_b(M, K) ? "B" : "A", e.got.size(), want.size());
            int shown = 0;
            for (size_t j = 0; j < n && shown < 8; ++j) {
                if (e.got[j] == want[j]) continue;
                std::printf("   u%zu+%2zu got %02x want %02x\n", j / 64, j % 64,
                            e.got[j], want[j]);
                ++shown;
            }
        }
    }
    std::printf("OK %d DIFF %d\n", ok, bad);
    return bad ? 1 : 0;
}
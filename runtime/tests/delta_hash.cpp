// FNV hashes of the DeltaNet kernels' outputs for the 27B head counts (TP shard 8 QK / 24 V): run against two builds to
// show the silu-gate path is bit-identical (q_delta_chunk2 prefill + q_delta_b decode + q_delta_bt verify).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen_batch.hpp"

using namespace behemoth;
static uint64_t fnv(const void *p, size_t n, uint64_t h = 1469598103934665603ull) {
    const unsigned char *c = static_cast<const unsigned char *>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ c[i]) * 1099511628211ull;
    return h;
}
static uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int cfg = 0; cfg < 2; ++cfg) {
        const int nk = cfg ? 16 : 8, nv = cfg ? 48 : 24, cd = 2 * nk * 128 + nv * 128, V = nv * 128, K = 4, T = 150;
        const long W = long(cd) + V + 2 * nv;
        std::vector<float> qkvz(size_t(T + 4) * size_t(W)), adt(size_t(2 * nv)), ring(size_t(cd) * K), S(size_t(nv) * 128 * 128);
        for (auto &x : qkvz) x = nd(rng);
        for (auto &x : ring) x = nd(rng);
        for (auto &x : S) x = nd(rng) * 0.05f;
        for (auto &x : adt) x = nd(rng) * 0.5f;
        std::vector<uint16_t> cw(size_t(cd) * K), dn(128);
        for (auto &x : cw) x = f2bf(nd(rng) * 0.4f);
        for (auto &x : dn) x = f2bf(1.f + nd(rng) * 0.1f);
        DeviceBuffer<float> dq, dring, dS, dadt, cv(size_t(T + 4) * cd);
        DeviceBuffer<uint16_t> dcw, ddn, out(size_t(T + 4) * V);
        dq.upload(qkvz);
        dring.upload(ring);
        dS.upload(S);
        dadt.upload(adt);
        dcw.upload(cw);
        ddn.upload(dn);
        q_delta_chunk2(dq.data(), dcw.data(), ddn.data(), dadt.data(), dring.data(), dS.data(), out.data(), cv.data(), T, 5, cd, V, nk, nv, K, 1e-6f, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto o = out.download();
        auto s = dS.download();
        auto r = dring.download();
        std::printf("cfg %d chunk: out %016llx state %016llx ring %016llx\n", cfg, (unsigned long long)fnv(o.data(), size_t(T) * V * 2),
                    (unsigned long long)fnv(s.data(), s.size() * 4), (unsigned long long)fnv(r.data(), r.size() * 4));
        // decode: 3 rows (slots 0..2 use entries 0..2: state / ring copied from entry 0 + noise) via q_delta_b
        const int bmax = 8, B = 3;
        std::vector<int> meta(size_t(8) * bmax, 0);
        for (int b = 0; b < B; ++b) meta[size_t(bmax + b)] = b, meta[size_t(2 * bmax + b)] = 5 + T + b, meta[size_t(3 * bmax + b)] = b;
        std::vector<float> rings(size_t(B) * cd * K), Ss(size_t(B) * nv * 128 * 128);
        for (int b = 0; b < B; ++b) {
            std::memcpy(&rings[size_t(b) * cd * K], r.data(), r.size() * 4);
            std::memcpy(&Ss[size_t(b) * nv * 128 * 128], s.data(), s.size() * 4);
        }
        DeviceBuffer<float> dr2, dS2, drow;
        dr2.upload(rings);
        dS2.upload(Ss);
        drow.upload(std::vector<float>(qkvz.begin() + long(T) * W, qkvz.begin() + long(T + B) * W));
        DeviceBuffer<int> dmeta;
        dmeta.upload(meta);
        DeviceBuffer<uint16_t> o1(size_t(B) * V);
        q_delta_b(drow.data(), dcw.data(), ddn.data(), dadt.data(), dr2.data(), dS2.data(), o1.data(), dmeta.data(), bmax, B, cd, V, nk, nv, K, 1e-6f, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto ob = o1.download();
        auto s2 = dS2.download();
        std::printf("cfg %d decode: out %016llx state %016llx\n", cfg, (unsigned long long)fnv(ob.data(), ob.size() * 2), (unsigned long long)fnv(s2.data(), s2.size() * 4));
        // verify rows: 1 sequence, T = 3 rows (entry 0 state, snapshots entries 1, 2)
        dr2.upload(rings);
        dS2.upload(Ss);
        std::vector<int> meta2(size_t(8) * bmax, 0);
        for (int t = 0; t < 3; ++t) meta2[size_t(bmax + t)] = 0, meta2[size_t(2 * bmax + t)] = 5 + T + t, meta2[size_t(3 * bmax + t)] = 0, meta2[size_t(4 * bmax + t)] = 1 + t;
        dmeta.upload(meta2);
        DeviceBuffer<float> cv2(size_t(3) * cd);
        DeviceBuffer<uint16_t> o3(size_t(3) * V);
        q_delta_bt(drow.data(), dcw.data(), ddn.data(), dadt.data(), dr2.data(), dS2.data(), o3.data(), cv2.data(), dmeta.data(), bmax, 1, 3, cd, V, nk, nv, K, 1e-6f, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        auto o3h = o3.download();
        auto s3 = dS2.download();
        std::printf("cfg %d verify: out %016llx state %016llx\n", cfg, (unsigned long long)fnv(o3h.data(), o3h.size() * 2), (unsigned long long)fnv(s3.data(), s3.size() * 4));
    }
    return 0;
}

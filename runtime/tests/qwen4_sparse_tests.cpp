// GPU tests of the Qwen4 QSA sparse-attention kernels. usage: qwen4_sparse_tests <datadir from qwen4_sparse_ref.py> [selftest]
//   qwen4_sparse_tests selftest            : data-free tests (top-k vs CPU sort incl. ties, tie rule, invariances on random data)
//   qwen4_sparse_tests <dir>               : + comparison with the Python reference (indexer q / keys, selection, attention)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen4_sparse.hpp"

using namespace behemoth;

static int g_fail = 0;
#define CHECK(c, ...)                         \
    do {                                      \
        if (!(c)) {                           \
            ++g_fail;                         \
            std::printf("FAIL: " __VA_ARGS__); \
            std::printf("\n");                \
        }                                     \
    } while (0)

template <class T> static std::vector<T> readf(const std::string &p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) {
        std::printf("cannot open %s\n", p.c_str());
        std::exit(2);
    }
    const size_t n = size_t(f.tellg());
    std::vector<T> v(n / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char *>(v.data()), std::streamsize(n));
    return v;
}
static float bf2f(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
template <class T> static DeviceBuffer<T> up(const std::vector<T> &v) {
    DeviceBuffer<T> d;
    d.upload(v);
    return d;
}
template <class T> static std::vector<T> down(const T *p, size_t n) {
    std::vector<T> v(n);
    HIP_CHECK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
}
static void dsync() { HIP_CHECK(hipDeviceSynchronize()); }

// ------------------------------------------------------------------------------------------------ top-k vs CPU
static std::vector<int> cpu_topk(const float *s, int V) {
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return s[a] > s[b]; });  // ties: lower index first
    idx.resize(Q4S_BUDGET);
    std::sort(idx.begin(), idx.end());
    return idx;
}
static void test_topk(std::mt19937 &rng) {
    const int Vs[] = {513, 514, 600, 1023, 1024, 1025, 2049, 5000, 16384, 50001};
    int bad = 0, total = 0;
    for (int mode = 0; mode < 6; ++mode)
        for (int V : Vs) {
            const long ld = 50016;
            std::vector<float> sc(ld, 0.f);
            std::uniform_real_distribution<float> u(0.f, 3.f);
            for (int i = 0; i < V; ++i) {
                float x = u(rng);
                switch (mode) {
                case 0: break;                                     // distinct
                case 1: x = std::floor(x * 4.f) / 4.f; break;     // 12 levels: massive ties
                case 2: x = (rng() % 100 < 90) ? 0.f : x; break;   // 90% exact zeros (relu)
                case 3: x = 1.5f; break;                           // all equal
                case 4: x = (rng() % 2) ? 1.f : 2.f; break;        // two levels around the cut
                case 5: x = std::nextafterf(1.f, 2.f) * float(1 + rng() % 3); break;  // adjacent floats
                }
                sc[i] = x;
            }
            const int pos = 4 * V;  // (pos + 1) / 4 == V
            DeviceBuffer<float> dsc = up(sc);
            DeviceBuffer<int> dpos = up(std::vector<int>{pos}), dsel(Q4S_BUDGET);
            q4s_topk(dsc.data(), ld, dpos.data(), 0, 1, dsel.data(), nullptr);
            dsync();
            const auto got = down(dsel.data(), Q4S_BUDGET), ref = cpu_topk(sc.data(), V);
            ++total;
            if (got != ref) ++bad;
        }
    CHECK(bad == 0, "topk: %d of %d cases differ from the CPU stable sort (score desc, index asc)", bad, total);
    std::printf("topk vs CPU sort (6 distributions x 10 sizes incl. ties): %d / %d exact\n", total - bad, total);
}

// ------------------------------------------------------------------------------------------------ problem setup
struct Prob {
    int T = 0, G = 0, nq = 16, nkv = 2, slots = 2, maxpages = 0, pages_total = 0;
    std::vector<uint16_t> qk, qln, kln;
    std::vector<int> ptab;  // [slots][maxpages]
    DeviceBuffer<uint16_t> dqk, dqln, dkln, dkidx, dring, dqidx;
    DeviceBuffer<int> dptab, dslot, dpos;
};
static void make_ptab(Prob &p, std::mt19937 &rng) {
    p.maxpages = (p.T + 63) / 64 + 1;
    p.pages_total = p.maxpages * p.slots;
    std::vector<int> perm(p.pages_total);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    p.ptab.assign(perm.begin(), perm.end());
    p.dptab = up(p.ptab);
}
static void alloc_idx(Prob &p) {
    p.dkidx.resize(size_t(p.pages_total) * Q4S_GROUPS_PER_PAGE * Q4S_IDX_DIM);
    HIP_CHECK(hipMemset(p.dkidx.data(), 0, p.dkidx.bytes()));
    p.dring.resize(size_t(p.slots) * Q4S_RING * Q4S_IDX_DIM);
    HIP_CHECK(hipMemset(p.dring.data(), 0, p.dring.bytes()));
    p.dqidx.resize(size_t(p.T) * Q4S_IDX_HEADS * Q4S_IDX_DIM);
    HIP_CHECK(hipMemset(p.dqidx.data(), 0, p.dqidx.bytes()));
}
// append rows [s, e) of `slot` in one launch
static void append_range(Prob &p, int slot, int s, int e) {
    DeviceBuffer<int> sl(e - s), ps(e - s);
    q4s_fill_rows(sl.data(), ps.data(), e - s, slot, s, nullptr);
    q4s_index_append(p.dqk.data() + size_t(s) * Q4S_QK_WIDTH, Q4S_QK_WIDTH, sl.data(), ps.data(), e - s, p.dqln.data(), p.dkln.data(), 1e-6f, 1e7f,
                     p.dptab.data(), p.maxpages, p.dkidx.data(), p.dring.data(), p.dqidx.data() + size_t(s) * 512, nullptr);
    dsync();
}
static void append_chunks(Prob &p, int slot, const std::vector<int> &sizes, int tail_single) {
    int s = 0;
    for (size_t i = 0; s < p.T - tail_single; i = (i + 1) % sizes.size()) {
        const int e = std::min(p.T - tail_single, s + sizes[i]);
        append_range(p, slot, s, e);
        s = e;
    }
    for (; s < p.T; ++s) append_range(p, slot, s, s + 1);
}
// pool bits of the used groups of a slot
static std::vector<uint16_t> pool_of(Prob &p, int slot) {
    const int G = p.T / 4;
    std::vector<uint16_t> out(size_t(G) * 128);
    const auto all = down(p.dkidx.data(), p.dkidx.size());
    for (int g = 0; g < G; ++g) {
        const size_t row = size_t(p.ptab[size_t(slot) * p.maxpages + g / 16]) * 16 + g % 16;
        std::memcpy(&out[size_t(g) * 128], &all[row * 128], 256);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ select helpers
struct Sel {
    std::vector<int> sel;  // [rows][512]
};
static std::vector<int> run_select(Prob &p, const std::vector<int> &slot, const std::vector<int> &pos, int T, size_t scratch_bytes = 0) {
    const int rows = int(pos.size());
    DeviceBuffer<int> dsl = up(slot), dps = up(pos), dsel(size_t(rows) * Q4S_BUDGET);
    std::vector<int> init(size_t(rows) * Q4S_BUDGET, -7);
    dsel.upload(init);
    // qidx for the rows: gather from the full qidx by position
    std::vector<uint16_t> qi(size_t(rows) * 512);
    const auto all = down(p.dqidx.data(), p.dqidx.size());
    for (int r = 0; r < rows; ++r) std::memcpy(&qi[size_t(r) * 512], &all[size_t(pos[r]) * 512], 1024);
    DeviceBuffer<uint16_t> dq = up(qi);
    const size_t need = q4s_select_scratch_bytes(rows, p.T);
    DeviceBuffer<float> scr((scratch_bytes ? scratch_bytes : need) / 4);
    q4s_select(dq.data(), dsl.data(), dps.data(), rows, T, p.dptab.data(), p.maxpages, p.dkidx.data(), p.T, scr.data(), scr.bytes(), dsel.data(), nullptr);
    dsync();
    return down(dsel.data(), dsel.size());
}

// ------------------------------------------------------------------------------------------------ attention helpers
struct KvHost {
    std::vector<uint8_t> k8, v8;  // pool [pages_total*64][nkv][256]
    std::vector<float> ks, vs;    // [pages_total*64][nkv]
};
static KvHost build_pool(const Prob &p, const std::vector<uint8_t> &k8, const std::vector<uint8_t> &v8, const std::vector<float> &ks, const std::vector<float> &vs,
                         int nkv_all, int head0, int nkv) {
    KvHost h;
    const size_t rows = size_t(p.pages_total) * 64;
    h.k8.assign(rows * nkv * 256, 0);
    h.v8 = h.k8;
    h.ks.assign(rows * nkv, 0.f);
    h.vs = h.ks;
    for (int s = 0; s < p.slots; ++s)
        for (int t = 0; t < p.T; ++t) {
            const size_t pr = size_t(p.ptab[size_t(s) * p.maxpages + t / 64]) * 64 + t % 64;
            for (int j = 0; j < nkv; ++j) {
                const size_t src = size_t(t) * nkv_all + head0 + j;
                std::memcpy(&h.k8[(pr * nkv + j) * 256], &k8[src * 256], 256);
                std::memcpy(&h.v8[(pr * nkv + j) * 256], &v8[src * 256], 256);
                h.ks[pr * nkv + j] = ks[src];
                h.vs[pr * nkv + j] = vs[src];
            }
        }
    return h;
}

int main(int argc, char **argv) {
    std::mt19937 rng(11);
    std::string dir = argc > 1 ? argv[1] : "selftest";
    test_topk(rng);
    if (dir == "selftest") {
        std::printf(g_fail ? "FAILED (%d)\n" : "ALL OK\n", g_fail);
        return g_fail ? 1 : 0;
    }
    // ---- data
    Prob p;
    long T_ = 0, G_ = 0, R_ = 0, nq_ = 0, nkv_ = 0;
    {
        std::ifstream f(dir + "/meta.json");
        std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto num = [&](const char *key) {
            const size_t k = s.find(std::string("\"") + key + "\"");
            return std::strtol(s.c_str() + s.find(':', k) + 1, nullptr, 10);
        };
        T_ = num("T"), G_ = num("G"), R_ = num("R"), nq_ = num("nq"), nkv_ = num("nkv");
    }
    p.T = int(T_), p.G = int(G_), p.nq = int(nq_), p.nkv = int(nkv_);
    const int R = int(R_);
    p.qk = readf<uint16_t>(dir + "/qk.bf16");
    p.qln = readf<uint16_t>(dir + "/qln.bf16");
    p.kln = readf<uint16_t>(dir + "/kln.bf16");
    p.dqk = up(p.qk);
    p.dqln = up(p.qln);
    p.dkln = up(p.kln);
    const auto rows = readf<int>(dir + "/rows.i32");
    const auto ref_qidx = readf<uint16_t>(dir + "/ref_qidx.bf16");
    const auto ref_kg = readf<float>(dir + "/ref_kg.f32");
    const auto ref_sc = readf<float>(dir + "/ref_scores.f32");
    const auto ref_sel = readf<int>(dir + "/ref_sel.i32");
    const auto ref_out = readf<float>(dir + "/ref_out.f32");
    std::printf("T %d groups %d check rows %d nq %d nkv %d\n", p.T, p.G, R, p.nq, p.nkv);
    make_ptab(p, rng);
    alloc_idx(p);

    // ---- A. indexer append: chunk-invariance + vs reference
    const int tail_single = std::min(p.T / 4, 300);
    append_chunks(p, 0, {2048}, 0);  // slot 0: 2048-row chunks
    const auto pool0 = pool_of(p, 0);
    const auto qidx0 = down(p.dqidx.data(), p.dqidx.size());
    {
        HIP_CHECK(hipMemset(p.dqidx.data(), 0, p.dqidx.bytes()));
        std::vector<int> odd = {1, 3, 4, 5, 7, 8, 13, 1000, 37, 2, 4093, 6, 61, 2048, 9};
        append_chunks(p, 1, odd, tail_single);  // slot 1: ragged chunks + single-row tail (decode style)
        const auto pool1 = pool_of(p, 1);
        const auto qidx1 = down(p.dqidx.data(), p.dqidx.size());
        CHECK(pool0 == pool1, "index append: compressed keys differ between 2048-row chunking and ragged / decode-style chunking");
        CHECK(qidx0 == qidx1, "index append: indexer queries differ between chunkings");
        std::printf("index append: chunking invariance (2048 | ragged + %d single rows): keys %s, queries %s\n", tail_single, pool0 == pool1 ? "bit-exact" : "DIFFER",
                    qidx0 == qidx1 ? "bit-exact" : "DIFFER");
    }
    {
        double mx = 0, ref_mx = 0;
        size_t bad = 0;
        for (size_t g = 0; g < size_t(p.G); ++g)
            for (int d = 0; d < 128; ++d) {
                const double a = bf2f(pool0[g * 128 + d]), b = ref_kg[g * 128 + d];
                mx = std::max(mx, std::fabs(a - b));
                ref_mx = std::max(ref_mx, std::fabs(b));
                if (std::fabs(a - b) > 0.0079 * std::fabs(b) + 1e-6) ++bad;  // 2 bf16 ulps
            }
        std::printf("compressed keys vs reference: max abs err %.4g (max |ref| %.3g), %zu of %d elements beyond 2 bf16 ulp\n", mx, ref_mx, bad, p.G * 128);
        CHECK(mx < 0.02 * ref_mx, "compressed keys: max abs err %.4g vs max|ref| %.4g", mx, ref_mx);
        double qm = 0, qrm = 0;
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < 512; ++j) {
                const double a = bf2f(qidx0[size_t(rows[r]) * 512 + j]), b = bf2f(ref_qidx[size_t(r) * 512 + j]);
                qm = std::max(qm, std::fabs(a - b));
                qrm = std::max(qrm, std::fabs(b));
            }
        std::printf("indexer queries vs reference: max abs err %.4g (max |ref| %.3g)\n", qm, qrm);
        CHECK(qm < 0.02 * qrm, "indexer q: max abs err %.4g", qm);
    }

    // ---- B. selection on the check rows (decode style, rows alternate slots 0 / 1)
    std::vector<int> slotv(R), posv(rows.begin(), rows.end());
    for (int r = 0; r < R; ++r) slotv[r] = r & 1;
    const auto sel = run_select(p, slotv, posv, 1);
    {
        int sparse_rows = 0, exact = 0, near_tie = 0, hard = 0;
        long symdiff = 0;
        for (int r = 0; r < R; ++r) {
            const int V = (posv[r] + 1) / 4;
            if (V <= Q4S_BUDGET) continue;
            ++sparse_rows;
            std::vector<int> mine(sel.begin() + size_t(r) * 512, sel.begin() + size_t(r + 1) * 512), refs(ref_sel.begin() + size_t(r) * 512, ref_sel.begin() + size_t(r + 1) * 512);
            CHECK(std::is_sorted(mine.begin(), mine.end()) && std::adjacent_find(mine.begin(), mine.end()) == mine.end() && mine.front() >= 0 && mine.back() < V,
                  "select: row pos %d: indices not strictly ascending / out of range", posv[r]);
            if (mine == refs) {
                ++exact;
                continue;
            }
            // set differences: allowed only for near-ties of the reference scores (kth score +- tol)
            const float *sc = &ref_sc[size_t(r) * p.G];
            std::vector<float> s(sc, sc + V);
            std::vector<float> srt = s;
            std::sort(srt.begin(), srt.end(), std::greater<float>());
            const float kth = srt[Q4S_BUDGET - 1], tol = 0.02f * std::max(kth, 1e-3f);
            std::vector<char> in_mine(V, 0), in_ref(V, 0);
            for (int g : mine) in_mine[g] = 1;
            for (int g : refs) in_ref[g] = 1;
            bool ok = true;
            for (int g = 0; g < V; ++g)
                if (in_mine[g] != in_ref[g]) {
                    ++symdiff;
                    if (std::fabs(s[g] - kth) > tol) ok = false;
                }
            ok ? ++near_tie : ++hard;
        }
        std::printf("selection vs reference (%d sparse rows, decode kernel): %d identical sets, %d differ only at near-ties (|score - kth| <= 2%%), %d with a real violation; %ld group diffs\n",
                    sparse_rows, exact, near_tie, hard, symdiff);
        CHECK(hard == 0, "selection: %d rows differ from the reference beyond near-ties", hard);
    }

    // ---- C. row-group invariance: T = 1 / 4 / 16 / 32 and tiny scratch -> bit-identical selections (prefill == decode)
    if (p.T > 2200) {
        const int W = 96, p0 = p.T - W;
        std::vector<int> sl(W, 0), ps(W);
        std::iota(ps.begin(), ps.end(), p0);
        const auto s1 = run_select(p, sl, ps, 1);
        bool ok = true;
        for (int T : {4, 16, 32}) ok = ok && (run_select(p, sl, ps, T) == s1);
        const auto s2 = run_select(p, sl, ps, 16, q4s_select_scratch_bytes(32, p.T));  // sub-batches of 32 rows
        ok = ok && (s2 == s1);
        CHECK(ok, "selection differs between rows_per_group 1 / 4 / 16 / 32 or sub-batching");
        std::printf("selection row-group / sub-batch invariance (T=1,4,16,32, 32-row scratch): %s\n", ok ? "bit-exact" : "DIFFER");
        // prefix-cache split: rows scored when only a prefix of the prompt exists == rows scored with everything present
        // (rows never see groups beyond (pos + 1) / 4) -> compare with a pool built only from the first p0 + 1 rows
        Prob q2;
        q2.T = p0 + 1;
        q2.slots = 1;
        q2.qk = std::vector<uint16_t>(p.qk.begin(), p.qk.begin() + size_t(q2.T) * 640);
        q2.dqk = up(q2.qk);
        q2.dqln = up(p.qln);
        q2.dkln = up(p.kln);
        make_ptab(q2, rng);
        alloc_idx(q2);
        append_chunks(q2, 0, {777}, 0);
        const auto s3 = run_select(q2, {0}, {p0}, 1);
        const bool same = std::equal(s3.begin(), s3.end(), s1.begin());
        CHECK(same, "selection of row %d differs when the prompt ends at that row (prefix-cache split)", p0);
        std::printf("prefix-cache split (prompt ending at the row vs full prompt): %s\n", same ? "bit-exact" : "DIFFER");
    }

    // ---- D. attention vs reference: TP1 layout (16 Q / 2 KV) and one TP2 rank (8 Q / 1 KV, rank 0 and 1)
    const auto k8 = readf<uint8_t>(dir + "/k8.u8"), v8 = readf<uint8_t>(dir + "/v8.u8");
    const auto ks = readf<float>(dir + "/ks.f32"), vs = readf<float>(dir + "/vs.f32");
    const auto qh = readf<uint16_t>(dir + "/q.bf16"), gh = readf<uint16_t>(dir + "/gate.bf16");
    DeviceBuffer<int> dsel = up(sel), dsl = up(slotv), dps = up(posv);
    // use the reference's selection for rows whose sets differ (near-ties), so the attention comparison isolates the attention kernel
    std::vector<int> sel_use = sel;
    for (int r = 0; r < R; ++r)
        if ((posv[r] + 1) / 4 > Q4S_BUDGET) std::copy(ref_sel.begin() + size_t(r) * 512, ref_sel.begin() + size_t(r + 1) * 512, sel_use.begin() + size_t(r) * 512);
    DeviceBuffer<int> dsel_use = up(sel_use);
    struct Cfg {
        int nq, nkv, head0, qhead0;
        const char *name;
    };
    std::vector<uint16_t> out_prev;
    for (const Cfg cfg : {Cfg{16, 2, 0, 0, "TP1 16Q/2KV"}, Cfg{8, 1, 0, 0, "TP2 rank0 8Q/1KV"}, Cfg{8, 1, 1, 8, "TP2 rank1 8Q/1KV"}}) {
        const KvHost kh = build_pool(p, k8, v8, ks, vs, p.nkv, cfg.head0, cfg.nkv);
        DeviceBuffer<uint8_t> dk = up(kh.k8), dv = up(kh.v8);
        DeviceBuffer<float> dks = up(kh.ks), dvs = up(kh.vs);
        QKvCache kv;
        kv.k = dk.data();
        kv.v = dv.data();
        kv.ks = dks.data();
        kv.vs = dvs.data();
        std::vector<uint16_t> q(size_t(R) * cfg.nq * 256), g(size_t(R) * cfg.nq * 256);
        for (int r = 0; r < R; ++r)
            for (int h = 0; h < cfg.nq; ++h) {
                std::memcpy(&q[(size_t(r) * cfg.nq + h) * 256], &qh[(size_t(r) * p.nq + cfg.qhead0 + h) * 256], 512);
                std::memcpy(&g[(size_t(r) * cfg.nq + h) * 256], &gh[(size_t(r) * p.nq + cfg.qhead0 + h) * 256], 512);
            }
        DeviceBuffer<uint16_t> dq = up(q), dg = up(g), dout(size_t(R) * cfg.nq * 256);
        Q4sQView qv;
        qv.q = dq.data();
        qv.q_row = long(cfg.nq) * 256;
        qv.q_head = 256;
        qv.gate = dg.data();
        qv.g_row = long(cfg.nq) * 256;
        qv.g_head = 256;
        const size_t sb = q4s_attn_scratch_bytes(R, cfg.nq);
        DeviceBuffer<float> scr(sb / 4);
        q4s_attn(qv, kv, dsl.data(), dps.data(), R, dsel_use.data(), p.dptab.data(), p.maxpages, cfg.nq, cfg.nkv, 1.f / 16.f, scr.data(), sb, dout.data(), nullptr);
        dsync();
        const auto o = down(dout.data(), dout.size());
        double mxa = 0, num = 0, den = 0, mxref = 0;
        double dense_mx = 0, sparse_mx = 0;
        for (int r = 0; r < R; ++r)
            for (int h = 0; h < cfg.nq; ++h)
                for (int d = 0; d < 256; ++d) {
                    const double a = bf2f(o[(size_t(r) * cfg.nq + h) * 256 + d]), b = ref_out[size_t(r) * p.nq * 256 + (cfg.qhead0 + h) * 256 + d];
                    mxa = std::max(mxa, std::fabs(a - b));
                    num += (a - b) * (a - b);
                    den += b * b;
                    mxref = std::max(mxref, std::fabs(b));
                    ((posv[r] + 1) / 4 <= Q4S_BUDGET ? dense_mx : sparse_mx) = std::max((posv[r] + 1) / 4 <= Q4S_BUDGET ? dense_mx : sparse_mx, std::fabs(a - b));
                }
        std::printf("attention %-18s vs reference: rel rms %.4g, max abs err %.4g (max|ref| %.3g; dense rows %.4g, sparse rows %.4g)\n", cfg.name, std::sqrt(num / den), mxa, mxref,
                    dense_mx, sparse_mx);
        CHECK(std::sqrt(num / den) < 0.012, "attention %s: rel rms %.4g", cfg.name, std::sqrt(num / den));
        CHECK(mxa < 0.04 * mxref, "attention %s: max err %.4g", cfg.name, mxa);
        // batch invariance: sub-batches of 8 rows (tiny scratch) == one launch; single rows too
        const size_t sb8 = q4s_attn_scratch_bytes(8, cfg.nq);
        DeviceBuffer<float> scr8(sb8 / 4);
        DeviceBuffer<uint16_t> dout2(dout.size());
        q4s_attn(qv, kv, dsl.data(), dps.data(), R, dsel_use.data(), p.dptab.data(), p.maxpages, cfg.nq, cfg.nkv, 1.f / 16.f, scr8.data(), sb8, dout2.data(), nullptr);
        dsync();
        CHECK(down(dout2.data(), dout2.size()) == o, "attention %s: sub-batched launch differs from one launch", cfg.name);
        // slot invariance: same rows on the other slot (different physical pages)
        std::vector<int> sl_flip(R);
        for (int r = 0; r < R; ++r) sl_flip[r] = slotv[r] ^ 1;
        DeviceBuffer<int> dflip = up(sl_flip);
        q4s_attn(qv, kv, dflip.data(), dps.data(), R, dsel_use.data(), p.dptab.data(), p.maxpages, cfg.nq, cfg.nkv, 1.f / 16.f, scr.data(), sb, dout2.data(), nullptr);
        dsync();
        CHECK(down(dout2.data(), dout2.size()) == o, "attention %s: result depends on the physical pages / slot", cfg.name);
        if (cfg.head0 == 0 && cfg.nkv == 1) out_prev = o;
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL OK\n", g_fail);
    return g_fail ? 1 : 0;
}

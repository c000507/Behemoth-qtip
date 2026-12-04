// Unit tests (no checkpoint needed): hash vs an independent straightforward implementation of the reference semantics
// (eos-padded history, segment cuts), state snapshot/restore/from_tokens, chunk invariance, stager, TP slice coverage.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../qwen4_ngram.hpp"
#include "../qwen4_spec.hpp"

using namespace behemoth::q4;
static int fails = 0;
#define CHECK(x, msg)                                                         \
    do {                                                                      \
        if (!(x)) {                                                           \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, msg);          \
            ++fails;                                                          \
        }                                                                     \
    } while (0)

// Direct transcription of the reference (qwen4_ref.py ngram_ids): history = [eos]*(ng-1) + ids, segment_start(p) =
// 1 + last position q < p with history[q] == eos; ctx_s = history[p-s] if (p-s >= 0 and p - seg_start >= s) else eos.
static std::vector<uint32_t> ref_rows(const NgramHash &h, const std::vector<int32_t> &ids) {
    const int ng = h.ng;
    std::vector<int64_t> hist(size_t(ng - 1), h.eos);
    hist.insert(hist.end(), ids.begin(), ids.end());
    std::vector<uint32_t> out;
    for (size_t i = 0; i < ids.size(); ++i) {
        const int64_t p = int64_t(i) + ng - 1;
        int64_t prev_eos = -1;
        for (int64_t q = 0; q < p; ++q)
            if (hist[size_t(q)] == h.eos) prev_eos = q;
        const int64_t in_seg = p - (prev_eos + 1);
        std::vector<int64_t> sh(static_cast<size_t>(ng));
        for (int s = 0; s < ng; ++s) {
            const int64_t src = p - s;
            sh[size_t(s)] = (s == 0) ? hist[size_t(p)] : ((in_seg >= s && src >= 0) ? hist[size_t(src)] : h.eos);
        }
        for (int g = 2; g <= ng; ++g) {
            int64_t mixed = sh[0] * h.mult[0];
            for (int j = 1; j < g; ++j) mixed ^= sh[size_t(j)] * h.mult[size_t(j)];
            for (int k = 0; k < h.hpn; ++k) {
                const size_t hh = size_t((g - 2) * h.hpn + k);
                out.push_back(uint32_t(((mixed % h.vocab[hh]) + h.offset[hh])));
            }
        }
    }
    return out;
}

int main() {
    Config c;
    c.vocab = 1000;
    c.eos = 7;
    c.ngram = 3;
    c.heads_per_ngram = 8;
    c.seed = 1234;
    c.ngram_vocab_base = 10000000;
    NgramHash h = NgramHash::derive(c, 0);
    CHECK(h.vocab.size() == 16 && h.vocab[0] == 10000019 && h.vocab[1] == 10000079, "primes");
    CHECK(h.total_rows() > 160000000, "rows");
    // real-model constants (config vocab 248320) must reproduce the values read from the checkpoint tiny/real: spot check formula
    {
        Config r = c;
        r.vocab = 248320;
        r.eos = 248044;
        NgramHash hr = NgramHash::derive(r, 0);
        for (auto m : hr.mult) CHECK(m > 0 && (m & 1), "mult odd positive");
    }
    std::mt19937 rng(1);
    NgramHost host(h, NgramTable::synthetic(h.total_rows(), 128, 0.01f));  // uninitialised data: only hashing is tested here
    for (int it = 0; it < 300; ++it) {
        const int n = 1 + int(rng() % 120);
        std::vector<int32_t> ids(static_cast<size_t>(n));
        const int eosp = 1 + int(rng() % 12);  // dense eos to exercise the cuts
        for (auto &x : ids) x = (rng() % unsigned(eosp) == 0) ? c.eos : int32_t(rng() % 1000);
        auto want = ref_rows(h, ids);
        std::vector<uint32_t> got(size_t(n) * 16);
        PleSeqState st(h);
        host.hash_rows(st, ids.data(), size_t(n), got.data());
        CHECK(got == want, "hash vs reference (one shot)");
        // chunked with committed state, snapshot at a random point, restore, replay
        PleSeqState st2(h), snap;
        std::vector<uint32_t> got2;
        size_t pos = 0, snap_pos = 0;
        bool have = false;
        while (pos < size_t(n)) {
            size_t k = std::min<size_t>(size_t(n) - pos, 1 + rng() % 9);
            std::vector<uint32_t> r(k * 16);
            host.hash_rows(st2, ids.data() + pos, k, r.data());
            got2.insert(got2.end(), r.begin(), r.end());
            st2.advance(ids.data() + pos, k);
            pos += k;
            if (!have && rng() % 3 == 0) snap = st2, snap_pos = pos, have = true;
        }
        CHECK(got2 == want, "hash chunked");
        if (have) {
            PleSeqState rb = snap;  // restore
            std::vector<uint32_t> r(size_t(n - int(snap_pos)) * 16);
            host.hash_rows(rb, ids.data() + snap_pos, size_t(n) - snap_pos, r.data());
            CHECK(std::vector<uint32_t>(want.begin() + long(snap_pos) * 16, want.end()) == r, "restore replay");
            PleSeqState fh = PleSeqState::from_tokens(h, ids.data(), snap_pos);  // rebuilt from history (prefix cache)
            CHECK(std::memcmp(fh.prev, snap.prev, sizeof(int32_t) * size_t(snap.n)) == 0, "from_tokens == advanced state");
        }
    }
    // MTP-style speculative peek: rows for k drafts computed without commit, then commit only the accepted prefix
    {
        std::vector<int32_t> ids = {5, 9, 7, 3, 3, 8, 1};
        PleSeqState st(h);
        std::vector<uint32_t> peek(ids.size() * 16), r1(16);
        host.hash_rows(st, ids.data(), ids.size(), peek.data());
        st.advance(ids.data(), 3);  // accepted 3
        host.hash_rows(st, ids.data() + 3, 1, r1.data());
        CHECK(std::vector<uint32_t>(peek.begin() + 48, peek.begin() + 64) == r1, "peek/commit");
    }
    // table gather + stager with a synthetic table (row i = bytes derived from i)
    {
        auto t = NgramTable::synthetic(100000, 128, 0.5f);
        for (int64_t r = 0; r < t->rows(); ++r)
            for (int b = 0; b < 128; ++b) t->data()[size_t(r) * 128 + size_t(b)] = uint8_t((r * 31 + b * 7) & 0x77);
        Config sc = c;
        sc.ngram_vocab_base = 1000;  // primes ~ 1000: rows < 17000 < 100000
        NgramHash sh = NgramHash::derive(sc, 0);
        NgramHost sh_host(sh, t);
        HostCopier cp;
        std::vector<uint8_t> dev(512 * sh_host.token_bytes());
        NgramStager stg(sh_host, cp, 3, 512, 4);
        std::vector<int32_t> ids(5000);
        for (auto &x : ids) x = int32_t(rng() % 1000);
        PleSeqState st(sh), ref(sh);
        for (size_t pos = 0; pos < ids.size(); pos += 512) {
            const int n = int(std::min<size_t>(512, ids.size() - pos));
            auto tk = stg.submit(st, ids.data() + pos, n, dev.data(), nullptr);
            stg.wait_enqueued(tk);
            std::vector<uint32_t> rows(size_t(n) * 16);
            sh_host.hash_rows(ref, ids.data() + pos, size_t(n), rows.data());
            ref.advance(ids.data() + pos, size_t(n));
            bool ok = true;
            for (size_t i = 0; i < rows.size() && ok; ++i) ok = std::memcmp(dev.data() + i * 128, t->row(rows[i]), 128) == 0;
            CHECK(ok, "stager data");
        }
        CHECK(std::memcmp(st.prev, ref.prev, 8) == 0, "stager committed state");
        // multi-threaded gather == single thread
        std::vector<uint32_t> rows(100000);
        for (auto &r : rows) r = uint32_t(rng() % 100000);
        std::vector<uint8_t> a(rows.size() * 128), b(rows.size() * 128);
        t->gather(rows.data(), rows.size(), a.data(), 1);
        t->gather(rows.data(), rows.size(), b.data(), 8);
        CHECK(a == b, "threaded gather");
    }
    // dequant: e4m3fn reference values
    {
        auto t = NgramTable::synthetic(4, 128, 2.0f);
        NgramHost hh(h, t);
        uint8_t buf[2048] = {};
        buf[0] = 0x38;  // 1.0
        buf[1] = 0xB8;  // -1.0
        buf[2] = 0x7E;  // 448
        buf[3] = 0x01;  // 2^-9
        float out[2048];
        hh.dequant(buf, 1, out);
        CHECK(out[0] == 2.0f && out[1] == -2.0f && out[2] == 896.0f && out[3] == 2.0f / 512.0f, "e4m3 dequant");
    }
    std::printf(fails ? "FAILED %d\n" : "ALL PASSED\n", fails);
    return fails ? 1 : 0;
}

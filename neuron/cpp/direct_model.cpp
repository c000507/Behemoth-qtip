// The direct-NEFF decode / prefill path (tools/direct_worker.py, docs/neuron-engine-integration.md) as a neuron::Backend.
//
// The engine (scheduler, sampling, constraints, stop handling, HTTP) is unchanged; this class maps its step batches onto B
// fixed decode rows of S slots each, held by a worker process that drives the neffchain daemon (one weight copy, prefill 128-row
// blocks -> device cache copy into the row -> decode of all rows with the device head).
//
// Row <-> request: a request is identified by its FIRST KV page (stable for its life; the engine calls state_drop(first page)
// when it retires, drop_finished_state() is true). A chunk at position 0 takes a free row.
// Chunked prefill: every prompt chunk of the engine (--prefill-chunk, a multiple of 128 = the device's block size) goes to the worker
// in the step that schedules it, together with the decode rows of that step, so a decode stream waits one chunk, not a whole prompt.
// Only whole 128-token blocks are sent before the final chunk (a remainder is buffered); the worker runs the blocks against its one
// prefill cache, which belongs to ONE prompt at a time (max_prefilling() = 1: the scheduler keeps a started prompt's turn), and copies
// it into the request's row with the final chunk. A row is "decoding" (and in the decode feeds) only after that. Decode steps send one
// (row, token, position) per request.
// The page pool is sized B * S / 16 pages and the scheduler runs at most B requests (max_sequences), so the pool never runs
// dry and no request is preempted (a preemption would orphan a row).
//
// Sampling: device argmax when the engine says the step is all unconstrained greedy (want_argmax: device_token(), no logits);
// otherwise the worker returns the f32 logits of the sampled rows through a shared /dev/shm file and the engine samples on the
// host (temperature, top-k/p, penalties, constraints, as for every backend).
//
// Failure: any worker error / death / timeout kills the worker process group and throws; recover() (called by the engine)
// starts a clean worker (weights are streamed again) and forgets all rows. The engine fails the in-flight requests.
//   BEHEMOTH_NEURON_DIRECT_CMD            worker command line (run by /bin/sh; required, selects this backend)
//   BEHEMOTH_NEURON_DIRECT_STEP_TIMEOUT_S step reply timeout (default 120), BEHEMOTH_NEURON_DIRECT_READY_TIMEOUT_S (default 1200)
#include "neuron_model.hpp"
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <map>
#include <poll.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace neuron {
namespace {
using Clock = std::chrono::steady_clock;
using json = nlohmann::json;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
double env_double(const char *name, double fallback) {
    const char *v = std::getenv(name);
    return v ? std::atof(v) : fallback;
}

struct Worker {
    pid_t pid = -1;
    int in_fd = -1, out_fd = -1;
    std::string buf;
    const float *logits = nullptr;
    size_t logits_bytes = 0;
    json ready;

    void spawn(const std::string &cmd, double ready_timeout_s) {
        int to[2], from[2];
        if (pipe(to) || pipe(from))
            throw std::runtime_error("direct backend: pipe failed");
        pid = fork();
        if (pid < 0)
            throw std::runtime_error("direct backend: fork failed");
        if (pid == 0) {
            setpgid(0, 0); // own process group: the worker's daemon dies with it
            dup2(to[0], 0);
            dup2(from[1], 1);
            close(to[0]), close(to[1]), close(from[0]), close(from[1]);
            execl("/bin/sh", "sh", "-c", ("exec " + cmd).c_str(), (char *)nullptr);
            _exit(127);
        }
        setpgid(pid, pid);
        close(to[0]), close(from[1]);
        in_fd = to[1], out_fd = from[0];
        buf.clear();
        try {
            ready = read_json(ready_timeout_s);
            if (!ready.value("ready", false))
                throw std::runtime_error("worker did not report ready: " + ready.dump());
            const std::string path = ready.at("logits_file");
            const int fd = open(path.c_str(), O_RDONLY);
            if (fd < 0)
                throw std::runtime_error("cannot open the logits file " + path);
            struct stat st {};
            fstat(fd, &st);
            logits_bytes = size_t(st.st_size);
            void *m = mmap(nullptr, logits_bytes, PROT_READ, MAP_SHARED, fd, 0);
            close(fd);
            unlink(path.c_str()); // both sides hold a mapping now; nothing stays in /dev/shm if the worker is killed
            if (m == MAP_FAILED)
                throw std::runtime_error("cannot map the logits file");
            logits = static_cast<const float *>(m);
        } catch (...) {
            kill_all();
            throw;
        }
    }
    json read_json(double timeout_s) {
        const auto t0 = Clock::now();
        for (;;) {
            size_t nl;
            while ((nl = buf.find('\n')) != std::string::npos) {
                std::string line = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                if (!line.empty() && line[0] == '{')
                    return json::parse(line);
            }
            const double left = timeout_s * 1000 - ms_since(t0);
            if (left <= 0)
                throw std::runtime_error("direct backend: worker timed out");
            pollfd p{out_fd, POLLIN, 0};
            const int r = poll(&p, 1, int(std::min(left, 1000.0)));
            if (r < 0 && errno != EINTR)
                throw std::runtime_error("direct backend: poll failed");
            if (r > 0) {
                char tmp[65536];
                const ssize_t n = read(out_fd, tmp, sizeof tmp);
                if (n <= 0)
                    throw std::runtime_error("direct backend: worker died (EOF)");
                buf.append(tmp, size_t(n));
            }
            if (pid > 0 && waitpid(pid, nullptr, WNOHANG) == pid) {
                pid = -1;
                throw std::runtime_error("direct backend: worker exited");
            }
        }
    }
    json call(const json &req, double timeout_s) {
        const std::string s = req.dump() + "\n";
        size_t off = 0;
        while (off < s.size()) {
            const ssize_t n = write(in_fd, s.data() + off, s.size() - off);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                throw std::runtime_error("direct backend: write to the worker failed");
            off += size_t(n);
        }
        return read_json(timeout_s);
    }
    void kill_all() {
        if (pid > 0) {
            ::kill(-pid, SIGTERM);
            for (int i = 0; i < 50; ++i) {
                if (waitpid(pid, nullptr, WNOHANG) == pid) {
                    pid = -1;
                    break;
                }
                usleep(100000);
            }
            if (pid > 0) {
                ::kill(-pid, SIGKILL);
                waitpid(pid, nullptr, 0);
                pid = -1;
            }
        }
        if (in_fd >= 0)
            close(in_fd);
        if (out_fd >= 0)
            close(out_fd);
        in_fd = out_fd = -1;
        if (logits)
            munmap(const_cast<float *>(logits), logits_bytes);
        logits = nullptr;
    }
};

class DirectBackend final : public Backend {
    std::string cmd_;
    double step_timeout_, ready_timeout_;
    Worker w_;
    bool up_ = false;
    int B_ = 0, S_ = 0, vocab_ = 0;
    std::vector<int> eos_;
    struct Row {
        int first_page = -1;
        bool decoding = false; // prefilled: next input is a decode token at position npast
        int npast = 0;
        int received = 0, sent = 0; // prompt tokens the engine gave us / the worker has run
        std::vector<int> prompt;    // received, not sent yet (a remainder below one block)
    };
    static constexpr int kBlock = 128;
    std::vector<Row> rows_;
    std::map<int, int> by_page_;
    std::vector<int> to_free_; // rows whose request retired: told to the worker with the next step
    std::vector<int> tokens_;  // device tokens of the last step (sampled-row order)
    bool tokens_valid_ = false;
    std::vector<float> empty_;
    json profile_ = json::object();
    uint64_t restarts_ = 0, steps_ = 0;

    void start() {
        w_ = Worker();
        w_.spawn(cmd_, ready_timeout_);
        const auto &r = w_.ready;
        const int B = r.at("B"), S = r.at("S"), V = r.at("vocab");
        if (up_ && (B != B_ || S != S_ || V != vocab_))
            throw std::runtime_error("direct backend: restarted worker has a different shape");
        B_ = B, S_ = S, vocab_ = V;
        eos_ = r.at("eos").get<std::vector<int>>();
        rows_.assign(size_t(B_), Row{});
        by_page_.clear();
        to_free_.clear();
        up_ = true;
    }
    int alloc_row(int first_page) {
        for (int b = 0; b < B_; ++b)
            if (rows_[size_t(b)].first_page < 0) {
                auto &r = rows_[size_t(b)];
                r = Row{};
                r.first_page = first_page;
                by_page_[first_page] = b;
                return b;
            }
        throw std::runtime_error("direct backend: no free row (" + std::to_string(by_page_.size()) + " of " + std::to_string(B_) + " held)");
    }

  public:
    explicit DirectBackend(const ModelOptions &) {
        cmd_ = std::getenv("BEHEMOTH_NEURON_DIRECT_CMD");
        step_timeout_ = env_double("BEHEMOTH_NEURON_DIRECT_STEP_TIMEOUT_S", 120);
        ready_timeout_ = env_double("BEHEMOTH_NEURON_DIRECT_READY_TIMEOUT_S", 1200);
        start();
        std::cerr << "direct backend: " << B_ << " rows x " << S_ << " slots, vocab " << vocab_ << "\n";
    }
    ~DirectBackend() override {
        if (w_.pid > 0 && w_.in_fd >= 0) {
            const std::string q = "{\"op\":\"quit\"}\n";
            (void)!write(w_.in_fd, q.data(), q.size());
        }
        w_.kill_all();
    }
    int cache_pages() const override { return B_ * (S_ / 16); }
    int vocab() const override { return vocab_; }
    int max_decode_rows() const override { return B_; }
    int max_sequences() const override { return B_; }
    int decode_bucket_pages(int) const override { return S_ / 16; }
    const std::vector<int> &eos() const override { return eos_; }
    int max_context() const override { return S_ - 1; }
    bool drop_finished_state() const override { return true; }
    int max_prefilling() const override { return 1; }
    int prefill_align() const override { return kBlock; }
    bool device_argmax_default() const override { return true; }
    nlohmann::json last_profile() const override { return profile_; }
    int device_token(size_t i) const override { return tokens_valid_ && i < tokens_.size() ? tokens_[i] : -1; }

    void state_drop(int first_page) override {
        auto it = by_page_.find(first_page);
        if (it == by_page_.end())
            return;
        to_free_.push_back(it->second);
        rows_[size_t(it->second)] = Row{};
        by_page_.erase(it);
    }

    bool recover(const std::string &why) override {
        std::cerr << "direct backend: restarting the worker after: " << why << "\n";
        w_.kill_all();
        up_ = true; // keep the shape check
        start();
        ++restarts_;
        return true;
    }

    std::span<const float> forward(const behemoth::InferenceBatch &b) override { return forward(b, false); }

    std::span<const float> forward(const behemoth::InferenceBatch &b, bool want_argmax) override {
        const auto t_all = Clock::now();
        if (w_.pid <= 0)
            throw std::runtime_error("direct backend: worker is down");
        const auto &l = b.layout;
        const int nreq = l.requests();
        json pre = json::array(), dec = json::array(), sample = json::array();
        int prefill_tokens = 0;
        std::vector<int> req_row(size_t(nreq), -1), req_of_query(b.tokens.size(), -1);
        std::vector<char> final_chunk(size_t(nreq), 0);
        std::vector<char> sampled_last(size_t(nreq), 0);
        for (int q : b.sample_rows) {
            int i = int(std::upper_bound(l.query_offsets.begin(), l.query_offsets.end(), q) - l.query_offsets.begin()) - 1;
            if (i < 0 || i >= nreq || q + 1 != l.query_offsets[size_t(i) + 1])
                throw std::logic_error("direct backend: only the last query of a request can be sampled (no draft verification)");
            sampled_last[size_t(i)] = 1;
        }
        // 1. rows
        for (int i = 0; i < nreq; ++i) {
            const int q0 = l.query_offsets[size_t(i)], q1 = l.query_offsets[size_t(i) + 1], count = q1 - q0;
            const int begin = l.positions[size_t(q0)];
            const int page0 = l.page_table.at(size_t(i) * size_t(l.table_stride));
            auto it = by_page_.find(page0);
            if (begin == 0 && it != by_page_.end()) { // restarted from scratch (never happens with max_running, but stay safe)
                state_drop(page0);
                it = by_page_.end();
            }
            if (it == by_page_.end()) {
                if (begin != 0)
                    throw std::runtime_error("direct backend: request at position " + std::to_string(begin) + " has no row (lost with a restart?)");
                req_row[size_t(i)] = alloc_row(page0);
            } else
                req_row[size_t(i)] = it->second;
            auto &row = rows_[size_t(req_row[size_t(i)])];
            if (!row.decoding) {
                if (begin != row.received)
                    throw std::logic_error("direct backend: prompt chunk at " + std::to_string(begin) + ", received " + std::to_string(row.received));
                row.prompt.insert(row.prompt.end(), b.tokens.begin() + q0, b.tokens.begin() + q1);
                row.received += count;
                const bool fin = sampled_last[size_t(i)];
                if (row.received >= S_)
                    throw std::runtime_error("direct backend: prompt of " + std::to_string(row.received) + " tokens exceeds the row");
                const size_t n_send = fin ? row.prompt.size() : row.prompt.size() / kBlock * kBlock;
                if (n_send) {
                    json toks(std::vector<int>(row.prompt.begin(), row.prompt.begin() + std::ptrdiff_t(n_send)));
                    pre.push_back({{"row", req_row[size_t(i)]}, {"tokens", std::move(toks)}, {"begin", row.sent}, {"final", fin}});
                    row.prompt.erase(row.prompt.begin(), row.prompt.begin() + std::ptrdiff_t(n_send));
                    row.sent += int(n_send);
                    prefill_tokens += int(n_send);
                }
                final_chunk[size_t(i)] = fin;
            } else {
                if (count != 1 || begin != row.npast)
                    throw std::logic_error("direct backend: decode of row " + std::to_string(req_row[size_t(i)]) + " at " + std::to_string(begin) +
                                           " x" + std::to_string(count) + ", n_past " + std::to_string(row.npast));
                dec.push_back({{"row", req_row[size_t(i)]}, {"token", b.tokens[size_t(q0)]}, {"pos", begin}});
            }
        }
        for (int q : b.sample_rows) {
            const int i = int(std::upper_bound(l.query_offsets.begin(), l.query_offsets.end(), q) - l.query_offsets.begin()) - 1;
            sample.push_back(req_row[size_t(i)]);
        }
        tokens_valid_ = false;
        if (pre.empty() && dec.empty()) {
            profile_ = {{"direct", true}, {"chunks_buffered", nreq}, {"rows_live", by_page_.size()}};
            return empty_;
        }
        // 2. worker
        json req = {{"op", "step"}, {"prefill", pre}, {"decode", dec}, {"sample", sample}, {"logits", !want_argmax && !sample.empty()}};
        if (!to_free_.empty()) {
            req["free"] = to_free_;
            to_free_.clear();
        }
        json rep;
        const auto t_call = Clock::now();
        try {
            rep = w_.call(req, step_timeout_);
            if (!rep.value("ok", false))
                throw std::runtime_error("direct backend: worker error: " + rep.value("error", std::string("?")));
        } catch (...) {
            w_.kill_all(); // the device / daemon state is unknown: the engine calls recover()
            throw;
        }
        const double call_ms = ms_since(t_call);
        // 3. results
        for (const auto &p : pre)
            if (p["final"].get<bool>()) {
                auto &row = rows_[size_t(p["row"].get<int>())];
                row.npast = row.sent;
                row.prompt.clear();
                row.prompt.shrink_to_fit();
                row.decoding = true;
            }
        for (const auto &d : dec)
            ++rows_[size_t(d["row"].get<int>())].npast;
        tokens_ = rep.at("tokens").get<std::vector<int>>();
        if (tokens_.size() != sample.size())
            throw std::runtime_error("direct backend: worker returned " + std::to_string(tokens_.size()) + " tokens for " + std::to_string(sample.size()) + " rows");
        ++steps_;
        const double worker_ms = rep.at("ms").value("total", 0.0);
        profile_ = {{"direct", true}, {"prefill_rows", pre.size()}, {"prefill_tokens", prefill_tokens}, {"decode_rows", dec.size()}, {"worker", rep.at("ms")},
                    {"ipc_ms", call_ms - worker_ms}, {"forward_ms", ms_since(t_all)}, {"rows_live", by_page_.size()},
                    {"restarts", restarts_}};
        if (want_argmax || sample.empty()) {
            tokens_valid_ = true;
            return empty_;
        }
        if ((sample.size() * size_t(vocab_)) * sizeof(float) > w_.logits_bytes)
            throw std::runtime_error("direct backend: logits do not fit the shared file");
        return {w_.logits, sample.size() * size_t(vocab_)};
    }
};
} // namespace

bool is_direct_requested() { return std::getenv("BEHEMOTH_NEURON_DIRECT_CMD") != nullptr; }
std::unique_ptr<Backend> make_direct_backend(const ModelOptions &o) { return std::make_unique<DirectBackend>(o); }
} // namespace neuron

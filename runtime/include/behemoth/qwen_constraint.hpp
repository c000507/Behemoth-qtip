// Structured outputs for the Qwen4 worker: a GBNF grammar (compiled from a JSON schema by json_schema.hpp) is
// matched byte-wise over the real tiktoken vocabulary (ids < number of base tokens carry raw bytes, the special
// ids carry none).  The worker only sees the top-K sampler candidates of a row, so the constraint is applied by
// candidate filtering (accepts()); when no candidate is allowed, forced() returns an allowed token found by an
// ordered scan of the vocabulary.
// Gate: Wait (reasoning, unconstrained) -> after the think-close id -> Lead (up to 8 whitespace bytes) -> Answer.
// gate_open starts in Lead.  The answer ends when the grammar value is complete: only the stop ids are then allowed.
#pragma once

#include "behemoth/gbnf.hpp"
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace behemoth {

struct QVocab {
    std::vector<std::string> bytes; // piece per id, empty for special / unused ids
    // tiktoken.model: lines "<base64 token> <rank>"; ids >= number of lines are special.
    static std::shared_ptr<QVocab> load_tiktoken(const std::string &path, size_t total);
    size_t size() const { return bytes.size(); }
};

struct QGrammar { // compiled grammar + memoizing matcher (shared by requests with the same grammar text)
    grammar::Grammar g;
    grammar::Matcher m;
    explicit QGrammar(const std::string &gbnf) : g(grammar::ParseGbnf(gbnf)), m(g) {}
};

// GBNF for a request's response_format ({"type":"json_object"} / {"type":"json_schema","json_schema":{"schema":..}}
// or the bare schema under "schema"); throws std::invalid_argument / grammar errors (-> HTTP 400).
std::string response_format_gbnf(const std::string &response_format_json);

class QConstraint {
  public:
    enum Phase : uint8_t { Wait, Lead, Answer, Done };
    struct State {
        Phase phase = Wait;
        int sid = 0;
        grammar::PartialUtf8 partial;
        int ws = 0;
        bool started = false;
    };
    QConstraint(std::shared_ptr<const QVocab>, std::shared_ptr<QGrammar>, std::vector<int> stop_ids, int think_close,
                bool gate_open);
    const State &state() const { return cur_; }
    void set_state(const State &s) { cur_ = s; }
    bool accepts(const State &s, int token) const;           // no state change
    bool advance(State &s, int token) const;                 // false (state unchanged) if not allowed
    bool advance(int token) { return advance(cur_, token); }
    bool accepts(int token) const { return accepts(cur_, token); }
    int forced(const State &s) const;                        // some allowed token (-1: none, grammar dead)
    bool complete(const State &s) const;
    bool constrained(const State &s) const { return s.phase == Lead || s.phase == Answer; }

  private:
    bool step(State &s, int token) const;
    std::shared_ptr<const QVocab> vocab_;
    std::shared_ptr<QGrammar> gr_;
    std::vector<int> stops_;
    int think_close_;
    State cur_;
};

} // namespace behemoth

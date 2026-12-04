#include "behemoth/qwen_constraint.hpp"
#include "behemoth/json_schema.hpp"

#include <algorithm>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace behemoth {
namespace {
bool is_space(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
int b64v(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}
std::string b64decode(const std::string &s) {
    std::string out;
    int acc = 0, bits = 0;
    for (unsigned char c : s) {
        const int v = b64v(c);
        if (v < 0) continue;
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(char((acc >> bits) & 0xFF));
        }
    }
    return out;
}
} // namespace

std::shared_ptr<QVocab> QVocab::load_tiktoken(const std::string &path, size_t total) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    auto v = std::make_shared<QVocab>();
    v->bytes.assign(total, std::string());
    std::string line;
    while (std::getline(f, line)) {
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        const size_t rank = std::stoul(line.substr(sp + 1));
        if (rank < total) v->bytes[rank] = b64decode(line.substr(0, sp));
    }
    return v;
}

std::string response_format_gbnf(const std::string &rf_json) {
    using nlohmann::ordered_json;
    ordered_json rf = ordered_json::parse(rf_json);
    const std::string type = rf.value("type", std::string());
    if (type == "json_object") return grammar::json_object_grammar();
    if (type == "json_schema") {
        ordered_json s;
        if (rf.contains("json_schema") && rf["json_schema"].is_object())
            s = rf["json_schema"].contains("schema") ? rf["json_schema"]["schema"] : rf["json_schema"];
        else if (rf.contains("schema"))
            s = rf["schema"];
        else
            throw std::invalid_argument("response_format json_schema needs json_schema.schema");
        if (!s.is_object() && !s.is_boolean()) throw std::invalid_argument("json_schema.schema must be an object");
        return grammar::json_schema_grammar(s);
    }
    throw std::invalid_argument("unsupported response_format type '" + type + "'");
}

QConstraint::QConstraint(std::shared_ptr<const QVocab> v, std::shared_ptr<QGrammar> g, std::vector<int> stops,
                         int think_close, bool gate_open)
    : vocab_(std::move(v)), gr_(std::move(g)), stops_(std::move(stops)), think_close_(think_close) {
    cur_.phase = gate_open ? Lead : Wait;
    cur_.sid = gr_->m.initial_state();
}

bool QConstraint::complete(const State &s) const {
    return s.started && s.partial.n_remain == 0 && gr_->m.Accepting(s.sid);
}

bool QConstraint::step(State &s, int token) const {
    if (s.phase == Done) return false;
    const bool is_stop = std::find(stops_.begin(), stops_.end(), token) != stops_.end();
    if (s.phase == Wait) {
        if (token == think_close_) {
            s.phase = Lead;
            s.ws = 0;
        }
        if (is_stop) s.phase = Done;
        return true;
    }
    if (is_stop) {
        if (!complete(s)) return false;
        s.phase = Done;
        return true;
    }
    if (token < 0 || size_t(token) >= vocab_->size()) return false;
    const std::string &piece = vocab_->bytes[size_t(token)];
    if (piece.empty()) return false; // special / unused id: never part of an answer
    auto &m = gr_->m;
    State t = s;
    for (char ch : piece) {
        const auto c = uint8_t(ch);
        if (!t.started && is_space(c)) {
            if (++t.ws > 8) return false;
            continue;
        }
        if (is_space(c) && complete(t)) return false; // nothing follows a complete root value
        t.started = true;
        t.phase = Answer;
        if (!m.StepBytes(t.sid, t.partial, &ch, 1)) return false;
    }
    s = t;
    return true;
}

bool QConstraint::accepts(const State &s, int token) const {
    State t = s;
    return step(t, token);
}

bool QConstraint::advance(State &s, int token) const { return step(s, token); }

int QConstraint::forced(const State &s) const {
    if (s.phase == Done) return stops_.empty() ? -1 : stops_[0];
    if (complete(s)) return stops_.empty() ? -1 : stops_[0];
    for (size_t id = 0; id < vocab_->size(); ++id)
        if (!vocab_->bytes[id].empty() && accepts(s, int(id))) return int(id);
    return -1;
}

} // namespace behemoth

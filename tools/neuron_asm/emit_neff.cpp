// emit_neff.cpp: CLI - emit NEFF containers without neuronx-cc.
//
// usage: emit_neff <family> [params...] --out FILE --tables DIR [--name NAME]
//
//   elementwise  <n> [scale]                 (scale default 1.0)
//   matmul       <M> <K> <N>
//   rms          <M> <K> [eps]              (eps default 1e-6)
//   rmsg         <M> <K> [eps]              (2-output rms, eps default 1e-6)
//   dequant      <M> <K>
//   gather       <N> <K> <M>
//   silu         <n>                        (y = silu(gate)*up)
//   softmax      <M> <K>
//   sdpa         <h> <M> <S> <d>
//
// --tables DIR = tools/ref_tables (frozen engine tables; container.hpp is
// I/O-free, this CLI does the file reading). Streams come from the existing
// byte-exact ports (ew.hpp / mm.hpp / act.hpp / rms.hpp / deq.hpp / sf.hpp /
// silu.hpp / nsdpa.hpp). softmax PE0/SP0 + act LUT tables load from the frozen oracle
// sg00 dir (tools/oracle_sg00/<softmax dir>/, relative to --tables); sdpa
// act LUT tables load from the frozen oracle sg00 dir too (streams +
// identity npy are embedded/generated in C++).
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "container.hpp"

namespace {

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    return std::vector<uint8_t>(s.begin(), s.end());
}

void write_file(const std::string& path, const std::vector<uint8_t>& d) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char*>(d.data()), std::streamsize(d.size()));
    if (!f) throw std::runtime_error("write failed " + path);
}

// {member basename, path relative to --tables DIR}
ncont::TableSet load_tables(const std::string& dir,
                            const std::vector<std::pair<std::string, std::string>>& spec) {
    ncont::TableSet t;
    for (const auto& [name, rel] : spec)
        t.files[name] = read_file(dir + "/" + rel);
    return t;
}

// elementwise / rms: exp_and_others family from ref_tables/elementwise/,
// default DVE tables from ref_tables/ top level.
std::vector<std::pair<std::string, std::string>> tables_ew_family() {
    return {
        {"act_info.json", "elementwise/act_info.json"},
        {"exp_and_others.json", "elementwise/exp_and_others.json"},
        {"exp_and_others_bkt.bin", "elementwise/exp_and_others_bkt.bin"},
        {"exp_and_others_ctrl.bin", "elementwise/exp_and_others_ctrl.bin"},
        {"default_opcode_table.bin", "default_opcode_table.bin"},
        {"default_control_table.bin", "default_control_table.bin"},
        {"default_datapath_table.bin", "default_datapath_table.bin"},
    };
}

// matmul: all seven tables from ref_tables/ top level.
std::vector<std::pair<std::string, std::string>> tables_matmul() {
    return {
        {"act_info.json", "act_info.json"},
        {"exp_and_others.json", "exp_and_others.json"},
        {"exp_and_others_bkt.bin", "exp_and_others_bkt.bin"},
        {"exp_and_others_ctrl.bin", "exp_and_others_ctrl.bin"},
        {"default_opcode_table.bin", "default_opcode_table.bin"},
        {"default_control_table.bin", "default_control_table.bin"},
        {"default_datapath_table.bin", "default_datapath_table.bin"},
    };
}

// dequant: act_info.json (elementwise/) + default tables ONLY.
std::vector<std::pair<std::string, std::string>> tables_dequant() {
    return {
        {"act_info.json", "elementwise/act_info.json"},
        {"default_opcode_table.bin", "default_opcode_table.bin"},
        {"default_control_table.bin", "default_control_table.bin"},
        {"default_datapath_table.bin", "default_datapath_table.bin"},
    };
}

// gather: act_info.json (elementwise/) + default tables ONLY (same set as
// dequant; the gather Activation set is empty, no exp LUT).
std::vector<std::pair<std::string, std::string>> tables_gather() {
    return {
        {"act_info.json", "elementwise/act_info.json"},
        {"default_opcode_table.bin", "default_opcode_table.bin"},
        {"default_control_table.bin", "default_control_table.bin"},
        {"default_datapath_table.bin", "default_datapath_table.bin"},
    };
}

// silu: sigmoid LUT set (ref_tables/sigmoid/) + default DVE tables.
std::vector<std::pair<std::string, std::string>> tables_silu() {
    return {
        {"act_info.json", "sigmoid/act_info.json"},
        {"sigmoid_and_others.json", "sigmoid/sigmoid_and_others.json"},
        {"sigmoid_and_others_bkt.bin", "sigmoid/sigmoid_and_others_bkt.bin"},
        {"sigmoid_and_others_ctrl.bin", "sigmoid/sigmoid_and_others_ctrl.bin"},
        {"default_opcode_table.bin", "default_opcode_table.bin"},
        {"default_control_table.bin", "default_control_table.bin"},
        {"default_datapath_table.bin", "default_datapath_table.bin"},
    };
}

// softmax: PE0/SP0 + full act LUT family from the frozen oracle sg00 dir
// (relative to --tables, i.e. tools/ref_tables -> tools/oracle_sg00/...).
std::vector<std::pair<std::string, std::string>> tables_softmax(int M, int K) {
    std::string dir = nsf::oracle_dir(M, K);
    if (dir.empty())
        throw std::invalid_argument(
            "no softmax oracle table for this shape (128x128, 96x384)");
    std::string base = "../oracle_sg00/" + dir + "/";
    return {
        {"PE0.bin", base + "PE0.bin"},
        {"SP0.bin", base + "SP0.bin"},
        {"act_info.json", base + "act_info.json"},
        {"exp_and_others.json", base + "exp_and_others.json"},
        {"exp_and_others_bkt.bin", base + "exp_and_others_bkt.bin"},
        {"exp_and_others_ctrl.bin", base + "exp_and_others_ctrl.bin"},
        {"default_opcode_table.bin", base + "default_opcode_table.bin"},
        {"default_control_table.bin", base + "default_control_table.bin"},
        {"default_datapath_table.bin", base + "default_datapath_table.bin"},
    };
}

// sdpa: act LUT family + default tables from the frozen oracle sg00 dir
// (streams + identity npy are embedded/generated in C++, not loaded).
std::vector<std::pair<std::string, std::string>> tables_sdpa(int h, int M,
                                                             int S, int d) {
    std::string base = "../oracle_sg00/" + nsdpa::oracle_dir(h, M, S, d) + "/";
    return {
        {"act_info.json", base + "act_info.json"},
        {"exp_and_others.json", base + "exp_and_others.json"},
        {"exp_and_others_bkt.bin", base + "exp_and_others_bkt.bin"},
        {"exp_and_others_ctrl.bin", base + "exp_and_others_ctrl.bin"},
        {"default_opcode_table.bin", base + "default_opcode_table.bin"},
        {"default_control_table.bin", base + "default_control_table.bin"},
        {"default_datapath_table.bin", base + "default_datapath_table.bin"},
    };
}

void usage() {
    std::cerr <<
        "usage: emit_neff <family> [params...] --out FILE --tables DIR [--name NAME]\n"
        "  elementwise  <n> [scale]\n"
        "  add          <n>                          (y = a + b, op65 ADD)\n"
        "  matmul       <M> <K> <N>\n"
        "  rms          <M> <K> [eps]\n"
        "  rmsg         <M> <K> [eps]\n"
        "  dequant      <M> <K>\n"
        "  gather       <N> <K> <M>\n"
        "  silu         <n>                          (y = silu(gate)*up)\n"
        "  softmax      <M> <K>\n"
        "  sdpa         <h> <M> <S> <d>\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) { usage(); return 2; }
        std::string family = argv[1];
        std::vector<std::string> pos;
        std::string out, tables_dir, name;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--out" && i + 1 < argc) out = argv[++i];
            else if (a == "--tables" && i + 1 < argc) tables_dir = argv[++i];
            else if (a == "--name" && i + 1 < argc) name = argv[++i];
            else if (a == "--help" || a == "-h") { usage(); return 0; }
            else pos.push_back(a);
        }
        if (out.empty() || tables_dir.empty()) { usage(); return 2; }

        nasm::NeffBuild nb;
        if (family == "elementwise") {
            if (pos.size() < 1) { usage(); return 2; }
            int n = std::stoi(pos[0]);
            float scale = pos.size() > 1 ? std::stof(pos[1]) : 1.0f;
            auto tables = load_tables(tables_dir, tables_ew_family());
            nb = ncont::build_elementwise(n, scale, tables,
                                          name.empty() ? "elementwise" : name);
        } else if (family == "add") {
            if (pos.size() < 1) { usage(); return 2; }
            int n = std::stoi(pos[0]);
            auto tables = load_tables(tables_dir, tables_ew_family());
            nb = ncont::build_add(n, tables, name.empty() ? "resadd" : name);
        } else if (family == "matmul") {
            if (pos.size() < 3) { usage(); return 2; }
            int M = std::stoi(pos[0]), K = std::stoi(pos[1]), N = std::stoi(pos[2]);
            auto tables = load_tables(tables_dir, tables_matmul());
            nb = ncont::build_matmul(M, K, N, tables,
                                     name.empty() ? "matmul" : name);
        } else if (family == "rms") {
            if (pos.size() < 2) { usage(); return 2; }
            int M = std::stoi(pos[0]), K = std::stoi(pos[1]);
            float eps = pos.size() > 2 ? std::stof(pos[2]) : 1e-6f;
            auto tables = load_tables(tables_dir, tables_ew_family());
            nb = ncont::build_rms(M, K, eps, tables,
                                  name.empty() ? "rmsnorm" : name);
        } else if (family == "rmsg") {
            if (pos.size() < 2) { usage(); return 2; }
            int M = std::stoi(pos[0]), K = std::stoi(pos[1]);
            float eps = pos.size() > 2 ? std::stof(pos[2]) : 1e-6f;
            auto tables = load_tables(tables_dir, tables_ew_family());
            nb = ncont::build_rmsg(M, K, eps, tables,
                                   name.empty() ? "rmsg" : name);
        } else if (family == "dequant") {
            if (pos.size() < 2) { usage(); return 2; }
            int M = std::stoi(pos[0]), K = std::stoi(pos[1]);
            auto tables = load_tables(tables_dir, tables_dequant());
            nb = ncont::build_dequant(M, K, tables,
                                      name.empty() ? "dequant" : name);
        } else if (family == "gather") {
            if (pos.size() < 3) { usage(); return 2; }
            int N = std::stoi(pos[0]), K = std::stoi(pos[1]),
                M = std::stoi(pos[2]);
            auto tables = load_tables(tables_dir, tables_gather());
            nb = ncont::build_gather(N, K, M, tables,
                                     name.empty() ? "gather" : name);
        } else if (family == "silu") {
            if (pos.size() < 1) { usage(); return 2; }
            int n = std::stoi(pos[0]);
            auto tables = load_tables(tables_dir, tables_silu());
            nb = ncont::build_silu(n, tables, name.empty() ? "silu" : name);
        } else if (family == "softmax") {
            if (pos.size() < 2) { usage(); return 2; }
            int M = std::stoi(pos[0]), K = std::stoi(pos[1]);
            auto tables = load_tables(tables_dir, tables_softmax(M, K));
            nb = ncont::build_softmax(M, K, tables,
                                      name.empty() ? "softmax" : name);
        } else if (family == "sdpa") {
            if (pos.size() < 4) { usage(); return 2; }
            int h = std::stoi(pos[0]), M = std::stoi(pos[1]);
            int S = std::stoi(pos[2]), d = std::stoi(pos[3]);
            auto tables = load_tables(tables_dir, tables_sdpa(h, M, S, d));
            nb = ncont::build_sdpa(h, M, S, d, tables,
                                   name.empty() ? "sdpa" : name);
        } else {
            std::cerr << "emit_neff: unknown family '" << family << "'\n";
            usage();
            return 2;
        }

        auto bytes = nb.finish();
        write_file(out, bytes);
        std::cout << "wrote " << out << ": " << bytes.size() << "B ("
                  << nb.files.size() << " members, name=" << nb.graph_name << ")\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "emit_neff: " << e.what() << "\n";
        return 1;
    }
}
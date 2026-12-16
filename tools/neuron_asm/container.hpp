// container.hpp: C++20 NEFF container assembly (stage 1, final piece).
// Builds every container member for the four emit families and packs via
// neff_writer.hpp's NeffBuild (tar sorted member paths -> stored gzip ->
// 1024B header, digest A). I/O-free like neff_writer.hpp: frozen tables
// arrive as bytes (TableSet); the CLI (emit_neff.cpp) does the file reading.
//
// Family API: one build_<family>(params, TableSet, name) per family, all
// sharing the json/def/neff/info helpers below. Adding a family = one new
// build function + a CLI dispatch entry.
//
// Ground truth (ported faithfully): tools/lift_hip.py emit_elementwise /
// emit_matmul_synth / emit_rmsnorm / emit_dequant + tools/mm_synth.py
// 583-646 (via mm_universal.hpp). def.json is KEY-ORDER SENSITIVE (nrt
// loader rejects reordered vars): every dict is built in the exact Python
// insertion order via the ordered Json type.
#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "act.hpp"
#include "deq.hpp"
#include "dve_add.hpp"
#include "ew.hpp"
#include "gather.hpp"
#include "hexbytes.hpp"
#include "mm.hpp"
#include "mm_universal.hpp"
#include "neff_writer.hpp"
#include "nsdpa.hpp"
#include "nrmsg.hpp"
#include "rms.hpp"
#include "sf.hpp"
#include "silu.hpp"

namespace ncont {

using nasm::Json;
using nasm::NeffBuild;

// ------------------------------------------------------------- table set ----

// Frozen engine-table bytes keyed by member basename (act_info.json,
// exp_and_others*.bin, default_*_table.bin, ...).
struct TableSet {
    std::map<std::string, std::vector<uint8_t>> files;
    const std::vector<uint8_t>& at(const std::string& name) const {
        auto it = files.find(name);
        if (it == files.end())
            throw std::runtime_error("missing frozen table: " + name);
        return it->second;
    }
};

// ------------------------------------------------------------ json bits ----

inline std::string jtext(const Json& j) {
    std::string s;
    j.dump(s);
    return s;
}

inline Json str_list(const std::vector<std::string>& v) {
    Json j = Json::array();
    for (const auto& s : v) j.arr.push_back(Json::str(s));
    return j;
}

inline Json int_list(const std::vector<int>& v) {
    Json j = Json::array();
    for (int x : v) j.arr.push_back(Json::number(double(x)));
    return j;
}

inline std::vector<int> range(int a, int b) {  // [a, b)
    std::vector<int> v;
    for (int i = a; i < b; ++i) v.push_back(i);
    return v;
}

// ------------------------------------------------------- def.json pieces ----

inline Json fp8_config() {
    Json j = Json::object();
    j.set("emax_fp8_e4m3", Json::number(7));
    j.set("emax_fp8_e5m2", Json::number(14));
    j.set("fp8_range_extension", Json::boolean(true));
    j.set("fp8_sis", Json::boolean(false));
    j.set("fp8_sns", Json::boolean(false));
    j.set("ocp_sat", Json::boolean(true));
    return j;
}

inline Json dma_queue_dynamic(const std::vector<int>& sems) {
    Json j = Json::object();
    Json dd = Json::object();
    dd.set("SB_scratch_partition_offset", Json::number(0));
    dd.set("SB_scratch_partition_size", Json::number(16384));
    j.set("dynamic_dma", dd);
    j.set("fabric_path", Json::str("main"));
    j.set("num_queues", Json::number(16));
    j.set("owner", Json::str("pool"));
    j.set("semaphore_set", int_list(sems));
    j.set("type", Json::str("dynamic"));
    return j;
}

inline Json dma_queue_data(const std::string& owner, const std::vector<int>& sems,
                           const std::string& type = "data") {
    Json j = Json::object();
    j.set("fabric_path", Json::str("main"));
    j.set("num_queues", Json::number(16));
    j.set("owner", Json::str(owner));
    j.set("semaphore_set", int_list(sems));
    j.set("type", Json::str(type));
    return j;
}

inline Json sb_var() {
    Json j = Json::object();
    j.set("type", Json::str("state-buffer"));
    j.set("var_id", Json::number(0));
    return j;
}

inline Json io_var(uint64_t size, const std::string& type, int var_id) {
    Json j = Json::object();
    j.set("ops", Json::array());
    j.set("size", Json::number(double(size)));
    j.set("type", Json::str(type));
    j.set("var_id", Json::number(var_id));
    return j;
}

inline Json dge_table(const std::vector<int>& list, int var_id) {
    Json j = Json::object();
    j.set("list", int_list(list));
    j.set("type", Json::str("dge-table"));
    j.set("var_id", Json::number(var_id));
    return j;
}

inline Json file_var(const std::string& file_name, int var_id) {
    Json j = Json::object();
    j.set("alignment", Json::number(65536));
    j.set("fabric_path", Json::str("main"));
    j.set("file_name", Json::str(file_name));
    j.set("ops", Json::array());
    j.set("size", Json::number(65536));
    j.set("type", Json::str("file"));
    j.set("var_id", Json::number(var_id));
    return j;
}

// def.json debug-file lists (per family; empty = absent in Python too).
struct DbgLists {
    std::vector<std::string> act_asm, act, dve_asm, dve, pe_asm, pe,
        pool_asm, pool, sp_asm, sp, dma;
};

// The 32-key def.json skeleton, exact Python insertion order. Only
// dma_queue / debug lists / var differ between families.
inline Json def_json(const Json& dma_queue, const DbgLists& g, const Json& var) {
    Json d = Json::object();
    d.set("#rank_world_size", Json::number(0));
    d.set("act", Json::str("Activation0.json"));
    d.set("act_asm_dbg", str_list(g.act_asm));
    d.set("act_dbg", str_list(g.act));
    d.set("act_instr", Json::str("Activation0.bin"));
    Json cs = Json::object();
    cs.set("num_streams", Json::number(0));
    d.set("cc_streams", cs);
    d.set("debug_info", Json::object());
    d.set("dma_dbg", str_list(g.dma));
    d.set("dma_queue", dma_queue);
    d.set("dve", Json::str("DVE0.json"));
    d.set("dve_asm_dbg", str_list(g.dve_asm));
    d.set("dve_dbg", str_list(g.dve));
    d.set("dve_instr", Json::str("DVE0.bin"));
    d.set("fp8_conversion_config", fp8_config());
    d.set("name", Json::str("definition"));
    d.set("neff_features", Json::array());
    d.set("pe", Json::str("PE0.json"));
    d.set("pe_asm_dbg", str_list(g.pe_asm));
    d.set("pe_dbg", str_list(g.pe));
    d.set("pe_instr", Json::str("PE0.bin"));
    d.set("pool", Json::str("Pool0.json"));
    d.set("pool_asm_dbg", str_list(g.pool_asm));
    d.set("pool_dbg", str_list(g.pool));
    d.set("pool_instr", Json::str("Pool0.bin"));
    d.set("runtime_event_count", Json::number(12));
    d.set("runtime_semaphore_count", Json::number(3));
    d.set("sp", Json::str("SP0.json"));
    d.set("sp_asm_dbg", str_list(g.sp_asm));
    d.set("sp_dbg", str_list(g.sp));
    d.set("sp_instr", Json::str("SP0.bin"));
    d.set("var", var);
    d.set("version", Json::str("0.6"));
    return d;
}

// ----------------------------------------------------- engine json pieces --

inline Json engine_json(const std::string& name, const std::string& instr,
                        Json dma = Json::array()) {
    Json j = Json::object();
    j.set("dma", dma);
    j.set("engine_id", Json::number(0));
    j.set("instr", Json::str(instr));
    j.set("name", Json::str(name));
    return j;
}

// tables_last: emit "dve_tables" after "name" (silu_synth.py key order; the
// device-verified Python container). Default = elementwise/rms key order.
inline Json dve_json(bool with_tables, bool tables_last = false) {
    Json j = Json::object();
    j.set("dma", Json::array());
    if (with_tables && !tables_last) {
        Json t = Json::object();
        t.set("control_table", Json::str("default_control_table.bin"));
        t.set("datapath_table", Json::str("default_datapath_table.bin"));
        t.set("opcode_table", Json::str("default_opcode_table.bin"));
        Json arr = Json::array();
        arr.arr.push_back(t);
        j.set("dve_tables", arr);
    }
    j.set("engine_id", Json::number(0));
    j.set("instr", Json::str("DVE0.bin"));
    j.set("name", Json::str("DVE0.json"));
    if (with_tables && tables_last) {
        Json t = Json::object();
        t.set("control_table", Json::str("default_control_table.bin"));
        t.set("datapath_table", Json::str("default_datapath_table.bin"));
        t.set("opcode_table", Json::str("default_opcode_table.bin"));
        Json arr = Json::array();
        arr.arr.push_back(t);
        j.set("dve_tables", arr);
    }
    return j;
}

inline Json act_json(const std::vector<std::string>& sets) {
    Json j = Json::object();
    j.set("act_info", Json::str("act_info.json"));
    j.set("act_semaphore", Json::number(12));
    j.set("activation_function_sets", str_list(sets));
    j.set("dma", Json::array());
    j.set("engine_id", Json::number(0));
    j.set("instr", Json::str("Activation0.bin"));
    j.set("name", Json::str("Activation0.json"));
    return j;
}

// ------------------------------------------------------ top-level pieces ----

inline std::string kelf_text() {
    Json g = Json::object();
    g.set("definition", Json::str("sg00/def.json"));
    g.set("name", Json::str("sg00"));
    Json arr = Json::array();
    arr.arr.push_back(g);
    Json j = Json::object();
    j.set("graphs", arr);
    j.set("version", Json::str("0.5"));
    j.set("target", Json::str("sunda"));
    j.set("revision", Json::str(""));
    return jtext(j);
}

inline std::string info_text(const std::string& neff_name,
                             const std::string& tool = "behemoth-reverse-0.1") {
    Json j = Json::object();
    j.set("tool_version", Json::str(tool));
    j.set("kelp_version", Json::str("Dynamic"));
    j.set("name", Json::str(neff_name));
    j.set("num_tpb", Json::number(1));
    j.set("num_tpb_requested", Json::number(1));
    Json n = Json::array();
    n.arr.push_back(Json::number(1));
    for (int i = 0; i < 63; ++i) n.arr.push_back(Json::number(0));
    j.set("num_tpb_per_node", n);
    return jtext(j);
}

inline Json null_node(const std::string& name) {
    Json j = Json::object();
    j.set("op", Json::str("null"));
    j.set("name", Json::str(name));
    j.set("inputs", Json::array());
    j.set("output_names", str_list({name}));
    j.set("is_param", Json::str("0"));
    return j;
}

inline Json tvm_node(int num_inputs, const std::vector<std::vector<int>>& inputs,
                     int num_outputs = 1,
                     const std::vector<std::string>& output_names = {"output0"}) {
    Json j = Json::object();
    j.set("op", Json::str("tvm_op"));
    j.set("name", Json::str("sg_coreV10"));
    Json attrs = Json::object();
    attrs.set("func_name", Json::str("__kelf"));
    attrs.set("flatten_data", Json::str("0"));
    attrs.set("num_inputs", Json::str(std::to_string(num_inputs)));
    attrs.set("kelf", Json::str("kelf-0.json"));
    attrs.set("num_outputs", Json::str(std::to_string(num_outputs)));
    j.set("attrs", attrs);
    Json ins = Json::array();
    for (const auto& v : inputs) ins.arr.push_back(int_list(v));
    j.set("inputs", ins);
    j.set("output_names", str_list(output_names));
    return j;
}

inline Json sig_input(int id, const std::string& dtype,
                     const std::vector<int>& shape) {
    Json j = Json::object();
    j.set("id", Json::number(id));
    j.set("dtype", Json::str(dtype));
    j.set("shape", int_list(shape));
    return j;
}

// neff.json: nodes / arg_nodes / heads / attrs / node_row_ptr / metadata.
inline std::string neff_text(const std::vector<Json>& nodes,
                             const std::vector<int>& arg_nodes,
                             const std::vector<std::vector<int>>& heads,
                             const std::vector<std::vector<int>>& shapes,
                             const std::vector<std::string>& dltype,
                             const std::vector<int>& storage_id,
                             const std::vector<int>& node_row_ptr,
                             const Json& sig_inputs) {
    Json j = Json::object();
    Json na = Json::array();
    for (const auto& nd : nodes) na.arr.push_back(nd);
    j.set("nodes", na);
    j.set("arg_nodes", int_list(arg_nodes));
    Json hd = Json::array();
    for (const auto& h : heads) hd.arr.push_back(int_list(h));
    j.set("heads", hd);

    Json attrs = Json::object();
    Json shp = Json::array();
    shp.arr.push_back(Json::str("list_shape"));
    Json sl = Json::array();
    for (const auto& s : shapes) sl.arr.push_back(int_list(s));
    shp.arr.push_back(sl);
    attrs.set("shape", shp);
    Json dlt = Json::array();
    dlt.arr.push_back(Json::str("list_str"));
    dlt.arr.push_back(str_list(dltype));
    attrs.set("dltype", dlt);
    Json stid = Json::array();
    stid.arr.push_back(Json::str("list_int"));
    stid.arr.push_back(int_list(storage_id));
    attrs.set("storage_id", stid);
    j.set("attrs", attrs);

    j.set("node_row_ptr", int_list(node_row_ptr));

    Json meta = Json::object();
    Json sigs = Json::object();
    Json def = Json::object();
    def.set("inputs", sig_inputs);
    def.set("outputs", Json::object());
    sigs.set("default", def);
    meta.set("signatures", sigs);
    j.set("metadata", meta);
    return jtext(j);
}

// ------------------------------------------------------------- assembly ----

// Member collector; sg00/ prefix helper. finalize() sorts members by name
// (python neff_emit.py tars sorted(rglob)) and hands off to NeffBuild.
struct Members {
    std::vector<nasm::NeffFile> files;
    void add(const std::string& n, const std::vector<uint8_t>& d) {
        files.push_back({n, d});
    }
    void add_text(const std::string& n, const std::string& t) {
        files.push_back({n, {t.begin(), t.end()}});
    }
    void add_sg(const std::string& n, const std::vector<uint8_t>& d) {
        add("sg00/" + n, d);
    }
    void add_sg_text(const std::string& n, const std::string& t) {
        add_sg(n, {t.begin(), t.end()});
    }
    void add_tables(const TableSet& t, const std::vector<std::string>& names) {
        for (const auto& n : names) add_sg(n, t.at(n));
    }
};

inline NeffBuild finalize(std::vector<nasm::NeffFile> files,
                          const std::string& graph_name) {
    std::sort(files.begin(), files.end(),
              [](const nasm::NeffFile& a, const nasm::NeffFile& b) {
                  return a.name < b.name;
              });
    NeffBuild nb;
    nb.graph_name = graph_name;
    nb.files = std::move(files);
    return nb;
}

// ------------------------------------------------------------- families ----

// Shared assembly for the ew template-A container family (elementwise,
// add): streams + ref tables + sg texts + def/neff/kelf/metrics/info.
inline NeffBuild ew_assembly(
    const std::map<std::string, std::vector<uint8_t>>& streams, int n,
    const TableSet& tables, const std::string& name) {
    Members m;
    for (const auto& [fn, data] : streams) m.add_sg(fn, data);
    m.add_tables(tables, {"act_info.json", "exp_and_others.json",
                          "exp_and_others_bkt.bin", "exp_and_others_ctrl.bin",
                          "default_opcode_table.bin", "default_control_table.bin",
                          "default_datapath_table.bin"});
    m.add_sg_text("PE0.json", jtext(engine_json("PE0.json", "PE0.bin")));
    m.add_sg_text("DVE0.json", jtext(dve_json(true)));
    m.add_sg_text("Pool0.json", jtext(engine_json("Pool0.json", "Pool0.bin")));
    m.add_sg_text("SP0.json", jtext(engine_json("SP0.json", "SP0.bin")));
    m.add_sg_text("Activation0.json", jtext(act_json({"exp_and_others"})));

    Json var = Json::object();
    var.set("DGETable0", dge_table({1, 2, 3}, 4));
    var.set("SB", sb_var());
    var.set("input0", io_var(uint64_t(n) * 4, "input", 1));
    var.set("input1", io_var(uint64_t(n) * 4, "input", 2));
    var.set("output0", io_var(uint64_t(n) * 4, "output", 3));
    Json dq = Json::object();
    dq.set("qPoolDynamic", dma_queue_dynamic(range(8, 24)));
    DbgLists g;
    g.act_asm = {"debug_info_asm_Activation.dbg"};
    g.act = {"debug_info_backend_Activation.dbg"};
    g.dve_asm = {"debug_info_asm_DVE.dbg"};
    g.dve = {"debug_info_backend_DVE.dbg"};
    g.pe_asm = {"debug_info_asm_PE.dbg"};
    g.pe = {"debug_info_backend_PE.dbg"};
    g.pool_asm = {"debug_info_asm_Pool.dbg"};
    g.pool = {"debug_info_backend_Pool.dbg"};
    g.sp_asm = {"debug_info_asm_SP.dbg"};
    g.sp = {"debug_info_backend_SP.dbg"};
    g.dma = {"debug_info_backend_DMA.dbg"};
    m.add_sg_text("def.json", jtext(def_json(dq, g, var)));

    std::vector<Json> nodes = {null_node("input0"), null_node("input1"),
                               tvm_node(2, {{0, 0, 0}, {1, 0, 0}})};
    Json sig = Json::object();
    sig.set("input0", sig_input(0, "float32", {1, n}));
    sig.set("input1", sig_input(1, "float32", {1, n}));
    m.add_text("neff.json",
               neff_text(nodes, {0, 1}, {{2, 0, 0}}, {{1, n}, {1, n}, {1, n}},
                         {"float32", "float32", "float32"}, {0, 1, 2},
                         {0, 1, 2, 3}, sig));
    m.add_text("kelf-0.json", kelf_text());
    m.add_text("metrics.json", "[]");
    m.add_text("info.json", info_text(name + ".neff"));
    return finalize(std::move(m.files), name + ".neff");
}

// elementwise(n, scale): y = scale*x*w over n f32. Streams = ew synth.
inline NeffBuild build_elementwise(int n, float scale, const TableSet& tables,
                                   const std::string& name = "elementwise") {
    int P = (n + 127) / 128;
    if (n <= 0 || P > 4095)
        throw std::invalid_argument(
            "n out of supported numerics range (1..~524160; P*16 must fit u16)");
    auto streams = new_::synth_streams(n, scale);
    return ew_assembly(streams, n, tables, name);
}

// add(n): y = a + b over n f32 (residual_add / split-K merge primitive).
// Streams = ew template A with the op65 ALU code patched to ADD (0x8004);
// ACT scale 1.0 makes the activate pass an f32 bit-exact passthrough.
// Template A requires n > 128.
// RMW contract (memory 35): output0 is a SEPARATE HBM variable, never
// aliased to input0/input1. Runtime state += x: input0 = state, input1 = x,
// read output0, then state <- output0 (copy or buffer swap = ping-pong).
inline NeffBuild build_add(int n, const TableSet& tables,
                           const std::string& name = "resadd") {
    if (n <= 128)
        throw std::invalid_argument(
            "build_add: op65 TT arith requires n>128 (template A)");
    int P = (n + 127) / 128;
    if (P > 4095)
        throw std::invalid_argument(
            "build_add: n out of supported numerics range (P*16 must fit u16)");
    auto streams = dve_add::synth_add_streams(n);
    return ew_assembly(streams, n, tables, name);
}

// matmul(M, K, N): y = x @ w. Streams = mm synth PE/Pool + act synth +
// universal DVE/SP + identity npy + identity SP0 dma desc.
inline NeffBuild build_matmul(int M, int K, int N, const TableSet& tables,
                              const std::string& name = "matmul") {
    Members m;
    m.add_sg("PE0.bin", nmm::synth_pe(M, K, N));
    m.add_sg("Pool0.bin", nmm::synth_pool(M, K, N));
    m.add_sg("Activation0.bin", nact::synth_act(M, K, N));
    m.add_sg("DVE0.bin", nmmu::universal_dve());
    m.add_sg("SP0.bin", nmmu::universal_sp());
    m.add_tables(tables, {"act_info.json", "exp_and_others.json",
                          "exp_and_others_bkt.bin", "exp_and_others_ctrl.bin",
                          "default_opcode_table.bin", "default_control_table.bin",
                          "default_datapath_table.bin"});
    m.add_sg_text("PE0.json", jtext(engine_json("PE0.json", "PE0.bin")));
    m.add_sg_text("Pool0.json", jtext(engine_json("Pool0.json", "Pool0.bin")));
    m.add_sg_text("DVE0.json", jtext(dve_json(false)));
    Json dma = Json::array();
    dma.arr.push_back(nmmu::identity_desc(M, K, N));
    m.add_sg_text("SP0.json", jtext(engine_json("SP0.json", "SP0.bin", dma)));
    m.add_sg_text("Activation0.json", jtext(act_json({"exp_and_others"})));
    m.add_sg("identity_0_sg0000.npy", nmmu::identity_npy());

    Json var = Json::object();
    var.set("SB", sb_var());
    var.set("input0", io_var(uint64_t(M) * K * 4, "input", 1));
    var.set("input1", io_var(uint64_t(K) * N * 4, "input", 2));
    var.set("output0", io_var(uint64_t(M) * N * 4, "output", 3));
    var.set("identity_0_sg0000", file_var("identity_0_sg0000.npy", 4));
    var.set("DGETable0", dge_table({1, 2, 3}, 5));
    Json dq = Json::object();
    for (const auto& [q, sems] : nmmu::queue_sets()) {
        if (q == "qPoolDynamic")
            dq.set(q, dma_queue_dynamic(sems));
        else
            dq.set(q, dma_queue_data(q.rfind("qSP", 0) == 0 ? "sp" : "pool", sems));
    }
    DbgLists g;  // matmul debug lists all empty
    m.add_sg_text("def.json", jtext(def_json(dq, g, var)));

    std::vector<Json> nodes = {null_node("input0"), null_node("input1"),
                               tvm_node(2, {{0, 0, 0}, {1, 0, 0}})};
    Json sig = Json::object();
    sig.set("input0", sig_input(0, "float32", {M, K}));
    sig.set("input1", sig_input(1, "float32", {K, N}));
    m.add_text("neff.json",
               neff_text(nodes, {0, 1}, {{2, 0, 0}}, {{M, K}, {K, N}, {M, N}},
                         {"float32", "float32", "float32"}, {0, 1, 2},
                         {0, 1, 2, 3}, sig));
    m.add_text("kelf-0.json", kelf_text());
    m.add_text("metrics.json", "[]");
    m.add_text("info.json", info_text(name + ".neff"));
    return finalize(std::move(m.files), name + ".neff");
}

// rms(M, K, eps): y = x * rsqrt(mean(x^2) + eps). Streams = rms synth
// (DVE/ACT/Pool) + the 128B prologue for PE0/SP0 (rms_synth.PROLOGUE ==
// ew prologue, byte-compared).
inline NeffBuild build_rms(int M, int K, float eps, const TableSet& tables,
                           const std::string& name = "rmsnorm") {
    if (!nrms::validated(M, K))
        throw std::invalid_argument(
            "rms synth validated only for (M,128) M in {128..512 step 128}");
    auto streams = nrms::synth_streams(M, K, eps);
    Members m;
    m.add_sg("DVE0.bin", streams["DVE0.bin"]);
    m.add_sg("Activation0.bin", streams["Activation0.bin"]);
    m.add_sg("Pool0.bin", streams["Pool0.bin"]);
    m.add_sg("PE0.bin", new_::prologue());
    m.add_sg("SP0.bin", new_::prologue());
    m.add_tables(tables, {"act_info.json", "exp_and_others.json",
                          "exp_and_others_bkt.bin", "exp_and_others_ctrl.bin",
                          "default_opcode_table.bin", "default_control_table.bin",
                          "default_datapath_table.bin"});
    m.add_sg_text("PE0.json", jtext(engine_json("PE0.json", "PE0.bin")));
    m.add_sg_text("SP0.json", jtext(engine_json("SP0.json", "SP0.bin")));
    m.add_sg_text("Pool0.json", jtext(engine_json("Pool0.json", "Pool0.bin")));
    m.add_sg_text("DVE0.json", jtext(dve_json(true)));
    m.add_sg_text("Activation0.json", jtext(act_json({"exp_and_others"})));

    Json var = Json::object();
    var.set("DGETable0", dge_table({1, 2}, 3));
    var.set("SB", sb_var());
    var.set("input0", io_var(uint64_t(M) * K * 4, "input", 1));
    var.set("output0", io_var(uint64_t(M) * K * 4, "output", 2));
    Json dq = Json::object();
    dq.set("qPoolDynamic", dma_queue_dynamic(range(8, 24)));
    DbgLists g;
    g.act_asm = {"debug_info_asm_Activation.dbg"};
    g.dve_asm = {"debug_info_asm_DVE.dbg"};
    g.pe_asm = {"debug_info_asm_PE.dbg"};
    g.pool_asm = {"debug_info_asm_Pool.dbg"};
    g.dma = {"debug_info_backend_DMA.dbg"};
    m.add_sg_text("def.json", jtext(def_json(dq, g, var)));

    std::vector<Json> nodes = {null_node("input0"), tvm_node(1, {{0, 0, 0}})};
    Json sig = Json::object();
    sig.set("input0", sig_input(0, "float32", {M, K}));
    m.add_text("neff.json",
               neff_text(nodes, {0}, {{1, 0, 0}}, {{M, K}, {M, K}},
                         {"float32", "float32"}, {0, 1}, {0, 1, 2}, sig));
    m.add_text("kelf-0.json", kelf_text());
    m.add_text("metrics.json", "[]");
    m.add_text("info.json", info_text(name + ".neff"));
    return finalize(std::move(m.files), name + ".neff");
}

// rmsg(M, K, eps): TWO outputs from one rms graph -
//   y0 = x * rsqrt(mean(x^2, -1) + eps)
//   y1 = x * g   * rsqrt(mean(x^2, -1) + eps)
// Streams = nrmsg synth (DVE/Pool/PE/ACT, byte-exact vs the 8 frozen
// rmsg oracles); SP0 = the 128B prologue (rms family). def.json mirrors the
// rmsg128 oracle exactly: var order DGETable0/SB/input0/input1/output0/
// output1, DGETable0 list [1,2,3,4] var_id 5, every dbg list populated,
// NO identity/file var (the compiler ships none for this graph). neff.json =
// the 2-output wrapper (heads = one entry per output, node_row_ptr =
// [0..nnodes] then nnodes+nouts) per memory 163.
inline NeffBuild build_rmsg(int M, int K, float eps, const TableSet& tables,
                            const std::string& name = "rmsg") {
    if (!nrmsg::validated(M, K))
        throw std::invalid_argument(
            "rmsg synth validated only for the 8 frozen oracles");
    auto streams = nrmsg::synth_streams(M, K, eps);
    Members m;
    m.add_sg("DVE0.bin", streams["DVE0.bin"]);
    m.add_sg("Activation0.bin", streams["Activation0.bin"]);
    m.add_sg("Pool0.bin", streams["Pool0.bin"]);
    m.add_sg("PE0.bin", streams["PE0.bin"]);
    m.add_sg("SP0.bin", new_::prologue());
    m.add_tables(tables, {"act_info.json", "exp_and_others.json",
                          "exp_and_others_bkt.bin", "exp_and_others_ctrl.bin",
                          "default_opcode_table.bin", "default_control_table.bin",
                          "default_datapath_table.bin"});
    m.add_sg_text("PE0.json", jtext(engine_json("PE0.json", "PE0.bin")));
    m.add_sg_text("SP0.json", jtext(engine_json("SP0.json", "SP0.bin")));
    m.add_sg_text("Pool0.json", jtext(engine_json("Pool0.json", "Pool0.bin")));
    m.add_sg_text("DVE0.json", jtext(dve_json(true)));
    m.add_sg_text("Activation0.json", jtext(act_json({"exp_and_others"})));

    Json var = Json::object();
    var.set("DGETable0", dge_table({1, 2, 3, 4}, 5));
    var.set("SB", sb_var());
    var.set("input0", io_var(uint64_t(M) * K * 4, "input", 1));
    var.set("input1", io_var(uint64_t(K) * 4, "input", 2));
    var.set("output0", io_var(uint64_t(M) * K * 4, "output", 3));
    var.set("output1", io_var(uint64_t(M) * K * 4, "output", 4));
    Json dq = Json::object();
    dq.set("qPoolDynamic", dma_queue_dynamic(range(8, 24)));
    DbgLists g;
    g.act_asm = {"debug_info_asm_Activation.dbg"};
    g.act = {"debug_info_backend_Activation.dbg"};
    g.dve_asm = {"debug_info_asm_DVE.dbg"};
    g.dve = {"debug_info_backend_DVE.dbg"};
    g.pe_asm = {"debug_info_asm_PE.dbg"};
    g.pe = {"debug_info_backend_PE.dbg"};
    g.pool_asm = {"debug_info_asm_Pool.dbg"};
    g.pool = {"debug_info_backend_Pool.dbg"};
    g.sp_asm = {"debug_info_asm_SP.dbg"};
    g.sp = {"debug_info_backend_SP.dbg"};
    g.dma = {"debug_info_backend_DMA.dbg"};
    m.add_sg_text("def.json", jtext(def_json(dq, g, var)));

    std::vector<Json> nodes = {null_node("input0"), null_node("input1"),
                               tvm_node(2, {{0, 0, 0}, {1, 0, 0}}, 2,
                                        {"output0", "output1"})};
    Json sig = Json::object();
    sig.set("input0", sig_input(0, "float32", {M, K}));
    sig.set("input1", sig_input(1, "float32", {K}));
    m.add_text("neff.json",
               neff_text(nodes, {0, 1}, {{2, 0, 0}, {2, 1, 0}},
                         {{M, K}, {K}, {M, K}, {M, K}},
                         {"float32", "float32", "float32", "float32"},
                         {0, 1, 2, 3}, {0, 1, 2, 3, 5}, sig));
    m.add_text("kelf-0.json", kelf_text());
    m.add_text("metrics.json", "[]");
    m.add_text("info.json", info_text(name + ".neff"));
    return finalize(std::move(m.files), name + ".neff");
}

// dequant(M, K): y = q.cast(f32) * s[None, :]. Streams = deq synth.
// Activation set EMPTY (shipping exp_and_others breaks load).
inline NeffBuild build_dequant(int M, int K, const TableSet& tables,
                               const std::string& name = "dequant") {
    bool m128 = (M == 128 && K >= 64 && K <= 256 && K % 64 == 0);
    bool m64 = (M == 64 && (K == 128 || K == 192 || K == 256));
    if (!m128 && !m64)
        throw std::invalid_argument(
            "dequant synth: M128 family (K 64..256 mult 64) or M64 K in "
            "{128,192,256}");
    auto streams = ndeq::synth_streams(M, K);
    Members m;
    for (const auto& [fn, data] : streams) m.add_sg(fn, data);
    m.add_tables(tables, {"act_info.json", "default_opcode_table.bin",
                          "default_control_table.bin", "default_datapath_table.bin"});
    m.add_sg_text("PE0.json", jtext(engine_json("PE0.json", "PE0.bin")));
    m.add_sg_text("DVE0.json", jtext(dve_json(true)));
    m.add_sg_text("Pool0.json", jtext(engine_json("Pool0.json", "Pool0.bin")));
    m.add_sg_text("SP0.json", jtext(engine_json("SP0.json", "SP0.bin")));
    m.add_sg_text("Activation0.json", jtext(act_json({})));

    Json var = Json::object();
    var.set("DGETable0", dge_table({2, 1, 3}, 4));
    var.set("SB", sb_var());
    var.set("input0", io_var(uint64_t(M) * K, "input", 1));
    var.set("input1", io_var(uint64_t(K) * 4, "input", 2));
    var.set("output0", io_var(uint64_t(M) * K * 4, "output", 3));
    Json dq = Json::object();
    dq.set("qPoolDynamic", dma_queue_dynamic(range(8, 24)));
    DbgLists g;
    g.act_asm = {"debug_info_asm_Activation.dbg"};
    g.dve_asm = {"debug_info_asm_DVE.dbg"};
    g.pe_asm = {"debug_info_asm_PE.dbg"};
    g.pool_asm = {"debug_info_asm_Pool.dbg"};
    g.sp_asm = {"debug_info_asm_SP.dbg"};
    g.dma = {"debug_info_backend_DMA.dbg"};
    m.add_sg_text("def.json", jtext(def_json(dq, g, var)));

    std::vector<Json> nodes = {null_node("input0"), null_node("input1"),
                               tvm_node(2, {{0, 0, 0}, {1, 0, 0}})};
    Json sig = Json::object();
    sig.set("input0", sig_input(0, "uint8", {M, K}));
    sig.set("input1", sig_input(1, "float32", {K}));
    m.add_text("neff.json",
               neff_text(nodes, {0, 1}, {{2, 0, 0}}, {{M, K}, {K}, {M, K}},
                         {"uint8", "float32", "float32"}, {0, 1, 2},
                         {0, 1, 2, 3}, sig));
    m.add_text("kelf-0.json", kelf_text());
    m.add_text("metrics.json", "[]");
    m.add_text("info.json", info_text(name + ".neff"));
    return finalize(std::move(m.files), name + ".neff");
}

// gather(N, K, M): y[M, K] = table[indices[M], :], table [N, K] f32,
// indices [M] int32 (jnp.take / embed / select_rows). Streams = gather
// synth. Activation set EMPTY (act_semaphore 12, no exp LUT). def.json
// mirrors the gather256x128x64 oracle: var order DGETable0/SB/input0/
// input1/output0, DGE list [2,1,3] var_id 4, every dbg list populated.
// VALIDATED = 8 byte-exact shapes (ngather::validated).
inline NeffBuild build_gather(int N, int K, int M, const TableSet& tables,
                              const std::string& name = "gather") {
    if (!ngather::validated(N, K, M))
        throw std::invalid_argument(
            "gather synth validated only for the 8 byte-exact shapes "
            "(N,K,M in {(256,128,16/32/64/96/128),(256,256,64),"
            "(512,128,64),(512,256,64)}); M=256 is a distinct code path");
    auto streams = ngather::synth_streams(N, K, M);
    Members m;
    for (const auto& [fn, data] : streams) m.add_sg(fn, data);
    m.add_tables(tables, {"act_info.json", "default_opcode_table.bin",
                          "default_control_table.bin", "default_datapath_table.bin"});
    m.add_sg_text("PE0.json", jtext(engine_json("PE0.json", "PE0.bin")));
    m.add_sg_text("DVE0.json", jtext(dve_json(true)));
    m.add_sg_text("Pool0.json", jtext(engine_json("Pool0.json", "Pool0.bin")));
    m.add_sg_text("SP0.json", jtext(engine_json("SP0.json", "SP0.bin")));
    m.add_sg_text("Activation0.json", jtext(act_json({})));

    Json var = Json::object();
    var.set("DGETable0", dge_table({2, 1, 3}, 4));
    var.set("SB", sb_var());
    var.set("input0", io_var(uint64_t(N) * K * 4, "input", 1));
    var.set("input1", io_var(uint64_t(M) * 4, "input", 2));
    var.set("output0", io_var(uint64_t(M) * K * 4, "output", 3));
    Json dq = Json::object();
    dq.set("qPoolDynamic", dma_queue_dynamic(range(8, 24)));
    DbgLists g;
    g.act_asm = {"debug_info_asm_Activation.dbg"};
    g.act = {"debug_info_backend_Activation.dbg"};
    g.dve_asm = {"debug_info_asm_DVE.dbg"};
    g.dve = {"debug_info_backend_DVE.dbg"};
    g.pe_asm = {"debug_info_asm_PE.dbg"};
    g.pe = {"debug_info_backend_PE.dbg"};
    g.pool_asm = {"debug_info_asm_Pool.dbg"};
    g.pool = {"debug_info_backend_Pool.dbg"};
    g.sp_asm = {"debug_info_asm_SP.dbg"};
    g.sp = {"debug_info_backend_SP.dbg"};
    g.dma = {"debug_info_backend_DMA.dbg"};
    m.add_sg_text("def.json", jtext(def_json(dq, g, var)));

    std::vector<Json> nodes = {null_node("input0"), null_node("input1"),
                               tvm_node(2, {{0, 0, 0}, {1, 0, 0}})};
    Json sig = Json::object();
    sig.set("input0", sig_input(0, "float32", {N, K}));
    sig.set("input1", sig_input(1, "int32", {M}));
    m.add_text("neff.json",
               neff_text(nodes, {0, 1}, {{2, 0, 0}}, {{N, K}, {M}, {M, K}},
                         {"float32", "int32", "float32"}, {0, 1, 2},
                         {0, 1, 2, 3}, sig));
    m.add_text("kelf-0.json", kelf_text());
    m.add_text("metrics.json", "[]");
    m.add_text("info.json", info_text(name + ".neff"));
    return finalize(std::move(m.files), name + ".neff");
}

// silu(n): y = silu(gate) * up = gate * sigmoid(gate) * up over n f32.
// Streams = nsilu synth (ACT sigmoid LUT func 5 + DVE op65 MULT chain).
// Tables = sigmoid LUT set (act_info.json + sigmoid_and_others*).
// VALIDATED = {1024, 4096, 8192} (nsilu::validated). Two f32 inputs
// (gate, up), one f32 output, shape [1,n].
inline NeffBuild build_silu(int n, const TableSet& tables,
                            const std::string& name = "silu") {
    if (!nsilu::validated(n))
        throw std::invalid_argument(
            "silu synth validated only for n in {1024, 4096, 8192}");
    auto streams = nsilu::synth_streams(n);
    Members m;
    for (const auto& [fn, data] : streams) m.add_sg(fn, data);
    m.add_tables(tables, {"act_info.json", "sigmoid_and_others.json",
                          "sigmoid_and_others_bkt.bin", "sigmoid_and_others_ctrl.bin",
                          "default_opcode_table.bin", "default_control_table.bin",
                          "default_datapath_table.bin"});
    m.add_sg_text("PE0.json", jtext(engine_json("PE0.json", "PE0.bin")));
    m.add_sg_text("DVE0.json", jtext(dve_json(true, true)));
    m.add_sg_text("Pool0.json", jtext(engine_json("Pool0.json", "Pool0.bin")));
    m.add_sg_text("SP0.json", jtext(engine_json("SP0.json", "SP0.bin")));
    m.add_sg_text("Activation0.json", jtext(act_json({"sigmoid_and_others"})));

    Json var = Json::object();
    var.set("SB", sb_var());
    var.set("input0", io_var(uint64_t(n) * 4, "input", 1));
    var.set("input1", io_var(uint64_t(n) * 4, "input", 2));
    var.set("output0", io_var(uint64_t(n) * 4, "output", 3));
    var.set("DGETable0", dge_table({1, 2, 3}, 4));
    Json dq = Json::object();
    dq.set("qPoolDynamic", dma_queue_dynamic(range(8, 24)));
    dq.set("qSPSpillReload0", dma_queue_data("sp", range(24, 40), "data"));
    DbgLists g;  // empty: Python silu emit() ships no debug files, so def.json dbg lists stay []
    m.add_sg_text("def.json", jtext(def_json(dq, g, var)));

    std::vector<Json> nodes = {null_node("input0"), null_node("input1"),
                               tvm_node(2, {{0, 0, 0}, {1, 0, 0}})};
    Json sig = Json::object();
    sig.set("input0", sig_input(0, "float32", {1, n}));
    sig.set("input1", sig_input(1, "float32", {1, n}));
    m.add_text("neff.json",
               neff_text(nodes, {0, 1}, {{2, 0, 0}}, {{1, n}, {1, n}, {1, n}},
                         {"float32", "float32", "float32"}, {0, 1, 2},
                         {0, 1, 2, 3}, sig));
    m.add_text("kelf-0.json", kelf_text());
    m.add_text("metrics.json", "[]");
    m.add_text("info.json", info_text(name + ".neff", "behemoth-silu-synth-0.1"));
    return finalize(std::move(m.files), name + ".neff");
}

// softmax(M, K): y = softmax(x, -1) rowwise. Streams = sf synth (DVE/ACT/
// Pool); PE0/SP0 + act LUT tables = frozen oracle bytes (TableSet must
// carry PE0.bin / SP0.bin / act_info.json / exp_and_others* / default_*).
// Shapes = lift_hip.SOFTMAX_ORACLE_DIRS mirror; device-validated = (128,128)
// only (sf_synth.VALIDATED).
inline NeffBuild build_softmax(int M, int K, const TableSet& tables,
                               const std::string& name = "softmax") {
    if (!nsf::has_oracle(M, K))
        throw std::invalid_argument(
            "no softmax oracle table for this shape (128x128, 96x384)");
    auto streams = nsf::synth_streams(M, K);
    Members m;
    m.add_sg("DVE0.bin", streams["DVE0.bin"]);
    m.add_sg("Activation0.bin", streams["Activation0.bin"]);
    m.add_sg("Pool0.bin", streams["Pool0.bin"]);
    m.add_sg("PE0.bin", tables.at("PE0.bin"));
    m.add_sg("SP0.bin", tables.at("SP0.bin"));
    m.add_tables(tables, {"act_info.json", "exp_and_others.json",
                          "exp_and_others_bkt.bin", "exp_and_others_ctrl.bin",
                          "default_opcode_table.bin", "default_control_table.bin",
                          "default_datapath_table.bin"});
    m.add_sg_text("PE0.json", jtext(engine_json("PE0.json", "PE0.bin")));
    m.add_sg_text("SP0.json", jtext(engine_json("SP0.json", "SP0.bin")));
    m.add_sg_text("Pool0.json", jtext(engine_json("Pool0.json", "Pool0.bin")));
    m.add_sg_text("DVE0.json", jtext(dve_json(true)));
    m.add_sg_text("Activation0.json", jtext(act_json({"exp_and_others"})));

    Json var = Json::object();
    var.set("DGETable0", dge_table({1, 2}, 3));
    var.set("SB", sb_var());
    var.set("input0", io_var(uint64_t(M) * K * 4, "input", 1));
    var.set("output0", io_var(uint64_t(M) * K * 4, "output", 2));
    Json dq = Json::object();
    dq.set("qPoolDynamic", dma_queue_dynamic(range(8, 24)));
    DbgLists g;
    g.act_asm = {"debug_info_asm_Activation.dbg"};
    g.act = {"debug_info_backend_Activation.dbg"};
    g.dve_asm = {"debug_info_asm_DVE.dbg"};
    g.dve = {"debug_info_backend_DVE.dbg"};
    g.pe_asm = {"debug_info_asm_PE.dbg"};
    g.pe = {"debug_info_backend_PE.dbg"};
    g.pool_asm = {"debug_info_asm_Pool.dbg"};
    g.pool = {"debug_info_backend_Pool.dbg"};
    g.sp_asm = {"debug_info_asm_SP.dbg"};
    g.sp = {"debug_info_backend_SP.dbg"};
    g.dma = {"debug_info_backend_DMA.dbg"};
    m.add_sg_text("def.json", jtext(def_json(dq, g, var)));

    std::vector<Json> nodes = {null_node("input0"), tvm_node(1, {{0, 0, 0}})};
    Json sig = Json::object();
    sig.set("input0", sig_input(0, "float32", {M, K}));
    m.add_text("neff.json",
               neff_text(nodes, {0}, {{1, 0, 0}}, {{M, K}, {M, K}},
                         {"float32", "float32"}, {0, 1}, {0, 1, 2}, sig));
    m.add_text("kelf-0.json", kelf_text());
    m.add_text("metrics.json", "[]");
    m.add_text("info.json", info_text(name + ".neff"));
    return finalize(std::move(m.files), name + ".neff");
}

// sdpa(h, M, S, d): y = softmax(q @ k^T * scale, axis=-1) @ v, 3 inputs
// (q/k/v) + 1 output. Streams = nsdpa synth (5 engines, byte-exact vs the
// 29 frozen oracles). def.json mirrors the oracle exactly: var order
// DGETable0/SB/identity_<id>_sg0000/input0/input1/input2/output0, DGE
// list [1,2,3,4] var_id 6, every dbg list populated, qPoolDynamic +
// qSPSpillReload0 (+ qPoolIO0/qSPIO0 for the 250x200 spill-reload
// variant). SP0.json carries the oracle spill/reload dma descs; the
// identity npy (all 29 byte-identical = eye(128) f32) is generated.
// tensor_map.json mirrors the oracle (io entries + identity CRSM entry).
inline NeffBuild build_sdpa(int h, int M, int S, int d, const TableSet& tables,
                            const std::string& name = "sdpa") {
    if (!nsdpa::validated(h, M, S, d))
        throw std::invalid_argument(
            "sdpa synth validated only for the 29 frozen oracles");
    auto streams = nsdpa::synth_streams(h, M, S, d);
    auto meta = nsdpa::shape_meta(h, M, S, d);
    std::string id = std::to_string(meta.identity_id);
    std::string idfile = "value_sg0000_identity_" + id + "_CRSM.npy";
    Members m;
    for (const auto& [fn, data] : streams) m.add_sg(fn, data);
    m.add_tables(tables, {"act_info.json", "exp_and_others.json",
                          "exp_and_others_bkt.bin", "exp_and_others_ctrl.bin",
                          "default_opcode_table.bin", "default_control_table.bin",
                          "default_datapath_table.bin"});
    m.add_sg(idfile, nmmu::identity_npy());
    m.add_sg_text("PE0.json", jtext(engine_json("PE0.json", "PE0.bin")));
    // Pool0.json: 250x200 carries the output0 spill desc (qPoolIO0);
    // every other shape has dma = [].
    auto dma_arr = [](const nsdpa::DmaDesc* descs, int n,
                      const char* to_var) {
        Json dma = Json::array();
        for (int i = 0; i < n; ++i) {
            const auto& e = descs[i];
            Json desc = Json::object();
            desc.set("from", Json::str(e.from));
            desc.set("from_dtype", Json::str("float32"));
            desc.set("from_off", Json::number(e.from_off));
            desc.set("from_sizes", int_list({e.from_sizes[0], e.from_sizes[1]}));
            desc.set("from_steps", int_list({e.from_steps[0], e.from_steps[1]}));
            desc.set("num_tiling_dimensions", Json::number(1));
            desc.set("op", Json::str("copy"));
            desc.set("to", Json::str(to_var));
            desc.set("to_dtype", Json::str("float32"));
            desc.set("to_off", Json::number(e.to_off));
            desc.set("to_sizes", int_list({e.to_sizes[0], e.to_sizes[1]}));
            desc.set("to_steps", int_list({e.to_steps[0], e.to_steps[1]}));
            Json darr = Json::array();
            darr.arr.push_back(desc);
            Json entry = Json::object();
            entry.set("#comment", Json::str(e.comment));
            entry.set("desc", darr);
            entry.set("id", Json::number(0));
            entry.set("queue", Json::str(e.queue));
            entry.set("semaphore", Json::number(e.semaphore));
            dma.arr.push_back(entry);
        }
        return dma;
    };
    m.add_sg_text("Pool0.json",
                  jtext(engine_json("Pool0.json", "Pool0.bin",
                                    dma_arr(meta.pool_descs, meta.npool_descs,
                                            "output0"))));
    m.add_sg_text("DVE0.json", jtext(dve_json(true)));
    m.add_sg_text("Activation0.json", jtext(act_json({"exp_and_others"})));

    // SP0.json: oracle spill/reload dma descs (op "copy", to SB, f32).
    m.add_sg_text("SP0.json",
                  jtext(engine_json("SP0.json", "SP0.bin",
                                    dma_arr(meta.sp_descs, meta.nsp_descs,
                                            "SB"))));

    Json var = Json::object();
    var.set("DGETable0", dge_table({1, 2, 3, 4}, 6));
    var.set("SB", sb_var());
    var.set("identity_" + id + "_sg0000", file_var(idfile, 5));
    var.set("input0", io_var(uint64_t(h) * M * d * 4, "input", 1));
    var.set("input1", io_var(uint64_t(h) * S * d * 4, "input", 2));
    var.set("input2", io_var(uint64_t(h) * S * d * 4, "input", 3));
    var.set("output0", io_var(uint64_t(h) * M * d * 4, "output", 4));
    Json dq = Json::object();
    dq.set("qPoolDynamic", dma_queue_dynamic(range(8, 24)));
    if (meta.extra_queues) {
        dq.set("qPoolIO0", dma_queue_data("pool", range(56, 72), "in"));
        dq.set("qSPIO0", dma_queue_data("sp", range(40, 56), "in"));
    }
    dq.set("qSPSpillReload0", dma_queue_data("sp", range(24, 40)));
    DbgLists g;
    g.act_asm = {"debug_info_asm_Activation.dbg"};
    g.act = {"debug_info_backend_Activation.dbg"};
    g.dve_asm = {"debug_info_asm_DVE.dbg"};
    g.dve = {"debug_info_backend_DVE.dbg"};
    g.pe_asm = {"debug_info_asm_PE.dbg"};
    g.pe = {"debug_info_backend_PE.dbg"};
    g.pool_asm = {"debug_info_asm_Pool.dbg"};
    g.pool = {"debug_info_backend_Pool.dbg"};
    g.sp_asm = {"debug_info_asm_SP.dbg"};
    g.sp = {"debug_info_backend_SP.dbg"};
    g.dma = {"debug_info_backend_DMA.dbg"};
    m.add_sg_text("def.json", jtext(def_json(dq, g, var)));

    // tensor_map.json: io entries (NHC) + identity CRSM entry.
    auto tm_io = [](const char* layer, const std::vector<int>& shape,
                    const char* kind) {
        Json e = Json::object();
        e.set("dtype", Json::str("float32"));
        e.set("is_const", Json::boolean(false));
        e.set("kind", Json::str(kind));
        e.set("layer_name", Json::str(layer));
        e.set("sim_format", Json::str("NHC"));
        e.set("sim_shape", int_list(shape));
        e.set("tf_file", Json::str(std::string("value_") + layer + ".npy"));
        e.set("tf_format", Json::str("NHC"));
        e.set("tf_shape", int_list(shape));
        return e;
    };
    Json tm = Json::object();
    tm.set("input0", tm_io("input0", {h, M, d}, "input"));
    tm.set("input1", tm_io("input1", {h, S, d}, "input"));
    tm.set("input2", tm_io("input2", {h, S, d}, "input"));
    tm.set("output0", tm_io("output0", {h, M, d}, "output"));
    Json ei = Json::object();
    ei.set("dtype", Json::str("float32"));
    ei.set("is_const", Json::boolean(true));
    ei.set("layer_name", Json::str("sg0000_identity_" + id + "_CRSM"));
    ei.set("sim_format", Json::str("CRSM"));
    ei.set("sim_shape", int_list({128, 128, 1, 1}));
    ei.set("split_axis", Json::number(0));
    ei.set("split_indices_or_sections", int_list({64}));
    ei.set("tf_file", Json::str(idfile));
    ei.set("tf_format", Json::str("CRSM"));
    ei.set("tf_shape", int_list({128, 128, 1, 1}));
    tm.set("sg0000_identity_" + id + "_CRSM", ei);
    m.add_sg_text("tensor_map.json", jtext(tm));

    std::vector<Json> nodes = {null_node("input0"), null_node("input1"),
                               null_node("input2"),
                               tvm_node(3, {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}})};
    Json sig = Json::object();
    sig.set("input0", sig_input(0, "float32", {h, M, d}));
    sig.set("input1", sig_input(1, "float32", {h, S, d}));
    sig.set("input2", sig_input(2, "float32", {h, S, d}));
    m.add_text("neff.json",
               neff_text(nodes, {0, 1, 2}, {{3, 0, 0}},
                         {{h, M, d}, {h, S, d}, {h, S, d}, {h, M, d}},
                         {"float32", "float32", "float32", "float32"},
                         {0, 1, 2, 3}, {0, 1, 2, 3, 4}, sig));
    m.add_text("kelf-0.json", kelf_text());
    m.add_text("metrics.json", "[]");
    m.add_text("info.json", info_text(name + ".neff"));
    return finalize(std::move(m.files), name + ".neff");
}

}  // namespace ncont
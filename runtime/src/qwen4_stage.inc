// Qwen4-35B-A3B (qwen4_moe) on QwenStage: loader (host spec / TP slices / expert packing from runtime/qwen4) and the
// hyper-connection forward pass. Included from qwen_model.cpp (member definitions of QwenStage). Math: docs/QWEN4_MODEL_MATH.md.
//
// Stage 2 scope: dense attention in the QSA layers (exact for positions <= 2050, see docs), PLE n-gram injection and MTP are
// separate stages; the partial-sum exchange between the two TP ranks is a plain host-staged copy (correctness first).

namespace {
inline int q4_moe_path() {  // QWEN4_MOE_PATH: 0 auto, 1 small kernels, 2 big kernels (bisecting batch dependence)
    static const int p = std::getenv("QWEN4_MOE_PATH") ? std::atoi(std::getenv("QWEN4_MOE_PATH")) : 0;
    return p;
}
inline int q4_moe_path_pf() {  // prefill passes: QWEN4_MOE_PATH if set, else 3 (NVFP4: big kernels whatever the pass size -> packing-invariant)
    static const int p = std::getenv("QWEN4_MOE_PATH") ? std::atoi(std::getenv("QWEN4_MOE_PATH")) : 3;
    return p;
}
inline float bf16_to_f(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
}  // namespace

void QwenStage::load_q4(const std::filesystem::path &dir) {
    gcfg = QwenRuntimeConfig::read(dir);
    gcfg.max_context = cfg.max_context;
    const QwenRuntimeConfig &G = gcfg;
    const int r = tp_rank, tp = tp_size;
    const int H = cfg.hidden;
    q_delta_gate_sigmoid(G.gate_sigmoid);
    q4::Config qc = q4::Config::load(dir.string());
    q4::Checkpoint ck = q4::Checkpoint::open(dir.string());
    if (!ck.missing.empty()) throw std::runtime_error("qwen4: checkpoint shards missing, e.g. " + ck.missing[0]);
    const std::vector<q4::Expected> exp = q4::expected_tensors(qc);
    std::map<std::string, const q4::Expected *> ex;
    for (const auto &e : exp) ex[e.name] = &e;
    auto get_bytes = [&](const std::string &name) {
        auto it = ex.find(name);
        if (it == ex.end()) throw std::runtime_error("qwen4: unexpected tensor name " + name);
        return q4::extract(ck, *it->second, qc, r, tp);
    };
    auto get16 = [&](const std::string &name) {
        std::vector<uint8_t> b = get_bytes(name);
        std::vector<uint16_t> v(b.size() / 2);
        std::memcpy(v.data(), b.data(), b.size());
        return v;
    };
    auto up16 = [&](DeviceBuffer<uint16_t> &d, const std::string &name) { d.upload(get16(name)); };
    auto quant_fp8 = [&](uint8_t *w8, float *ws, const std::vector<uint16_t> &w, int m, int n) {
        DeviceBuffer<uint16_t> tmp;
        tmp.upload(w);
        q_quant_weight_bf16(tmp.data(), m, n, w8, ws, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
    };
    // QWEN4_FP8_LIN=cls,cls|all: non-expert linears of these classes are quantised to fp8 (128x128 block scales) at load from the bf16 weights
    // (dn_qkvz dn_out qsa_qkv qsa_o idx ple_key ple_val lm); decode uses q4_gemm_fp8, prefill the existing W8A8 path
    const std::string fp8_cls = std::getenv("QWEN4_FP8_LIN") ? std::string(",") + std::getenv("QWEN4_FP8_LIN") + "," : std::string();
    auto fp8_on = [&](const char *cls) { return !fp8_cls.empty() && (fp8_cls.find(",all,") != std::string::npos || fp8_cls.find(std::string(",") + cls + ",") != std::string::npos); };
    auto bf16_linear = [&](Linear &L, std::initializer_list<std::string> names, int n, const char *cls = "") {  // rows concatenated
        std::vector<uint16_t> all;
        for (const auto &nm : names) {
            auto v = get16(nm);
            all.insert(all.end(), v.begin(), v.end());
        }
        L = Linear{};
        L.bf16 = true;
        L.n = n;
        L.m = int(all.size() / size_t(n));
        if (fp8_on(cls) && L.m % 128 == 0 && n % 128 == 0) {
            L.fp8 = true;
            L.w8.resize(size_t(L.m) * size_t(n));
            L.ws.resize(size_t(L.m / 128) * size_t(n / 128));
            quant_fp8(L.w8.data(), L.ws.data(), all, L.m, n);
        } else
            L.w.upload(all);
    };
    const bool hc_fp8 = std::getenv("QWEN4_HC_FP8") != nullptr;  // fp8 copies of the hyper-connection down / up weights (decode T <= 64)
    auto hc_quant = [&](const DeviceBuffer<uint16_t> &w, DeviceBuffer<uint8_t> &w8, DeviceBuffer<float> &ws, int m, int n) {
        w8.resize(size_t(m) * size_t(n));
        ws.resize(size_t(m / 128) * size_t(n / 128));
        q_quant_weight_bf16(w.data(), m, n, w8.data(), ws.data(), stream);
        HIP_CHECK(hipStreamSynchronize(stream));
    };
    const int Il = cfg.inter;  // local expert intermediate (512 / tp)
    const int V = cfg.value_dim();
    layers.resize(size_t(cfg.layers));
    auto load_block = [&](LayerW &w, const std::string &p, int L, bool is_mtp, bool full) {
        w.full = full;
        w.moe = false;  // the legacy MoE path is not used; q4_moe_forward runs the layer
        up16(w.hca_g, p + "attn_hyper_connection.hc_norm.weight");
        up16(w.hca_d, p + "attn_hyper_connection.input_mix_weight_down.weight");
        up16(w.hca_u, p + "attn_hyper_connection.input_mix_weight_up.weight");
        up16(w.hca_i, p + "attn_hyper_connection.block_inject_weight.weight");
        up16(w.hcm_g, p + "mlp_hyper_connection.hc_norm.weight");
        up16(w.hcm_d, p + "mlp_hyper_connection.input_mix_weight_down.weight");
        up16(w.hcm_u, p + "mlp_hyper_connection.input_mix_weight_up.weight");
        up16(w.hcm_i, p + "mlp_hyper_connection.block_inject_weight.weight");
        if (hc_fp8) {
            hc_quant(w.hca_d, w.hca_d8, w.hca_ds, 256, 4 * H);
            hc_quant(w.hca_u, w.hca_u8, w.hca_us, 4 * H, 256);
            hc_quant(w.hcm_d, w.hcm_d8, w.hcm_ds, 256, 4 * H);
            hc_quant(w.hcm_u, w.hcm_u8, w.hcm_us, 4 * H, 256);
        }
        if (w.full) {
            bf16_linear(w.f_qkv, {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, H, "qsa_qkv");
            bf16_linear(w.lo, {p + "self_attn.o_proj.weight"}, cfg.nq * cfg.hd, "qsa_o");
            up16(w.q_norm, p + "self_attn.q_norm.weight");
            up16(w.k_norm, p + "self_attn.k_norm.weight");
            bf16_linear(w.idx_lin, {p + "self_attn.indexer.index_qk_proj.weight"}, H, "idx");
            up16(w.idx_qln, p + "self_attn.indexer.q_layernorm.weight");
            up16(w.idx_kln, p + "self_attn.indexer.k_layernorm.weight");
        } else {
            bf16_linear(w.f_qkvz, {p + "linear_attn.in_proj_qkv.weight", p + "linear_attn.in_proj_z.weight"}, H, "dn_qkvz");
            bf16_linear(w.l_out, {p + "linear_attn.out_proj.weight"}, V, "dn_out");
            {
                std::vector<uint16_t> ba = get16(p + "linear_attn.in_proj_b.weight");
                auto a = get16(p + "linear_attn.in_proj_a.weight");
                ba.insert(ba.end(), a.begin(), a.end());
                w.w_ba.upload(ba);
            }
            up16(w.conv_w, p + "linear_attn.conv1d.weight");
            up16(w.dn_norm, p + "linear_attn.norm.weight");
            std::vector<float> aux;
            for (const char *nm : {"A_log", "dt_bias"})
                for (uint16_t b : get16(p + "linear_attn." + nm)) aux.push_back(bf16_to_f(b));
            w.a_dt.upload(aux);
        }
        {  // router rows 0..E-1, shared_expert_gate row E, zero pad to a multiple of 16
            auto rt = get16(p + "mlp.gate.weight");
            auto sg = get16(p + "mlp.shared_expert_gate.weight");
            const int rr = 272;
            rt.insert(rt.end(), sg.begin(), sg.end());
            rt.resize(size_t(rr) * H, 0);
            w.q4_router.upload(rt);
        }
        if (q4::expert_format(ck, L, is_mtp) == q4::ExpertFormat::NVFP4) {  // routed experts in NVFP4 (q4n layouts; the shared expert stays FP8)
            q4::ExpertPackNvfp4 pk = q4::pack_experts_nvfp4(ck, qc, L, is_mtp, r, tp, 8);
            if (pk.w13_stride != size_t(2 * Il) * (H / 2) || pk.w2_stride != size_t(H) * (Il / 2))
                throw std::runtime_error("qwen4: NVFP4 expert pack strides do not match the kernel layout");
            w.q4_ex.upload(pk.blob);
            uint8_t *b = w.q4_ex.data();
            Q4Experts q{b + pk.w13_off, b + pk.w2_off, reinterpret_cast<const float *>(b + pk.g13_off), reinterpret_cast<const float *>(b + pk.g2_off),
                        qc.experts, Il};
            q.fmt = Q4_FMT_NVFP4;
            q.cgu = b + pk.c13_off;
            q.cd = b + pk.c2_off;
            w.q4_moe.routed = q;
            static bool said = false;
            if (!said && tp_rank == 0) said = true, std::fprintf(stderr, "qwen4: routed experts are NVFP4 (first: layer %d%s)\n", L, is_mtp ? " mtp" : "");
        } else {  // routed experts (FP8, one blob per layer and rank)
            q4::ExpertPack pk = q4::pack_experts(ck, qc, L, is_mtp, r, tp, 8);
            if (pk.w13_stride != size_t(2 * Il) * H || pk.w2_stride != size_t(H) * Il)
                throw std::runtime_error("qwen4: expert pack strides do not match the kernel layout");
            if (std::getenv("QWEN4_WHASH")) {  // debug: per layer / rank checksum of the packed expert blob (compare across processes: loader nondeterminism)
                uint64_t hsh = 1469598103934665603ull;
                const uint8_t *bp = pk.blob.data();
                for (size_t i = 0; i < pk.blob.size(); ++i) hsh = (hsh ^ bp[i]) * 1099511628211ull;
                std::fprintf(stderr, "WHASH rank %d layer %d blob %016llx size %zu\n", tp_rank, L, (unsigned long long)hsh, pk.blob.size());
            }
            w.q4_ex.upload(pk.blob);
            uint8_t *b = w.q4_ex.data();
            w.q4_moe.routed = Q4Experts{b + pk.w13_off, b + pk.w2_off, reinterpret_cast<const float *>(b + pk.s13_off),
                                        reinterpret_cast<const float *>(b + pk.s2_off), qc.experts, Il};
        }
        {  // shared expert: bf16 -> fp8 128x128 at load (same layouts as the routed experts, E = 1)
            auto g = get16(p + "mlp.shared_expert.gate_proj.weight");
            auto u = get16(p + "mlp.shared_expert.up_proj.weight");
            g.insert(g.end(), u.begin(), u.end());  // [2Il][H]
            auto d = get16(p + "mlp.shared_expert.down_proj.weight");  // [H][Il]
            const size_t nw1 = size_t(2 * Il) * H, nw2 = size_t(H) * Il;
            const size_t ns1 = size_t(2 * Il / 128) * (H / 128), ns2 = size_t(H / 128) * (Il / 128);
            w.q4_sh_w.resize(nw1 + nw2);
            w.q4_sh_s.resize(ns1 + ns2);
            quant_fp8(w.q4_sh_w.data(), w.q4_sh_s.data(), g, 2 * Il, H);
            quant_fp8(w.q4_sh_w.data() + nw1, w.q4_sh_s.data() + ns1, d, H, Il);
            w.q4_moe.shared = Q4Experts{w.q4_sh_w.data(), w.q4_sh_w.data() + nw1, w.q4_sh_s.data(), w.q4_sh_s.data() + ns1, 1, Il};
        }
        w.q4_moe.router = w.q4_router.data();
        w.q4_moe.router_rows = 272;
    };
    for (int L = l_begin; L < l_end; ++L)
        load_block(layers[size_t(L)], "model.language_model.layers." + std::to_string(L) + ".", L, false, cfg.is_full(L));
    // global tensors
    embed.upload(get16("model.language_model.embed_tokens.weight"));
    lm_head_w.upload(get16("lm_head.weight"));  // vocab shard
    if (fp8_on("lm") && cfg.vocab % 128 == 0) {  // decode lm_head in fp8 (the bf16 copy stays for the other users)
        lm8.bf16 = lm8.fp8 = true;
        lm8.m = cfg.vocab;
        lm8.n = H;
        lm8.w8.resize(size_t(cfg.vocab) * size_t(H));
        lm8.ws.resize(size_t(cfg.vocab / 128) * size_t(H / 128));
        q_quant_weight_bf16(lm_head_w.data(), cfg.vocab, H, lm8.w8.data(), lm8.ws.data(), stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        const int dn = std::getenv("QWEN4_DRAFT_VOCAB") ? std::atoi(std::getenv("QWEN4_DRAFT_VOCAB")) : 0;
        if (dn > 0 && tp == 2 && dn % 128 == 0 && 2 * dn <= cfg.vocab && voff == r * cfg.vocab) {
            dlm_n = dn;
            if (r == 0) {
                dlm_p = lm8.w8.data(), dlm_s = lm8.ws.data(), dlm_voff = 0;
            } else {  // rows [dn, 2 dn) of rank 0's shard, quantised exactly like rank 0's lm8 (same 128-row blocks)
                std::vector<uint8_t> b = q4::extract(ck, *ex.at("lm_head.weight"), qc, 0, tp);
                std::vector<uint16_t> rows(size_t(dn) * H);
                std::memcpy(rows.data(), b.data() + size_t(dn) * H * 2, rows.size() * 2);
                dlm_w8.resize(size_t(dn) * H);
                dlm_ws.resize(size_t(dn / 128) * (H / 128));
                quant_fp8(dlm_w8.data(), dlm_ws.data(), rows, dn, H);
                dlm_p = dlm_w8.data(), dlm_s = dlm_ws.data(), dlm_voff = dn;
            }
        }
    }
    up16(q4_fg, "model.language_model.hyper_connection_mixer.hc_norm.weight");
    up16(q4_fd, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    up16(q4_fu, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
    q4_hc_final = Q4Hc{q4_fg.data(), q4_fd.data(), q4_fu.data(), nullptr};
    if (hc_fp8) {
        hc_quant(q4_fd, q4_fd8, q4_fds, 256, 4 * H);
        hc_quant(q4_fu, q4_fu8, q4_fus, 4 * H, 256);
        q4_hc_final.down8 = q4_fd8.data();
        q4_hc_final.down_s = q4_fds.data();
        q4_hc_final.up8 = q4_fu8.data();
        q4_hc_final.up_s = q4_fus.data();
    }
    has_mtp = want_mtp && ex.count("mtp.fc_embedding.weight");
    if (has_mtp) {
        load_block(mtpw, "mtp.layers.0.", 0, true, true);
        bf16_linear(mtp_fce, {"mtp.fc_embedding.weight"}, H);
        bf16_linear(mtp_fch, {"mtp.fc_hidden.weight"}, H);
        up16(mtp_ne, "mtp.pre_fc_norm_embedding.weight");
        up16(mtp_nh, "mtp.pre_fc_norm_hidden.weight");
        up16(mtp_fg, "mtp.hyper_connection_mixer.hc_norm.weight");
        up16(mtp_fd, "mtp.hyper_connection_mixer.input_mix_weight_down.weight");
        up16(mtp_fu, "mtp.hyper_connection_mixer.input_mix_weight_up.weight");
        mtp_hc_final = Q4Hc{mtp_fg.data(), mtp_fd.data(), mtp_fu.data(), nullptr};
    }
    ple_on = cfg.ple_layer >= 0 && !std::getenv("QWEN4_NO_PLE");
    if (ple_on) {
        const std::string pp = "model.language_model.layers." + std::to_string(cfg.ple_layer) + ".ple.";
        bf16_linear(ple_key, {pp + "key_proj.weight"}, H, "ple_key");
        bf16_linear(ple_val, {pp + "value_proj.weight"}, H, "ple_val");
        up16(ple_nk, pp + "norm_key.weight");
        up16(ple_nq, pp + "norm_query.weight");
        up16(ple_nc, pp + "norm_conv.weight");
        up16(ple_cw, pp + "conv1d.weight");
        static std::mutex tmu;
        static std::shared_ptr<q4::NgramTable> table;
        std::lock_guard<std::mutex> lk(tmu);  // both ranks share one 20 GB host table
        if (!table) {
            q4::NgramTable::Options o;
            table = q4::NgramTable::open(ck, qc, cfg.ple_layer, o);
        }
        ple_host = std::make_unique<q4::NgramHost>(q4::NgramHash::from_checkpoint(ck, qc, cfg.ple_layer), table);
        if (ple_host->token_bytes() != size_t(H)) throw std::runtime_error("qwen4: n-gram row bytes != hidden");
    }
    if (std::getenv("QWEN_MEMDBG")) {
        size_t fr = 0, tot = 0;
        (void)hipMemGetInfo(&fr, &tot);
        std::fprintf(stderr, "mem after weights (device %d, rank %d): used %.2f GB\n", device, tp_rank, double(tot - fr) / 1e9);
    }
    // scratch
    const int R = chunk, A = cfg.nq * cfg.hd;
    const int Wz = std::max(cfg.nq * 2 * cfg.hd + 2 * cfg.nkv * cfg.hd, cfg.conv_dim() + V + 2 * cfg.lin_nv);
    state.resize(size_t(R) * H);
    q4_r.resize(size_t(R) * 4 * H);
    q4_mixed.resize(size_t(R) * H);
    eX.resize(size_t(std::max(R, 64)) * H);  // cand_rows scratch
    q4_own.resize(size_t(R) * H);
    q4_peer.resize(size_t(R) * H);
    q4_xn.resize(size_t(R) * 4 * H);
    q4_inj.resize(size_t(R) * 4);
    q4_hc_ws.resize(q4_hc_workspace_bytes(R));
    q4_moe_ws.resize(q4_moe_workspace_bytes(R, qc.experts, Il, true));
    q.resize(size_t(R) * cfg.nq * 2 * cfg.hd);
    {  // sparse attention scratch
        q4_qkb.resize(size_t(R) * 640);
        q4_zidx.resize(size_t(R) * 640);
        q4_qidx.resize(size_t(R) * 4 * 128);
        q4_sel.resize(size_t(R) * 512);
        q4_rslot.resize(size_t(R));
        q4_rpos.resize(size_t(R));
        q4_sel_scr_bytes = std::min<size_t>(q4s_select_scratch_bytes(R, cfg.max_context), size_t(256) << 20);
        q4_attn_scr_bytes = q4s_attn_scratch_bytes(R, cfg.nq);
        q4_sel_scr.resize(q4_sel_scr_bytes / 4 + 1);
        q4_attn_scr.resize(q4_attn_scr_bytes / 4 + 1);
    }
    {   // scratch of the W8A8 paths (run_linear) for fp8-quantised non-expert linears (QWEN4_FP8_LIN)
        size_t nmax = 0, pmax = 0;
        auto visit = [&](const Linear *g) {
            if (!g->fp8) return;
            nmax = std::max<size_t>(nmax, size_t(g->n));
            pmax = std::max(pmax, q_w8a8_small_scratch(g->m, g->n, 64));
        };
        for (auto &lw : layers)
            for (const Linear *g : {&lw.f_qkv, &lw.lo, &lw.idx_lin, &lw.f_qkvz, &lw.l_out}) visit(g);
        for (const Linear *g : {&mtpw.f_qkv, &mtpw.lo, &mtpw.idx_lin, &mtpw.f_qkvz, &mtpw.l_out, &ple_key, &ple_val, &lm8}) visit(g);
        if (nmax) {
            xq8.resize(size_t(std::max(R, 64)) * nmax);
            xqs.resize(size_t(std::max(R, 64)) * (nmax / 128));
            gpart.resize(std::max<size_t>(pmax, 1));
        }
    }
    q4_x8.resize(size_t(std::max(R, 64)) * H);
    q4_xs.resize(size_t(std::max(R, 64)) * 16);
    k.resize(size_t(R) * cfg.nkv * cfg.hd);
    v.resize(size_t(R) * cfg.nkv * cfg.hd);
    gate.resize(size_t(R) * A);
    attn_out.resize(size_t(R) * A);
    o_in.resize(size_t(R) * V);
    z.resize(size_t(R) * Wz);
    z2.resize(size_t(R) * Wz);
    tokens_d.resize(size_t(R));
    attn_part.resize(size_t(std::max(R, 1024 / std::max(1, cfg.nkv) + 1)) * cfg.nq * 8 * size_t(cfg.hd + 2));
    ones_f.resize(size_t(std::max({H, cfg.nq * 2 * cfg.hd, Wz, cfg.conv_dim(), V})));
    {
        std::vector<float> ones(ones_f.size(), 1.0f);
        ones_f.upload(ones);
    }
    if (has_mtp) {
        q4_mr.resize(size_t(R) * 4 * H);
        q4_hg.resize(size_t(std::max(R, 64)) * 4 * H);
        mtp_ee.resize(size_t(R) * H);
        mtp_hh.resize(size_t(R) * 4 * H);
        mtok_d.resize(size_t(R));
    }
    if (tp_size > 1) {  // device-flag exchange of the bf16 partials (q_ar_push_b16 / q_ar_pull_copy), host slots from alloc_ar_host()
        ar_slot_bytes = long(std::max(R, 64)) * H * 4;
        ar_ctr.resize(4);
        HIP_CHECK(hipMemset(ar_ctr.data(), 0, ar_ctr.bytes()));
    }
    if (ple_on) {
        ple_fp8.resize(size_t(R) * H);
        ple_emb.resize(size_t(R) * H);
        ple_keyf.resize(size_t(R) * 4 * H);
        ple_valf.resize(size_t(R) * H);
        ple_gv.resize(size_t(R) * 4 * H);
        ple_hist.resize(size_t(9 + R) * 4 * H);
        ple_hnext.resize(size_t(9) * 4 * H);
        HIP_CHECK(hipMemset(ple_hist.data(), 0, ple_hist.bytes()));
        ple_gvn.resize(size_t(std::max(R, 64)) * 4 * H);
        HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&ple_pin), size_t(std::max(R, 64)) * H));
        HIP_CHECK(hipEventCreateWithFlags(&ple_ev, hipEventDisableTiming));
        HIP_CHECK(hipEventRecord(ple_ev, stream));
    }
    logits_all.resize(size_t(std::min(R, 16)) * cfg.vocab);
    logits_d.resize(size_t(std::min(R, 16)) * cfg.vocab);
    logits_h.resize(size_t(cfg.vocab));
}


// per-slot PLE state: hash context (host) + 9-row conv history (device); called from alloc_pools
void QwenStage::q4_alloc_slots(int slots) {
    if (std::getenv("QWEN4_ARTRACE")) {  // debug: exchange timing stamps, dumped for every device at exit
        q4_artrace_enable(true);
        static std::vector<int> devs;
        static bool reg = false;
        int dev = 0;
        HIP_CHECK(hipGetDevice(&dev));
        devs.push_back(dev);
        if (!reg) {
            reg = true;
            std::atexit([] {
                for (int d : devs) {
                    if (hipSetDevice(d) != hipSuccess) continue;
                    q4_artrace_dump(d);
                }
            });
        }
    }
    if (std::getenv("QWEN4_MM")) {  // multimodal: per-slot M-RoPE table / delta + embedding overrides
        const long rmax = cfg.max_context;
        rope_tab.resize(size_t(slots) * size_t(rmax) * 3);
        rope_len.resize(size_t(slots));
        rope_delta.resize(size_t(slots));
        HIP_CHECK(hipMemset(rope_len.data(), 0, rope_len.bytes()));
        HIP_CHECK(hipMemset(rope_delta.data(), 0, rope_delta.bytes()));
        rmap = QRopeMap{rope_tab.data(), rope_len.data(), rope_delta.data(), int(rmax)};
        mm_slots.assign(size_t(slots), MmSlot{});
    }
    if (!ple_on) return;
    ple_hslots.resize(size_t(slots) * 9 * 4 * cfg.hidden);
    HIP_CHECK(hipMemset(ple_hslots.data(), 0, ple_hslots.bytes()));
    ple_sts.assign(size_t(slots), q4::PleSeqState(ple_host->hash()));
    ple_pend.resize(size_t(slots) * 4 * 4 * cfg.hidden);
    ple_pend_tok.assign(size_t(slots), {});
}
// multimodal slot state: rope table (3 positions per prompt token) + delta for the tokens after the prompt, and the image
// embeddings (bf16 rows, overwrite the token embeddings at the spans' positions during prefill). Called with a fresh slot.
void QwenStage::mm_set(int slot, std::shared_ptr<const std::vector<uint16_t>> emb, const std::vector<std::array<int, 3>> &spans,
                       const int *pos3, int n, int delta) {
    if (!rmap.tab) throw std::runtime_error("multimodal input needs QWEN4_MM=1 (worker --mm)");
    if (n > rmap.rmax) throw std::runtime_error("multimodal prompt longer than max_context");
    HIP_CHECK(hipMemcpyAsync(rope_tab.data() + size_t(slot) * size_t(rmap.rmax) * 3, pos3, size_t(n) * 12, hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(rope_len.data() + slot, &n, 4, hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(rope_delta.data() + slot, &delta, 4, hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipStreamSynchronize(stream));  // host arguments are stack / caller memory
    mm_slots[size_t(slot)] = MmSlot{std::move(emb), spans};
}
void QwenStage::mm_reset(int slot) {
    if (!rmap.tab || slot < 0 || size_t(slot) >= mm_slots.size()) return;
    static const int zero = 0;
    HIP_CHECK(hipMemcpyAsync(rope_len.data() + slot, &zero, 4, hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(rope_delta.data() + slot, &zero, 4, hipMemcpyHostToDevice, stream));
    mm_slots[size_t(slot)] = MmSlot{};
}
void QwenStage::q4_ple_reset(int slot) {
    if (!ple_on || slot < 0 || size_t(slot) >= ple_sts.size()) return;
    ple_sts[size_t(slot)].reset(ple_host->hash());
    HIP_CHECK(hipMemsetAsync(ple_hslots.data() + size_t(slot) * 9 * 4 * cfg.hidden, 0, size_t(9) * 4 * cfg.hidden * 2, stream));
}

// Sum of the two ranks' bf16 partials: own -> host slot, peer's slot -> peer (device-flag protocol, graph capturable)
void QwenStage::q4_ar(const uint16_t *own, uint16_t *peer, int rows) {
    static const bool no_ar = std::getenv("QWEN4_ABL_NOAR") != nullptr;  // timing ablation only (wrong output)
    if (no_ar) { ++ar_hseq; return; }
    const long n = long(rows) * cfg.hidden;
    q_ar_push_b16(own, n, ar_host, ar_slot_bytes, ar_flags, ar_ctr.data(), ar_ctr.data() + 1, AR_SLOTS, stream);
    q_ar_pull_copy(peer, tp_peer->ar_host, ar_slot_bytes, n, tp_peer->ar_flags, ar_ctr.data(), ar_ctr.data() + 2, AR_SLOTS, stream);
    ++ar_hseq;
}

// PLE injection into the hc residual (start of layer cfg.ple_layer) for a prefill pass of packed segments: host n-gram gather (per
// slot hash state), key / value projections of all rows, then per segment: gate + normed rows with the slot's 9-row history, conv add.
void QwenStage::q4_ple_apply(const int *tokens_h, int rows, const std::vector<Seg> &sv) {
    const int H = cfg.hidden, W = 4 * H;
    HIP_CHECK(hipEventSynchronize(ple_ev));  // the previous pass' H2D has consumed the pinned rows
    for (const Seg &sg : sv) ple_host->stage(ple_sts[size_t(sg.slot)], tokens_h + sg.row0, size_t(sg.n), ple_pin + size_t(sg.row0) * H, true, 4);
    HIP_CHECK(hipMemcpyAsync(ple_fp8.data(), ple_pin, size_t(rows) * H, hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipEventRecord(ple_ev, stream));
    q4_ple_dequant(ple_fp8.data(), ple_host->table().scale(), long(rows) * H, ple_emb.data(), stream);
    run_linear(ple_key, ple_emb.data(), H, rows, ple_keyf.data());
    run_linear(ple_val, ple_emb.data(), H, rows, ple_valf.data());
    for (const Seg &sg : sv) {
        uint16_t *hs = ple_hslots.data() + size_t(sg.slot) * 9 * W;
        HIP_CHECK(hipMemcpyAsync(ple_hist.data(), hs, size_t(9) * W * 2, hipMemcpyDeviceToDevice, stream));
        uint16_t *r = q4_r.data() + size_t(sg.row0) * W;
        q4_ple_gate(ple_keyf.data() + size_t(sg.row0) * W, ple_valf.data() + size_t(sg.row0) * H, r, ple_nk.data(), ple_nq.data(), ple_nc.data(),
                    sg.n, ple_gv.data() + size_t(sg.row0) * W, ple_hist.data(), 9, stream);
        q4_ple_conv_add(ple_cw.data(), ple_gv.data() + size_t(sg.row0) * W, ple_hist.data(), sg.n, r, stream);
        q4_ple_hist_next(ple_hist.data(), sg.n, ple_hnext.data(), stream);
        HIP_CHECK(hipMemcpyAsync(hs, ple_hnext.data(), size_t(9) * W * 2, hipMemcpyDeviceToDevice, stream));
    }
    q4_hc_norm(q4_r.data(), layers[size_t(cfg.ple_layer)].hca_g.data(), rows, q4_xn.data(), stream);
}

// QWEN4_NANCHK=1: after every stage of a prefill layer sync and scan the stage output for NaN / Inf (prints the first bad stage)
static bool q4_nanchk_on() {
    static const bool on = std::getenv("QWEN4_NANCHK") != nullptr;
    return on;
}
static void q4_chk(hipStream_t stream, int rank, int L, const char *what, const void *p, size_t n, bool f32) {
    if (!q4_nanchk_on()) return;
    HIP_CHECK(hipStreamSynchronize(stream));
    size_t bad = 0, first = size_t(-1);
    if (f32) {
        std::vector<float> h(n);
        HIP_CHECK(hipMemcpy(h.data(), p, n * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i)
            if (!std::isfinite(h[i])) { if (!bad) first = i; ++bad; }
    } else {
        std::vector<uint16_t> h(n);
        HIP_CHECK(hipMemcpy(h.data(), p, n * 2, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i)
            if ((h[i] & 0x7f80) == 0x7f80) { if (!bad) first = i; ++bad; }
    }
    if (bad) std::fprintf(stderr, "NANCHK rank %d layer %d %s: %zu non-finite of %zu (first at %zu)\n", rank, L, what, bad, n, first);
}

void QwenStage::forward_chunk_q4(const int *tokens_h, int rows, int slot, int pos0) {
    const QwenRuntimeConfig &c = cfg;
    const int H = c.hidden, A = c.nq * c.hd, V = c.value_dim();
    const std::vector<Seg> sv = segs.empty() ? std::vector<Seg>{{slot, pos0, 0, rows}} : segs;
    if (rows > chunk) throw std::runtime_error("qwen4: rows > chunk");
    HIP_CHECK(hipMemcpyAsync(tokens_d.data(), tokens_h, size_t(rows) * 4, hipMemcpyHostToDevice, stream));
    q_embed_gather(embed.data(), tokens_d.data(), state.data(), rows, H, stream);
    if (!mm_slots.empty())  // image rows: the vision embeddings replace the placeholder token embeddings
        for (const Seg &sg : sv) {
            const MmSlot &ms = mm_slots[size_t(sg.slot)];
            if (!ms.emb) continue;
            for (const auto &sp : ms.spans) {  // {abs start, n, row offset in the embedding table}
                const int a = std::max(sp[0], sg.pos0), b = std::min(sp[0] + sp[1], sg.pos0 + sg.n);
                if (a >= b) continue;
                HIP_CHECK(hipMemcpyAsync(state.data() + size_t(sg.row0 + (a - sg.pos0)) * H, ms.emb->data() + size_t(sp[2] + (a - sp[0])) * H,
                                         size_t(b - a) * H * 2, hipMemcpyHostToDevice, stream));
            }
        }
    q4_hc_expand(state.data(), layers[size_t(l_begin)].hca_g.data(), rows, q4_r.data(), q4_xn.data(), stream);
    q4_chk(stream, tp_rank, -1, "expand r", q4_r.data(), size_t(rows) * 4 * H, false);
    const char *dump = std::getenv("QWEN_DUMP_LAYERS");
    auto exch_write = [&](const float *inj, const uint16_t *gain_next) {
        if (tp_size > 1) q4_ar(q4_own.data(), q4_peer.data(), rows);
        q4_hc_write(q4_r.data(), q4_own.data(), tp_size > 1 ? q4_peer.data() : nullptr, tp_rank, inj, gain_next, rows, q4_xn.data(), stream);
    };
    if (const int sp = q4_split_parts(rows)) forward_layers_q4_split(tokens_h, rows, sv, sp);
    else
    for (int L = l_begin; L < l_end; ++L) {
        LayerW &w = layers[size_t(L)];
        if (ple_on && L == c.ple_layer) q4_ple_apply(tokens_h, rows, sv);
        // ---- token mixer
        Q4Hc hca{w.hca_g.data(), w.hca_d.data(), w.hca_u.data(), w.hca_i.data()};
        q4_hc_read(hca, q4_xn.data(), rows, q4_hc_ws.data(), q4_mixed.data(), q4_inj.data(), stream);
        q4_chk(stream, tp_rank, L, "attn-hc mixed", q4_mixed.data(), size_t(rows) * H, false);
        q4_chk(stream, tp_rank, L, "attn-hc inj", q4_inj.data(), size_t(rows) * 4, true);
        if (w.full) {
            const int Wq = c.nq * 2 * c.hd, Wk = c.nkv * c.hd, Wf = Wq + 2 * Wk;
            run_linear(w.f_qkv, q4_mixed.data(), H, rows, z.data());
            q_sv_cast(z.data(), ones_f.data(), q.data(), rows, Wq, Wf, stream);
            q_sv_cast(z.data() + Wq, ones_f.data(), k.data(), rows, Wk, Wf, stream);
            q_sv_cast(z.data() + Wq + Wk, ones_f.data(), v.data(), rows, Wk, Wf, stream);
            // indexer projection of all rows, then per segment: indexer append (compressed keys), KV append (norm + rope), select, attend
            run_linear(w.idx_lin, q4_mixed.data(), H, rows, q4_zidx.data());
            q_f32_to_bf16(q4_zidx.data(), q4_qkb.data(), long(rows) * 640, stream);
            for (const Seg &sg : sv) {
                int *rs = q4_rslot.data() + sg.row0, *rp = q4_rpos.data() + sg.row0;
                q4s_fill_rows(rs, rp, sg.n, sg.slot, sg.pos0, stream);
                q4s_index_append(q4_qkb.data() + size_t(sg.row0) * 640, 640, rs, rp, sg.n, w.idx_qln.data(), w.idx_kln.data(), c.eps, c.theta,
                                 ptab_d.data(), maxpages, w.kidx.data(), w.idx_ring.data(), q4_qidx.data() + size_t(sg.row0) * 512, stream, rmap);
                const int *spt = ptab_d.data() + size_t(sg.slot) * maxpages;
                q_qk_norm_rope(q.data() + size_t(sg.row0) * Wq, k.data() + size_t(sg.row0) * Wk, v.data() + size_t(sg.row0) * Wk,
                               gate.data() + size_t(sg.row0) * A, kvc(w), sg.n, sg.pos0, c.nq, c.nkv, c.hd, c.rot_dim, c.theta,
                               w.q_norm.data(), w.k_norm.data(), c.eps, stream, spt, sg.slot, rmap);
                q4s_select(q4_qidx.data() + size_t(sg.row0) * 512, rs, rp, sg.n, 16, ptab_d.data(), maxpages, w.kidx.data(), c.max_context,
                           q4_sel_scr.data(), q4_sel_scr_bytes, q4_sel.data() + size_t(sg.row0) * 512, stream);
                Q4sQView qv;
                qv.q = q.data() + size_t(sg.row0) * Wq;
                qv.q_row = Wq;
                qv.q_head = 2 * c.hd;
                qv.gate = gate.data() + size_t(sg.row0) * A;
                qv.g_row = A;
                qv.g_head = c.hd;
                q4s_attn(qv, kvc(w), rs, rp, sg.n, q4_sel.data() + size_t(sg.row0) * 512, ptab_d.data(), maxpages, c.nq, c.nkv, 1.0f / 16.0f,
                         q4_attn_scr.data(), q4_attn_scr_bytes, attn_out.data() + size_t(sg.row0) * A, stream);
            }
            run_linear(w.lo, attn_out.data(), A, rows, z.data());
        } else {
            const int Wq = c.conv_dim(), nv = c.lin_nv, Wz = Wq + V + 2 * nv;
            run_linear(w.f_qkvz, q4_mixed.data(), H, rows, z.data(), Wz);
            q_bf16_gemv_any(w.w_ba.data(), 2 * nv, H, q4_mixed.data(), H, rows, z.data() + Wq + V, Wz, stream);
            for (const Seg &sg : sv)
                q_delta_chunk2(z.data() + size_t(sg.row0) * Wz, w.conv_w.data(), w.dn_norm.data(), w.a_dt.data(),
                               w.ring.data() + size_t(sent(sg.slot)) * c.conv_dim() * c.conv_k,
                               w.dstate.data() + size_t(sent(sg.slot)) * c.lin_nv * c.lin_kd * c.lin_vd, o_in.data() + size_t(sg.row0) * V,
                               z2.data(), sg.n, sg.pos0, Wq, V, c.lin_nk, nv, c.conv_k, c.eps, stream);
            run_linear(w.l_out, o_in.data(), V, rows, z.data());
        }
        q4_chk(stream, tp_rank, L, w.full ? "qsa out-proj" : "delta out-proj", z.data(), size_t(rows) * H, true);
        q_f32_to_bf16(z.data(), q4_own.data(), long(rows) * H, stream);
        exch_write(q4_inj.data(), w.hcm_g.data());
        q4_chk(stream, tp_rank, L, "peer after attn exchange", q4_peer.data(), size_t(rows) * H, false);
        q4_chk(stream, tp_rank, L, "r after attn write", q4_r.data(), size_t(rows) * 4 * H, false);
        // ---- MoE (routed + shared); the rank's partial is exchanged and summed in the HC write
        Q4Hc hcm{w.hcm_g.data(), w.hcm_d.data(), w.hcm_u.data(), w.hcm_i.data()};
        q4_hc_read(hcm, q4_xn.data(), rows, q4_hc_ws.data(), q4_mixed.data(), q4_inj.data(), stream);
        q4_chk(stream, tp_rank, L, "mlp-hc xn", q4_xn.data(), size_t(rows) * 4 * H, false);
        q4_chk(stream, tp_rank, L, "mlp-hc mixed", q4_mixed.data(), size_t(rows) * H, false);
        q4_chk(stream, tp_rank, L, "mlp-hc inj", q4_inj.data(), size_t(rows) * 4, true);
        q4_moe_forward(w.q4_moe, q4_mixed.data(), rows, q4_moe_ws.data(), q4_own.data(), q4_moe_path_pf(), stream);
        q4_chk(stream, tp_rank, L, "moe out", q4_own.data(), size_t(rows) * H, false);
        exch_write(q4_inj.data(), L + 1 < l_end ? layers[size_t(L) + 1].hca_g.data() : q4_hc_final.gain);
        q4_chk(stream, tp_rank, L, "r after mlp write", q4_r.data(), size_t(rows) * 4 * H, false);
        if (dump && tp_rank == 0 && (std::getenv("QWEN_DUMP_PACKED") ? sv.size() > 1 : (sv.size() == 1 && pos0 == 0))) {
            HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<uint16_t> h(size_t(rows) * 4 * H);
            HIP_CHECK(hipMemcpy(h.data(), q4_r.data(), h.size() * 2, hipMemcpyDeviceToHost));
            std::ofstream f(std::string(dump) + "/rt_layer" + std::to_string(L) + ".bin", std::ios::binary);
            f.write(reinterpret_cast<const char *>(h.data()), std::streamsize(h.size() * 2));
        }
    }
    // final mixer: the hidden rows land in `state` (lm_head_enqueue / cand_rows do not norm them for qwen4)
    q4_hc_read(q4_hc_final, q4_xn.data(), rows, q4_hc_ws.data(), state.data(), nullptr, stream);
    if (has_mtp && mtp_prefill) q4_mtp_prefill_rows(tokens_h, rows, sv);
    HIP_CHECK(hipEventRecord(done_ev, stream));
}

// ---- speculative decoding (MTP head) and batched decode
// both ranks: add own + peer partials into the residual `r` (device-flag exchange), next norm
static int q4_pf_blocks() {
    static const int b = std::getenv("QWEN4_PF") ? std::atoi(std::getenv("QWEN4_PF")) : 0;
    return b;
}
static size_t q4_pf_budget() {
    static const size_t kb = std::getenv("QWEN4_PF_KB") ? size_t(std::atol(std::getenv("QWEN4_PF_KB"))) : 6144;
    return kb << 10;
}
// add [p, p + n) clipped to the remaining budget
static void pf_add(Q4Prefetch &pf, size_t &left, const void *p, size_t n) {
    if (!p || !left) return;
    n = std::min(n, left);
    pf.add(p, n);
    left -= n & ~size_t(15);
}
// after the attention / DeltaNet exchange of layer L: the MLP HC read, the router, the shared expert
Q4Prefetch QwenStage::q4_pf_after_attn(int L) const {
    Q4Prefetch pf;
    if (!(pf.blocks = q4_pf_blocks())) return pf;
    size_t left = q4_pf_budget();
    const LayerW &w = layers[size_t(L)];
    const size_t W = 4 * size_t(cfg.hidden), LR = 256;
    if (w.hcm_d8.size()) pf_add(pf, left, w.hcm_d8.data(), LR * W), pf_add(pf, left, w.hcm_u8.data(), W * LR);
    else pf_add(pf, left, w.hcm_d.data(), LR * W * 2), pf_add(pf, left, w.hcm_u.data(), W * LR * 2);
    pf_add(pf, left, w.hcm_i.data(), 4 * W * 2);
    pf_add(pf, left, w.q4_moe.router, size_t(w.q4_moe.router_rows) * cfg.hidden * 2);
    const Q4Experts &sh = w.q4_moe.shared;
    pf_add(pf, left, sh.wgu, size_t(2) * sh.Il * cfg.hidden);
    pf_add(pf, left, sh.wd, size_t(cfg.hidden) * sh.Il);
    return pf;
}
// after the MoE exchange of layer L: the next layer's attention HC read and its first projection
Q4Prefetch QwenStage::q4_pf_after_moe(int L) const {
    Q4Prefetch pf;
    if (!(pf.blocks = q4_pf_blocks()) || L + 1 >= l_end) return pf.blocks = 0, pf;
    size_t left = q4_pf_budget();
    const LayerW &w = layers[size_t(L) + 1];
    const size_t W = 4 * size_t(cfg.hidden), LR = 256;
    if (w.hca_d8.size()) pf_add(pf, left, w.hca_d8.data(), LR * W), pf_add(pf, left, w.hca_u8.data(), W * LR);
    else pf_add(pf, left, w.hca_d.data(), LR * W * 2), pf_add(pf, left, w.hca_u.data(), W * LR * 2);
    pf_add(pf, left, w.hca_i.data(), 4 * W * 2);
    const Linear &f = w.full ? w.f_qkv : w.f_qkvz;
    if (f.fp8) pf_add(pf, left, f.w8.data(), size_t(f.m) * f.n);
    else pf_add(pf, left, f.w.data(), size_t(f.m) * f.n * 2);
    return pf;
}

void QwenStage::q4_ar_write(uint16_t *r, const float *inj, const uint16_t *gain_next, int rows, bool fused, const Q4Prefetch *pf) {
    static const bool no_ar = std::getenv("QWEN4_ABL_NOAR") != nullptr;  // timing ablation only (wrong output): no wait / peer read
    if (fused) {  // the producers of q4_own mirrored it into ar_host (Q4ArMirror)
        static const bool ll = std::getenv("QWEN4_AR_LL") != nullptr;
        const bool use_ll = ll && !no_ar && ar_ll && tp_peer->ar_ll && rows <= 64;
        Q4ArMirror llm{ar_host, ar_slot_bytes, ar_ctr.data(), AR_SLOTS, ar_ll, AR_LL_SLOT};
        q4_hc_write_ar(r, q4_own.data(), no_ar ? nullptr : tp_peer->ar_host, ar_slot_bytes, tp_peer->ar_flags, ar_flags, ar_ctr.data(), ar_ctr.data() + 2, AR_SLOTS, tp_rank, inj,
                       gain_next, rows, q4_xn.data(), stream, nullptr, use_ll ? &llm : nullptr, nullptr, pf, use_ll ? tp_peer->ar_ll : nullptr, AR_LL_SLOT);
        ++ar_hseq;
        return;
    }
    if (tp_size > 1) q4_ar(q4_own.data(), q4_peer.data(), rows);
    q4_hc_write(r, q4_own.data(), tp_size > 1 ? q4_peer.data() : nullptr, tp_rank, inj, gain_next, rows, q4_xn.data(), stream);
}

// decode-pass linear for any row count (graph capturable): fp8 weights (QWEN4_FP8_LIN) or bf16 weights, weights read once per 64-row block
void QwenStage::q4_dec_lin(const Linear &Lw, const uint16_t *x, int ldx, int rows, float *y, int ldy) {
    for (int r0 = 0; r0 < rows; r0 += 64) {
        const int nr = std::min(64, rows - r0);
        const uint16_t *xr = x + size_t(r0) * ldx;
        float *yr = y + size_t(r0) * ldy;
        if (Lw.fp8) q4_gemm_fp8(Lw.w8.data(), Lw.ws.data(), Lw.m, Lw.n, xr, ldx, nr, yr, ldy, false, stream);
        else q4_gemm_bf16(Lw.w.data(), Lw.m, Lw.n, xr, ldx, nr, yr, ldy, false, stream);
    }
}

// MTP input rows: r = fc_embedding(norm(embed(tok))) + fc_hidden(norm_s(h_s)) per stream -> q4_mr, xn for the MTP layer's first HC read.
// h_src: pre-mixer hc residual rows [rows][8192]. graph: capturable GEMVs (no hipBLASLt) for decode passes.
void QwenStage::q4_mtp_build(int rows, const int *tok_d, const uint16_t *h_src, bool graph) {
    const int H = cfg.hidden;
    q_embed_gather(embed.data(), tok_d, eX.data(), rows, H, stream);
    q4_mtp_enorm(eX.data(), mtp_ne.data(), rows, q4_own.data(), stream);
    q4_hc_norm(h_src, mtp_nh.data(), rows, q4_xn.data(), stream);
    if (graph) {
        q4_dec_lin(mtp_fce, q4_own.data(), H, rows, mtp_ee.data(), H);
        q4_dec_lin(mtp_fch, q4_xn.data(), H, rows * 4, mtp_hh.data(), H);
    } else {
        run_linear(mtp_fce, q4_own.data(), H, rows, mtp_ee.data());
        for (int r0 = 0; r0 < rows * 4; r0 += chunk)  // <= chunk rows per call: the fp8 activation scratch (xq8) is sized for chunk rows
            run_linear(mtp_fch, q4_xn.data() + size_t(r0) * H, H, std::min(chunk, rows * 4 - r0), mtp_hh.data() + size_t(r0) * H);
    }
    q4_mtp_combine(mtp_ee.data(), mtp_hh.data(), rows, q4_mr.data(), stream);
    q4_hc_norm(q4_mr.data(), mtpw.hca_g.data(), rows, q4_xn.data(), stream);
}

// MTP layer on rows B of meta2 (decode kernels). kv_only: only the K/V and indexer keys of the rows (no attention / MLP).
void QwenStage::q4_mtp_layer_decode(int B, bool kv_only) {
    const QwenRuntimeConfig &c = cfg;
    const int H = c.hidden, A = c.nq * c.hd;
    LayerW &w = mtpw;
    const int *meta = meta2_d.data();
    auto gemv = [&](const Linear &Lw, const uint16_t *x, int ldx, float *y, int ldy) { q4_dec_lin(Lw, x, ldx, B, y, ldy); };
    Q4Hc hca{w.hca_g.data(), w.hca_d.data(), w.hca_u.data(), w.hca_i.data()};
    q4_hc_read(hca, q4_xn.data(), B, q4_hc_ws.data(), q4_mixed.data(), q4_inj.data(), stream);
    const int Wf = c.nq * 2 * c.hd + 2 * c.nkv * c.hd;
    gemv(w.f_qkv, q4_mixed.data(), H, z.data(), Wf);
    gemv(w.idx_lin, q4_mixed.data(), H, q4_zidx.data(), 640);
    q_f32_to_bf16(q4_zidx.data(), q4_qkb.data(), long(B) * 640, stream);
    q4s_index_append(q4_qkb.data(), 640, meta + bmax, meta + 2 * bmax, B, w.idx_qln.data(), w.idx_kln.data(), c.eps, c.theta, ptab_d.data(), maxpages,
                     w.kidx.data(), w.idx_ring.data(), q4_qidx.data(), stream, rmap);
    q_rope_b(z.data(), Wf, bq.data(), bG.data(), kvc(w), meta, bmax, B, ptab_d.data(), maxpages, c.nq, c.nkv, c.hd, c.rot_dim, c.theta, w.q_norm.data(),
             w.k_norm.data(), c.eps, stream, rmap);
    if (kv_only) return;
    q4s_select(q4_qidx.data(), meta + bmax, meta + 2 * bmax, B, 1, ptab_d.data(), maxpages, w.kidx.data(), c.max_context, q4_sel_scr.data(),
               q4_sel_scr_bytes, q4_sel.data(), stream);
    Q4sQView qv;
    qv.q = bq.data();
    qv.q_row = long(c.nq) * c.hd;
    qv.q_head = c.hd;
    qv.gate = bG.data();
    qv.g_row = long(c.nq) * c.hd;
    qv.g_head = c.hd;
    q4s_attn(qv, kvc(w), meta + bmax, meta + 2 * bmax, B, q4_sel.data(), ptab_d.data(), maxpages, c.nq, c.nkv, 1.0f / 16.0f, q4_attn_scr.data(),
             q4_attn_scr_bytes, battn.data(), stream);
    float *zr = z2.data();
    gemv(w.lo, battn.data(), A, zr, w.lo.m);
    q_f32_to_bf16(zr, q4_own.data(), long(B) * H, stream);
    q4_ar_write(q4_mr.data(), q4_inj.data(), w.hcm_g.data(), B);
    Q4Hc hcm{w.hcm_g.data(), w.hcm_d.data(), w.hcm_u.data(), w.hcm_i.data()};
    q4_hc_read(hcm, q4_xn.data(), B, q4_hc_ws.data(), q4_mixed.data(), q4_inj.data(), stream);
    q4_moe_forward(w.q4_moe, q4_mixed.data(), B, q4_moe_ws.data(), q4_own.data(), q4_moe_path(), stream);
    q4_ar_write(q4_mr.data(), q4_inj.data(), mtp_hc_final.gain, B);
}

// MTP K/V of a prefill pass: row p = (h_p, token p + 1) at position p; the last row of a segment uses the next prompt token when known
void QwenStage::q4_mtp_prefill_rows(const int *tokens_h, int rows, const std::vector<Seg> &sv) {
    const QwenRuntimeConfig &c = cfg;
    const int H = c.hidden, A = c.nq * c.hd, Wq = c.nq * 2 * c.hd, Wk = c.nkv * c.hd, Wf = Wq + 2 * Wk;
    std::vector<int> nt(size_t(rows), 0);
    for (size_t si = 0; si < sv.size(); ++si) {
        const Seg &sg = sv[si];
        for (int i = 0; i + 1 < sg.n; ++i) nt[size_t(sg.row0 + i)] = tokens_h[sg.row0 + i + 1];
        const int nx = segs.empty() ? next0 : (si < seg_next.size() ? seg_next[si] : -1);
        nt[size_t(sg.row0 + sg.n - 1)] = nx >= 0 ? nx : 0;
        const int p = sg.pos0 + sg.n - 1;
        HIP_CHECK(hipMemcpyAsync(hslot.data() + (size_t(sg.slot) * HS + size_t(p % HS)) * 4 * H, q4_r.data() + size_t(sg.row0 + sg.n - 1) * 4 * H,
                                 size_t(4) * H * 2, hipMemcpyDeviceToDevice, stream));
    }
    HIP_CHECK(hipMemcpyAsync(mtok_d.data(), nt.data(), size_t(rows) * 4, hipMemcpyHostToDevice, stream));
    q4_mtp_build(rows, mtok_d.data(), q4_r.data(), false);
    Q4Hc hca{mtpw.hca_g.data(), mtpw.hca_d.data(), mtpw.hca_u.data(), mtpw.hca_i.data()};
    q4_hc_read(hca, q4_xn.data(), rows, q4_hc_ws.data(), q4_mixed.data(), q4_inj.data(), stream);
    run_linear(mtpw.f_qkv, q4_mixed.data(), H, rows, z.data());
    q_sv_cast(z.data(), ones_f.data(), q.data(), rows, Wq, Wf, stream);
    q_sv_cast(z.data() + Wq, ones_f.data(), k.data(), rows, Wk, Wf, stream);
    q_sv_cast(z.data() + Wq + Wk, ones_f.data(), v.data(), rows, Wk, Wf, stream);
    run_linear(mtpw.idx_lin, q4_mixed.data(), H, rows, q4_zidx.data());
    q_f32_to_bf16(q4_zidx.data(), q4_qkb.data(), long(rows) * 640, stream);
    for (const Seg &sg : sv) {
        int *rs = q4_rslot.data() + sg.row0, *rp = q4_rpos.data() + sg.row0;
        q4s_fill_rows(rs, rp, sg.n, sg.slot, sg.pos0, stream);
        q4s_index_append(q4_qkb.data() + size_t(sg.row0) * 640, 640, rs, rp, sg.n, mtpw.idx_qln.data(), mtpw.idx_kln.data(), c.eps, c.theta, ptab_d.data(),
                         maxpages, mtpw.kidx.data(), mtpw.idx_ring.data(), q4_qidx.data() + size_t(sg.row0) * 512, stream, rmap);
        q_qk_norm_rope(q.data() + size_t(sg.row0) * Wq, k.data() + size_t(sg.row0) * Wk, v.data() + size_t(sg.row0) * Wk, gate.data() + size_t(sg.row0) * A,
                       kvc(mtpw), sg.n, sg.pos0, c.nq, c.nkv, c.hd, c.rot_dim, c.theta, mtpw.q_norm.data(), mtpw.k_norm.data(), c.eps, stream,
                       ptab_d.data() + size_t(sg.slot) * maxpages, sg.slot, rmap);
    }
    HIP_CHECK(hipStreamSynchronize(stream));  // nt (pageable) consumed
}

// after spec_accept: the first nacc verify rows of the slot become part of the PLE state
void QwenStage::q4_spec_commit(int slot, int nacc) {
    if (!ple_on) return;
    auto &tk = ple_pend_tok[size_t(slot)];
    if (!tk.empty()) ple_sts[size_t(slot)].advance(tk.data(), size_t(std::min<int>(nacc, int(tk.size()))));
    q4_ple_commit(ple_hslots.data(), ple_pend.data(), slot, nacc, stream);
}

// host part, before every launch: n-gram rows of the new tokens (per slot hash state) -> device. VERIFY: T rows per slot, not committed.
void QwenStage::q4_decode_prepare(int B, int pass, int T) {
    if (!ple_on || pass == MTP || pass == MTPC) return;
    const int H = cfg.hidden;
    HIP_CHECK(hipEventSynchronize(ple_ev));
    if (pass == VERIFY) {
        for (int g = 0; g * T < B; ++g) {
            const int slot = meta_h[bmax + g * T];
            std::vector<int32_t> tk(static_cast<size_t>(T), 0);
            for (int t = 0; t < T; ++t) tk[size_t(t)] = meta_h[g * T + t];
            ple_host->stage(ple_sts[size_t(slot)], tk.data(), size_t(T), ple_pin + size_t(g) * T * H, false, 1);
            ple_pend_tok[size_t(slot)] = tk;
        }
    } else {
        for (int i = 0; i < B; ++i) {
            const int32_t tok = meta_h[i];
            ple_host->stage(ple_sts[size_t(meta_h[bmax + i])], &tok, 1, ple_pin + size_t(i) * H, true, 1);
        }
    }
    HIP_CHECK(hipMemcpyAsync(ple_fp8.data(), ple_pin, size_t(B) * H, hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipEventRecord(ple_ev, stream));
}

void QwenStage::decode_enqueue_q4(int B, int pass, int T) {
    if (pass == MIXED) throw std::runtime_error("qwen4: mixed (piggyback) passes are not implemented; run with --feed-max 0");
    const QwenRuntimeConfig &c = cfg;
    const int H = c.hidden, A = c.nq * c.hd, V = c.value_dim();
    const bool mtp_pass = pass == MTP || pass == MTPC;
    const int *meta = meta_d.data();
    if (!mtp_pass) HIP_CHECK(hipMemcpyAsync(meta_d.data(), meta_h, size_t(NMETA) * bmax * 4, hipMemcpyHostToDevice, stream));
    if (has_mtp && pass != VERIFY) HIP_CHECK(hipMemcpyAsync(meta2_d.data(), meta2_h, size_t(NMETA) * bmax * 4, hipMemcpyHostToDevice, stream));
    if (mtp_pass) {  // draft rows: (h_p, token p+1) at position p -> candidates for token p+2; MTPC: h = the MTP layer's own previous output
        q_moe_gather(pass == MTP ? hslot.data() : mchain.data(), 4 * H, meta2_d.data() + 5 * bmax, q4_hg.data(), B, stream);
        q4_mtp_build(B, meta2_d.data(), q4_hg.data(), true);
        q4_mtp_layer_decode(B, false);
        q4_hc_read(mtp_hc_final, q4_xn.data(), B, q4_hc_ws.data(), state.data(), nullptr, stream);
        q_rows_scatter(q4_mr.data(), 4 * H, meta2_d.data() + 6 * bmax, mchain.data(), B, stream);  // chain input
        // draft logits: the fp8 lm_head of the main path when it is loaded (QWEN4_FP8_LIN lm / all); drafts only (verification is exact)
        static const bool draft_bf16 = std::getenv("QWEN4_DRAFT_LM_BF16") != nullptr;
        if (!draft_bf16 && B <= 64 && dlm_n > 0) {  // vocabulary prefix [0, 2 dlm_n), half per rank
            q4_gemm_fp8(dlm_p, dlm_s, dlm_n, H, state.data(), H, B, logits_d.data(), dlm_n, false, stream);
            topk_rows(B, dlm_n, dlm_voff);
            return;
        }
        if (!draft_bf16 && B <= 64 && lm8.fp8) q4_gemm_fp8(lm8.w8.data(), lm8.ws.data(), c.vocab, H, state.data(), H, B, logits_d.data(), c.vocab, false, stream);
        else q_bf16_gemv_any(lm_head_w.data(), c.vocab, H, state.data(), H, B, logits_d.data(), c.vocab, stream);
        topk_rows(B);
        return;
    }
    if (has_mtp && pass == PLAIN) {  // MTP K/V of position pos - 1: (h_{pos-1}, this row's token); K/V and indexer keys only
        q_moe_gather(hslot.data(), 4 * H, meta2_d.data() + 5 * bmax, q4_hg.data(), B, stream);
        q4_mtp_build(B, meta2_d.data(), q4_hg.data(), true);
        q4_mtp_layer_decode(B, true);
    }
    static const bool hq = std::getenv("QWEN4_HC_QUANT") != nullptr;  // fp8 activations produced by the HC mix kernel (feeds fp8 GEMMs + the MoE)
    uint8_t *hx8 = hq ? q4_x8.data() : nullptr;
    float *hxs = hq ? q4_xs.data() : nullptr;
    // decode GEMMs: weights read once (q4_gemm_bf16, kernel agent), f32 or direct bf16 output; > 64 rows fall back to the GEMV
    auto gemv = [&](const Linear &Lw, const uint16_t *x, int ldx, float *y, int ldy) {
        if (B <= 64 && Lw.fp8 && hq && x == q4_mixed.data()) q4_gemm_fp8q(Lw.w8.data(), Lw.ws.data(), Lw.m, Lw.n, q4_x8.data(), q4_xs.data(), H, B, y, ldy, false, stream);
        else if (B <= 64 && Lw.fp8) q4_gemm_fp8(Lw.w8.data(), Lw.ws.data(), Lw.m, Lw.n, x, ldx, B, y, ldy, false, stream);
        else if (B <= 64) q4_gemm_bf16(Lw.w.data(), Lw.m, Lw.n, x, ldx, B, y, ldy, false, stream);
        else q_bf16_gemv_any(Lw.w.data(), Lw.m, Lw.n, x, ldx, B, y, ldy, stream);
    };
    // TP2: the producers of a rank's partial mirror it into the exchange host slot, q4_hc_write_ar publishes / waits / reads the peer's
    Q4ArMirror mir{ar_host, ar_slot_bytes, ar_ctr.data(), AR_SLOTS};
    static const bool ar_ll_on = std::getenv("QWEN4_AR_LL") != nullptr;  // flag-in-data exchange words (needs AR_FUSED)
    if (ar_ll_on && ar_ll && tp_peer && tp_peer->ar_ll && B <= 64) mir.ll = ar_ll, mir.ll_slot = AR_LL_SLOT;
    static const bool ar_fused = std::getenv("QWEN4_AR_FUSED") != nullptr;  // item 2: exchange inside q4_hc_write_ar (default off until validated)
    const Q4ArMirror *pmir = tp_size > 1 && ar_fused ? &mir : nullptr;
    auto gemv_bf = [&](const Linear &Lw, const uint16_t *x, int ldx, uint16_t *y, int ldy, const Q4ArMirror *mm) {
        if (B <= 64 && Lw.fp8 && hq && x == q4_mixed.data()) q4_gemm_fp8q(Lw.w8.data(), Lw.ws.data(), Lw.m, Lw.n, q4_x8.data(), q4_xs.data(), H, B, y, ldy, true, stream, mm);
        else if (B <= 64 && Lw.fp8) q4_gemm_fp8(Lw.w8.data(), Lw.ws.data(), Lw.m, Lw.n, x, ldx, B, y, ldy, true, stream, mm);
        else if (B <= 64) q4_gemm_bf16(Lw.w.data(), Lw.m, Lw.n, x, ldx, B, y, ldy, true, stream, nullptr, 0, nullptr, 0, mm);
        else throw std::runtime_error("qwen4 decode: B > 64");
    };
    q_embed_gather(embed.data(), meta, state.data(), B, H, stream);
    q4_hc_expand(state.data(), layers[size_t(l_begin)].hca_g.data(), B, q4_r.data(), q4_xn.data(), stream);
    const int TT = pass == VERIFY ? T : 1;
    for (int L = l_begin; L < l_end; ++L) {
        LayerW &w = layers[size_t(L)];
        if (ple_on && L == c.ple_layer) {
            q4_ple_dequant(ple_fp8.data(), ple_host->table().scale(), long(B) * H, ple_emb.data(), stream);
            gemv(ple_key, ple_emb.data(), H, ple_keyf.data(), ple_key.m);
            gemv(ple_val, ple_emb.data(), H, ple_valf.data(), ple_val.m);
            q4_ple_gate(ple_keyf.data(), ple_valf.data(), q4_r.data(), ple_nk.data(), ple_nq.data(), ple_nc.data(), B, ple_gv.data(), ple_gvn.data(), 0, stream);
            if (pass == VERIFY)
                q4_ple_verify(ple_cw.data(), ple_gv.data(), ple_gvn.data(), ple_hslots.data(), ple_pend.data(), meta + bmax, B / TT, TT, q4_r.data(), stream);
            else
                q4_ple_decode(ple_cw.data(), ple_gv.data(), ple_gvn.data(), ple_hslots.data(), meta + bmax, B, q4_r.data(), stream);
            q4_hc_norm(q4_r.data(), w.hca_g.data(), B, q4_xn.data(), stream);
        }
        Q4Hc hca{w.hca_g.data(), w.hca_d.data(), w.hca_u.data(), w.hca_i.data()};
        if (w.hca_d8.size()) hca.down8 = w.hca_d8.data(), hca.down_s = w.hca_ds.data(), hca.up8 = w.hca_u8.data(), hca.up_s = w.hca_us.data();
        q4_hc_read(hca, q4_xn.data(), B, q4_hc_ws.data(), q4_mixed.data(), q4_inj.data(), stream, hx8, hxs);
        float *zr = z2.data();
        if (w.full) {
            const int Wf = c.nq * 2 * c.hd + 2 * c.nkv * c.hd;
            gemv(w.f_qkv, q4_mixed.data(), H, z.data(), Wf);
            gemv_bf(w.idx_lin, q4_mixed.data(), H, q4_qkb.data(), 640, nullptr);  // bf16 straight out (same rounding as the f32 -> bf16 launch it replaces)
            q4s_index_append(q4_qkb.data(), 640, meta + bmax, meta + 2 * bmax, B, w.idx_qln.data(), w.idx_kln.data(), c.eps, c.theta, ptab_d.data(),
                             maxpages, w.kidx.data(), w.idx_ring.data(), q4_qidx.data(), stream, rmap);
            q_rope_b(z.data(), Wf, bq.data(), bG.data(), kvc(w), meta, bmax, B, ptab_d.data(), maxpages, c.nq, c.nkv, c.hd, c.rot_dim, c.theta,
                     w.q_norm.data(), w.k_norm.data(), c.eps, stream, rmap);
            q4s_select(q4_qidx.data(), meta + bmax, meta + 2 * bmax, B, TT, ptab_d.data(), maxpages, w.kidx.data(), c.max_context, q4_sel_scr.data(),
                       q4_sel_scr_bytes, q4_sel.data(), stream);
            Q4sQView qv;
            qv.q = bq.data();
            qv.q_row = long(c.nq) * c.hd;
            qv.q_head = c.hd;
            qv.gate = bG.data();
            qv.g_row = long(c.nq) * c.hd;
            qv.g_head = c.hd;
            q4s_attn(qv, kvc(w), meta + bmax, meta + 2 * bmax, B, q4_sel.data(), ptab_d.data(), maxpages, c.nq, c.nkv, 1.0f / 16.0f, q4_attn_scr.data(),
                     q4_attn_scr_bytes, battn.data(), stream);
            gemv_bf(w.lo, battn.data(), A, q4_own.data(), w.lo.m, pmir);
        } else {
            const int Wq = c.conv_dim(), nv = c.lin_nv, Wz = Wq + V + 2 * nv;
            if (B <= 64 && w.f_qkvz.fp8) {
                static const bool qkvz_ba = std::getenv("QWEN4_QKVZ_BA") != nullptr;  // in_proj_b|a in the qkvz launch (B <= 16)
                if (hq && qkvz_ba && B <= 16)
                    q4_gemm_fp8q_bf16(w.f_qkvz.w8.data(), w.f_qkvz.ws.data(), w.f_qkvz.m, w.f_qkvz.n, q4_x8.data(), q4_xs.data(), H, B, z.data(), Wz,
                                      w.w_ba.data(), 2 * nv, q4_mixed.data(), z.data() + Wq + V, Wz, stream);
                else {
                if (hq) q4_gemm_fp8q(w.f_qkvz.w8.data(), w.f_qkvz.ws.data(), w.f_qkvz.m, w.f_qkvz.n, q4_x8.data(), q4_xs.data(), H, B, z.data(), Wz, false, stream);
                else q4_gemm_fp8(w.f_qkvz.w8.data(), w.f_qkvz.ws.data(), w.f_qkvz.m, w.f_qkvz.n, q4_mixed.data(), H, B, z.data(), Wz, false, stream);
                q4_gemm_bf16(w.w_ba.data(), 2 * nv, H, q4_mixed.data(), H, B, z.data() + Wq + V, Wz, false, stream);
                }
            } else if (B <= 64)
                q4_gemm_bf16(w.f_qkvz.w.data(), w.f_qkvz.m, w.f_qkvz.n, q4_mixed.data(), H, B, z.data(), Wz, false, stream, w.w_ba.data(), 2 * nv, z.data() + Wq + V, Wz);
            else {
                gemv(w.f_qkvz, q4_mixed.data(), H, z.data(), Wz);
                q_bf16_gemv_any(w.w_ba.data(), 2 * nv, H, q4_mixed.data(), H, B, z.data() + Wq + V, Wz, stream);
            }
            if (TT == 1)
                q_delta_b(z.data(), w.conv_w.data(), w.dn_norm.data(), w.a_dt.data(), w.ring.data(), w.dstate.data(), o_in.data(), meta, bmax, B, Wq, V,
                          c.lin_nk, nv, c.conv_k, c.eps, stream);
            else
                q_delta_bt(z.data(), w.conv_w.data(), w.dn_norm.data(), w.a_dt.data(), w.ring.data(), w.dstate.data(), o_in.data(), dconv.data(), meta, bmax,
                           B / TT, TT, Wq, V, c.lin_nk, nv, c.conv_k, c.eps, stream);
            gemv_bf(w.l_out, o_in.data(), V, q4_own.data(), w.l_out.m, pmir);
        }
        const Q4Prefetch pf_a = q4_pf_after_attn(L);
        q4_ar_write(q4_r.data(), q4_inj.data(), w.hcm_g.data(), B, pmir != nullptr, &pf_a);
        Q4Hc hcm{w.hcm_g.data(), w.hcm_d.data(), w.hcm_u.data(), w.hcm_i.data()};
        if (w.hcm_d8.size()) hcm.down8 = w.hcm_d8.data(), hcm.down_s = w.hcm_ds.data(), hcm.up8 = w.hcm_u8.data(), hcm.up_s = w.hcm_us.data();
        q4_hc_read(hcm, q4_xn.data(), B, q4_hc_ws.data(), q4_mixed.data(), q4_inj.data(), stream, hx8, hxs);
        static const bool comb_fuse = std::getenv("QWEN4_COMB_FUSE") != nullptr;  // MoE combine inside the exchange kernel (needs AR_FUSED, B <= 32)
        const uint16_t *gnext = L + 1 < l_end ? layers[size_t(L) + 1].hca_g.data() : q4_hc_final.gain;
        const Q4Prefetch pf_m = q4_pf_after_moe(L);
        if (comb_fuse && pmir && B <= 32) {
            Q4MoeRaw raw;
            q4_moe_forward(w.q4_moe, q4_mixed.data(), B, q4_moe_ws.data(), q4_own.data(), q4_moe_path(), stream, pmir, hx8, hxs, &raw);
            static const bool no_ar = std::getenv("QWEN4_ABL_NOAR") != nullptr;  // timing ablation only (wrong output)
            q4_hc_write_ar(q4_r.data(), q4_own.data(), no_ar ? nullptr : tp_peer->ar_host, ar_slot_bytes, tp_peer->ar_flags, ar_flags, ar_ctr.data(), ar_ctr.data() + 2, AR_SLOTS,
                           tp_rank, q4_inj.data(), gnext, B, q4_xn.data(), stream, &raw, pmir, ar_ctr.data() + 1, &pf_m,
                           mir.ll && !no_ar ? tp_peer->ar_ll : nullptr, AR_LL_SLOT);
            ++ar_hseq;
        } else {
            q4_moe_forward(w.q4_moe, q4_mixed.data(), B, q4_moe_ws.data(), q4_own.data(), q4_moe_path(), stream, pmir, hx8, hxs);
            q4_ar_write(q4_r.data(), q4_inj.data(), gnext, B, pmir != nullptr, &pf_m);
        }
    }
    if (has_mtp) q_rows_scatter(q4_r.data(), 4 * H, meta + 6 * bmax, hslot.data(), B, stream);  // h rows for the MTP head
    q4_hc_read(q4_hc_final, q4_xn.data(), B, q4_hc_ws.data(), state.data(), nullptr, stream);
    if (B <= 64 && lm8.fp8) q4_gemm_fp8(lm8.w8.data(), lm8.ws.data(), c.vocab, H, state.data(), H, B, logits_d.data(), c.vocab, false, stream);
    else if (B <= 64 && c.vocab % 16 == 0) q4_gemm_bf16(lm_head_w.data(), c.vocab, H, state.data(), H, B, logits_d.data(), c.vocab, false, stream);
    else q_bf16_gemv_any(lm_head_w.data(), c.vocab, H, state.data(), H, B, logits_d.data(), c.vocab, stream);
    topk_rows(B);
}

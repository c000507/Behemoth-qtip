// Qwen4-35B-A3B (qwen4_moe) on QwenStage: loader (host spec / TP slices / expert packing from runtime/qwen4) and the
// hyper-connection forward pass. Included from qwen_model.cpp (member definitions of QwenStage). Math: docs/QWEN4_MODEL_MATH.md.
//
// Stage 2 scope: dense attention in the QSA layers (exact for positions <= 2050, see docs), PLE n-gram injection and MTP are
// separate stages; the partial-sum exchange between the two TP ranks is a plain host-staged copy (correctness first).

namespace {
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
    auto bf16_linear = [&](Linear &L, std::initializer_list<std::string> names, int n) {  // rows concatenated
        std::vector<uint16_t> all;
        for (const auto &nm : names) {
            auto v = get16(nm);
            all.insert(all.end(), v.begin(), v.end());
        }
        L = Linear{};
        L.bf16 = true;
        L.n = n;
        L.m = int(all.size() / size_t(n));
        L.w.upload(all);
    };
    auto quant_fp8 = [&](uint8_t *w8, float *ws, const std::vector<uint16_t> &w, int m, int n) {
        DeviceBuffer<uint16_t> tmp;
        tmp.upload(w);
        q_quant_weight_bf16(tmp.data(), m, n, w8, ws, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
    };
    const int Il = cfg.inter;  // local expert intermediate (512 / tp)
    const int V = cfg.value_dim();
    layers.resize(size_t(cfg.layers));
    for (int L = l_begin; L < l_end; ++L) {
        LayerW &w = layers[size_t(L)];
        w.full = cfg.is_full(L);
        w.moe = false;  // the legacy MoE path is not used; q4_moe_forward runs the layer
        const std::string p = "model.language_model.layers." + std::to_string(L) + ".";
        up16(w.hca_g, p + "attn_hyper_connection.hc_norm.weight");
        up16(w.hca_d, p + "attn_hyper_connection.input_mix_weight_down.weight");
        up16(w.hca_u, p + "attn_hyper_connection.input_mix_weight_up.weight");
        up16(w.hca_i, p + "attn_hyper_connection.block_inject_weight.weight");
        up16(w.hcm_g, p + "mlp_hyper_connection.hc_norm.weight");
        up16(w.hcm_d, p + "mlp_hyper_connection.input_mix_weight_down.weight");
        up16(w.hcm_u, p + "mlp_hyper_connection.input_mix_weight_up.weight");
        up16(w.hcm_i, p + "mlp_hyper_connection.block_inject_weight.weight");
        if (w.full) {
            bf16_linear(w.f_qkv, {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, H);
            bf16_linear(w.lo, {p + "self_attn.o_proj.weight"}, cfg.nq * cfg.hd);
            up16(w.q_norm, p + "self_attn.q_norm.weight");
            up16(w.k_norm, p + "self_attn.k_norm.weight");
            up16(w.idx_qk, p + "self_attn.indexer.index_qk_proj.weight");
            up16(w.idx_qln, p + "self_attn.indexer.q_layernorm.weight");
            up16(w.idx_kln, p + "self_attn.indexer.k_layernorm.weight");
        } else {
            bf16_linear(w.f_qkvz, {p + "linear_attn.in_proj_qkv.weight", p + "linear_attn.in_proj_z.weight"}, H);
            bf16_linear(w.l_out, {p + "linear_attn.out_proj.weight"}, V);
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
        {  // routed experts (FP8, one blob per layer and rank)
            q4::ExpertPack pk = q4::pack_experts(ck, qc, L, false, r, tp, 8);
            if (pk.w13_stride != size_t(2 * Il) * H || pk.w2_stride != size_t(H) * Il)
                throw std::runtime_error("qwen4: expert pack strides do not match the kernel layout");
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
    }
    // global tensors
    embed.upload(get16("model.language_model.embed_tokens.weight"));
    lm_head_w.upload(get16("lm_head.weight"));  // vocab shard
    up16(q4_fg, "model.language_model.hyper_connection_mixer.hc_norm.weight");
    up16(q4_fd, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    up16(q4_fu, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
    q4_hc_final = Q4Hc{q4_fg.data(), q4_fd.data(), q4_fu.data(), nullptr};
    ple_on = cfg.ple_layer >= 0 && !std::getenv("QWEN4_NO_PLE");
    if (ple_on) {
        const std::string pp = "model.language_model.layers." + std::to_string(cfg.ple_layer) + ".ple.";
        bf16_linear(ple_key, {pp + "key_proj.weight"}, H);
        bf16_linear(ple_val, {pp + "value_proj.weight"}, H);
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
    if (!ple_on) return;
    ple_hslots.resize(size_t(slots) * 9 * 4 * cfg.hidden);
    HIP_CHECK(hipMemset(ple_hslots.data(), 0, ple_hslots.bytes()));
    ple_sts.assign(size_t(slots), q4::PleSeqState(ple_host->hash()));
}
void QwenStage::q4_ple_reset(int slot) {
    if (!ple_on || slot < 0 || size_t(slot) >= ple_sts.size()) return;
    ple_sts[size_t(slot)].reset(ple_host->hash());
    HIP_CHECK(hipMemsetAsync(ple_hslots.data() + size_t(slot) * 9 * 4 * cfg.hidden, 0, size_t(9) * 4 * cfg.hidden * 2, stream));
}

// Sum of the two ranks' bf16 partials: own -> host slot, peer's slot -> peer (device-flag protocol, graph capturable)
void QwenStage::q4_ar(const uint16_t *own, uint16_t *peer, int rows) {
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

void QwenStage::forward_chunk_q4(const int *tokens_h, int rows, int slot, int pos0) {
    const QwenRuntimeConfig &c = cfg;
    const int H = c.hidden, A = c.nq * c.hd, V = c.value_dim();
    const std::vector<Seg> sv = segs.empty() ? std::vector<Seg>{{slot, pos0, 0, rows}} : segs;
    static const bool allow_dense = std::getenv("QWEN4_ALLOW_DENSE") != nullptr;
    for (const Seg &sg : sv)
        if (sg.pos0 + sg.n > 2051 && !allow_dense)
            throw std::runtime_error("qwen4: positions beyond 2050 need the QSA sparse selection (stage 4); QWEN4_ALLOW_DENSE=1 runs dense anyway");
    if (rows > chunk) throw std::runtime_error("qwen4: rows > chunk");
    HIP_CHECK(hipMemcpyAsync(tokens_d.data(), tokens_h, size_t(rows) * 4, hipMemcpyHostToDevice, stream));
    q_embed_gather(embed.data(), tokens_d.data(), state.data(), rows, H, stream);
    q4_hc_expand(state.data(), layers[size_t(l_begin)].hca_g.data(), rows, q4_r.data(), q4_xn.data(), stream);
    const char *dump = std::getenv("QWEN_DUMP_LAYERS");
    auto exch_write = [&](const float *inj, const uint16_t *gain_next) {
        if (tp_size > 1) q4_ar(q4_own.data(), q4_peer.data(), rows);
        q4_hc_write(q4_r.data(), q4_own.data(), tp_size > 1 ? q4_peer.data() : nullptr, tp_rank, inj, gain_next, rows, q4_xn.data(), stream);
    };
    for (int L = l_begin; L < l_end; ++L) {
        LayerW &w = layers[size_t(L)];
        if (ple_on && L == c.ple_layer) q4_ple_apply(tokens_h, rows, sv);
        // ---- token mixer
        Q4Hc hca{w.hca_g.data(), w.hca_d.data(), w.hca_u.data(), w.hca_i.data()};
        q4_hc_read(hca, q4_xn.data(), rows, q4_hc_ws.data(), q4_mixed.data(), q4_inj.data(), stream);
        if (w.full) {
            const int Wq = c.nq * 2 * c.hd, Wk = c.nkv * c.hd, Wf = Wq + 2 * Wk;
            run_linear(w.f_qkv, q4_mixed.data(), H, rows, z.data());
            q_sv_cast(z.data(), ones_f.data(), q.data(), rows, Wq, Wf, stream);
            q_sv_cast(z.data() + Wq, ones_f.data(), k.data(), rows, Wk, Wf, stream);
            q_sv_cast(z.data() + Wq + Wk, ones_f.data(), v.data(), rows, Wk, Wf, stream);
            for (const Seg &sg : sv) {
                const int *spt = ptab_d.data() + size_t(sg.slot) * maxpages;
                q_qk_norm_rope(q.data() + size_t(sg.row0) * Wq, k.data() + size_t(sg.row0) * Wk, v.data() + size_t(sg.row0) * Wk,
                               gate.data() + size_t(sg.row0) * A, kvc(w), sg.n, sg.pos0, c.nq, c.nkv, c.hd, c.rot_dim, c.theta,
                               w.q_norm.data(), w.k_norm.data(), c.eps, stream, spt);
                if (sg.n >= 16)
                    q_flash_prefill(q.data() + size_t(sg.row0) * Wq, kvc(w), gate.data() + size_t(sg.row0) * A,
                                    attn_out.data() + size_t(sg.row0) * A, sg.n, sg.pos0, c.nq, c.nkv, c.hd, 1.0f / std::sqrt(float(c.hd)), spt,
                                    attn_part.data(), attn_part.size(), stream);
                else
                    q_attn_split(q.data() + size_t(sg.row0) * Wq, kvc(w), gate.data() + size_t(sg.row0) * A,
                                 attn_out.data() + size_t(sg.row0) * A, sg.n, sg.pos0, c.nq, c.nkv, c.hd, 1.0f / std::sqrt(float(c.hd)),
                                 attn_part.data(), attn_part.size(), stream, spt);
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
        q_f32_to_bf16(z.data(), q4_own.data(), long(rows) * H, stream);
        exch_write(q4_inj.data(), w.hcm_g.data());
        // ---- MoE (routed + shared); the rank's partial is exchanged and summed in the HC write
        Q4Hc hcm{w.hcm_g.data(), w.hcm_d.data(), w.hcm_u.data(), w.hcm_i.data()};
        q4_hc_read(hcm, q4_xn.data(), rows, q4_hc_ws.data(), q4_mixed.data(), q4_inj.data(), stream);
        q4_moe_forward(w.q4_moe, q4_mixed.data(), rows, q4_moe_ws.data(), q4_own.data(), 0, stream);
        exch_write(q4_inj.data(), L + 1 < l_end ? layers[size_t(L) + 1].hca_g.data() : q4_hc_final.gain);
        if (dump && tp_rank == 0 && sv.size() == 1 && pos0 == 0) {
            HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<uint16_t> h(size_t(rows) * 4 * H);
            HIP_CHECK(hipMemcpy(h.data(), q4_r.data(), h.size() * 2, hipMemcpyDeviceToHost));
            std::ofstream f(std::string(dump) + "/rt_layer" + std::to_string(L) + ".bin", std::ios::binary);
            f.write(reinterpret_cast<const char *>(h.data()), std::streamsize(h.size() * 2));
        }
    }
    // final mixer: the hidden rows land in `state` (lm_head_enqueue / cand_rows do not norm them for qwen4)
    q4_hc_read(q4_hc_final, q4_xn.data(), rows, q4_hc_ws.data(), state.data(), nullptr, stream);
    HIP_CHECK(hipEventRecord(done_ev, stream));
}

// ---- batched decode (one token per row, rows of distinct slots; meta as the 27B decode pass)
// host part, before every launch: n-gram rows of the new tokens (per slot hash state) -> device
void QwenStage::q4_decode_prepare(int B) {
    if (!ple_on) return;
    const int H = cfg.hidden;
    HIP_CHECK(hipEventSynchronize(ple_ev));
    for (int i = 0; i < B; ++i) {
        const int32_t tok = meta_h[i];
        ple_host->stage(ple_sts[size_t(meta_h[bmax + i])], &tok, 1, ple_pin + size_t(i) * H, true, 1);
    }
    HIP_CHECK(hipMemcpyAsync(ple_fp8.data(), ple_pin, size_t(B) * H, hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipEventRecord(ple_ev, stream));
}

void QwenStage::decode_enqueue_q4(int B, int pass, int T) {
    if (pass != PLAIN || T != 1) throw std::runtime_error("qwen4: only plain decode passes are implemented");
    const QwenRuntimeConfig &c = cfg;
    const int H = c.hidden, A = c.nq * c.hd, V = c.value_dim();
    const int *meta = meta_d.data();
    HIP_CHECK(hipMemcpyAsync(meta_d.data(), meta_h, size_t(NMETA) * bmax * 4, hipMemcpyHostToDevice, stream));
    // decode GEMMs: weights read once (q4_gemm_bf16), f32 or direct bf16 output
    auto gemv = [&](const Linear &Lw, const uint16_t *x, int ldx, float *y, int ldy) {
        if (B <= 64) q4_gemm_bf16(Lw.w.data(), Lw.m, Lw.n, x, ldx, B, y, ldy, false, stream);
        else q_bf16_gemv_any(Lw.w.data(), Lw.m, Lw.n, x, ldx, B, y, ldy, stream);
    };
    // TP2: the producers of a rank's partial mirror it into the exchange host slot, q4_hc_write_ar publishes / waits / reads the peer's
    const Q4ArMirror mir{ar_host, ar_slot_bytes, ar_ctr.data(), AR_SLOTS};
    const Q4ArMirror *pmir = tp_size > 1 ? &mir : nullptr;
    auto gemv_bf = [&](const Linear &Lw, const uint16_t *x, int ldx, uint16_t *y, int ldy) {
        if (B <= 64) q4_gemm_bf16(Lw.w.data(), Lw.m, Lw.n, x, ldx, B, y, ldy, true, stream, nullptr, 0, nullptr, 0, pmir);
        else throw std::runtime_error("qwen4 decode: B > 64");
    };
    q_embed_gather(embed.data(), meta, state.data(), B, H, stream);
    q4_hc_expand(state.data(), layers[size_t(l_begin)].hca_g.data(), B, q4_r.data(), q4_xn.data(), stream);
    auto exch_write = [&](const float *inj, const uint16_t *gain_next) {
        if (tp_size > 1) {
            q4_hc_write_ar(q4_r.data(), q4_own.data(), tp_peer->ar_host, ar_slot_bytes, tp_peer->ar_flags, ar_flags, ar_ctr.data(), ar_ctr.data() + 2,
                           AR_SLOTS, tp_rank, inj, gain_next, B, q4_xn.data(), stream);
            ++ar_hseq;
        } else
            q4_hc_write(q4_r.data(), q4_own.data(), nullptr, tp_rank, inj, gain_next, B, q4_xn.data(), stream);
    };
    for (int L = l_begin; L < l_end; ++L) {
        LayerW &w = layers[size_t(L)];
        if (ple_on && L == c.ple_layer) {
            q4_ple_dequant(ple_fp8.data(), ple_host->table().scale(), long(B) * H, ple_emb.data(), stream);
            gemv(ple_key, ple_emb.data(), H, ple_keyf.data(), ple_key.m);
            gemv(ple_val, ple_emb.data(), H, ple_valf.data(), ple_val.m);
            q4_ple_gate(ple_keyf.data(), ple_valf.data(), q4_r.data(), ple_nk.data(), ple_nq.data(), ple_nc.data(), B, ple_gv.data(), ple_gvn.data(), 0, stream);
            q4_ple_decode(ple_cw.data(), ple_gv.data(), ple_gvn.data(), ple_hslots.data(), meta + bmax, B, q4_r.data(), stream);
            q4_hc_norm(q4_r.data(), w.hca_g.data(), B, q4_xn.data(), stream);
        }
        Q4Hc hca{w.hca_g.data(), w.hca_d.data(), w.hca_u.data(), w.hca_i.data()};
        q4_hc_read(hca, q4_xn.data(), B, q4_hc_ws.data(), q4_mixed.data(), q4_inj.data(), stream);
        float *zr = z2.data();
        if (w.full) {
            const int Wf = c.nq * 2 * c.hd + 2 * c.nkv * c.hd;
            gemv(w.f_qkv, q4_mixed.data(), H, z.data(), Wf);
            q_rope_b(z.data(), Wf, bq.data(), bG.data(), kvc(w), meta, bmax, B, ptab_d.data(), maxpages, c.nq, c.nkv, c.hd, c.rot_dim, c.theta,
                     w.q_norm.data(), w.k_norm.data(), c.eps, stream);
            q_attn_bt(bq.data(), kvc(w), bG.data(), battn.data(), meta, bmax, B, 1, ptab_d.data(), maxpages, c.nq, c.nkv, c.max_context,
                      1.0f / std::sqrt(float(c.hd)), battn_scr.data(), stream, nullptr, nullptr, B);
            gemv_bf(w.lo, battn.data(), A, q4_own.data(), w.lo.m);
        } else {
            const int Wq = c.conv_dim(), nv = c.lin_nv, Wz = Wq + V + 2 * nv;
            if (B <= 64) q4_gemm_bf16(w.f_qkvz.w.data(), w.f_qkvz.m, w.f_qkvz.n, q4_mixed.data(), H, B, z.data(), Wz, false, stream, w.w_ba.data(), 2 * nv, z.data() + Wq + V, Wz);
            else {
                gemv(w.f_qkvz, q4_mixed.data(), H, z.data(), Wz);
                q_bf16_gemv_any(w.w_ba.data(), 2 * nv, H, q4_mixed.data(), H, B, z.data() + Wq + V, Wz, stream);
            }
            q_delta_b(z.data(), w.conv_w.data(), w.dn_norm.data(), w.a_dt.data(), w.ring.data(), w.dstate.data(), o_in.data(), meta, bmax, B, Wq, V,
                      c.lin_nk, nv, c.conv_k, c.eps, stream);
            gemv_bf(w.l_out, o_in.data(), V, q4_own.data(), w.l_out.m);
        }
        exch_write(q4_inj.data(), w.hcm_g.data());
        Q4Hc hcm{w.hcm_g.data(), w.hcm_d.data(), w.hcm_u.data(), w.hcm_i.data()};
        q4_hc_read(hcm, q4_xn.data(), B, q4_hc_ws.data(), q4_mixed.data(), q4_inj.data(), stream);
        q4_moe_forward(w.q4_moe, q4_mixed.data(), B, q4_moe_ws.data(), q4_own.data(), 0, stream, pmir);
        exch_write(q4_inj.data(), L + 1 < l_end ? layers[size_t(L) + 1].hca_g.data() : q4_hc_final.gain);
    }
    q4_hc_read(q4_hc_final, q4_xn.data(), B, q4_hc_ws.data(), state.data(), nullptr, stream);
    if (B <= 64 && c.vocab % 16 == 0) q4_gemm_bf16(lm_head_w.data(), c.vocab, H, state.data(), H, B, logits_d.data(), c.vocab, false, stream);
    else q_bf16_gemv_any(lm_head_w.data(), c.vocab, H, state.data(), H, B, logits_d.data(), c.vocab, stream);
    topk_rows(B);
}

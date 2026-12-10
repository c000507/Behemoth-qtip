// Qwen4 prefill: split pass (included from qwen_model.cpp after qwen4_stage.inc). The rows of a prefill pass run as parts so that
// the bf16 partial exchange of one part (D2H DMA, flag, peer H2D DMA on the copy stream ar_cs) overlaps the compute of the others:
//   phase A (per part): [previous layer's MoE round of the part's group finished + hc_write] -> hc_read -> attention / DeltaNet
//                       -> o_proj partial -> exchange round
//   phase B (per MoE group of parts): finish the attention rounds + hc_write of its parts -> hc_read -> MoE (all rows of the
//                       group, expert weights streamed once per group) -> exchange round (finished in the next layer's phase A)
// Env: QWEN4_PF_PARTS (default 4 from 3072 rows, else 2; <= 1 = old single pass), QWEN4_PF_MOE_GROUPS (MoE row groups, default rows / 2048, >= 1),
// QWEN4_PF_SPLIT_MIN (min rows for a split pass, default 1536).

int QwenStage::q4_split_parts(int rows) const {
    if (tp_size != 2 || !tp_peer) return 0;
    static const bool off = std::getenv("QWEN4_PF_OFF") || std::getenv("QWEN_DUMP_LAYERS");
    if (off) return 0;
    const char *pe = std::getenv("QWEN4_PF_PARTS");
    const int want = pe ? std::atoi(pe) : rows >= 3072 ? 4 : 2;
    const char *me = std::getenv("QWEN4_PF_SPLIT_MIN");
    const int minrows = me ? std::atoi(me) : 1536;
    if (want < 2 || rows < minrows) return 0;
    return std::max(1, std::min({want, 8, rows / 256}));
}

void QwenStage::q4_round_start(ArRnd &r, int r0, int nr) {
    const int H = cfg.hidden;
    if (!ar_cs) {
        HIP_CHECK(hipStreamCreateWithFlags(&ar_cs, hipStreamNonBlocking));
        HIP_CHECK(hipEventCreateWithFlags(&ar_ev_go, hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ar_ev_done, hipEventDisableTiming));
    }
    if (!r.ready) {
        HIP_CHECK(hipEventCreateWithFlags(&r.ready, hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&r.done, hipEventDisableTiming));
    }
    static const bool no_ar = std::getenv("QWEN4_ABL_NOAR") != nullptr;  // timing ablation only (wrong output)
    if (no_ar) {
        ++ar_hseq;
        HIP_CHECK(hipEventRecord(r.done, stream));
        r.r0 = r0; r.nr = nr; r.pend = true;
        return;
    }
    // QWEN4_PF_AR2=1: two copy streams (ar_cs: [slot free?] D2H + flag, ar_cs2: peer flag wait + H2D + consumed flag) and the round cut into
    // QWEN4_PF_AR_PIECES (default 2) sub-rounds, so the H2D of one piece overlaps the D2H of the next (PCIe is full duplex) and the D2H of
    // the next round does not queue behind this round's H2D. A slot is rewritten only after the peer consumed its previous round of this pass.
    static const bool ar2 = std::getenv("QWEN4_PF_AR2") && std::atoi(std::getenv("QWEN4_PF_AR2")) != 0;
    if (ar2) {
        static const int npc = std::max(1, std::getenv("QWEN4_PF_AR_PIECES") ? std::atoi(std::getenv("QWEN4_PF_AR_PIECES")) : 2);
        if (!ar_cs2) HIP_CHECK(hipStreamCreateWithFlags(&ar_cs2, hipStreamNonBlocking));
        HIP_CHECK(hipEventRecord(r.ready, stream));
        HIP_CHECK(hipStreamWaitEvent(ar_cs, r.ready, 0));
        HIP_CHECK(hipStreamWaitEvent(ar_cs2, r.ready, 0));  // the H2D overwrites q4_peer rows the compute stream consumed before `ready`
        const int pr = ((nr + npc - 1) / npc + 15) / 16 * 16;
        for (int a = r0; a < r0 + nr; a += pr) {
            const int b = std::min(r0 + nr, a + pr);
            const long pn = long(b - a) * H, poff = long(a) * H * 2;
            const unsigned sp = ar_hseq++;
            const long slot = long(sp % unsigned(AR_SLOTS));
            if (sp >= ar_pass0 + unsigned(AR_SLOTS)) q_ar_wait_s(tp_peer->ar_cons, sp - unsigned(AR_SLOTS), AR_SLOTS, ar_cs);
            HIP_CHECK(hipMemcpyAsync(ar_host + slot * ar_slot_bytes + poff, reinterpret_cast<const char *>(q4_own.data()) + poff, size_t(pn) * 2,
                                     hipMemcpyDeviceToHost, ar_cs));
            q_ar_flag_s(ar_flags, sp, AR_SLOTS, ar_cs);
            q_ar_wait_s(tp_peer->ar_flags, sp, AR_SLOTS, ar_cs2);
            HIP_CHECK(hipMemcpyAsync(reinterpret_cast<char *>(q4_peer.data()) + poff, tp_peer->ar_host + slot * ar_slot_bytes + poff, size_t(pn) * 2,
                                     hipMemcpyHostToDevice, ar_cs2));
            q_ar_flag_s(ar_cons, sp, AR_SLOTS, ar_cs2);
        }
        HIP_CHECK(hipEventRecord(r.done, ar_cs2));
        r.r0 = r0;
        r.nr = nr;
        r.pend = true;
        return;
    }
    const long n = long(nr) * H, off = long(r0) * H * 2;
    const unsigned s = ar_hseq++;
    const long slot = long(s % unsigned(AR_SLOTS));
    HIP_CHECK(hipEventRecord(r.ready, stream));
    HIP_CHECK(hipStreamWaitEvent(ar_cs, r.ready, 0));
    HIP_CHECK(hipMemcpyAsync(ar_host + slot * ar_slot_bytes + off, reinterpret_cast<const char *>(q4_own.data()) + off, size_t(n) * 2,
                             hipMemcpyDeviceToHost, ar_cs));
    q_ar_flag_s(ar_flags, s, AR_SLOTS, ar_cs);
    q_ar_wait_s(tp_peer->ar_flags, s, AR_SLOTS, ar_cs);
    HIP_CHECK(hipMemcpyAsync(reinterpret_cast<char *>(q4_peer.data()) + off, tp_peer->ar_host + slot * ar_slot_bytes + off, size_t(n) * 2,
                             hipMemcpyHostToDevice, ar_cs));
    HIP_CHECK(hipEventRecord(r.done, ar_cs));
    r.r0 = r0;
    r.nr = nr;
    r.pend = true;
    static const bool dbg_sync = std::getenv("QWEN4_PF_SYNC") != nullptr;  // debug: no overlap
    if (dbg_sync) HIP_CHECK(hipStreamSynchronize(ar_cs));
}

void QwenStage::forward_layers_q4_split(const int *tokens_h, int rows, const std::vector<Seg> &sv, int parts) {
    const QwenRuntimeConfig &c = cfg;
    const int H = c.hidden, A = c.nq * c.hd, V = c.value_dim();
    struct Part {
        int r0, nr;
        std::vector<Seg> sg;
    };
    std::vector<Part> pt;
    const int per = ((rows + parts - 1) / parts + 127) / 128 * 128;  // GEMM row tile
    // boundaries move up to the next multiple of 64 ABSOLUTE positions inside a segment: the chunked DeltaNet scan is bit-exact
    // across a split only on its 64-position chunk grid
    std::vector<int> bnd{0};
    for (int r = per; r < rows; r += per) {
        int rb = r;
        for (const Seg &sg : sv)
            if (r > sg.row0 && r < sg.row0 + sg.n) {
                const int apos = sg.pos0 + (r - sg.row0);
                rb = std::min(r + (64 - apos % 64) % 64, sg.row0 + sg.n);
            }
        if (rb > bnd.back() && rb < rows) bnd.push_back(rb);
    }
    bnd.push_back(rows);
    for (size_t bi = 0; bi + 1 < bnd.size(); ++bi) {
        Part p{bnd[bi], bnd[bi + 1] - bnd[bi], {}};
        for (const Seg &sg : sv) {
            const int lo = std::max(sg.row0, p.r0), hi = std::min(sg.row0 + sg.n, p.r0 + p.nr);
            if (hi > lo) p.sg.push_back({sg.slot, sg.pos0 + (lo - sg.row0), lo - p.r0, hi - lo});
        }
        pt.push_back(std::move(p));
    }
    const int np = int(pt.size());
    // MoE groups: consecutive parts
    int ng = 1;
    if (const char *ge = std::getenv("QWEN4_PF_MOE_GROUPS")) ng = std::atoi(ge);
    else ng = rows / 2048;
    ng = std::max(1, std::min(ng, np));
    std::vector<int> gfirst(size_t(ng) + 1);
    for (int g = 0; g <= ng; ++g) gfirst[size_t(g)] = g * np / ng;
    auto group_of = [&](int h) {
        for (int g = 0; g < ng; ++g)
            if (h < gfirst[size_t(g) + 1]) return g;
        return ng - 1;
    };
    auto grow0 = [&](int g) { return pt[size_t(gfirst[size_t(g)])].r0; };
    auto grow1 = [&](int g) { return pt[size_t(gfirst[size_t(g) + 1] - 1)].r0 + pt[size_t(gfirst[size_t(g) + 1] - 1)].nr; };
    // QWEN4_PF_PIPE=1 (default off until validated): the MoE result of a group is exchanged in one round PER PART, so the next layer's
    // phase A of part h waits only for its own rows (the later parts' rounds overlap its compute), and phase B reads (hc_read) each part as soon
    // as its attention round is written instead of after the last one. Same kernels on the same rows (row-wise arithmetic): bit-identical.
    static const bool pipe = std::getenv("QWEN4_PF_PIPE") && std::atoi(std::getenv("QWEN4_PF_PIPE")) != 0;
    const int nmr = pipe ? np : ng;  // MoE rounds per layer
    if (arr.size() < size_t(np + nmr)) arr.resize(size_t(np + nmr));
    auto moe_rnd = [&](int h) -> ArRnd & { return arr[size_t(np + (pipe ? h : group_of(h)))]; };
    const unsigned h_start = ar_hseq;
    ar_pass0 = h_start;
    uint16_t *R4 = q4_r.data(), *XN = q4_xn.data(), *OWN = q4_own.data(), *PEER = q4_peer.data(), *MIX = q4_mixed.data();
    float *INJ = q4_inj.data();
    const int Wq = c.nq * 2 * c.hd, Wk = c.nkv * c.hd, Wf = Wq + 2 * Wk;
    const int Wc = c.conv_dim(), nv = c.lin_nv, Wz = Wc + V + 2 * nv;

    auto finish_write = [&](ArRnd &r, const uint16_t *gain_next) {  // wait the round, y = own + peer -> r, xn for the next reader
        if (!r.pend) return;
        HIP_CHECK(hipStreamWaitEvent(stream, r.done, 0));
        r.pend = false;
        q4_hc_write(R4 + size_t(r.r0) * 4 * H, OWN + size_t(r.r0) * H, PEER + size_t(r.r0) * H, tp_rank, INJ + size_t(r.r0) * 4, gain_next, r.nr,
                    XN + size_t(r.r0) * 4 * H, stream);
    };
    auto attn_half = [&](LayerW &w, const Part &pp) {
        const int nr = pp.nr, r0 = pp.r0;
        Q4Hc hca{w.hca_g.data(), w.hca_d.data(), w.hca_u.data(), w.hca_i.data()};
        q4_hc_read(hca, XN + size_t(r0) * 4 * H, nr, q4_hc_ws.data(), MIX + size_t(r0) * H, INJ + size_t(r0) * 4, stream);
        if (w.full) {
            run_linear(w.f_qkv, MIX + size_t(r0) * H, H, nr, z.data());
            q_sv_cast(z.data(), ones_f.data(), q.data() + size_t(r0) * Wq, nr, Wq, Wf, stream);
            q_sv_cast(z.data() + Wq, ones_f.data(), k.data() + size_t(r0) * Wk, nr, Wk, Wf, stream);
            q_sv_cast(z.data() + Wq + Wk, ones_f.data(), v.data() + size_t(r0) * Wk, nr, Wk, Wf, stream);
            run_linear(w.idx_lin, MIX + size_t(r0) * H, H, nr, q4_zidx.data());
            q_f32_to_bf16(q4_zidx.data(), q4_qkb.data() + size_t(r0) * 640, long(nr) * 640, stream);
            for (const Seg &sg : pp.sg) {
                const size_t g0 = size_t(r0 + sg.row0);
                int *rs = q4_rslot.data() + g0, *rp = q4_rpos.data() + g0;
                q4s_fill_rows(rs, rp, sg.n, sg.slot, sg.pos0, stream);
                q4s_index_append(q4_qkb.data() + g0 * 640, 640, rs, rp, sg.n, w.idx_qln.data(), w.idx_kln.data(), c.eps, c.theta, ptab_d.data(),
                                 maxpages, w.kidx.data(), w.idx_ring.data(), q4_qidx.data() + g0 * 512, stream, rmap);
                const int *spt = ptab_d.data() + size_t(sg.slot) * maxpages;
                q_qk_norm_rope(q.data() + g0 * Wq, k.data() + g0 * Wk, v.data() + g0 * Wk, gate.data() + g0 * A, kvc(w), sg.n, sg.pos0, c.nq, c.nkv,
                               c.hd, c.rot_dim, c.theta, w.q_norm.data(), w.k_norm.data(), c.eps, stream, spt, sg.slot, rmap);
                q4s_select(q4_qidx.data() + g0 * 512, rs, rp, sg.n, 16, ptab_d.data(), maxpages, w.kidx.data(), c.max_context, q4_sel_scr.data(),
                           q4_sel_scr_bytes, q4_sel.data() + g0 * 512, stream);
                Q4sQView qv;
                qv.q = q.data() + g0 * Wq;
                qv.q_row = Wq;
                qv.q_head = 2 * c.hd;
                qv.gate = gate.data() + g0 * A;
                qv.g_row = A;
                qv.g_head = c.hd;
                q4s_attn(qv, kvc(w), rs, rp, sg.n, q4_sel.data() + g0 * 512, ptab_d.data(), maxpages, c.nq, c.nkv, 1.0f / 16.0f, q4_attn_scr.data(),
                         q4_attn_scr_bytes, attn_out.data() + g0 * A, stream);
            }
            run_linear(w.lo, attn_out.data() + size_t(r0) * A, A, nr, z.data());
        } else {
            float *zb = z.data() + size_t(r0) * Wz;
            run_linear(w.f_qkvz, MIX + size_t(r0) * H, H, nr, zb, Wz);
            q_bf16_gemv_any(w.w_ba.data(), 2 * nv, H, MIX + size_t(r0) * H, H, nr, zb + Wc + V, Wz, stream);
            for (const Seg &sg : pp.sg)
                q_delta_chunk2(zb + size_t(sg.row0) * Wz, w.conv_w.data(), w.dn_norm.data(), w.a_dt.data(),
                               w.ring.data() + size_t(sent(sg.slot)) * c.conv_dim() * c.conv_k,
                               w.dstate.data() + size_t(sent(sg.slot)) * c.lin_nv * c.lin_kd * c.lin_vd, o_in.data() + size_t(r0 + sg.row0) * V,
                               z2.data(), sg.n, sg.pos0, Wc, V, c.lin_nk, nv, c.conv_k, c.eps, stream);
            run_linear(w.l_out, o_in.data() + size_t(r0) * V, V, nr, z.data());
        }
        q_f32_to_bf16(z.data(), OWN + size_t(r0) * H, long(nr) * H, stream);
    };

    for (int L = l_begin; L < l_end; ++L) {
        LayerW &w = layers[size_t(L)];
        const uint16_t *gain_cur = w.hca_g.data();  // the previous layer's MoE write normalises for this layer's attention read
        if (ple_on && L == c.ple_layer) {
            for (int g = 0; g < nmr; ++g) finish_write(arr[size_t(np + g)], gain_cur);
            q4_ple_apply(tokens_h, rows, sv);
        }
        // ---- phase A: token mixers of all parts
        for (int h = 0; h < np; ++h) {
            finish_write(moe_rnd(h), gain_cur);  // (no-op when the round was already written)
            attn_half(w, pt[size_t(h)]);
            q4_round_start(arr[size_t(h)], pt[size_t(h)].r0, pt[size_t(h)].nr);
        }
        // ---- phase B: MoE per group
        Q4Hc hcm{w.hcm_g.data(), w.hcm_d.data(), w.hcm_u.data(), w.hcm_i.data()};
        for (int g = 0; g < ng; ++g) {
            const int r0 = grow0(g), nr = grow1(g) - r0;
            if (pipe) {
                for (int h = gfirst[size_t(g)]; h < gfirst[size_t(g) + 1]; ++h) {
                    const Part &pp = pt[size_t(h)];
                    finish_write(arr[size_t(h)], w.hcm_g.data());
                    q4_hc_read(hcm, XN + size_t(pp.r0) * 4 * H, pp.nr, q4_hc_ws.data(), MIX + size_t(pp.r0) * H, INJ + size_t(pp.r0) * 4, stream);
                }
            } else {
                for (int h = gfirst[size_t(g)]; h < gfirst[size_t(g) + 1]; ++h) finish_write(arr[size_t(h)], w.hcm_g.data());
                q4_hc_read(hcm, XN + size_t(r0) * 4 * H, nr, q4_hc_ws.data(), MIX + size_t(r0) * H, INJ + size_t(r0) * 4, stream);
            }
            q4_moe_forward(w.q4_moe, MIX + size_t(r0) * H, nr, q4_moe_ws.data(), OWN + size_t(r0) * H, 0, stream);
            if (pipe)
                for (int h = gfirst[size_t(g)]; h < gfirst[size_t(g) + 1]; ++h) q4_round_start(arr[size_t(np + h)], pt[size_t(h)].r0, pt[size_t(h)].nr);
            else
                q4_round_start(arr[size_t(np + g)], r0, nr);
        }
        // the MoE rounds of the layer are written when the next layer's phase A (or the end) reaches them
    }
    for (int g = 0; g < nmr; ++g) finish_write(arr[size_t(np + g)], q4_hc_final.gain);
    static const bool ar2 = std::getenv("QWEN4_PF_AR2") && std::atoi(std::getenv("QWEN4_PF_AR2")) != 0;
    if (ar2 && ar_hseq > h_start && !std::getenv("QWEN4_ABL_NOAR"))  // the peer consumed every slot of this pass before decode / the next pass reuses them
        q_ar_wait_s(tp_peer->ar_cons, ar_hseq - 1, AR_SLOTS, stream);
    q_ar_seq_add(ar_ctr.data(), ar_hseq - h_start, stream);  // the rounds did not advance the device exchange counter
}

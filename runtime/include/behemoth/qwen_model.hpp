#pragma once
// Qwen3.5 single-GPU QTIP inference model (hybrid Gated DeltaNet / gated full attention, dense or
// MoE MLP). Correctness-first runtime for eval (greedy / perplexity): recurrent per-token
// delta-rule prefill, bf16 KV cache attention on full-attention layers, trellis GEMV decode +
// dense GEMM prefill per linear. Linears load either QTIP trellis tensors or plain bf16 weights
// (unquantized checkpoints), enabling bf16-vs-quantized comparison of the same code path.
#include "qtip_gpu.hpp"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

namespace behemoth {

struct QwenRuntimeConfig {
    // parsed from the quantized checkpoint's config.json (original qwen3_5 fields)
    int layers = 0, hidden = 0, inter = 0, vocab = 0;
    int nq = 0, nkv = 0, hd = 0, rot_dim = 0;
    float theta = 1e7f, eps = 1e-6f;
    bool attn_output_gate = true;
    int lin_nk = 0, lin_kd = 0, lin_nv = 0, lin_vd = 0, conv_k = 0;
    bool tied = true;
    int num_experts = 0, topk = 0, moe_inter = 0, shared_inter = 0;
    bool shared_gate = true;
    std::vector<unsigned char> full_attn;  // per layer
    // Qwen4-35B-A3B (qwen4_moe): 4-stream hyper-connection residual, QSA (indexer-selected) attention, 256-expert MoE, PLE n-gram table
    bool q4 = false;
    int hc = 4, hc_lr = 256;
    int idx_nh = 4, idx_dim = 128, idx_ratio = 4, idx_budget = 2048;
    bool gate_sigmoid = false;  // DeltaNet output gate (output_gate_type == sigmoid)
    int ple_layer = -1;         // layer index of the PLE module (config ple_layer_ids is 1-based), -1: none
    int max_context = 8192;
    int key_dim() const { return lin_nk * lin_kd; }
    int value_dim() const { return lin_nv * lin_vd; }
    int conv_dim() const { return 2 * key_dim() + value_dim(); }
    bool is_full(int l) const { return full_attn[size_t(l)] != 0; }
    static QwenRuntimeConfig read(const std::filesystem::path &model_dir);
};

// Batched serving (continuous batching): max_seqs sequence slots, KV in a shared page pool sized from
// free GPU memory (kv_tokens > 0 caps it), reserve_gb left free per GPU.
struct QwenServeOptions {
    int max_seqs = 0;  // 0: legacy single-sequence model
    long kv_tokens = 0;
    double reserve_gb = 1.5;
    bool mtp = false;   // load the checkpoint's MTP head (mtp.*) for speculative decoding
    int mtp_seqs = 16;  // max sequences per verify pass (one extra DeltaNet state entry each)
    int snap_entries = 0;  // prefix cache: GPU DeltaNet snapshot entries (0: no prefix cache support)
};
struct QwenCand {
    float logit;
    int id;
};

class QwenModel {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    // device: HIP device index. chunk: max prefill tokens per pass (>=1).
    QwenModel(const std::filesystem::path &model_dir, int device, int chunk = 256,
              int max_context = 8192);
    // Pipeline split over several GPUs: contiguous layer ranges per device (even split, or
    // QWEN_SPLIT="k1,k2,..": first layer of each later stage); hidden state handed off per chunk.
    // tensor_parallel (2 GPUs): every layer sharded by heads / intermediate / vocab instead.
    QwenModel(const std::filesystem::path &model_dir, const std::vector<int> &devices, int chunk = 256,
              int max_context = 8192, bool tensor_parallel = false);
    QwenModel(const std::filesystem::path &model_dir, const std::vector<int> &devices, int chunk, int max_context,
              bool tensor_parallel, const QwenServeOptions &opt);
    ~QwenModel();
    QwenModel(const QwenModel &) = delete;
    QwenModel &operator=(const QwenModel &) = delete;
    const QwenRuntimeConfig &config() const;
    // Resets all state (KV, conv rings, delta states, position).
    void reset();
    int position() const;
    // Prefills tokens (advances position); logits of the LAST token -> host [vocab] (optional out).
    void prefill(const int *tokens, size_t n, float *last_logits = nullptr);
    // One decode step (advances position by one); logits -> host [vocab] (optional out).
    void decode(int token, float *logits = nullptr);
    // Convenience: prefill + greedy generation of `n` tokens, returns generated ids.
    std::vector<int> generate(const int *prompt, size_t n_prompt, size_t n_new);
    // Mean negative log-likelihood of the given tokens (assumes position 0; resets first).
    double perplexity(const int *tokens, size_t n);

    // ---- serving API (QwenServeOptions::max_seqs > 0). Slots 0..max_seqs-1.
    int max_seqs() const;
    long kv_pages_total() const;
    long kv_pages_free() const;
    int page_tokens() const;
    int topk() const;  // candidates per row
    int seq_len(int slot) const;
    void seq_start(int slot);  // fresh sequence in slot (state reset, pages released)
    // Multimodal prompt of a freshly started slot (QWEN4_MM=1): the rows [start, start + n) of each span take their embeddings
    // from emb (bf16 [rows][hidden], row offset off) instead of the token embedding; pos3 = [n_prompt][3] M-RoPE positions of
    // the prompt tokens, delta = rope position offset of the tokens after the prompt. Call after seq_start, before any prefill.
    struct MmSpan { int start, n, off; };
    void mm_set(int slot, std::shared_ptr<const std::vector<uint16_t>> emb, const std::vector<MmSpan> &spans,
                const std::vector<int> &pos3, int delta);
    void seq_free(int slot);
    // Appends n tokens (chunked prefill). cand: topk() candidates of the last token (sorted). false:
    // not enough KV pages (nothing done).
    bool seq_prefill(int slot, const int *tokens, size_t n, QwenCand *cand);
    // Teacher-forced scoring prefill (fresh slot): cb(row0, nrows, logits[nrows][vocab]) for the logits of EVERY row,
    // <= 16 rows per call (row r: distribution of the token after position r). false: not enough KV pages.
    bool seq_score(int slot, const int *tokens, size_t n, const std::function<void(size_t, int, const float *)> &cb);
    // NVFP4 sweep mode (env QWEN_NVFP4_SIDE = sidecar dir): switch a (layer, tensor kind) between its fp8 weights and the
    // sidecar's NVFP4 weights. kind: 0 q 1 k 2 v 3 o | 4 delta qkv 5 z 6 out | 7 gate 8 up 9 down. false: no such tensor.
    bool fp4_set(int layer, int kind, bool on);
    // GPTQ calibration (non-TP): accumulate H = X^T X of the bf16 inputs of every linear group of layers [l0, l1) over the
    // prefill passes run until hess_dump(dir), which writes dir/h_L<layer>_<slot>.bin (int64 K, int64 tokens, fp32 [K][K]) and frees them.
    void hess_begin(int l0, int l1);
    void hess_dump(const std::string &dir);
    // One decode step for n sequences (token i appended to slots[i]); cand [n][topk()]. false: out
    // of KV pages (nothing done).
    bool decode_batch(const int *slots, const int *tokens, int n, QwenCand *cand);
    // Several sequences' prompt pieces in ONE forward pass (sum of n <= chunk()): shares the weight
    // reads among short prompts. cand: [number of parts with want][topk()], in order.
    struct PrefillPart {
        int slot;
        const int *tokens;
        size_t n;
        bool want;  // candidates of the piece's last token (the prompt's final piece)
        int next = -1;  // !want: the prompt token after the piece (MTP K/V of its last row)
    };
    bool prefill_multi(const std::vector<PrefillPart> &parts, QwenCand *cand);
    int chunk() const;
    // Copies sequence src (state + KV) into slot dst (benchmarks / prefix reuse).
    void seq_fork(int src, int dst);

    // ---- MTP speculative decoding (QwenServeOptions::mtp and an mtp.* head in the checkpoint).
    // Per sequence: last = newest sampled token (position seq_len, not in the KV yet), draft = MTP
    // guess for the token after it. Step: decode_verify (main model on [last, draft]) -> caller
    // accepts / rejects the draft from cand -> spec_accept -> mtp_draft for the next draft. decode_batch
    // stays usable (it keeps the MTP K/V complete), e.g. above a batch-size threshold.
    bool has_mtp() const;
    int mtp_seqs() const;  // max sequences per decode_verify
    // cand [2n][topk()]: row 2i = candidates after last (verifies drafts[i]), 2i+1 = after the draft.
    bool decode_verify(const int *slots, const int *tokens, const int *drafts, int n, QwenCand *cand);
    // k drafts per sequence (drafts [n][k], k <= 3): rows [last, d1..dk] in one pass; cand [n*(k+1)][topk()]
    // (row i*(k+1)+t = candidates after the t-th row, verifies drafts[i][t]). n <= verify_max(k).
    bool decode_verify(const int *slots, const int *tokens, const int *drafts, int n, int k, QwenCand *cand);
    int verify_max(int k) const;  // max sequences per decode_verify with k drafts (rows and snapshot entries)
    // accepted[i] (i over the last decode_verify's sequences): number of accepted drafts j (0..k);
    // commits last + the first j drafts.
    void spec_accept(const int *accepted);
    // cand [n][topk()]: MTP candidates for the token after last[i] (draft distribution, depth 1).
    bool mtp_draft(const int *slots, const int *last, int n, QwenCand *cand);
    // chained draft: candidates for the next draft depth (prev[i] = the draft token just chosen for
    // slots[i]); the MTP layer is applied again to its own output hidden (as vLLM for k > MTP layers).
    bool mtp_draft_more(const int *slots, const int *prev, int n, QwenCand *cand);

    // ---- mixed decode pass (prompt rows piggybacked on the decode step): one forward pass over the rows of
    // several sequences through the decode kernels (decode GEMMs, grouped decode attention, multi-row DeltaNet):
    //   decode: n = 1, k = 0, tokens[0] = newest token (as decode_batch; committed at once)
    //   verify: n = k + 1, tokens = [last, d1..dk] (as decode_verify; committed by spec_accept, in order)
    //   feed  : n prompt tokens appended (committed at once); want: candidates of the last row; next: the prompt
    //           token after the piece (-1: none / final piece) for the MTP K/V of the last row
    // Decode / verify rows give the same bits as decode_batch / decode_verify (row-invariant kernels); fed prompt
    // rows differ in rounding from the prefill path (decode GEMMs, decode attention). cand: per entry in
    // order, decode 1 row, verify k + 1 rows, feed with want 1 row. Total rows <= bmax(); false: out of KV
    // pages / context (nothing run).
    struct MixedSeq {
        int slot = 0;
        const int *tokens = nullptr;
        int n = 1, k = 0;
        bool feed = false, want = false;
        int next = -1;
    };
    bool decode_mixed(const std::vector<MixedSeq> &seqs, QwenCand *cand);
    int spare_entries() const;  // free spare DeltaNet state entries (verify snapshots)
    int bmax() const;           // max rows of one decode pass

    // ---- prefix cache support (QwenServeOptions::snap_entries > 0; docs/QWEN35_STATUS.md "Prefix cache"). The
    // serving prefill is split invariant (a row's result does not depend on where the prompt was cut),
    // so a sequence resumed from (KV pages of [0, p), DeltaNet state after p tokens) and prefilled from
    // p gives the same bits as a cold prefill.
    int snap_entries() const;
    size_t kv_page_bytes() const;  // one KV page (all KV layers incl. MTP) per GPU
    size_t snap_bytes() const;     // one DeltaNet snapshot (+ MTP hidden row) per GPU
    // slot's DeltaNet state after seq_len(slot) tokens (+ MTP hidden of the last position) -> GPU entry
    // (stream ordered: captures the state as of the work issued so far)
    void snap_save(int slot, int entry);
    void snap_load(int entry, int slot, int pos);  // entry -> slot (state of a sequence resumed at pos)
    std::vector<int> seq_pages(int slot) const;
    std::vector<int> seq_take_pages(int slot);  // detach the slot's KV pages (not freed), slot emptied
    // slot (started, state restored) := KV pages covering [0, len), seq_len = len; next_token: the
    // prompt token at len (MTP K/V of position len - 1 is rewritten with it; -1: none)
    void seq_resume(int slot, const std::vector<int> &pages, int len, int next_token);
    std::vector<int> pages_alloc(int n);  // from the pool (reclaim hook first); empty if short
    void pages_free(const std::vector<int> &pages);
    void set_reclaim(std::function<void(long)> f);  // called with the page deficit when the pool runs short
    // pinned host arena per GPU (allocated now, never grown): `pages` KV pages + `snaps` snapshots
    void host_reserve(size_t pages, size_t snaps);
    // async transfers on copy streams (ordered after the compute work issued so far); poll for completion
    uint64_t xfer_pages(bool save, const std::vector<int> &gpu, const std::vector<int> &host);
    uint64_t xfer_snap_save(int entry, int host);
    uint64_t xfer_snap_restore(int host, int slot, int pos);
    bool xfer_poll(uint64_t id, float *gpu_ms = nullptr);  // gpu_ms: slower GPU's start -> done
};

}  // namespace behemoth

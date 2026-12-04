# Qwen4-35B-A3B (`qwen4_moe`) - exact model math

Sources (all read in full, cross-checked): transformers main `models/qwen4_moe/modeling_qwen4_moe.py` (+ `masking_utils.py`,
`cache_utils.py`), vLLM `vllm/models/qwen4_exp/*` (incl. `amd/mtp.py`), SGLang `srt/models/qwen4_exp*.py`, llama.cpp
`src/models/qwen4exp.cpp` + `conversion/qwen4exp.py`, and the checkpoint `Qwen/Qwen4-35B-A3B-FP8` (config, safetensors
headers, a few small tensors).  Everything below is implemented in `runtime/tools/qwen4_ref.py` (CPU, fp32) and verified
against the HF modules by `runtime/tools/qwen4_ref_check.py` (see "Verification").  The MTP head is not implemented in
transformers (`_keys_to_ignore_on_load_unexpected = ^mtp.`); its semantics come from vLLM `mtp.py` and llama.cpp
`graph_mtp` (they agree) and are checked on real weights by draft acceptance.

## 1. Config (text part of `config.json`)

| field | value | note |
|---|---|---|
| layers | 40 = 10 x (3 DeltaNet + 1 QSA) | `layer_types[i]` = `full_attention` iff `(i+1) % 4 == 0`; full = QSA (HF renames to `indexed_attention`) |
| hidden / vocab | 2048 / 248320 | `lm_head` untied, bf16 |
| hyper-connection | `hc_count` 4 streams, `hc_lowrank` 256 | residual stream is 4 x 2048 = 8192 wide, **no `model.norm`** |
| DeltaNet | 16 QK heads, 32 V heads, head dim 128, conv 4 | `mamba_ssm_dtype` fp32; gated-norm gate = **sigmoid** (`output_gate_type`) |
| QSA attention | 16 Q / 2 KV heads, head_dim 256, rotary 0.25 (64 dims), theta 1e7 | q_proj emits (q, gate) per head, sigmoid output gate |
| QSA indexer | 4 query heads, 1 key head, dim 128, compress ratio 4, budget 2048 tokens = 512 groups | tensors under `self_attn.indexer` |
| MoE (every layer) | 256 routed, top-8, softmax-then-top-k, renormalised (`norm_topk_prob`), expert inter 512 + 1 shared (inter 512, sigmoid gate) | no router bias, no aux-free balancing term |
| PLE / n-gram | `ple_layer_ids=[2]` is **1-based -> layer index 1** (a DeltaNet layer); ngram_size 3, 8 heads per n-gram -> 16 heads, `ple_embed_dim` 2048 (128 per head), conv k=4 dilation 3, `seed` 1234 (HF default, not in config.json) | table = 160,003,584 rows x 128 |
| MTP | 1 hybrid layer (QSA + MoE), own indexer; `mtp_use_dedicated_embeddings=false` (shares embed + lm_head); rope theta 1e7 | tensors under `mtp.` |
| eos | `config.eos_token_id = 248044` (used by PLE hashing); `generation_config` stops on `[248046, 248044]` | `<|im_end|>` is 248046 |
| RoPE | `mrope_interleaved`, sections [11,11,10] | text only: the three position rows are identical -> plain NeoX partial rotary (rotate_half on the first 64 dims of 256) |

Norm conventions (verified on the real weights: the means are ~0, i.e. stored as `w-1`):
`Qwen4MoeTextRMSNorm`: `y = x * rsqrt(mean(x^2)+1e-6) * (1 + w)`, optionally over groups of 2048 (`group_size`) for the 8192-wide
tensors.  Applies to `hc_norm`, `q_norm`/`k_norm`, indexer `q/k_layernorm`, PLE `norm_key/query/conv`, MTP `pre_fc_norm_*`.
The only plain-`w` norm is the DeltaNet gated norm (`linear_attn.norm`, mean ~0.95).

## 2. Checkpoint layout and quantisation

Names: `model.language_model.layers.N.*`, `model.language_model.embed_tokens.weight`, `lm_head.weight`,
`model.language_model.hyper_connection_mixer.*`, `mtp.*`, `model.visual.*` (ViT, ignored).  64,361 tensors, 33 shards, 60.16 GB.

**Only the routed experts (and the n-gram table) are FP8.  Everything else is bf16** (the `modules_to_not_convert` list names all
attention, DeltaNet, shared-expert, router, indexer, hyper-connection, PLE projection, MTP projection tensors).

| tensor | dtype / shape | bytes |
|---|---|---|
| routed expert `mlp.experts.E.{gate,up}_proj.weight` | F8_E4M3 [512, 2048], `weight_scale_inv` F32 [4, 16] (128x128 blocks) | 256 x 3 x 1 MiB per layer = 0.80 GB/layer, 32.2 GB (+0.8 MTP) |
| `down_proj.weight` | F8_E4M3 [2048, 512], `weight_scale_inv` F32 [16, 4] | |
| FP8 dequant | `w = fp8 * weight_scale_inv[block]` (the "inv" scale is the multiplier) | |
| n-gram table | 128 shards `ple.ple_embedding.ngram_embedding.shard_i.weight` F8_E4M3 [1250028, 128] = rows `[i*1250028, (i+1)*1250028)` of the table; ONE global `ngram_embedding.weight_scale` BF16 [1] = 0.005127 (multiply) | 20.48 GB |
| `ple.ple_embedding.{layer_multipliers I64[3], ngram_heads_vocab_sizes I64[16], ngram_heads_offsets I64[16]}` | hash constants (verified equal to the formulas in section 6) | tiny |
| DeltaNet (30 layers) | `in_proj_qkv` [8192,2048], `in_proj_z` [4096,2048], `in_proj_b/a` [32,2048], `conv1d` [8192,1,4], `A_log`/`dt_bias` [32] (bf16), `norm` [128], `out_proj` [2048,4096] | all bf16 |
| QSA (10 layers) | `q_proj` [8192,2048] (=16 x (256 q + 256 gate), interleaved per head), `k_proj`/`v_proj` [512,2048], `o_proj` [2048,4096], `q_norm`/`k_norm` [256]; `indexer.index_qk_proj` [640,2048] (= 4x128 q then 1x128 k), `q_layernorm`/`k_layernorm` [128] | bf16 |
| MoE non-expert | `mlp.gate` [256,2048], `shared_expert.{gate,up}_proj` [512,2048], `down_proj` [2048,512], `shared_expert_gate` [1,2048] | bf16 |
| hyper-connection (x2 per layer + final mixer) | `hc_norm` [8192], `input_mix_weight_down` [256,8192], `input_mix_weight_up` [8192,256], `block_inject_weight` [4,8192] (absent in the final mixer) | bf16, 17 MB/layer |
| PLE (layer 1 only) | `key_proj` [8192,2048], `value_proj` [2048,2048], `norm_{key,query,conv}` [8192], `conv1d` [8192,1,4] | bf16 |
| MTP | `fc_embedding` [2048,2048], `fc_hidden` [2048,2048], `pre_fc_norm_embedding` [2048], `pre_fc_norm_hidden` [8192], `hyper_connection_mixer.*`, `layers.0.*` (a QSA layer + 256 FP8 experts) | |
| embed / lm_head | bf16 [248320, 2048] each, untied | 1.02 GB each |

Byte totals: experts 33.03 GB, n-gram 20.48 GB, everything else bf16 5.65 GB, vision 0.89 GB.

## 3. Forward pass

`x` is the hc-wide residual `[T, 4*2048]` (stream `s` = columns `s*2048 : (s+1)*2048`).

```
e   = embed_tokens[ids]                                  # [T,2048]
res = repeat(e, 4)                                        # 4 identical copies
for i in 0..39:
    if i == 1: res = res + PLE(res, ids)                  # section 6, added to every stream
    mixed, inj = HC_mix(res, attn_hyper_connection)       # section 4: [T,2048], [T,4]
    out = DeltaNet(mixed) | QSA(mixed)                    # sections 7 / 8
    res = res + out[:,None,:] * inj[:,:,None]             # per-stream scatter: HC_combine
    mixed, inj = HC_mix(res, mlp_hyper_connection)
    out = MoE(mixed)                                      # section 5
    res = res + out[:,None,:] * inj[:,:,None]
final = HC_mixer(res)                                     # no block_inject; this IS the output norm
logits = final @ lm_head^T
```

## 4. Hyper-connection (gated residual)

For a hc-wide tensor `r [T, 8192]` and the module's weights (`down` [256,8192], `up` [8192,256], `inject` [4,8192]):

```
xn      = RMSNorm_group2048(r; 1 + hc_norm)                   # [T,8192], per-stream RMS, per-feature gain
lo      = silu( (xn @ down^T) / 4 )                           # [T,256]   (the /hc_count is inside the silu)
gate    = sigmoid( lo @ up^T )                                # [T,8192]
mixed   = mean over the 4 streams of ( gate * xn )            # [T,2048]  -> block input
inj     = 2 * sigmoid( (xn @ inject^T) / 4 )                  # [T,4]     -> one scatter weight per stream (centred on 1)
```
Block output `y [T,2048]` is added back as `res += y[:,None,:] * inj[:,:,None]` (the un-normalised `r` is the residual, `xn`
is only used to compute `mixed` and `inj`).  The final mixer is the same without `inject`; its `hc_norm` gain is large
(1+w ~ 3.4 on average) because it replaces the missing `model.norm`.

Parallelism consequence: the residual is 4x wider but replicated on both TP ranks; only the block outputs `y` (partial sums
after `out_proj` / `o_proj` / MoE down) need an all-reduce, `[T,2048]`, i.e. the same 2 all-reduces per layer as a dense model.
The HC weights (17 MB/layer, 0.67 GB for the model, read per token) are not TP-shardable cheaply: the 8192-wide `xn` feeds
`down`/`inject` (K-split partial sums would need another reduction) -> replicate, or split the 4 streams' columns and reduce
the 260-wide (`down`+`inject`) result.  This is a decode-bandwidth cost the 27B did not have.

## 5. MoE block (every layer, input `mixed` [T,2048])

```
logits  = x @ gate^T                                  # [T,256]  (HF: bf16 matmul)
p       = softmax(float(logits)); (v, idx) = topk(p, 8); v = v / sum(v)      # renormalised over the 8
routed  = sum_k v_k * Down_e( silu(Gate_e x) * Up_e x ),  e = idx_k          # expert inter 512
shared  = sigmoid(x @ shared_expert_gate^T) * Down_s( silu(Gate_s x) * Up_s x )   # inter 512, gate is 1-dim per token
out     = routed + shared
```
No expert bias, no group-limited routing, no scaling factor (`routed_scaling_factor` = 1).  Router ties are not an issue in practice.

## 6. PLE (per-layer n-gram embedding), layer 1 only

Token-side (pure integer math, host-side in any implementation):

```
ng = 3, hpn = 8, eos = 248044
mult[j]      = 2 * (splitmix64((seed + 10007*ple_idx + 0x9E3779B97F4A7C15*(j+1)) mod 2^64) mod half) + 1
               half = max(1, ((2^63-1) // vocab_size) // 2),  ple_idx = 0, seed = 1234          -> layer_multipliers[3]
vocab[h]     = (h+1)-th prime after (10_000_000 - 1)   (h = 0..15; 10000019, 10000079, ...)       -> ngram_heads_vocab_sizes
offset[h]    = sum(vocab[:h])                                                                       -> ngram_heads_offsets
history      = [eos, eos] + tokens                       # eos-padded context
ctx_s(p)     = history[p - s] if (p - s >= 0 and p - segment_start(p) >= s) else eos     for s = 0,1,2
               segment_start(p) = 1 + (last position q < p with history[q] == eos), 0 if none
               (the token's own eos does not cut its own context; an eos in the past cuts everything at or before it)
for g in {2,3}:  mixed_g = XOR_{j<g} ( ctx_j * mult[j] )                 # int64, products never overflow
                 row[h]  = (mixed_g mod vocab[h]) + offset[h],  h in [(g-2)*8, (g-1)*8)
row ids -> 16 rows of the table, each [128] fp8 * 0.005127  ->  emb = concat of the 16 rows = [2048]  (head outer, dim inner)
```
All three constant tensors in the checkpoint equal these formulas exactly (checked on the real file).  `ple_idx` is the index
within `ple_layer_ids` (0), not the layer number.  Position of row r inside a shard: `shard = r // 1250028`, `row = r % 1250028`.

Layer-side (applied to the hc-wide residual at the **start** of layer 1, before its attention hyper-connection):
```
key   = RMSNorm_g2048(emb @ key_proj^T ; 1+norm_key)    -> [T,4,2048]        (key_proj: [8192,2048])
val   = emb @ value_proj^T                                -> [T,2048]          (shared by the 4 streams)
qry   = RMSNorm_g2048(res ; 1+norm_query)                -> [T,4,2048]        (res = hc-wide residual)
s     = sum_d(key*qry) / sqrt(2048)                       -> [T,4]  (per stream)
gate  = sigmoid( sign(s) * sqrt(max(|s|, 1e-6)) )
gv    = gate[...,None] * val[:,None,:]                    -> [T,4,2048]
cn    = SiLU( dilated_causal_depthwise_conv1d_k4_dil3( RMSNorm_g2048(flatten(gv); 1+norm_conv) ) )
res  += flatten(gv) + cn
```
Conv: `cn[t,c] = sum_{k=0..3} w[c,k] * normed[t - (3-k)*3, c]` with zero history -> a 9-token look-back per channel (8192 channels).

Decode state: the last 2 token ids (hashing context, eos-initialised) and the last 9 rows of `RMSNorm(flatten(gv))` (8192 x 9 x bf16 =
147 KB).  Prefix-cache / MTP-rollback consequences: the 9 normed rows are computed values (they depend on the residual through the gate), so they
are state like a conv ring: snapshot them with the DeltaNet states, and for MTP verify with k>1 keep them indexed by state entry
like the DeltaNet conv ring (a rejected row must not clobber the committed 9-token window).  The 2 token ids are cheap.

Memory: the table is 20.48 GB fp8 -> host RAM (pinned/mlock), gathered per token: 16 rows x 128 B = 2 KB/token.  A 2048-token prefill gather =
4 MB H2D.  The 2048-wide result feeds `key_proj` (GEMM [T,2048]x[2048,8192]) and `value_proj`.

## 7. Gated DeltaNet (30 layers)

Identical recurrence to Qwen3.5/3.8; the differences are head counts and the gate activation.
```
qkv = x @ in_proj_qkv^T [T,8192];  z = x @ in_proj_z^T [T,4096] -> [T,32,128];  b = x @ in_proj_b^T; a = x @ in_proj_a^T   # [T,32]
qkv = silu( depthwise_causal_conv1d_k4(qkv) )                         # zero history, no bias
q,k = qkv[:,:2048], qkv[:,2048:4096] -> [T,16,128];  v = qkv[:,4096:] -> [T,32,128]
q,k = repeat_interleave(q/k, 2, heads)          # K head h serves V heads 2h, 2h+1
beta = sigmoid(b);   g = -exp(A_log) * softplus(a + dt_bias)           # [T,32], fp32
q,k  = l2norm(q), l2norm(k)  with  l2norm(x) = x * rsqrt(sum(x^2) + 1e-6);   q *= 128^-0.5
S_t  = exp(g_t) * S_{t-1};   S_t += k_t (x) beta_t * (v_t - S_t^T k_t)  ;  o_t = S_t^T q_t        # S [32,128(k),128(v)] fp32
o    = RMSNorm_plain(o per head, weight [128], eps 1e-6) * sigmoid(z)      # gate = SIGMOID here (27B: silu)
out  = o.reshape(T,4096) @ out_proj^T
```
State per layer per sequence: S = 32x128x128 fp32 = 2.0 MB, conv ring 8192 x 3.  All 30 layers = 63 MB (+1.5 MB conv).

## 8. QSA layer (10 layers): indexer + sparse attention

Attention (input `x = mixed`):
```
qg = x @ q_proj^T -> [T,16,512];  q = qg[...,:256];  gate = qg[...,256:]  (interleaved per head)
k  = x @ k_proj^T -> [T,2,256]; v = x @ v_proj^T -> [T,2,256]
q  = RMSNorm(q; 1+q_norm);  k = RMSNorm(k; 1+k_norm)              # per head, dim 256
q,k = rope(pos, theta 1e7, first 64 dims, NeoX rotate_half)         # pos = absolute token index
o  = softmax_over_selected( q.k / sqrt(256) ) v;   GQA: Q head h uses KV head h // 8
o  = o * sigmoid(gate);   out = o @ o_proj^T
```
There is **no causal mask in the attention itself**: visibility is exactly the indexer selection below (which is causal by construction).

Indexer (input `x`, same `mixed`):
```
qk = x @ index_qk_proj^T -> q [T,4,128] (first 512), k [T,128] (last 128, one shared key head)
q  = rope(RMSNorm(q; 1+q_layernorm))          # rotary on the first 64 of 128 dims, same cos/sin as attention
raw k per token is NOT normalised and NOT rotated.
group g = tokens 4g..4g+3 ("block"), complete only when all 4 tokens exist.
K_g = rope_at_pos(4g)( RMSNorm( mean_{4 tokens} k ; 1+k_layernorm) )     # mean first (fp32), then norm, then rope at the group's FIRST position
score[t,g] = sum_{h<4} relu(q[t,h] . K_g) / sqrt(128)                    # no per-head weights
visible groups of query t:  g < (t+1)//4          (complete groups, causal)
top-512 groups by score (only visible ones; fewer visible -> all of them)
tail: the incomplete group, tokens (t+1)//4*4 .. t  (0..3 tokens) is ALWAYS attended, on top of the budget
attended tokens = union of the 4 tokens of every selected group + tail
```
Semantics worth knowing:
* **Dense below the budget**: all complete groups are selected while `(t+1)//4 <= 512`, i.e. for `t <= 2050` the attention is exactly
  dense causal.  Sparsity starts at position 2051 (513 complete groups, one dropped).  So v0 (no indexer) is exact for the
  first 2051 tokens; validate it up to that length.
* Quirk (identical in HF and vLLM): when `(t+1) % 4 == 0` the tail is empty and the current token is only attended if its own group
  is among the selected groups (always true in the dense region; beyond it the current token can be dropped).
* Ties / precision: scores are computed in fp32 in HF (`q.float() @ k.float()`); top-k tie-breaking is unspecified, so an
  implementation can only be compared on the selected *set* away from ties.
* Cache needed per QSA layer and sequence: K/V pages as usual (2 KV heads x 256 x K,V), plus the raw indexer keys of the open
  group (<=3 tokens + the current one, 128 dims) and one compressed key per complete group (128 dims bf16 = 64 B/token).
  HF additionally stores each group's start cos/sin (text: derived from the position).
* KV size: 2 x 2 x 256 = 1 KB/token/layer in fp8 -> 10 KB/token for 10 layers (1M tokens = 10 GB, 5 GB/GPU at TP2).

## 9. MTP head (1 layer; speculative draft)

Input at row p: trunk hc-wide residual `h_p` after layer 39 (**before** the final mixer, `[4, 2048]`) and the embedding of the *next* token
`t_{p+1}`.  Output predicts token `p+2`.
```
e   = fc_embedding( RMSNorm(embed[t_{p+1}]; 1+pre_fc_norm_embedding) )           # [2048]
hn  = RMSNorm_g2048(h_p; 1+pre_fc_norm_hidden)                                    # [4,2048]   (gain [8192])
r_s = e + fc_hidden( hn_s )          for s in 0..3                                # same e added to every stream
(= llama.cpp eh_proj([e ; hn_s]) with eh_proj = [fc_embedding | fc_hidden])
then ONE trunk-style layer on the 4-stream residual r:  HC_mix(attn_hc) -> QSA (own q/k/v/o, own indexer, own KV, position p) -> HC_combine ->
HC_mix(mlp_hc) -> MoE (own 256 experts + shared) -> HC_combine
final = mtp.hyper_connection_mixer(r);  logits = lm_head(final)                   # shared lm_head
```
For chained drafts the next step's `h` is this layer's 4-stream output `r` (pre-mixer), exactly as for the trunk.  The MTP head never reads PLE.
Optimisation seen in SGLang (`index_share_for_mtp_iteration`) and vLLM (`skip_topk`): for chained drafts (k>=2) the MTP layer may reuse the
selection of the previous MTP step instead of re-running its top-k (K/V and indexer-key cache updates still happen); only relevant beyond 2051
tokens (below that the selection is dense anyway).
Position convention: row p (token `t_{p+1}`, hidden `h_p`) is processed at RoPE position p and attends its own KV rows <= p (same as the
27B MTP convention in this runtime).  Draft acceptance on real text is the semantic check (section 11).

## 10. Differences from Qwen3.8-27B (the runtime's current model) - implementation checklist

| area | 27B | Qwen4-35B-A3B | work |
|---|---|---|---|
| residual | single stream, pre-norm RMS | 4 streams + HC mix/inject, no final norm | new fused kernels: HC mix (norm + 8192x256 GEMV + 256x8192 GEMV + mean) and combine; per-layer 2 of each |
| MLP | dense SwiGLU | 256-expert top-8 MoE + shared expert | router, expert-sorted grouped FP8 GEMM, shared expert, weighted combine |
| DeltaNet | 16 QK / 48 V, silu gate | 16 QK / 32 V, **sigmoid** gate, conv/proj bf16 | generalise V-head count and gate activation; no FP8 on these |
| attention | 24 q / 4 kv heads (partial rotary), dense | 16 q / 2 kv, head_dim 256, rotary 64, **indexer-selected sparse** | indexer + block top-k + gather attention (>2051 tokens); dense path first |
| quantisation | W8A8 everywhere | **bf16** attention/DeltaNet/shared/router/HC; FP8 only experts | bf16 GEMV/GEMM paths (the 27B fast path is FP8-weight-only) or quantise at load |
| embeddings | tied-ish dense | + PLE n-gram table 20 GB host, hashing, gather, conv state | host table, per-token gather, PLE kernel, state in snapshots |
| MTP | 1 dense layer, h post-final-norm | hybrid (QSA+MoE) layer, h = pre-mixer 4-stream | new head, 4-stream state |
| prefix-cache snapshot | 48 DeltaNet (ring+state) + MTP h row | 30 DeltaNet + PLE history/token ids + indexer open-group keys + MTP h (4x2048) | extend snapshot fields |

## 11. Verification status

* `qwen4_ref_check.py` (tiny random-weight HF `Qwen4MoeForCausalLM`, fp32, exported in the real checkpoint layout with per-expert FP8 128x128
  blocks, FP8 n-gram shards + global scale, hash constants and random MTP tensors; T=70, budget 16 tokens so the **sparse path is active**
  at ~25% visible, EOS tokens inside the sequence): per-layer residual stream, router top-k sets, final hidden, logits and the n-gram row ids
  agree with HF to ~1e-6 relative; the MTP layer + mixer agree with the HF decoder layer/mixer applied to the reference MTP input stream
  (4e-8 relative).  Mutating PLE, the tail, the sparse selection or the EOS id in the reference makes the check fail (the test is sensitive).
* Real-weights run: see docs/QWEN4_STATUS.md (teacher-forced NLL / ppl, MTP acceptance, per-layer dump).

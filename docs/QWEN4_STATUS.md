# Qwen4-35B-A3B status (branch qwen4-moe, worktree Behemoth-qtip-q4)

## Stage 0: reference + math (done)
- docs/QWEN4_MODEL_MATH.md: exact math, checkpoint layout, 27B delta checklist.
- runtime/tools/qwen4_ref.py: CPU fp32 reference reading the real checkpoint (FP8 expert / n-gram dequant on the fly), per-layer dump, MTP.
- runtime/tools/qwen4_ref_check.py: tiny random-weight HF `Qwen4MoeForCausalLM` vs reference, real checkpoint layout, sparse QSA active.
  Agreement ~1e-6 relative (layers, routers, final hidden, logits, n-gram ids); MTP layer vs HF layer 4e-8. Mutation tests (PLE, tail, dense, EOS) fail as they should.
- Real weights (Qwen4-35B-A3B-FP8, 179-token prose passage from the model README, all 40 layers, 13 s on 48 CPU threads):
  teacher-forced NLL 2.298 (ppl 9.96), top-1 accuracy 0.528; MTP draft acceptance vs trunk argmax 0.697 (top-1 vs true token 0.435).
  Plausible for a short technical passage; MTP acceptance in the expected range, so fc order / pre-mixer hidden / position convention look right.
  Dump: .229 /mnt/nvme/q4/ref_prose0.pt (res_out per layer, logits, mtp.logits); venv /mnt/nvme/q4/venv; sources /mnt/nvme/q4/ref.
- Caveat: one short passage; no HF run on real weights (random-weight HF check covers the math). Longer-text ppl and >2051-token (sparse) runs still to do.

#!/usr/bin/env python3
"""End-to-end quality of NVFP4 Qwen4-35B-A3B checkpoints against the FP8 checkpoint, on the CPU reference forward
(runtime/tools/qwen4_ref.py: fp32 math on the stored weights, the runtime's gold reference).

Every model runs the same token sequences teacher-forced; per sequence and candidate:
  kl_mean / kl_p50 / kl_p99 / kl_max   KL(P_fp8 || P_cand) over all positions (nats)
  top1_agree                           argmax agreement with the FP8 model
  nll_ref / nll                        teacher-forced NLL on the true next token
  res_rel[L]                           relative RMS error of the residual stream after layer L
  router_same[L]                       fraction of tokens whose top-k expert set equals the FP8 model's
  mtp_*                                (--mtp) the same for the MTP draft logits + greedy draft acceptance
Candidates: NAME=DIR (a checkpoint dir, NVFP4 `weight_packed` triples are dequantised on the fly), NAME=DIR@L (trunk experts
of layers < L from the FP8 model, the rest from DIR: a cumulative "NVFP4 from layer L up" path) or NAME=floor (the FP8 model
with bf16-rounded activations: a numerical noise floor for the metrics).

  qwen4_nvfp4_eval.py --ref-tools DIR --ref FP8DIR --cand nvfp4=DIR [--cand floor=floor] --ids a.i32 b.i32
                      [--max-tokens 1536] [--mtp] [--threads 16] --out res.json
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4_nvfp4_quant as Q


def make_model(R, path, round_bf16=False, base=None, lmin=0):
    """path: checkpoint dir. base + lmin: trunk experts of layers < lmin come from `base` (the FP8 dir) instead."""
    rx = Q.FAMILY_RE["experts"]

    class NCkpt(R.Ckpt):
        redirect = None

        def has(self, n):
            return n in self.map or (n.endswith(".weight") and n[:-7] + ".weight_packed" in self.map)

        def get(self, n):
            if self.redirect is not None:
                mm = rx.match(n)
                if mm and int(mm.group(1)) < lmin:
                    return self.redirect.get(n)
            if n not in self.map and n.endswith(".weight") and n[:-7] + ".weight_packed" in self.map:
                b = n[:-7]
                return Q.nvfp4_dequant(self.raw(b + ".weight_packed"), self.raw(b + ".weight_scale"), float(self.raw(b + ".weight_global_scale")))
            t = self.raw(n)
            if t.dtype == R.FP8 and t.dim() == 2 and t.shape[0] % 128 == 0 and t.shape[1] % 128 == 0 and (n + "_scale_inv") in self.map:
                return Q.dequant_fp8(t, self.raw(n + "_scale_inv"))  # same values as Ckpt.get, without repeat_interleave
            return super().get(n)

    m = R.Qwen4Ref(path, round_bf16=round_bf16)
    m.ck = NCkpt(path)
    m.ck.redirect = NCkpt(base) if base else None
    return m


def metrics(lr, lc, tgt):
    """lr, lc: logits [N, V] (ref, cand); tgt: true next token per row or None"""
    pr = torch.log_softmax(lr.double(), -1)
    pc = torch.log_softmax(lc.double(), -1)
    kl = (pr.exp() * (pr - pc)).sum(-1)
    o = dict(n=int(lr.shape[0]), kl_mean=float(kl.mean()), kl_p50=float(kl.median()), kl_p99=float(kl.quantile(0.99)),
             kl_max=float(kl.max()), top1_agree=float((lr.argmax(-1) == lc.argmax(-1)).double().mean()))
    if tgt is not None:
        o["nll_ref"] = float(-pr.gather(1, tgt[:, None]).mean())
        o["nll"] = float(-pc.gather(1, tgt[:, None]).mean())
        o["top1_acc_ref"] = float((lr.argmax(-1) == tgt).double().mean())
        o["top1_acc"] = float((lc.argmax(-1) == tgt).double().mean())
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-tools", required=True, help="dir with qwen4_ref.py")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", action="append", default=[])
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sys.path.insert(0, a.ref_tools)
    import qwen4_ref as R
    cands = [c.split("=", 1) for c in a.cand]
    res = {}
    for f in a.ids:
        ids = torch.from_numpy(np.fromfile(f, dtype=np.int32).astype(np.int64))[: a.max_tokens]
        T = ids.shape[0]
        name = os.path.basename(f)
        t0 = time.time()
        with torch.no_grad():
            ref = make_model(R, a.ref).forward(ids, mtp=a.mtp, verbose=False)
        NL = len([k for k in ref if k.endswith(".res_out")])
        res[name] = dict(tokens=T, ref_seconds=time.time() - t0, cands={})
        for cn, spec in cands:
            t1 = time.time()
            with torch.no_grad():
                if spec == "floor":
                    m = make_model(R, a.ref, round_bf16=True)
                elif "@" in spec:
                    m = make_model(R, spec.split("@")[0], base=a.ref, lmin=int(spec.split("@")[1]))
                else:
                    m = make_model(R, spec)
                cap = m.forward(ids, mtp=a.mtp, verbose=False)
            o = metrics(ref["logits"][:-1], cap["logits"][:-1], ids[1:])
            o["res_rel"] = [float(((cap[f"L{i}.res_out"] - ref[f"L{i}.res_out"]).pow(2).mean() / ref[f"L{i}.res_out"].pow(2).mean()).sqrt())
                            for i in range(NL)] if NL else []
            o["router_same"] = [float((cap[f"L{i}.router_idx"].sort(-1).values == ref[f"L{i}.router_idx"].sort(-1).values).all(-1).double().mean())
                                for i in range(NL)]
            if a.mtp and "mtp.logits" in cap:
                mo = metrics(ref["mtp.logits"][:-1], cap["mtp.logits"][:-1], ids[2:])
                o["mtp"] = mo
                # greedy draft acceptance: MTP row p (draft of token p+2) vs the same model's trunk argmax at p+1
                o["mtp_accept_ref"] = float((ref["mtp.logits"].argmax(-1) == ref["logits"][1:].argmax(-1)).double().mean())
                o["mtp_accept"] = float((cap["mtp.logits"].argmax(-1) == cap["logits"][1:].argmax(-1)).double().mean())
            o["seconds"] = time.time() - t1
            res[name]["cands"][cn] = o
            print(name, T, cn, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in o.items() if k not in ("res_rel", "mtp", "router_same")},
                  "res_rel_last %.4f" % (o["res_rel"][-1] if o["res_rel"] else float("nan")), flush=True)
            del cap, m
        json.dump(res, open(a.out, "w"))
        del ref


if __name__ == "__main__":
    main()

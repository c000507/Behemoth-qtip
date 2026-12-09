import json, os, sys, torch
from safetensors import safe_open
A, B = "/mnt/nvme/models/Qwen4-35B-A3B-FP8", "/mnt/nvme/models/Qwen4-35B-A3B-FP8-mtp2"
ia = json.load(open(A + "/model.safetensors.index.json"))["weight_map"]; ib = json.load(open(B + "/model.safetensors.index.json"))["weight_map"]
print("names equal:", set(ia) == set(ib), len(ia), "tensors;", "file map equal:", ia == ib)
mtp = [k for k in ia if k.startswith("mtp.")]; print("mtp tensors:", len(mtp))
def open_all(d, idx):
    fs = {}
    for f in set(idx.values()): fs[f] = safe_open(os.path.join(d, f), "pt")
    return fs
fa, fb = open_all(A, ia), open_all(B, ib)
diff_nonmtp = shape_bad = changed = nan = 0
for k in ia:
    sa, sb = fa[ia[k]].get_slice(k), fb[ib[k]].get_slice(k)
    if sa.get_shape() != sb.get_shape() or sa.get_dtype() != sb.get_dtype(): shape_bad += 1; print("SHAPE/DTYPE DIFF", k)
for k in mtp:
    ta, tb = fa[ia[k]].get_tensor(k), fb[ib[k]].get_tensor(k)
    if not torch.equal(ta.view(torch.uint8) if ta.dtype != torch.uint8 else ta, tb.view(torch.uint8) if tb.dtype != torch.uint8 else tb): changed += 1
    t = tb.float() if tb.dtype != torch.uint8 else tb.float()
    if tb.dtype in (torch.float8_e4m3fn,): t = tb.float()
    if not torch.isfinite(t).all(): nan += 1; print("NONFINITE", k)
print(f"mtp tensors changed {changed}/{len(mtp)}, shape/dtype diffs {shape_bad}, non-finite tensors {nan}")
# non-mtp tensors: compare a sample byte-equal (the user verified hashes; spot check)
import random
random.seed(1); smp = random.sample([k for k in ia if not k.startswith("mtp.")], 40)
for k in smp:
    a, b = fa[ia[k]].get_tensor(k), fb[ib[k]].get_tensor(k)
    if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)): diff_nonmtp += 1; print("NON-MTP DIFF", k)
print("non-mtp sample diffs:", diff_nonmtp, "of", len(smp))

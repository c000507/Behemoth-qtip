import sys, array, json, glob, re
sys.path.append("/mnt/nvme/nvfp4_test/venv/lib/python3.12/site-packages")
sys.path.insert(0, "/mnt/nvme/nvfp4_test/src/runtime/tools")
import qwen4_chat as q
import pyarrow.parquet as pq
md = "/mnt/nvme/models/Qwen4-35B-A3B-FP8"
tok = q.load_tokenizer(md)
T = lambda s: tok.tokenize_segment(s, allow_special=False)
out = "/mnt/nvme/nvfp4_test/tok/"
def save(name, ids):
    open(out + name + ".i32", "wb").write(array.array("i", ids).tobytes()); print(name, len(ids))
def body(p):
    s = open(p, encoding="utf-8").read()
    a = s.find("*** START"); a = s.find("\n", a) if a >= 0 else 0
    b = s.find("*** END"); return s[a:b if b > 0 else None]
pp = T(body("/mnt/nvme/nvfp4_test/ds/pg1342.txt"))
md_ = T(body("/mnt/nvme/nvfp4_test/ds/pg2701.txt"))
save("prose_pp8k", pp[1000:9192]); save("prose_pp32k", pp[20000:52768]); save("prose_moby64k", md_[5000:70536])
wt = "".join(pq.read_table("/mnt/nvme/nvfp4_test/ds/wikitext2_test.parquet").column("text").to_pylist())
w = T(wt); save("wiki_a8k", w[0:8192]); save("wiki_b8k", w[100000:108192])
src = "/mnt/nvme/nvfp4_test/src/runtime/"
cpp = T(open(src + "src/qwen_model.cpp").read()); save("code_cpp32k", cpp[0:32768])
py = T("\n\n".join(open(f).read() for f in sorted(glob.glob(src + "tools/*.py"))[:12])); save("code_py8k", py[0:8192])

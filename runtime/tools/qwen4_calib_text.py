#!/usr/bin/env python3
"""Step 1 of the calibration set (system python with pyarrow): raw text rows -> calib_text.jsonl ({"kind", "text"} or
{"kind": "chat", "messages"}). Sources are read-only; nothing leaves the machine."""
import json, sys, glob, random
import pyarrow.parquet as pq
out, n_wiki, n_pg, n_chat = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
random.seed(1234)
rows = []
t = pq.read_table(sorted(glob.glob("/mnt/evo/datasets/wikipedia-en/20231101.en/train-*.parquet"))[20], columns=["text"]).column("text").to_pylist()
random.shuffle(t)
buf, got = "", 0
for x in t:
    buf += x + "\n\n"
    if len(buf) > 12000:
        rows.append({"kind": "wiki", "text": buf}); buf = ""; got += 1
        if got >= n_wiki: break
pf = pq.ParquetFile(sorted(glob.glob("/mnt/evo/datasets/pg19/data/train-*.parquet"))[5])
t = pf.read_row_group(0, columns=["text"]).column("text").to_pylist()
random.shuffle(t)
for x in t[:n_pg]:
    a = random.randrange(max(1, len(x) - 14000)) if len(x) > 14000 else 0
    rows.append({"kind": "pg19", "text": x[a:a + 14000]})
got = 0
with open("/home/charles/train_data/train_cot_final.jsonl") as f:
    lines = [next(f) for _ in range(400)]
random.shuffle(lines)
for l in lines:
    m = json.loads(l)["messages"]
    if sum(len(str(x.get("content") or "")) for x in m) > 6000:
        rows.append({"kind": "chat", "messages": m}); got += 1
        if got >= n_chat: break
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(len(rows), "rows")

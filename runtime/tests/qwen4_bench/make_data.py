#!/usr/bin/env python3
"""Qwen4 bench data: token files (int32) for the qwen4_bench harness.

Two steps (pyarrow lives in the system python, the tokenizer in the q4 venv):
  python3 make_data.py extract OUT            # wikipedia / pg19 parquet -> OUT/raw_*.txt
  VENV/python make_data.py tokenize OUT MODEL  # raw text + chat prompts -> OUT/*.i32

Files written by tokenize:
  wiki16k.i32 pg19_40k.i32 code16k.i32         corpora for ppl / KLD (plain text, no chat template)
  mtp_<type><i>.i32                             chat prompts (thinking off) per type for MTP acceptance:
      code (write code), prose (essays), json (JSON answers), tool (agent turns with tool results),
      chat32k (a 32k-token document + a question)
  mixed<i>.i32 (16)                             distinct long prompts (1.5k-6k tokens) for MTP identity at B up to 16
"""
import array
import glob
import os
import sys


def extract(out):
    import pyarrow.parquet as pq
    os.makedirs(out, exist_ok=True)

    def take(pqfile, nchars):
        buf = []
        n = 0
        for b in pq.ParquetFile(pqfile).iter_batches(columns=["text"], batch_size=32):
            for t in b.column(0).to_pylist():
                buf.append(t)
                n += len(t)
                if n >= nchars:
                    return "\n\n".join(buf)
        return "\n\n".join(buf)
    wk = "/mnt/evo/datasets/wikipedia-en/20231101.en/train-00040-of-00041.parquet"
    pg = sorted(glob.glob("/mnt/evo/datasets/pg19/data/test-*.parquet"))[0]
    open(os.path.join(out, "raw_wiki.txt"), "w").write(take(wk, 400000))
    open(os.path.join(out, "raw_pg19.txt"), "w").write(take(pg, 1200000))
    print("extracted to", out)


def tokenize(out, model, srcroot):
    sys.path.insert(0, os.path.join(srcroot, "runtime", "tools"))
    import qwen4_chat as q
    tok = q.load_tokenizer(model)
    chat = q.Qwen4Chat(tok, model)

    def save(name, ids):
        open(os.path.join(out, name + ".i32"), "wb").write(array.array("i", ids).tobytes())
        print("%-14s %7d tokens" % (name, len(ids)))

    def text_ids(t):
        return tok.tokenize_segment(t, allow_special=False)

    def render(msgs, tools=None):
        ids, _ = chat.render(msgs, tools, enable_thinking=False)
        return ids

    wiki = open(os.path.join(out, "raw_wiki.txt")).read()
    pg = open(os.path.join(out, "raw_pg19.txt")).read()
    save("wiki16k", text_ids(wiki[:90000])[:16384])
    save("pg19_40k", text_ids(pg[:260000])[:40960])
    srcs = []
    for p in sorted(glob.glob(os.path.join(srcroot, "runtime", "src", "*.cpp")))[:6]:
        srcs.append("// file: %s\n" % os.path.basename(p) + open(p).read())
    code = "\n".join(srcs)
    save("code16k", text_ids(code[:80000])[:16384])

    sysmsg = {"role": "system", "content": "You are a helpful assistant."}
    tasks = {
        "code": ["Write a Python function that parses an ISO-8601 duration string (like P3DT4H5M) into seconds, with unit tests.",
                 "Implement a thread-safe LRU cache class in C++17 with get/put and a capacity limit. Include a short usage example.",
                 "Write a Rust function that merges k sorted vectors of i64 into one sorted vector using a binary heap.",
                 "Write a bash script that finds the 10 largest files under a directory, excluding .git, and prints human readable sizes."],
        "prose": ["Write a detailed essay about the history of the printing press and its effect on European society.",
                  "Write a short story about a lighthouse keeper who finds a message in a bottle.",
                  "Explain to a curious teenager how the immune system fights a viral infection.",
                  "Describe the water cycle and its role in shaping climate, in several paragraphs."],
        "json": ["Return a JSON array of 12 fictional employees with fields id, name, department, salary, start_date and skills (array). Only JSON.",
                 "Produce a JSON object describing a weekly meal plan: keys are weekday names, values are objects with breakfast, lunch, dinner. Only JSON.",
                 "Convert this to JSON with fields title, author, year, tags: 'Dune by Frank Herbert, 1965, science fiction, desert, politics'. Then give 10 more books in the same format as a JSON array. Only JSON.",
                 "Give a JSON schema-like object listing 15 HTTP status codes with code, name and a one-sentence description. Only JSON."],
    }
    for ty, lst in tasks.items():
        for i, t in enumerate(lst):
            save("mtp_%s%d" % (ty, i), render([sysmsg, {"role": "user", "content": t}]))
    # tool: agent turns (repo source as the tool result, the model must answer with a tool call or an edit)
    tools = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": r}}}
             for n, d, p, r in [
                 ("bash", "Run a shell command", {"command": {"type": "string"}}, ["command"]),
                 ("read", "Read a file", {"path": {"type": "string"}, "offset": {"type": "integer"}}, ["path"]),
                 ("write", "Write a file", {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
                 ("edit", "Replace text in a file", {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                  ["path", "old", "new"])]]
    srv = open(os.path.join(srcroot, "runtime", "tools", "qwen_openai_server.py")).read().splitlines()
    asks = ["Add a --log-level option to the server CLI and use it for the startup message. Make the edit with the edit tool.",
            "Add a --max-body-mb option that rejects larger request bodies with HTTP 413. Use the edit tool.",
            "Write a new file tests/test_health.py that checks GET /health returns 200, using the write tool.",
            "Find where the worker process is started and add an environment variable QWEN_TRACE=1 to its environment, using edit."]
    for i, a in enumerate(asks):
        lo = 60 + 70 * i
        body = "\n".join("%4d  %s" % (j + 1, l) for j, l in enumerate(srv[lo:lo + 120], lo))
        msgs = [{"role": "system", "content": "You are a coding agent working in /repo. Use the tools. Be concise."},
                {"role": "user", "content": a},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                                                                       "function": {"name": "read", "arguments": {"path": "runtime/tools/qwen_openai_server.py"}}}]},
                {"role": "tool", "tool_call_id": "c1", "content": body}]
        ids, _ = chat.render(msgs, tools, enable_thinking=False)
        save("mtp_tool%d" % i, ids)
    # chat32k: long document + question
    doc_ids = text_ids(pg[:400000])
    qs = ["Summarise the plot of the text above in about 150 words.", "List the main characters of the text above and describe each in one sentence."]
    for i, qq in enumerate(qs):
        off = 20000 * i
        doc = tok.decode(doc_ids[off:off + 31500]) if hasattr(tok, "decode") else pg[off * 4:off * 4 + 126000]
        save("mtp_chat32k%d" % i, render([sysmsg, {"role": "user", "content": doc + "\n\n" + qq}]))
    # mixed: 16 distinct long prompts (wiki / pg19 / code excerpts + an instruction), 1.5k .. 6k tokens
    srcs_txt = [wiki, pg, code]
    for i in range(16):
        s = srcs_txt[i % 3]
        n = 6000 + (i * 1733) % 18000  # characters
        off = (i * 7919 * 13) % max(1, len(s) - n - 1)
        inst = ["Continue the text.", "Summarise the text above.", "Explain what the code above does.", "Write three questions about the text above."][i % 4]
        save("mixed%d" % i, render([{"role": "user", "content": s[off:off + n] + "\n\n" + inst}]))


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(sys.argv[2])
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        tokenize(sys.argv[2], sys.argv[3], os.path.abspath(os.path.join(here, "..", "..", "..")))

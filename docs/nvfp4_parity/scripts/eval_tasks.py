#!/usr/bin/env python3
"""Task evals against an OpenAI-compatible qwen4 server. Writes per-item JSONL for paired comparison.
usage: eval_tasks.py --port P --out DIR [--tasks gsm8k,mmlu,arc,humaneval,ifeval,tool,needle,sampled,det] [--conc 16]
Non-thinking (reasoning_effort off) unless a task says otherwise; greedy = temperature 0.
"""
import argparse, json, os, re, random, subprocess, sys, tempfile, threading, time, gzip, string
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.append("/mnt/nvme/nvfp4_test/venv/lib/python3.12/site-packages")
DS = "/mnt/nvme/nvfp4_test/ds/"
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tasks", default="gsm8k,mmlu,arc,humaneval,ifeval,tool,sampled,needle")
ap.add_argument("--conc", type=int, default=16)
ap.add_argument("--tag", default="")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
URL = f"http://127.0.0.1:{args.port}/v1/chat/completions"


def chat(messages, max_tokens=512, temperature=0.0, top_p=1.0, effort="off", tools=None, seed=None, timeout=1800):
    body = {"model": "q", "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p}
    if temperature == 0:
        body["top_k"] = 1
    if effort is not None:
        body["reasoning_effort"] = effort
    if tools:
        body["tools"] = tools
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    for attempt in range(3):
        try:
            d = json.load(urllib.request.urlopen(req, timeout=timeout))
            break
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                return {"error": str(e)}
            time.sleep(2)
    m = d["choices"][0]["message"]
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "", "tool_calls": m.get("tool_calls"),
            "finish": d["choices"][0].get("finish_reason"), "usage": d.get("usage", {}), "dt": time.time() - t}


def run(name, items, fn):
    t0 = time.time()
    with ThreadPoolExecutor(args.conc) as ex:
        res = list(ex.map(fn, items))
    path = os.path.join(args.out, name + ".jsonl")
    with open(path, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    sc = [r["score"] for r in res if "score" in r]
    toks = sum(r.get("completion_tokens", 0) for r in res)
    print(f"{name}: n={len(res)} score={sum(sc) / max(1, len(sc)):.4f} ({time.time() - t0:.0f}s, {toks} completion tok)", flush=True)


def last_number(s):
    s = s.replace(",", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return m[-1] if m else None


def num_eq(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except Exception:  # noqa: BLE001
        return False


def t_gsm8k():
    rows = [json.loads(l) for l in open(DS + "test.jsonl")]
    items = [(i, r["question"], r["answer"].split("####")[-1].strip().replace(",", "")) for i, r in enumerate(rows)]

    def fn(it):
        i, q, gold = it
        r = chat([{"role": "user", "content": q + "\n\nSolve the problem step by step, then give the final answer on the last line as 'Answer: <number>'."}], max_tokens=1024)
        c = r.get("content", "")
        m = re.search(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", c)
        pred = m.group(1).replace(",", "") if m else last_number(c)
        return {"id": i, "pred": pred, "gold": gold, "score": int(num_eq(pred, gold)), "finish": r.get("finish"),
                "completion_tokens": r.get("usage", {}).get("completion_tokens", 0), "text": c[-400:]}
    run("gsm8k", items, fn)


def mc_prompt(q, choices, labels):
    return q + "\n\n" + "\n".join(f"{l}. {c}" for l, c in zip(labels, choices)) + "\n\nAnswer briefly. End your reply with a final line of the form 'Answer: <letter>'."


def mc_parse(c, labels):
    c = re.sub(r"[*_`#]", "", c).strip()
    m = re.findall(r"Answer:\s*\(?([A-J1-5])\b", c)
    if m:
        return m[-1]
    c = re.sub(r"^(?:answer|the answer is|option)\s*[:\-]?\s*", "", c, flags=re.I)
    m = re.match(r"^\(?([A-J])\b", c)
    if m:
        return m.group(1)
    m = re.match(r"^\(?([A-J1-5])\b", c)
    return m.group(1) if m else None


def t_mmlu():
    import pyarrow.parquet as pq
    t = pq.read_table(DS + "mmlu_test.parquet").to_pylist()
    rng = random.Random(1)
    idx = sorted(rng.sample(range(len(t)), 1500))
    items = [(i, t[i]) for i in idx]

    def fn(it):
        i, r = it
        L = "ABCD"
        r2 = chat([{"role": "user", "content": f"The following is a multiple choice question about {r['subject'].replace('_', ' ')}.\n\n" + mc_prompt(r["question"], r["choices"], L)}], max_tokens=768)
        p = mc_parse(r2.get("content", ""), L)
        g = L[r["answer"]]
        return {"id": i, "pred": p, "gold": g, "score": int(p == g), "raw": r2.get("content", "")[:40], "completion_tokens": r2.get("usage", {}).get("completion_tokens", 0)}
    run("mmlu", items, fn)


def t_arc():
    import pyarrow.parquet as pq
    t = pq.read_table(DS + "arc_c_test.parquet").to_pylist()
    items = list(enumerate(t))

    def fn(it):
        i, r = it
        labels = r["choices"]["label"]
        r2 = chat([{"role": "user", "content": mc_prompt(r["question"], r["choices"]["text"], labels)}], max_tokens=768)
        c = re.sub(r"[*_`#]", "", r2.get("content", "")).strip()
        c = re.sub(r"^(?:answer|the answer is|option)\s*[:\-]?\s*", "", c, flags=re.I)
        p = mc_parse(r2.get("content", ""), labels)
        return {"id": i, "pred": p, "gold": r["answerKey"], "score": int(p == r["answerKey"]), "raw": r2.get("content", "")[:40], "completion_tokens": r2.get("usage", {}).get("completion_tokens", 0)}
    run("arc", items, fn)


def sandbox_run(code, timeout=15):
    with tempfile.TemporaryDirectory(dir="/mnt/nvme/nvfp4_test/sandbox") as d:
        p = os.path.join(d, "t.py")
        open(p, "w").write(code)
        # userns (unshare -rn) is denied on this host: rlimits + timeout + temp cwd + empty env, no network isolation
        cmd = ["prlimit", "--as=4000000000", "--fsize=50000000", "nice", "-n", "15",
               "timeout", str(timeout), "python3", "-I", p]
        try:
            r = subprocess.run(cmd, cwd=d, capture_output=True, timeout=timeout + 5, env={"PATH": "/usr/bin:/bin", "HOME": d})
            return r.returncode == 0
        except Exception:  # noqa: BLE001
            return False


def t_humaneval():
    rows = [json.loads(l) for l in gzip.open(DS + "HumanEval.jsonl.gz", "rt")]
    items = list(enumerate(rows))

    def fn(it):
        i, r = it
        q = ("Complete the following Python function. Return the complete function (with any imports it needs) in a single ```python code block.\n\n```python\n"
             + r["prompt"] + "```")
        r2 = chat([{"role": "user", "content": q}], max_tokens=1024)
        c = r2.get("content", "")
        blocks = re.findall(r"```(?:python)?\n(.*?)```", c, re.S)
        code = blocks[0] if blocks else c
        if f"def {r['entry_point']}" not in code:
            code = r["prompt"] + code
        prog = code + "\n\n" + r["test"] + f"\n\ncheck({r['entry_point']})\n"
        ok = sandbox_run(prog)
        return {"id": i, "score": int(ok), "code": prog, "completion_tokens": r2.get("usage", {}).get("completion_tokens", 0), "finish": r2.get("finish")}
    run("humaneval", items, fn)


# ---- IFEval (subset of instruction types, strict-mode semantics re-implemented)
def _words(s):
    return re.findall(r"\b\w+\b", s)


def ifcheck(iid, kw, resp, prompt):
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    r = resp
    if iid == "punctuation:no_comma":
        return "," not in r
    if iid == "length_constraints:number_words":
        n = len(_words(r)); return n >= kw["num_words"] if kw["relation"] == "at least" else n < kw["num_words"]
    if iid == "length_constraints:number_sentences":
        n = len([s for s in re.split(r"(?<=[.!?])\s+", r.strip()) if s.strip()])
        return n >= kw["num_sentences"] if kw["relation"] == "at least" else n < kw["num_sentences"]
    if iid == "keywords:forbidden_words":
        return not any(re.search(r"\b" + re.escape(w) + r"\b", r, re.I) for w in kw["forbidden_words"])
    if iid == "detectable_format:number_highlighted_sections":
        n = len([h for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip()]) + len([h for h in re.findall(r"\*\*[^\n\*]*\*\*", r) if h.strip("*").strip()])
        return n >= kw["num_highlights"]
    if iid == "keywords:frequency":
        n = len(re.findall(r"\b" + re.escape(kw["keyword"]) + r"\b", r, re.I))
        return n >= kw["frequency"] if kw["relation"] == "at least" else n < kw["frequency"]
    if iid == "combination:repeat_prompt":
        return r.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower())
    if iid == "startend:quotation":
        s = r.strip(); return len(s) > 1 and s[0] == '"' and s[-1] == '"'
    if iid == "change_case:english_lowercase":
        return r == r.lower()
    if iid == "change_case:english_capital":
        return r == r.upper()
    if iid == "keywords:existence":
        return all(re.search(r"\b" + re.escape(k) + r"\b", r, re.I) for k in kw["keywords"])
    if iid == "detectable_format:title":
        return any(t.strip() for t in re.findall(r"<<([^\n]+)>>", r))
    if iid == "keywords:letter_frequency":
        n = r.lower().count(kw["letter"].lower())
        return n >= kw["let_frequency"] if kw["let_relation"] == "at least" else n < kw["let_frequency"]
    if iid == "detectable_format:number_bullet_lists":
        n = len(re.findall(r"^\s*\*[^\*].*$", r, re.M)) + len(re.findall(r"^\s*-.*$", r, re.M))
        return n == kw["num_bullets"]
    if iid == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", r)) >= kw["num_placeholders"]
    if iid == "length_constraints:number_paragraphs":
        ps = [p for p in re.split(r"\s?\*\*\*\s?", r) if p.strip()]
        return len(ps) == kw["num_paragraphs"]
    if iid == "startend:end_checker":
        return r.strip().strip("\"").lower().rstrip().endswith(kw["end_phrase"].strip().lower())
    if iid == "detectable_content:postscript":
        mk = kw["postscript_marker"].strip()
        pat = r"\s*p\.\s?p\.\s?s.*$" if mk.lower() == "p.p.s" else (r"\s*p\.\s?s\..*$" if mk.lower() == "p.s." else r"\s*" + re.escape(mk.lower()) + r".*$")
        return bool(re.findall(pat, r.lower(), re.M))
    if iid == "change_case:capital_word_frequency":
        n = len([w for w in _words(r) if w.isupper()])
        return n >= kw["capital_frequency"] if kw["capital_relation"] == "at least" else n < kw["capital_frequency"]
    if iid == "detectable_format:json_format":
        s = r.strip().removeprefix("```json").removeprefix("```Json").removeprefix("```JSON").removeprefix("```").removesuffix("```").strip()
        try:
            json.loads(s); return True
        except Exception:  # noqa: BLE001
            return False
    if iid == "detectable_format:multiple_sections":
        sp = kw["section_spliter"]
        return len(re.split(r"\s?" + re.escape(sp) + r"\s?\d+\s?", r)) - 1 >= kw["num_sections"]
    if iid == "detectable_format:constrained_response":
        return any(o in r for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if iid == "combination:two_responses":
        parts = [p for p in r.split("******")]
        return len(parts) == 2 and all(p.strip() for p in parts) and parts[0].strip() != parts[1].strip()
    if iid == "length_constraints:nth_paragraph_first_word":
        ps = [p for p in re.split(r"\n\n", r) if p.strip()]
        if len(ps) != kw["num_paragraphs"]:
            return False
        i = kw["nth_paragraph"] - 1
        if i >= len(ps):
            return False
        w = re.sub(r"[^\w]", "", ps[i].strip().split()[0]).lower() if ps[i].strip() else ""
        return w == kw["first_word"].lower()
    return None


def t_ifeval():
    rows = [json.loads(l) for l in open(DS + "ifeval.jsonl")]
    rows = [r for r in rows if all(ifcheck(i, k, "x", r["prompt"]) is not None for i, k in zip(r["instruction_id_list"], r["kwargs"]))]
    items = list(enumerate(rows))

    def fn(it):
        i, r = it
        r2 = chat([{"role": "user", "content": r["prompt"]}], max_tokens=1536)
        c = r2.get("content", "")
        oks = [bool(ifcheck(a, k, c, r["prompt"])) for a, k in zip(r["instruction_id_list"], r["kwargs"])]
        return {"id": r["key"], "score": int(all(oks)), "inst_ok": oks, "finish": r2.get("finish"),
                "completion_tokens": r2.get("usage", {}).get("completion_tokens", 0)}
    run("ifeval", items, fn)


TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": rq}}} for n, d, p, rq in [
    ("bash", "Run a shell command", {"command": {"type": "string"}}, ["command"]),
    ("read", "Read a file", {"path": {"type": "string"}, "offset": {"type": "integer"}}, ["path"]),
    ("write", "Write a file", {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    ("edit", "Replace text in a file", {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, ["path", "old", "new"]),
    ("grep", "Search files", {"pattern": {"type": "string"}, "path": {"type": "string"}}, ["pattern"])]]
REQ = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in TOOLS}


def tool_items():
    files = ["src/main.py", "README.md", "setup.cfg", "lib/util.c", "docs/api.md", "tests/test_io.py", "Makefile", "config/app.yaml"]
    syms = ["parse_args", "TODO", "load_config", "MAX_RETRIES", "def main", "import numpy", "class Server", "timeout"]
    out = []
    for i in range(40):
        f, s = files[i % 8], syms[(i * 3) % 8]
        out += [("read", f"Show me what is in {f}."),
                ("grep", f"Find every place where '{s}' appears in the repository."),
                ("bash", f"Run the command `ls -la {os.path.dirname(f) or '.'}` and tell me what you see." if i % 2 else f"How many lines does {f} have? Use a shell command to count."),
                ("write", f"Create a new file notes/n{i}.txt containing the single line 'checkpoint {i} reached'."),
                ("edit", f"In {f}, replace the text 'version = 1.{i}' with 'version = 1.{i + 1}'.")]
    return out


def t_tool():
    items = list(enumerate(tool_items()))
    sysm = {"role": "system", "content": "You are a coding agent working in /repo. Use the tools to inspect and modify files. Always act by calling a tool."}

    def fn(it):
        i, (want, q) = it
        r = chat([sysm, {"role": "user", "content": q}], max_tokens=512, tools=TOOLS)
        tc = r.get("tool_calls") or []
        valid = False; name = None
        if tc:
            name = tc[0]["function"]["name"]
            try:
                a = tc[0]["function"]["arguments"]
                a = json.loads(a) if isinstance(a, str) else a
                valid = name in REQ and isinstance(a, dict) and all(k in a for k in REQ[name])
            except Exception:  # noqa: BLE001
                valid = False
        return {"id": i, "want": want, "name": name, "called": int(bool(tc)), "valid": int(valid), "score": int(valid and name == want),
                "completion_tokens": r.get("usage", {}).get("completion_tokens", 0)}
    run("tool", items, fn)


PROMPTS_OPEN = ["Write a short story about a lighthouse keeper who finds a message in a bottle.",
                "Explain how a hash table works to a new programmer.",
                "Describe the water cycle in detail.",
                "Write a persuasive essay on why cities should plant more trees.",
                "Give a detailed travel itinerary for three days in Kyoto.",
                "Explain the causes of the French Revolution.",
                "Write a dialogue between a robot and a child about friendship.",
                "Describe how to bake sourdough bread from scratch.",
                "Explain the difference between TCP and UDP with examples.",
                "Write a poem about autumn in a city, then explain the imagery you used."]


def rep_stats(text):
    w = text.split()
    if len(w) < 40:
        return 0.0, False
    ng = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    distinct = len(set(ng)) / len(ng)
    tail = w[-120:]
    tg = [tuple(tail[i:i + 4]) for i in range(len(tail) - 3)]
    loop = len(tg) > 20 and len(set(tg)) / len(tg) < 0.5
    return distinct, loop


def t_sampled():
    items = [(i, PROMPTS_OPEN[i % 10], 1000 + i) for i in range(160)]

    def fn(it):
        i, p, seed = it
        r = chat([{"role": "user", "content": p}], max_tokens=900, temperature=0.7, top_p=0.95, effort="off", seed=seed)
        c = r.get("content", "")
        d, loop = rep_stats(c)
        bad = ("�" in c) or ("<think>" in c) or ("</think>" in c) or ("<|" in c)
        return {"id": i, "distinct4": d, "loop": int(loop), "malformed": int(bad), "finish": r.get("finish"),
                "score": int(not loop and not bad), "completion_tokens": r.get("usage", {}).get("completion_tokens", 0)}
    run("sampled", items, fn)

    items2 = [(i, PROMPTS_OPEN[i % 10], 5000 + i) for i in range(40)]

    def fn2(it):  # thinking on, sampled (production default sampling)
        i, p, seed = it
        r = chat([{"role": "user", "content": p}], max_tokens=3000, temperature=0.6, top_p=0.95, effort=None, seed=seed)
        c = r.get("content", "") + r.get("reasoning", "")
        d, loop = rep_stats(c)
        bad = ("�" in c) or ("<|" in c)
        return {"id": i, "distinct4": d, "loop": int(loop), "malformed": int(bad), "finish": r.get("finish"),
                "score": int(not loop and not bad and r.get("finish") == "stop"), "completion_tokens": r.get("usage", {}).get("completion_tokens", 0)}
    run("sampled_think", items2, fn2)


def t_needle():
    import sys as _s
    filler = open(DS + "pg2701.txt", encoding="utf-8").read().split("\n")
    items = []
    k = 0
    for chars in (30000, 120000, 240000):  # ~8k, ~32k, ~64k tokens
        for depth in (0.05, 0.25, 0.5, 0.75, 0.95):
            for rep in range(2):
                code = str(random.Random(k * 7 + 3).randint(10000000, 99999999)); k += 1
                items.append((k, chars, depth, code))

    def fn(it):
        k, chars, depth, code = it
        off = (k * 9973) % 5000
        out, n, i = [], 0, off
        while n < chars:
            l = filler[i % len(filler)]; i += 1; out.append(l); n += len(l) + 1
        out.insert(int(len(out) * depth), f"Note for the record: the magic number for the audit is {code}.")
        r = chat([{"role": "user", "content": "\n".join(out) + "\n\nWhat is the magic number for the audit? Answer with just the number."}], max_tokens=24)
        c = r.get("content", "")
        return {"id": k, "chars": chars, "depth": depth, "prompt_tokens": r.get("usage", {}).get("prompt_tokens", 0),
                "score": int(code in c), "dt": r.get("dt"), "finish": r.get("finish"), "err": r.get("error", "")[:200], "ans": c[:40], "completion_tokens": r.get("usage", {}).get("completion_tokens", 0)}
    old = args.conc
    args.conc = int(os.environ.get("NEEDLE_CONC", "4"))
    if os.environ.get("NEEDLE_ONLY64"):
        items = [it for it in items if it[1] == 240000]
    run("needle", items, fn)
    args.conc = old


def t_det():
    """repeatability: 64 GSM8K items, greedy, twice at concurrency 16 (different batch mixes), plus a prefix-cache pair."""
    rows = [json.loads(l) for l in open(DS + "test.jsonl")][:64]
    outs = []
    for rep in range(2):
        def fn(it):
            i, r = it
            x = chat([{"role": "user", "content": r["question"] + "\n\nSolve the problem step by step, then give the final answer on the last line as 'Answer: <number>'."}], max_tokens=1024)
            return x.get("content", "")
        with ThreadPoolExecutor(16 if rep == 0 else 5) as ex:
            outs.append(list(ex.map(fn, list(enumerate(rows)))))
    same = sum(a == b for a, b in zip(*outs))
    # prefix cache: long shared prefix, cold then warm
    filler = open(DS + "pg1342.txt", encoding="utf-8").read()[20000:60000]
    msgs = [{"role": "user", "content": filler + "\n\nSummarise the passage above in three sentences."}]
    a = chat(msgs, max_tokens=200); b = chat(msgs, max_tokens=200)
    res = {"greedy_identical": same, "n": len(rows), "prefix_same": int(a.get("content") == b.get("content")),
           "prefix_cold_s": a.get("dt"), "prefix_warm_s": b.get("dt"), "texts0": outs[0], "texts1": outs[1]}
    json.dump(res, open(os.path.join(args.out, "det.json"), "w"))
    print(f"det: greedy identical {same}/{len(rows)}, prefix-cache warm==cold {res['prefix_same']} (cold {a.get('dt'):.2f}s warm {b.get('dt'):.2f}s)", flush=True)


os.makedirs("/mnt/nvme/nvfp4_test/sandbox", exist_ok=True)
for t in args.tasks.split(","):
    globals()["t_" + t]()

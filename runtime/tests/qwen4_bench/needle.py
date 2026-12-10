#!/usr/bin/env python3
"""Needle in a haystack through the chat API (temperature 0, reasoning off): pg19 filler (data/raw_pg19.txt) of ~N tokens
with a magic-number sentence at depths 0.1 / 0.5 / 0.9.  usage: needle.py --port 8031 --data DIR --tokens 8000,32000,100000,180000
Prints 'needle N/M' at the end (summarize.py)."""
import argparse
import json
import os
import time
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8031)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokens", default="8000,32000,100000,180000")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    a = ap.parse_args()
    filler = open(os.path.join(a.data, "raw_pg19.txt")).read()
    ok = tot = 0
    for nt in [int(x) for x in a.tokens.split(",")]:
        chars = int(nt * 4.1)
        doc = (filler * (1 + chars // len(filler)))[:chars]
        for depth, code in ((0.1, "48151623"), (0.5, "90210731"), (0.9, "35813213")):
            k = doc.rfind("\n", 0, int(len(doc) * depth)) + 1
            d = doc[:k] + "Note for the record: the magic number for the audit is %s.\n" % code + doc[k:]
            body = json.dumps({"model": a.model, "messages": [{"role": "user", "content": d + "\n\nWhat is the magic number for the audit? Answer with just the number."}],
                               "max_tokens": 24, "temperature": 0, "reasoning_effort": "off"}).encode()
            t = time.time()
            try:
                r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % a.port, body,
                                                                            {"Content-Type": "application/json"}), timeout=1800))
                ans = (r["choices"][0]["message"]["content"] or "").strip()
                pt = r["usage"]["prompt_tokens"]
            except Exception as e:  # noqa: BLE001
                ans, pt = "ERR %r" % e, 0
            dt = time.time() - t
            good = code in ans
            ok += good
            tot += 1
            print("needle ctx %6d tokens depth %.1f: %-12s %s (%.1f s, %.0f prompt tok/s)" % (pt, depth, ans[:20], "OK" if good else "WRONG", dt, pt / dt),
                  flush=True)
    print("needle %d/%d" % (ok, tot), flush=True)


if __name__ == "__main__":
    main()

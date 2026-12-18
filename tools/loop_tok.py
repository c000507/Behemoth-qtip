#!/usr/bin/env python3
"""Tokenise prompt texts with Devstral's tokenizer (box side): loop_tok.py OUTDIR name:file:ntokens ...
Writes OUTDIR/name.json (token ids, BOS first, exactly ntokens long) and OUTDIR/name.txt (the decoded prompt)."""
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

TOK = "/home/ubuntu/work/b18/model/tokenizer.json"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
tk = Tokenizer.from_file(TOK)
for spec in sys.argv[2:]:
    name, fn, n = spec.split(":")
    ids = [1] + tk.encode(Path(fn).read_text(), add_special_tokens=False).ids
    assert len(ids) >= int(n), (name, len(ids))
    ids = ids[:int(n)]
    (out / f"{name}.json").write_text(json.dumps(ids))
    (out / f"{name}.txt").write_text(tk.decode(ids[1:], skip_special_tokens=False))
    print(name, len(ids), repr(tk.decode(ids[-12:])))

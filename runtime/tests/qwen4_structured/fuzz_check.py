import json, subprocess, sys, tempfile, os
sys.path.insert(0, os.path.dirname(__file__))
from schemas import SCHEMAS
import jsonschema
fz, tok = sys.argv[1], sys.argv[2]
bad = 0
for name, sch in SCHEMAS.items():
    rf = {"type":"json_schema","json_schema":{"name":name,"strict":True,"schema":sch}}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f: json.dump(rf, f)
    r = subprocess.run([fz, tok, f.name, "300", "7"], capture_output=True)
    ok = 0; n = 0
    trunc = 0
    for raw in r.stdout.split(b"\0")[:-1]:
        if raw[:1] == b"\x02": trunc += 1; continue
        n += 1
        line = raw[1:]
        try:
            jsonschema.validate(json.loads(line.decode("utf-8")), sch); ok += 1
        except Exception as e:
            if bad < 5: print("BAD", name, repr(line[:200]), str(e)[:100])
            bad += 1
    print(name, f"valid {ok}/{n} completed, {trunc} truncated", r.stderr.decode().strip().splitlines()[-1] if r.stderr.strip() else "")
print("TOTAL BAD", bad)

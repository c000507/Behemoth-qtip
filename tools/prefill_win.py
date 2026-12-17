#!/usr/bin/env python3
"""prefill_win.py PROFILE.json T0_US T1_US [engines]: instruction timeline window of a neuron-profile json export."""
import json, sys
j = json.load(open(sys.argv[1]))
lo, hi = float(sys.argv[2]) * 1e3, float(sys.argv[3]) * 1e3
GAPS = len(sys.argv) > 4 and sys.argv[4] == 'gaps'
ins = j['instruction']
t0 = min(i['timestamp'] for i in ins)
print('keys', sorted(ins[0].keys()))
rows = [i for i in ins if lo <= i['timestamp'] - t0 < hi]
rows.sort(key=lambda i: i['timestamp'])
for i in rows:
    eng = i.get('engine') or i.get('queue') or '?'
    print('%8.2f %7.2f %-8s %-26s %s' % ((i['timestamp'] - t0) / 1e3, i['duration'] / 1e3, str(eng)[:8], str(i.get('opcode'))[:26],
                                         str({k: i[k] for k in i if k in ('operands', 'semaphore_wait', 'wait', 'sem', 'src', 'dst') and i[k]})[:90]))

if len(sys.argv) > 4 and sys.argv[4] == 'gaps':
    pe = sorted([i for i in ins if i.get('opcode') in ('MATMUL', 'LDWEIGHTS')], key=lambda i: i['timestamp'])
    t = None
    out = []
    for i in pe:
        s, e = (i['timestamp'] - t0) / 1e3, (i['timestamp'] + i['duration'] - t0) / 1e3
        if t is not None and s - t > 1.0:
            out.append((s - t, t, s, str(i.get('operands'))[:70]))
        t = max(t or 0, e)
    print('PE gaps > 1us:', len(out), 'total', sum(o[0] for o in out))
    for g, a, b, op in sorted(out, key=lambda o: o[1]):
        print('  %7.1f..%7.1f gap %6.1f next: %s' % (a, b, g, op))

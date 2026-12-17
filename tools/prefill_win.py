#!/usr/bin/env python3
"""prefill_win.py PROFILE.json T0_US T1_US [engines]: instruction timeline window of a neuron-profile json export."""
import json, sys
j = json.load(open(sys.argv[1]))
lo, hi = float(sys.argv[2]) * 1e3, float(sys.argv[3]) * 1e3
ins = j['instruction']
t0 = min(i['timestamp'] for i in ins)
print('keys', sorted(ins[0].keys()))
rows = [i for i in ins if lo <= i['timestamp'] - t0 < hi]
rows.sort(key=lambda i: i['timestamp'])
for i in rows:
    eng = i.get('engine') or i.get('queue') or '?'
    print('%8.2f %7.2f %-8s %-26s %s' % ((i['timestamp'] - t0) / 1e3, i['duration'] / 1e3, str(eng)[:8], str(i.get('opcode'))[:26],
                                         str({k: i[k] for k in i if k in ('operands', 'semaphore_wait', 'wait', 'sem', 'src', 'dst') and i[k]})[:90]))

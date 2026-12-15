"""Join existing panels on their physical inputs, not on success, case number, or a string prefix."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
panel = H.parent/'2026-12-02-faraday-p2-probe/protocol.json'
evidence = H/'evidence.json'
archives = H.parent/'2026-12-13-capability-signal-blockage-xray'
parts = [archives,archives/'part2_receiver_coupling']
read = lambda p:json.loads(p.read_bytes())
tables = read(evidence)['panels']
batches = [read(p/'xray_graded_summary.json') for p in parts]
ref = [p['graded_120_panel_arms']['samecard_stock']['physics_p2_dollar_safe_audit'] for p in batches]
assert ref[0]==ref[1]
tables['cached_reference'] = dict(p2=ref[0]['kept_ids']+ref[0]['new_ids'])
columns = ['m','v','drop','loss','rise']
pairs = {}
for record in read(panel)['panel']:
    row = record['config']
    if row['tier'] not in ('A','B'):
        continue
    params = tuple(row[k] for k in columns)
    pair = pairs.setdefault(params, {})
    assert row['tier'] not in pair
    pair[row['tier']] = (row,record['arms']['base']['prompt'])
matches = []
for params, pair in pairs.items():
    if 'B' not in pair:
        continue
    (a,sa),(b,sb) = pair['A'],pair['B']
    scores = {name: [a['id'] in v['p2'],b['id'] in v['p2']] for name,v in tables.items()}
    matches.append(dict(parameters=params, ids=[a['id'],b['id']], nouns=[a['noun'],b['noun']],
        only_noun=sa.replace(a['noun'],b['noun'])==sb, exact=scores))
assert len(matches)==4
out=dict(parameters=columns,pairs=matches,sha256={k.name:hashlib.sha256(k.read_bytes()).hexdigest()
                                                for k in [panel,evidence]})
with (H/'pairs.json').open('x') as f:
    json.dump(out,f,indent=1)
print('Noun only', [p['only_noun'] for p in matches])
for k in tables:
    print(k, ' '.join(''.join('1' if bit else '0' for bit in p['exact'][k])for p in matches))

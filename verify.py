"""Recalculate the descriptive statistics from the archived CSVs. Requires Python 3.9+, no packages."""
from pathlib import Path
from collections import Counter
import csv, hashlib, statistics
root=Path(__file__).resolve().parent
def load(file):
    with open(file, encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
for spec in (root/'checksums.sha256').read_text(encoding='utf-8').splitlines():
    digest,rel=spec.split('  ',1)
    if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=digest:
        raise ValueError('Checksum mismatch: '+rel)
sample=load(root/'evidence_cases.csv')
repeats=list(root.glob('repeats_*_cases.csv'))
if len(repeats)!=2 or any(load(file)!=sample for file in repeats):
    raise ValueError('Recheck the repeated runs.')
print('The three runs agree on all',len(sample),'rows per run.')
for gamma in sorted({float(s['threshold']) for s in sample}):
    for group,n in [('InD_cases',31),('OoD_cases',8)]:
        rows=[s for s in sample if float(s['threshold'])==gamma and s['group']==group]
        if sorted(int(s['index']) for s in rows)!=list(range(n)):
            raise ValueError('Invalid index set.')
        counts=Counter()
        for s in rows:
            target=s['index'] if group=='InD_cases' else '5'
            got=s['returned_episode']
            label='flagged' if got=='' else 'correct' if got==target else 'wrong'
            if s['expected_episode']!=target or s['outcome']!=label:
                raise ValueError(s)
            counts[label]+=1
        print(f"{gamma:.2f} {group} correct={counts['correct']} wrong={counts['wrong']} flagged={counts['flagged']}")
t=load(root/'benchmark_latency.csv')
if sorted((int(s['round']),int(s['sample'])) for s in t)!=[(r,i) for r in range(1,6) for i in range(31)] or any(s['sample']!=s['returned_episode'] for s in t):
    raise ValueError('Unexpected timing record.')
v=sorted(int(s['latency_ns'])/1e6 for s in t)
x=(len(v)-1)*.95
i=int(x)
print(f"CPU n={len(v)} mean={statistics.mean(v):.2f} ms median={statistics.median(v):.2f} ms p95={v[i]+(v[i+1]-v[i])*(x-i):.2f} ms")
if sample!=load(root/'package_test_cases.csv'):
    raise ValueError('Package test results differ.')
timing=load(root/'package_test_latency.csv')
if sorted((int(s['round']),int(s['sample'])) for s in timing)!=[(r,i) for r in range(1,6) for i in range(31)] or any(s['sample']!=s['returned_episode'] for s in timing):
    raise ValueError('Unexpected package check timing record.')
u=sorted(int(s['latency_ns'])/1e6 for s in timing)
print(f"Package retest: matching CSV, n={len(u)} mean={statistics.mean(u):.2f} ms median={statistics.median(u):.2f} ms p95={u[i]+(u[i+1]-u[i])*(x-i):.2f} ms")

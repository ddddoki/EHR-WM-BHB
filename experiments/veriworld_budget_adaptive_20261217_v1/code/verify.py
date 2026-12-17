"""Check all benchmark rows and the exported rule from results/."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
def read(p):
    with Path(p).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def same(a,b):assert abs(float(a)-float(b))<1e-9,(a,b)
def k(r):return (r['policy'],int(r['budget']))
def vals(group,metric):
    return [float(r[metric]) for r in group]
B=[10,25,50,75]
data={}
for run in ('','support_','tail_'):
    for co in ('frozen','compact'):
        prefix=run+co
        rows=read(prefix+'_scores.csv');d={k(r):r for r in rows}
        assert len(rows)==len(d) and {r['reader'] for r in rows}=={co}
        data[prefix]=d
        primary={r['policy'] for r in rows if r['primary']=='1'}
        assert len(primary)==1
        s=next(iter(primary))
        for (rule,b),r in d.items():
            same(r['vs_V'],float(r['gain'])-float(d['V',b]['gain']))
            if run and (rule,b) in data[co]:
                for col in ['gain','lower','upper']:same(r[col],data[co][rule,b][col])
        for r in read(prefix+'_tests.csv'):
            b=int(r['budget'])
            same(r['paired'],float(d[s,b]['gain'])-float(r['gain_ref']))
            same(r['gain_ref'],d[r['best'],b]['gain'])
            group=r['reference']
            if group in ('paper','prior'):
                same(r['gain_ref'],max(float(v['gain']) for (rule,h),v in d.items() if b==h and (v['type']=='benchmark' or (group=='prior' and v['type']=='previous'))))
            assert sum(int(r['loo_'+m]) for m in ['better','worse','equal'])==30
        for r in read(prefix+'_summary.csv'):
            for b in B:same(r['b'+str(b)],d[r['policy'],b]['gain'])
            same(r['mean'],np.mean([float(r['b'+str(b)]) for b in B]))
    print('Validated',run or 'first stage')
for r in read('ceiling.csv'):
    b=int(r['budget'])
    same(r['adaptive'],data['support_frozen']['support',b]['gain'])
    same(r['diagnostic_max'],r['adaptive'])
for r in read('refit.csv'):
    same(r['gain'],data['support_frozen']['support',int(r['budget'])]['gain'])
assert json.loads(Path('inference_check.json').read_bytes())['all_rankings_identical']
root=Path('../..')
f=root/'veriworld_wm_20261217_v1/results/budget_runs.csv'
if f.exists():
    names={'SD':'IQR','short':'time_to_draw','EIG_max':'EIG-Cost'}
    counts=0
    for r in read(f):
        co={'outer':'frozen','matched':'compact'}.get(r['setting'])
        if co is None:continue
        z=data[co][names.get(r['method'],r['method']),int(r['budget'])]
        for col in ('gain','lower','upper'):same(r[col],z[col])
        counts+=1
    assert counts==84
    print('Historical benchmark matches',counts)
    for r in read(root/'veriworld_20261216_r3/results/metrics.csv'):
        if list(r.values())[0]=='outer' and list(r.values())[4] in ['G%d_residual'%b for b in B]:
            b=int(list(r.values())[4][1:3])
            for col,v in zip(('gain','lower','upper'),list(r.values())[5:8]):same(v,data['frozen']['residual',b][col])
    print('R3 verified')
if Path('SHA256.json').is_file():
    for key,digest in json.loads(Path('SHA256.json').read_bytes()).items():
        assert hashlib.sha256((Path('..')/key).read_bytes()).hexdigest()==digest,key
print('Passed')

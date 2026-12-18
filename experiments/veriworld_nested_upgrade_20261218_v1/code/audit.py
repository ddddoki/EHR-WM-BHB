"""Aggregate-only inter-stage checks. Run here or from the published code folder."""
import csv, json
from pathlib import Path
from math import isclose
d=Path(__file__).resolve().parent
out=d.parent/'results' if d.name=='code' else d
def load(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
def same(a,b):
    assert abs(float(a)-float(b))<1.e-10,(a,b)
B=[10,25,50,75]
controls='VeriWorld MTGP time_seconds direct_delta V MI static_r static_h IQR EHR Health CircuITS'.split()
best={};means={};count=0
for run in ['results','results2','results3','results4']:
    z={(r['policy'],int(r['budget'])):r for r in load(run+'/budgets.csv')}
    keys=sorted(set(m for m,_ in z))
    assert len(z)==4*len(keys)
    folds=load(run+'/folds.csv')
    locks=json.loads((out/run/'locks.json').read_bytes())
    assert sum(t['n'] for t in locks['locks'])==194
    for r in load(run+'/averages.csv'):
        same(r['equal_budget_mean'],sum(float(z[r['policy'],h]['gain']) for h in B)/4)
    for (m,h),r in z.items():
        f=[t for t in folds if t['policy']==m and int(t['budget'])==h]
        assert len(f)==5 and sum(int(t['patients']) for t in f)==132
        same(sum(float(t['gain'])*int(t['patients']) for t in f)/132,r['gain'])
        same(float(z['adaptive',h]['gain'])-float(r['gain']),r['adaptive_minus_policy'])
        count+=1
    for h in B:
        lead=max(controls,key=lambda k:float(z[k,h]['gain']))
        best[h]=lead
        if run=='results3':
            means[h]=z['joint',h]
        if run=='results4':
            for k in ['gain','low','high']:same(means[h][k],z['adaptive',h][k])
            assert float(z['adaptive',h]['gain'])>float(z[lead,h]['gain'])
    print(run,len(keys),'rows of policies, including controls')
for r in load('results4/weights.csv'):
    same(sum(float(r[k]) for k in ['outside','gp','calibrated_gp']),1.)
    assert min(float(r[k]) for k in ['outside','gp','calibrated_gp'])>=0
for r in load('deletions.csv'):
    if r['name']=='joint':
        for h in B:same(r['b'+str(h)],means[h]['gain'])
        print('Deletion counts',r['over_old_all'],r['win_all'])
print(count, 'weighted point estimates and paired differences verified')
print('Leaders',best)


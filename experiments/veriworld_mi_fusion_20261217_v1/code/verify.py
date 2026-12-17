"""Verify from the experiment's results directory against prior public aggregate files."""
import csv,json
import numpy as np
from pathlib import Path
def read(p):
    with Path(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
root=Path('../..')
ref=root/'veriworld_wm_20261217_v1/results'
R=read('bhb.csv')+read('markers.csv')+read('release.csv')
A={(r['setting'],r['rule'],r['budget']):r for r in R}
assert len(A)==len(R)==660
keys=['gain','lower','upper']
def values(r,ks=keys):return np.array([float(r[k]) for k in ks])
for r in R:
    s,k,b=r['setting'],r['rule'],r['budget']
    assert float(r['lower'])<=float(r['upper'])
    for base,pre in [('V','V'),('MI','MI')]:
        assert abs(float(r['gain'])-float(A[s,base,b]['gain'])-float(r['vs_'+pre]))<1e-12
        assert float(r[pre+'_low'])<=float(r[pre+'_high'])
    if b!='auc':assert 0<=float(r['swap_mass_vs_V'])<=min(int(b)/100,1-int(b)/100)+1e-9
    assert -1.0000001<=float(r['rank_corr_V'])<=1.0000001
checks=[]
for old in read(ref/'budget_runs.csv'):
    if old['setting'] not in ('outer','matched') or old['method'] not in ('V','MI'):continue
    s='BHB' if old['setting']=='outer' else 'BHB_compact'
    checks.append(abs(values(A[s,old['method'],old['budget']])-values(old)))
for old in read(root/'veriworld_20261216_r2/results/policy.csv'):
    if not old['task'].isdigit() or old['policy'] not in ('V','MI'):continue
    key=('marker_'+old['task'],old['policy'],str(round(float(old['budget'])*100)))
    checks.append(abs(values(A[key])-values(old,['gain','lower95','upper95'])))
for old in read(ref/'larger_tasks.csv'):
    if old['method'] not in ('VW','MI'):continue
    s='release_7' if old['marker']=='lactate' else 'release_8'
    checks.append(abs(values(A[s,'V' if old['method']=='VW' else 'MI',old['budget']])-values(old)))
print('Previous rows, max abs errors (estimate, lower, upper)',len(checks),np.max(checks,axis=0))
assert len(checks)==96 and np.max(checks)<1e-7
N=read('neighborhood.csv')
assert len(N)==140
for r in N:
    if r['budget'] in ('50','0-100'):
        a=A[r['setting'],r['rule'],'auc' if r['budget']=='0-100' else '50']
        assert np.max(abs(values(r)-values(a)))<1e-10
for r in read('leave_one_out.csv'):
    assert int(r['n'])==sum(int(r[k]) for k in ['positive','negative','tied'])==30
for k in ['maxrank','rank50','MI']:
    s=[r for r in R if r['setting'].startswith(('marker_','release_')) and r['rule']==k]
    for h in ['50','auc']:
        d=[float(r['vs_V']) for r in s if r['budget']==h]
        print(k,h,len(d),sum(u>1e-10 for u in d),'higher than V')
print("Aggregate checks passed")

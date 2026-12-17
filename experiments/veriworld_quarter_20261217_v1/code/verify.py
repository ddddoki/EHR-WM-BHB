"""Check public tables and earlier matched baselines. Run from results/."""
from pathlib import Path
import csv,hashlib,json,math
def read(p):
    with Path(p).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def same(x,y):assert abs(float(x)-float(y))<1.e-8,(x,y)
def key(file):
    return {(z['rule'],z['budget']):z for z in read(file+'.csv')}
m=key('comparison');a=key('alignment');b=key('budget_aware');c=key('compact')
assert (len(m),len(a),len(b),len(c))==(231,70,63,114)
for group in (m,a,b,c):
    for (rule,h),v in group.items():
        for k in ['IQR','V']:
            same(v['vs_'+k],float(v['gain'])-float(group[k,h]['gain']))
            assert float(v[k+'_low'])<=float(v[k+'_high'])
        assert float(v['lower'])<=float(v['upper'])
        if h=='mean20_25_30':
            same(v['gain'],sum(float(group[rule,j]['gain']) for j in ['20','25','30'])/3)
assert all(float(x['gain'])<=float(a['history_split','25']['gain'])+1e-12 for g in [m,a,b] for (_,h),x in g.items() if h=='25')
for r in read('diagnostics.csv'):
    same(float(r['size_gain'])+float(r['directional_residual']),r['realized_difference'])
    if r['setting']=='BHB':same(r['realized_difference'],m['IQR',r['budget']]['vs_V'])
for r in read('sensitivity.csv'):
    same(float(r['gain'])-float(r['ref_gain']),r['paired'])
    assert int(r['loo_pos'])+int(r['loo_neg'])+int(r['loo_tie'])==30
    if r['reader']=='frozen':
        z=a['history_split',r['budget']]
        for k in ('gain','lower','upper'):same(r[k],z[k])
        same(r['paired'],z['vs_'+r['comparator']])
    if r['reader']=='compact':same(r['ref_gain'],c[r['comparator'],r['budget']]['gain'])
for r in read('leave_one_out.csv'):
    assert int(r['positive'])+int(r['negative'])+int(r['tied'])==30
t=read('training.csv')
assert max(t,key=lambda r:float(r['selection_score']))['rule']==json.loads(Path('locked.json').read_bytes())['chosen']
print('Allocation, contrast, and sensitivity checks passed')
prior=Path('../../veriworld_wm_20261217_v1/results/budget_runs.csv')
if prior.exists():
    ren={'SD':'IQR','short':'time_to_draw','EIG_max':'EIG-Cost'}
    n=0
    for r in read(prior):
        if r['setting'] not in ('outer','matched'):continue
        tab=m if r['setting']=='outer' else c
        z=tab[ren.get(r['method'],r['method']),r['budget']]
        for k in ['gain','lower','upper']:same(r[k],z[k])
        n+=1
    print('Historical estimate and interval triples matched',n)
if Path('SHA256.json').exists():
    for key,hashval in json.loads(Path('SHA256.json').read_text(encoding='utf8')).items():
        assert hashlib.sha256((Path('..')/key).read_bytes()).hexdigest()==hashval,key
    print('Archive verified')

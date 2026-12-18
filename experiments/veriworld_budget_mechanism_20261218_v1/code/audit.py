"""Verify public results without access to clinical data."""
from pathlib import Path
import hashlib,json,csv,math,subprocess,sys,collections
d=Path(__file__).resolve().parent
root=d.parent/'results' if d.name=='code' else d
def read(name):
    with (root/(name+'.csv')).open() as fp:return list(csv.DictReader(fp))
def meta(name):return json.loads((root/(name+'.json')).read_bytes())
def eq(a,b):assert math.isclose(float(a),float(b),rel_tol=1.e-9,abs_tol=1.e-10),(a,b)
def key(r):return (r['mode'],r['family'],r['policy'],int(r['budget']))
locked=meta('mechanism');checks=meta('verify')
assert checks['locks']==hashlib.sha256((root/'mechanism.json').read_bytes()).hexdigest()
assert checks['resamples']==4000 and checks['checks']==112
for name in ['mechanism','extra_locks']:
    for fold in meta(name)['folds']:
        for group in ['two','four']:
            for m,ws in fold[group]['mixtures'].items():
                assert len(ws)==14
                for v in ws:
                    eq(sum(v),1)
                    assert min(v)>-1e-10
                if 'fixed' in m and m!='fixed_transition':assert all(v==ws[0] for v in ws)
B={key(z):z for z in read('budgets')}
assert len(B)==644==checks['points']
diag={key(z):z for z in read('cutoff')}
F=collections.defaultdict(list)
for r in read('folds'):F[key(r)].append(r)
for k,v in B.items():
    m,g,s,b=k;main='joint' if g=='four' else 'paper'
    A=F[k]
    assert len(A)==5 and sum(int(t['patients']) for t in A)==132
    eq(v['gain'],sum(float(t['gain'])*int(t['patients'])/132 for t in A))
    for field,ref in [('vs_fixed','best_fixed'),('vs_adaptive',main),('vs_soft_fixed','utility_fixed')]:
        eq(v[field],float(v['gain'])-float(B[m,g,ref,b]['gain']))
    cut=diag[k]
    eq(v['vs_fixed'],float(cut['positive_change'])+float(cut['loss_avoided']))
    eq(v['vs_fixed'],float(cut['local_net'])+float(cut['nonlocal_net']))
    assert 0<=float(cut['local_traded'])<=float(cut['traded'])+1e-11
grids={'main':locked['fit_budgets'],'all':locked['budgets']}
grids['extra']=[b for b in grids['all'] if b not in grids['main']]
for r in read('summary'):
    m,g,s=r['mode'],r['family'],r['policy']
    ix=grids[r['grid']]
    for name in ('gain','vs_fixed','vs_adaptive','vs_soft_fixed'):
        eq(sum(float(B[m,g,s,i][name]) for i in ix)/len(ix),r[name])
    assert int(r['folds_won'])+int(r['folds_lost'])+int(r['folds_tied'])==5
T={(int(r['source']),int(r['target'])):r for r in read('transfer')}
assert len(T)==196
for (i,j),r in T.items():
    eq(r['matched_minus_source'],float(B['window','four','joint',j]['gain'])-float(r['gain']))
    if i==j:eq(r['traded'],0)
for r in read('transfer_means'):
    ix=grids[r['grid']]
    eq(r['gain'],sum(float(T[int(r['source']),i]['gain']) for i in ix)/len(ix))
S={(r['mode'],r['family'],r['policy'],r['budget']):r for r in read('sensitivity')}
assert len(S)==320
for (mode,group,s,b),r in S.items():
    for field,ref in [('vs_dp_fixed','dp_fixed'),('vs_simple','simple_fixed'),('vs_adaptive','joint' if group=='four' else 'paper')]:
        eq(r[field],float(r['gain'])-float(S[mode,group,ref,b]['gain']))
    if b in ['all','main']:eq(r['gain'],sum(float(S[mode,group,s,str(i)]['gain']) for i in grids[b])/len(grids[b]))
    elif s in ['paper','joint','best_fixed']:eq(r['gain'],B[mode,group,s,int(b)]['gain'])
assert len(read('stability'))==598
assert len(read('synthetic'))==48
for r in read('synthetic'):
    assert float(r['max_identity_error'])<1.e-12 and float(r['expected_regret'])>=-1.e-12
    if r['rule']=='oracle' or r['profile']=='perfect':eq(r['expected_regret'],0.)
print('Verified 644 primary policy rows, 196 transfers, 320 sensitivity rows, 48 simulation rows.')
subprocess.run([sys.executable,str(d/'markers'/'marker_audit.py'),str(root/'markers')],check=True)

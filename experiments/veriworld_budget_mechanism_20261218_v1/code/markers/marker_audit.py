"""Validate paired aggregate identities using only safe summaries."""
import hashlib,csv,json,sys,math
from pathlib import Path
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
doc=json.loads((p/'marker_check.json').read_bytes())
assert hashlib.sha256((p/'marker_locks.json').read_bytes()).hexdigest()==doc['lock_hash']
locks=json.loads((p/'marker_locks.json').read_bytes())
assert len(locks)==16 and doc['max_abs_error']<1.e-8 and doc['paired_bootstraps']==4000
data={(int(r['task']),r['fit'],r['budget'],r['policy']):r for r in csv.DictReader((p/'marker_paired.csv').open())}
assert len(data)==720
budgets=['10','25','50','75']
def eq(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-10)
for L in locks:
    k,f=L['task'],L['fit']
    def row(b,n):return data[k,f,b,n]
    for name,weights in L['alpha'].items():
        assert all(0<=i<=1 for i in weights)
        if name in ('best_fixed','mean_gate','uniform','residual','history'):assert len(set(weights))==1
    for name in list(L['alpha'])+['direct_V']:
        eq(row('mean',name)['gain'],sum(float(row(b,name)['gain']) for b in budgets)/4)
        for b in [*budgets,'mean']:
            a=row(b,name)
            assert int(a['patients'])==L['n']
            for key,ref in [('vs_fixed','best_fixed'),('vs_V','direct_V'),('vs_support','support')]:
                eq(float(a['gain'])-float(row(b,ref)['gain']),a[key])
            if b!='mean' and name!='direct_V':
                for n,w in L['alpha'].items():
                    i=budgets.index(b)
                    if w[i]==L['alpha'][name][i]:eq(a['gain'],row(b,n)['gain'])
for f in ['oof','cal']:
    for name in ['support','utility','linear','mean_gate','uniform']:
        for grid in [budgets,['mean']]:
            rows=[r for (i,q,b,m),r in data.items() if q==f and m==name and b in grid]
            wins=sum(float(r['vs_fixed'])>1.e-10 for r in rows)
            losses=sum(float(r['vs_fixed'])< -1.e-10 for r in rows)
            high=sum(float(r['fixed_low'])>1.e-10 for r in rows)
            low=sum(float(r['fixed_high'])< -1.e-10 for r in rows)
            print(f,name,len(rows),'win/tie/loss',wins,len(rows)-wins-losses,losses,'positive/negative intervals',high,low)
print('Verified 720 rows and 16 locks.')

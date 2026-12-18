"""Local checks on aggregate data only."""
import math,hashlib,csv,json
from pathlib import Path
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return list(csv.DictReader(p.open(encoding='utf8')))
last={};digest=None
for folder in ['results','followup','membership']:
    p=root/folder
    a=json.loads((p/'locks.json').read_bytes());v=json.loads((p/'verified.json').read_bytes())
    assert v['locks']==sha(p/'locks.json') and all(sha(p/k)==h for k,h in v['hashes'].items())
    assert all(sha(root/k)==h for k,h in a['source'].items())
    if digest:assert a['initial']==digest
    digest=v['locks']
    assert v['checks']==495 and v['max_err']<1e-9 and v['max_budget_err']<1e-9
    assert v['patients']==132 and v['windows']==194 and v['replicates']==4000
    g={(r['allocation'],r['policy'],r['budget']):r for r in rows(p/'gains.csv')}
    assert len(g)==v['policies']*15 and len(a['policies'])==v['policies']
    for key,r in last.items():
        for val in ('gain','low','high','crps'):
            assert abs(float(g[key][val])-float(r[val]))<1e-10
    for (q,name,b),r in g.items():
        assert float(r['low'])<=float(r['high'])
        if b=='mean':
            assert abs(sum(float(g[q,name,t]['gain']) for t in ('10','25','50','75'))/4-float(r['gain']))<1e-10
    for r in rows(p/'paired.csv'):
        q,b=r['allocation'],r['budget']
        d=float(g[q,r['left'],b]['gain'])-float(g[q,r['right'],b]['gain'])
        assert abs(d-float(r['diff']))<1e-10
        assert float(r['low'])<=float(r['high']) and int(r['wins'])+int(r['losses'])<=5
    print(folder,len(g),'budget rows verified')
    last=g
x={r['policy']:r for r in rows(p/'calibration.csv')}
x.update(ensemble_mean=x['bagged_moments'],direct_sim=x['raw_V'])
for r in rows(p/'mse_pairs.csv'):
    assert abs(float(x[r['left']]['mse'])-float(x[r['right']]['mse'])-float(r['difference']))<1e-10
for r in rows(p/'deletions.csv'):
    assert sum(int(r[k]) for k in ('wins','losses','ties'))==132
    assert abs(float(g['patient','admission_full',r['budget']]['gain'])-float(g['patient',r['comparator'],r['budget']]['gain'])-float(r['full_minus_other']))<1e-10
print('MSE comparisons and 132 patient deletions verified')


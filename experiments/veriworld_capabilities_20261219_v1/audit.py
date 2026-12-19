"""Verify the combined table using aggregate files only (Python 3.10+)."""
from pathlib import Path
import csv, hashlib, json, math
root=Path(__file__).resolve().parent
results=root/'results'
prev=root.parent/'veriworld_selector_bench_20261219_v1'/'results'
def rows(p):
    with p.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def check(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1.e-10,abs_tol=1.e-11),(x,y)
meta=json.loads((results/'summary.json').read_bytes())
for path,h in meta['hashes'].items():
    f=(root if path.endswith('.py') else results)/path
    data=f.read_bytes()
    assert h in [hashlib.sha256(v).hexdigest() for v in (data,data.replace(b'\r\n',b'\n'),data.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'))]
assert meta['checked']==378 and meta['max_abs_error']<1e-9
assert max(meta['max_value_error'].values())==0
d=rows(results/'capabilities.csv')
cap={(r['scope'],r['policy'],r['metric']):float(r['estimate']) for r in d}
table=rows(results/'table.csv')
assert len(table)==12 and len(d)==len(cap)==105
g={(r['policy'],r['budget']):r for r in rows(prev/'gains.csv')}
gap={r['baseline']:float(r['vw_minus_baseline']) for r in rows(prev/'paired.csv') if r['budget']=='mean'}
assert set(r['policy'] for r in table)==set(gap)|{'VeriWorld'}
assert all(float(row['low'])<=float(row['high']) for row in d)
for row in table:
    p=row['policy']
    if ('reader',p,'gain') in cap:
        h=cap['reader',p,'hidden']
        r=cap['reader',p,'read']
        check(row['hidden_crps'],h)
        check(row['read_crps'],r)
        check(row['utilization_x1000'],1000*(h-r))
        check((h-r),cap['reader',p,'gain'])
    else:
        assert all(not row[k] for k in ['hidden_crps','read_crps','utilization_x1000'])
    for key in ('bias','mse'):check(row['shared_'+key],cap['shared',p,key])
    check(row['shared_bias'],cap['shared',p,'avg_value']-cap['reader','VeriWorld','gain'])
    for b in ['10','25','50','75']:
        check(row['retained_'+b+'_pct'],g[p,b]['retained_pct'])
        check(row['retained_'+b+'_pct'],100*(float(b)/100+float(g[p,b]['gain'])/cap['reader','VeriWorld','gain']))
    check(row['mean_gain_x1000'],1000*float(g[p,'mean']['gain']))
    check(row['gap_x1000'],1000*gap.get(p,0.0))
print('Checked 105 aggregate statistics, 12 methods and 108 table values.')

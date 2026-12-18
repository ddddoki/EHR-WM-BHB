"""Verify marker aggregates without access to any individual record."""
from pathlib import Path
import csv,hashlib,json,math
D=Path(__file__).resolve().parent/'markers'/'results'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(f):return list(csv.DictReader((D/f).open()))
ref=json.loads((D/'verified.json').read_text())
assert ref['bootstrap']==4000 and ref['checks']==480 and ref['max_prior_diff']<1e-9
assert all(sha(D/f)==v for f,v in ref['hashes'].items())
assert sha(D/'locks.json')==ref['locks_hash']
meta=json.loads((D/'locks.json').read_text())
n={4:16,7:3235,8:674,9:696,24:543,27:5958,28:2614,29:2718}
assert len(meta)==8 and {r['k']:r['n'] for r in meta}==n
for m in meta:
    assert len(m['theta'])==4
    for v in m['theta']:
        assert len(v)==4 and min(v)>=0 and abs(sum(v)-1)<1e-10
g=rows('gains.csv')
w=rows('diagnostics.csv')
a={(int(r['task']),r['policy'],r['budget']):r for r in g}
assert len(g)==len(a)==360 and len(w)==40
for r in g:
    k=int(r['task'])
    assert int(r['n'])==n[k] and float(r['low'])<=float(r['high']) and float(r['paired_low'])<=float(r['paired_high'])
    c=float(a[k,'four',r['budget']]['gain'])-float(r['gain'])
    assert abs(c-float(r['four_minus_policy']))<1e-10
    if r['budget']=='mean':
        assert abs(sum(float(a[k,r['policy'],b]['gain']) for b in ('10','25','50','75'))/4-float(r['gain']))<1e-10
for r in w:
    k=int(r['task'])
    b=float(r['budget'])/100 if r['budget']!='mean' else .4
    score,hide,show=map(float,[r['score'],r['hidden'],r['read']])
    assert all(math.isfinite(float(t)) for f,t in r.items() if f!='budget')
    assert abs(float(r['gap'])-(float(r['skipped'])-float(r['selected'])))<1e-10
    assert abs(float(r['vs_all'])-show+score)<1e-10
    assert abs(float(a[k,'four',r['budget']]['gain'])-((1-b)*hide+b*show-score))<1e-10
print('OK: 8 marker tasks, 360 utility rows, 40 reader diagnostics, 480 reference checks.')


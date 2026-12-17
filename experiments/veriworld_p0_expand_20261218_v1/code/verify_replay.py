"""Independent point checks of archived ranks, equal-weight budgets and paired replay."""
import csv, hashlib,json
from pathlib import Path
import numpy as np
from collections import Counter
r2=Path('../veriworld_20261216_r2')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=list(csv.DictReader(open('results.csv')))
assert len(rows)==16*4*11
lookup={(int(r['task']),r['fit'],int(r['budget']),r['metric']):r for r in rows}
assert len(lookup)==len(rows)
seen=0; worst=0;summary=[]
def allocation(x,b):
    n=len(x)
    t=np.sort(x)[::-1][int(b*n)]
    a=(x>t).astype(float)
    a[x==t]=(b*n-a.sum())/(x==t).sum()
    assert abs(a.mean()-b)<1e-11
    return a
for m in json.load(open('locked.json'))['tasks']:
    k=m['task'];s=m['fit'];d=Path(f'{s}_{k}_PRIVATE')
    assert sha(d/'selector.json')==m['sha256'] and sha(d/'rank.npz')==m['rank_sha']
    z=np.load(d/'rank.npz');test=np.load(r2/f'{k}_replay_PRIVATE.npz')
    hidden,read=test['hidden'],test['read']
    delta=hidden-read
    assert len(delta)==m['n'] and np.isfinite(delta).all()
    for j,h in enumerate((10,25,50,75)):
        b=h/100
        aa=allocation(z['VeriWorld'][j],b)
        scores=hidden-aa*delta
        rand=hidden-b*delta
        measures={nm:(rand-hidden+allocation(z[nm] if z[nm].ndim==1 else z[nm][j],b)*delta).mean() for nm in z.files}
        measures['vs_full']=(read-scores).mean()
        measures['selected_negative']=np.average(delta<0,weights=aa)
        measures['skipped_negative']=np.average(delta<0,weights=1-aa)
        measures['gap']=measures['skipped_negative']-measures['selected_negative']
        assert np.isclose(measures['VeriWorld'],(rand-scores).mean())
        for name,val in measures.items():
            row=lookup[k,s,h,name]
            diff=abs(float(row['estimate'])-val)
            worst=max(worst,diff);seen+=1
            assert diff<1e-9 and float(row['lower'])<=float(row['upper'])
            if name in z.files:assert abs(float(row['adaptive_minus_metric'])-measures['VeriWorld']+val)<1e-9
        summary.append([k,s,h,len(delta),m['n_fit'],m['rho'],m['alpha'][j],hidden.mean(),read.mean(),rand.mean(),scores.mean()])
with open('mean_scores.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('task fit budget n fit_n rho alpha hidden full random adaptive'.split())
    writer.writerows(summary)
built=sum(1 for f in ['oof6.log','oof7.log'] for l in Path(f).read_text().splitlines() if '"event": "frozen"' in l)
assert built==72
print('verified',seen,'max_error',worst,'models',built)

"""Stage anonymized arrays only in an authorized workspace. Input: path to project tmp."""
import gzip,pickle,sys
from pathlib import Path
import numpy as np
from collections import defaultdict, Counter
p=Path(sys.argv[1])
def read(name):
    with gzip.open(p/name,'rb') as f: return pickle.load(f)
tr=[r for r in read('bhb_five/cases_PRIVATE.pgz')[0] if r['task']=='B' and r['mode']=='natural' and r['arm']=='blind']
te=read('bhb_fixed_risk_five_20261204/outer-rows_PRIVATE.gz')['B']
keys,ys=read('bhb_equal_pool_holdout_20261204/endpoints_PRIVATE.gz')
for i,(row,key) in enumerate(zip(te,keys,strict=True)):
    assert all(row[k]==v for k,v in key.items())
    row['y']=ys[i]
ids=lambda rows:{r['pid'] for r in rows}
assert len(tr)==147 and len(ids(tr))==102 and len(te)==47 and len(ids(te))==30 and ids(tr).isdisjoint(ids(te))
rows=list(te)+tr
assert all(r['mode']=='natural' and r['arm']=='blind' and 0<r['ps']<=r['c']+1e-8 and r['c']<r['t']<=12 for r in rows)
pt,dr={},{}
pid=np.array([pt.setdefault(r['pid'],len(pt)) for r in rows])
draw=np.array([dr.setdefault((r['pid'],r['target']),len(dr)) for r in rows])
assert len(dr)==135 and len(set(draw[:47]))==31 and len(set(zip(pid,[r['win'] for r in rows])))==len(rows)
q=np.array([[r['t'],r['ps'],r['c']] for r in rows])/12
panel=np.array([r['px'] for r in rows]); y=np.array([r['y'] for r in rows])
ev=np.zeros((len(rows),48,3))
for i,r in enumerate(rows):
    es=[(j+1,v,t/72) for t,vs in r['seq'] for j,v in enumerate(vs) if v is not None]
    assert all(j!=2 and -1.001<=t<=0 for j,v,t in es)
    if es: ev[i,:min(48,len(es))]=es[-48:]
rng=np.random.default_rng(20261217)
fold=(rng.permutation(len(pt))%5)[pid]
assert all(len(set(fold[pid==j]))==1 for j in range(len(pt)))
w=np.array([1/(len(set(draw[pid==u])))/(draw==d).sum() for u,d in zip(pid,draw)])
assert np.allclose(np.bincount(pid,weights=w),1)
re=np.load(p/'veriworld_20261216_r1/reference_PRIVATE.npz')
assert np.allclose(w[:47]/30,re['w'])
assert np.array_equal(pid[:47,None]==pid[None,:47],re['pid'][:,None]==re['pid'][None,:])
ar=np.load(p/'bhb_fixed_risk_five_20261204/outer-B-input_PRIVATE.npz')
print('timing verified', np.allclose(q[:47],ar['q']), 'sizes',len(pt),len(dr),len(rows),np.bincount(fold).tolist())
assert np.allclose(q[:47],ar['q'])
np.savez_compressed('input_PRIVATE.npz',pid=pid,draw=draw,q=q,ev=ev,fold=fold,panel=panel,y=y,w=w)
acq=p/'bhb_recent_b3_20261207'
np.savez_compressed('other_PRIVATE.npz',ACTMED=np.load(acq/'actmed_PRIVATE.npz')['outer_score'],EIG_joint=np.load(acq/'eig_joint_out_PRIVATE.npz')['outer_score'])

"""Align report membership and patient folds to immutable pre-existing event tensors."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import gzip, json, pickle, sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'bhb_panel_replay_20261202'))
from replay import read_inputs, ANALYTES
src=Path('tmp/bhb_large_pretrain_20261204'); dest=Path('tmp')/HERE.name
def keys(name):
    with gzip.open(src/(name+'-keys_PRIVATE.gz'),'rb') as f:return pickle.load(f)
def main():
    dest.mkdir(exist_ok=True,parents=True);norm=json.loads((src/'cohort.json').read_text())
    mu,sd=np.array(norm['norm_mu']),np.array(norm['norm_sd'])
    rng=np.random.default_rng(20261204);pat=sorted({r['pid'] for r in keys('train-P')})
    bpat={r['pid'] for r in keys('train-B')};assign={}
    for group in ([p for p in pat if p in bpat],[p for p in pat if p not in bpat]):
        for i,p in enumerate(rng.permutation(group).tolist()):assign[p]=i%3
    for role,tasks in [('train','PAB'),('inner_validation','AB')]:
        windows,records=read_inputs(Path('tmp/bhb_replay_20261202/verified_fold'),role)
        wins={(w['patient_id'],w['cutoff']):w for w in windows}
        for task in tasks:
            name=role+'-'+task;rows=keys(name)
            with np.load(src/(name+'.npz')) as fi:d={k:fi[k] for k in fi.files}
            groups=np.zeros(d['x'].shape[:2],np.int16); draws=groups.copy()
            for i,r in enumerate(rows):
                w=wins[r['pid'],r['win']];c=datetime.fromisoformat(w['cutoff']);events=[]
                for key in w['history_record_ids']:
                    z=records[key];j=ANALYTES.index(z['analyte']);v=z['value']
                    if z['censoring'] or (j<2 and v<=0) or (j==1 and r['mode']=='mask'):continue
                    s=datetime.fromisoformat(z['sample_time']);t=datetime.fromisoformat(z['available_time'])
                    vv=((np.log(v) if j<2 else v)-mu[j])/sd[j]
                    events.append((((t-c).total_seconds()/3600,j+1,vv,(t-s).total_seconds()/3600),z['specimen_id'] or z['sample_time'],s))
                events.sort(key=lambda z:z[0]);mp={};ms={}
                if events:
                    x=np.asarray([z[0] for z in events]);x[:,0]/=72;x[:,3]=np.log1p(x[:,3])/4
                    np.testing.assert_allclose(x,d['x'][i,:len(x)],rtol=2e-5,atol=2e-6)
                for j,(_,g,t) in enumerate(events):
                    groups[i,j]=mp.setdefault(g,len(mp)+1);draws[i,j]=ms.setdefault(t,len(ms)+1)
            assert role=='train' or all(r['pid'] not in assign for r in rows)
            f=np.array([assign[r['pid']] if role=='train' else -1 for r in rows],np.int8)
            pp=np.array([pat.index(r['pid']) if role=='train' else -1 for r in rows],np.int16)
            np.savez_compressed(dest/(name+'-meta_PRIVATE.npz'),group=groups,draw=draws,fold=f,person=pp,
                                natural=np.array([r['mode']=='natural' for r in rows]),keep=np.array([r['mode']=='keep' for r in rows]))
            print(name,len(f),dict(Counter(f.tolist())),flush=True)
if __name__=='__main__':main()


"""Reporter for the two other biomarkers, using archived P0 within-task patient resamples."""
import csv,numpy as np
from pathlib import Path
from collections import defaultdict
def interval(x):
    a=np.concatenate(x)
    assert len(a)==4001 and np.isfinite(a).all()
    return [a[0],*np.quantile(a[1:],[.025,.975])]
def score(k):
    rng=np.random.default_rng(20261217+k)
    ref=np.load(f'../veriworld_p0_20261217_v1/{k}_replay_PRIVATE.npz')
    data={i:dict(np.load(f'large_{i}/{k}_replay_PRIVATE.npz')) for i in ['VW','EHR','Health']}
    for j in ('hidden','read','V'):
        print('rerun',k,j,np.max(np.abs(data['VW'][j]-ref[j])))
    assert max(abs(data['VW']['V']-ref['V']))<1e-6
    n=len(ref['delta']);assert n=={7:3235,8:674}[k]
    reader=ref['delta']
    scores={i:z['V'] for i,z in data.items()}
    scores.update(MI=ref['MI'],SD=ref['SD'],ridge=np.load(f'../veriworld_p0_20261217_v1/{k}_simple_PRIVATE.npy'))
    out=defaultdict(list)
    for i in range(0,4001,96):
        m=min(4001-i,96)
        W=rng.multinomial(n,np.full(n,1/n),size=m)/n
        if i==0:W[0]=1/n
        for key,z in data.items():
            assert np.allclose(z['delta'],z['hidden']-z['read'])
            out[key,'percent'].append(100*(W@z['delta'])/(W@z['hidden']))
        for key,v in scores.items():
            assert v.shape==(n,) and np.isfinite(v).all()
            ix=np.argsort(-v,kind='stable')
            s=np.r_[0,np.nonzero(np.diff(v[ix]))[0]+1]
            group=np.repeat(np.arange(len(s)),np.diff(np.r_[s,n]))
            w=W[:,ix];mass=np.add.reduceat(w,s,axis=1)
            gt=mass.cumsum(1)-mass
            for b in (.1,.25,.5,.75):
                frac=np.clip((b-gt)/np.maximum(mass,1.e-20),0,1)
                g=w*(frac[:,group]-b)
                assert abs(g.sum(1)).max()<1.e-11
                G=g@reader[ix]
                out[key,b].append(G)
                out[key,'vs',b].append(out['VW',b][-1]-G)
    rows=[]
    for key in scores:
        for b in (.1,.25,.5,.75):
            r=['lactate' if k==7 else 'magnesium',key,n,int(100*b),*interval(out[key,b]),*interval(out[key,'vs',b])]
            if key in data:
                r += [data[key][s].mean() for s in ('hidden','read')]+interval(out[key,'percent'])
            else:r+=['']*5
            if b==.5:print(key, np.round(r[4:10],6))
            rows.append(r)
    return rows
if __name__=='__main__':
    rows=score(7)+score(8)
    with open('larger_tasks.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('marker method patients budget gain lower upper V_minus_method paired_lower paired_upper blind read percent percent_lower percent_upper'.split())
        writer.writerows(rows)

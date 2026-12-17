"""Paired patient bootstrap for the strict R2 tasks (one row per patient)."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path('../veriworld_20261216_r2')
B=4000
budgets=(.1,.25,.5,.75)
out=[]
def compute(k,task):
    rng=np.random.default_rng(20261217+k)
    data={}
    for name,root in [('known',ROOT),('blind',Path('.'))]:
        with np.load(root/f'{k}_replay_PRIVATE.npz') as z:
            data[name]={key:z[key].astype(float) for key in ['V','MI','SD','hidden','read','delta','D']}
            if name=='known':data[name]['short']=z['short'].astype(float)
    data['blind']['ridge']=np.load(f'{k}_simple_PRIVATE.npy')
    n=len(data['blind']['V'])
    assert n=={7:3235,8:674}[k]
    order={}
    for name,z in data.items():
        assert all(v.shape==(n,) and np.isfinite(v).all() for v in z.values())
        assert np.max(abs(z['delta']-z['hidden']+z['read']))<1.e-12
        for key in ['V','MI','SD','short' if name=='known' else 'ridge']:
            ix=np.argsort(-z[key],kind='stable')
            starts=np.r_[0,np.nonzero(np.diff(z[key][ix]))[0]+1]
            group=np.repeat(np.arange(len(starts)),np.diff(np.r_[starts,n]))
            order[name,key]=(ix,starts,group)
    rows=defaultdict(list)
    for i in range(0,B+1,96):
        m=min(B+1-i,96)
        W=rng.multinomial(n,np.full(n,1/n),size=m)/n
        if i==0:W[0]=1/n
        def add(name,metric,x,b=''):
            rows[name,b,metric].append(x)
        def diff(metric,x,b=''):
            add('blind_minus_known',metric,x['blind']-x['known'],b)
        values={}
        for name,z in data.items():
            d=z['delta'];v=z['V'];D=z['D']
            values[name]=dict(hidden=W@z['hidden'],read=W@z['read'],delta=W@d,
                 percent=100*(W@d)/(W@z['hidden']),V=W@v,D=W@D,A=W@(v-D),B=W@(D-d),mse=W@((v-d)**2))
            for key,val in values[name].items():add(name,key,val)
        for key in values['known']:diff(key,{name:z[key] for name,z in values.items()})
        gs=defaultdict(dict)
        for (name,key),(ix,starts,group) in order.items():
            z=data[name]
            w=W[:,ix]
            mass=np.add.reduceat(w,starts,axis=1)
            before=mass.cumsum(1)-mass
            for b in budgets:
                frac=np.clip((b-before)/np.maximum(mass,1.e-20),0,1)
                g=w*(frac[:,group]-b)
                assert abs(g.sum(1)).max()<1.e-11
                G=g@z['delta'][ix]
                gs[name,b][key]=G
                add(name,'G_'+key,G,b)
                if key=='V':
                    ant=g@z['V'][ix];a=g@(z['V']-z['D'])[ix];c=g@(z['D']-z['delta'])[ix]
                    assert abs(ant-a-c-G).max()<1.e-12
                    add(name,'anticipated',ant,b);add(name,'cov_A',a,b);add(name,'cov_B',c,b)
                    if name=='known':
                        ref=g@data['blind']['delta'][ix]
                        gs['cross',b]['ref']=ref
                        add('blind_reader','G_known_V',ref,b)
        for b in budgets:
            blind=gs['blind',b]
            diff('G_V',{name:gs[name,b]['V'] for name in data},b)
            add('blind_reader','blind_V_minus_known_V',blind['V']-gs['cross',b]['ref'],b)
            for key in ['MI','SD','ridge']:add('blind_reader','V_minus_'+key,blind['V']-blind[key],b)
    for (name,b,key),items in rows.items():
        x=np.concatenate(items)
        assert len(x)==B+1 and np.isfinite(x).all()
        lo,hi=np.quantile(x[1:],[.025,.975])
        row=dict(task=task,n=n,comparison=name,budget=b,metric=key,estimate=x[0],lower=lo,upper=hi,resamples=B)
        out.append(row)
        if b==.5 and key in ['G_V','blind_V_minus_known_V']:print(row,flush=True)
        if b==.5 and key=='G_V' and name=='known':
            assert abs(x[0]-{7:-.000276136517,8:.00363586421}[k])<1.e-9
for k,t in [(7,'lactate'),(8,'magnesium')]:compute(k,t)
with open('timing.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
Path('stats.done').touch()

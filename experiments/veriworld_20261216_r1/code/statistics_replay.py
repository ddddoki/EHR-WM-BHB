import os,sys,time,json
from pathlib import Path
import numpy as np
os.umask(0o077)
t=time.monotonic()
train=dict(np.load('train_align_PRIVATE.npz'))
def cut(x,w):
    s=np.argsort(x)
    return x[s][np.searchsorted(w[s].cumsum(),[1/3,2/3])]
cuts={key:cut(train[key],train['w']) for key in ('V','density','entropy','h','ell')}
def ci(a):
    v=a[1:];v=v[np.isfinite(v)]
    return [float(a[0]) if np.isfinite(a[0]) else None,*(list(np.percentile(v,[2.5,97.5])) if len(v) else [None,None]),len(v)]
def norm(w):
    return w/np.where(w.sum(1,keepdims=True)>0,w.sum(1,keepdims=True),np.nan)
def masses(s,W):
    g=s[:,:,None]-s[:,None,:]
    return ((g<0)*W[:,None,:]).sum(2),((g==0)*W[:,None,:]).sum(2)
def revision(s,ev,W):
    gt,eq=masses(s,W)
    r=1-gt-.5*eq
    a=.5*np.maximum(1-abs(r-.5)/.15,0)
    return np.where(a>0,np.clip(r+a*(ev-r),.35+1e-10,.65-1e-10),r)
def main(sp):
    z=dict(np.load(sp+'_locked_PRIVATE.npz'))
    pid=z['pid'].astype(int);n=len(set(pid))
    rng=np.random.default_rng(20261204)
    mult=np.vstack([np.ones(n)]+[np.bincount(row,minlength=n) for row in rng.integers(n,size=(4000,n))])
    W=mult[:,pid]*z['w']
    assert np.allclose(W.sum(1),1.)
    V,D=z['V'],z['D'];Y=z['blind']-z['read']
    A=V-D;B=D-Y
    mat=np.column_stack((V,D,Y,A,B,A+B))
    names=['V','D','delta','A','B','total_gap']
    S={}
    def summarize(mask):
        ww=norm(W*mask)
        est=ww@mat
        return dict(people=len(set(pid[mask])),windows=int(mask.sum()),mass=float(W[0]@mask),**{k:ci(v) for k,v in zip(names,est.T)})
    S['overall']=summarize(pid>=0)
    S['overall'].update(hidden=ci(W@z['blind']),read=ci(W@z['read']),pct=ci(100*(W@Y)/(W@z['blind'])))
    slope=(W@(V*Y)-(W@Y)*(W@V))/(W@(V*V)-(W@V)**2)
    S['overall'].update(slope=ci(slope),intercept=ci(W@Y-slope*(W@V)))
    S['checks']={k:float(abs(z[k]-z[k2]).max()) for k,k2 in [('V','V1024'),('MI','MI512'),('D','D192')]}
    S['cuts']={k:v.tolist() for k,v in cuts.items()}
    groups={k:np.searchsorted(cuts[k],z[k],side='left') for k in cuts}
    for k in groups:
        S[k+'_strata']=[summarize(groups[k]==i) for i in range(3)]
    C={}
    for k,lo,hi in [('density',0,2),('entropy',2,0),('V',2,0),('ell',0,2)]:
        contrasts=[];wt=[]
        for j in (range(3) if k=='ell' else [0]):
            mask=groups['h']==j if k=='ell' else pid>=0
            l=(groups[k]==lo)&mask;r=(groups[k]==hi)&mask
            if not (l.any() and r.any()): continue
            contrasts.append((norm(W*l)-norm(W*r))@mat);wt.append(W[0]@mask)
        C[k]=dict(horizon_mass=sum(wt),strata=len(wt))
        if wt:
            C[k].update({a:ci(x) for a,x in zip(names,np.average(contrasts,axis=0,weights=wt).T)})
    S['contrasts']=C
    keys=['policy','V','V1024','MI','MI512','iqr','timing','history_time','short_interval','noV','MTGP','EDDI','OracleImitator','EIG-Cost']
    policies={k:z[k][None,:] for k in keys if k in z}
    policies['full']=revision(policies['policy'],z['evidence'],W)
    policies['noV_revised']=revision(policies['noV'],z['evidence'],W)
    T={str(b):{} for b in (.1,.25,.5,.75)}
    for k,s in policies.items():
        gt,eq=masses(s,W)
        for b in (.1,.25,.5,.75):
            alloc=W*np.clip((b-gt)/np.maximum(eq,1.e-20),0,1)
            assert np.max(abs(alloc.sum(1)-b))<1e-11
            val=(alloc-b*W)@mat
            assert np.max(abs(val[:,0]-val[:,2]-val[:,3]-val[:,4]))<1e-12
            T[str(b)][k]=val
    S['budgets']={}
    for b,res in T.items():
        stats={k:dict(predicted=ci(x[:,0]),G=ci(x[:,2]),covA=ci(x[:,3]),covB=ci(x[:,4]),full_minus=ci(res['full'][:,2]-x[:,2])) for k,x in res.items()}
        stats['V_minus_MI']=ci(res['V'][:,2]-res['MI'][:,2])
        S['budgets'][b]=stats
    half=S['budgets']['0.5']
    if sp=='outer':
        assert abs(half['full']['G'][0]-.08392799889684585)<1e-7 and abs(half['MTGP']['G'][0]-.076582725418879)<1e-7
    print(sp,'overall', {k:round(S['overall'][k][0],5) for k in names+['slope','pct']},flush=True)
    print('G', {k:round(v['G'][0],6) for k,v in half.items() if k!='V_minus_MI'},flush=True)
    print('full',half['full']['G'],'V-MI',half['V_minus_MI'],flush=True)
    Path(sp+'_summary.json').write_text(json.dumps(S,indent=2,allow_nan=False))
for sp in ['outer','dev']: main(sp)
print('finished',time.monotonic()-t)

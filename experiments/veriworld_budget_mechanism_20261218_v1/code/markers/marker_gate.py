"""Paired, matched two-branch gate replays on saved non-BHB tasks."""
import sys,os,time,csv,json,hashlib
from pathlib import Path
import numpy as np
import torch
os.umask(0o077)
root=Path.cwd().parent.parent
prior=root/'veriworld_p0_expand_20261218_v1'
src=root/'veriworld_20261216_r2'
for folder in ('veriworld_budget_adaptive_20261217_v1','veriworld_quarter_20261217_v1','veriworld_mi_fusion_20261217_v1'):
    sys.path.insert(0,str(root/folder))
from train import linefit,vec,X1,X2,channels,td,ints,frac,grouped,weights,gradients,H
start=time.monotonic()
def log(*args):print(round(time.monotonic()-start,2),*args,flush=True)
def arrays(f):
    with np.load(f) as x:return {k:td(v) for k,v in x.items()}
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,head,rows):
    with open(name+'.csv','w',newline='') as fp:
        f=csv.writer(fp,lineterminator='\n');f.writerow(head.split());f.writerows(rows)
def crossfit(k,fit):
    if fit=='oof':
        x=arrays(prior/f'{k}_oof_PRIVATE.npz')
        d=x.pop('blind')-x.pop('read')
    else:
        x=arrays(prior/f'dev{k}_x_PRIVATE.npz')
        d=arrays(src/f'dev{k}_replay_PRIVATE.npz')['delta']
    n=len(d)
    # Existing training cache concatenates three held-out reader folds in order.
    # For the sensitivity fit, use a fixed random partition of calibration patients.
    fold=ints(np.repeat(np.arange(3),np.bincount(np.arange(n)%3))) if fit=='oof' else ints(np.random.default_rng(k+20261218).permutation(n)%3)
    vals=td(np.zeros((4,41)))
    scale=d.abs().mean().clamp_min(1e-12)
    for j in range(3):
        tr=fold!=j;va=~tr
        w=torch.ones_like(d[tr])/tr.sum()
        v=x['V'][va]
        branches=[]
        for keys,pen in [(X1,10.),(X2,2.)]:
            X=vec(x,keys)
            coef=linefit(X[tr],d[tr]-x['V'][tr],w,pen)
            branches.append(v+coef[0]+X[va]@coef[1:])
        r,h=branches
        score=r[None]+alpha[:,None]*(h-r)[None]
        wh=torch.ones_like(score)/len(r)
        z=grouped(score,wh)
        for i,b in enumerate(B):
            act=frac(z,b)
            assert ((wh*act).sum(1)-b).abs().max()<1.e-9
            vals[i]+=(act-b)@d[va]/n
    # Objective is mean utility / mean absolute gain, penalized for rapid variation.
    # Optimize the path exactly by dynamic programming and prefer central values on ties.
    table=.25*vals/scale-1.e-12*(alpha-.5).square()
    c=table.sum(0).argmax()
    dp=table[0];last=[]
    for i in range(1,4):
        trans=.01*(alpha[:,None]-alpha[None,:]).square()/(B[i]-B[i-1])
        best,idx=(dp[:,None]-trans).max(0)
        last.append(idx)
        dp=best+table[i]
    path=[dp.argmax()]
    for idx in last[::-1]:path.insert(0,idx[path[0]])
    utility=alpha[torch.stack(path)]
    assert dp.max()+1.e-11>=table[:,c].sum()
    return n,alpha[c].expand(4),utility
def lock(t):
    k=t['task'];fit=t['fit']
    folder=prior/f'{fit}_{k}_PRIVATE'
    assert t['rank_sha']==digest(folder/'rank.npz')
    n,fixed,learned=crossfit(k,fit)
    assert n==t['n_fit']
    raw=arrays(folder/'rank.npz')
    r,h=raw['static_r'],raw['static_h']
    a=td(t['alpha'])
    configs=dict(support=a,best_fixed=fixed,utility=learned,linear=1.-B,
        uniform=td([.5]*4),mean_gate=a.mean().expand(4),residual=0*B,history=0*B+1.)
    assert len(r)==t['n'] and all(v.is_cuda and v.isfinite().all() for v in raw.values())
    pred={m:r[None]+g[:,None]*(h-r)[None] for m,g in configs.items()}
    torch.testing.assert_close(raw['VeriWorld'],pred['support'],atol=1e-11,rtol=0)
    pred['direct_V']=raw['V'][None].expand(4,-1)
    sh=hashlib.sha256(torch.stack(list(pred.values())).cpu().numpy().tobytes()).hexdigest()
    log('locked',k,fit,n)
    return dict(task=k,fit=fit,fit_n=n,n=len(r),alpha={m:v.tolist() for m,v in configs.items()},digest=sh),pred
def ci(a):return [a[0],*np.quantile(a[1:],[.025,.975])]
def replay(t,pred,gold):
    k,scheme,n=t['task'],t['fit'],t['n']
    assert t['digest']==hashlib.sha256(torch.stack(list(pred.values())).cpu().numpy().tobytes()).hexdigest()
    test=arrays(src/f'{k}_replay_PRIVATE.npz')
    d=test['delta']
    assert torch.allclose(d,test['hidden']-test['read']) and n==len(d)
    torch.testing.assert_close(pred['direct_V'][0],test['V'])
    names=list(pred)
    w=torch.ones_like(d)/n
    chunks=[]
    for W in weights('TEST',w,ints(range(n)),n,4000):
        outputs=[]
        for name,v in pred.items():
            aa=[]
            for i,b in enumerate(B):
                a=frac(grouped(v[i],W),b)
                assert ((W*a).sum(1)-b).abs().max()<1e-9
                aa.append((W*(a-b))@d)
            outputs.append(torch.stack(aa,1))
        chunks.append(torch.stack(outputs,1).cpu().numpy())
    z=np.concatenate(chunks)
    assert np.isfinite(z).all() and len(z)==4001
    z=np.concatenate([z,z.mean(2,keepdims=True)],2)
    error=0.
    for m,r in [('support','VeriWorld'),('residual','static_r'),('history','static_h'),('direct_V','V')]:
        for i,h in enumerate(H):
            value=ci(z[:,names.index(m),i])
            error=max(error,float(abs(np.array(value)-gold[k,scheme,h,r]).max()))
    assert error<1.e-8,error
    log('scored',k,scheme,n,'peak_MiB',torch.cuda.max_memory_allocated()//2**20,'match',error)
    for j,m in enumerate(names):
        for i,h in enumerate(H+['mean']):
            v=z[:,j,i]
            rows.append([k,scheme,n,h,m,*ci(v),*ci(v-z[:,1,i]),*ci(v-z[:,0,i]),*ci(v-z[:,8,i])])
    return error
if __name__=='__main__':
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.04)
    gradients()
    B=td(H)/100;alpha=td(np.linspace(0.,1.,41))
    tasks=json.loads((prior/'locked.json').read_bytes())['tasks']
    assert len(tasks)==16
    small=next(t for t in tasks if t['task']==4 and t['fit']=='oof')
    lock(small)
    log('smoke passed',torch.cuda.get_device_name())
    batch=[lock(t) for t in tasks]
    path=Path('marker_locks.json')
    path.write_text(json.dumps([t for t,_ in batch],indent=2,allow_nan=False))
    log('all_locked',digest(path))
    gold={(int(t['task']),t['fit'],int(t['budget']),t['metric']):np.array([float(t[k]) for k in ('estimate','lower','upper')]) for t in csv.DictReader(open(prior/'results.csv'))}
    rows=[]
    errors=[replay(t,p,gold) for t,p in batch]
    assert len(rows)==720
    write('marker_paired','task fit patients budget policy gain lower upper vs_fixed fixed_low fixed_high vs_support support_low support_high vs_V V_low V_high',rows)
    metrics=dict(schemes=16,rows=len(rows),paired_bootstraps=4000,reference_points=16*4*4,max_abs_error=max(errors),lock_hash=digest(path),peak_MiB=torch.cuda.max_memory_allocated()//2**20)
    Path('marker_check.json').write_text(json.dumps(metrics,indent=2))
    log('done',metrics)

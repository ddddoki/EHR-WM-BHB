"""Independent sampled diagnostics for the analytically conditioned joint distribution."""
import json,math,sys,time
from pathlib import Path
import torch
import numpy as np
from network import blind,conditional,crps
torch.set_num_threads(1)
D='cuda';DT=torch.float64
def t(a):return torch.as_tensor(a,dtype=DT,device=D)
def min_mean(d1,d2):
    w,m,s=d1;v,a,b=d2
    m=m.unsqueeze(-1);s=s.unsqueeze(-1);a=a.unsqueeze(-2);b=b.unsqueeze(-2)
    den=(s.square()+b.square()).sqrt()
    e=(m+.5*s.square()).exp()*torch.special.ndtr((a-m-s.square())/den)
    e+=(a+.5*b.square()).exp()*torch.special.ndtr((m-a-b.square())/den)
    return (e*w.unsqueeze(-1)*v.unsqueeze(-2)).sum((-2,-1))
def vpanel(param,panel,seed,n):
    xm,L,ym,beta,s=param;B,K=ym.shape
    # Independent randomized Sobol replicas; component count is fixed by stratification.
    def generate(offset):
        z=torch.quasirandom.SobolEngine(3,scramble=True,seed=seed+offset).draw(n//K,dtype=DT).cuda().clamp(1e-12,1-1e-12)
        z=torch.special.ndtri(z)
        return (xm[:,:,None,:]+torch.einsum('bkij,nj->bkni',L,z)).reshape(B,n,3)
    x=generate(0);x2=generate(3859)
    scale=t(np.array(json.loads(Path('cohort.json').read_text())['norm_sd'][2:])/np.array([7.626295566558838,9.085354804992676,5.55139684677124]))
    # Cross-component independent pair approximation with an independent permutation.
    # Balance the Cartesian product of mixture components by making it explicit.
    xk=x.reshape(B,K,n//K,3);x2k=x2.reshape(B,K,n//K,3)
    # The second independent bank is permuted to break QMC index correlation.
    perm=torch.randperm(n//K,device=D,generator=torch.Generator(device=D).manual_seed(seed+861))
    xx2=x2k[:,:,perm]
    energy=((x-panel[:,None])*scale).norm(dim=-1).mean(1)-.5*((xk[:,:,None]-xx2[:,None,:])*scale).norm(dim=-1).mean((1,2,3))
    prior=blind(param);pr=tuple(q[:,None,:] for q in prior)
    centered=x[:,:,None,:]-xm[:,None,:,:]
    z=torch.linalg.solve_triangular(L[:,None],centered.unsqueeze(-1),upper=False).squeeze(-1)
    det=L.diagonal(dim1=-1,dim2=-2).log().sum(-1)
    w=(-.5*z.square().sum(-1)-det[:,None]).softmax(-1)
    post=(w,ym[:,None]+(beta[:,None]*z).sum(-1),s[:,None].expand_as(w))
    value=(min_mean(post,post)+min_mean(pr,pr)-2*min_mean(post,pr)).mean(1)
    assert value.min()>-1e-8 and torch.isfinite(value).all()
    return value,energy
def diagnostics(param,y,panel,n,seeds):
    # Vectorize independent repetitions and paired arms on the same GPU.
    pr=blind(param);po,_=conditional(param,panel);B,K=pr[0].shape
    R=len(seeds)
    z=torch.stack([torch.randn((B,K,n//K),device=D,dtype=DT,generator=torch.Generator(device=D).manual_seed(seed)) for seed in seeds])
    w,m,s=[torch.stack([a,b]) for a,b in zip(pr,po)]
    samples=(z[:,None]*s[None,:,:,:,None]).add_(m[None,:,:,:,None]).exp_().reshape(R,2,B,n)
    del z
    val,ix=samples.sort(-1);del samples
    ix.div_(n//K,rounding_mode='floor')
    weight=w.expand(R,-1,-1,-1).gather(-1,ix).mul_(K/n);del ix
    correction=weight.cumsum(-1).mul_(2).sub_(weight).sub_(1).mul_(val)
    val.sub_(y[None,None,:,None]).abs_().sub_(correction).mul_(weight)
    scores=val.sum(-1)
    return scores,n/(K*po[0].square().sum(-1))
def task(tag,role):
    with np.load(f'{tag}-{role}-pred_PRIVATE.npz') as f:params=tuple(t(f[k]) for k in ('xm','L','ym','beta','s'))
    with np.load(f'{role}-B.npz') as f:panel=t(f['panel']);y=t(f['y'])
    out={}
    for n in (256,4096):
        for i,seed in enumerate((1409,8431)):
            v,e=vpanel(params,panel,seed,n)
            out[f'V_{n}_{i}']=v.cpu().numpy();out[f'energy_{n}_{i}']=e.cpu().numpy()
    if role=='inner_validation':
        pr=blind(params);po,_=conditional(params,panel)
        out['exact_blind']=crps(pr,y).cpu().numpy();out['exact_read']=crps(po,y).cpu().numpy()
        seeds=(1204,4921,7351,8039,8429,9103,9701,10477)
        for n in (1024,65536,1048576):
            i=0;block=len(seeds)
            while i<len(seeds):
                try:
                    pair,e=diagnostics(params,y,panel,n,seeds[i:i+block])
                    for j,(a,b) in enumerate(pair):
                        out[f'blind_{n}_{i+j}']=a.cpu().numpy();out[f'read_{n}_{i+j}']=b.cpu().numpy()
                    out[f'ess_{n}']=e.cpu().numpy()
                    i+=len(pair)
                except torch.cuda.OutOfMemoryError:
                    if block<=1:raise
                    block//=2;torch.cuda.empty_cache()
    np.savez_compressed(f'{tag}-{role}-diag_PRIVATE.npz',**out)
def main(seed):
    for size in ('large','compact'):
        for g in (('S1','G4','D4') if size=='large' else ('D4',)):
            for init in ('scratch','pre'):
                tag=f'{seed}-{size}-{g}-{init}-B'
                for role in ('train','inner_validation'):
                    if not Path(f'{tag}-{role}-diag_PRIVATE.npz').exists():
                        torch.cuda.reset_peak_memory_stats();start=time.time();task(tag,role)
                        print(json.dumps(dict(tag=tag,role=role,peak_GiB=torch.cuda.max_memory_allocated()/2**30,seconds=time.time()-start)),flush=True)
    Path(f'evaldone-{seed}').touch()
if __name__=='__main__':main(int(sys.argv[1]))


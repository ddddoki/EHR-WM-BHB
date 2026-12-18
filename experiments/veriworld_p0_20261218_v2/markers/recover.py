"""Refit the original compact cross-fitted reader to recover missing pre-read ensemble summaries.
Test uses archived checkpoints only. No fit, model selection or scoring on test outcomes.
"""
import os,sys
from pathlib import Path
here=Path(__file__).resolve().parent
old=here.parents[1]/'veriworld_p0_expand_20261218_v1'
os.chdir(old)
sys.path.insert(0,str(old))
from oof import *
torch.cuda.set_per_process_memory_fraction(.065)
jobs=here/'aux_PRIVATE'
jobs.mkdir(exist_ok=True)
def dis(f,ym,ys,seed,N=256):
    # Analytic integrated conditional member variance using expected minima.
    # D = sum_m p_m H(F_m,F_m) - H(F,F), H=E[min(exp Z1,exp Z2)].
    w,a,s,mu,b,t=f
    eps=torch.quasirandom.SobolEngine(5,scramble=True,seed=seed).draw(N,dtype=torch.float64).cuda()
    j=(eps[None,:,0,None]>w.exp().cumsum(1)[:,None,:]).sum(2).clamp_max(w.shape[1]-1)
    idx=torch.arange(len(w),device='cuda')[:,None]
    r=a[idx,j]+s[idx,j]*torch.special.ndtri(eps[:,1:4].clamp(1e-10,1-1e-10))[None]
    ff=[z.repeat_interleave(N,0) for z in f]
    h=native(cond(ff,r.flatten(0,1))[:3],ym,ys)
    post=h[0].view(-1,3,4)
    gm=post.logsumexp(-1)
    member=((post-gm[:,:,None]).view(-1,4),h[1].reshape(-1,4),h[2].reshape(-1,4))
    diff=(gm.exp()*halfmin(member,member).view(-1,3)).sum(1)-halfmin(h,h)
    assert diff.min()>-1.e-7
    return diff.clamp_min(0.).view(len(w),N).mean(1)
@torch.inference_mode()
def recover(k,dt,ck):
    x,(tr,dv,te),r,y,ym,ys=dt
    cut=torch.quantile(y[tr].double(),.75)
    net=[]
    for seed in (1204,4921,7351):
        model=World().cuda().eval()
        model.load_state_dict(torch.load(ck/f'{k}_{seed}_PRIVATE.pt',map_location='cuda',weights_only=True)['model'])
        net.append(model)
    out=[]
    for ix in te.split(384 if ck==R else 48):
        f=pack(net,x,ix)
        wt,m,t=marginal(f)
        p=wt.reshape(-1,3,4).softmax(-1)
        avg=lambda a:(p*a.reshape(-1,3,4)).sum(-1)
        z=extract(net,x,ix,ym,ys,cut)
        z.update(disp=avg(m*ys+ym).std(1),spread=avg(t*ys).mean(1),
                 explain=avg(1-(f[5]/t).square()).mean(1),
                 dis=torch.cat([.5*(dis(chunk,ym,ys,5839)+dis(chunk,ym,ys,6173))
                      for chunk in zip(*(t.split(48) for t in f))]))
        out.append(z)
    return {key:torch.cat([q[key] for q in out]).cpu().numpy() for key in out[0]}
def save_aux(k,mode,blocks):
    data={key:np.concatenate([q[key] for q in blocks]) for key in blocks[0]}
    with np.load(old/f'{k}_{mode}_PRIVATE.npz') as orig:
        # Query timings and medians serve as fingerprint of ordering and identical reader refits.
        for key in ('ta','ell','density'):np.testing.assert_allclose(orig[key],data[key],rtol=0,atol=1.e-9)
        diffs={key:float(np.max(np.abs(orig[key]-data[key])/(1+np.abs(orig[key])))) for key in ('med','iqr','risk','entropy')}
        log('reader_check',k=k,mode=mode,errors=diffs)
        assert max(diffs.values())<1.e-7
        aux={key:data[key] for key in ('disp','spread','explain','dis')}
        v=orig['V']
        aux['conf']=v/(v+aux['dis']+1.e-12)
    assert all(np.isfinite(z).all() for z in aux.values())
    np.savez_compressed(jobs/f'{k}_{mode}_PRIVATE.npz',**aux)
def run(k):
    if (jobs/f'{k}_x_PRIVATE.npz').exists() and (jobs/f'{k}_oof_PRIVATE.npz').exists(): return
    work=jobs/str(k)
    work.mkdir(exist_ok=True)
    os.chdir(work)
    if not Path('cases_PRIVATE.bin').exists():Path('cases_PRIVATE.bin').symlink_to(R/'cases_PRIVATE.bin')
    targets=split_data(k)
    held=[];zs=[]
    for fold in range(3):
        d=split_fold(k,fold)
        a,b,c=d[1]
        assert not torch.isin(c,torch.cat([a,b,targets[1][2]])).any()
        held.extend(c.tolist())
        log('start',k=k,fold=fold,train=len(a),holdout=len(c))
        for seed in (1204,4921,7351):train(k,seed,d)
        zs.append(recover(k,d,work))
        log('held',k=k,fold=fold,peak=torch.cuda.max_memory_allocated()//2**20)
    assert sorted(held)==sorted(targets[1][0].tolist())
    save_aux(k,'oof',zs)
    save_aux(k,'x',[recover(k,targets,R)])
    log('saved',k=k,peak=torch.cuda.max_memory_allocated()//2**20)
for k in map(int,sys.argv[1:]):run(k)
log('complete')

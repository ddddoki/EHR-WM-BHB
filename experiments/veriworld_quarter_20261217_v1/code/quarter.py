"""Low-budget ranking using archived, pre-disclosure VeriWorld features."""
import csv,sys,json,hashlib,os
import torch,numpy as np
from pathlib import Path
from collections import defaultdict
F=Path('../veriworld_mi_fusion_20261217_v1')
sys.path.insert(0,str(F))
from fusion import R,C,grouped,frac,mid,td,ints,weights,interval,save,check
os.umask(0o077)
torch.set_num_threads(1)
B=[10,20,25,30,50,75]
def data(train):
    a=np.load(R/('train_align_PRIVATE.npz' if train else 'outer_locked_PRIVATE.npz'))
    x={k:td(a[k]) for k in ('V','iqr','entropy','ell','ta','density','u','med')}
    x['risk']=1-x['u']
    x['MI']=td(np.load(F/'oof_MI_PRIVATE.npy') if train else a['MI'])
    w=td(a['w']);p=ints(a['pid']);n=int(p.max())+1
    assert (n,len(w))==((102,147) if train else (30,47))
    assert torch.allclose(torch.bincount(p,weights=w),td([1/n]*n))
    assert all(t.is_cuda and t.isfinite().all() for t in x.values())
    return x,w,p,n,a
def gradients():
    r=td([[.25,.75],[.75,.25]]);b=td([0.,0.]).requires_grad_()
    value=torch.sigmoid(r@b)
    loss=value.sum();loss.backward()
    assert b.grad.is_cuda and torch.allclose(b.grad,td([.25,.25]))
    check()
    print('CUDA gradient check',torch.cuda.get_device_name(),torch.__version__,flush=True)
def portable(x,W):
    v=x['V'];u=x['iqr'];mi=x['MI']
    V=grouped(v,W);U=grouped(u,W);M=grouped(mi,W)
    rv,ru,rm=mid(V),mid(U),mid(M)
    yield 'V',V
    yield 'IQR',U
    yield 'MI',M
    # Shrink pure value ranks toward the prior-spread rank.
    for t in (.1,.25,.5,.75):
        yield 'mix'+str(int(t*100)),grouped(t*rv+(1-t)*ru,W)
    # Two symmetric shortlists. Guarantee at least 50% mass is eligible; never split a tied score.
    for label,guard,ranking in [('V_then_IQR',V,ru),('IQR_then_V',U,rv)]:
        yield label,grouped(ranking+2.*(guard[0]<.5-1e-12).double(),W)
    yield 'product',grouped(v*u,W)
    yield 'spread_MI',grouped(u*mi,W)
    yield 'consensus',grouped(torch.minimum(rv,ru),W)
    yield 'three_ranks',grouped((rv+rm+2*ru)/4,W)
def gain(z,d,W,b):
    a=frac(z,b)
    assert ((W*a).sum(1)-b).abs().max()<1.e-9
    return (W*(a-b))@d
def train_policy():
    x,w,p,n,a=data(True)
    d=td(a['blind']-a['read'])
    parts=defaultdict(list)
    for W in weights('TRAIN',w,p,n,4000):
        for k,z in portable(x,W):
            g=torch.stack([gain(z,d,W,b) for b in (.20,.25,.30)],1)
            parts[k].append(g)
    out=[];scores={}
    for k,blocks in parts.items():
        g=torch.cat(blocks).cpu().numpy()
        avg=g.mean(1)
        robust=avg[1:].mean()-.5*avg[1:].std(ddof=1)
        scores[k]=float(robust)
        out.append([k,*g[0],*interval(avg),float(avg[1:].std(ddof=1)),float(robust)])
    save('training','rule G20 G25 G30 mean_3 lower upper boot_sd selection_score',out)
    # The training-only decision is allowed to fall back to existing baselines.
    best=max(scores,key=scores.get)
    bestnew=max((k for k in scores if k not in ('V','IQR','MI')),key=scores.get)
    # Additional supervised ablations. All fitted on the training set, no evaluation outcomes.
    params={}
    def regress(name,keys,target,penalty=.5):
        X=torch.stack([x[k] for k in keys],1)
        mu=w@X;sd=(w@(X-mu).square()).sqrt().clamp_min(1e-9)
        Z=(X-mu)/sd
        beta=torch.linalg.solve(Z.T@(w[:,None]*Z)+penalty*torch.eye(len(keys),dtype=w.dtype,device='cuda'), Z.T@(w*target))
        return dict(features=keys,coef=(beta/sd).tolist(),intercept=float(w@target-mu@(beta/sd)))
    full=['V','iqr','ell','ta','density','u','entropy']
    params['ridge']=regress('ridge',full,d)
    params['ridge_noV']=regress('ridge_noV',full[1:],d)
    params['residual_IQR']=regress('residual_IQR',['iqr'],d-x['V'])
    params['residual_risk']=regress('residual_risk',['iqr','risk','med'],d-x['V'])
    params['residual_multi']=regress('residual_multi',full[1:]+['MI','med'],d-x['V'])
    cfg=dict(training_patients=n,training_windows=len(w),chosen=best,fusion=bestnew,params=params,
             followup='20/25/30 patient budgets, 25 primary, observed contrasts vs IQR and V',
             candidates=list(scores),n_boot=4000)
    Path('locked.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print('Locked',best,bestnew,hashlib.sha256(Path('locked.json').read_bytes()).hexdigest())
    for r in sorted(out,key=lambda x:-x[-1]):print(r[0],np.round(r[1:],5))
def extra(x,cfg,a):
    ret={}
    for k,reg in cfg['params'].items():
        func=sum(x[j]*b for j,b in zip(reg['features'],reg['coef']))+reg['intercept']
        ret[k]=func+x['V'] if k.startswith('residual') else func
    for k in ['MTGP','OracleImitator','EDDI','EIG-Cost','history_time','timing','policy','noV']:
        ret['MTGP_prior' if k=='MTGP' else k]=td(a[k])
    ret['time_to_draw']=-x['ell']
    for k in ('EHR','Health'):
        z=np.load(C/f'{k}_-1_PRIVATE.npz')
        assert np.array_equal(z['ix'],np.arange(47))
        ret[k]=td(z['V'])
    for f in ('other_PRIVATE.npz','legacy/scores_PRIVATE.npz'):
        for k,v in np.load(C/f).items():
            assert v.shape==(47,) and k not in ret
            ret[k]=td(v)
    return ret
def joined(x,W,e):
    yield from portable(x,W)
    for k,t in e.items():yield k,grouped(t,W)
def summarize(x,W,e,d,bs):
    result={}
    for k,z in joined(x,W,e):
        for h in bs:
            b=h/100
            result[k,h]=gain(z,d,W,b)
        if k=='IQR':u=frac(z,.25)
        if k!='V':result[k,'swap']=.5*(W*(frac(z,.25)-u).abs()).sum(1)
    return result
def loadcfg():
    b=Path('locked.json').read_bytes()
    assert hashlib.sha256(b).hexdigest()==sys.argv[2]
    return json.loads(b)
def main():
    cfg=loadcfg()
    x,w,p,n,a=data(False)
    e=extra(x,cfg,a)
    candidates=dict(joined(x,w[None],e))
    assert all(k in candidates for k in cfg['candidates'])
    assert set(x)=={'V','MI','iqr','risk','u','ell','density','entropy','ta','med'}
    # Only now access the outcome-based scores, to evaluate policies.
    d=td(a['blind']-a['read'])
    parts=defaultdict(list)
    for W in weights('BHB',w,p,n,4000):
        res=summarize(x,W,e,d,B)
        for k,u in res.items():parts[k].append(u)
    out={k:torch.cat(v).cpu().numpy() for k,v in parts.items()}
    for k,g in [('V',.073448356842),('IQR',.1125826),('MI',.06472719),('ridge_noV',.09747)]:
        assert abs(out[k,25][0]-g)<.000006,(k,out[k,25][0])
    loo=w[None]*(p[None]!=torch.arange(n,device='cuda')[:,None])*n/(n-1)
    ll=summarize(x,loo,e,d,[25]);jack=[];rows=[]
    for k in candidates:
        q=(ll[k,25]-ll['IQR',25]).cpu().numpy()
        jack.append([k,n,q.min(),q.max(),int((q>1e-10).sum()),int((q< -1e-10).sum()),int((abs(q)<=1e-10).sum())])
        swap=float(.5*w@(frac(candidates[k],.25)[0]-frac(candidates['IQR'],.25)[0]).abs())
        for h in B+['mean20_25_30']:
            g=lambda t:out[t,h] if h in B else sum(out[t,i] for i in (20,25,30))/3
            first=cfg['chosen']==k
            rows.append([k,int(first),h,*interval(g(k)),*interval(g(k)-g('IQR')),*interval(g(k)-g('V')),swap if h==25 else ''])
    save('comparison','rule training_choice budget gain lower upper vs_IQR IQR_low IQR_high vs_V V_low V_high swap_mass_IQR',rows)
    save('leave_one_out','rule n min_vs_IQR max_vs_IQR positive negative tied',jack)
    print('training rule',cfg['chosen'],'candidate',cfg['fusion'],'comparisons',len(rows))
    for r in sorted([z for z in rows if z[2]==25],key=lambda z:-z[3]):print(r[0],np.round(r[3:],5))
    print('peakMiB',torch.cuda.max_memory_allocated()/2**20)
if __name__=='__main__':
    gradients()
    if sys.argv[1]=='fit':train_policy()
    elif sys.argv[1]=='outer':main()
    else:raise ValueError()

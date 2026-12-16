from evaluate import *
from stats import td,ci,data,weighted_fit
@torch.inference_mode()
def devrun(k):
    x,(tr,te,test),r,y,ym,ys=split_data(k)
    net=[]
    for seed in [1204,4921,7351]:
        state=torch.load(f'{k}_{seed}_PRIVATE.pt',map_location="cuda",weights_only=True)
        model=World().cuda().eval();model.load_state_dict(state['model']);net.append(model)
    pred=[]
    for ix in te.split(64):
        f=pack(net,x,ix)
        w,m,s=marginal(f)
        mu=(w.exp()*(m*ys+ym+.5*(s*ys).square()).exp()).sum(1)
        sd=((w.exp()*(2*(m*ys+ym)+2*(s*ys).square()).exp()).sum(1)-mu.square()).clamp_min(0).sqrt()
        v,mi=simulate(f,ym,ys,5839)
        v2,mi2=simulate(f,ym,ys,6173)
        q=x[0][ix]
        pred.append(dict(V=(v+v2)*.5,MI=(mi+mi2)*.5,SD=sd,V256=v,MI256=mi,short=q[:,2]-q[:,0]))
    z={a:torch.cat([p[a] for p in pred]) for a in pred[0]}
    assert all(t.isfinite().all() for t in z.values())
    torch.save(z,f'dev{k}_pre_PRIVATE.pt')
    log('ranking_locked',k=k,n=len(te))
    outcomes=[]
    for ix in te.split(256):
        f=pack(net,x,ix);pre=native(marginal(f),ym,ys)
        post=native(cond(f,r[ix].double())[:3],ym,ys)
        target=y[ix].double()*ys+ym
        blind=crps(pre,target);read=crps(post,target)
        reweight=crps((post[0],pre[1],pre[2]),target)
        shift=crps((pre[0],post[1],post[2]),target)
        assert (blind>=-1e-7).all() and (read>=-1e-7).all()
        outcomes.append(dict(hidden=blind,read=read,delta=blind-read,D=dist(pre,post),reweight=blind-reweight,shift=blind-shift))
    z.update({a:torch.cat([p[a] for p in outcomes]) for a in outcomes[0]})
    assert all(t.isfinite().all() for t in z.values())
    np.savez_compressed(f'dev{k}_replay_PRIVATE.npz',**{a:b.cpu().numpy() for a,b in z.items()})
    log('verified',k=k,n=len(te),peak=int(torch.cuda.max_memory_allocated()/2**20),reduction=float(100*z['delta'].mean()/z['hidden'].mean()))

def bootstrap(z,W):
    y=z['delta'];v=z['V'];D=z['D']
    res={}
    for mode in ['reweight','shift','full']:
        g=y if mode=='full' else z[mode]
        res[mode]=W@g
        res[mode+'_minus_full']=W@(g-y)
    return res
def bhb(sp):
    import sys
    sys.path.insert(0,'../veriworld_20261216_r1')
    import frozen as fr
    z=data(fr.Path('../veriworld_20261216_r1')/(sp+'_locked_PRIVATE.npz'))
    ms,law,gs=fr.load(sp)
    ix=z['ix'].long()
    law=fr.take(law,ix);gs=[fr.take(g,ix) for g in gs]
    y=td(np.load(fr.U/'postfreeze_scores_PRIVATE.npz')[sp+'_B'])[ix]
    r=ms[0]['panel'][ix,None]
    x,w=fr.qgrid(y,160);p=fr.cdf(law,x.log()).clamp(1e-14,1-1e-14)
    bounds=[fr.invcdf(fr.marginal(g),p) for g in gs]
    post,mass=fr.conditional(gs,r,bounds)
    def score(pred):return ((pred-(x>=y[:,None]).double()).square()*w).sum(1)
    assert torch.allclose(score(post[:,0]),z['read'],atol=1e-7)
    rw=[];shift=[]
    for i,g in enumerate(gs):
        cw,m,s,_,_=fr.posterior(g,r)
        rw.append(mass[:,0,i,None]*(Phi((bounds[i][:,:,None]-g['m'][:,None])/g['t'][:,None])*cw[:,0,None,:]).sum(-1))
        shift.append((Phi((bounds[i][:,:,None]-m[:,0,None,:])/s[:,None])*g['w'][:,None]).sum(-1)/3)
    z.update(delta=z['blind']-z['read'],reweight=z['blind']-score(sum(rw)),shift=z['blind']-score(sum(shift)))
    return z
def runextra(k):
    old=isinstance(k,str)
    if old:
        z=bhb(k);w=z['w'];pid=z['pid'].long()
        rr=data(Path('../veriworld_20261216_r1/train_align_PRIVATE.npz'))
        pred=weighted_fit(rr,z)
    else:
        devrun(k)
        z=data(f'{k}_replay_PRIVATE.npz');tr=data(f'dev{k}_replay_PRIVATE.npz')
        for s in [z,tr]:
            s['w']=torch.ones_like(s['V'])/len(s['V'])
            s['blind']=s['hidden'];s['iqr']=s['SD'];s['ell']=-s['short']
            x,(_,dv,te),*_=split_data(k);ix=dv if s is tr else te
            s['density']=(x[1][ix]>0).sum(1).double();s['ta']=x[0][ix,2].double()
            # Fit calibration using actual features only.
            s['entropy']=s['V']*0;s['u']=s['V']*0
        pred=weighted_fit(tr,z);w=z['w'];pid=torch.arange(len(w),device='cuda')
    N=int(pid.max()+1)
    torch.manual_seed(20261216)
    rows={}
    for i in range(0,4001,256):
        sz=min(256,4001-i)
        idx=torch.randint(N,(sz,N),device='cuda')
        mult=torch.zeros_like(idx,dtype=torch.double).scatter_add_(1,idx,torch.ones_like(idx,dtype=torch.double))
        if i==0:mult[0]=1
        W=mult[:,pid]*w
        result=bootstrap(z,W)
        for name,s in pred.items():
            y=z['delta']
            result['mse_'+name]=W@(s-y).square()
            result['mse_diff_'+name]=W@((s-y).square()-(z['V']-y).square())
            result['bias_'+name]=W@(s-y)
            ix=torch.unique(-s,sorted=True,return_inverse=True)[1].expand_as(W)
            mass=torch.zeros_like(W).scatter_add_(1,ix,W)
            gt=(mass.cumsum(1)-mass).gather(1,ix)
            eq=mass.gather(1,ix).clamp_min(1.e-16)
            result['G_'+name]=(W*(((.5-gt)/eq).clamp(0,1)-.5))@y
        result['ridge_diff']=result['G_ridge']-result['G_ridge_noV']
        result['ridge_minus_V']=result['G_ridge']-result['G_V']
        for a,b in result.items():rows.setdefault(a,[]).append(b)
    stat={name:ci(torch.cat(a)) for name,a in rows.items()}
    Path(f'additional_{k}.json').write_text(json.dumps(stat))
    log('supplement_done',task=k,diff=stat['ridge_diff'],gain=stat['G_ridge'],ablation=[stat['reweight'][0],stat['shift'][0]])
if __name__=='__main__':
    fit(8,True)
    for n in sys.argv[1:]:runextra(int(n) if n.isdigit() else n)
    log('finished')

from world import *
Phi=torch.special.ndtr
def halfmin(a,b):
    w,m,s=a;v,n,d=b
    val=(n[:,None,:]-m[:,:,None]-s.square()[:,:,None])/(d.square()[:,None,:]+s.square()[:,:,None]).sqrt()
    return (Phi(val)*v.exp()[:,None,:]*(w+m+.5*s.square()).exp()[:,:,None]).sum((1,2))
def dist(a,b):return 2*(halfmin(a,a)+halfmin(b,b)-halfmin(a,b)-halfmin(b,a))
def crps(a,y):
    w,m,s=a
    c=(y[:,None]-m)/s
    mn=((m+.5*s.square()).exp()*Phi(c-s)+y.exp()[:,None]*Phi(-c))
    return y.exp()-2*(w.exp()*mn).sum(1)+2*halfmin(a,a)
def native(d,ym,ys):
    w,m,s=d;return w,m*ys+ym,s*ys
def simulate(f,ym,ys,seed,N=256):
    w,a,s,m,b,y=f
    eps=torch.quasirandom.SobolEngine(5,scramble=True,seed=seed).draw(N,dtype=torch.float64).cuda()
    u=eps[:,0];e=torch.special.ndtri(eps[:,1:].clamp(1e-10,1-1e-10))
    j=(u[None,:,None]>w.exp().cumsum(1)[:,None,:]).sum(2).clamp_max(w.shape[1]-1)
    i=torch.arange(len(w),device='cuda')[:,None]
    r=a[i,j]+s[i,j]*e[None,:,:3]
    yy=m[i,j]+(b[i,j]*e[None,:,:3]).sum(2)+y[i,j]*e[None,:,3]
    ff=[t.repeat_interleave(N,0) for t in f]
    post=cond(ff,r.flatten(0,1))[:3]
    pre=marginal(ff)
    D=dist(native(pre,ym,ys),native(post,ym,ys)).view(len(w),N)
    mi=(logden(*post,yy.flatten())-logden(*pre,yy.flatten())).view(len(w),N)
    return D.mean(1),mi.mean(1)
def pack(net,x,ix):
    fs=[model(x,ix) for model in net]
    f=[torch.cat(a,dim=1).double() for a in zip(*fs)]
    f[0]=f[0].log_softmax(1)
    return f
@torch.inference_mode()
def run(k):
    x,(tr,dv,te),r,y,ym,ys=split_data(k)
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
    torch.save(z,f'{k}_pre_PRIVATE.pt')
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
    np.savez_compressed(f'{k}_replay_PRIVATE.npz',**{a:b.cpu().numpy() for a,b in z.items()})
    log('verified',k=k,n=len(te),peak=int(torch.cuda.max_memory_allocated()/2**20),reduction=float(100*z['delta'].mean()/z['hidden'].mean()))
if __name__=='__main__':
    fit(8,True)
    # For a unit lognormal with log-mean zero the analytic expected minimum equals 2 exp(1/2) Phi(-1/sqrt(2)).
    a=(gpu([[0.]]).double(),gpu([[0.]]).double(),gpu([[1.]]).double())
    assert float(abs(dist(a,a)))<1e-12
    assert abs(float(crps(a,gpu([0.]).double()))-(1-2*(math.exp(.5)*.158655253931457+.5)+2*math.exp(.5)*.239750061093477))<1e-10
    for k in sys.argv[1:]:run(int(k))
    log('finished')

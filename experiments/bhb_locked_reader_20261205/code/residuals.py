"""Small residuals on a fixed joint distribution and a fixed report policy backend."""
import math
import torch
from laws import cdf, coordinates, design, params, sample, scores, sobol
from data import p

def history(d, encoder):
    with torch.no_grad():
        pred=encoder.aux(encoder.rep(d["emb"],d["q"])).double()
        # Only future-lab means and log scales were pretrained in this encoder.
        return torch.stack((torch.ones_like(d["dt"]), d["dt"].tanh(),
                            (2*d["u3"]-1),pred[:,:4].mean(1).tanh(),
                            pred[:,4:8].mean(1).tanh()),1)

def prepare(d,y,x,order):
    g=d["g"]
    dg=design(g,d["law"],d["kn"],y,order)
    z=coordinates(g,d["panel"][:,None])[:,0]
    delta=z[:,None]-g["off"]
    cw=(g["w"].clamp_min(1e-30).log()-.5*delta.square().sum(-1)).softmax(1)
    # Physical coordinates keep the meaning of coefficients stable across SVD bases.
    bp=g["b"]@g["V"]
    zp=delta@g["V"]
    return dict(x=x,delta=zp,cw=cw,b=bp,m=g["m"],s=g["s"],t=g["t"],u=dg[0],
                yb=dg[1],iw=dg[2],y=y)

def conditional(data,theta,k):
    x,b,t=data["x"],data["b"],data["t"]
    # Model b/s (the within-component signal-to-noise vector). Renormalization
    # keeps the archived marginal variance t^2 for each mixture component.
    ratio=b/data["s"][:,:,None]
    if k==2:
        scale=.4*(x@theta[:5]).tanh()
        delta=.22*theta[5:8].tanh()[None,None,:]
    else:
        # Relative sensitivity of near-threshold components, centered on the
        # transported 3 mmol/L cutoff in the old distribution's coordinates.
        near=((data["m"]-data["yb"][:,-1:])/t).clamp(-8,8)
        scale=.45*(x@theta[:5])[:,None].expand_as(near)
        scale=(scale+.35*theta[5]*near.tanh()).tanh()
        delta=.22*theta[6:9].tanh()[None,None,:]*torch.exp(-.5*near.square())[:,:,None]
    if scale.ndim==1:scale=scale[:,None]
    v=ratio*(1+scale[:,:,None])+delta
    sd=t/(1+v.square().sum(-1)).sqrt()
    mean=data["m"]+(data["delta"]*v*sd[:,:,None]).sum(-1)
    args=(data["cw"],mean,sd)
    if k==4:return 1-cdf(args,data["yb"][:,-1:])[:,0]
    return cdf(args,data["yb"][:,:-2])

def score(k,z,data):
    if k==4:return (z-(data["y"]>=3).double()).square()
    target=torch.arange(z.shape[1],device=z.device)>=z.shape[1]//2
    return ((z-target.double()).square()*data["iw"]).sum(1)

def mass_at_half(scores,w):
    vals,ix=scores.unique(sorted=True,return_inverse=True)
    mass=w.new_zeros(len(vals)).scatter_add_(0,ix,w/w.sum())
    above=1-mass.cumsum(0)
    share=((.5-above)/mass.clamp_min(1e-30)).clamp(0,1)[ix]
    assert abs(float(w@share/w.sum())-.5)<1e-9
    return share

def selection(base,x,theta):
    # Pre-release inputs only. Bounded change to the archived percentile score.
    return base+.30*(x@theta).tanh()

def budget_loss(s,gain,w):
    # Differentiable top-half with the threshold differentiated implicitly.
    w=w/w.sum();temp=.09
    with torch.no_grad():
        lo=s.min()-4;hi=s.max()+4
        for _ in range(30):
            mid=(hi+lo)/2
            if w@torch.sigmoid((s-mid)/temp)>.5:lo=mid
            else:hi=mid
        cutoff=(lo+hi)/2
        prob=torch.sigmoid((s-cutoff)/temp);jac=w*prob*(1-prob)
    cc=cutoff+(jac@(s-s.detach()))/jac.sum().clamp_min(1e-20)
    return -(w*torch.sigmoid((s-cc)/temp))@gain

def worlds(d,y,n):
    g=d["g"];x=d["dt"]
    zeros=[x.new_zeros(len(x),k) for k in (12,10,18)]
    par=params(g,zeros,x,())
    basis=(g["V"][:,2:3]@g["L"].transpose(1,2))[:,0]
    truth=torch.cat((d["panel"],(y.log()/p.sd[1])[:,None]),1)
    out=dict(target=truth,basis=basis,allowed=(~g["live"]).double())
    for idx,seed in enumerate((7101,9337)):
        report,logy=sample(g,d["law"],d["kn"],par,d["u3"],sobol(n,seed))
        z=coordinates(g,report)
        out["world"+str(idx)]=torch.cat((report,(logy/p.sd[1])[:,:,None]),2)
        out["null"+str(idx)]=z[:,:,2]
        out["signal"+str(idx)]=z[:,:,:2].tanh()
    return out

def joint_energy(a,x,theta,frac):
    # Affine conditional null transport only. All three signal-bearing physical
    # coordinates are reconstructed along the archived null-axis direction.
    loc=.30*(x@theta[:5]).tanh();scale=.22*(x@theta[5:10]).tanh()
    changed=[]
    for k in ('0','1'):
        cond=loc[:,None]+.18*(a["signal"+k]@theta[10:12].tanh())
        dx=(frac*cond+torch.expm1(frac*scale[:,None])*a["null"+k])*a["allowed"][:,None]
        src=a["world"+k]
        changed.append(torch.cat((src[:,:,:3]+dx[:,:,None]*a["basis"][:,None],src[:,:,3:]),2))
    n=changed[0].shape[1]
    rng=torch.Generator(device=x.device).manual_seed(3126)
    perm=torch.randperm(n,device=x.device,generator=rng)
    return .5*sum((v-a["target"][:,None]).norm(dim=2).mean(1) for v in changed)-.5*(changed[0]-changed[1][:,perm]).norm(dim=2).mean(1)

def fit(k,ctx,w,it):
    size={2:8,3:ctx["px"].shape[1],4:9,5:12}[k]
    th=w.new_zeros(size,requires_grad=True)
    optim=torch.optim.Adam([th],lr=.045)
    for step in range(it):
        if k in (2,4):
            loss=(w@score(k,conditional(ctx["c"],th,k),ctx["c"]))/w.sum()
        elif k==3:loss=budget_loss(selection(ctx["base"],ctx["px"],th),ctx["gain"],w)
        else:loss=w@joint_energy(ctx["worlds"],ctx["c"]["x"],th,1.)/w.sum()
        loss=loss+.02*th.square().sum()
        optim.zero_grad();loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(th.grad).all()
        if step==0:assert th.grad.abs().max()>1e-10,(k,th.grad)
        optim.step()
    return th.detach()

GRID=(0.,.25,.5,1.)
def evaluate(k,ctx,theta,f):
    if k in (2,4):
        # Linear pool of two joints with the same pre-report BHB and report marginals.
        zero=conditional(ctx["c"],torch.zeros_like(theta),k)
        pred=zero+f*(conditional(ctx["c"],theta,k)-zero)
        return score(k,pred,ctx["c"])
    if k==3:return ctx["base"]+f*(selection(ctx["base"],ctx["px"],theta)-ctx["base"])
    return joint_energy(ctx["worlds"],ctx["c"]["x"],theta,f)

def guard(pred,k,person,w,gain):
    w=w/w.sum()
    if k==3:
        # Re-rank within each patient bootstrap sample at the exact same budget.
        ids,ix=person.unique(return_inverse=True)
        rng=torch.Generator(device=w.device).manual_seed(45981)
        pulls=torch.randint(len(ids),(1000,len(ids)),device=w.device,generator=rng)
        count=w.new_zeros(1000,len(ids)).scatter_add_(1,pulls,torch.ones_like(pulls,dtype=w.dtype))
        ww=torch.cat((w[None],count[:,ix]*w[None]));ww=ww/ww.sum(1,keepdim=True)
        losses=[]
        for s in pred.T:
            _,idx=(-s).unique(sorted=True,return_inverse=True)
            mass=ww@torch.nn.functional.one_hot(idx).double()
            start=mass.cumsum(1)-mass
            allocated=ww*((.5-start)/mass.clamp_min(1e-24)).clamp(0,1)[:,idx]
            losses.append(-(allocated@gain-.5*(ww@gain)))
        vec=torch.stack(losses,1);means=vec[0];best=int(means.argmin())
        se=(vec[1:]-vec[1:,best:best+1]).std(0)
    else:
        ids,ix=person.unique(return_inverse=True)
        total=w.new_zeros(len(ids)).scatter_add_(0,ix,w)
        by=w.new_zeros(len(ids),len(GRID)).index_add_(0,ix,pred*w[:,None])/total[:,None]
        means=by.mean(0);best=int(means.argmin());se=(by-by[:,best:best+1]).std(0)/math.sqrt(len(ids))
    chosen=int((means-means[best]<=se+1e-10).nonzero()[0])
    return GRID[chosen],dict(losses=means.tolist(),paired_se_to_best=se.tolist())

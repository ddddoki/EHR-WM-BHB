"""Task-specific heads, all conditional on the same pre-report BHB law."""
import math
import torch
from chemistry import transport,transform,ridge,optimize
from laws import params,post_context,scores,design,prior_u
from residuals import worlds,budget_loss

def read_design(d,chem,y,order):
    g=d["g"]; t=d["dt"]
    zeros=[t.new_zeros(len(t),k) for k in (12,10,18)]
    return design(g,d["law"],d["kn"],y,order),params(g,zeros,t,())

def report(d,chem,grid,frac):
    dg,pars=grid
    m,L,T=transport(d,chem,frac)
    r=transform(d["panel"][:,None],d["g"]["center"],m,L,T,True)[:,0]
    return scores(post_context(d["g"],r,pars,1-d["u3"]),dg)

def joint_axes(d,chem,world,frac):
    m,L,T=transport(d,chem,frac);center=d["g"]["center"]
    l,r=[world["world"+str(j)] for j in (0,1)]
    def change(a):
        return torch.cat((transform(a[:,:,:3],center,m,L,T,False),a[:,:,3:]),-1)
    l=change(l);r=change(r)
    rng=torch.Generator(device=l.device).manual_seed(3126)
    perm=torch.randperm(l.shape[1],device=l.device,generator=rng)
    a=l-world["target"][:,None];b=r-world["target"][:,None];delta=l-r[:,perm]
    def f(v):return torch.cat((v.abs(),v[:,:,:3].norm(dim=2,keepdim=True),v.norm(dim=2,keepdim=True)),2)
    return .5*(f(a)+f(b)-f(delta)).mean(1)

def policy_x(d,chem,base,v):
    lag=d["dt"];s=chem["s"][:,1:];m=chem["mu"]
    return torch.stack((torch.ones_like(lag),lag.tanh(),(lag>.25).double(),2*d["u3"]-1,v.tanh(),base,
            m[:,3].tanh(),(m[:,1]-m[:,2]-m[:,3]).tanh(),s.mean(1).tanh(),(v*lag).tanh()),1)

def policy_model(x,base,gain,w,it):
    # Smooth local utility with an explicit budget term and horizon interaction.
    init=x.new_zeros(x.shape[1])
    def loss(t):
        signal=(x@t).tanh()
        rank=base+.5*signal
        err=torch.nn.functional.smooth_l1_loss(signal,gain,beta=.35,reduction="none")
        return w@err/w.sum()+.65*budget_loss(rank,gain,w)+.023*t.square().sum()
    return optimize(init,loss,it)

def risk_x(d,chem,old):
    lag=d["dt"];sur=(d["panel"]-chem["mu"][:,1:])/chem["s"][:,1:]
    logit=torch.logit(old.clamp(1e-5,1-1e-5))
    return torch.stack((torch.ones_like(old),logit.tanh(),lag.tanh(),(lag>.25).double(),
          (2*d["u3"]-1),sur[:,2].tanh(),(sur[:,0]-sur[:,1]-sur[:,2]).tanh(),
          (lag*sur[:,2]).tanh()),1)
def risk(x,base,t,f):
    v=torch.logit(base.clamp(1e-10,1-1e-10))
    return (v+f*.95*(x@t).tanh()).sigmoid()
def fit_risk(x,base,event,w,it):
    return optimize(x.new_zeros(x.shape[1]),lambda t:w@(risk(x,base,t,1.)-event).square()/w.sum()+.010*t.square().sum(),it)

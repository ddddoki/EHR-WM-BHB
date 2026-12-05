"""Rank bridge, conditional GP/report-class likelihoods and protected nuisance spline."""
import math
from functools import lru_cache
import numpy as np
import torch
C=math.log(2*math.pi)
K=(0.,.1,.25,.5,.75,.9,1.)

def td(x):return torch.as_tensor(x,device="cuda",dtype=torch.float64)
def cdf(law,x):
    w,m,s=law
    return (w[:,None]*torch.special.ndtr((x[:,:,None]-m[:,None])/s[:,None])).sum(-1)

def pdf(law,x):
    w,m,s=law
    return (w[:,None]*torch.exp(-.5*((x[:,:,None]-m[:,None])/s[:,None]).square())/(math.sqrt(2*math.pi)*s[:,None])).sum(-1)

def invcdf(law,u):
    w,m,s=law
    l=(m-12*s).min(1).values[:,None].expand_as(u);h=(m+12*s).max(1).values[:,None].expand_as(u)
    for _ in range(41):
        mid=(l+h)*.5;right=cdf(law,mid)<u
        l=torch.where(right,mid,l);h=torch.where(right,h,mid)
    return (h+l)*.5

def interp(x,axis,values,linear_tail=False):
    i=(x.contiguous().unsqueeze(-1)>=axis[:,None,1:]).sum(-1).clamp_max(axis.shape[1]-2)
    lo=axis.gather(1,i);step=(values.gather(1,i+1)-values.gather(1,i))/(axis.gather(1,i+1)-lo)
    v=values.gather(1,i)+(x-lo)*step
    if linear_tail:
        outside=(x<axis[:,:1])|(x>axis[:,-1:])
        v=torch.where(outside,x,v);step=torch.where(outside,1.,step)
    return v,step

def calibrated(logits,n,lam):
    base=td(K).expand(len(n),-1)
    inc=(base.diff().log()+logits.double()).softmax(1)
    g=(lam*n/(n+2))[:,None]
    v=torch.cat((base[:,:1],inc.cumsum(1)),1)
    return base,base+g*(v-base)

def get_geom(j):
    w,x,L,m,b,s=j; center=(w[:,:,None]*x).sum(1)
    off=torch.linalg.solve_triangular(L,(x-center[:,None]).transpose(1,2),upper=False).transpose(1,2)
    _,sv,vt=torch.linalg.svd(torch.cat((off,b),1),full_matrices=False)
    imax=vt.abs().argmax(-1,keepdim=True);vt=vt*vt.gather(-1,imax).sign()
    off=off@vt.transpose(1,2);br=b@vt.transpose(1,2)
    live=sv[:,-1]>1e-7*sv[:,0].clamp_min(1)
    t=(s.square()+br.square().sum(2)).sqrt()
    return dict(w=w,center=center,L=L,V=vt,off=off,b=br,m=m,s=s,t=t,live=live)

def coordinates(g,r):
    z=torch.linalg.solve_triangular(g["L"],(r-g["center"][:,None]).transpose(1,2),upper=False).transpose(1,2)
    return z@g["V"].transpose(1,2)

def physical(g,z):return (z@g["V"])@g["L"].transpose(1,2)+g["center"][:,None]

def params(g,feat,dt,mode):
    active=g["live"];d=len(dt)
    use=torch.ones(d,3,device=dt.device,dtype=torch.float64);use[:,2]=active
    a,b,h=[f.double() for f in feat]
    mu=a[:,:3].tanh()*.85*use
    tau=.08+torch.nn.functional.softplus(a[:,9:11]).cumsum(1)
    coeff=.8*a[:,3:6].tanh()*torch.exp(-dt[:,None].abs()/tau[:,[0,1,1]])*use
    noise=(.6*a[:,6:9].tanh()*use).exp()
    cm=b[:,:3].tanh()*.75*use;sep=b[:,3:6].tanh()*1.3*use
    cs=(.6*b[:,6:9].tanh()*use).exp()
    rho=torch.sigmoid(a[:,11]-1.) if 2 in mode else torch.zeros_like(dt)
    alpha=torch.sigmoid(b[:,9]-1.) if 4 in mode else torch.zeros_like(dt)
    return dict(mu=mu,coef=coeff,noise=noise,cm=cm,sep=sep,cs=cs,rho=rho,alpha=alpha,
                spline=h if 5 in mode else torch.zeros_like(h),null=~active)

def spline(v,z,par,inverse=False):
    # One set of knots per sampled report, conditioned on its two informative coordinates.
    h=par["spline"].reshape(len(z),3,6)
    act=h[:,None,0]+h[:,None,1]*z[:,:,:1].tanh()+h[:,None,2]*z[:,:,1:2].tanh()
    inc=(act.tanh()*.9*par["null"][:,None,None]).softmax(-1)*8
    axis=td(np.linspace(-4,4,7)).expand(z.shape[0]*z.shape[1],-1)
    y=torch.cat((inc[:,:,:1]*0-4,-4+inc.cumsum(-1)),2).reshape(-1,7)
    a,b=(y,axis) if inverse else (axis,y)
    out,der=interp(v.reshape(-1,1),a,b,True)
    return out.reshape_as(v),der.reshape_as(v)

def prior_u(law,kn,ly):return interp(cdf(law,ly),*kn)[0].clamp(1e-14,1-1e-14)
def from_u(law,kn,u):return invcdf(law,interp(u,kn[1],kn[0])[0])

def post_context(g,r,par,p_hi):
    z=coordinates(g,r[:,None]);nu,der=spline(z[:,:,2],z,par,True)
    z=torch.cat((z[:,:,:2],nu[:,:,None]),2)[:,0]
    delta=z[:,None]-g["off"]
    logits=g["w"].clamp_min(1e-30).log()-.5*(delta.square().sum(2)+3*C)
    ref=(logits.softmax(1),g["m"]+(delta*g["b"]).sum(2),g["s"])
    v=(z-par["mu"])/par["noise"];a=par["coef"]/par["noise"]
    var=1/(1+a.square().sum(1));mean=var*(a*v).sum(1)
    lg=-.5*(3*C+v.square().sum(1)-mean.square()/var-var.log())-par["noise"].log().sum(1)
    class_logs=[]
    for sg in (-1,1):
        vv=(z-par["cm"]-sg*par["sep"])/par["cs"]
        class_logs.append(-.5*(3*C+vv.square().sum(1))-par["cs"].log().sum(1))
    rho=par["rho"];al=par["alpha"]
    mass=torch.stack(((1-al)*(1-rho),(1-al)*rho,al*(1-p_hi),al*p_hi),1)
    ll=torch.stack((logits.logsumexp(1),lg,*class_logs),1)+torch.where(mass>0,mass.clamp_min(1e-300).log(),-torch.inf)
    lognorm=ll.logsumexp(1)+der[:,0].log()-g["L"].diagonal(dim1=-2,dim2=-1).log().sum(1)
    return ref,mean,var.sqrt(),ll.softmax(1),lognorm

def post_cdf(context,u,yb,u3):
    ref,mean,sd,mass,_=context
    v=torch.special.ndtr((torch.special.ndtri(u.clamp(1e-14,1-1e-14))-mean[:,None])/sd[:,None])
    low=(u/u3[:,None].clamp_min(1e-14)).clamp(0,1)
    high=((u-u3[:,None])/(1-u3[:,None]).clamp_min(1e-14)).clamp(0,1)
    return sum(vv*mass[:,i:i+1] for i,vv in enumerate((cdf(ref,yb),v,low,high)))

def sobol(n,seed):
    return torch.quasirandom.SobolEngine(9,scramble=True,seed=seed).draw(n,dtype=torch.float64).cuda().clamp(1e-12,1-1e-12)

def sample(g,law,kn,par,u3,grid):
    u=grid[None].expand(len(u3),-1,-1)
    normal=torch.special.ndtri(u[:,:,2:6]);k=(u[:,:,1,None]>g["w"].cumsum(1)[:,None]).sum(2).clamp_max(g["w"].shape[1]-1)
    def pick(t):return t.gather(1,k[:,:,None].expand(-1,-1,3)) if t.ndim==3 else t.gather(1,k)
    refz=pick(g["off"])+normal[:,:,:3]
    yb=pick(g["m"])+(normal[:,:,:3]*pick(g["b"])).sum(2)+normal[:,:,3]*pick(g["s"])
    rank=cdf((g["w"],g["m"],g["t"]),yb).clamp(1e-14,1-1e-14)
    alt=u[:,:,0]<par["alpha"][:,None]
    gp=(~alt)&(u[:,:,0]<par["alpha"][:,None]+(1-par["alpha"][:,None])*par["rho"][:,None])
    uu=torch.where(alt|gp,u[:,:,6],rank)
    gz=par["mu"][:,None]+par["coef"][:,None]*torch.special.ndtri(u[:,:,6,None])+par["noise"][:,None]*normal[:,:,:3]
    cz=par["cm"][:,None]+torch.where(u[:,:,6,None]>=u3[:,None,None],1.,-1.)*par["sep"][:,None]+par["cs"][:,None]*normal[:,:,:3]
    z=torch.where(alt[:,:,None],cz,torch.where(gp[:,:,None],gz,refz))
    nu,_=spline(z[:,:,2],z,par)
    rp=physical(g,torch.cat((z[:,:,:2],nu[:,:,None]),2))
    return rp,from_u(law,kn,uu)

@lru_cache(maxsize=12)
def gauss(n):
    x,w=np.polynomial.legendre.leggauss(n)
    return td((x+1)/2),td(w/2)

def qgrid(y,n):
    u,w=gauss(n);y=y[:,None]
    return torch.cat((y*u,y+u/(1-u)),1),torch.cat((y*w,(w/(1-u).square()).expand(len(y),-1)),1)

def design(g,law,kn,y,n):
    x,w=qgrid(y,n);ly=torch.cat((x.log(),y.log()[:,None],torch.full_like(y[:,None],math.log(3))),1)
    u=prior_u(law,kn,ly);yb=invcdf((g["w"],g["m"],g["t"]),u)
    return u,yb,w

def scores(ctx,design):
    u,yb,w=design;before=u[:,:-2];indicator=torch.arange(w.shape[1],device=w.device)>=w.shape[1]//2
    after=post_cdf(ctx,u,yb,u[:,-1])
    blind=((before-indicator.double()).square()*w).sum(1)
    read=((after[:,:-2]-indicator.double()).square()*w).sum(1)
    return blind,read,1-after[:,-1]

def energy(g,law,kn,par,u3,truth,sd,n=8192):
    scale=td([1,1,1,1/sd])
    worlds=[]
    for seed in (7101,9337):
        # Separate scrambled grids evaluate the first expectation. A joint independent
        # eight-dimensional pairing is obtained below by random permutation.
        r,y=sample(g,law,kn,par,u3,sobol(n,seed))
        worlds.append(torch.cat((r,y[:,:,None]),2)*scale)
    gen=torch.Generator(device="cuda").manual_seed(3126)
    perm=torch.randperm(n,device="cuda",generator=gen)
    return .5*sum((w-truth[:,None]*scale).norm(dim=2).mean(1) for w in worlds)-.5*(worlds[0]-worlds[1][:,perm]).norm(dim=2).mean(1)

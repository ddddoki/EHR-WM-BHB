"""Evidence calibration and a Brier-targeted branch coupling on the retained joint."""
import torch
from torch import nn


def expanded(source):
    w,x,L,m,b,s=source
    return w/w.sum(1,keepdim=True),x,L,m,b[:,None].expand_as(x),s[:,None].expand_as(m)


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.theta=nn.Parameter(torch.zeros(2,2,dtype=torch.float64))

    def forward(self,joint,fresh):
        w,x,L,m,b,s=joint
        z=2*fresh[:,-1]-1
        log_gain=.6*(self.theta[0]+z[:,None]*self.theta[1]).tanh()
        c=(w[:,:,None]*x).sum(1,keepdim=True)
        centers=c+(x-c)*log_gain[:,0].exp()[:,None,None]
        ratio=b/s[:,:,None]*log_gain[:,1].exp()[:,None,None]
        total=(b.square().sum(2)+s.square()).sqrt()
        noise=total/(1+ratio.square().sum(2)).sqrt()
        return w,centers,L,m,noise[:,:,None]*ratio,noise


def pair_exchange(joint,alpha):
    w,x,L,m,b,s=joint
    # Give i the same marginal probability as a panel branch and as a BHB branch.
    # Exchange precisely the same probability between i->j and j->i.
    moved=alpha*torch.minimum(w,w.flip(1))
    return (torch.cat((w-moved,moved),1),x.repeat(1,2,1),L,torch.cat((m,m.flip(1)),1),
            b.repeat(1,2,1),s.repeat(1,2))


def fit_brier(p0,p1,event,w,person,seed):
    delta=p1-p0
    _,idx=torch.unique(person,sorted=True,return_inverse=True)
    n=int(idx.max())+1
    def per_patient(value):
        return w.new_zeros(n).scatter_add_(0,idx,w*value)*n/w.sum()
    num=per_patient(delta*(event-p0));den=per_patient(delta.square())
    rng=torch.Generator(device=w.device).manual_seed(seed+492)
    boot=torch.randint(n,(8192,n),device=w.device,generator=rng)
    def estimate(a,b):return a/(1.10*b+1e-4)
    plug=estimate(num.mean(),den.mean())
    vals=estimate(num[boot].mean(1),den[boot].mean(1))
    q=torch.quantile(vals,w.new_tensor([.2,.5,.8]))
    return q[0].clamp(0,1),dict(unconstrained=float(plug),bootstrap=q.tolist(),
                                  mean_absolute_probability_contrast=float(w@delta.abs()/w.sum()))

"""Task residuals accepting frozen parent forecasts."""
import math
import torch
from torch import nn


def prob(law):
    w,m,s=law
    return ((w/w.sum(1,keepdim=True))*torch.special.ndtr((m-math.log(3))/s)).sum(1)


def features(task,source,d,history):
    q=d["q"].double()
    one=torch.ones_like(q[:,0]); short=(-3*(q[:,0]-q[:,2]).clamp_min(0)).exp()
    sparse=history(d)[:,1]
    if task==1:
        w,m,s=source
        w=w/w.sum(1,keepdim=True);mean=(w*m).sum(1)
        spread=(w*(s.square()+(m-mean[:,None]).square())).sum(1).sqrt()
        return torch.stack((one,sparse,(spread-1).clamp(-2,2),q[:,0]),1)
    if task==3:
        return torch.stack((one,short-.5,sparse-.5,(source[:,0]-.5)*2),1)
    if task==5:
        return torch.stack((one,sparse-.5),1)
    # Innovations are in coordinates of the frozen panel law, after report arrival.
    w,x,L=d["pi"],d["xm"],d["L"]
    center=(w[:,:,None]*x).sum(1)/w.sum(1,keepdim=True)
    z=torch.linalg.solve_triangular(L,(d["panel"].double()-center).unsqueeze(-1),upper=False).squeeze(-1)
    return torch.cat((one[:,None],z.tanh(),short[:,None]),1)


class AddOn(nn.Module):
    def __init__(self,task):
        super().__init__()
        self.task=task
        rows,columns={1:(4,2),2:(5,2),3:(4,1),4:(5,1),5:(2,9)}[task]
        self.coef=nn.Parameter(torch.zeros(rows,columns,dtype=torch.float64))

    def forward(self,parent,features,strength=1.):
        correction=strength*(features@self.coef).tanh()
        if self.task in (1,2):
            w,m,s=parent
            return w,m+.45*correction[:,:1],s*(.30*correction[:,1:]).exp()
        if self.task==3:
            return (parent[:,0]+.25*correction[:,0],)
        if self.task==4:
            # Add the exact probability change associated with shifting log odds.
            p=parent[:,0]
            delta=(1.5*correction[:,0]).expm1()
            return (p+p*(1-p)*delta/(1+p*delta),)
        w,x,L,m,b,s=parent
        shift,logs,lower=correction.split(3,dim=1)
        mat=torch.diag_embed((.35*logs).exp())
        mat[:,1,0]=.3*lower[:,0];mat[:,2,0]=.3*lower[:,1];mat[:,2,1]=.3*lower[:,2]
        return w,x+.4*shift[:,None],L@mat,m,b,s

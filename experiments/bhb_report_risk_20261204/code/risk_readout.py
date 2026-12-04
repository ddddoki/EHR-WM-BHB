"""A conditional three-state blood ketone readout with an exactly marginalized blind arm."""
import math
import torch
from torch import nn
from torch.nn import functional as F

MIX = 0.5  # Fixed before benchmarking the new model.

def histories(x,q):
    """Summaries of already returned labs, normalized with the locked training scales."""
    t,ch,val,lag=x.unbind(-1)
    sample=t*72-torch.expm1(4*lag)
    def last(c):
        mask=ch==c
        times,idx=sample.masked_fill(~mask,-1e6).max(1)
        seen=mask.any(1)
        age_weight=torch.exp(times.clamp(-144,0)/24)*seen
        value=val.gather(1,idx[:,None]).squeeze(1).clamp(-4,4)
        return value*age_weight,age_weight
    glucose,fg=last(1)
    ketone,fk=last(2)
    bicarb,fb=last(5)
    horizon=(q[:,0]-q[:,1]).clamp_min(0)
    delay=(q[:,2]-q[:,1]).clamp_min(0)
    one=torch.ones_like(horizon)
    return torch.stack((one,glucose,fg,ketone,fk,bicarb,fb,horizon,delay),1)

class ReportRiskReadout(nn.Module):
    """Ordered-probit gate conditional on report panel; all outputs use natural log BHB."""
    def __init__(self,lab_sd):
        super().__init__()
        self.register_buffer('chem_sd',torch.as_tensor(lab_sd[2:5],dtype=torch.float64))
        self.history=nn.Parameter(torch.zeros(9,dtype=torch.float64))
        self.chem=nn.Parameter(torch.tensor([-.9,-.9],dtype=torch.float64))
        self.raw_gap=nn.Parameter(torch.tensor(0.,dtype=torch.float64))
        self.low=nn.Parameter(torch.tensor(math.log(.35),dtype=torch.float64))
        self.distance=nn.Parameter(torch.tensor([1.,1.],dtype=torch.float64))
        self.shared_shift=nn.Parameter(torch.zeros(3,dtype=torch.float64))
        self.raw_sd=nn.Parameter(torch.tensor([0.,-.7,-.8],dtype=torch.float64))

    def parameters_for(self,x,q):
        h=histories(x.double(),q.double())
        gap,bic=F.softplus(self.chem).unbind()
        na,cl,co2=self.chem_sd.unbind()
        direction=torch.stack((gap*na/6,-gap*cl/6,-gap*co2/6-bic))
        beta=torch.exp(-h[:,7:8])*direction
        loc=h@self.history
        cuts=.12+F.softplus(self.raw_gap)/2
        centers=self.low+torch.cat((self.low.new_zeros(1),(.15+F.softplus(self.distance)).cumsum(0)))
        means=centers[None]+(h[:,[1,3,7]]@self.shared_shift)[:,None]
        scales=(.15+1.20*self.raw_sd.sigmoid()).expand_as(means)
        return loc,beta,cuts,means,scales

    @staticmethod
    def state_weights(loc,sd,cuts):
        low=torch.special.ndtr((-cuts-loc)/sd)
        high=torch.special.ndtr((loc-cuts)/sd)
        middle=(1-low-high).clamp_min(0.)
        p=torch.stack((low,middle,high),dim=-1)
        return p/p.sum(-1,keepdim=True)

    def conditional(self,params,panel):
        loc,beta,cuts,m,s=params
        v=loc+(beta*panel).sum(-1)
        return self.state_weights(v,torch.ones_like(v),cuts),m,s

    def marginal(self,params,joint):
        loc,beta,cuts,m,s=params
        w,xm,L,_,_,_=joint
        w=w/w.sum(-1,keepdim=True)
        v=loc[:,None]+(beta[:,None]*xm).sum(-1)
        sd=(1+torch.einsum('nij,ni->nj',L,beta).square().sum(-1)).sqrt()
        gate=self.state_weights(v,sd[:,None],cuts)
        return (w[:,:,None]*gate).sum(1),m,s

    @staticmethod
    def combine(old,extra):
        w,m,s=old
        u,a,b=extra
        return torch.cat(((1-MIX)*w/w.sum(1,keepdim=True),MIX*u),1),torch.cat((m,a),1),torch.cat((s,b),1)

    def forward(self,joint,x,q,panel):
        """Supply the paired selective joint and its actual standardized report panel."""
        from model import arms
        joint=tuple(t.double() for t in joint)
        blind,read,_=arms(joint,panel.double())
        params=self.parameters_for(x,q)
        return self.combine(blind,self.marginal(params,joint)),self.combine(read,self.conditional(params,panel.double()))

    def blind(self,joint,x,q):
        """Forecast without having access to any result of the current report."""
        w,_,_,m,b,s=(v.double() for v in joint)
        old=(w,m,(s.square()+b.square().sum(-1)).sqrt()[:,None].expand_as(m))
        return self.combine(old,self.marginal(self.parameters_for(x,q),tuple(v.double() for v in joint)))

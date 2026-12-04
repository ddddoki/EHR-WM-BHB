"""Threshold probability readouts. Both operate on forecasts; no outcome enters inference."""
import math
import torch
from torch import nn

THRESHOLD = 3.
def exceedance(distribution):
    weights,means,scales=distribution
    if torch.any(scales<=0):raise ValueError('Predictive scales must be positive')
    return ((weights/weights.sum(-1,keepdim=True))*torch.special.ndtr((means-math.log(THRESHOLD))/scales)).sum(-1)

class BrierPool(nn.Module):
    """Single convex weight shared by all D4 seeds, estimated from held-out training patients."""
    def __init__(self,ncd_weight=.5):
        super().__init__()
        self.register_buffer('ncd_weight',torch.tensor(float(ncd_weight),dtype=torch.float64))
    def forward(self,p_selective,p_ncd):
        return torch.lerp(p_selective,p_ncd,self.ncd_weight.to(p_selective))
    def read_distribution(self,selective,reference_mean,reference_sd):
        """Complete post-report marginal whose exceedance equals this risk head."""
        weights,means,scales=selective
        if reference_mean.shape!=weights.shape[:-1] or reference_sd.shape!=reference_mean.shape:
            raise ValueError('Expected a mean and standard deviation per observed report')
        if torch.any(reference_sd<=0):
            raise ValueError('Expected positive NCDSSM standard deviations')
        a=self.ncd_weight.to(weights)
        w=weights/weights.sum(-1,keepdim=True)
        return (torch.cat(((1-a)*w,torch.ones_like(w[...,:1])*a),-1),
                torch.cat((means,reference_mean.unsqueeze(-1)),-1),
                torch.cat((scales,reference_sd.unsqueeze(-1)),-1))
    @torch.no_grad()
    def fit_oof(self,ps,pn,y,weights,patients):
        # ps contains predictions for seeds x rows, pn has one prediction per row.
        delta=pn-ps
        denom=(delta.square()*weights).sum(-1).mean()
        numerator=((y-ps)*delta*weights).sum(-1).mean()
        # Four pseudo-patients of average disagreement shrink the weight towards equal pooling.
        ridge=4*denom/patients
        estimate=(numerator+.5*ridge)/(denom+ridge).clamp_min(1e-20)
        self.ncd_weight.copy_(torch.where(denom>1e-16,estimate.clamp(0,1),.5))
        return self

class BetaReadout(nn.Module):
    """Monotone, identity-centered beta calibration on the archived risk alone."""
    def __init__(self):
        super().__init__()
        self.theta=nn.Parameter(torch.zeros(3,dtype=torch.float64))
    def forward(self,p):
        p=p.clamp(1e-10,1-1e-10)
        a,b=self.theta[:2].exp()
        return torch.sigmoid(a*p.log()-b*torch.log1p(-p)+self.theta[2])
    def fit_oof(self,ps,y,weights):
        opt=torch.optim.LBFGS(self.parameters(),lr=.8,max_iter=70,tolerance_grad=1e-10,line_search_fn='strong_wolfe')
        def objective():
            opt.zero_grad(set_to_none=True)
            loss=((self(ps)-y).square()*weights).sum(-1).mean()+.025*self.theta.square().sum()
            loss.backward()
            assert torch.isfinite(loss) and torch.isfinite(self.theta.grad).all()
            return loss
        objective()
        opt.step(objective)
        return self

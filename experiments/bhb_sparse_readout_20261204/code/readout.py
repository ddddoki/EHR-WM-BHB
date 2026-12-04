"""A sparse-history BHB readout applied to a frozen four-branch forecaster.

The correction is independent of the new report conditional on the visible history.
Adding it to log BHB preserves the marginal panel distribution, the four posterior
branch masses and the within-branch log-BHB update. All outputs are mixtures of
Gaussians on log BHB and have an exact joint distribution with the panel.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn

@dataclass
class Correction:
    shift: torch.Tensor
    low_prob: torch.Tensor
    low_offset: torch.Tensor
    extra_sd: torch.Tensor

class SparseBHBReadout(nn.Module):
    def __init__(self,lab_mean,lab_sd):
        super().__init__()
        self.register_buffer('lab_mean',torch.as_tensor(lab_mean,dtype=torch.float64))
        self.register_buffer('lab_sd',torch.as_tensor(lab_sd,dtype=torch.float64))
        self.history_coef=nn.Parameter(torch.zeros(19))
        self.history_gate=nn.Parameter(torch.tensor([-.4,0.,0.,0.]))
        self.low_gate=nn.Parameter(torch.tensor([-.3,0.,0.,0.]))
        self.low_depth=nn.Parameter(torch.tensor(0.))
        self.extra_scale=nn.Parameter(torch.tensor([-1.5,0.]))
        with torch.no_grad():self.history_coef[0]=.35
    def features(self,x,groups,q,scheduled):
        dtype=self.history_coef.dtype;x=x.to(dtype);q=q.to(dtype)
        t,channel,value,lag=x.unbind(-1);valid=channel>0
        # Context is already filtered by availability time. Estimate age at the
        # cutoff from sample time, matching prepare_meta's time conventions.
        sample=t*72-torch.expm1(4*lag)
        ids=torch.arange(len(x),device=x.device)
        def recent(mask):
            times=sample.masked_fill(~mask,-1e6)
            latest,index=times.max(1);seen=mask.any(1)
            return latest,value[ids,index].clamp(-5,5),seen
        vals=[];fresh=[];trends=[]
        for j in range(1,6):
            mask=channel==j
            when,v,seen=recent(mask)
            support=torch.exp(when.clamp(-144,0)/24)*seen
            vals.append(v*support);fresh.append(support)
            if j in (1,2,5):
                older,prev,twice=recent(mask&(sample<when[:,None]-.01))
                elapsed=(when-older).clamp_min(1)
                trends.append(torch.tanh((v-prev)*6/elapsed)*support*twice)
        # Jointly observed Na, Cl and bicarbonate on the same specimen.
        size=x.shape[1]+1
        found=[];concentrations=[]
        for j in (3,4,5):
            present=channel==j;g=groups.long()
            c=torch.zeros((len(x),size),dtype=dtype,device=x.device).scatter_add_(1,g,present.to(dtype))
            sums=torch.zeros_like(c).scatter_add_(1,g,torch.where(present,value,0))
            found.append(c>0);concentrations.append((sums/c.clamp_min(1))*self.lab_sd[j-1]+self.lab_mean[j-1])
        complete=found[0]&found[1]&found[2]
        times=torch.full((len(x),size),-1e6,dtype=dtype,device=x.device)
        times.scatter_reduce_(1,groups.long(),sample.masked_fill(~valid,-1e6),reduce='amax')
        latest,ix=times.masked_fill(~complete,-1e6).max(1)
        freshness=torch.exp(latest.clamp(-144,0)/24)*complete.any(1)
        ag=concentrations[0]-concentrations[1]-concentrations[2]
        gap=((ag[ids,ix]-(self.lab_mean[2]-self.lab_mean[3]-self.lab_mean[4]))/8).clamp(-4,4)*freshness
        # Sorting distinct availability times avoids treating simultaneous
        # analytes on one report as independent longitudinal evidence.
        sorted_t=t.masked_fill(~valid,-100).sort(1).values
        num=(sorted_t[:,:1]>-99).sum(1)+((sorted_t[:,1:]>-99)&(sorted_t[:,1:]!=sorted_t[:,:-1])).sum(1)
        sparse=(num<=2).to(dtype);many=torch.log1p(num.to(dtype))/3
        one=torch.ones_like(gap)
        scheduled=torch.as_tensor(scheduled,dtype=dtype,device=x.device).expand_as(gap)
        feat=torch.stack([one,*vals,*fresh,*trends,gap,freshness,q[:,0],scheduled,(q[:,0]-q[:,2])*scheduled],1)
        return feat,torch.stack((one,sparse,many,scheduled),1),torch.stack((one,sparse,vals[0],scheduled),1)
    def correction(self,features,blind):
        x,gate,tail=features
        w,m,_=blind
        base=(w*m).sum(1)
        history=x@self.history_coef
        strength=(gate@self.history_gate).sigmoid()
        shift=strength*(history-base)
        p=.55*(tail@self.low_gate).sigmoid()
        depth=(.15+1.65*self.low_depth.sigmoid()).expand_as(shift)
        scale=.03+.90*(self.extra_scale[0]+self.extra_scale[1]*tail[:,1]).sigmoid()
        return Correction(shift,p,depth,scale)
    @staticmethod
    def apply_dist(dist,c):
        w,m,s=dist
        mass=torch.stack((1-c.low_prob,c.low_prob),1)
        offs=torch.stack((c.shift,c.shift-c.low_offset),1)
        return ((w[:,:,None]*mass[:,None]).flatten(1),(m[:,:,None]+offs[:,None]).flatten(1),
                torch.sqrt(s.square()+c.extra_sd[:,None].square()).repeat_interleave(2,1))
    @staticmethod
    def apply_joint(p,c):
        w,xm,L,m,b,s=p
        a=SparseBHBReadout.apply_dist((w,m,s[:,None].expand_as(m)),c)
        return a[0],xm.repeat_interleave(2,1),L,a[1],b,a[2][:,0]
    def forward(self,prior_joint,x,groups,q,scheduled):
        w,_,_,m,b,s=prior_joint
        marginal=(w,m,(s.square()+b.square().sum(1)).sqrt()[:,None].expand_as(m))
        c=self.correction(self.features(x,groups,q,scheduled),marginal)
        return self.apply_joint(prior_joint,c)

class FrozenD4WithReadout(nn.Module):
    """Drop-in predictor for benchmarking blind/read arms on the existing inputs."""
    def __init__(self,backbone,readout):
        super().__init__();self.backbone=backbone.eval().requires_grad_(False);self.readout=readout
    @torch.no_grad()
    def forward(self,batch,scheduled=True):
        self.backbone.eval()
        hidden,meta,n=self.backbone.encode(batch)
        raw=self.backbone.joint(hidden[:,0],meta,n,batch['q'])
        dtype=self.readout.history_coef.dtype
        raw_numeric=tuple(t.to(dtype) for t in raw)
        corrected=self.readout(raw_numeric,batch['x'],batch['group'],batch['q'],scheduled)
        return raw,corrected


"""An anchored panel/BHB joint law and blind-only sparse-history and acquisition heads."""
import math
import torch
from torch import nn


def moments(law):
    w,m,s=law;w=w/w.sum(1,keepdim=True);mu=(w*m).sum(1)
    return mu,(w*(s.square()+(m-mu[:,None]).square())).sum(1).sqrt()


def history(data):
    x=data["x"].double();d=data["draw"].long();age,ch,v,lag=x.unbind(2)
    valid=ch>0
    sample=age*72-(lag*4).expm1()
    num=torch.zeros_like(age).scatter_add_(1,(d-1).clamp_min(0),valid.double()).gt(0).sum(1)
    newest=sample.masked_fill(~valid,-72).amax(1).clamp(-72,0)
    # Same-channel two-distinct-sample contrasts, including split report arrivals.
    trends=[]
    for channel in (1,5):
        seen=ch==channel
        last=sample.masked_fill(~seen,-1e4).amax(1)
        last_mask=seen&((sample-last[:,None]).abs()<1e-4)
        earlier=seen&(sample<last[:,None]-1e-3)
        prev=sample.masked_fill(~earlier,-1e4).amax(1)
        prev_mask=earlier&((sample-prev[:,None]).abs()<1e-4)
        mean=lambda m:(v*m).sum(1)/m.sum(1).clamp_min(1)
        trends.append(torch.tanh((mean(last_mask)-mean(prev_mask))*6/(last-prev).clamp_min(1))*earlier.any(1))
    return torch.stack((torch.ones_like(newest),(num<=1).double(),num.double().log1p()/3,
                        newest/72,data["q"][:,0].double(),*trends),1)


class SparseCalibration(nn.Module):
    def __init__(self):
        super().__init__();self.theta=nn.Parameter(torch.zeros(2,7,dtype=torch.float64))
    def forward(self,law,x):
        w,m,s=law;mu,_=moments(law)
        shift,logscale=(x@self.theta.T).T
        ratio=(.35*torch.tanh(logscale)).exp()[:,None]
        return w,mu[:,None]+.5*torch.tanh(shift)[:,None]+(m-mu[:,None])*ratio,s*ratio


class JointHead(nn.Module):
    def __init__(self,lab_sd,timed,fixed_axis=False):
        super().__init__()
        self.timed=timed
        self.fixed_axis=fixed_axis
        self.theta=nn.Parameter(torch.zeros(13 if timed else 9,dtype=torch.float64))
        self.register_buffer("contrast",torch.tensor([lab_sd[2],-lab_sd[3],0.],dtype=torch.float64))
    def forward(self,p,q):
        w,x,L,m,b,s=p;t=self.theta
        center=(x*(w/w.sum(1,keepdim=True))[:,:,None]).sum(1)
        axis=L.transpose(1,2)@self.contrast
        axis=axis/axis.norm(dim=1,keepdim=True).clamp_min(1e-8)
        e=torch.zeros_like(axis);e[:,2]=1.
        angle=.5*t[0].tanh()*(0 if self.fixed_axis else 1)
        rotated=angle.cos()*e+angle.sin()*axis
        offset=(x[:,:,2]-center[:,None,2])/L[:,None,2,2]
        scale=(.23*t[1:4].tanh()).exp()
        newL=L*scale[None,:,None]
        newx=center[:,None]+.25*t[4:7].tanh()+offset[:,:,None]*(newL@rotated[:,:,None]).transpose(1,2)
        coeff=t[7:9][None,:].expand(len(w),-1)
        if self.timed:
            gap=(q[:,0]-q[:,1]).clamp_min(0)*12
            decay=torch.stack(((-gap/2).exp(),(-gap/8).exp()),1)
            coeff=coeff+decay@t[9:].reshape(2,2)
        ratio=b/s[:,None]+.65*(axis*coeff[:,:1].tanh()+e*coeff[:,1:].tanh())
        total=(s.square()+b.square().sum(1)).sqrt()
        news=total/(1+ratio.square().sum(1)).sqrt()
        return w,newx,newL,m,ratio*news[:,None],news


def score_risk(law,y):
    w,m,s=law
    return ((w*torch.special.ndtr((m-math.log(3))/s)).sum(1)-(y>=3).double()).square()


def score_energy(p,panel,y,grid,logsd):
    w,x,L,m,b,s=p
    def draw(g):
        u,z=g[:,0],g[:,1:]
        index=(u[None,:,None]>w.cumsum(1)[:,None]).sum(2).clamp_max(w.shape[1]-1)
        xx=x.gather(1,index[:,:,None].expand(-1,-1,3))+z[:,:3][None]@L.transpose(1,2)
        yy=m.gather(1,index)+(z[None,:,:3]*b[:,None]).sum(2)+s[:,None]*z[:,3]
        return torch.cat((xx,(yy/logsd)[:,:,None]),2)
    a,c=draw(grid[:,:5]),draw(grid[:,5:])
    obs=torch.cat((panel,(y.log()/logsd)[:,None]),1)
    return ((a-obs[:,None]).norm(dim=2)+(c-obs[:,None]).norm(dim=2)-(a-c).norm(dim=2)).mean(1)/2


def ridge_train(x,y,w):
    w=w/w.sum();mean=w@x;sd=((x-mean).square().T@w).sqrt().clamp_min(.08)
    z=(x-mean)/sd;cov=z.T@(w[:,None]*z)
    bias=w@y
    beta=torch.linalg.solve(cov+.25*torch.eye(x.shape[1],device=x.device,dtype=x.dtype),z.T@(w*(y-bias)))
    return mean,sd,beta,bias


def ridge_predict(params,x):
    mean,sd,beta,bias=params
    return (x-mean)/sd@beta+bias

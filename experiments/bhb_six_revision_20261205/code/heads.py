import torch
from torch import nn
from modules import JointHead, history
from read_head import OrthogonalReportHead


def last_labs(data):
    time, channel, value, lag = data["x"].double().unbind(2)
    sample = time * 72 - (lag * 4).expm1()
    labs, reliability = [], []
    for j in (1, 3, 4, 5):
        seen = channel == j
        last = sample.masked_fill(~seen, -1e4).amax(1)
        use = seen & ((sample - last[:, None]).abs() < 1e-4)
        freshness = (last.clamp(max=0) / 24).exp() * seen.any(1)
        level = (value * use).sum(1) / use.sum(1).clamp_min(1)
        labs.append(level.clamp(-5, 5))
        reliability.append(freshness)
    return torch.stack(labs, 1), torch.stack(reliability, 1)


def context(data):
    level, reliability = last_labs(data)
    return torch.cat((history(data)[:, :5], level * reliability), 1)


class MarginalCalibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(2, 9, dtype=torch.float64))

    def forward(self, law, x):
        w,m,s = law
        w = w/w.sum(1,keepdim=True)
        center = (w*m).sum(1,keepdim=True)
        shift, scale = (x @ self.theta.T).T
        ratio = (.45*scale.tanh()).exp()[:,None]
        return w, center + .65*shift.tanh()[:,None] + (m-center)*ratio, s*ratio


class PanelCalibration(nn.Module):
    def __init__(self, sd, mixture):
        super().__init__()
        self.original = JointHead(sd, True) if mixture else None
        self.third = OrthogonalReportHead(sd[2],sd[3])
        self.coeff = nn.Parameter(torch.zeros(4,3,dtype=torch.float64))
        self.coupling = nn.Parameter(torch.zeros(2,3,dtype=torch.float64))

    def forward(self, p, q, labs, fresh, sparse):
        if self.original is not None:
            p = self.original(p,q)
        w,x,L,m,b,s = self.third(p,q,sparse)
        center = (w[:,:,None]*x).sum(1) / w.sum(1,keepdim=True)
        gain, spread, lower, bias = self.coeff.tanh()
        gap = (q[:,0]-q[:,1]).clamp_min(0)
        offset = .65*gain*fresh[:,1:]*(labs[:,1:]-center).clamp(-5,5) + .25*bias
        tri = torch.diag_embed((.45*spread).exp()).clone()
        tri[1,0],tri[2,0],tri[2,1] = (.45*lower).unbind()
        newL = L @ tri
        ratio = b/s[:,None] + .65*(self.coupling[0] + (-3*gap[:,None]).exp()*self.coupling[1]).tanh()
        total = (s.square()+b.square().sum(1)).sqrt()
        noise = total/(1+ratio.square().sum(1)).sqrt()
        return w,x+offset[:,None],newL,m,noise[:,None]*ratio,noise


class RiskCalibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(6,dtype=torch.float64))

    def forward(self, logit, panel, gap):
        features = torch.cat((torch.ones_like(gap[:,None]),logit[:,None].clamp(-5,5),
                              panel.clamp(-5,5),gap[:,None]),1)
        return (logit+1.5*(features@self.theta).tanh()).sigmoid()

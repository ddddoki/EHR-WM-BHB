"""Coherent informative and weakly informative electrolyte regimes."""
import math

import torch
from torch import nn


def center(w, values):
    return (w[:, :, None] * values).sum(1)


def before(source):
    w, _, _, m, beta, s = source
    return w, m, (s.square() + beta.square().sum(1)).sqrt()[:, None].expand_as(m)


class ReportLaw(nn.Module):
    def __init__(self):
        super().__init__()
        self.weak_rate = nn.Parameter(torch.zeros(3, dtype=torch.float64))
        self.cross = nn.Parameter(torch.zeros(4, 3, dtype=torch.float64))
        self.branch = nn.Parameter(torch.zeros(3, dtype=torch.float64))
        self.noise = nn.Parameter(torch.zeros(2, 3, dtype=torch.float64))
        self.reversion = nn.Parameter(torch.zeros(3, dtype=torch.float64))

    def forward(self, source, features, level):
        w, x, L, m, beta, s = source
        w = w / w.sum(1, keepdim=True)
        ones, short, sparse, risk, bicarbonate = features["context"].T
        rate_x = torch.stack((ones, short, sparse), 1)
        weak = .45 * (rate_x @ self.weak_rate - 1.5).sigmoid()
        total = (s.square() + beta.square().sum(1)).sqrt()
        # Whiten by the original panel Cholesky, then regress X on standardized log BHB.
        corr = beta / total[:, None]
        eye = torch.eye(3, device=L.device, dtype=L.dtype)
        conditional = eye - corr[:, :, None] * corr[:, None, :]
        ordinary_center = x
        if level >= 4:
            ctx = torch.stack((ones, short, risk, bicarbonate), 1)
            corr = corr + .65 * (ctx @ self.cross).tanh()
            contrast = (m - (w*m).sum(1,keepdim=True)) / total[:, None]
            direction = L @ (.4*self.branch.tanh())
            ordinary_center = x + contrast.clamp(-3,3)[:, :, None] * direction[:, None]
        if level >= 5:
            scale = (.55 * (self.noise[0] + features["fresh"]*self.noise[1]).tanh()).exp()
            conditional = conditional * scale[:, :, None] * scale[:, None, :]
            residual = (features["latest"] - center(w,x)).clamp(-4,4) * features["fresh"]
            ordinary_center = ordinary_center + (.65*self.reversion.tanh()*residual)[:, None]
        # Conditional noise is positive definite and independent of the cross-covariance.
        tri = torch.linalg.cholesky(conditional + corr[:, :, None] * corr[:, None, :])
        normalized = torch.linalg.solve_triangular(tri, corr.unsqueeze(-1), upper=False).squeeze(-1)
        b = total[:, None] * normalized
        noise = total * (1-normalized.square().sum(1)).clamp_min(1e-12).sqrt()
        normal = (w, ordinary_center, L@tri, m, b, noise)
        broad_center = center(w,x)[:, None].expand_as(x)
        broad = (w, broad_center, 2*L, m, torch.zeros_like(beta), total)
        return normal, broad, weak


def pack(normal, broad, weak):
    parts=[]
    for law, mass in ((normal, 1-weak), (broad, weak)):
        w,x,L,m,b,s=law
        k=w.shape[1]
        parts.append((mass[:,None]*w,x,L[:,None].expand(-1,k,-1,-1),m,
                      b[:,None].expand(-1,k,-1),s[:,None].expand_as(w)))
    return tuple(torch.cat(pair,1) for pair in zip(*parts))


def condition(joint, panels):
    """Condition on one or more possible reports per patient."""
    w,x,L,m,b,s=joint
    z=torch.linalg.solve_triangular(L[:,None],(panels[:,:,None]-x[:,None]).unsqueeze(-1),upper=False).squeeze(-1)
    loglik=w.clamp_min(1e-30).log()-L.diagonal(dim1=-2,dim2=-1).log().sum(-1)
    logits=loglik[:,None]-.5*z.square().sum(-1)
    post=(logits.softmax(-1),m[:,None]+(b[:,None]*z).sum(-1),s[:,None].expand_as(logits))
    return post,-torch.logsumexp(logits,-1)


def risk(law):
    w,m,s=law
    return (w*torch.special.ndtr((m-math.log(3))/s)).sum(-1)


def draw(law, grid, logsd):
    w,x,L,m,b,s=law
    u,z=grid[:,0],grid[:,1:]
    ix=(u[None,:,None]>w.cumsum(1)[:,None]).sum(-1).clamp_max(w.shape[1]-1)
    panel=x.gather(1,ix[:,:,None].expand(-1,-1,3))+z[:,:3][None]@L.transpose(1,2)
    bhb=m.gather(1,ix)+(z[None,:,:3]*b[:,None]).sum(-1)
    return torch.cat((panel,((bhb+z[None,:,3]*s[:,None])/logsd)[:,:,None]),-1)


def energy(normal,broad,weak,grid,panel,y,logsd):
    # Stratifying both draws keeps gradients for the mixture weights.
    obs=torch.cat((panel,(y.log()/logsd)[:,None]),1)
    left=[draw(law,grid[:,:5],logsd) for law in (normal,broad)]
    right=[draw(law,grid[:,5:],logsd) for law in (normal,broad)]
    masses=[1-weak,weak]
    first=sum(t*((a-obs[:,None]).norm(dim=2)+(c-obs[:,None]).norm(dim=2)).mean(1)
              for t,a,c in zip(masses,left,right))
    second=sum(u*v*(a-c).norm(dim=2).mean(1) for u,a in zip(masses,left) for v,c in zip(masses,right))
    return .5*(first-second)

"""Train a panel-only encoder and constrained report assimilation on the locked training fold."""
import argparse, hashlib, json, math, os, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / 'bhb_large_pretrain_20261204'
sys.path.insert(0, str(PREV))
from network import Net, blind, conditional, bh_loss
from evaluate_gpu import task as diagnose

MODES = ('prior-S1-off', 'free-S1-update', 'gated-S1-update', 'gated-G4-update', 'gated-D4-update')

def emit(event, **values):
    print(json.dumps(dict(event=event, time=time.time(), **values),allow_nan=False),flush=True)

def data(role):
    with np.load(PREV / (role+'-B.npz')) as f:
        return {k:torch.tensor(f[k], device='cuda') for k in f.files}

def old_net(seed, kind):
    d,depth,checkpoint=(32,1,f'{seed}-compact-D4-pre-B.pt') if kind=='prior' else (192,4,f'{seed}-large-P.pt')
    model=Net(d,depth).cuda()
    model.load_state_dict(torch.load(PREV/checkpoint, map_location='cuda',weights_only=True))
    return model

def panel_loss(model,x,q,y):
    g=x.new_zeros(1,5)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        xm,L,*_=model.params(x,q,g)
    z=torch.linalg.solve_triangular(L[:,0],(y-xm[:,0]).unsqueeze(-1),upper=False)
    return .5*z.square().sum((1,2))+L[:,0].diagonal(dim1=-2,dim2=-1).log().sum(1)

def train_panel(model,d,seed):
    opt=torch.optim.AdamW(model.parameters(),lr=.00045,weight_decay=.01)
    rng=np.random.default_rng(seed+18)
    torch.manual_seed(seed+307)
    views=144
    def step(ids,nviews,check=False):
        x,q,y,w=(d[k][ids].repeat_interleave(nviews,0) for k in ('x','q','panel','w'))
        opt.zero_grad(set_to_none=True)
        loss=(panel_loss(model,x,q,y)*w).mean()
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        if not torch.isfinite(loss):raise ValueError('nonfinite panel loss')
        if not check:opt.step()
        return loss.detach().item(),float(gn)
    # Full batch, including backward, selects a useful number of independent dropout draws.
    ids=torch.arange(128,device='cuda')
    while True:
        torch.cuda.reset_peak_memory_stats()
        try:
            elapsed=time.perf_counter()
            _,gn=step(ids,views,True)
            torch.cuda.synchronize()
            peak=torch.cuda.max_memory_allocated()/2**30
            emit('batch_check',views=views,active_GiB=peak,seconds=time.perf_counter()-elapsed,gradient=gn)
            break
        except torch.cuda.OutOfMemoryError:
            if views<=4:raise
            views=max(4,views-24)
        finally:opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    torch.manual_seed(seed+307)
    n=len(d['x']);total=22*math.ceil(n/128);i=0
    for ep in range(22):
        torch.cuda.reset_peak_memory_stats();t=time.perf_counter();loss_sum=0
        for ix in np.array_split(rng.permutation(n),[128,256]):
            if not len(ix): continue
            for group in opt.param_groups:
                group['lr']=.00045*min(1,(i+1)/min(10,total*.1))*(.2+.8*(1+math.cos(math.pi*i/total))/2)
            val,_=step(torch.as_tensor(ix,device='cuda'),views)
            loss_sum+=val*len(ix);i+=1
        emit('panel_epoch',epoch=ep+1,views=views,seconds=time.perf_counter()-t,active_GiB=torch.cuda.max_memory_allocated()/2**30,nll=loss_sum/n)
    return model.eval()

@torch.no_grad()
def features(d,prior,panel,geom):
    w,m,s=blind(prior.params(d['x'],d['q'],geom))
    mu=(w*m).sum(1)
    sd=(w*(s.square()+(m-mu[:,None]).square())).sum(1).sqrt()
    xm,L,*_=panel.params(d['x'],d['q'],geom[:1]*0)
    q=d['q']
    x=d['x']
    n=(x[:,:,1]>0).sum(1).float()
    # Covariates known before the report is read: lag since report, panel sample time,
    # history depth, and the compact prior. Never use realized panel or BHB here.
    cov=torch.stack((q[:,0]-q[:,2],q[:,1],q[:,0],torch.log1p(n)/4,mu.clamp(-3,3)/3,sd.clamp(0,3)/3),1)
    return mu,sd,xm[:,0],L[:,0],cov

class Anchor(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias=nn.Parameter(torch.zeros(()));self.log_scale=nn.Parameter(torch.zeros(()))
    def forward(self,mu,sd):
        return mu+.5*self.bias.tanh(),sd*torch.exp(.35*self.log_scale.tanh())

class Update(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.slope=nn.Linear(6,3);self.gate=nn.Linear(6,1);self.offset=nn.Parameter(torch.zeros(2))
        for p in self.parameters():nn.init.zeros_(p)
        nn.init.constant_(self.gate.bias,-1.)
    def forward(self,features,anchor):
        mu,sd,xm,L,cov=features
        mu,sd=anchor(mu,sd)
        raw=self.slope(cov)
        rho=.97*raw/(1+raw.square().sum(-1,keepdim=True)).sqrt()
        if self.mode.startswith('gated'):rho=rho*torch.sigmoid(self.gate(cov))
        if self.mode.startswith('prior'):rho=rho*0
        four=self.mode.split('-')[1]!='S1'
        support=mu.new_tensor([-3.,-1.,1.,3.])/math.sqrt(5) if four else mu.new_zeros(1)
        # Shared branch variance is explicit. The whole mixture has the same blind log-BHB mean and variance.
        strength=.55*torch.sigmoid(self.offset) if four else self.offset*0
        a,b=strength.unbind()
        u=mu.new_tensor([0.,0.,-1.]) if 'D4' in self.mode else mu.new_tensor([1.,1.,-1.])/math.sqrt(3)
        within=torch.eye(3,device=mu.device)-(1-(1-a.square()).sqrt())*torch.outer(u,u)
        px=xm[:,None]+(L@u)[:,None,:]*a*support[None,:,None]
        fac=(L@within)[:,None,:,:].expand(-1,len(support),-1,-1)
        # G4's symmetric shrink factor is not triangular. Rewrite in Cholesky coordinates
        # so both inference and training use the same whitening convention.
        fac=torch.linalg.cholesky(fac@fac.transpose(-1,-2))
        m=mu[:,None]+sd[:,None]*b*support
        rem=sd*(1-b.square()).sqrt()
        beta=(rem[:,None]*rho)[:,None,:].expand(-1,len(support),-1)
        noise=(rem*(1-rho.square().sum(-1)).clamp_min(1e-6).sqrt())[:,None].expand_as(m)
        return (px,fac,m,beta,noise),rho
def fit_readout(mode,features,d,anchor):
    u=Update(mode).cuda()
    if mode.startswith('prior'):return u
    opt=torch.optim.AdamW(u.parameters(),lr=.015,weight_decay=.01)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        par,rho=u(features,anchor)
        post,pnll=conditional(par,d['panel'])
        loss=(d['w']*(.5*bh_loss(blind(par),d['y'])+.5*bh_loss(post,d['y'])+.15*pnll)).mean()
        if mode.startswith('gated'):loss=loss+.02*(rho.square().sum(1)*d['w']).mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(u.parameters(),2.,error_if_nonfinite=True);opt.step()
    return u
def run(seed):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True
    torch.manual_seed(seed);os.chdir(HERE)
    train=data('train')
    geom=torch.tensor(json.loads((PREV/'geometry.json').read_text())['D4'],device='cuda')
    prior=old_net(seed,'prior').eval()
    panel=old_net(seed,'panel')
    emit('training_start',seed=seed,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=torch.__version__)
    panel=train_panel(panel,train,seed)
    torch.save(panel.state_dict(),f'{seed}-panel.pt')
    feat=features(train,prior,panel,geom)
    anchor=Anchor().cuda();opt=torch.optim.Adam(anchor.parameters(),lr=.02)
    for _ in range(80):
        opt.zero_grad(set_to_none=True);m,s=anchor(*feat[:2])
        loss=(bh_loss((torch.ones_like(m[:,None]),m[:,None],s[:,None]),train['y'])*train['w']).mean()+.01*(anchor.bias.square()+anchor.log_scale.square())
        loss.backward();opt.step()
    anchor.requires_grad_(False)
    fits={mode:fit_readout(mode,feat,train,anchor) for mode in MODES}
    val=data('inner_validation');vf=features(val,prior,panel,geom)
    for mode,u in fits.items():
        tag=f'{seed}-{mode}'
        torch.save(dict(anchor=anchor.state_dict(),update=u.state_dict()),tag+'-B.pt')
        shutil.copyfile(PREV/f'{seed}-compact-D4-pre-A-inner_validation-pred_PRIVATE.npz',tag+'-A-inner_validation-pred_PRIVATE.npz')
        for role,X in [('train',feat),('inner_validation',vf)]:
            with torch.no_grad():
                par,rho=u(X,anchor)
                if not all(torch.isfinite(t).all() for t in par):raise ValueError('nonfinite parameter')
                np.savez_compressed(tag+'-B-'+role+'-pred_PRIVATE.npz',**{k:p.cpu().numpy() for k,p in zip(('xm','L','ym','beta','s'),par)})
                if role=='train':
                    b=blind(par);mean=(b[0]*b[1]).sum(1);var=(b[0]*(b[2].square()+(b[1]-mean[:,None]).square())).sum(1)
                    m,s=anchor(*feat[:2]);torch.testing.assert_close(mean,m);torch.testing.assert_close(var,s.square(),atol=1e-5,rtol=1e-5)
                    emit('module',seed=seed,mode=mode,rho_mean=float(rho.norm(dim=-1).mean()),branch_strength=(.55*u.offset.sigmoid()).tolist() if 'S1' not in mode else [0,0])
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
            diagnose(tag+'-B',role)
            emit('diagnosed',mode=mode,role=role,seconds=time.perf_counter()-t,active_GiB=torch.cuda.max_memory_allocated()/2**30)
    (HERE/f'done-{seed}').write_text('ok\n')
if __name__=='__main__':
    run(int(sys.argv[1]))


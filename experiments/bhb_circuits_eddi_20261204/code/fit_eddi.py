"""Panel-level adaptation of EDDI's Partial VAE and Lindley chain-rule estimator."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import ndtri
from scipy.stats import qmc
from fit_circuits import cases,fit_weights,key

def inputs(rows,include_outputs):
    features=[]
    for r in rows:
        row=[]
        for j in range(5):
            v=[(t,x[j]) for t,x in r['seq'] if x[j] is not None]
            row.extend([np.log1p(len(v)),v[-1][1] if v else np.nan,
                        np.mean([a for _,a in v]) if v else np.nan,-v[-1][0] if v else np.nan])
        row.extend([r['ps'],r['c']-r['ps'],r['t']-r['c']])
        row.extend([*r['px'],np.log(r['y'])] if include_outputs else [np.nan]*4)
        features.append(row)
    return np.array(features)

class PanelVAE(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.feature=nn.Parameter(torch.randn(d,10)*.2)
        self.bias=nn.Parameter(torch.randn(d,1)*.2)
        self.embed=nn.Linear(12,32)
        self.enc=nn.Sequential(nn.Linear(32,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,16))
        self.dec=nn.Sequential(nn.Linear(8,50),nn.ReLU(),nn.Linear(50,100),nn.ReLU(),nn.Linear(100,2*d))
    def posterior(self,x,mask):
        b=self.bias.expand(x.shape[:-1]+self.bias.shape)
        xx=x.unsqueeze(-1)
        phi=self.embed(torch.cat([xx,xx*self.feature,b],-1)).relu()
        m,lv=self.enc((phi*mask[...,None]).sum(-2).relu()).chunk(2,-1)
        return m,lv.clamp(-8,5)
    def decode(self,z):
        m,l=self.dec(z).chunk(2,-1)
        return m,.18+F.softplus(l)

def kl(p,q):
    m,l=p;a,b=q
    return .5*(b-l+(l-b).exp()+(m-a).square()*(-b).exp()-1).sum(-1)

@torch.no_grad()
def acquisition(model,x,mask,seed,logn=10):
    # No patient-specific panel or terminal value is available here.
    assert not mask[:,-4:].any() and not x[:,-4:].any()
    u=qmc.Sobol(12,scramble=True,seed=seed+1907).random_base2(logn)
    eps=torch.tensor(ndtri(u),dtype=x.dtype)
    scores=[];half=[]
    for start in range(0,len(x),8):
        batch=x[start:start+8];observed=mask[start:start+8]
        prior=model.posterior(batch,observed);m,l=prior
        z=m[:,None,:]+(.5*l).exp()[:,None,:]*eps[None,:,:8]
        dm,ds=model.decode(z)
        simulated=dm[:,:,-4:]+ds[:,:,-4:]*eps[None,:,8:]
        # PointNet allows the four posteriors to share a single history embedding.
        bs,n=z.shape[:2]
        base=batch[:,None,:].expand(bs,n,-1).clone();base[:,:,-4:]=simulated
        mm=observed[:,None,:].expand_as(base).clone()
        panel_mask=mm.clone();panel_mask[:,:,-4:-1]=1
        target_mask=mm.clone();target_mask[:,:,-1]=1
        joint_mask=panel_mask.clone();joint_mask[:,:,-1]=1
        post_panel=model.posterior(base,panel_mask)
        post_y=model.posterior(base,target_mask);post_xy=model.posterior(base,joint_mask)
        reward=kl(post_panel,(m[:,None],l[:,None]))-kl(post_xy,post_y)
        scores.extend(reward.mean(1).tolist());half.extend(reward[:,:n//2].mean(1).tolist())
    return np.array(scores),np.array(half)

def run(args):
    torch.set_num_threads(2);torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    tr,va,*_=cases(args.cases,'B');raw=inputs(tr,True);w=fit_weights(tr)
    def moments(j):
        ok=np.isfinite(raw[:,j]);v=raw[ok,j];ww=w[ok]
        m=np.average(v,weights=ww);return m,max(.05,np.sqrt(np.average((v-m)**2,weights=ww)))
    mu,sd=np.array([moments(j) for j in range(raw.shape[1])]).T
    def tensors(arr):
        return torch.tensor(np.nan_to_num((arr-mu)/sd),dtype=torch.float32),torch.tensor(np.isfinite(arr),dtype=torch.float32)
    x,mask=tensors(raw);model=PanelVAE(x.shape[1]);opt=torch.optim.Adam(model.parameters(),lr=.001)
    ws=torch.tensor(w/w.mean(),dtype=x.dtype);losses=[]
    for epoch in range(90):
        order=rng.permutation(len(x));total=0
        for start in range(0,len(x),32):
            ix=order[start:start+32];xx=x[ix];mm=mask[ix]
            # Random partial observations; the three report features are a group.
            seen=(torch.rand_like(mm)>.2).float()*mm
            seen[:,-4:-1]=(torch.rand(len(ix),1)>.5).float()
            seen[:,-1]=(torch.rand(len(ix))>.5).float()
            mp,lv=model.posterior(xx,seen);z=mp+(.5*lv).exp()*torch.randn_like(mp)
            dm,ds=model.decode(z)
            loss=(((((xx-dm)/ds).square()*.5+ds.log())*mm).sum(1)+.5*(mp.square()+lv.exp()-1-lv).sum(1))
            loss=(loss*ws[ix]).mean();opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();total+=loss.item()*len(ix)
        losses.append(total/len(x))
    model.eval();args.out.mkdir(exist_ok=True,parents=True)
    torch.save(dict(state=model.state_dict(),mu=mu.tolist(),sd=sd.tolist()),args.out/f'{args.seed}-EDDI-weights_PRIVATE.pt')
    arrays={}
    for split,rows in [('train',tr),('val',va)]:
        xx,mm=tensors(inputs(rows,False))
        full,half=acquisition(model,xx,mm,args.seed)
        assert np.isfinite(full).all()
        arrays[split]=full;arrays[split+'_half']=half;arrays[split+'_keys']=np.array([key(r) for r in rows])
    np.savez_compressed(args.out/f'{args.seed}-EDDI_PRIVATE.npz',**arrays)
    (args.out/f'{args.seed}-EDDI-fit.json').write_text(json.dumps(dict(seed=args.seed,rows=len(tr),patients=len({r['pid'] for r in tr}),loss=losses,nparams=sum(p.numel() for p in model.parameters()))))
    print('Finished EDDI',args.seed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cases',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True);run(p.parse_args())

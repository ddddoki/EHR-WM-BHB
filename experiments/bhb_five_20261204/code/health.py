"""HealthArc timestamp-wise BHB reproduction; implement equations 5–13 and Appendix A."""
import math,os
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel,AutoTokenizer

def mlp(i,h,o):
    return nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Linear(h,o))

class LowRank(nn.Module):
    def __init__(self,base,rank=8):
        super().__init__()
        self.base=base; self.a=nn.Linear(base.in_features,rank,bias=False,dtype=base.weight.dtype)
        self.b=nn.Linear(rank,base.out_features,bias=False,dtype=base.weight.dtype)
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        return self.base(x)+self.b(self.a(x))

NAMES=['Glucose','Beta-hydroxybutyrate','Sodium','Chloride','Bicarbonate']
UNITS=['mmol/L','mmol/L','mmol/L','mmol/L','mmol/L']
def serialize(v):
    return '; '.join(f'{NAMES[j]}: {(math.exp(a) if j<2 else a):.6g} {UNITS[j]}' for j,a in enumerate(v) if a is not None)

class HealthArc(nn.Module):
    def __init__(self):
        super().__init__()
        path=Path(os.environ['BHB_QWEN'])
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.encoder=AutoModel.from_pretrained(path,torch_dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa')
        self.encoder.requires_grad_(False)
        for layer in self.encoder.layers:
            for name in ['q_proj','k_proj','v_proj','o_proj']:
                setattr(layer.self_attn,name,LowRank(getattr(layer.self_attn,name)))
        self.encoder.config.use_cache=False
        self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        e=self.encoder.config.hidden_size;z=256
        self.z0=nn.Parameter(torch.zeros(z))
        # All static and intervention inputs are absent, hence shared static context and zero control.
        self.context=nn.Parameter(torch.zeros(192))
        self.flow=mlp(z+192,128,z)
        nn.init.normal_(self.flow[-1].weight,std=.0005);nn.init.zeros_(self.flow[-1].bias)
        self.predict_obs=mlp(z,256,e);self.norm_e=nn.LayerNorm(e);self.norm_z=nn.LayerNorm(z)
        self.correct=mlp(z+e,256,z);self.gate=nn.Linear(e,z,bias=False)
        self.posterior=mlp(z,128,2*z);self.read=mlp(z+3,128,1)
        self.alpha=nn.Parameter(torch.zeros(()))
        self.text_cache={}
    def embed(self,texts,device):
        distinct=list(dict.fromkeys(texts))
        if not distinct:return {}
        out={}
        for i in range(0,len(distinct),16):
            chunk=distinct[i:i+16]
            if not self.training and all(s in self.text_cache for s in chunk):
                out.update({s:self.text_cache[s] for s in chunk});continue
            tok=self.tokenizer(chunk,padding=True,return_tensors='pt').to(device)
            enc=self.encoder(**tok).last_hidden_state
            idx=(tok.attention_mask*torch.arange(enc.shape[1],device=device)[None]).max(1).values
            v=F.normalize(enc[torch.arange(len(chunk),device=device),idx].float(),dim=-1)
            out.update(zip(chunk,v.unbind()))
            if not self.training:self.text_cache.update(zip(chunk,v.detach().unbind()))
        return out
    def drift(self,z):
        return self.flow(torch.cat((z,self.context.expand(len(z),-1)),dim=-1))
    def propagate(self,z,h):
        steps=h.detach().ceil().long().clamp_min(1)
        dt=(h/steps)[:,None]
        for i in range(int(steps.max())):
            a=self.drift(z);b=self.drift(z+dt*a/2);c=self.drift(z+dt*b/2);d=self.drift(z+dt*c)
            z=z+(i<steps[:,None])*dt*(a+2*b+2*c+d)/6
        return z
    def forward(self,t,x,m,rows):
        b=len(rows);device=t.device
        sequences=[[serialize(v) for _,v in r['seq']] for r in rows]
        embed=self.embed([s for seq in sequences for s in seq],device)
        z=self.z0.expand(b,-1);hist=z.new_zeros(b)
        last=t.new_tensor([r['seq'][0][0] if r['seq'] else r['c'] for r in rows])
        for k in range(max(map(len,sequences))):
            valid=m[:,k].any(1)
            now=torch.where(valid,t[:,k],last)
            z=self.propagate(z,(now-last).clamp_min(0));last=now
            tgt=torch.stack([embed[seq[k]] if k<len(seq) else torch.zeros_like(next(iter(embed.values()))) for seq in sequences])
            pred=self.predict_obs(z);e=pred.shape[-1]
            res=self.norm_e(tgt)-self.norm_e(pred)
            step=self.correct(torch.cat((self.norm_z(z),res),-1))*self.gate(res).tanh()
            z=z+step*valid[:,None]
            hist+=F.smooth_l1_loss(F.layer_norm(pred,(e,)),F.layer_norm(tgt.detach(),(e,)),reduction='none').mean(1)*valid
        cutoff=t.new_tensor([r['c'] for r in rows]);h=t.new_tensor([r['t']-r['c'] for r in rows])
        z=self.propagate(z,(cutoff-last).clamp_min(0))
        mean,logs=self.posterior(z).chunk(2,-1);sigma=.1*logs.clamp(-4,3).exp()
        prior_kl=.5*((mean/.1).square()+(sigma/.1).square()-1-2*(sigma/.1).log()).mean(-1)
        z=z+mean+(sigma*torch.randn_like(sigma) if self.training else 0.)
        z=self.propagate(z,h)
        has=m[:,:,1].bool().any(1)
        idx=(m[:,:,1]*torch.arange(m.shape[1],device=device)).max(1).values.long()
        anchor=x[torch.arange(b,device=device),idx,1]*has
        y=self.read(torch.cat((z,has[:,None].float(),anchor[:,None],h[:,None]/12),-1))[:,0]
        y=torch.where(has,anchor+(1-(-F.softplus(self.alpha)*h).exp())*y,y)
        reg=.1*hist/t.new_tensor([max(1,len(s)) for s in sequences])+.01*prior_kl+.001*self.drift(z).square().mean(1)
        return y,None,reg


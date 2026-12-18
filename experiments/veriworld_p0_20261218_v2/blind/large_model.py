"""Sparse report encoder, patient routing and the five task-specific models."""
import math
import torch
from torch import nn
from torch.nn import functional as F

def mlp(i,h,o):
    return nn.Sequential(nn.Linear(i,h),nn.GELU(),nn.Linear(h,o))

class Block(nn.Module):
    def __init__(self,d,f,heads):
        super().__init__();self.heads=heads
        self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d)
        self.l1=nn.LayerNorm(d);self.l2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,f),nn.GELU(),nn.Dropout(.1),nn.Linear(f,d))
    def forward(self,x,mask):
        b,t,d=x.shape
        q,k,v=self.qkv(self.l1(x)).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask[:,None])
        h=x+F.dropout(self.out(a.transpose(1,2).reshape(b,t,d)),.1,self.training)
        return h+F.dropout(self.ff(self.l2(h)),.1,self.training)

class Encoder(nn.Module):
    def __init__(self,d,compact):
        super().__init__();self.var=nn.Embedding(5,d);self.cls=nn.Parameter(torch.zeros(d))
        self.phi=nn.Linear(8,d);self.meta=nn.Linear(12,d);self.norm=nn.LayerNorm(d)
        self.blocks=nn.ModuleList(Block(d,(3 if compact else 4)*d,d//32) for _ in range(4))
    def forward(self,x,group,draw,visibility=None,channel_axis=False):
        t,c,v,lag=x.unbind(-1);valid=c>0
        if visibility is not None:valid=valid&visibility
        count=valid.sum(1).float()
        sample=torch.zeros((len(x),x.shape[1]+1),device=x.device).scatter_add_(1,draw.long(),valid.float())
        n=(sample[:,1:]>0).sum(1).float()
        last=[];num=[]
        for ch in range(1,6):
            mask=valid&(c==ch);num.append(mask.sum(1).float());last.append(torch.where(mask,t,-2.).amax(1))
        st=torch.stack(last,1);nums=torch.stack(num,1)
        stats=torch.cat((st,torch.log1p(nums)/4,torch.log1p(count[:,None])/4,torch.log1p(n[:,None])/4),1)
        meta=torch.stack((torch.log1p(n)/4,torch.log1p(count)/4,(nums>0).float().mean(1),st.amax(1),(nums[:,1]>0).float(),torch.where(valid,t,0.).amin(1)),1)
        feat=torch.stack((v.clamp(-8,8),t,lag,torch.sin(6.28*t),torch.cos(6.28*t),torch.exp((4*t).clamp(max=3)),t-(4*lag).expm1()/72,valid.float()),-1)
        z=self.phi(feat)+self.var((c.long()-1).clamp(0,4))
        z=torch.cat(((self.cls+self.meta(stats))[:,None],z),1)
        keys=F.pad(valid,(1,0),value=True)
        def axis(ids):
            aligned=ids[:,:,None]==ids[:,None,:]
            m=F.pad(aligned,(1,0,1,0),value=False)
            m[:,0,:]=True
            m[:,:,0]=True
            return m&keys[:,None,:]
        local=axis(group)
        temporal=axis(c) if channel_axis else keys[:,None,:]
        for i,blk in enumerate(self.blocks):z=blk(z,local if i%2==0 else temporal)
        return self.norm(z),meta,n

def qf(q):
    t,s,r=q.unbind(1)
    return torch.stack((t,s,r,t-s,t-r,r-s,torch.sin(t*3.14),torch.cos(t*3.14)),1)

def append_report(x,g,draw,q,panel):
    b=len(x);item=torch.zeros((b,3,4),device=x.device)
    item[:,:,0]=q[:,2:3]/6;item[:,:,1]=torch.arange(3,6,device=x.device)
    item[:,:,2]=panel;item[:,:,3]=torch.log1p((12*(q[:,2]-q[:,1])).clamp_min(0))[:,None]/4
    return torch.cat((x,item),1),torch.cat((g,(g.amax(1,keepdim=True)+1).expand(-1,3)),1),torch.cat((draw,(draw.amax(1,keepdim=True)+1).expand(-1,3)),1)

class Model(nn.Module):
    def __init__(self,name):
        super().__init__();self.name=name;main=name=='main';self.d=224 if main else 192
        self.enc=Encoder(self.d,not main)
        dims={'main':16,'s1':5,'s2':15,'s3':1,'s4':11,'s5':16}
        self.head=mlp(self.d+8,224 if main else 128,dims[name])
        if main:
            self.router=mlp(self.d+6,64,5);self.value=mlp(self.d+4,32,1)
            self.pop=nn.Parameter(torch.zeros(4))
        if name in ('main','s2','s5'):
            rank=3 if name=='s5' else 2
            self.loadings=nn.Parameter(torch.randn(5,rank)*.12);self.tau=nn.Parameter(torch.linspace(-1.,0.,rank))
        with torch.no_grad():
            self.head[-1].weight.mul_(.15);self.head[-1].bias.zero_()
    def encode(self,d,vis=None):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=d['x'].is_cuda):
            z,meta,n=self.enc(d['x'],d['group'],d['draw'],vis,self.name in ('s3','s4'))
        return z.float(),meta,n
    def marginal(self,h,q):
        v=self.head(torch.cat((h,qf(q)),1));k=2 if self.name=='s1' else 4
        m=.45+2.8*torch.tanh(v[:,:k]/2.8)
        sd=.20+1.4*torch.sigmoid(v[:,k:2*k])
        w=F.pad(v[:,2*k:],(0,1)).softmax(-1)
        return w,m,sd
    def joint(self,h,meta,n,q):
        main=self.name=='main';rank=self.loadings.shape[1]
        def read(t):
            a=torch.stack((t,t,t),1)
            return self.head(torch.cat((h,qf(a)),1))
        # A fixed zero target coordinate for all supervised and held-out rows.
        target=torch.zeros_like(q[:,1])
        ps=read(q[:,1]);yt=read(target)
        scale=lambda v:.25+F.softplus(v)
        xs=3*torch.tanh(ps[:,2:5]/3);ym=.45+3*torch.tanh(yt[:,1]/3)
        lx=self.loadings[2:5][None]*scale(ps[:,10:10+rank])[:,None]
        ly=self.loadings[1]*scale(yt[:,10:10+rank])
        tau=.03+torch.cumsum(F.softplus(self.tau),0)
        decay=torch.exp(-(target[:,None]-q[:,1:2]).abs()/tau)
        noise=torch.diag_embed(scale(ps[:,7:10]))
        c=.65*torch.tanh(ps[:,10+rank:13+rank])
        noise=noise.clone();noise[:,1,0]=c[:,0];noise[:,2,0]=c[:,1];noise[:,2,1]=c[:,2]
        L=torch.linalg.cholesky(lx@lx.transpose(-1,-2)+noise@noise.transpose(-1,-2))
        cross=(lx*(ly*decay)[:,None]).sum(-1)
        beta=torch.linalg.solve_triangular(L,cross[:,:,None],upper=False).squeeze(-1)
        var=scale(yt[:,6]).square()+ly.square().sum(-1)
        sd=(var-beta.square().sum(-1)).clamp_min(.025).sqrt()
        if main:
            a=self.router(torch.cat((h,meta),1));g=(n/(n+2))*a[:,4].sigmoid()
            w=(1-g[:,None])*self.pop.softmax(0)+g[:,None]*a[:,:4].softmax(1)
            support=h.new_tensor([-3,-1,1,3])/math.sqrt(5)
            offx=.26*torch.sigmoid(ps[:,-1])*2;offy=.675*torch.sigmoid(yt[:,-1])*2
            xm=xs[:,None]-support[None,:,None]*offx[:,None,None]*L[:,:,2][:,None]
            m=ym[:,None]+offy[:,None]*support
        else:
            w=torch.ones_like(ym[:,None]);xm=xs[:,None];m=ym[:,None]
        return w,xm,L,m,beta,sd
def arms(p,x):
    w,xm,L,m,b,s=p
    z=torch.linalg.solve_triangular(L[:,None],(x[:,None]-xm).unsqueeze(-1),upper=False).squeeze(-1)
    ll=-.5*z.square().sum(-1)-L.diagonal(dim1=-2,dim2=-1).log().sum(1)[:,None]-1.5*math.log(2*math.pi)
    logw=w.clamp_min(1e-20).log()+ll
    return (w,m,(s.square()+b.square().sum(-1)).sqrt()[:,None].expand_as(m)),(logw.softmax(1),m+(b[:,None]*z).sum(-1),s[:,None].expand_as(m)),-logw.logsumexp(1)

def crps(dist,y):
    w,m,s=dist
    z=(y.log()[:,None]-m)/s
    e=(m+.5*s.square()).exp()
    scale=(s[:,:,None].square()+s[:,None,:].square()).sqrt()
    part=e[:,:,None]*torch.special.ndtr((m[:,None,:]-m[:,:,None]-s[:,:,None].square())/scale)
    emin=2*(w[:,:,None]*w[:,None,:]*part).sum((1,2))
    return (w*(y[:,None]*(2*torch.special.ndtr(z)-1)-2*e*torch.special.ndtr(z-s))).sum(-1)+emin
def bh_loss(d,y):
    w,m,s=d
    logp=torch.logsumexp(w.clamp_min(1e-30).log()-s.log()-.5*((y.log()[:,None]-m)/s).square(),1)
    return crps(d,y)/3.104-.08*logp


def preloss(net,teacher,aux,b,thresholds):
    x=b['x'];group=b['group'].long();valid=x[:,:,1]>0
    generator=torch.rand((len(x),x.shape[1]+1),device=x.device)
    seen=torch.zeros_like(generator).scatter_add_(1,group,valid.float())>0
    ranks=generator.masked_fill(~seen,2.).argsort(1).argsort(1)
    draw=torch.rand(len(x),1,device=x.device)
    # Fit the masking distribution only on in-fold natural B windows.
    cap=torch.where(draw<thresholds[0],1,torch.where(draw<thresholds[1],2,999))
    richest=valid&~((torch.rand(len(x),1,device=x.device)<.5)&(x[:,:,1]==2))
    hide=richest&((ranks.gather(1,group)>=cap)|(torch.rand_like(x[:,:,0])<.15))
    vis=richest&~hide
    # Richer teacher and student are both restricted to the same historical cutoff.
    inp=dict(b,x=x.clone());inp['x'][:,:,2]=x[:,:,2].masked_fill(~vis,0)
    z,_,_=net.encode(inp,vis)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
        tz,_,_=teacher(x,group,b['draw'],richest,net.name in ('s3','s4'))
    distill=(F.normalize(aux['pred'](z[:,0]),dim=-1)-F.normalize(tz[:,0].float(),dim=-1)).square().sum(-1)
    rec=F.smooth_l1_loss(aux['rec'](z[:,1:]).squeeze(-1),x[:,:,2].clamp(-8,8),reduction='none')
    eye=torch.eye(4,device=x.device).expand(len(x),-1,-1)
    fut=aux['future'](torch.cat((z[:,:1].expand(-1,4,-1),eye,b['ftime'][:,:,None]),-1))
    m,s=fut.unbind(-1);s=.15+F.softplus(s)
    fl=.5*((b['fval'].clamp(-8,8)-m)/s).square()+s.log()
    return (rec*hide).sum(1)/hide.sum(1).clamp_min(1)+(fl*b['fmask']).sum(1)/b['fmask'].sum(1).clamp_min(1)+.25*distill*(hide.any(1)&vis.any(1))

def sup(net,b,task,anchor=None):
    name=net.name;y=b['y']
    z,meta,n=net.encode(b);h=z[:,0];p=net.joint(h,meta,n,b['q'])
    if anchor is not None:
        with torch.no_grad():
            zz,meta0,n0=anchor.encode(b)
            w0,_,_,m0,b0,s0=anchor.joint(zz[:,0],meta0,n0,b['q'])
            var0=b0.square().sum(1)+s0.square()
        _,xm,factor,_,beta,_=p
        norm=beta.square().sum(1).clamp_min(1e-12)
        beta=beta*torch.sqrt((.98*var0/norm).clamp(max=1))[:,None]
        p=(w0,xm,factor,m0,beta,(var0-beta.square().sum(1)).clamp_min(1e-9).sqrt())
    a,e,pn=arms(p,b['panel'])
    reg=y*0.
    if name=='main':
        w=p[0].clamp_min(1e-9);reg=.015*(w*(w.log()-net.pop.log_softmax(0))).sum(1)
    if task=='A':return bh_loss(a,y)+reg
    loss=.5*(bh_loss(a,y)+bh_loss(e,y))+.15*pn+reg+.015*net.loadings[1].square().mean()
    return loss

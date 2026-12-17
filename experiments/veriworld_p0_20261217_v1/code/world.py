import math,time,sys,os,json,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.functional import softplus
os.umask(0o077)
torch.set_num_threads(1)
torch.set_float32_matmul_precision('high')
t=time.monotonic()
def log(event,**kw):print(json.dumps(dict(event=event,sec=round(time.monotonic()-t,2),**kw)),flush=True)
def gpu(x):return torch.as_tensor(x,device="cuda",dtype=torch.float32)
def split_data(k):
    arr=np.fromfile('cases_PRIVATE.bin',np.float32).reshape(-1,202)
    a=gpu(arr[arr[:,0]==k])
    spl=[torch.where(a[:,1]==j)[0] for j in range(3)]
    tr=spl[0];q=a[:,2:5];p=a[:,5:8];y=a[:,8].log()
    assert ((q[:,0]>q[:,2])&(q[:,2]>=q[:,1])&(q[:,1]>0)).all()
    q=q.clone(); q[:,0]=0.; assert (q[:,0]==0).all()
    x=a[:,10:].reshape(len(a),48,4)
    ix=x[:,:,0].long();v=x[:,:,1].clamp_min(.0001).log()
    xt=v[tr];jt=ix[tr];stat=gpu([[0,1]]*12)
    for l in range(1,11):
        z=xt[jt==l]
        if len(z)>2: stat[l]=torch.stack([z.mean(),z.std().clamp_min(.05)])
    xv=torch.stack([((v-stat[:,0][ix])/stat[:,1][ix]).clamp(-5,5),x[:,:,2],x[:,:,3].clamp(0,2)],2)
    cen=p[tr].median(0).values;scale=(p[tr]-cen).abs().median(0).values.clamp_min(1)*1.4826
    r=(p-cen)/scale
    ym=y[tr].mean();ys=y[tr].std().clamp(.12,1.)
    return (q,ix,xv),spl,r,(y-ym)/ys,ym,ys
class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.types=nn.Embedding(12,32);self.feat=nn.Linear(3,32)
        self.query=nn.Linear(3,32)
        self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,.1,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.out=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.SiLU(),nn.Linear(64,48))
        self.register_buffer('bias',gpu([-.9,-.3,.3,.9]))
    def forward(self,x,idx):
        q,j,v=[a[idx] for a in x]
        z=torch.cat((self.query(q)[:,None],self.types(j)+self.feat(v)),1)
        mask=torch.cat((j[:,:1]<0,j==0),1)
        z=self.enc(z,src_key_padding_mask=mask)[:,0]
        u=self.out(z).view(-1,4,12)
        lw=u[:,:,0].log_softmax(1)
        a=3*torch.tanh(u[:,:,1:4]/3)
        s=.10+1.9*torch.sigmoid(u[:,:,4:7]-.5)
        m=(u[:,:,7]+self.bias).sort(1).values.clamp(-4,4)
        b=.65*torch.tanh(u[:,:,8:11])
        sy=.08+1.45*torch.sigmoid(u[:,:,11]-.4)
        return lw,a,s,m,b,sy
def cond(f,r):
    lw,a,s,m,b,sy=f
    e=(r[:,None,:]-a)/s
    lp=lw-(s.log()+.5*e.square()).sum(-1)
    return lp.log_softmax(1),m+(e*b).sum(-1),sy,lp.logsumexp(1)
def marginal(f):
    lw,a,s,m,b,sy=f
    return lw,m,(sy.square()+b.square().sum(-1)).sqrt()
def logden(w,m,s,y):return (w-s.log()-.5*((y[:,None]-m)/s).square()).logsumexp(1)
def loss(f,r,y):
    w,m,s,l=cond(f,r.clamp(-6,6));y=y.clamp(-5,5)
    return (-logden(w,m,s,y)-.35*l-.6*logden(*marginal(f),y)).mean()
def train(k,seed,data,probe=False):
    torch.manual_seed(seed);x,(tr,dv,te),r,y,ym,ys=data
    model=World().cuda()
    assert next(model.parameters()).is_cuda
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    if probe:
        z=tr[:16];l=loss(model(x,z),r[z],y[z]);l.backward()
        assert l.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        log('probe_pass',card=torch.cuda.get_device_name(),memory=int(torch.cuda.max_memory_allocated()/2**20));return
    best=1e10
    for ep in range(1,17):
        model.train()
        for j in tr[torch.randperm(len(tr),device='cuda')].split(384):
            opt.zero_grad(set_to_none=True)
            l=loss(model(x,j),r[j],y[j]);l.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step()
        model.eval()
        with torch.no_grad():
            score=float(sum(loss(model(x,j),r[j],y[j])*len(j) for j in dv.split(512))/len(dv))
            if score<best:
                best=score;state=copy.deepcopy(model.state_dict());epoch=ep
            if ep in (1,4,8,16):log('epoch',k=k,seed=seed,ep=ep,dev=score)
    model.load_state_dict(state)
    path=Path(f'{k}_{seed}_PRIVATE.pt')
    torch.save(dict(model=state,epoch=epoch,score=best),path.with_suffix('.part'));path.with_suffix('.part').replace(path)
    log('frozen',k=k,seed=seed,best_epoch=epoch,peak=int(torch.cuda.max_memory_allocated()/2**20))
def fit(k,probe):
    data=split_data(k)
    for seed in (1204,4921,7351):
        if not Path(f'{k}_{seed}_PRIVATE.pt').exists() or probe:train(k,seed,data,probe)
        if probe:break
if __name__=='__main__':
    log('started',pid=os.getpid())
    fit(8,True)
    for k in sys.argv[1:]:fit(int(k),False)
    log('finished')


"""CircuITS adaptation for the BHB hidden-time nested folds.

Reproduces legacy/circfit.py and legacy/run.py training and value scoring,
replacing the target query time by zero before fitting and scoring.
"""
import itertools
import numpy as np
import torch
from circfit import batch
from circuit_law import CircuitLaw, uniforms
from src.circuits.circuits import CircuITS

def encode(a,tr,ix):
    w=a['w'][tr].copy()
    v=a['y']
    y=v+np.log(-np.expm1(-v))
    assert y.shape==(len(tr),) and np.isfinite(y).all()
    mu=np.zeros(5);sd=np.ones(5)
    mu[1]=np.average(y,weights=w)
    sd[1]=max(.1,np.sqrt(np.average((y-mu[1])**2,weights=w)))
    raw=a['ev'][tr]
    for j in (0,2,3,4):
        z=raw[:,:,1][raw[:,:,0]==j+1]
        assert len(z)>1 and np.isfinite(z).all()
        mu[j],sd[j]=z.mean(),max(.1,z.std())
    assert np.isfinite(mu).all() and np.isfinite(sd).all()
    def row(i,response):
        # Query columns are BHB at a fixed coordinate, then the three
        # electrolytes at the recorded panel collection time.
        tq,ps,release=a['q'][i]
        assert tq==0 and 0<ps<=release+1e-8
        q=[(0.,1)]+[(ps,j) for j in (2,3,4)]
        hist=[]
        for ch,val,t in a['ev'][i]:
            if not ch:continue
            j=int(ch-1)
            assert j in (0,2,3,4) and -1.001<=t<=0
            hist.append((float(t*72)/12,j,(val-mu[j])/sd[j]))
        hist.sort(key=lambda x:(x[0],x[1]))
        assert len(hist)==len(set((t,j) for t,j,_ in hist))
        return hist,q,response
    target=np.column_stack([(y-mu[1])/sd[1],(a['panel']-mu[2:])/sd[2:]])
    train=[row(i,z) for i,z in zip(tr,target,strict=True)]
    # batch() requires a width-four array for every query. These placeholders
    # only determine its shape, and are discarded before the model call.
    test=[row(i,np.zeros(4)) for i in ix]
    return train,test,w/w.mean(),mu,sd

def train(rows,w,seed,probe):
    torch.manual_seed(seed)
    net=CircuITS(5,32,2,dict(context_dim=32,mlp_layers=2,mlp_dim=32,flow_layers=1,flow_hid_dim=8),
                 device='cuda',components=2).cuda()
    net.activate_copula()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    rng=np.random.default_rng(seed)
    for ep in range(24):
        net.train()
        order=rng.permutation(len(rows))
        for offset in range(0,len(rows),32):
            ids=order[offset:offset+32]
            x,m,q,mq,y=batch(rows,ids,'cuda')
            losses=net.jnll(x,m,q,mq,y)/q.shape[1]
            loss=(losses*torch.as_tensor(w[ids],device='cuda',dtype=y.dtype)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
            if probe and ep==0 and offset==0:
                assert loss.isfinite() and loss.is_cuda and norm>0
                print('CircuITS GPU_GRADIENT_PASS',flush=True)
            opt.step()
    return net.eval()

@torch.no_grad()
def laws(net,rows,mu,sd):
    for off in range(0,len(rows),32):
        ids=range(off,min(off+32,len(rows)))
        x,m,q,mq,_=batch(rows,ids,'cuda')
        ctx,sw,fw=net.encoder(x,m,q,mq)
        ctx=torch.stack(ctx.chunk(2,dim=-1),2)
        params=net.DSF.marginal_conditioner(ctx).cpu().numpy()
        comp=[]
        for state in itertools.product(range(2),repeat=q.shape[1]):
            leaf=torch.zeros(len(ids),2,5,device='cuda')
            for j,c in enumerate(state):leaf[:,1-c,j+1]=-1e6
            comp.append(net.circuit(leaf,sw,fw))
        weights=torch.stack(comp,-1).exp().cpu().numpy()
        assert abs(weights.sum(-1)-1).max()<1e-5
        for v,w in zip(params,weights,strict=True):yield CircuitLaw(v,w,mu,sd)

def compute(kind,a,tr,ix,probe):
    assert kind=='CircuITS'
    rows,test,w,mu,sd=encode(a,tr,ix)
    out=[]
    for seed in (1204,4921,7351):
        net=train(rows,w,seed,probe)
        probe=False
        u=uniforms(seed)
        assert len(u)==8192
        vals=[law.joint(None,None,None,u)['value'] for law in laws(net,test,mu,sd)]
        assert len(vals)==len(ix) and np.isfinite(vals).all() and min(vals)>=0
        out.append(vals)
    return torch.as_tensor(np.mean(out,axis=0),device='cuda',dtype=torch.double)

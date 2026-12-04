"""BHB adapter for the upstream CircuITS encoder, sigmoid-flow leaves and SPN."""
import argparse
from collections import Counter
import gzip
import itertools
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch

SEEDS=(1204,4921,7351)

def cases(path,task):
    with gzip.open(path,'rb') as f: training,validation,mu,sd=pickle.load(f)
    select=lambda rows:[r for r in rows if r['task']==task and r['arm']=='blind']
    a,b=select(training),select(validation)
    assert all(r['t']>0 and all(t<=0 for t,_ in r['seq']) for r in a+b)
    assert not {r['pid'] for r in a}&{r['pid'] for r in b}
    return a,b,mu,sd

def fit_weights(rows):
    keys=[(r['pid'],r['win'],r['target']) for r in rows]
    copies=Counter(keys);wins=Counter((p,w) for p,w,_ in copies);pats=Counter(p for p,w in wins)
    return np.array([1/(pats[p]*wins[p,w]*copies[p,w,t]) for p,w,t in keys])

def encode(rows,mu,sd,task):
    # A stable positive transform permits finite BHB moments with sigmoid-flow tails.
    def target(y):return y+np.log(-np.expm1(-y))
    out=[]
    for r in rows:
        hist=[(t/12,j,((target(np.exp(v)) if j==1 else v)-mu[j])/sd[j])
              for t,values in r['seq'] for j,v in enumerate(values) if v is not None]
        q=[(r['t']/12,1)]
        y=[(target(r['y'])-mu[1])/sd[1]]
        if task=='B':
            assert 0<r['ps']<=r['c']+1e-8 and r['c']<r['t']
            q.extend((r['ps']/12,j) for j in (2,3,4))
            y.extend((np.asarray(r['px'])-mu[2:])/sd[2:])
        out.append((hist,q,y))
    return out

def batch(data,ids,dev):
    sub=[data[i] for i in ids];n=max(1,max(len(v[0]) for v in sub))
    x=np.zeros((len(sub),n,3),'f');m=np.zeros((len(sub),n),'f')
    for i,(h,_,_) in enumerate(sub):
        if h:x[i,:len(h)]=h;m[i,:len(h)]=1
    q=np.array([s[1] for s in sub],'f');y=np.array([s[2] for s in sub],'f')
    return [torch.from_numpy(t).to(dev) for t in (x,m,q,np.ones_like(y),y)]

def key(r):return (r['pid'],r['win'],r['target'],r['mode'])

def train(args):
    sys.path.insert(0,str(args.source.resolve()))
    from src.circuits.circuits import CircuITS
    tr,va,mu,sd=cases(args.cases,args.task)
    # All preprocessing is estimated on training patients only.
    w=fit_weights(tr);v=np.array([r['y'] for r in tr]);v+=np.log(-np.expm1(-v))
    mu=mu.copy();sd=sd.copy();mu[1]=np.average(v,weights=w)
    sd[1]=max(.1,np.sqrt(np.average((v-mu[1])**2,weights=w)))
    data=encode(tr,mu,sd,args.task);validation=encode(va,mu,sd,args.task)
    w/=w.mean()
    torch.manual_seed(args.seed);torch.set_num_threads(2);dev=args.device
    model=CircuITS(5,32,2,dict(context_dim=32,mlp_layers=2,mlp_dim=32,flow_layers=1,flow_hid_dim=8),
                   device=dev,components=2).to(dev)
    model.activate_copula()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    rng=np.random.default_rng(args.seed);log=[];start=time.monotonic()
    for epoch in range(24):
        total=0;model.train();order=rng.permutation(len(data))
        for ids in (order[i:i+32] for i in range(0,len(data),32)):
            x,m,q,mq,y=batch(data,ids,dev);losses=model.jnll(x,m,q,mq,y)/q.shape[1]
            loss=(losses*torch.tensor(w[ids],device=dev,dtype=y.dtype)).mean()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step()
            total+=float(loss.detach())*len(ids)
        log.append(total/len(data))
        if epoch%6==5:print(args.seed,args.task,epoch+1,log[-1],flush=True)
    stem=f'{args.seed}-{args.task}';out=args.out;out.mkdir(exist_ok=True,parents=True)
    torch.save(dict(state=model.state_dict(),mu=mu.tolist(),sd=sd.tolist()),out/(stem+'-weights_PRIVATE.pt'))
    model.eval()
    for stage,rows,seq in [('val',va,validation),('train',tr,data)]:
        if args.task=='A' and stage=='train':continue
        packed=[];error=0.
        with torch.no_grad():
            for k in range(0,len(seq),32):
                ids=list(range(k,min(k+32,len(seq))));x,m,q,mq,y=batch(seq,ids,dev)
                ctx,sw,fw=model.encoder(x,m,q,mq)
                ctx=torch.stack(ctx.chunk(2,dim=-1),2)
                params=model.DSF.marginal_conditioner(ctx)
                n=len(ids);nq=q.shape[1];axes=tuple(itertools.product(range(2),repeat=nq))
                norm=[]
                for state in axes:
                    leaf=torch.zeros(n,2,5,device=dev)
                    for j,c in enumerate(state):leaf[:,1-c,j+1]=-1.e6
                    norm.append(model.circuit(leaf,sw,fw))
                lw=torch.stack(norm,-1)
                assert lw.logsumexp(1).abs().max()<1e-5
                # forward_logdet reduces the final spatial dimension in the flow implementation.
                component=[]
                for j in range(nq):
                    leaf_ctx=ctx[:,j].unsqueeze(2)
                    _,ld=model.DSF.forward_logdet(leaf_ctx,y[:,j,None,None].expand(-1,2,1))
                    component.append(ld.reshape(n,2))
                expected=lw+torch.stack([sum(component[j][:,c] for j,c in enumerate(state)) for state in axes],-1)
                error=max(error,float((expected.logsumexp(1)+model.jnll(x,m,q,mq,y)).abs().max()))
                packed.append((params.cpu().numpy(),lw.exp().cpu().numpy()))
        assert error<5e-4,(error,stem)
        np.savez_compressed(out/(stem+'-'+stage+'_PRIVATE.npz'),params=np.concatenate([z[0] for z in packed]),
            weights=np.concatenate([z[1] for z in packed]),mu=mu,sd=sd,keys=np.array([key(r) for r in rows]),error=error)
    (out/(stem+'-fit.json')).write_text(json.dumps(dict(seed=args.seed,task=args.task,patients=len({r['pid'] for r in tr}),
        rows=len(tr),nparams=sum(p.numel() for p in model.parameters()),epochs=len(log),loss=log,seconds=time.monotonic()-start)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','cases','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--task',choices=['A','B'],required=True);p.add_argument('--device',default='cpu')
    train(p.parse_args())

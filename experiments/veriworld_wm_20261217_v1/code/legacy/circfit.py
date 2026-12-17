import numpy as np,torch,time,sys
from collections import Counter
from pathlib import Path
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


def train(args):
    sys.path.insert(0,str(args.source.resolve()))
    from src.circuits.circuits import CircuITS
    tr,va,mu,sd=args.cases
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

    return model.eval(),mu,sd,log

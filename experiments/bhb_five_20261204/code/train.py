"""Five-baseline fold-0 run. Each task fits its own checkpoint; validation never selects weights."""
import argparse, hashlib,json,math,os,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.special import ndtr
import torch
from cohort import assemble,raw_batch,fit_weights,patient_weights,estimate,patient_means,OUT,PRIVATE
if not os.environ.get('BHB_STAGED'):
    from models5 import GRUD,NCD,Graph,MTGP
else:
    NCD=type('Unused',(),{})
SEED=1204
EPOCHS=8
BATCH=16
def label(r):
    return (r['pid'],r['win'],r['target'],r['mode'])
def residual_fold(pid):
    return int(hashlib.sha256(('cal|'+pid).encode()).hexdigest()[:8],16)%3

def make(kind):
    if kind=='HealthArc':
        from health import HealthArc
        return HealthArc()
    return {'GRU-D':GRUD,'NCDSSM-NL':NCD,'GraFITi':Graph,'MTGP':MTGP}[kind]()

def evaluate(model,rows,mu,sd,device):
    model.eval();out=[]
    for i in range(0,len(rows),BATCH):
        sub=rows[i:i+BATCH]
        tensors=[v.to(device) for v in raw_batch(sub,mu,sd)]
        # NCDSSM linearizes dynamics using autograd even in inference.
        with torch.set_grad_enabled(isinstance(model,NCD)):
            y,scale,_=model(*tensors,sub)
        mean=y.detach().cpu().numpy()*sd[1]+mu[1]
        std=scale.detach().cpu().numpy()*sd[1] if scale is not None else np.zeros_like(mean)
        out.extend(zip(mean.tolist(),std.tolist()))
    return np.array(out)
def fit(kind,task,rows,mu,sd,device,tag):
    torch.manual_seed(SEED)
    model=make(kind).to(device)
    if kind=='HealthArc':
        groups=[{'params':[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('encoder.')],'lr':.00015},{'params':[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('encoder.')],'lr':.0003}]
        opt=torch.optim.AdamW(groups,weight_decay=.0001)
    else:opt=torch.optim.AdamW(model.parameters(),lr=.003 if kind!='NCDSSM-NL' else .002,weight_decay=.0001)
    w=fit_weights(rows);w=w/w.mean()
    rng=np.random.default_rng(SEED)
    for epoch in range(1 if kind=='HealthArc' else EPOCHS):
        model.train();loss_sum=0.
        ix=rng.permutation(len(rows))
        batchsize=8 if kind=='HealthArc' else BATCH
        for start in range(0,len(ix),batchsize):
            idx=ix[start:start+batchsize];sub=[rows[k] for k in idx]
            ts=[v.to(device) for v in raw_batch(sub,mu,sd)]
            yhat,s,reg=model(*ts,sub)
            y=yhat.new_tensor([(math.log(r['y'])-mu[1])/sd[1] for r in sub])
            obj=(y-yhat).square() if s is None else (.5*((y-yhat)/s).square()+s.log())
            if kind=='HealthArc':obj=torch.nn.functional.smooth_l1_loss(yhat,y,reduction='none')+reg;reg=0.
            loss=(obj*obj.new_tensor(w[idx])).mean()+reg
            if not torch.isfinite(loss):raise ValueError('Nonfinite training objective')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step()
            loss_sum+=loss.item()*len(sub)
        print(kind,task,tag,epoch+1,round(loss_sum/len(rows),4),flush=True)
    if tag=='all':
        save_state={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad} if kind=='HealthArc' else model.state_dict()
        torch.save({'state':save_state,'mu':mu.tolist(),'sd':sd.tolist(),'seed':SEED},PRIVATE/(kind+'-'+task+'.pt'))
    return model
def fold_scales(rows,task):
    # Estimate OOF feature scales from fitting patients only; collapse duplicate views.
    unique={ (r['pid'],r['win']): r for r in rows if r['mode']!='mask' and r['arm']=='blind' }
    channels=[[] for _ in range(5)]
    for r in unique.values():
        for _,values in r['seq']:
            for j,v in enumerate(values):
                if v is not None:channels[j].append(v)
    return np.array([np.mean(x) if x else 0. for x in channels]),np.array([max(.1,np.std(x)) if x else 1. for x in channels])

def calibrate(kind,task,train,mu,sd,device):
    residual=[];weight=[]
    w=fit_weights(train)
    for k in range(3):
        keep=[r for r in train if residual_fold(r['pid'])!=k]
        ids=[i for i,r in enumerate(train) if residual_fold(r['pid'])==k]
        held=[train[i] for i in ids]
        fold_mu,fold_sd=fold_scales(keep,task)
        model=fit(kind,task,keep,fold_mu,fold_sd,device,'oof'+str(k))
        pred=evaluate(model,held,fold_mu,fold_sd,device)[:,0]
        residual.extend(np.log([r['y'] for r in held])-pred);weight.extend(w[ids])
    ix=np.argsort(residual)
    return np.asarray(residual)[ix],np.asarray(weight)[ix]/sum(weight)
def scores(pred,rows,resids):
    for (m,s),r in zip(pred,rows):
        y=r['y']
        if resids is None:
            z=(np.log(y)-m)/s
            score=y*(2*ndtr(z)-1)-2*np.exp(m+.5*s*s)*(ndtr(z-s)+ndtr(s/np.sqrt(2))-1)
            q=np.exp(m+np.array([-1.644854,0,1.644854])*s)
        else:
            e,w=resids;draws=np.exp(m+e);cw=w.cumsum()
            score=w@abs(draws-y)-np.sum(w*draws*(2*cw-w-1))
            q=draws[np.minimum(len(w)-1,np.searchsorted(cw,[.05,.5,.95]))]
        r.update(crps=float(score),mae=abs(float(q[1])-y),coverage=float(q[0]<=y<=q[2]),width=float(q[2]-q[0]))
        assert np.isfinite(score) and score>=-1e-6
def agg(rows,field):
    return estimate(patient_means(rows,field).values())
def expected(pred0,pred1):
    m,s0=pred0.T;s1=pred1[:,1]
    if (s1>s0+1e-5).any():raise AssertionError('posterior variance increased')
    return 2*np.exp(m+.5*s0*s0)*(ndtr(s0/np.sqrt(2))-ndtr(s1/np.sqrt(2)))
def gp_values(model,rows,mu,sd,device):
    blind=[r for r in rows if r['arm']=='blind']
    staged=[dict(r,seq=r['seq']+((r['c'],(None,None,0.,0.,0.)),)) for r in blind]
    v=expected(evaluate(model,blind,mu,sd,device),evaluate(model,staged,mu,sd,device))
    return {label(r):float(a) for r,a in zip(blind,v)}
def run(kind,task,device):
    train,valid,mu,sd=assemble()
    train=[r for r in train if r['task']==task];valid=[r for r in valid if r['task']==task]
    res=calibrate(kind,task,train,mu,sd,device) if kind in ('GraFITi','HealthArc') else None
    model=fit(kind,task,train,mu,sd,device,'all')
    pred=evaluate(model,valid,mu,sd,device);scores(pred,valid,res)
    summary={}
    if task=='B':
        blind={label(r):r for r in valid if r['arm']=='blind'}
        for r in valid:
            if r['arm']=='read':r['delta']=blind[label(r)]['crps']-r['crps']
        if kind=='MTGP':
            v=gp_values(model,valid,mu,sd,device);tr=gp_values(model,train,mu,sd,device)
            cut={}
            for mode in ('natural','mask','keep'):
                sub=[r for r in train if r['mode']==mode and r['arm']=='blind']
                past=np.array([tr[label(r)] for r in sub])
                weight=patient_weights(sub)
                order=np.argsort(past)
                cut[mode]=past[order[np.searchsorted(np.cumsum(weight[order]),weight.sum()/2)]]
            for r in valid:
                r['v']=v[label(r)]
                r['high']=bool(r['v']>cut[r['mode']])
    for mode in (['all_mask','natural','mask','keep'] if task=='A' else ['natural','mask','keep']):
        for arm in (['blind'] if task=='A' else ['blind','read']):
            sub=[r for r in valid if r['arm']==arm and (r['mode'] in ('mask','natural') if mode=='all_mask' else r['mode']==mode)]
            fields=['crps','mae','coverage','width']+(['delta'] if arm=='read' else [])
            item={f:agg(sub,f) for f in fields}
            if kind=='MTGP' and arm=='read':
                item['V']=agg(sub,'v')
                for group in (True,False):
                    item['delta_high' if group else 'delta_low']=agg([r for r in sub if r['high']==group],'delta')
            item['targets']=len({r['target'] for r in sub})
            summary[mode+'_'+arm]=item
    if task=='B':
        paired={label(r):r for r in valid if r['mode']=='keep' and r['arm']=='read'}
        masked=[r.copy() for r in valid if r['mode']=='mask' and r['arm']=='read']
        for r in masked:r['interaction']=r['delta']-paired[label(r)[:-1]+('keep',)]['delta']
        summary['mask_minus_keep']=agg(masked,'interaction')
    records=[{k:r[k] for k in ('pid','win','target','mode','arm','crps','mae','coverage','width','delta','v','high') if k in r} for r in valid]
    (PRIVATE/(kind+'-'+task+'-pred_PRIVATE.json')).write_text(json.dumps(records))
    (OUT/(kind+'-'+task+'.json')).write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('kind');parser.add_argument('task',choices=['A','B']);parser.add_argument('--device',default='cpu')
    args=parser.parse_args();torch.set_num_threads(1);run(args.kind,args.task,args.device)


"""Patient-exclusive pretraining, A/B supervision and cross-fitted signed-value calibration."""
import copy, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model import Model, arms, append_report, joint_draw, mlp, qf
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'bhb_large_pretrain_20261204'
sys.path.insert(0,str(OLD))
from network import bh_loss,crps
from evaluate_gpu import min_mean
SEEDS=(1204,4921,7351)
COUNT=dict(main=2505094,s1=1515909,s2=1517211,s3=1515393,s4=1516683,s5=1517346)
P_EPOCHS=10;A_EPOCHS=14;B_EPOCHS=22
def emit(kind,**kw):print(json.dumps(dict(kind=kind,time=time.time(),**kw),allow_nan=False),flush=True)
def arr(name):
    with np.load(OLD/(name+'.npz')) as f,np.load(HERE/(name+'-meta_PRIVATE.npz')) as meta:
        return {k:torch.as_tensor(v,device='cuda') for src in (f,meta) for k,v in src.items()}
def take(d,ix):return {k:v[ix] for k,v in d.items()}
def seedall(seed):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def save(obj,name):
    p=HERE/(name+'.pt');tmp=p.with_suffix('.part');torch.save(obj,tmp);tmp.replace(p)
def load(name):return torch.load(HERE/(name+'.pt'),map_location='cuda',weights_only=True)
def transforms(fold):
    if fold<0:return torch.zeros(5,device='cuda'),torch.ones(5,device='cuda')
    p=arr('train-P');a=p['x'][p['fold']!=fold]
    vals=[a[:,:,2][a[:,:,1]==i] for i in range(1,6)]
    return torch.stack([v.mean() for v in vals]),torch.stack([v.std(unbiased=False).clamp_min(.05) for v in vals])
def dataset(name,fold,role='fit'):
    d=arr(name)
    if name.startswith('train') and fold>=0:d=take(d,(d['fold']==fold) if role=='test' else (d['fold']!=fold))
    mu,sd=transforms(fold)
    idx=(d['x'][:,:,1].long()-1).clamp(0,4)
    d['x'][:,:,2]=torch.where(d['x'][:,:,1]>0,(d['x'][:,:,2]-mu[idx])/sd[idx],0)
    d['panel']=(d['panel']-mu[2:])/sd[2:]
    d['fval']=(d['fval']-mu[[0,2,3,4]])/sd[[0,2,3,4]]
    d['w']=d['w']/d['w'].mean()
    return d
def preloss(net,teacher,aux,b):
    x=b['x'];group=b['group'].long();valid=x[:,:,1]>0
    generator=torch.rand((len(x),x.shape[1]+1),device=x.device)
    seen=torch.zeros_like(generator).scatter_add_(1,group,valid.float())>0
    ranks=generator.masked_fill(~seen,2.).argsort(1).argsort(1)
    draw=torch.rand(len(x),1,device=x.device)
    # Fractions from the 147 natural-missing training windows: 74, 32, 41.
    cap=torch.where(draw<74/147,1,torch.where(draw<106/147,2,999))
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
def risk(d,y):
    w,m,s=d;p=(w*torch.special.ndtr((m-math.log(3))/s)).sum(1)
    return (p-(y>=3).float()).square()
def energy(p,b,n):
    def sim():
        z=torch.randn(len(b['y']),n,4,device=b['x'].device);u=torch.rand(len(z),n,device=z.device)
        return joint_draw(p,z,u)
    x=sim();v=sim();truth=torch.cat((b['panel'],b['y'].log()[:,None]),1)
    # The pre-existing panels are already standardized on the training fold.
    scale=truth.new_tensor([1,1,1,1/.9931244045446369])
    return ((x-truth[:,None])*scale).norm(dim=-1).mean(1)-.5*((x-v)*scale).norm(dim=-1).mean(1)
def marginal(net,b,read):
    if read:
        x,g,s=append_report(b['x'],b['group'],b['draw'],b['q'],b['panel']);b=dict(b,x=x,group=g,draw=s)
    h=net.encode(b)[0][:,0]
    return net.marginal(h,b['q'])
def sup(net,b,task,anchor=None):
    name=net.name;y=b['y']
    if name in ('s1','s4'):
        a=marginal(net,b,False)
        if task=='A':return bh_loss(a,y)+(.2*risk(a,y) if name=='s4' else 0)
        e=marginal(net,b,True)
        return .5*(bh_loss(a,y)+bh_loss(e,y))+.2*risk(e,y)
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
    if name=='s5':loss=loss+.4*energy(p,b,12)
    return loss
def mixviews(d,ix,views):
    return take(d,ix.repeat_interleave(views))
def train_loop(net,task,d,seed,epochs,bs,fn,teacher=None,extra=None,stage=None,after=None):
    params=[p for m in ([net]+([extra] if extra is not None else [])) for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.00045,weight_decay=.01)
    n=len(d['x']);steps=math.ceil(n/bs)*epochs
    # Real independent dropout or masking draws. Probe active allocations below 89% free capacity.
    net.train();torch.cuda.empty_cache();free,total=torch.cuda.mem_get_info()
    cap=min(.87*total,.90*free)/2**30
    def step(ids,views,probe):
        opt.zero_grad(set_to_none=True);b=mixviews(d,ids,views)
        loss=(fn(b)*b['w']).mean();loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True)
        if not torch.isfinite(loss):raise ValueError('non-finite loss')
        if not probe:opt.step()
        return float(loss.detach()),float(gn)
    probe=torch.arange(min(bs,n),device='cuda');views=1;selected=1
    maxviews=160
    while True:
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        try:
            tick=time.perf_counter();lv,gn=step(probe,views,True);torch.cuda.synchronize()
            peak=torch.cuda.max_memory_allocated()/2**30
            emit('profile',task=task,views=views,peak_GiB=peak,seconds=time.perf_counter()-tick,grad=gn)
            if peak<=cap or views==1:selected=views
            if peak>=.92*cap or views>=maxviews:break
            views=min(maxviews,views*4,max(views+1,int(views*.97*cap/max(peak,.01))))
        except torch.cuda.OutOfMemoryError:
            if views==1:raise
            break
        finally:opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    views=selected;seedall(seed);rng=np.random.default_rng(seed)
    for ep in range(epochs):
        if stage:stage(ep,opt)
        tick=time.perf_counter();torch.cuda.reset_peak_memory_stats();ids=rng.permutation(n);loss_sum=0.
        for j in range(0,n,bs):
            k=ep*math.ceil(n/bs)+j//bs
            for pg in opt.param_groups:pg['lr']=.00045*min(1,(1+k)/min(10,steps*.1))*(.25+.75*(1+math.cos(math.pi*k/steps))/2)
            ix=torch.as_tensor(ids[j:j+bs],device='cuda')
            attempt=True
            while attempt:
                try:l,_=step(ix,views,False);attempt=False
                except torch.cuda.OutOfMemoryError:
                    if views==1:raise
                    views=max(1,views//2);opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
            if teacher is not None:
                with torch.no_grad():
                    for t,p in zip(teacher.parameters(),net.enc.parameters()):t.lerp_(p,.015)
            if after:after(ep,j,opt)
            if ep==0 and j==0:
                emit('first_update',task=task,views=views,logical_batch=len(ix),peak_GiB=torch.cuda.max_memory_allocated()/2**30,seconds=time.perf_counter()-tick)
            loss_sum+=l*len(ix)
        emit('epoch',task=task,epoch=ep+1,epochs=epochs,steps=math.ceil(n/bs),views=views,loss=loss_sum/n,seconds=time.perf_counter()-tick,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
def preclass(name):return 'main' if name=='main' else ('s4' if name in ('s3','s4') else 's1')
def pname(seed,name,f):return f'{seed}-{preclass(name)}-P-{f}'
def pre(seed,name,f):
    seedall(seed);net=Model(name).cuda();teacher=copy.deepcopy(net.enc).eval().requires_grad_(False)
    aux=nn.ModuleDict(dict(pred=mlp(net.d,net.d,net.d),rec=nn.Linear(net.d,1),future=mlp(net.d+5,net.d,2))).cuda()
    train_loop(net,'P',dataset('train-P',f),seed+11,P_EPOCHS,128,lambda b:preloss(net,teacher,aux,b),teacher,aux)
    save(net.enc.state_dict(),pname(seed,name,f))
@torch.no_grad()
def expected(p):
    w,xm,L,m,b,s=[t.double() for t in p];count=256
    grid=torch.quasirandom.SobolEngine(4,scramble=True,seed=173).draw(count,dtype=torch.float64).to(w.device).clamp(1e-10,1-1e-10)
    ix=(grid[None,:,0,None]>w.cumsum(1)[:,None]).sum(-1).clamp(max=w.shape[1]-1)
    x=xm.gather(1,ix[:,:,None].expand(-1,-1,3))+torch.special.ndtri(grid[:,1:])[None]@L.transpose(1,2)
    z=torch.linalg.solve_triangular(L[:,None,None],(x[:,:,None]-xm[:,None]).unsqueeze(-1),upper=False).squeeze(-1)
    pw=(w.clamp_min(1e-20).log()[:,None]-.5*z.square().sum(-1)).softmax(-1)
    prior=(w[:,None],m[:,None],(s.square()+b.square().sum(1)).sqrt()[:,None,None].expand(-1,1,w.shape[1]))
    post=(pw,m[:,None]+(b[:,None,None]*z).sum(-1),s[:,None,None].expand_as(pw))
    return (min_mean(prior,prior)+min_mean(post,post)-2*min_mean(prior,post)).mean(1).float()
def extra_values(p,q,n):
    v=expected(p)
    a=arms(p,p[1][:,0])[0];w,m,s=a
    var=(w*(s.square()+(m-(w*m).sum(1,keepdim=True)).square())).sum(1)
    return torch.stack((v,var.sqrt(),q[:,0]-q[:,2],torch.log1p(n)/4),1)
@torch.no_grad()
def export(net,d,task,path):
    net.eval();chunks=[]
    for i in range(0,len(d['x']),48):
        b=take(d,slice(i,i+48));out={}
        if net.name in ('s1','s4'):
            a=marginal(net,b,False);e=marginal(net,b,True) if task=='B' else a
        else:
            z,meta,n=net.encode(b);h=z[:,0];p=net.joint(h,meta,n,b['q']);a,e,_=arms(p,b['panel'])
            if task=='B':
                for k,v in zip(('pi','xm','L','m','beta','sd'),p):out[k]=v
                if net.name=='main':
                    out['h']=h;out['vf']=extra_values(p,b['q'],n);out['delta']=crps(a,b['y'])-crps(e,b['y'])
            else:e=a
        for ix,k in enumerate(('w','m','s')):
            out['blind_'+k]=a[ix];out['read_'+k]=e[ix]
        chunks.append({k:v.cpu().numpy() for k,v in out.items()})
    np.savez_compressed(path,**{k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]})
def fit(seed,name,f):
    seedall(seed);net=Model(name).cuda();assert sum(x.numel() for x in net.parameters())==COUNT[name]
    net.enc.load_state_dict(load(pname(seed,name,f)))
    for blk in net.enc.blocks[:3]:blk.requires_grad_(False)
    a=dataset('train-A',f);b=dataset('train-B',f);tag=f'{seed}-{name}-{f}'
    train_loop(net,'A',a,seed+31,A_EPOCHS,96,lambda d:sup(net,d,'A'))
    if name!='s1':
        anchor=copy.deepcopy(net).requires_grad_(False).eval() if name=='main' else None
        phase={'warm':False}
        def schedule(ep,opt):
            phase['warm']=ep<5
            net.enc.requires_grad_(ep>=5)
            for blk in net.enc.blocks[:3]:blk.requires_grad_(False)
            if name=='main':
                net.router.requires_grad_(ep>=5);net.pop.requires_grad_(ep>=5)
        def rehearsal(ep,j,opt):
            if ep<5:return
            ix=torch.randint(len(a['x']),(96,),device='cuda')
            bb=take(a,ix);opt.zero_grad(set_to_none=True)
            loss=.25*(sup(net,bb,'A')*bb['w']).mean();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
        train_loop(net,'B',b,seed+71,B_EPOCHS,96,lambda d:sup(net,d,'B',anchor if phase['warm'] else None),stage=schedule,after=rehearsal)
    save(net.state_dict(),tag)
    if f>=0:export(net,dataset('train-B',f,'test'),'B',tag+'-oof_PRIVATE.npz')
    else:
        for task in ('A','B'):
            if name=='s1' and task=='B':continue
            export(net,dataset('inner_validation-'+task,-1),task,tag+'-'+task+'_PRIVATE.npz')
def policy(seed):
    d=dataset('train-B',-1);val=dataset('inner_validation-B',-1);n=len(d['x'])
    h=torch.empty(n,224,device='cuda');vf=torch.empty(n,4,device='cuda');delta=torch.empty(n,device='cuda')
    for f in range(3):
        with np.load(f'{seed}-main-{f}-oof_PRIVATE.npz') as z:
            ix=d['fold']==f
            for out,k in [(h,'h'),(vf,'vf'),(delta,'delta')]:out[ix]=torch.as_tensor(z[k],device='cuda')
    seedall(seed);main=Model('main').cuda();main.load_state_dict(load(f'{seed}-main--1'))
    sp=Model('s3').cuda();sp.enc.load_state_dict(load(pname(seed,'s3',-1)))
    for blk in sp.enc.blocks[:3]:blk.requires_grad_(False)
    train_loop(sp,'C',d|{'label':delta},seed+111,18,96,lambda bb:(sp.head(torch.cat((sp.encode(bb)[0][:,0],qf(bb['q'])),1)).squeeze(1)-bb['label']).square())
    opt=torch.optim.AdamW(main.value.parameters(),lr=.001,weight_decay=.01)
    for _ in range(100):
        opt.zero_grad(set_to_none=True);loss=(d['w']*(main.value(torch.cat((h,vf),1)).squeeze(1)-delta).square()).mean();loss.backward();opt.step()
    with torch.no_grad():
        sp.eval();main.eval()
        with np.load(f'{seed}-main--1-B_PRIVATE.npz') as z:
            hv=torch.as_tensor(z['h'],device='cuda');vv=torch.as_tensor(z['vf'],device='cuda')
        def spec(b):return sp.head(torch.cat((sp.encode(b)[0][:,0],qf(b['q'])),1)).squeeze(1)
        out=dict(train_main=main.value(torch.cat((h,vf),1)).squeeze(1),val_main=main.value(torch.cat((hv,vv),1)).squeeze(1),train_s3=spec(d),val_s3=spec(val),train_internal=vf[:,0],val_internal=vv[:,0])
        np.savez_compressed(f'{seed}-policy_PRIVATE.npz',**{k:v.cpu().numpy() for k,v in out.items()})
    save(sp.state_dict(),f'{seed}-s3-final');save(main.state_dict(),f'{seed}-main-final')
if __name__=='__main__':
    os.chdir(HERE);torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    job,sd,name,f=sys.argv[1:];sd=int(sd);f=int(f)
    emit('start',job=job,seed=sd,name=name,fold=f,gpu=os.getenv('CUDA_VISIBLE_DEVICES'),parameters=COUNT[name])
    if job=='pre':pre(sd,name,f)
    elif job=='fit':fit(sd,name,f)
    elif job=='policy':policy(sd)
    else:raise ValueError(job)


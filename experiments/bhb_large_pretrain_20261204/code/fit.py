"""Paired fits, fixed epochs and common initialization. No validation selection."""
import copy,gzip,json,math,os,sys,time
from pathlib import Path
import numpy as np
import torch
from network import Net,conditional,blind,bh_loss,crps
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=True
SEEDS=(1204,4921,7351)
SIZES={'large':(192,4),'small':(32,1)}
BATCH={'P':192,'A':128,'B':128}
EPOCH={'P':10,'A':14,'B':22}
GEOM=json.loads(Path('geometry.json').read_text())
def getdata(split,task):
    with np.load(f'{split}-{task}.npz') as d:return {k:torch.from_numpy(d[k]).cuda() for k in d.files}
def log(seed,**r):
    with open(f'progress-{seed}.jsonl','a') as f:f.write(json.dumps(dict(time=time.time(),**r),allow_nan=False)+'\n')
def body(model,task,arr,ix,views,geom):
    ds={k:v[ix].repeat_interleave(views,0) for k,v in arr.items()}
    x=ds['x']
    with torch.autocast('cuda',dtype=torch.bfloat16):
        if task=='P':loss=model.pretrain(x,ds['fval'],ds['ftime'],ds['fmask'])
        else:par=model.params(x,ds['q'],geom)
    if task!='P':
        y=ds['y']
        a=bh_loss(blind(par),y)
        if task=='B':
            after,pnll=conditional(par,ds['panel'])
            loss=.5*a+.5*bh_loss(after,y)+.15*pnll
        else:loss=a
    return (loss*ds['w']).mean()
def profile(model,task,data,geom,seed,size):
    n=BATCH[task];ix=torch.arange(n,device='cuda');rows=[]
    total=torch.cuda.get_device_properties(0).total_memory/2**30
    cap=min(total*.88,torch.cuda.mem_get_info()[0]/2**30*.90)
    v=1
    while True:
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        try:
            loss=body(model,task,data,ix,v,geom);loss.backward();torch.cuda.synchronize()
            assert torch.isfinite(loss) and all(torch.isfinite(z.grad).all() for z in model.parameters() if z.grad is not None)
            sec=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()/2**30
            rows.append(dict(views=v,seconds=sec,peak_GiB=peak,views_per_second=n*v/sec))
            model.zero_grad(set_to_none=True);del loss
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True);torch.cuda.empty_cache();break
        if peak>=cap*.93 or v>=64:break
        nxt=min(64,v*4,max(v,int(v*cap/max(peak,.01))))
        if nxt<=v:break
        v=nxt
    if not rows:raise RuntimeError('no usable task batch')
    peakrate=max(x['views_per_second'] for x in rows)
    # Prefer useful larger batches at comparable throughput; every view has a new mask or dropout.
    valid=[r for r in rows if r['views_per_second']>=.83*peakrate and r['peak_GiB']<=total*.93]
    select=max(valid or rows[:1],key=lambda r:r['views'])
    log(seed,kind='profile',size=size,task=task,candidates=rows,selected=select,
        total_GiB=total)
    return select['views']
def new(size,seed):
    torch.manual_seed(seed);return Net(*SIZES[size]).cuda()
def train(model,task,data,geom,seed,size,tag,views,lrmax=None):
    if lrmax is None:lrmax=.00045 if size=='large' else .001
    model.train();opt=torch.optim.AdamW(model.parameters(),lr=lrmax,weight_decay=.01)
    torch.manual_seed(seed+{'P':101,'A':203,'B':307}[task])
    rng=np.random.default_rng(seed+18)
    bs=BATCH[task];n=len(data['x']);steps=math.ceil(n/bs)*EPOCH[task];step=0
    start=time.time();torch.cuda.reset_peak_memory_stats()
    for epoch in range(EPOCH[task]):
        ids=rng.permutation(n);total=0.
        for i in range(0,n,bs):
            ix=torch.as_tensor(ids[i:i+bs],device='cuda')
            lr=lrmax*min(1,(step+1)/min(10,steps*.1))*(.2+.8*(1+math.cos(math.pi*step/steps))/2)
            for g in opt.param_groups:g['lr']=lr
            while True:
                try:
                    opt.zero_grad(set_to_none=True)
                    loss=body(model,task,data,ix,views,geom);loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                    opt.step();break
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
                    if views<=1:raise
                    views=max(1,views//2)
            total+=loss.detach().item()*len(ix);step+=1
        log(seed,kind='epoch',name=tag,size=size,task=task,epoch=epoch+1,total_epochs=EPOCH[task],steps=step,
            seconds=time.time()-start,views=views,peak_GiB=torch.cuda.max_memory_allocated()/2**30,loss=total/n)
    return model
def save(model,file):
    tmp=Path(str(file)+'.part');torch.save(model.state_dict(),tmp);os.replace(tmp,file)
@torch.no_grad()
def predict(model,task,geom,tag):
    model.eval()
    for role in (('inner_validation',) if task=='A' else ('train','inner_validation')):
        d=getdata(role,task);buf=[]
        for i in range(0,len(d['x']),128):
            # float32 inference with deterministic exact Gaussian conditioning.
            vals=model.params(d['x'][i:i+128],d['q'][i:i+128],geom)
            buf.append([x.cpu().numpy() for x in vals])
        dest=f'{tag}-{role}-pred_PRIVATE.npz'
        np.savez_compressed(dest,**{key:np.concatenate([v[j] for v in buf]) for j,key in enumerate(('xm','L','ym','beta','s'))})
def main(seed):
    d={k:getdata('train',k) for k in 'PAB'}
    for size in ('large','small'):
        initial=new(size,seed);pre_file=Path(f'{seed}-{size}-P.pt');views={}
        count=sum(p.numel() for p in initial.parameters())
        log(seed,kind='config',size=size,parameters=count,seed_value=seed,device=os.environ.get('CUDA_VISIBLE_DEVICES'))
        # D4 profile uses all four mixture branches.
        g=torch.tensor(GEOM['D4'],device='cuda',dtype=torch.float32)
        profile_file=Path(f'{seed}-{size}-views.json')
        if profile_file.exists():views=json.loads(profile_file.read_text())
        else:
            for k in 'PAB':views[k]=profile(initial,k,d[k],g,seed,size)
            profile_file.write_text(json.dumps(views))
        if not pre_file.exists():
            model=new(size,seed)
            train(model,'P',d['P'],g,seed,size,str(pre_file),views['P']);save(model,pre_file);del model
        for group in (('S1','G4','D4') if size=='large' else ('D4',)):
            geom=torch.tensor(GEOM[group],device='cuda',dtype=torch.float32)
            for init in ('scratch','pre'):
                for task in 'AB':
                    tag=f'{seed}-{size}-{group}-{init}-{task}'
                    weight=Path(tag+'.pt');model=new(size,seed)
                    if weight.exists():model.load_state_dict(torch.load(weight,weights_only=True))
                    else:
                        if init=='pre':model.load_state_dict(torch.load(pre_file,weights_only=True))
                        train(model,task,d[task],geom,seed,size,tag,views[task]);save(model,weight)
                    predict(model,task,geom,tag);del model
        del initial
    Path(f'done-{seed}').touch()
if __name__=='__main__':main(int(sys.argv[1]))


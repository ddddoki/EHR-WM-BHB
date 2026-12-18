"""Four-expert policy on previously fixed compact marker readers.
Use the original OOF partitions and patient bootstrap. Lock all 8 sets before replay.
"""
from pathlib import Path
import sys,json,hashlib,time,csv,os
import torch,numpy as np
base=Path(__file__).resolve().parent
root=base.parents[1]
sys.path.insert(0,str(base.parent/'ablate'))
sys.path.insert(0,str(root/'veriworld_mi_fusion_20261217_v1'))
from fusion import td,ints,frac,grouped,mid,weights
from selector_ablation import fit,controls,BUDGETS
from marker_mt import load_pair,TASKS,CACHE
out=base/'results'
out.mkdir(exist_ok=True)
os.umask(0o077)
torch.set_num_threads(1)
torch.set_float32_matmul_precision('highest')
torch.cuda.set_per_process_memory_fraction(.083)
start=time.monotonic()
def log(*args):print(round(time.monotonic()-start,2),*args,flush=True)
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def arrays(path):
    with np.load(path,allow_pickle=False) as f:return {k:td(v) for k,v in f.items()}
def bsha(e,s):
    return hashlib.sha256(b''.join(t.contiguous().cpu().numpy().tobytes() for t in (e.values,e.gate,*s.values()))).hexdigest()
def mix(e,W):
    # The equal-window rankings are re-estimated in each bootstrap batch.
    v=[mid(grouped((row*1.e12).round(),W)) for row in e.values]
    small=sum(v[j] for j in e.small)/len(e.small)
    broad=sum(v[j] for j in e.broad)/len(e.broad)
    E=torch.stack([small,broad,v[-2],v[-1]],1)
    return e.gate@E
def lock(entry):
    k=entry['task'];n=entry['n']
    old=CACHE/f'oof_{k}_PRIVATE/rank.npz'
    assert digest(old)==entry['rank_sha']
    a=arrays(old)
    x,z=load_pair(k)
    for block,key in ((x,'oof'),(z,'x')):
        aux=arrays(base/'aux_PRIVATE'/f'{k}_{key}_PRIVATE.npz')
        assert set(aux)==set('disp spread explain dis conf'.split())
        assert not set(block).intersection(aux)
        block.update(aux)
        assert all(v.shape==block['V'].shape and torch.isfinite(v).all() for v in block.values())
        torch.testing.assert_close(block['conf'],block['V']/(block['V']+block['dis']+1.e-12))
    assert len(z['V'])==n and len(x['V'])==entry['n_fit']
    assert (z['wt']==1).all() and (x['wt']==1).all()
    torch.testing.assert_close(a['V'],z['V'])
    torch.testing.assert_close(a['MI'],z['MI'])
    # Use the exact BHB fit and budget transition, with the original known-time setting.
    e=fit(x,z,'full',False)
    c=controls(x,z,False)
    scores=dict(previous_two=a['VeriWorld'],direct_V=a['V'],MI=a['MI'],IQR=a['IQR'],time=a['time'],
                history_only=c['history_only'],timing_only=c['timing_only'],mtgp=z['mt'])
    rho=x['delta'].relu().mean().square()/x['delta'].relu().square().mean().clamp_min(1.e-12)
    assert abs(float(rho)-entry['rho'])<1e-9
    if n<800:
        W=z['wt'][None]/n
        torch.testing.assert_close(mix(e,W),e.gate@e.ranked(W),atol=1e-11,rtol=0.)
    info=dict(k=k,n=n,train=len(x['V']),rho=float(rho),theta=e.gate.tolist(),
              locked=bsha(e,scores),two=entry['rank_sha'])
    log('locked',k,n)
    return info,e,scores
def ci(v):return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
def run(info,e,scores):
    k=info['k']; n=info['n']
    assert info['locked']==bsha(e,scores)
    a=arrays(root/'veriworld_20261216_r2'/f'{k}_replay_PRIVATE.npz')
    torch.testing.assert_close(scores['direct_V'],a['V'])
    torch.testing.assert_close(scores['MI'],a['MI'])
    d=a['delta']
    torch.testing.assert_close(d,a['hidden']-a['read'])
    b=td(BUDGETS)/100
    blocks=[]
    for W in weights('TEST',torch.ones_like(d)/n,ints(range(n)),n,4000):
        A=mix(e,W)
        metrics=[]
        for name,v in {'four':A,**scores}.items():
            if v.ndim==1:
                g,m=grouped(v,W)
                p=frac((g[:,None],m[:,None]),b[None,:,None])
            elif v.ndim==2:
                p=torch.stack([frac(grouped(row,W),h) for row,h in zip(v,b)],1)
            else:
                p=torch.stack([frac(grouped(row,W),h) for row,h in zip(v.unbind(1),b)],1)
            assert ((W[:,None]*p).sum(2)-b).abs().max()<1e-9
            gain=(W[:,None]*(p-b[None,:,None]))@d
            metrics.append(gain)
            if name=='four':
                selected=((W[:,None]*p)@(d<0).double())/b
                skip=((W[:,None]*(1-p))@(d<0).double())/(1-b)
                gap=skip-selected
                vsall=gain-(1-b)[None,:]*(W@d)[:,None]
                error=((W[:,None]*(1-p))@a['hidden'])+((W[:,None]*p)@a['read'])
                torch.testing.assert_close(error,(W@a['read'])[:,None]-vsall,atol=1e-10,rtol=0.)
        blocks.append(torch.stack(metrics+[selected,skip,gap,vsall,error],1).cpu().numpy())
    val=np.concatenate(blocks)
    assert val.shape==(4001,len(scores)+6,4) and np.isfinite(val).all()
    val=np.concatenate([val,val.mean(2,keepdims=True)],2)
    ref={'previous_two':'VeriWorld','direct_V':'V','MI':'MI','IQR':'IQR','time':'time'}
    maxerr=0.
    for j,name in enumerate(['four',*scores]):
        for i,budget in enumerate([*BUDGETS,'mean']):
            q=val[:,j,i]
            if name in ref and i<4:
                maxerr=max(maxerr,float(abs(np.array(ci(q))-gold[k,budget,ref[name]]).max()))
            rows.append([k,n,budget,name,*ci(q),*ci(val[:,0,i]-q)])
    assert maxerr<1e-8,maxerr
    for i,budget in enumerate([*BUDGETS,'mean']):
        diag.append([k,n,budget,float(a['hidden'].mean()),float(a['read'].mean()),
            *[t for col in range(-5,0) for t in ci(val[:,col,i])]])
    log('complete',k,n,'peak',torch.cuda.max_memory_allocated()//2**20,'error',maxerr,
        'mean',ci(val[:,0,-1]),'paired vs prior',ci(val[:,0,-1]-val[:,1,-1]))
    return maxerr
def emit(name,keys,items):
    with (out/name).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(keys.split());w.writerows(items)
if __name__=='__main__':
    tasks=[r for r in json.loads((CACHE/'locked.json').read_bytes())['tasks'] if r['fit']=='oof']
    assert set(r['task'] for r in tasks)==set(TASKS) and len(tasks)==8
    sealed=[lock(r) for r in tasks]
    path=out/'locks.json'
    path.write_text(json.dumps([r[0] for r in sealed],allow_nan=False,indent=2))
    log('all locked',digest(path))
    gold={(int(t['task']),int(t['budget']),t['metric']):np.array([float(t[k]) for k in ('estimate','lower','upper')]) for t in csv.DictReader(open(CACHE/'results.csv')) if t['fit']=='oof'}
    rows=[];diag=[]
    errors=[run(*r) for r in sealed]
    emit('gains.csv','task n budget policy gain low high four_minus_policy paired_low paired_high',rows)
    emit('diagnostics.csv','task n budget hidden read selected sel_lo sel_hi skipped skip_lo skip_hi gap gap_lo gap_hi vs_all all_lo all_hi score score_lo score_hi',diag)
    assert len(rows)==360 and len(diag)==40
    stats=dict(locks_hash=digest(path),bootstrap=4000,checks=480,max_prior_diff=max(errors),
      hashes={p:digest(out/p) for p in ['gains.csv','diagnostics.csv']})
    (out/'verified.json').write_text(json.dumps(stats,allow_nan=False,indent=2))
    log('verified',stats)

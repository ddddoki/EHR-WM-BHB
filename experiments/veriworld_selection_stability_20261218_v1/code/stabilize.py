"""Compare batch, fixed-reference and smoothed rankings on the locked scoring architecture."""
from pathlib import Path
import sys,os,math,json,time,itertools
import torch,numpy as np
up=Path('../veriworld_nested_upgrade_20261218_v1').resolve()
sys.path.insert(0,str(up))
from policy import combine,subset,block,wp,td,ints,gpu,setup,gradients,vec,X1,_positive_median
from cutoff import local
from extra import prior,src,digest,read,save,log
from train import grouped,frac
from candidate import fit_score
import selector
os.umask(0o077)
work=Path('new_PRIVATE');work.mkdir(exist_ok=True)
b0=[10,25,50,75]
budgets=list(range(10,76,5))
idx=[budgets.index(i) for i in b0]
base='VeriWorld MTGP time_seconds direct_delta V MI static_r static_h IQR EHR Health CircuITS'.split()
methods=['joint','smooth','reference','partial','batch_smooth','bagged','locked_joint']
def raw(x,z,budgets,trainweights=None):
    if set(z).intersection({'delta','A','blind','read','panel','y'}):
        raise ValueError("Held-out inputs must be pre-disclosure features only")
    w=x['wt']/x['wt'].sum()
    W=w[None] if trainweights is None else trainweights
    def batched(A,B,y,pen):
        mu=W@A
        F=A[None]-mu[:,None]
        sd=(W[:,None,:]@F.square()).squeeze(1).sqrt().clamp_min(1.e-9)
        T=F/sd[:,None]
        H=T.transpose(1,2)*W[:,None,:]
        sol=torch.linalg.solve(H@T+pen*torch.eye(A.shape[1],device=A.device,dtype=A.dtype),
                               (H@y).unsqueeze(2)).squeeze(2)/sd
        return (W@y)[:,None]+((B[None]-mu[:,None])*sol[:,None]).sum(2)
    d=x['delta']
    positive=d.clamp_min(0.)
    rho=(W@positive).square()/(W@positive.square()).clamp_min(1e-12)
    b=budgets
    if not torch.all((b>0)&(b<1)):raise ValueError("Budgets must be in (0,1)")
    m=torch.exp(-.5*((b-rho[:,None])/.115).square())
    p=torch.sigmoid((b-rho[:,None])/.12)
    a,t=local(x),local(z)
    def lin(u,v,names,target,penalty):
        keys=names.split() if isinstance(names,str) else names
        return batched(vec(u,keys),vec(v,keys),target,penalty)
    core='tim lag h l ps ratio prop innovation novelty gp loggp sparse age delay known v m logv shrink confidence var r2 iqr med'
    align=lin(a,t,core,d,2.)
    wide=lin(a,t,core+' glu gap bc risk entropy',d,2.)
    offset=lin(a,t,core,d-.5*x['V'],2.)+.5*z['V']
    prior=lin(x,z,X1,d-x['V'],10.)+z['V']
    tau=_positive_median(x['ell'],w)
    vm=_positive_median(x['V'],w)
    mi=_positive_median(x['MI'],w)
    def encode(u):
        v=torch.log1p(u['V']/vm)
        h=1/(1+u['ell']/tau)
        return dict(u,h=h,t=torch.log1p(u['ell']),l=torch.log1p(u['lag']),
                    v=v,mi=torch.log1p(u['MI'].clamp_min(0)/mi),vh=v*h,
                    ageint=h*torch.log1p(u['stale']),mtlog=u['mt'].clamp_min(1e-12).log())
    cross=lin(encode(x),encode(z),'h t l pt lnn ageint freshness v mi vh mtlog mt conf disp explain bridge6',d,2.)
    features='ps tim lag ratio age sparse delay iqr med confidence var r2 spread v m glu gap bc known risk entropy'
    adjusted=t['gp']+lin(a,t,features,d-a['gp'],4.)

    comps=torch.stack([align,offset,prior,cross,wide,z['prop'].expand_as(wide),-z['ell'].expand_as(wide),t['gp'].expand_as(wide),adjusted],1)
    return comps,m,p

def mix(r,m,p):
    # r: replicate x 9 x window; m and p: replicate x budget
    small=(r[:,0]+r[:,1]+r[:,2]+r[:,3])/4
    broad=(r[:,4]+r[:,3]+r[:,5]+r[:,6])/4
    gate=m[:,:,None]; pr=p[:,:,None]
    out=(1-pr)*small[:,None]+pr*broad[:,None]
    return gate*r[:,7,None]+(1-gate)*out+gate.square()*(r[:,8,None]-r[:,7,None])

def pair(A,B,scale=None):
    if scale is not None:
        return torch.special.ndtr((A.unsqueeze(-1)-B.unsqueeze(-2))/scale[:,None,None])
    d=(A.unsqueeze(-1)*1e12).round()-(B.unsqueeze(-2)*1e12).round()
    return (d>0).double()+.5*(d==0).double()
def tabulate(mat,W):
    return (W@mat.flatten(0,1).T).view(len(W),*mat.shape[:2])
def predict(q,W):
    fixed={k:v[None] for k,v in q['fixed'].items()}
    localr=tabulate(q['pair'],W)
    soft=tabulate(q['sft'],W)
    calc=lambda r:mix(r,q['m'],q['p'])
    fixed['joint']=calc(localr)
    fixed['partial']=calc(.5*(localr+q['refk']))
    fixed['batch_smooth']=calc(soft)
    return fixed

def reference(j,a):
    tr=[block(j,k,a) for k in range(5) if k!=j]
    z=block(j,j,a)
    x=combine(tr)
    b=td(budgets)/100
    trainidx=np.concatenate([np.flatnonzero(a['fold']==k) for k in range(5) if j!=k])
    ix=np.flatnonzero(a['fold']==j)
    assert set(a['pid'][trainidx]).isdisjoint(a['pid'][ix])
    w,p,n=wp(a,trainidx)
    assert torch.allclose(w,x['wt']/x['wt'].sum())
    assert torch.equal(x['fold'],ints(a['fold'][trainidx]))
    wt=td(a['w'][ix]);wt/=wt.sum()
    # Calibration distribution built exclusively inside this outer fold.
    ref=[]
    for k,valid in enumerate(tr):
        inner=combine(tr[:k]+tr[k+1:])
        test=subset(valid,slice(None))
        ref.append(raw(inner,test,b)[0][0])
    ref=torch.cat(ref,1)
    avg=ref@w
    sd=((ref-avg[:,None]).square()@w).sqrt().clamp_min(1e-10)
    bandwidth=1.06*n**(-.2)*sd
    fields,m,pr=raw(x,z,b); fields=fields[0]
    ecdf=pair(fields,ref)@w
    refk=pair(fields,ref,bandwidth)@w
    q=dict(pair=pair(fields,fields),sft=pair(fields,fields,bandwidth),m=m,p=pr,refk=refk)
    # Patient bootstrap for shrinkage with feature definitions and reference CDF held fixed.
    g=torch.Generator(device='cuda').manual_seed(20261218+j)
    ids=torch.randint(n,(256,n),device='cuda',generator=g)
    count=torch.zeros(256,n,dtype=w.dtype,device='cuda').scatter_add_(1,ids,torch.ones_like(ids,dtype=w.dtype))
    ww=w[None]*count[:,p]
    assert (ww.sum(1)-1).abs().max()<1.e-10
    agg=[]
    for W in ww.split(32):
        zz,m1,p1=raw(x,z,b,W)
        refbag=pair(zz,ref,bandwidth)@w
        agg.append(mix(refbag,m1,p1))
    q['fixed']=dict(reference=mix(ecdf[None],m,pr)[0],smooth=mix(refk[None],m,pr)[0],bagged=torch.cat(agg).mean(0))
    check=fit_score(x,z,b)[0]
    q['fixed']['locked_joint']=check
    test=predict(q,wt[None])
    pack=read(up/'work_PRIVATE'/f'retest_{j}.pt')
    assert np.array_equal(pack['ix'],ix)
    torch.testing.assert_close(test['joint'][0],check,atol=1.e-11,rtol=0.)
    torch.testing.assert_close(check[idx],pack['scores']['adaptive'],atol=1.e-11,rtol=0.)
    assert torch.equal(check[idx].argsort(),pack['scores']['adaptive'].argsort())
    # One-row scoring must agree with scoring the full pool under the fixed reference.
    one=subset(z,slice(0,1))
    check_one=raw(x,one,b)[0][0]
    rr=pair(check_one,ref,bandwidth)@w
    torch.testing.assert_close(mix(rr[None],m,pr)[0],test['smooth'][0,:,:1],atol=1e-10,rtol=0.)
    other=pack['scores']
    ori=read(src/f'o{j}_PRIVATE.pt')
    inputs={k:v.cpu().numpy() for k,v in ori['x'].items()}
    gate=src/f'gate{j}/selector.json'
    old=td(np.stack([selector.score(inputs,h/100,gate) for h in budgets]))
    torch.testing.assert_close(old[idx],other['VeriWorld'],atol=1e-10,rtol=1e-10)
    for k in base:q['fixed'][k]=(old if k=='VeriWorld' else other[k][None].expand(len(b),-1))
    q['ix']=ix
    save(work/f'{j}.pt',q)
    log('lock',outer=j,n_training=n,n_test=len(ix),maxerr=(test['joint'][0]-check).abs().max().item())
    return dict(fold=j,file_hash=digest(work/f'{j}.pt'),train_patients=n,windows=len(ix))
if __name__=='__main__':
    a=setup();gradients()
    dummy=td([-1.,1.]).requires_grad_()
    val=pair(dummy.view(1,2),td([[.15,.4]]),td([.3])).mean()
    val.backward()
    assert dummy.grad.is_cuda and torch.isfinite(dummy.grad).all() and dummy.grad.abs().sum()>0
    locked=[reference(j,a) for j in range(5)]
    Path('locks.json').write_text(json.dumps(dict(primary='smooth',primary_budgets=b0,all_budgets=budgets,methods=methods,controls=base,folds=locked),indent=2))
    log('all locked',hash=digest('locks.json'),peak_MB=torch.cuda.max_memory_allocated()//2**20)

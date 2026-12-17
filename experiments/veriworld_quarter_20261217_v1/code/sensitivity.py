"""Post-comparison sensitivity of the frozen history correction, without reselection."""
from quarter import *
import math
sys.path.insert(0,'../veriworld_20261216_r2')
import world as wm
from evaluate import pack,native
torch.set_float32_matmul_precision("highest")
def corrected(x,cfg):
    X=torch.stack([x[k] for k in cfg['features']],1)
    A,L,_=(X@td(cfg['coef']).T+td(cfg['bias'])).T
    return x['V']+2*A-L
def compact_inputs(x,a):
    # Reconstruct the compact model's own pre-read features; scale solely on training cases.
    src=np.load(C/'input_PRIVATE.npz')
    q,ev=map(wm.gpu,[src['q'],src['ev']])
    tr=torch.arange(47,len(q),device='cuda')
    te=torch.arange(47,device='cuda')
    j=ev[:,:,0].long();v=ev[:,:,1].clone()
    for k in (1,3,4,5):
        u=v[tr][j[tr]==k]
        v[j==k]=((v[j==k]-u.mean())/u.std().clamp_min(.05)).clamp(-5,5)
    t=ev[:,:,2]
    gap=torch.cat([torch.zeros_like(t[:,:1]),t[:,1:]-t[:,:-1]],1)
    xv=torch.stack([v,t,gap],-1)*(j>0)[:,:,None]
    X=(q,j,xv)
    y=wm.gpu(src['y'][47:]).log()
    ym=y.mean();ys=y.std().clamp(.12,1.)
    nets=[]
    for seed in (1204,4921,7351):
        model=wm.World().cuda().eval()
        model.load_state_dict(torch.load(C/f'VW_-1_{seed}_PRIVATE.pt',weights_only=True,map_location='cuda'))
        nets.append(model)
    trial=nets[0](X,te[:2])[3].sum()
    trial.backward()
    assert nets[0].out[-1].weight.grad.isfinite().all() and nets[0].out[-1].weight.grad.abs().sum()>0
    with torch.no_grad():
        f=pack(nets,X,te)
        l,m,s=native(wm.marginal(f),ym,ys)
        def cdf(t):return (l.exp()*torch.special.ndtr((t-m)/s)).sum(1)
        def quant(alpha):
            lo=(m-11*s).amin(1);hi=(m+11*s).amax(1)
            for _ in range(55):
                mid=.5*(lo+hi)
                test=cdf(mid[:,None])<alpha
                lo=torch.where(test,mid,lo);hi=torch.where(test,hi,mid)
            return mid.exp()
        lm=l.reshape(-1,3,4).log_softmax(2)
        z=torch.load(C/'VW_-1_preread_PRIVATE.pt',weights_only=True,map_location='cuda')
        assert torch.equal(te,z['ix']) and np.allclose(a['times'],src['q'][:47])
        assert np.allclose(a['w'],src['w'][:47]/30)
        assert np.array_equal(a['pid'][:,None]==a['pid'][None],src['pid'][:47,None]==src['pid'][None,:47])
        err=float((z['SD']-(quant(.75)-quant(.25))).abs().max())
        assert err<1e-6,err
        print('Verified compact IQR, max abs',err)
        return dict(iqr=z['SD'],V=z['V'],MI=z['MI'],risk=1-cdf(math.log(3)),med=quant(.5),
                    entropy=-(lm.exp()*lm).sum(2).mean(1),density=x['density'],ta=x['ta'])
def run():
    src=Path('alignment_fit.json').read_bytes()
    assert hashlib.sha256(src).hexdigest()==sys.argv[1]
    cfg=json.loads(src)['history']
    x,w,p,n,a=data(False)
    systems={'frozen':x,'higher_V_MC':dict(x,V=td(a['V1024'])),'lower_MI_MC':dict(x,MI=td(a['MI512'])),
             'compact':compact_inputs(x,a)}
    rows=[]
    for name,t in systems.items():
        scores=dict(V=t['V'],IQR=t['iqr'],history_split=corrected(t,cfg))
        if name=='compact':scores['EHR']=td(np.load(C/'EHR_-1_PRIVATE.npz')['V'])
        pre={k:grouped(s,w[None]) for k,s in scores.items()}
        src=np.load(C/'VW_-1_PRIVATE.npz') if name=='compact' else a
        d=td(src['blind']-src['read'])
        def score(W):
            ans={}
            for k,s in scores.items():
                g=grouped(s,W)
                for h in (20,25,30,50):ans[k,h]=gain(g,d,W,h/100)
            return ans
        parts=defaultdict(list)
        for W in weights('BHB',w,p,n,4000):
            for k,u in score(W).items():parts[k].append(u)
        res={k:torch.cat(v).cpu().numpy() for k,v in parts.items()}
        loo=score(w[None]*(p[None]!=torch.arange(n,device='cuda')[:,None])*n/(n-1))
        for h in (20,25,30,50):
            key='history_split'
            for k in scores:
                if k==key:continue
                sw=float(.5*w@(frac(pre[key],h/100)[0]-frac(pre[k],h/100)[0]).abs())
                pair=(loo[key,h]-loo[k,h]).cpu().numpy()
                row=[name,h,k,*interval(res[key,h]),res[k,h][0],*interval(res[key,h]-res[k,h]),sw,
                     int((pair>1e-10).sum()),int((pair< -1e-10).sum()),int((abs(pair)<=1e-10).sum())]
                if h==25:print(name,k,np.round(row[3:],6))
                rows.append(row)
    save('sensitivity','reader budget comparator gain lower upper ref_gain paired paired_low paired_high swap_mass loo_pos loo_neg loo_tie',rows)
if __name__=='__main__':
    gradients();run()

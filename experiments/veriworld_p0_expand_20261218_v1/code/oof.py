"""Train three seed members in each of three held-out patient folds. One row per patient and task."""
from prepare import *
import world
import inspect,hashlib
src=inspect.getsource(world.split_data).replace('split_data(k)','split_fold(k,fold)').replace('    tr=spl[0];',"""    tr=spl[0]
    # Deterministic fold permutation of the original training patients only.
    perm=np.random.default_rng(20261218 + k).permutation(len(tr))
    ids=torch.as_tensor(perm%3,device='cuda')
    spl=[tr[ids!=fold],spl[1],tr[ids==fold]]
    tr=spl[0];""")
exec(src)
@torch.inference_mode()
def features(k,data):
    x,(tr,dv,te),r,y,ym,ys=data
    cut=torch.quantile(y[tr].double(),.75)
    net=[]
    for seed in (1204,4921,7351):
        model=World().cuda().eval()
        model.load_state_dict(torch.load(f'{k}_{seed}_PRIVATE.pt',map_location='cuda',weights_only=True)['model'])
        net.append(model)
    out=[]
    for ix in te.split(48):
        f=pack(net,x,ix)
        z=extract(net,x,ix,ym,ys,cut)
        v,m=simulate(f,ym,ys,5839);v2,m2=simulate(f,ym,ys,6173)
        z.update(V=(v+v2)/2,MI=(m+m2)/2)
        pre=native(marginal(f),ym,ys)
        post=native(cond(f,r[ix].double())[:3],ym,ys)
        target=y[ix].double()*ys+ym
        z.update(blind=crps(pre,target),read=crps(post,target))
        out.append(z)
    z={key:torch.cat([b[key] for b in out]) for key in out[0]}
    assert all(t.isfinite().all() and len(t)==len(te) for t in z.values())
    return {a:b.cpu().numpy() for a,b in z.items()}
if __name__=='__main__':
    for k in map(int,sys.argv[1:]):
        work=P/'folds_PRIVATE'/str(k)
        work.mkdir(parents=True,exist_ok=True)
        os.chdir(work)
        if not Path('cases_PRIVATE.bin').exists():Path('cases_PRIVATE.bin').symlink_to(R/'cases_PRIVATE.bin')
        held=[];zs=[]
        for fold in range(3):
            d=split_fold(k,fold)
            a,b,c=d[1]
            assert not torch.isin(c,torch.cat([a,b])).any()
            held.extend(c.tolist())
            log('fold_start',k=k,fold=fold,train=len(a),holdout=len(c))
            for seed in (1204,4921,7351):train(k,seed,d)
            zs.append(features(k,d))
            log('held_complete',k=k,fold=fold,peak=torch.cuda.max_memory_allocated()//2**20)
        assert sorted(held)==sorted(split_data(k)[1][0].tolist())
        np.savez_compressed(P/f'{k}_oof_PRIVATE.npz',**{a:np.concatenate([b[a] for b in zs]) for a in zs[0]})
        log('oof_saved',k=k,n=len(held))
    log('complete')

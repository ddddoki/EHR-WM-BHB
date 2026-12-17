from evaluate import *
import importlib.util
ROOT=Path('../veriworld_20261216_r2')
spec=importlib.util.spec_from_file_location('old',ROOT/'world.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
@torch.inference_mode()
def check(k):
    x,splits,r,y,ym,ys=split_data(k)
    xo,sp,ro,yo,mo,so=old.split_data(k)
    assert all(torch.equal(u,v) for u,v in zip(splits,sp))
    assert all(torch.equal(u,v) for u,v in [(r,ro),(y,yo),(ym,mo),(ys,so),(x[1],xo[1]),(x[2],xo[2]),(x[0][:,1:],xo[0][:,1:])])
    tr,dv,te=splits
    assert (x[0][:,0]==0).all() and (xo[0][:,0]>0).all()
    assert [len(z) for z in splits]=={7:[11134,1629,3235],8:[2472,323,674]}[k]
    def load(base):
        net=[]
        for seed in (1204,4921,7351):
            m=World().cuda().eval()
            m.load_state_dict(torch.load(base/f'{k}_{seed}_PRIVATE.pt',map_location='cuda',weights_only=True)['model'])
            net.append(m)
        return net
    net=load(ROOT)
    known=np.load(ROOT/f'{k}_replay_PRIVATE.npz')
    parts=[]
    for ix in te.split(64):
        f=pack(net,xo,ix)
        v0,mi0=simulate(f,ym,ys,5839);v1,mi1=simulate(f,ym,ys,6173)
        parts.append(torch.stack([(v0+v1)/2,(mi0+mi1)/2]))
    scores=[]
    for ix in te.split(256):
        f=pack(net,xo,ix)
        pre=native(marginal(f),ym,ys)
        post=native(cond(f,r[ix].double())[:3],ym,ys)
        target=y[ix].double()*ys+ym
        scores.append(torch.stack([crps(pre,target),crps(post,target),dist(pre,post)]))
    z=torch.cat([torch.cat(parts,1),torch.cat(scores,1)]).cpu().numpy()
    err={lab:float(abs(z[j]-known[lab]).max()) for j,lab in enumerate(['V','MI','hidden','read','D'])}
    log('old_replay',task=k,max_abs=err)
    assert max(err.values()) < 1e-7
    assert np.max(abs(known['short']-(xo[0][te,2]-xo[0][te,0]).cpu().numpy()))<1e-6
    net=load(Path('.'))
    feats=torch.cat([x[0][:,1:],(x[1]!=0).sum(1,keepdims=True).float().log1p()],1).double()
    # Only panel time, release time and history count. Fit on validation patients.
    fit=[]
    for ix in dv.split(256):
        f=pack(net,x,ix)
        target=y[ix].double()*ys+ym
        fit.append(crps(native(marginal(f),ym,ys),target)-crps(native(cond(f,r[ix].double())[:3],ym,ys),target))
    delta=torch.cat(fit)
    std,mean=torch.std_mean(feats[dv],dim=0,unbiased=False)
    feats=(feats-mean)/std.clamp_min(1.e-8)
    t=feats[dv]
    w=torch.linalg.solve(t.T@t/len(t)+.5*torch.eye(3,dtype=t.dtype,device=t.device),t.T@(delta-delta.mean())/len(t))
    baseline=feats[te]@w+delta.mean()
    assert baseline.isfinite().all()
    np.save(f'{k}_simple_PRIVATE.npy',baseline.cpu().numpy())
    log('passed',task=k,counts=[len(z) for z in splits],peak=int(torch.cuda.max_memory_allocated()/2**20))
for k in [7,8]:check(k)
Path('match.done').touch()

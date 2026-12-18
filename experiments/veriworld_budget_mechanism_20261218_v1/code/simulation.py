"""Synthetic two-point outcome, calibration and the finite-pool cutoff identity.
Branch noise schedules are stress tests, not estimates from patient data."""
import torch,numpy as np,csv,json
def trial(reps,n,seed):
    rng=torch.Generator(device='cuda').manual_seed(seed)
    def uniform(k):return torch.rand((reps,k),device='cuda',dtype=torch.float64,generator=rng)
    def law(k):
        u=uniform(k)
        t=.5*u**1.5
        r=(uniform(k)>.5).double()*2-1
        p=.5+r*t
        y=(uniform(k)<p).double()
        d=(y-.5).square()-(y-p).square()
        v=t.square()
        return u,v,d
    _,_,d=law(132)
    pos=d.clamp_min(0)
    rho=pos.mean(1).square()/pos.square().mean(1).clamp_min(1.e-20)
    u,V,D=law(n)
    eps=torch.randn((reps,4,n),device='cuda',dtype=V.dtype,generator=rng)
    def rank(x):return (x.argsort(dim=2).argsort(dim=2).double()+.5)/n
    noise=torch.stack([.02+.3*(1-u),.02+.3*u,.16+0*u,.04+.45*(u-.75).abs()],1)
    varying=rank(u[:,None]+noise*eps)
    options=dict(perfect=rank(u[:,None].expand(-1,4,-1)),
                 identical_noise=rank(u[:,None]+.16*eps),
                 varying=varying,swapped=varying[:,[1,0,2,3]])
    def allocate(S,b):
        # Split fractional mass and any ties at the marginal unit.
        v=S.sort(1,descending=True).values[:,int(np.ceil(n*b))-1:][:,:1]
        high=(S>v).double()
        equal=(S==v).double()
        A=high+equal*((b*n-high.sum(1,True))/equal.sum(1,True))
        assert (A.mean(1)-b).abs().max()<1e-12
        return A,v
    rows=[]
    for b in [.1,.25,.5,.75]:
        m=torch.exp(-.5*((b-rho)/.115).square())
        p=torch.sigmoid((b-rho)/.12)
        alpha=torch.stack([(1-m)*(1-p),(1-m)*p,m*(1-m),m.square()],1)
        opt,c=allocate(V,b)
        for name,E in options.items():
            gains={}
            for key,S in [('oracle',V),('adaptive',(alpha[:,:,None]*E).sum(1)),('equal',E.mean(1))]:
                A,_=allocate(S,b)
                G=((A-b)*V).mean(1)
                real=((A-b)*D).mean(1)
                L=((opt-A)*V).mean(1)
                exact=((opt-A).abs()*(V-c).abs()).mean(1)
                err=(L-exact).abs().max().item()
                assert err<1.e-12 and L.min()>-1.e-12
                if key=='oracle' or name=='perfect':assert L.abs().max()<1.e-12
                gains[key]=(G,L,real,err)
            for key,(G,L,real,err) in gains.items():
                d=G-gains['equal'][0]
                rows.append([name,int(b*100),key,reps,n,float(rho.mean()),float(G.mean()),
                         float(real.mean()),float(L.mean()),float(d.mean()),float(d.std()/reps**.5),err])
    return rows
if __name__=='__main__':
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.025)
    x=torch.tensor([.25,.33],device='cuda',requires_grad=True)
    torch.sigmoid(x).sum().backward()
    assert x.grad.isfinite().all() and x.grad.min()>0
    trial(3,64,7117)
    rows=trial(512,500,20261218)
    with open('synthetic.csv','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('profile budget rule repetitions pool_size rho_mean expected_gain observed_gain expected_regret vs_equal mc_se max_identity_error'.split())
        w.writerows(rows)
    print('identity checked',max(r[-1] for r in rows),'peak',torch.cuda.max_memory_allocated()//2**20)

from evaluate import *
from stats import ci,data
@torch.no_grad()
def run_sens(k):
    x,(_,_,te),r,y,ym,ys=split_data(k)
    net=[]
    for seed in (1204,4921,7351):
        z=torch.load(f'{k}_{seed}_PRIVATE.pt',map_location='cuda',weights_only=True)
        nn1=World().cuda().eval();nn1.load_state_dict(z['model']);net.append(nn1)
    z=data(f'{k}_replay_PRIVATE.npz')
    dv=data(f'dev{k}_replay_PRIVATE.npz')
    alpha=((dv['delta'].mean()+dv['D'].mean())/(2*dv['D'].mean())).clamp(0,1)
    sv=[];mi=[];one=[[] for i in net];g=[[] for i in net]
    for ix in te.split(32):
        f=pack(net,x,ix)
        v,i=simulate(f,ym,ys,199955,4096);sv.append(v);mi.append(i)
        for l,model in enumerate(net):
            f=pack([model],x,ix)
            one[l].append(simulate(f,ym,ys,199955,1024)[0])
            target=y[ix].double()*ys+ym
            g[l].append(crps(native(marginal(f),ym,ys),target)-crps(native(cond(f,r[ix].double())[:3],ym,ys),target))
    Y=z['delta'];gs=[torch.cat(a) for a in g]
    ids=dict(V=torch.cat(sv),MI=torch.cat(mi),V512=z['V'],SD=z['SD'],**{'seed'+str(i):torch.cat(a) for i,a in enumerate(one)})
    assert all(a.isfinite().all() for a in ids.values())
    n=len(Y)
    orders={a:torch.unique(-b,sorted=True,return_inverse=True)[1] for a,b in ids.items()}
    torch.manual_seed(20261216)
    stats={}
    for i in range(0,4001,256):
        bs=min(256,4001-i);idx=torch.randint(n,(bs,n),device='cuda')
        W=torch.zeros_like(idx,dtype=torch.double).scatter_add_(1,idx,torch.ones_like(idx,dtype=torch.double))/n
        if i==0:W[0]=1/n
        temp=alpha*Y+alpha*(1-alpha)*z['D']
        row={'temp_gain':W@temp,'temp_vs_full':W@(temp-Y),'temp_pct':100*(W@temp)/(W@z['hidden'])}
        for name,ids1 in orders.items():
            ix=ids1.expand_as(W)
            mass=torch.zeros_like(W).scatter_add_(1,ix,W)
            gt=(mass.cumsum(1)-mass).gather(1,ix);eq=mass.gather(1,ix)
            a=W*(((.5-gt)/eq.clamp_min(1e-16)).clamp(0,1)-.5)
            if name.startswith('seed'):
                row['read_'+name]=W@gs[int(name[-1])]
            row['G_'+name]=a@Y
            if name=='V':row['G_temp']=a@temp
        for name in ('MI','SD','V512'):row['Vminus_'+name]=row['G_V']-row['G_'+name]
        for name,value in row.items():stats.setdefault(name,[]).append(value)
    out={a:ci(torch.cat(b)) for a,b in stats.items()}
    Path(f'robust_{k}.json').write_text(json.dumps(dict(alpha=float(alpha),stats=out)))
    log('done',task=k,gain=out['G_V'],alpha=float(alpha),peak=int(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':
    fit(8,True)
    for n in sys.argv[1:]:run_sens(int(n))
    log('finished')

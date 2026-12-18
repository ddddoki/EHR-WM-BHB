"""Stability with fixed fitted scores and reader, reallocate each budget on deletion."""
from third import *
def inspect(j,a):
    folder=private/f'locked3_{j}.pt'
    assert digest(folder)==json.loads((results/'locks.json').read_text())['locks'][j]['sha256']
    pack=read(folder)
    ix=pack['ix']
    w,p,n=wp(a,ix)
    wt=w[None,:]*n
    W=wt*(p[None,:]!=torch.arange(n,device=p.device)[:,None]).double()
    W=torch.cat((w[None,:],W/(n-1)))
    assert torch.allclose(W.sum(1),td([1.]*(n+1)))
    b=td(H)/100
    t=read(src/f'o{j}_PRIVATE.pt')
    first,second=full_replay(t,a)
    delta=first-second
    prev=read(private/f'locked2_{j}.pt')
    vals={**pack['scores'],'gp_reconstructed':td(read(private/f'o{j}.pt')['extra']['mt'])}
    vals['gp_rounded']=torch.round(vals['gp_reconstructed']*1e12)/1e12
    assert torch.equal(vals['mass'],prev['scores']['mass'])
    gains={};allact={}
    for name,v in vals.items():
        V=v if v.ndim==2 else v.expand(len(b),-1)
        alloc=torch.stack([frac(grouped(v,W),h) for v,h in zip(V,b)],1)
        assert ((W[:,None]*alloc).sum(2)-b).abs().max()<1e-9
        gains[name]=((W[:,None]*(alloc-b[None,:,None]))@delta).cpu().numpy()
        allact[name]=alloc[0]
    changes={k:float(w@(v[1]-allact['MTGP'][1]).abs())/2 for k,v in allact.items()}
    return n,gains,changes
def main():
    a=setup()
    gradients()
    data=[inspect(j,a) for j in range(5)]
    out=[]
    h0={k:np.array([n*x[k][0] for n,x,_ in data]).sum(0) for k in data[0][1]}
    drop={k:np.vstack([(h0[k][None]-n*x[k][0]+(n-1)*x[k][1:])/131 for n,x,_ in data]) for k in h0}
    ctrl=np.stack([drop[k] for k in BASE]).max(0)
    for k,z in drop.items():
        diff=z-ctrl
        frac25=sum(n/132*c[k] for n,_,c in data)
        wins=(diff>1e-10).sum(0)
        out.append([k,*h0[k]/132,frac25,*wins,int((diff>1e-10).all(1).sum()),int((z>drop['VeriWorld']+1e-10).all(1).sum()),diff[:,1].min(),diff[:,1].max()])
    dump('deletions.csv','name b10 b25 b50 b75 changed_mass25 win10 win25 win50 win75 win_all over_old_all min25 max25',out)
    log('stress_done')
if __name__=='__main__':main()


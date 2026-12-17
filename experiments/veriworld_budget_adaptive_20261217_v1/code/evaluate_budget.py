"""Replay all frozen policies. No parameter fitting or policy selection here."""
from train import *
def prepare(cfg,co):
    x,w,p,n,a=data(False)
    assert n==30
    if co=='compact':
        from sensitivity import compact_inputs
        z=compact_inputs(x,a)
        z['u']=1-z['risk'];z['ell']=x['ell']
        x=z
        src=np.load(C/'VW_-1_PRIVATE.npz')
        refs={i:td(np.load(C/f'{i}_-1_PRIVATE.npz')['V']) for i in ('EHR','Health')}
        refs.update({i:td(j) for i,j in np.load(C/'legacy/matched_scores_PRIVATE.npz').items()})
        refs['time_to_draw']=td(src['short'])
    else:
        src=a
        extras=extra(x,json.loads((Q/'locked.json').read_bytes()),a)
        refs={k:extras[k] for k in ('EHR','Health','MTGP','OracleImitator','EIG-Cost','EDDI','ACTMED','EIG_joint','CircuITS','time_to_draw')}
    Z=channels(x,[td(u) for u in cfg['params']])
    if co=='frozen':
        old=torch.load(R3/'locked_outer_PRIVATE.pt',weights_only=True,map_location='cuda')[0]
        assert torch.allclose(Z[:,3],old['residual'],atol=1e-9,rtol=1e-9)
        print('R3 reconstruction max abs error',float((Z[:,3]-old['residual']).abs().max()))
    refs.update({k:Z[:,i] for i,k in enumerate(KEYS[:3])})
    paper=list(refs)
    refs.update({k:Z[:,i] for i,k in enumerate(KEYS) if i>=3})
    if co=='frozen':
        refs.update({k:extras[k] for k in ['history_time','ridge','ridge_noV','timing','policy','residual_IQR']})
    return Z,w,p,n,refs,paper,src
def run(cfg,co,prefix=''):
    Z,w,p,n,refs,paper,src=prepare(cfg,co)
    specs={s['name']:s for s in cfg['policies']}
    primary=cfg['chosen']['primary']
    history=list(refs)+['three_ranks','rank75','maxrank','product']
    def allocations(W,budgets,keep):
        b=td(budgets)/100
        r=ranks(Z,W)
        fixed={**refs,'three_ranks':(r[:,:,0]+r[:,:,1]+2*r[:,:,2])/4,'rank75':.75*r[:,:,0]+.25*r[:,:,1],
               'maxrank':torch.maximum(r[:,:,0],r[:,:,1]),'product':Z[:,0]*Z[:,2]}
        for key,z in fixed.items():
            if key not in keep:continue
            g=grouped(z,W)
            yield key,torch.stack([frac(g,q) for q in b],1)
        for key,s in specs.items():
            if key not in keep:continue
            raw=score(s,Z,r,b,W)
            yield key,torch.stack([frac(grouped(raw[:,j],W),q) for j,q in enumerate(b)],1)
    # Materialize the scoring decision for every rule before evaluating any held-out scores.
    allk=history+list(specs)
    alloc=dict(allocations(w[None],H,allk))
    assert set(alloc)==set(allk)
    d=td(src['blind']-src['read'])
    assert d.isfinite().all()
    def evaluate(W):
        loss={};churn={}
        for k,a in allocations(W,H,allk):
            b=td(H)/100
            assert ((a*W[:,None,:]).sum(2)-b).abs().max()<1.e-9
            loss[k]=((a-b[None,:,None])*(W*d)[:,None]).sum(2)
            if k==primary:
                churn=((a[:,:-1]-a[:,1:]).clamp_min(0)*W[:,None]).sum(2)
        return torch.stack([loss[k] for k in allk],1),churn
    blocks=[];ch=[]
    for W in weights('BHB',w,p,n,4000):
        mass,c=evaluate(W)
        blocks.append(mass);ch.append(c)
    L=torch.cat(blocks).cpu().numpy()
    churn=torch.cat(ch).cpu().numpy()
    loo=evaluate(w[None]*(p[None]!=torch.arange(n,device='cuda')[:,None])*n/(n-1))[0].cpu().numpy()
    assert L.shape==(4001,len(allk),4) and np.isfinite(L).all()
    if co=='frozen':
        for k,h,expect in [('V',25,.073448356842),('IQR',25,.11258259866),('history',10,.07617885132),
              ('aligned',25,.11363831649),('residual',25,.1148213452),('residual',50,.11905334862),('rank75',75,.06953013144)]:
            assert abs(L[0,allk.index(k),H.index(h)]-expect)<1e-8,(k,h)
    panel=[];contr=[];summary=[]
    first=allk.index(primary)
    for i,k in enumerate(allk):
        family=specs[k]['type'] if k in specs else ('benchmark' if k in paper else 'previous')
        for j,h in enumerate(H):
            u=L[:,i,j]
            panel.append([co,k,family,int(k==primary),h,*interval(u),*interval(u-L[:,allk.index('V'),j])])
        if k in list(specs)+['residual','V','history','aligned','three_ranks']:
            row=[co,k,int(k==primary),*L[0,i],float(L[0,i].mean())]
            for comp in [paper,history]:
                margin=L[0,i]-L[0,:len(comp)].max(axis=0)
                row.extend([int((margin>1.e-10).sum()),int((abs(margin)<=1.e-10).sum()),float(margin.min())])
            summary.append(row)
    for group,comp in [('paper',paper),('prior',history),('original',['V']),('R3',['residual']),('static',[cfg['chosen']['static']])]:
        idx=[allk.index(t) for t in comp]
        for j,h in enumerate(H):
            k=idx[int(L[0,idx,j].argmax())]
            diff=L[:,first,j]-L[:,k,j]
            paired=loo[:,first,j]-loo[:,k,j]
            robust=L[:,first,j]-L[:,idx,j].max(1)
            removed=float(.5*w@(alloc[primary][0,j]-alloc[allk[k]][0,j]).abs())
            contr.append([co,group,h,allk[k],L[0,k,j],*interval(diff),*interval(robust)[1:],removed,
                          int((paired>1e-10).sum()),int((paired< -1e-10).sum()),int((abs(paired)<=1e-10).sum())])
    write(prefix+co+'_scores','reader policy type primary budget gain lower upper vs_V vs_V_low vs_V_high',panel)
    write(prefix+co+'_tests','reader reference budget best gain_ref paired low high remax_low remax_high swap_mass loo_better loo_worse loo_equal',contr)
    write(prefix+co+'_summary','reader policy primary b10 b25 b50 b75 mean wins_paper ties_paper worst_paper wins_prior ties_prior worst_prior',summary)
    write(prefix+co+'_nesting','reader lower_budget higher_budget removed_mass lower upper',
           [[co,H[j],H[j+1],*interval(churn[:,j])] for j in range(len(H)-1)])
    print(co,primary,'mean, wins/ties/min margins:')
    for row in summary:
        if row[1] in ['V','residual','history',*cfg['chosen'].values()] or row[8]>=3:print(row[1],np.round(row[3:],6))
    print('best previous',[(r[2],r[3],round(r[4],6)) for r in contr if r[1]=='prior'])
    print('churn',churn[0],'peak',torch.cuda.max_memory_allocated()//1048576)
if __name__=='__main__':
    gradients()
    raw=Path('model.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sys.argv[1]
    run(json.loads(raw),sys.argv[2])

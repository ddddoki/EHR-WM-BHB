"""Matched read budgets, reader, pre-disclosure information and fitted branches."""
from transfer import *
def acts(scores,G):
    out=[]
    for t,h in enumerate(budgets):
        s=scores[:,t]
        z=grouped(s.expand_as(G),G)
        out.append(frac(z,h/100))
    A=torch.stack(out,1)
    assert ((G[:,None]*A).sum(-1)-td(budgets)/100).abs().max()<1e-9
    return A
def evaluate(j,a,manifest):
    q,wt,p,n=get(j,a)
    groups,C,hist=grouped_reports(q['ix'],a,wt)
    W=torch.cat(list(boot(wt,p,n,j)))
    E,Gate,exact=splits(q,W)
    old=torch.stack([q['fixed'][k][0] for k in ('static_r','static_h')])[None]
    delta=actual(j,a,q)
    b=td(budgets)/100
    out={}
    for family,X in [('four',E),('two',old)]:
        M=manifest['folds'][j][family]['mixtures']
        for mode in ['window','report']:
            g=W if mode=='window' else W@groups
            G=g[:,None,:]
            Z=X if mode=='window' else X@C
            d=delta if mode=='window' else C.T@delta
            assert torch.allclose(g@d,W@delta)
            base=td(M['best_fixed'])@Z
            fixed=acts(base,g)
            # Tie-aware proximity to the fixed policy's quota in patient mass.
            # An interval spanning the cutoff is always local.
            bands=[]
            for i in range(len(b)):
                above,tied=grouped(base[:,i].expand_as(g),g)
                bands.append((above<b[i]+.05)&(above+tied>b[i]-.05))
            boundary=torch.stack(bands,1)
            def window(values):return values if mode=='window' else values@groups.T
            for name in list(M)+['direct_V']:
                if name=='direct_V':
                    s=q['fixed']['V'][None]
                    if mode=='report': s=s@C
                else:s=td(M[name])@Z
                if name=='joint' and mode=='window':
                    torch.testing.assert_close(exact,s,rtol=0.,atol=1.e-11)
                A=acts(s,g)
                gain=(G*(A-b[None,:,None]))@d
                shift=A-fixed
                change=window(shift)*W[:,None,:]
                pos=change@delta.clamp_min(0)
                avoided=-(change@(-delta).clamp_min(0))
                trade=.5*(G*shift.abs()).sum(-1)
                near=(G*boundary*shift)@d
                far=(G*(~boundary)*shift)@d
                near_mass=.5*(G*boundary*shift.abs()).sum(-1)
                torch.testing.assert_close(pos+avoided,near+far,rtol=1e-7,atol=1e-10)
                torch.testing.assert_close(gain-(G*(fixed-b[None,:,None]))@d,near+far,rtol=1e-7,atol=1e-10)
                selected=window(A)*W[:,None,:]
                capture=selected@delta.clamp_min(0)
                avoided_abs=(W[:,None]-selected)@(-delta).clamp_min(0)
                crossed=(G*(A[:,:-1]-A[:,1:]).clamp_min(0)).sum(-1)
                # Priorities compared using weighted midranks at adjacent operating points.
                ranks=[]
                for i in range(len(b)):
                    high,mass=grouped(s[0,i:i+1],g[:1])
                    ranks.append(1-high[0]-.5*mass[0])
                ranks=torch.stack(ranks)
                drift=(ranks[1:]-ranks[:-1]).abs()@g[0]
                Y=torch.stack([gain,pos,avoided,trade,near,far,near_mass,capture,avoided_abs],2)
                assert torch.isfinite(Y).all()
                out[mode,family,name]=(Y.cpu().numpy(),crossed.cpu().numpy(),drift.cpu().numpy())
                if name in ('best_fixed','mean_gate','uniform','utility_fixed','direct_V','r','h','equal',*['small','broad','mtgp','calibrated']):
                    assert crossed.abs().max()<1.e-9
            log("replayed",fold=j,family=family,mode=mode,peak=torch.cuda.max_memory_allocated()//2**20)
    return n,out

def report(sets):
    a=[];f=[];trans=[];summary=[];diag=[]
    archive={(r['mode'],r['policy'],int(r['budget'])):r for r in csv.DictReader(open(prev/'budgets.csv'))}
    checks=0
    def aggregate(key,component):
        return sum(n/132*D[key][component] for n,D in sets)
    metricnames='positive_change loss_avoided traded local_net nonlocal_net local_traded positive_kept loss_skipped'.split()
    for key in sets[0][1]:
        mode,family,name=key
        get=lambda k:aggregate((mode,family,k),0)[:,:,0]
        X=aggregate(key,0)
        Z=X[:,:,0]
        shift=aggregate(key,1);drift=aggregate(key,2)
        h='joint' if family=='four' else 'paper'
        fixed=get('best_fixed')
        vsfixed=Z-fixed
        assert np.allclose(vsfixed,X[:,:,1]+X[:,:,2],atol=1e-10)
        vh=Z-get(h);vssoft=Z-get('utility_fixed')
        for i,t in enumerate(budgets):
            if name in ('joint','paper','direct_V'):
                old=archive[mode,{'joint':'joint','paper':'VeriWorld','direct_V':'V'}[name],t]
                # Historical static scores and the recomputed paired policies can
                # have different floating point tie conventions. Verify point gains.
                assert abs(Z[0,i]-float(old['gain']))<1e-9,(key,t,Z[0,i],old['gain'])
                checks+=1
            a.append([*key,t,*ci(Z[:,i]),*ci(vsfixed[:,i]),*ci(vh[:,i]),*ci(vssoft[:,i])])
            diag.append([*key,t,*[v for k in range(1,9) for v in ci(X[:,i,k])]])
            if i>0:trans.append([*key,budgets[i-1],t,*ci(shift[:,i-1]),drift[i-1]])
            for j,(n,data) in enumerate(sets):
                f.append([*key,t,j,n,data[key][0][0,i,0]])
        for label,ii in [('main',idx),('extra',[x for x in range(14) if x not in idx]),('all',list(range(14)))]:
            mean=lambda m:m[:,ii].mean(1)
            dif=[(D[key][0][0,ii,0]-D[mode,family,'best_fixed'][0][0,ii,0]).mean() for n,D in sets]
            wins=sum(d>1.e-10 for d in dif);loss=sum(d< -1.e-10 for d in dif)
            summary.append([*key,label,*ci(mean(Z)),*ci(mean(vsfixed)),*ci(mean(vh)),*ci(mean(vssoft)),
                            wins,loss,5-wins-loss,int((vsfixed[0,ii]>1.e-10).sum()),int((vsfixed[0,ii]<-1.e-10).sum())])
            if label=='main' and name in ['joint','best_fixed','utility','paper']:
                print(*key,*np.round([mean(Z)[0],*ci(mean(vsfixed))],6))
    head='mode family policy '
    common=' gain low high vs_fixed fixed_low fixed_high vs_adaptive adaptive_low adaptive_high vs_soft_fixed soft_low soft_high'
    csvfile('budgets',head+'budget'+common,a)
    csvfile('summary',head+'grid'+common+' folds_won folds_lost folds_tied budgets_won budgets_lost',summary)
    csvfile('cutoff',head+'budget '+' '.join(x+s for x in metricnames for s in ['','_low','_high']),diag)
    csvfile('stability',head+'before after dropped low high rank_shift',trans)
    csvfile('folds',head+'budget fold patients gain',f)
    Path('verify.json').write_text(json.dumps(dict(locks=digest('mechanism.json'),checks=checks,points=len(a),
           patients=132,resamples=4000,peak_MiB=torch.cuda.max_memory_allocated()//2**20),indent=2))
    log('verified',count=checks,rows=len(a))
if __name__=='__main__':
    a=init()
    assert Path('training.done').exists()
    m=json.loads(Path('mechanism.json').read_bytes())
    data=[evaluate(j,a,m) for j in range(5)]
    report(data)

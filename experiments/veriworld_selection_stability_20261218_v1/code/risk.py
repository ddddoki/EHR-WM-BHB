"""Decompose potential CRPS changes into improvements and losses before disclosure."""
from stabilize import *
from policy import ridge
import joint as J

# Same gate and GP branches as joint for all policies.
variants=['asymmetric','empirical','simulated','conservative','screen','separate']
methods=['joint',*variants,'locked_joint']

@torch.no_grad()
def simulate(law,gs,V):
    # Only pre-disclosure joint parameters are accepted.
    u,w=J.gauss(96)
    weights=w/(1-u).square()
    p=J.cdf(law,(u/(1-u)).log().expand(len(V),-1)).clamp(1.e-14,1-1.e-14)
    bounds=[J.invcdf(J.marginal(g),p) for g in gs]
    s=J.uniform(512,5,5839)
    outcomes=[];variances=[]
    for g in gs:
        P,ly=J.draw_panel(g,s)
        ranks=J.cdf(J.marginal(g),ly)
        for panel,r in zip(P.split(128,1),ranks.split(128,1)):
            post=J.conditional(gs,panel,bounds)[0]
            observed=(p[:,None]>=r[:,:,None]).double()
            gap=p[:,None]-post
            outcomes.append((gap*(p[:,None]+post-2*observed))@weights)
            variances.append(gap.square()@weights)
    v=torch.cat(variances,1).mean(1)
    torch.testing.assert_close(v,V,rtol=1.e-7,atol=1.e-10)
    D=torch.cat(outcomes,1)
    assert D.shape==(len(V),1536) and torch.isfinite(D).all() and D.is_cuda
    benefit=D.clamp_min(0).mean(1)
    loss=(-D).clamp_min(0).mean(1)
    torch.testing.assert_close(benefit-loss,D.mean(1),rtol=1e-9,atol=1e-12)
    return dict(benefit=benefit,loss=loss,prob=(D<0).double().mean(1),
                dispersion=D.std(1)),(v-V).abs().max().item()

def prepare(j,a,prev):
    assert digest(work/f'{j}.pt')==prev['folds'][j]['file_hash']
    q=read(work/f'{j}.pt')
    def dataset(k):
        t=read(src/((f'o{j}' if k==j else f'i{j}_{k}')+'_PRIVATE.pt'))
        x=block(j,k,a)
        assert np.array_equal(t['ix'],np.flatnonzero(a['fold']==k))
        if k==j:
            assert np.array_equal(t['ix'],q['ix']) and not set(x).intersection(
                {'delta','blind','read','panel','y','A'})
        risk,error=simulate(t['law'],t['gs'],x['V'])
        return {**x,**risk},error
    rows=[dataset(k) for k in range(5)]
    err=max(v for _,v in rows)
    x=combine([u for k,(u,_) in enumerate(rows) if j!=k])
    z=rows[j][0]
    w=x['wt']/x['wt'].sum()
    d=x['delta']; plus=d.clamp_min(0); minus=(-d).clamp_min(0)
    sim=' benefit loss prob dispersion'
    def inputs(t):return {**local(t),**{k:t[k] for k in sim.split()}}
    L,U=inputs(x),inputs(z)
    def reg(keys,target,penalty):
        return ridge(vec(L,keys.split()),target,w,vec(U,keys.split()),penalty)
    core='tim lag h l ps ratio prop innovation novelty gp loggp sparse age delay known v m logv shrink confidence var r2 iqr med'
    history=core+' glu gap bc risk entropy'
    pos=reg(core,plus,2.)
    net=pos-reg(history,minus,4.)
    good=reg(core+sim,plus,2.)
    cost=reg(history+sim,minus,4.)
    signed=good-cost
    probability=reg(history+sim,(d<0.).double(),4.)
    fields,_,_=raw(x,z,td(budgets)/100)
    fields=fields[0]
    assert torch.equal(pair(fields,fields),q['pair'])
    def changed(mapping):
        F=fields.clone()
        for c,score in mapping.items(): F[c]=score
        assert torch.isfinite(F).all()
        return pair(F,F)
    A=changed({1:good,4:signed})
    q['risk']=dict(asymmetric=A,empirical=changed({4:net}),
        simulated=changed({4:signed}),conservative=.5*(q['pair']+A),
        screen=changed({4:-probability}),separate=changed({1:pos,4:net}))
    assert list(q['risk'])==variants
    path=work/f'risk{j}.pt'
    save(path,q)
    log('decomposition locked',fold=j,reproduced_v_error=err,peak_MB=torch.cuda.max_memory_allocated()//2**20)
    return dict(fold=j,file_hash=digest(path),v_error=err)

def predict(q,W):
    fixed={k:q['fixed'][k][None] for k in base+['locked_joint']}
    for name,mat in dict(joint=q['pair'],**q['risk']).items():
        fixed[name]=mix(tabulate(mat,W),q['m'],q['p'])
    return fixed

from assess import boot,ci
from joint import full_replay
import csv
def csvfile(file,header,rows):
    with open('risk_'+file+'.csv','w',newline='') as fp:
        wr=csv.writer(fp,lineterminator='\n')
        wr.writerow(header.split());wr.writerows(rows)
def grouped_reports(ix,a,wt):
    # A target draw serves as an exact time anchor for comparing panel timestamps.
    end,ps,ta=np.rint(a['q'][ix].T*43200).astype(np.int64)
    key=np.stack([a['draw'][ix],end-ps,end-ta],1)
    _,g=np.unique(key,axis=0,return_inverse=True)
    g=g.reshape(-1)
    hist=np.bincount(g)
    for i in range(len(hist)):
        s=ix[g==i]
        assert len(set(a['pid'][s]))==len(set(a['draw'][s]))==1
        assert np.allclose(a['panel'][s],a['panel'][s[0]]) and np.allclose(a['y'][s],a['y'][s[0]])
    group=torch.nn.functional.one_hot(ints(g),num_classes=len(hist)).double()
    center=wt[:,None]*group
    center=center/center.sum(0)
    return group,center,np.bincount(hist,minlength=4)
def fold(j,a,manifest):
    path=work/f'risk{j}.pt'
    assert digest(path)==manifest['folds'][j]['file_hash']
    q=read(path);ix=q['ix']
    t=read(src/f'o{j}_PRIVATE.pt')
    assert np.array_equal(t['ix'],ix)
    wt,p,n=wp(a,ix)
    groups,C,hist=grouped_reports(ix,a,wt)
    blind,revealed=full_replay(t,a)
    delta=blind-revealed
    W=torch.cat(list(boot(wt,p,n,j))+[wt[None]*n*(p[None]!=torch.arange(n,device=p.device)[:,None])/(n-1)])
    assert W.shape==(4001+n,len(ix)) and (W.sum(1)-1).abs().max()<1e-10
    scores=predict(q,W)
    torch.testing.assert_close(scores['joint'][0],scores['locked_joint'][0],atol=2e-11,rtol=0.)
    b=td(budgets)/100
    vals={}
    for mode in ['window','report']:
        G=W if mode=='window' else W@groups
        D=delta if mode=='window' else C.T@delta
        assert torch.allclose(G@D,W@delta)
        chunks={}
        for name,v in scores.items():
            proj=v if mode=='window' else v@C
            portions=[]
            for i,h in enumerate(budgets):
                zz=proj[0,i] if len(proj)==1 else proj[:,i]
                action=frac(grouped(zz,G),h/100)
                portions.append(action)
            act=torch.stack(portions,1)
            assert ((G[:,None,:]*act).sum(2)-b).abs().max()<1e-9
            gain=(G[:,None,:]*(act-b[None,:,None]))@D
            # Independent point verification against direct CRPS means.
            P=proj[0]
            if len(proj)>1:P=(P*1e12).round()
            higher=(P[:,None,:]>P[:,:,None]).double()@G[0]
            tied=(P[:,None,:]==P[:,:,None]).double()@G[0]
            at=((b[:,None]-higher)/tied).clamp(0.,1.)
            assert (at-act[0]).abs().max()<1e-9
            exposed=at if mode=='window' else at@groups.T
            alt=(1-b)*(wt@blind)+b*(wt@revealed)-((1-exposed)*blind+exposed*revealed)@wt
            assert (alt-gain[0]).abs().max()<1e-9
            chunks[name]=gain.cpu().numpy()
            if name in methods:
                half=act[:,budgets.index(50)]
                if mode=='report':half=half@groups.T
                skip=(W*(1-half))@((delta<0).double())*2
                selected=(W*half)@((delta<0).double())*2
                chunks[name+'_gap']=(skip-selected).cpu().numpy()
                chunks[name+'_vsfull']=(gain[:,budgets.index(50)]-.5*(W@delta)).cpu().numpy()
        vals[mode]=chunks
    log('fold done',fold=j,n=n,reports=int(groups.shape[1]),windows=len(ix),peak_MB=torch.cuda.max_memory_allocated()//2**20)
    return n,vals,hist
def combine_results(sets):
    A=[];D=[];R=[];F=[];X=[]
    old={(t['policy'],int(t['budget'])):t for t in csv.DictReader(open(up/'results4/budgets.csv'))}
    maxerr=0.
    for mode in ['window','report']:
        runs=[(n,rows[mode]) for n,rows,_ in sets]
        agg={k:sum(n/132*z[k][:4001] for n,z in runs) for k in runs[0][1]}
        if mode=='window':
            for k in base+['locked_joint']:
                for i in idx:
                    r=old['adaptive' if k=='locked_joint' else k,budgets[i]]
                    gold=[float(r[m]) for m in ['gain','low','high']]
                    maxerr=max(maxerr,float(np.max(np.abs(np.array(ci(agg[k][:,i]))-gold))))
            log('match',max_abs_diff=maxerr)
            assert maxerr<1e-8
        allk=base+methods
        val={k:agg[k] for k in allk}
        loo={k:np.vstack([(132*val[k][0]-n*z[k][0]+(n-1)*z[k][4001:])/131 for n,z in runs]) for k in allk}
        ctrl=np.stack([val[k] for k in base]).max(0)
        lod=np.stack([loo[k] for k in base]).max(0)
        best=[max(base,key=lambda k:val[k][0,i]) for i in range(len(budgets))]
        for k in allk:
            for i,h in enumerate(budgets):
                points=val[k][:,i]
                wins=(loo[k][:,i]-lod[:,i]>1e-10).sum()
                A.append([mode,k,h,*ci(points),*ci(points-val['joint'][:,i]),best[i],*ci(points-val[best[i]][:,i]),int(wins)])
                for j,(n,z) in enumerate(runs):F.append([mode,k,h,j,n,z[k][0,i]])
            for grid,ind in [('main',idx),('additional',[i for i in range(len(budgets)) if i not in idx]),('all',list(range(len(budgets))))]:
                avg=val[k][:,ind].mean(1)
                diff=avg-val['joint'][:,ind].mean(1)
                delta=loo[k][:,ind]-lod[:,ind]
                delbar=loo[k][:,ind].mean(1)-loo['joint'][:,ind].mean(1)
                D.append([mode,k,grid,*ci(avg),*ci(diff),int((delta>1e-10).all(1).sum()),
                    int((delbar>1e-10).sum()),float(((val[k][1:,ind]-ctrl[1:,ind])>1e-10).all(1).mean()),
                    int((val[k][0,ind]-ctrl[0,ind]>1e-10).sum()),float(delbar.min()),float(delbar.max())])
            if k in methods:
                X.append([mode,k,*ci(agg[k+'_gap']),*ci(agg[k+'_vsfull'])])
    csvfile('budgets','mode policy budget gain low high vs_joint diff_low diff_high leading_control vs_best best_low best_high deletion_wins',A)
    csvfile('summary','mode policy grid gain low high vs_joint diff_low diff_high deletion_all_wins deletion_mean_over_joint bootstrap_all_wins_fraction point_wins deletion_diff_min deletion_diff_max',D)
    csvfile('folds','mode policy budget fold patients gain',F)
    csvfile('diagnostics','mode policy skipped_minus_chosen_negative low high half_vs_full paired_low paired_high',X)
    hist=np.sum([t[2] for t in sets],axis=0)
    assert hist.tolist()==[0,106,38,4] and int(hist.sum())==148
    Path('risk_checks.json').write_text(json.dumps(dict(windows=194,patients=132,draws=135,report_groups=int(hist.sum()),multiplicity=hist.tolist(),reproduction_error=maxerr,point_checks=len(A),resamples=4000,delete_one=132),indent=2))
    for r in D:
        if r[2]=='main' and r[1] in methods:print(*r[:3],*['%.6f'%v for v in r[3:9]],r[9],r[10],r[12])
if __name__=='__main__':
    a=setup()
    gradients()
    previous=json.loads(Path('locks.json').read_bytes())
    locks=[prepare(j,a,previous) for j in range(5)]
    f=Path('risk_locks.json')
    f.write_text(json.dumps(dict(folds=locks,primary='asymmetric',methods=methods,controls=base,primary_budgets=b0,all_budgets=budgets),indent=2))
    manifest=json.loads(f.read_bytes())
    sets=[fold(j,a,manifest) for j in range(5)]
    combine_results(sets)
    log('done')

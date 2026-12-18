"""Paired patient resampling with recomputation of all batch-dependent components."""
from stabilize import *
from assess import boot,ci
from joint import full_replay
import csv
def csvfile(file,header,rows):
    with open(file+'.csv','w',newline='') as fp:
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
    path=work/f'{j}.pt'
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
    Path('checks.json').write_text(json.dumps(dict(windows=194,patients=132,draws=135,report_groups=int(hist.sum()),multiplicity=hist.tolist(),reproduction_error=maxerr,point_checks=len(A),resamples=4000,delete_one=132),indent=2))
    for r in D:
        if r[2]=='main' and r[1] in methods:print(*r[:3],*['%.6f'%v for v in r[3:9]],r[9],r[10],r[12])
if __name__=='__main__':
    a=setup()
    gradients()
    manifest=json.loads(Path('locks.json').read_bytes())
    sets=[fold(j,a,manifest) for j in range(5)]
    combine_results(sets)
    log('done')

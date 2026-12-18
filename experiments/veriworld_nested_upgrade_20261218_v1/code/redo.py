"""Lock every fold and all diagnostics before opening the five evaluation outcomes."""
from policy import *
from candidate import stack_predictions
import csv
from joint import full_replay
results=Path('results4')
results.mkdir(exist_ok=True)
BASE=['VeriWorld','MTGP','time_seconds','direct_delta','V','MI','static_r','static_h','IQR','EHR','Health','CircuITS']
def dump(name,head,rows):
    with (results/name).open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(head.split());writer.writerows(rows)
def lock(j,a):
    train=[block(j,k,a) for k in range(5) if k!=j]
    assert sum(int(t['wt'].sum().round()) for t in train)==132-len(np.unique(a['pid'][a['fold']==j]))
    test=block(j,j,a)
    assert {'delta','A','panel','y'}.isdisjoint(test)
    scores,coef,stat=stack_predictions(train,test)
    previous=read(private/f'locked3_{j}.pt')['scores']['joint']
    torch.testing.assert_close(scores['adaptive'],previous,atol=1e-12,rtol=0.)
    assert torch.equal(scores['adaptive'].argsort(),previous.argsort())
    log('reproduction_check',fold=j,maxerr=(scores['adaptive']-previous).abs().max().item())
    folder=src/f'gate{j}'
    auth=json.loads((prior/'large_results/locks.json').read_bytes())[j]
    assert digest(folder/'rank.npz')==auth['rank_sha']
    prev=np.load(folder/'rank.npz')
    old={k:td(prev[k]) for k in BASE}
    scores.update(value=test["V"],mi=test["MI"],time=-test["ell"])
    assert torch.allclose(scores['value'],old['V'])
    assert torch.allclose(scores['mi'],old['MI'])
    assert torch.allclose(scores['time']*3600,old['time_seconds'])
    scorefile=private/f'retest_{j}.pt'
    save(scorefile,dict(scores={**scores,**old},ix=np.flatnonzero(a['fold']==j)))
    log("locked",j=j,scores=len(scores))
    return dict(fold=j,sha256=digest(scorefile),n=len(test['V']),alpha=coef.tolist(),branch=stat[0].tolist(),rho=stat[1,0].item())
def evaluate(j,a,entry):
    path=private/f'retest_{j}.pt'
    assert digest(path)==entry['sha256']
    dct=read(path)
    values=dct['scores'];ix=dct['ix']
    t=read(src/f'o{j}_PRIVATE.pt')
    assert np.array_equal(t['ix'],ix)
    hidden,shown=full_replay(t,a)
    d=hidden-shown
    weight,p,n=wp(a,ix)
    assert n==len(np.unique(a['pid'][ix]))
    allw=torch.cat(list(boot(weight,p,n,j)))
    assert allw.shape==(4001,len(d)) and (allw.sum(1)-1).abs().max()<1.e-10
    b=td(H)/100
    cols={}
    acts={}
    for name,v in values.items():
        assert v.isfinite().all()
        if v.ndim==1:v=v[None].expand(len(b),-1)
        action=torch.stack([frac(grouped(row,allw),budget) for row,budget in zip(v,b)],1)
        assert ((allw[:,None]*action).sum(2)-b).abs().max()<1e-9
        gain=((action-b[None,:,None])*allw[:,None,:])@d
        cols[name]=gain.cpu().numpy()
        # A second point calculation uses all pairwise comparisons, including ties.
        higher=(v[:,None,:]>v[:,:,None]).double()@weight
        same=(v[:,None,:]==v[:,:,None]).double()@weight
        act=((b[:,None]-higher)/same).clamp(0,1)
        assert torch.allclose(action[0],act,atol=1e-9,rtol=0.)
        alt=(1-b)*(weight@hidden)+b*(weight@shown)-((1-act)*hidden+act*shown)@weight
        assert (gain[0]-alt).abs().max()<1.e-9
        if name=='adaptive':
            harm=(d<0).double()
            acts['chosen_negative']=(((allw[:,None]*action)@harm)/b).cpu().numpy()
            acts['skipped_negative']=(((allw[:,None]*(1-action))@harm)/(1-b)).cpu().numpy()
            acts['gap']=acts['skipped_negative']-acts['chosen_negative']
            acts['vs_full']=(gain-(1-b)[None,:]*(allw@d)[:,None]).cpu().numpy()
            acts['crps']=(((allw[:,None]*(1-action))@hidden)+((allw[:,None]*action)@shown)).cpu().numpy()
    return n,cols,acts
def summarize(runs):
    assert sum(t[0] for t in runs)==132
    avg=lambda i:{k:sum(n/132*t[k] for n,*rest in runs for t in [rest[i-1]]) for k in runs[0][i]}
    col,acts=avg(1),avg(2)
    ref={(r['metric'],int(r['budget'])):r for r in csv.DictReader(open(prior/'large_results/results.csv'))}
    maxerr=0.
    for k in BASE:
        for i,h in enumerate(H):
            r=ref[k,h]
            gold=np.array([float(r[u]) for u in ('estimate','lower','upper')])
            maxerr=max(maxerr,float(np.max(abs(gold-ci(col[k][:,i])))))
    assert maxerr<1.e-9,maxerr
    log('historical_check',max_abs_diff=maxerr)
    dump('budgets.csv','policy budget gain low high adaptive_minus_policy paired_low paired_high positive_folds',
        [[k,h,*ci(v[:,i]),*ci(col['adaptive'][:,i]-v[:,i]),sum(int(t[1][k][0,i]>0) for t in runs)] for k,v in col.items() for i,h in enumerate(H)])
    dump('diagnostics.csv','metric budget estimate low high',
        [[k,h,*ci(v[:,i])] for k,v in acts.items() for i,h in enumerate(H)])
    dump('folds.csv','outer patients policy budget gain',[[j,n,k,h,v[0,i]] for j,(n,f,_) in enumerate(runs) for k,v in f.items() for i,h in enumerate(H)])
    # Use the observed per-budget maximum as a descriptive hurdle. Pairwise intervals do not adjust for choosing that maximum.
    leaders=[max(BASE,key=lambda k:col[k][0,i]) for i in range(len(H))]
    rows=[]
    for k,v in col.items():
        for i,h in enumerate(H):
            old=col['VeriWorld'][:,i]
            best=col[leaders[i]][:,i]
            mx=np.max(np.stack([col[z][:,i] for z in BASE]),0)
            rows.append([k,h,*ci(v[:,i]-old),leaders[i],*ci(v[:,i]-best),float(np.mean(v[1:,i]>mx[1:]))])
    dump('hurdles.csv','policy budget vs_old old_low old_high leading_control vs_leader leader_low leader_high share_above_all',rows)
    dump('averages.csv','policy equal_budget_mean low high vs_old paired_low paired_high',
         [[k,*ci(v.mean(1)),*ci((v-col['VeriWorld']).mean(1))] for k,v in col.items()])
    for k,v in col.items():print(k,*[round(y,5) for y in v[0]])
    print('hurdles',leaders)
def run():
    a=setup()
    gradients()
    manifest=[lock(j,a) for j in range(5)]
    path=results/'locks.json'
    path.write_text(json.dumps(dict(methods=['outside','gp','calibrated_gp'],candidate='joint',locks=manifest),indent=2))
    log('all_locked',digest=digest(path))
    dump('weights.csv','outer budget effective_mass wide_share outside gp calibrated_gp',[[j,h,m['rho'],m['branch'][l],*[r[l] for r in m['alpha']]] for j,m in enumerate(manifest) for l,h in enumerate(H)])
    runs=[evaluate(j,a,entry) for j,entry in enumerate(manifest)]
    summarize(runs)
    log("done",peak_MB=torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':run()


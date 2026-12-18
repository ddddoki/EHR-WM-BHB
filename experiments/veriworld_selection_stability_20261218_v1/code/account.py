"""Accounting for gains by positive and negative changes with previous scores locked."""
from risk import *
def decompose(j,a,manifest):
    path=work/f'risk{j}.pt'
    assert digest(path)==manifest['folds'][j]['file_hash']
    q=read(path);ix=q['ix']
    wt,p,n=wp(a,ix)
    groups,C,_=grouped_reports(ix,a,wt)
    W=torch.cat(list(boot(wt,p,n,j)))
    assert W.shape==(4001,len(ix))
    t=read(src/f'o{j}_PRIVATE.pt')
    assert np.array_equal(t['ix'],ix)
    blind,revealed=full_replay(t,a)
    d=blind-revealed
    scores=predict(q,W)
    across={}
    for mode in ['window','report']:
        G=W if mode=='window' else W@groups
        rules={k:s if mode=='window' else s@C for k,s in scores.items()
               if k in ['joint',*variants]}
        for i in idx:
            def act(k):
                action=frac(grouped(rules[k][:,i],G),budgets[i]/100)
                return action if mode=='window' else action@groups.T
            former=act('joint')
            for name in variants:
                diff=act(name)-former
                assert ((W*diff).sum(-1)).abs().max()<1.e-10
                changed=W*diff
                ups=changed@d.clamp_min(0)
                saved=-(changed@(-d).clamp_min(0))
                reduction=changed@d
                torch.testing.assert_close(ups+saved,reduction,atol=1e-10,rtol=1e-9)
                traded=changed.abs().sum(1)*.5
                across[mode,name,budgets[i]]=torch.stack((traded,ups,saved,reduction),1).cpu().numpy()
    log('accounted',fold=j,peak_MB=torch.cuda.max_memory_allocated()//2**20)
    return n,across
if __name__=='__main__':
    a=setup();gradients()
    manifest=json.loads(Path('risk_locks.json').read_bytes())
    runs=[decompose(j,a,manifest) for j in range(5)]
    expected={(r['mode'],r['policy'],int(r['budget'])):r for r in csv.DictReader(open('risk_budgets.csv'))}
    rows=[]
    for key in runs[0][1]:
        series=sum(n/132*values[key] for n,values in runs)
        r=expected[key]
        assert np.allclose([float(r[h]) for h in ('vs_joint','diff_low','diff_high')],ci(series[:,-1]),atol=1e-10,rtol=1e-7)
        ups=sum(int(vals[key][0,-1]>1.e-10) for _,vals in runs)
        downs=sum(int(vals[key][0,-1]<-1.e-10) for _,vals in runs)
        rows.append([*key,*[x for col in series.T for x in ci(col)],ups,downs,5-ups-downs])
    csvfile('accounting','mode policy budget reallocated reallocated_low reallocated_high positive_change pos_low pos_high loss_avoided loss_low loss_high net net_low net_high folds_higher folds_lower folds_equal',rows)
    log('done',rows=len(rows))

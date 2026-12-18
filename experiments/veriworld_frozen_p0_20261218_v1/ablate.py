"""Frozen reader and selector contrasts, including a paired half-budget audit."""
from metrics import *
from reader_controls import evaluate_reader
import half_analysis
@torch.no_grad()
def run():
    init()
    t=time.time()
    out=OUT/'ablation';out.mkdir(exist_ok=True)
    states=frozen()
    a,target=outcomes()
    folds=[];deleted=[];changes=[];pool={};maxerr=0.
    for j,pack in enumerate(states):
        n,W=ref.samples(a,j)
        scores=pack['scores']
        reader=load(blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt')
        loss=evaluate_reader(reader,target)
        h,r=E.full_replay(reader,target)
        d=h-r
        torch.testing.assert_close(h,loss['hidden'])
        torch.testing.assert_close(r,loss['full'])
        def add(k,x):pool[k]=pool.get(k,0)+(n/132)*(W@x).cpu().numpy()
        for k,v in loss.items():add(('crps',k),v)
        for k,v in pack['means'].items():
            add(('mse',k),(v-d).square())
            add(('bias',k),v-d)
        add(('mse','V_only'),(scores['V_only'][2]-d).square())
        add(('bias','V_only'),scores['V_only'][2]-d)
        changes.append((n,half_analysis.fold_stats(W,scores[MAIN],scores['no_sim'],d)))
        result,copies,err=E.calc(scores,W,h,r)
        maxerr=max(maxerr,err)
        folds.append((n,result,copies))
        deleted.append(delete_gain(scores,delete_weights(a,j,n),d))
        print('scored',j,'elapsed',round(time.time()-t,1),'peak_MiB',torch.cuda.max_memory_allocated()//2**20)
    checks,data=report(folds,deleted,out,{'selector':(MAIN,CORE)},[('no_sim','no_sim_mean')])
    checks['max_quota_error']=maxerr
    half_analysis.summarize(changes,out)
    with (out/'half_switches.csv').open() as f:
        row=next(z for z in csv.DictReader(f) if z['scope']=='switched_difference' and z['metric']=='gain_contribution')
        v=data['patient',MAIN][:,2,0]-data['patient','no_sim'][:,2,0]
        np.testing.assert_allclose(ci(v),[float(row[z]) for z in ['estimate','low','high']],atol=1e-10)
    rows=[]
    names=[k for m,k in pool if m=='crps']
    controls=['no_state_reweight','no_mean_shift','no_scale_update','no_member_reweight']
    limits,_=simultaneous(np.stack([pool['crps',k]-pool['crps','full'] for k in controls],1))
    for k in names:
        v=pool['crps',k]
        rows.append([k,*ci(v),*ci(v-pool['crps','full']),limits[controls.index(k)] if k in controls else ''])
    ref.write_csv(out/'reader.csv','variant mean_crps low high full_advantage diff_low diff_high joint_lower',rows)
    rows=[]
    for metric,k in pool:
        if metric!='mse':continue
        v=pool[metric,k]
        rows.append([k,*ci(v),*ci(pool['bias',k]),*ci(v-pool['mse',MAIN])])
    ref.write_csv(out/'calibration.csv','model mse low high bias bias_low bias_high mse_minus_main diff_low diff_high',rows)
    y=data['patient',MAIN]
    ref.write_csv(out/'all_read.csv','budget all_minus_policy low high',
        [[b,*ci(pool['crps','full']-y[:,i,1])] for i,b in enumerate(BUDGETS)])
    mark(out,['freeze.py','ablate.py','metrics.py','half_analysis.py','reader_controls.py'],checks)
if __name__=='__main__':run()

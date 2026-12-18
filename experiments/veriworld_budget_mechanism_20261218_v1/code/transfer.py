"""Cross-budget transfer using held-out ranks, including patient resampling."""
import sys,csv,os,json,time
from pathlib import Path
prev=Path('../veriworld_selection_stability_20261218_v1').resolve()
sys.path.insert(0,str(prev))
from stabilize import *
from assess import boot,ci
from joint import full_replay
from score import csvfile,grouped_reports
def init():
    a=setup();gradients()
    torch.cuda.set_per_process_memory_fraction(.035)
    return a
def get(j,a):
    f=prev/'new_PRIVATE'/f'{j}.pt'
    assert digest(f)==json.loads((prev/'locks.json').read_bytes())['folds'][j]['file_hash']
    q=read(f)
    ix=q['ix']
    assert np.array_equal(ix,np.flatnonzero(a['fold']==j))
    wt,p,n=wp(a,ix)
    return q,wt,p,n
def actual(j,a,q):
    t=read(src/f'o{j}_PRIVATE.pt')
    assert np.array_equal(t['ix'],q['ix'])
    hidden,shown=full_replay(t,a)
    return hidden-shown
def gate(m,p):
    return torch.stack([(1-m)*(1-p),(1-m)*p,m*(1-m),m.square()],-1)
def comps(r):
    return torch.stack([(r[:,0]+r[:,1]+r[:,2]+r[:,3])*.25,
        (r[:,4]+r[:,3]+r[:,5]+r[:,6])*.25,r[:,7],r[:,8]],1)
def splits(q,W):
    R=tabulate(q['pair'],W)
    E=comps(R)
    G=gate(q['m'],q['p'])[0]
    scores=G@E
    torch.testing.assert_close(scores,mix(R,q['m'],q['p']),atol=1e-12,rtol=0.)
    return E,G,scores
def transfer(j,a):
    q,wt,p,n=get(j,a)
    test=splits(q,wt[None])[2][0]
    torch.testing.assert_close(test,q['fixed']['locked_joint'],atol=2e-11,rtol=0.)
    D=actual(j,a,q)
    W=torch.cat(list(boot(wt,p,n,j)))
    _,g,s=splits(q,W)
    b=td(budgets)/100
    vals=[]; cost=[]
    for i in range(len(b)):
        h=grouped(s[:,i],W)
        acts=torch.stack([frac(h,budget/100) for budget in budgets],1)
        assert ((acts*W[:,None]).sum(2)-b).abs().max()<1e-9
        vals.append(((acts-b[None,:,None])*W[:,None])@D)
        cost.append(acts[0].clone())
    cost=torch.stack(cost)
    own=cost[torch.arange(len(b)),torch.arange(len(b))]
    traded=.5*(cost-own).abs()@wt
    z=torch.stack(vals,1)
    log("transfer",fold=j,n=n,peak=torch.cuda.max_memory_allocated()//2**20)
    return n,z.cpu().numpy(),traded.cpu().numpy()
if __name__=='__main__':
    a=init()
    sets=[transfer(j,a) for j in range(5)]
    T=sum(n/132*z for n,z,_ in sets)
    X=sum(n/132*x for n,_,x in sets)
    ref={int(t['budget']):t for t in csv.DictReader(open(prev/'budgets.csv')) if t['policy']=='joint' and t['mode']=='window'}
    rows=[];means=[]
    for i,h in enumerate(budgets):
        assert np.allclose(ci(T[:,i,i]),[float(ref[h][k]) for k in ['gain','low','high']],rtol=0.,atol=1e-10)
        for k,t in enumerate(budgets):
            v=T[:,i,k]
            rows.append([h,t,*ci(v),*ci(T[:,k,k]-v),X[i,k]])
        for grid,ix in [('main',idx),('all',list(range(14)))]:
            v=T[:,i,ix].mean(1);y=T[:,ix,ix].mean(1)
            means.append([h,grid,*ci(v),*ci(y-v)])
    csvfile('transfer','source target gain low high matched_minus_source diff_low diff_high traded',rows)
    csvfile('transfer_means','source grid gain low high matched_minus_source diff_low diff_high',means)
    log('transfer_verified',checks=14,cells=len(rows))

"""Post-hoc half-budget negative-risk probes. Do not substitute these for the frozen main."""
from metrics import *
import half_probes
@torch.no_grad()
def run():
    init()
    states=frozen()
    root=OUT/'half';root.mkdir(exist_ok=True)
    private=HERE/'risk_PRIVATE';private.mkdir(exist_ok=True)
    locks=[];t=time.time()
    for j,s in enumerate(states):
        x,z=get_data(j)
        v,p=half_probes.predict(x,z)
        for name,suffix in [(MAIN,''),('no_sim','_no_sim')]:
            v[name]=s['scores'][name][2]
            torch.testing.assert_close(v['blend'+suffix],.5*(v[name]+v['hurdle'+suffix]))
        p['base_rate']=((x['wt']@(x['delta']<0).double())/x['wt'].sum()).expand_as(v[MAIN])
        path=private/f'{j}.pt'
        torch.save(dict(values=v,probs=p),path)
        locks.append(ref.digest(path))
    ref.write_json(root/'locks.json',dict(folds=locks,source=ref.digest(HERE/'half_probes.py'),main=ref.digest(OUT/'freeze.json')))
    print('Locked half-budget probes',flush=True)
    a,target=outcomes()
    pool={};points=[]
    for j,sha in enumerate(locks):
        path=private/f'{j}.pt'
        assert ref.digest(path)==sha
        state=load(path)
        h,r=E.full_replay(load(blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt'),target)
        d=h-r
        negative=(d<0).double()
        n,W=ref.samples(a,j)
        def add(metric,name,value):
            key=(metric,name)
            pool[key]=pool.get(key,0)+(n/132)*value.cpu().numpy()
        for name,p in state['probs'].items():
            add('brier',name,W@(negative-p).square())
            add('bias',name,W@(p-negative))
        point={}
        for name,v in state['values'].items():
            act=frac(grouped(v.expand_as(W),W),.5)
            assert ((W*act).sum(1)-.5).abs().max()<1e-9
            g=(W*(act-.5))@d
            point[name]=float(g[0])
            add('rank',name,g)
            add('negative',name,2*(W*act)@negative)
            add('mse',name,W@(v-d).square())
            add('loss',name,(W*act)@(-d).relu())
        points.append(point)
    rows=[]
    for (key,name),v in pool.items():
        if key=='brier':rows.append([name,*ci(v),*ci(pool['bias',name]),*ci(v-pool['brier','base_rate'])])
    ref.write_csv(root/'risk.csv','model brier low high bias bias_low bias_high minus_constant diff_low diff_high',rows)
    names=list(points[0])
    ref.write_csv(root/'selection.csv','model gain low high selected_negative_rate selected_loss_mass value_mse',
        [[k,*ci(pool['rank',k]),pool['negative',k][0],pool['loss',k][0],pool['mse',k][0]] for k in names])
    pairs=[(MAIN,'no_sim'),('hurdle','hurdle_no_sim'),('blend','blend_no_sim'),('hurdle',MAIN),('blend',MAIN),('hurdle','no_sim'),('blend','no_sim')]
    d=np.stack([pool['rank',k]-pool['rank',h] for k,h in pairs],1)
    limit,_=simultaneous(d)
    ref.write_csv(root/'paired.csv','model control difference low high joint_lower winning_folds losing_folds',
        [[k,h,*ci(d[:,i]),limit[i],sum(r[k]-r[h]>1e-12 for r in points),sum(r[k]-r[h]<-1e-12 for r in points)] for i,(k,h) in enumerate(pairs)])
    with (OUT/'ablation/paired.csv').open() as f:
        row=next(r for r in csv.DictReader(f) if r['allocation']=='patient' and r['model']==MAIN and r['control']=='no_sim' and r['budget']=='50')
        np.testing.assert_allclose(ci(d[:,0]),[float(row[k]) for k in ['difference','low','high']],atol=1e-10)
    mark(root,['half.py','half_probes.py','metrics.py'],dict(locked=ref.digest(root/'locks.json'),replicated=True))
    print('elapsed',round(time.time()-t,1),'MiB',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':run()

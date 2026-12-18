"""Budgeted inclusion via clustered training bootstrap, with held-out calibration checks."""
from lock import *
import refine as F
import replay as R
import csv
@torch.no_grad()
def predict(train,z,j):
    for k,block in enumerate(train):block['group']=torch.full_like(block['patient'],k)
    x=merge(train);w=F.training_weights(x,j)
    keys=set(z)
    assert not keys.intersection({'A','delta','y','panel','patient','subfold','group','ell','end','lag'})
    # Score in-bag training covariates and held-out covariates with the exact same model.
    batch={k:torch.cat([x[k],z[k]]) for k in keys}
    n=len(x['wt'])
    budgets=w.new_tensor(D.B)[None,:,None]
    out={}
    worst=0.
    for suffix,s,g in [('full',True,True),('no_sim',False,True),('no_gp',True,False),('neither',False,False)]:
        m,_=F.fit(x,batch,w,'ensemble',s,g)
        train_s,test_s=m[:,:n],m[:,n:]
        mu=(w*train_s).sum(1,keepdim=True)
        sd=(w*(train_s-mu).square()).sum(1,keepdim=True).sqrt().clamp_min(1.e-8)
        u=((train_s-mu)/sd)[:,None]
        v=((test_s-mu)/sd)[:,None]
        lo=u.amin(2,keepdim=True)-12.
        hi=u.amax(2,keepdim=True)+12.
        for _ in range(44):
            cut=(lo+hi)*.5
            mass=(w[:,None]*torch.sigmoid(5*(u-cut))).sum(2,keepdim=True)
            increase=mass>budgets
            lo,hi=torch.where(increase,cut,lo),torch.where(increase,hi,cut)
        worst=max(worst,float((mass-budgets).abs().max()))
        membership=torch.sigmoid(5*(v-cut)).mean(0)
        out['admission_'+suffix]=membership
        if suffix=='full':
            out['admission_fixed']=membership.mean(0)[None].expand(4,-1)
            out['admission_mean']=test_s.mean(0)[None].expand(4,-1)
    assert worst<1.e-8
    out['inner_constant']=(x['delta']@x['wt']/x['wt'].sum()).expand(4,len(z['wt']))
    return out,worst
def calibration(locked,result):
    sys.path.insert(0,str(blind))
    from joint import full_replay
    a=cohort()
    with np.load(base/ref.INPUT,allow_pickle=False) as raw:target={'y':raw['y']}
    stats={}
    for j,info in enumerate(locked):
        n,W=ref.samples(a,j)
        path=here/'membership_PRIVATE'/f'{j}.pt'
        assert ref.digest(path)==info['seal']
        p=load(path)
        t=load(blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt')
        hidden,read=full_replay(t,target)
        d=hidden-read
        vals={'raw_V':p['direct_sim'][2],'direct_forward_gp':p['direct_forward_gp'][2],
            'inner_constant':p['inner_constant'][2],'moments_full':p['moments_full'][2],
            'moments_no_sim':p['moments_no_sim'][2],'moments_no_gp':p['moments_no_gp'][2],
            'moments_neither':p['moments_neither'][2],'bagged_moments':p['admission_mean'][2]}
        for k,v in vals.items():
            row=torch.stack([v,d,v-d,(v-d).square(),(v-d).abs()],1)
            stats[k]=stats.get(k,0)+(n/132)*(W@row).cpu().numpy()
    rows=[]
    for k,val in stats.items():
        rows.append([k,*[t for col in val.T for t in R.ci(col)],*R.ci(val[:,3]-stats['raw_V'][:,3]),
                     *R.ci(val[:,3]-stats['inner_constant'][:,3])])
        print('calibration',k,np.round(val[0],6))
    ref.write_csv(result/'calibration.csv','policy predicted pred_l pred_h observed obs_l obs_h bias bias_l bias_h mse mse_l mse_h mae mae_l mae_h mse_minus_V diff_l diff_h mse_minus_constant c_l c_h',rows)
@torch.no_grad()
def run():
    init()
    a=cohort();result=here/'membership';result.mkdir(exist_ok=True)
    p=here/'followup/locks.json'
    prev=json.loads(p.read_bytes())
    assert all(ref.digest(here/k)==v for k,v in prev['source'].items())
    dest=here/'membership_PRIVATE';dest.mkdir(exist_ok=True)
    entries=[]
    for j,info in enumerate(prev['folds']):
        q=here/'follow_PRIVATE'/f'{j}.pt'
        assert ref.digest(q)==info['seal']
        state=load(q)
        train,z,checks=blocks(a,j)
        assert checks==info['checks']
        new,worst=predict(train,z,j)
        torch.testing.assert_close(new['admission_mean'],state['ensemble_mean'],atol=1e-9,rtol=0)
        state.update(new)
        path=dest/f'{j}.pt';torch.save(state,path)
        entries.append(dict(fold=j,seal=ref.digest(path),checks=checks,quota_error=worst))
        print('sealed',j,len(state),flush=True)
    src={k:ref.digest(here/k) for k in ('membership.py','membership.md')}
    ref.write_json(result/'locks.json',dict(source=src,initial=ref.digest(p),folds=entries,policies=list(state)))
    R.run('membership','membership_PRIVATE',('admission',))
    calibration(entries,result)
    def index(path):
        return {(r['allocation'],r['policy'],r['budget']):r for r in csv.DictReader(path.open())}
    before=index(here/'followup/gains.csv');after=index(result/'gains.csv')
    for key,r in before.items():
        for c in ('gain','low','high','crps'):
            assert abs(float(r[c])-float(after[key][c]))<1e-10
    print('reproduced',len(before),'prior rows')
if __name__=='__main__':run()

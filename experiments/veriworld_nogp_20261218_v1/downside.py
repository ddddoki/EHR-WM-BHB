"""Post-hoc test of a downside floor shared across budgets.
No fit on test outcomes. All directions and absolute moments use inner training.
"""
import torch
import gates as G
B=G.B
VARIANTS=['floor','partial']
CONTROLS=['no_sim','fixed','no_mag','no_direction','stage1','direct','unprotected','linear']

@torch.no_grad()
def predict(x,z):
    assert not set('A delta patient subfold group ell end lag y panel mt mtf'.split()).intersection(z)
    w=x['wt'][None]/x['wt'].sum()
    b=w.new_tensor(B)[:,None]
    def split(kind):
        a,h=x,z
        if kind=='no_sim':
            a={k:x[k] for k in G.BASE+['delta']}
            h={k:z[k] for k in G.BASE}
        m,t=G.fit(a,h,w,kind)
        return .5*(t+m),.5*(t-m)
    hp,hl=split('no_sim')
    out={}
    c=z['conf'][None]
    for k in ('full','no_mag','no_direction','stage1','direct'):
        p,l=split(k)
        P=hp+c*(p-hp)
        L=hl+c*(l-hl)
        for name,lam in [('floor',1.),('partial',b)]:
            # Hard and budget-proportional versions of the same constraint.
            loss=L+lam*(hl-L).relu()
            val=(1.5-b)*P-(.5+b)*loss
            if k=='full':
                out[name]=val
                out[name+'_no_sim']=(1.5-b)*hp-(.5+b)*hl
                out[name+'_fixed']=G.frozen(val)
                out[name+'_mean']=val[2:3].expand_as(val)
                out[name+'_linear']=(1.5-b)*p-(.5+b)*l
                out[name+'_unprotected']=(1.5-b)*P-(.5+b)*L
                out[name+'_neither']=G.frozen(out[name+'_no_sim'])
            else:out[name+'_'+k]=val
    return out

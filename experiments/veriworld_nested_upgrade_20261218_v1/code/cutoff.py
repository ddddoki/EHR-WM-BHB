"""Second, exploratory set of selectors. Outer labels never enter tuning."""
from policy import *
import policy as p

# For each expert, return leakage-safe meta-features on the four inner blocks.
POOL=['gp','ratio','prior','regression','robust','context','temporal','bridge','direction','time','consensus','signed']

def decisions(pred,wt):
    R=ranks(torch.stack([pred[k] for k in POOL]),wt)
    b=td(H)/100
    act=torch.stack([frac(grouped(v,wt[None]),b[:,None]) for v in R])
    assert torch.allclose(act@wt,b.expand(len(POOL),-1))
    return R,act

def local(x):
    wt=x['wt']/x['wt'].sum()
    au=x['mt'].clamp_min(1.e-10)
    # Window of plausible change since last available electrolyte measurement.
    # This compares target proximity to remaining information about the last panel.
    aged=x['stale'].clamp_min(.05)
    gap=x['lag'];ell=x['ell']
    def expected(tau,noise):
        r=-torch.expm1(-aged*2/tau);q=torch.exp(-gap*2/tau)
        return r.square()*q/((noise+r)*(noise+1-q*(1-r)))
    v=x['V'].clamp_min(1.e-9);m=x['MI'].clamp_min(1.e-9)
    return dict(gp=au,loggp=au.log(),v=v,m=m,logv=v.log(),tim=-ell,lag=-gap,ps=x['pt'],
                h=-torch.log1p(ell),l=-torch.log1p(gap),ratio=x['prop'],prop=x['freshness'],
                innovation=(aged/(gap+aged)),novelty=expected(6.,.25),fast=expected(2.,.1),slow=expected(12.,.25),
                blend=expected(4.,.2).sqrt()*v.sqrt(),shrink=v/(ell+2),
                sparse=x['lnn'],age=x['age'],delay=x['delay'],known=x['available'],
                confidence=x['conf'],var=x['disp'],spread=x['spread'],r2=x['explain'],
                iqr=x['iqr'],med=x['med'],risk=x['risk'],entropy=x['entropy'],glu=x['glu'],gap=x['gap'],bc=x['bc'])
def models(train,test):
    x=combine(train)
    w=x['wt']/x['wt'].sum()
    a=local(x);te=local(test)
    d=x['delta']
    b=td(H)/100
    temporal='tim lag h l ps ratio prop innovation novelty'
    read='v m logv shrink confidence var r2 iqr med'
    aux='sparse age delay known'
    gp='gp loggp'
    history='glu gap bc risk entropy'
    def reg(keys,pen=2.,target=d,ww=w):
        cols=keys.split()
        return ridge(vec(a,cols),target,ww,vec(te,cols),pen)
    direct=temporal+' '+gp+' '+aux+' '+read
    out={}
    out['hazard']=reg(temporal+' '+gp+' '+aux)
    out['physics']=reg(temporal+' '+read+' '+aux)
    out['alignment']=reg(direct)
    out['broader']=reg(direct+' '+history)
    out['innovation']=reg('gp loggp novelty fast slow blend shrink v l h age')
    out['agreement']=reg('tim lag l ratio v m gp loggp sparse iqr risk confidence var')
    out['trajectory']=reg('gp loggp novelty tim lag h l ps ratio prop age delay known glu gap bc risk')
    out['tilt']=reg(direct,target=d-.5*x['V'])+.5*test['V']
    # Bag the ridge penalty rather than choosing its best observed outer value.
    out['smooth']=torch.stack([reg(direct,u) for u in (.5,2.,8.)]).mean(0)
    out['short']=reg(direct,8.)
    # Modeling two one-sided conditional means with different penalties.
    gain=reg(direct,2.,target=d.clamp_min(0.))
    loss=reg(direct+' '+history,4.,target=(-d).clamp_min(0.))
    out['separate']=gain-loss
    # Inner OOF decision utility, evaluated at the actual quotas.
    mats=[];utilities=[]
    for k in range(4):
        tr=combine(train[:k]+train[k+1:]);valid=train[k]
        q=base(tr,subset(valid,slice(None)))
        wt=valid['wt']/valid['wt'].sum()
        R,A=decisions(q,wt)
        mats.append(R)
        utilities.append((A-b[:,None])@(wt*valid['delta']))
    Z=torch.cat(mats,1)
    stats=torch.stack(utilities)
    wt=test['wt']/test['wt'].sum()
    bp=base(x,test)
    R,_=decisions(bp,wt)
    # One temperature across budgets. Weight by stability of realized inner utility.
    us=stats/(b*(1-b)).sqrt()
    merit=us.mean(0)-.15*us.std(0)
    temp=(w@d.abs()).clamp_min(.01)*.08
    G=(merit/temp).softmax(0)
    out['local_gate']=G.T@R
    # A softened cutoff gives more influence to experts near the margin.
    def boundary(T,width):
        r=T[:,None,:]-(1-b[:,None])
        return torch.sigmoid(r/width)
    out['soft_vote']=(G[:,:,None]*boundary(R,.08)).sum(0)
    out['firm_vote']=(G[:,:,None]*boundary(R,.035)).sum(0)
    # Keep a fixed component so exposure far from the cutoff stays monotone.
    out['hybrid']=.5*out['soft_vote']+.5*out['local_gate']
    # Smooth direct optimization of utility on the inner cohort. At each step solve
    # a differentiable soft quota with a threshold for each budget. Use implicit
    # differentiation of the quota equality and shrink toward the stable inner gate.
    def tune(R0):
        prior=G.clamp_min(1e-8)
        center=prior.log()
        logits=center.detach().clone().requires_grad_(True)
        optimizer=torch.optim.Adam([logits],lr=.075)
        for step in range(48):
            optimizer.zero_grad(set_to_none=True)
            coef=logits.softmax(0)
            index=coef.T@Z
            width=.085
            with torch.no_grad():
                lo=index.new_full((4,1),-.75);hi=index.new_full((4,1),1.75)
                for _ in range(20):
                    t=(lo+hi)*.5
                    excess=torch.sigmoid((index-t)/width)@w>b
                    lo=torch.where(excess[:,None],t,lo)
                    hi=torch.where(excess[:,None],hi,t)
                pi=torch.sigmoid((index-t)/width)
                slope=pi*(1-pi)*w
                mult=(slope/slope.sum(1,keepdim=True)).detach()
            adj=t+((index-index.detach())*mult).sum(1,keepdim=True)
            soft=torch.sigmoid((index-adj)/width)
            gain=(soft-b[:,None])@(w*d)
            prox=(coef*(coef.log()-center)).sum(0)
            penalty=R0*(w@d.abs())*prox
            objective=-(gain-penalty).sum()
            objective.backward()
            if step==0:assert logits.grad.isfinite().all() and logits.grad.is_cuda and logits.grad.abs().sum()>0
            optimizer.step()
        return logits.detach().softmax(0)
    opt=tune(.05)
    out['adaptive']=opt.T@R
    out['opt_vote']=(opt[:,:,None]*boundary(R,.08)).sum(0)
    out['fixed_gate']=opt.mean(1)@R
    # Local corrections use a common prior ordering across operating points, downweight
    # the extremes of the score distribution, and target the signed realized gain.
    center=(Z[0]+Z[3]+Z[4]+Z[9])/4
    localized=[]
    for h in b:
        kernel=.25+.75*torch.exp(-.5*((center-(1-h))/.17).square())
        ww=w*kernel;ww=ww/ww.sum()
        localized.append(reg(direct,2.,ww=ww))
    out['local_ridge']=torch.stack(localized)
    # A second, interpretable route combines expected value, the GP kernel, and age.
    # Use effective positive-gain mass to locate the transition between regimes.
    dp=d.clamp_min(0)
    rho=(w@dp).square()/(w@dp.square()).clamp_min(1e-12)
    mid=torch.exp(-.5*((b-rho)/.115).square())
    high=torch.sigmoid((b-rho)/.12)
    V=ranks(torch.stack([out['alignment'],out['broader'],out['tilt'],bp['prior'],bp['regression'],out['hazard']]),wt)
    low=(V[0]+V[2]+V[3]+V[4])/4
    broad=(V[1]+V[4]+R[1]+R[9])/4
    support=high[:,None]*broad+(1-high[:,None])*low
    out['mass']=mid[:,None]*R[0]+(1-mid[:,None])*support
    out['mass_reg']=mid[:,None]*R[0]+(1-mid[:,None])*V[0]
    out['mass_smooth']=.8*out['mass']+.2*V[0]
    out['profile']=(1-high[:,None])*low+high[:,None]*V[1]
    return out,opt,stats
stack_predictions=models


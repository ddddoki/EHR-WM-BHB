"""Learn a second conditional response while preserving the parent EHR marginals."""
import math
import torch


def coordinates(source, geom):
    from modules_new import unit
    b=source[4]
    first=unit(b)
    direction=geom[2]
    second=direction-(first*direction).sum(1,keepdim=True)*first
    second=second/second.norm(dim=1,keepdim=True).clamp_min(1e-6)
    return torch.stack((first,second),1)


def fit_expert(d):
    from modules_new import whiten
    w,x,L,m,b,s=d["source"]
    axes=coordinates(d["source"],d["geom"])
    z=whiten(L,d["panel"][:,None]-x)
    total=(s.square()+b.square().sum(1)).sqrt()
    post_mean=m+(z*b[:,None]).sum(2)
    error=(d["y"].log()[:,None]-post_mean)/total[:,None]
    log_mass=w.clamp_min(1e-30).log()-.5*z.square().sum(2)-.5*((d["y"].log()[:,None]-post_mean)/s[:,None]).square()
    mass=log_mass.softmax(1)*d["w"][:,None]
    signal=(z@axes.transpose(1,2)).clamp(-4,4)
    short=(1+d["features"]["context"][:,1])/2
    coeff=[]
    for time_weight in (.2+.8*short,.2+.8*(1-short)):
        weights=mass*time_weight[:,None]
        weights=weights/weights.sum()
        gram=torch.einsum("nk,nki,nkj->ij",weights,signal,signal)
        target=torch.einsum("nk,nki,nk->i",weights,signal,error.clamp(-3,3))
        ridge=.18*torch.eye(2,device=w.device,dtype=w.dtype)
        coeff.append(torch.linalg.solve(gram+ridge,target))
    return torch.stack(coeff)


def alternative(d,coef):
    w,x,L,m,b,s=d["source"]
    total=(s.square()+b.square().sum(1)).sqrt()
    axes=coordinates(d["source"],d["geom"])
    short=(1+d["features"]["context"][:,1:2])/2
    delta=(short*coef[0]+(1-short)*coef[1]).clamp(-.65,.65)
    corr=b/total[:,None]+(delta[:,:,None]*axes).sum(1)
    corr=corr/(corr.norm(dim=1,keepdim=True)/.95).clamp_min(1)
    beta=corr*total[:,None]
    noise=total*(1-corr.square().sum(1)).clamp_min(1e-9).sqrt()
    return w,x,L,m,beta,noise


def joint_mix(parent,alt,a):
    w,x,L,m,b,s=parent
    w=w/w.sum(1,keepdim=True)
    return (torch.cat(((1-a[:,None])*w,a[:,None]*w),1),x.repeat(1,2,1),L,m.repeat(1,2),
            torch.cat((b[:,None].expand_as(x),alt[4][:,None].expand_as(x)),1),
            torch.cat((s[:,None].expand_as(w),alt[5][:,None].expand_as(w)),1))


def transfer_panel(j,d,calibration):
    # Reuse the exact frozen transformation in the previous M5. Its beta transport
    # is linear and therefore applies to every expert sharing its signal plane.
    from modules_new import six_joint,whiten
    source=d["source"]
    zero=calibration.new_zeros
    adapted=six_joint(source,d["features"],d["geom"],zero(2),zero(3),calibration,5)
    center,offsets,_,null=d["geom"]
    eye=torch.eye(3,device=null.device,dtype=null.dtype)
    sparse=d["features"]["context"][:,2]
    scale=(.65*(calibration[4]+calibration[5]*sparse).tanh()).exp()
    shear=(null@(.55*calibration[6:].tanh().view(3,3)))@(eye-null)
    basis=source[2]@(eye+(scale-1)[:,None,None]*null+shear)
    w,x,L,m,b,s=j
    repeats=w.shape[1]//source[0].shape[1]
    b=whiten(adapted[2],b@basis.transpose(1,2))
    return w,adapted[1].repeat(1,repeats,1),adapted[2],m,b,s


def mix_posts(left,right,a):
    w,m,s=left;v,n,t=right
    return torch.cat(((1-a[:,None])*w,a[:,None]*v),1),torch.cat((m,n),1),torch.cat((s,t),1)


def fraction(knots,blind_risk):
    u=4*blind_risk*(1-blind_risk)
    return knots[0]*(1-u)+knots[1]*u


def fit_gate(left,right,y,w,blind_risk,p):
    from regimes import risk
    w=w/w.sum()
    def score(law):
        return p.crps(law,y)/3.104+.85*(risk(law)-(y>=3).double()).square()
    c0=score(left);c1=score(right)
    half=score(mix_posts(left,right,torch.full_like(y,.5)))
    curvature=(2*(c0+c1)-4*half).clamp_min(0)
    u=4*blind_risk*(1-blind_risk)
    X=torch.stack((1-u,u),1)
    # The score is exactly quadratic in the probability of the alternative expert.
    gram=X.T@((w*curvature)[:,None]*X)+.002*torch.eye(2,device=y.device,dtype=y.dtype)
    linear=X.T@(w*(c1-c0-curvature))-.004*.35
    roots=[torch.linalg.solve(gram,-.5*linear)]
    for axis in (0,1):
        for edge in (0.,.65):
            v=y.new_zeros(2);v[axis]=edge
            j=1-axis
            v[j]=(-.5*linear[j]-gram[j,axis]*edge)/gram[j,j]
            roots.append(v)
    candidates=torch.stack(roots).clamp(0,.65)
    costs=(candidates*(candidates@gram)).sum(1)+candidates@linear
    best=candidates[costs.argmin()]
    a=fraction(best,blind_risk)
    predicted=c0+a*(c1-c0)-a*(1-a)*curvature
    torch.testing.assert_close(predicted,score(mix_posts(left,right,a)),rtol=1e-8,atol=1e-9)
    return best

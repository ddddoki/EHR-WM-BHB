"""Patient-excluded future-chemistry regression and joint covariance transport."""
import torch
from data import p
from laws import qgrid,cdf
from unified_fit import take

def feature(d,t):
    levels,rel=p.last_labs(d); h=p.history(d)
    x=torch.cat((h[:,:4],h[:,5:],levels*rel,rel,t[:,None],(t*t)[:,None]),1)
    gen=torch.Generator(device=x.device).manual_seed(9173)
    omega=torch.randn(x.shape[1],48,dtype=x.dtype,device=x.device,generator=gen)
    angle=torch.rand(48,dtype=x.dtype,device=x.device,generator=gen)*6.283
    return torch.cat((x,torch.cos(x@omega*.65+angle)),1)

def ridge(x,y,w,pen):
    w=w/w.sum();eye=torch.eye(x.shape[1],device=x.device,dtype=x.dtype)*pen;eye[0,0]=1e-8
    return torch.linalg.solve(x.T@(w[:,None]*x)+eye,x.T@(w*y))

def train_panel(pp,mask):
    w=pp["w"].double()
    states=[];err=[];scale=[]
    for j in range(4):
        x=feature(pp,pp["ftime"][:,j].double())
        ok=mask&pp["fmask"][:,j].bool();y=pp["fval"][:,j].double()
        mu=ridge(x[ok],y[ok].clamp(-6,6),w[ok],.0025)
        r=y-x@mu
        var=ridge(x[ok],r[ok].square().clamp(0,16),w[ok],.012)
        states.append((mu,var));err.append(r);scale.append((x@var).clamp(.08,9).sqrt())
    sync=mask&pp["fmask"][:,1:].bool().all(1)&(pp["ftime"][:,1:].amax(1)-pp["ftime"][:,1:].amin(1)<1e-6)
    e=(torch.stack(err[1:],1)/torch.stack(scale[1:],1))[sync].clamp(-4,4)
    sw=w[sync]/w[sync].sum();e=e-sw@e
    cov=e.T@(sw[:,None]*e);sd=cov.diag().sqrt();corr=cov/sd[:,None]/sd[None,:]
    corr=.94*corr+.06*torch.eye(3,device=e.device,dtype=e.dtype)
    return states,torch.linalg.cholesky(corr),int(sync.sum())

def predict_panel(state,d,t):
    co,chol,_=state;x=feature(d,t)
    m=torch.stack([x@a for a,_ in co],1);s=torch.stack([(x@a).clamp(.08,9).sqrt() for _,a in co],1)
    return dict(mu=m,s=s,L=s[:,1:,None]*chol)

def prior_features(a,chem):
    h=p.history(a);m=chem["mu"].clamp(-4,4);s=chem["s"];w,mu,_=a["law"]
    return torch.cat((h[:,:5],m,s.mean(1,keepdim=True)-1,
                      (m[:,1]-m[:,2]-m[:,3])[:,None].tanh(),
                      ((w*mu).sum(1))[:,None].tanh()),1)

def prior_law(law,x,theta,frac):
    w,m,s=law; shift,spread,mix=(x@theta).T
    # Change allocation across the two inherited prior families as well as location/scale.
    groups=w.new_ones(w.shape[1]);groups[8:]=-1
    wnew=(w.clamp_min(1e-30).log()+frac*.75*mix.tanh()[:,None]*groups).softmax(1)
    c=(w*m).sum(1,keepdim=True);r=(frac*.32*spread.tanh()).exp()[:,None]
    return wnew,c+(m-c)*r+frac*.65*shift.tanh()[:,None],s*r

def crps(law,y,order):
    x,w=qgrid(y,order)
    return ((cdf(law,x.log())-(x>=y[:,None]).double()).square()*w).sum(1)

def optimize(init,objective,steps):
    th=init.detach().clone().requires_grad_();opt=torch.optim.Adam([th],lr=.035)
    for i in range(steps):
        loss=objective(th);opt.zero_grad();loss.backward()
        if i==0:assert th.grad.abs().max()>1e-11
        assert torch.isfinite(loss) and torch.isfinite(th.grad).all()
        opt.step()
    return th.detach()

def fit_prior(law,x,y,w,steps):
    zeros=x.new_zeros(x.shape[1],3)
    return optimize(zeros,lambda t:w@crps(prior_law(law,x,t,1.),y,50)/w.sum()+.035*t.square().sum(),steps)

def transport(d,chem,frac):
    g=d["g"];off=(g["off"]@g["V"])@g["L"].transpose(-1,-2)
    cov=g["L"]@g["L"].transpose(-1,-2)+off.transpose(-1,-2)@(g["w"][:,:,None]*off)
    L=torch.linalg.cholesky(cov);dest=(1-frac)*L+frac*chem["L"]
    mean=g["center"]+frac*(chem["mu"][:,1:]-g["center"])
    return mean,L,dest

def transform(r,center,mean,L,dest,reverse):
    if reverse:center,mean,L,dest=mean,center,dest,L
    z=torch.linalg.solve_triangular(L,(r-center[:,None]).transpose(1,2),upper=False)
    return mean[:,None]+(dest@z).transpose(1,2)

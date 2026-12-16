from frozen import *
L=root/"bhb_locked_reader_20261205"
sys.path.insert(1,str(L))
from data import train_data,p,SEED
from nets import PriorHead,Head
from unified_fit import prepare_b
from residuals import history
def read(path):return torch.load(path,map_location="cuda",weights_only=True)
def main():
    assert SEED==int(sys.argv[1])
    info('training_started',seed=SEED,pid=os.getpid())
    torch.manual_seed(SEED)
    ck=read(U/f"{SEED}-frozen.pt");assert ck['lam']==0.
    pp,a,b=train_data()
    hp=PriorHead().cuda().eval();hp.load_state_dict(ck["prior"]);hp.requires_grad_(False)
    enc=Head(3).cuda().eval().requires_grad_(False)
    d=prepare_b(a,b,hp,0.)
    w=b["weight"].double();folds=b["g"];person=b["person"]
    assert len(w)==147 and len(person.unique())==102
    base_ck=read(p.HERE/f"{SEED}-freeze.pt")
    base=p.policy(base_ck["policy_reference"],w,base_ck["policy_reference"]).double()
    x=w.new_empty(len(w),5)
    for f in range(10):
        ix=folds==f
        assert set(person[ix].tolist()).isdisjoint(person[~ix].tolist())
        enc.load_state_dict(read(U/f"{SEED}-policybase-{f}_PRIVATE.pt"))
        x[ix]=history(take(d,ix),enc)
    raw=dict(alaw=d["law"],idx=torch.arange(len(w),device="cuda"),geom=d["g"],panel=d["panel"],q=d["q"],
        hx=x,base=base,fold=folds,weight=w,y=b['y'].double(),person=person)
    path=Path(f"{SEED}-train_PRIVATE.pt")
    torch.save(raw,path.with_suffix('.part'));path.with_suffix('.part').replace(path)
    info('train_ready',seed=SEED,peak=int(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()

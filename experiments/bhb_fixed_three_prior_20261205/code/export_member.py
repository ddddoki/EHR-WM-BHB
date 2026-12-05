"""Reconstruct frozen components for one seed. No evaluation labels are read for fitting."""
import hashlib,json,os,sys
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
UNIFIED=HERE.parent/"bhb_unified_heads_20261205"
LOCK=HERE.parent/"bhb_locked_reader_20261205"
REV=HERE.parent/"bhb_cohort_revision_20261205"
sys.path[:0]=[str(UNIFIED),str(LOCK)]
from data import SEED,eval_data
from nets import Head,PriorHead
from unified_fit import prepare_b
from residuals import history
sys.path.insert(0,str(REV))
from chemistry import predict_panel
os.umask(0o077)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
@torch.no_grad()
def main():
    manifest=json.loads((HERE/"protocol.json").read_text())
    paths=[UNIFIED/f"{SEED}-frozen.pt",LOCK/f"{SEED}-residual.pt",REV/f"{SEED}-revision.pt"]
    verify=manifest["weights"][str(SEED)]
    assert [digest(f) for f in paths]==verify
    ck,rs,rv=[torch.load(f,weights_only=True,map_location="cuda") for f in paths]
    assert ck["lam"]==0 and rs["gates"][4]==1 and rs["parent_sha256"]==verify[0] and list(rv["parents"])==verify[:2]
    hp=PriorHead().cuda().eval();hp.load_state_dict(ck["prior"])
    enc=Head(3).cuda().eval();enc.load_state_dict(ck["heads"][3])
    for sp in ("dev","outer"):
        ae,be=eval_data(sp);d=prepare_b(ae,be,hp,0.)
        raw=dict(alaw=ae["law"],idx=be["aidx"],geom=d["g"],dt=d["dt"],panel=d["panel"],q=d["q"],
                 hx=history(d,enc),base=be["old_policy"],chem=predict_panel(rv["panel"],be,be["q"][:,1].double()),
                 proof=verify,selector=rs["states"][3],selector_gate=rs["gates"][3],risk0=rs["states"][4],
                 risk=rv["theta"][4],risk_gate=rv["gates"][4],joint_gate=rv["gates"][5])
        path=HERE/f"{SEED}-{sp}-member_PRIVATE.pt"
        torch.save(raw,path.with_suffix(".part"));path.with_suffix(".part").replace(path)
    print("frozen member verified",SEED,flush=True)
if __name__=="__main__":main()

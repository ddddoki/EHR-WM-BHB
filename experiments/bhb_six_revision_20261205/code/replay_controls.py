"""Replay the frozen baselines and cache patient-bootstrap samples on the private workspace."""
import pickle
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"bhb_evaluation_endpoints_20261205"))
import score_endpoints as ep
from score_endpoints import b

TMP=Path("tmp")/HERE.name


def main():
    ep.torch.set_num_threads(1)
    train,dev,*_=b.read(b.PRIV/"cases_PRIVATE.pgz")
    train=[r for r in train if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"]
    extra=b.read(b.TMP/"outer-extra_PRIVATE.gz")
    for sp in ("dev","outer"):
        old={}
        def collect(split,metric,values,seeds):
            old[metric]=values
        with patch.object(b,"summarize",collect):
            for task in "AB":
                b.run(sp,task,extra)
        supplementary=ep.assemble(sp,train,dev)
        with (TMP/f"{sp}-controls_PRIVATE.pkl").open("wb") as f:
            pickle.dump((old,supplementary),f)
        print("Frozen baseline replay complete",sp,flush=True)


if __name__=="__main__":
    main()

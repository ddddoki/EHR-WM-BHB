"""Reconstruct B-arm inputs using training normalization and verify against archived development tensors."""
import gzip
import hashlib
import json
import pickle
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OPS = HERE.parent
TMP = Path("tmp") / HERE.name
FOLD = Path("tmp/bhb_replay_20261202/verified_fold")
LARGE = Path("tmp/bhb_large_pretrain_20261204")
sys.path[:0] = [str(OPS / s) for s in ("bhb_brier_pool_20261204", "bhb_panel_replay_20261202")]
from replay import ANALYTES, build_cases, read_inputs
from infer_read import PostReportForecaster


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_rows(windows, records, mu, sd):
    result = []
    for w in windows:
        hist = [records[k] for k in w["history_record_ids"]]
        if any(r["analyte"] == "bhb" for r in hist):
            continue
        cases, _ = build_cases([w], records)
        if not cases:
            continue
        case, = cases
        assert not case["paired"]
        cut = datetime.fromisoformat(w["cutoff"])
        seq = defaultdict(lambda: [[] for _ in ANALYTES])
        events = []
        for r in hist:
            j = ANALYTES.index(r["analyte"])
            v = r["value"]
            if r["censoring"] or (j < 2 and v <= 0):
                continue
            s, t = (datetime.fromisoformat(r[k]) for k in ("sample_time", "available_time"))
            hour = (t-cut).total_seconds()/3600
            assert s <= t <= cut and -72 <= hour <= 0
            v = np.log(v) if j < 2 else v
            seq[hour][j].append(v)
            events.append(((hour,j+1,(v-mu[j])/sd[j],(t-s).total_seconds()/3600),
                           r["specimen_id"] or r["sample_time"],s))
        seq = [(t,tuple(float(np.mean(x)) if x else None for x in v)) for t,v in sorted(seq.items())]
        ps, delay, horizon = case["visible"][-3:]
        received = round(ps+delay,9)
        assert 0 < ps <= received+1e-8 and received < horizon <= 12
        panel = tuple(case["y"][:3])
        key = dict(pid=w["patient_id"],win=w["cutoff"],target=case["target"],mode="natural")
        row = dict(task="B",c=received,t=horizon,ps=ps,px=panel,**key)
        blind = dict(row,arm="blind",seq=tuple(seq))
        read = dict(row,arm="read",seq=tuple(seq+[(received,(None,None,*panel))]))
        result.append((key, records[case["target"]]["value"], blind, read, sorted(events,key=lambda z:z[0])))
    assert result and len(result) == len({(k["pid"],k["win"]) for k,*_ in result})
    n = len(result)
    length = max(1,max(len(r[-1]) for r in result))
    x = np.zeros((n,length,4),np.float32)
    group = np.zeros((n,length),np.int16)
    draw = np.zeros_like(group)
    for i,(*_,events) in enumerate(result):
        groups,draws = {},{}
        for j,((h,ch,v,lag),g,s) in enumerate(events):
            x[i,j] = h/72,ch,v,np.log1p(lag)/4
            group[i,j] = groups.setdefault(g,len(groups)+1)
            draw[i,j] = draws.setdefault(s,len(draws)+1)
    keys,labels,blind,read,_ = zip(*result)
    panel = ((np.asarray([r["px"] for r in blind],np.float32)-mu[2:])/sd[2:]).astype("f")
    q = np.array([[r["t"]/12,r["ps"]/12,r["c"]/12] for r in blind],np.float32)
    return keys,labels,blind,read,dict(x=x,group=group,draw=draw,q=q,panel=panel)


def extract_outer(folder):
    cert = json.loads((folder/"verified.json").read_bytes())
    assert cert["role"] == "outer_evaluation" and cert["patient_assignment_sha256"] == "1f009b61c3e597ef759a2fcaca6821ec8398263bd68037ffb49a8d1e707616bd"
    for file,h in cert["files"].items():
        assert sha(folder/file) == h
    def read(name):
        with (folder/(name+"_PRIVATE.jsonl")).open() as f:
            return list(map(json.loads,f))
    return read("windows"),{r["record_id"]:r for r in read("records")}


def main():
    private = Path("tmp/bhb_five")
    ck = private/"NCDSSM-NL-B.pt"
    assert sha(ck) == "20d722709ab7172c5b8317dc81116cedecd5b562f22fa23894615eb49f72b76e"
    pred = PostReportForecaster(ck,0.5)
    mu,sd = pred.reference.mean,pred.reference.sd
    norm = json.loads((LARGE/"cohort.json").read_bytes())
    np.testing.assert_array_equal(mu,norm["norm_mu"])
    np.testing.assert_array_equal(sd,norm["norm_sd"])
    win,rec = read_inputs(FOLD,"inner_validation")
    dev_keys,dev_y,dev_blind,dev_read,tensors = make_rows(win,rec,mu,sd)
    with gzip.open(LARGE/"inner_validation-B-keys_PRIVATE.gz","rb") as f:
        old_keys = pickle.load(f)
    ix = [i for i,k in enumerate(old_keys) if k["mode"] == "natural"]
    assert list(dev_keys) == [old_keys[i] for i in ix]
    with np.load(LARGE/"inner_validation-B.npz") as a, np.load("tmp/bhb_sparse_routing5_20261204/inner_validation-B-meta_PRIVATE.npz") as b:
        for k in tensors:
            y = (a if k in a else b)[k][ix]
            if k in ("x","group","draw"):
                width = tensors[k].shape[1]
                assert not np.any(y[:,width:])
                y = y[:,:width]
            np.testing.assert_array_equal(tensors[k],y)
        np.testing.assert_array_equal(np.asarray(dev_y,np.float32),a["y"][ix])
    with gzip.open(private/"cases_PRIVATE.pgz","rb") as f:
        _,archived,_,_ = pickle.load(f)
    for arm,rebuilt in (("blind",dev_blind),("read",dev_read)):
        base = [r for r in archived if r["task"]=="B" and r["mode"]=="natural" and r["arm"]==arm]
        assert len(base)==len(rebuilt) and all(all(a[k]==v for k,v in b.items()) for a,b in zip(base,rebuilt))
    win,rec = extract_outer(TMP/"outer_evaluation")
    pids = {w["patient_id"] for w in win}
    with gzip.open(LARGE/"train-P-keys_PRIVATE.gz","rb") as f:
        pretrain = {r["pid"] for r in pickle.load(f)}
    assert len(pretrain)==590 and len(pids)==184 and pretrain.isdisjoint(pids)
    keys,labels,blind,read,tensors = make_rows(win,rec,mu,sd)
    # Only label-free tensors and blind reference parameters go to the backbone.
    ref_blind,ref_read = pred.reference(blind),pred.reference_moments(read)
    assert all(np.isfinite(r).all() and (r[:,1]>0).all() for r in (ref_read,ref_blind))
    np.savez_compressed(TMP/"batch_PRIVATE.npz",**tensors,ref_blind=ref_blind)
    np.save(TMP/"ncd_read_PRIVATE.npy",ref_read)
    with gzip.open(TMP/"endpoints_PRIVATE.gz","wb") as f:
        pickle.dump((keys,labels),f)
    info = dict(dev_natural_rows_verified=len(dev_keys),pretraining_patients=len(pretrain),outer_fold_patients=len(pids),
                pretraining_overlap=0,dev_tensor_and_ncd_row_check="exact",ncd_checkpoint_sha256=sha(ck),
                protocol_sha256=sha(HERE/"protocol.json"),batch_sha256=sha(TMP/"batch_PRIVATE.npz"))
    (TMP/"input_audit.json").write_text(json.dumps(info,indent=2))
    print("Verified development inputs and prepared outer forecasts.",len(keys),flush=True)

if __name__=="__main__":
    main()

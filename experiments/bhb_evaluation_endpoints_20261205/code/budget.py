"""Patient-weighted reading budgets on a single frozen report forecaster."""
from collections import defaultdict
from score_endpoints import b, np, torch, Path, ORIG, ROOT, write, summary


def main():
    torch.set_num_threads(1)
    orig=b.old.readcsv(ROOT/ORIG/"selectors.csv")
    half={(r["split"],r["selector"]):float(r["score"]) for r in orig if r["backend"]=="long" and r["metric"]=="B3_50"}
    extra=b.read(b.TMP/"outer-extra_PRIVATE.gz")
    _,dev,*_=b.read(b.PRIV/"cases_PRIVATE.pgz")
    gp=b.old.gp_joint(torch.load(b.PRIV/"MTGP-B.pt",weights_only=True,map_location="cpu"))
    table=[]
    areas=[]
    for sp in ("dev","outer"):
        allrows=[r for r in dev if r["task"]=="B" and r["arm"]=="blind"] if sp=="dev" else b.outer_rows()["B"]
        if sp=="dev":
            assert list(map(b.old.casekey,allrows))==list(map(b.old.casekey,b.sc.cat("inner_validation","B")[0]))
        mask=np.array([r["mode"]=="natural" for r in allrows])
        rows=[r for r,ok in zip(allrows,mask) if ok]
        keys=list(map(b.old.casekey,rows));W=b.weight_matrix(rows);y=np.array([r["y"] for r in rows])
        pool=defaultdict(list);gpr=np.array([b.report_value(r,gp) for r in rows])
        for seed in b.SEEDS:
            a=b.old.npz(Path("tmp")/ORIG/f"{seed}-long-{sp}_PRIVATE.npz");a={k:v[mask] for k,v in a.items() if k!="train_policy"}
            before=b.old.dist(a,"blind",y)["crps"];gain=before-b.old.dist(a,"read",y)["crps"]
            old=b.old.npz(b.TMP/f"{seed}-{sp}-B_PRIVATE.npz")["policy"][mask]
            if sp=="dev":
                with np.load(b.PROD/f"{seed}-EDDI_PRIVATE.npz") as z:
                    lookup=dict(zip(map(tuple,z["val_keys"]),z["val"]));eddi=np.array([lookup[k] for k in keys])
                c=b.read(b.PROD/f"{seed}-B-val-score_PRIVATE.gz");circuits=np.array([c[k]["value"] for k in keys])
            else:eddi=extra["EDDI",seed];circuits=extra["CircuITS","B",seed]["value"]
            rules={"long":a["policy"],"old selector":old,"EDDI":eddi,"CircuITS":circuits,"MTGP":gpr,"random":np.zeros(len(y))}
            for name,pred in rules.items():
                _,ix=np.unique(-pred,return_inverse=True)
                mass=W@np.eye(ix.max()+1)[ix];prior=mass.cumsum(1)-mass
                for frac in (0,.25,.5,.75,1):
                    used=W*np.clip((frac-prior)/np.maximum(mass,1e-15),0,1)[:,ix]
                    np.testing.assert_allclose(used.sum(1),frac,atol=1e-12)
                    improvement=used@gain
                    pool[name,frac,"policy_CRPS"].append(W@before-improvement)
                    pool[name,frac,"gain_vs_random"].append(improvement-frac*(W@gain))
        for (name,frac,metric),seeds in pool.items():
            v=np.mean(seeds,axis=0)
            if frac==.5 and metric=="gain_vs_random" and (sp,name) in half:
                np.testing.assert_allclose(v[0],half[sp,name],atol=1e-8)
            table.append(dict(split=sp,model=name,budget=frac,metric=metric,**summary(v)))
        area_by_rule={}
        for name in rules:
            points=np.stack([np.mean(pool[name,q,"policy_CRPS"],axis=0) for q in (0,.25,.5,.75,1)])
            area=.25*(points[0]/2+points[1:-1].sum(0)+points[-1]/2)
            areas.append(dict(split=sp,model=name,metric="budget_curve_area_CRPS",**summary(area)))
            area_by_rule[name]=area
        for name in rules:
            if name!="long":
                areas.append(dict(split=sp,model=name,metric="long_improvement_in_area",**summary(area_by_rule[name]-area_by_rule["long"])))
    write("budgets.csv",table)
    write("budget_area.csv",areas)
if __name__=="__main__":main()

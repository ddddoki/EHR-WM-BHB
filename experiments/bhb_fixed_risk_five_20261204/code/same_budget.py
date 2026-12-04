"""Supplementary B3 comparison at exactly 50% patient-weighted readout in each bootstrap sample."""
from score_five_tasks import *

def main():
    extra=read(TMP/"outer-extra_PRIVATE.gz")
    for split in ("dev","outer"):
        if split=="dev":keys,d=sc.cat("inner_validation","B")
        else:keys=outer_rows()["B"]
        y=np.array([r["y"] for r in keys]);keep=np.array([r["mode"]=="natural" for r in keys])
        rows=[r for r,use in zip(keys,keep) if use];w=weight_matrix(rows)
        pred=[];gains=[]
        for seed in SEEDS:
            z=old.npz(TMP/f"{seed}-{split}-B_PRIVATE.npz")
            pred.append(z["policy"][keep])
            gains.append((old.dist(z,"blind",y)["crps"]-old.dist(z,"read",y)["crps"])[keep])
        policy(split,rows,pred,gains,w,extra,True)
    save("同预算选报告评分",SUMMARY);save("同预算选报告配对差",PAIRS)
if __name__=="__main__":main()

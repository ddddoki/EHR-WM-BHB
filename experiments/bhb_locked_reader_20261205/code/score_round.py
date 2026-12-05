"""Produce five aligned rows per cohort and paired patient-bootstrap intervals."""
import csv
import json
import os
from pathlib import Path
import pickle
import sys
import numpy as np
SRC=Path(__file__).resolve().parent
OLD=SRC.parent/"bhb_unified_heads_20261205"
sys.path.insert(0,str(OLD))
from score_sources import b,pe,ep,old
from score_policy import policy_scores
ROOT=SRC.parents[4];os.chdir(ROOT)
TMP=ROOT/"tmp"/SRC.name
OLDTMP=ROOT/"tmp"/OLD.name
OUT=ROOT/"现在的研究工作"/"实验结果"/SRC.name
REF=OUT.parent/OLD.name
BENCH=(("B1","B1","M1","bridge"),("B2","B2","M1+M2","M2"),("B3","B3_50","M1+M3","bridge_M3"),("B4","B4","M1+M4","M4"),("B5","B5","M1+M5","M5"))
def readcsv(f):
    with f.open(encoding="utf-8-sig") as fp:return list(csv.DictReader(fp))
def dump(f,rows):
    with (OUT/f).open("w",newline="",encoding="utf-8-sig") as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    points={(r["split"],r["model"],r["metric"]):float(r["value"]) for r in readcsv(REF/"scores.csv")}
    priorbud={(r["split"],r["selector"]):float(r["value"]) for r in readcsv(REF/"budgets.csv") if r["budget"]=="B3_50" and r["backend"]=="bridge_M3"}
    train,val,*_=b.read(b.PRIV/"cases_PRIVATE.pgz")
    train=[r for r in train if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"]
    weights=b.sc.patient_weights(train);weights=weights/weights.sum()
    extra=b.read(b.TMP/"outer-extra_PRIVATE.gz")
    ref_audit=[json.loads((TMP/f"{s}-done.json").read_bytes()) for s in b.SEEDS]
    table=[];pairs=[];seeds=[];after=[];labels={"dev":"开发组","outer":"已用外层"}
    for split in labels:
        ac,_,am,_,aw=pe.case_data(split,"A")
        cases,_,m,_,w=pe.case_data(split,"B")
        with (old.TMP/f"{split}-controls_PRIVATE.pkl").open("rb") as fp:archive,sup=pickle.load(fp)
        def source(seed):
            with np.load(OLDTMP/f"{seed}-{split}-bridge_PRIVATE.npz") as f:return dict(f)
        clinical_rows=[r for r in val if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"] if split=="dev" else cases
        assert list(map(b.old.casekey,clinical_rows))==list(map(b.old.casekey,cases))
        rules=policy_scores(split,cases,w,extra,clinical_rows,train,None,m,source)
        def scores(z,bridge,raw):
            prefix="raw_" if raw else ""
            gain=bridge["blind"][m]-bridge["read"][m]
            band=pe.policy(z[prefix+"policy"][m],bridge["train_policy"],weights,w,gain)
            rd=w@z[prefix+"read"][m]
            return dict(B1=aw@z["A"][am],B2=w@z["blind"][m]-rd,B3_50=band["B3_50"],B4=w@z[prefix+"brier"][m],B5=w@z[prefix+"energy"][m],read_crps=rd)
        vec={k:[] for k in ("new","raw","bridge")}
        for seed in b.SEEDS:
            bridge=source(seed)
            with np.load(TMP/f"{seed}-{split}_PRIVATE.npz") as z:
                for name,cur in (("new",scores(z,bridge,False)),("raw",scores(z,bridge,True)),("bridge",scores(bridge,bridge,False))):
                    vec[name].append(cur)
                    for key,val_ in cur.items():seeds.append(dict(split=split,seed=seed,model=name,metric=key,score=val_[0]))
        curves={mname:{k:np.mean([z[k] for z in lst],axis=0) for k in lst[0]} for mname,lst in vec.items()}
        def refcur(md,k):
            if k=="B3_50":return rules[md][0][k] if md in rules else None
            if md in archive.get(k,{}):return archive[k][md]
            ck={"read_crps":"crps","B4":"brier"}.get(k,k)
            return sup.get(md,{}).get(ck)
        def paired(k,name,other):
            v=(curves["new"][k]-other)*(1 if k in ("B2","B3_50") else -1)
            pairs.append(dict(split=split,metric=k,control=name,**ep.summary(v)))
        for bench,k,stage,previous in BENCH:
            base=curves["bridge"][k]
            np.testing.assert_allclose(base[0],points[split,"bridge",k],atol=1e-8)
            paired(k,"M1",base)
            row=dict(split=split,bench=bench,model=stage,M1=base[0],previous_addon=points[split,previous,k],
                     new=curves["new"][k][0],full_strength=curves["raw"][k][0],
                     original=(base[0] if bench=="B3" else points[split,"parent",k]))
            for md in old.EXTERNAL:
                rv=refcur(md,k);row[md]="" if rv is None else rv[0]
                if rv is not None:
                    gold=priorbud[split,md] if k=="B3_50" else points[split,md,k]
                    np.testing.assert_allclose(rv[0],gold,atol=2e-7);paired(k,md,rv)
            table.append(row)
        for name in ("bridge","new","raw"):
            after.append(dict(split=split,model=name,**ep.summary(curves[name]["read_crps"])))
        for md in ("MTGP","NCDSSM-NL","GRU-D"):
            rv=refcur(md,"read_crps");paired("read_crps",md,rv)
            after.append(dict(split=split,model=md,**ep.summary(rv)))
    dump("five_benches.csv",table);dump("paired.csv",pairs);dump("seeds.csv",seeds);dump("post_read_crps.csv",after)
    (OUT/"verification.json").write_text(json.dumps(dict(seeds=ref_audit,patient_bootstraps=4000,fractions=[0,.25,.5,1]),indent=2),encoding="utf8")
    diag=json.loads((OUT/"previous_diagnostics.json").read_bytes())
    txt=["# 固定 M1 和默认读报器后的模块复评","归档模型逐例核验读前分布、默认读后 CRPS、Brier 和联合能量分数。B1 用 M1。B2 至 B5 各只加对应的一个模块。B3 使用同一默认读报器和患者等权精确 50% 预算，原模型的选择器也是 M1 的默认选择器。分数是三种子均值。两组此前均已用于研究决策。",
         "训练包含 102 名自然缺测患者、147 个报告窗口、104 个不同血酮终点。继承 590 名训练患者、6090 个历史窗口学得的预训练表征。复用原 M1、默认联合模型和冻结预训练编码器的化验预测特征。新增可拟合系数分别为 8、6、9、12 个。以十折患者折外损失选择修正强度，配对一个标准误内取较小值。既有底层预测含历史三折折外估计。",
         "M2 在保留各分量盲读边际方差的条件下修正报告响应，M4 对临近阈值的分量修正响应。两者的候选与默认分布使用线性池化。M3 用平滑的半预算选择目标训练，在折外精确半预算上定强度。M5 对报告的非信息方向做有界条件平移和缩放，共用随机数并直接最小化能量分数。",
         "上轮开发组和外层的 M2 读后 CRPS 分别增加 %.5f 和 %.5f。外层原 M3 更换的报告占患者等权样本权重 %.1f%%，换入收益 %.5f，换出收益 %.5f。上轮外层非高值组 Brier 从 %.5f 升至 %.5f，M5 能量分数增加 %.5f。"%(diag["dev"]["m2_read_loss_increase"],diag["outer"]["m2_read_loss_increase"],100*diag["outer"]["m3_budget_swapped"],diag["outer"]["m3_gained_from_entrants"],diag["outer"]["m3_removed_gain"],diag["outer"]["low_default_Brier"],diag["outer"]["low_old_M4_Brier"],diag["outer"]["m5_energy_increase"])]
    for sp,label in labels.items():
        txt.extend(["## "+label+("（报告组 25 人，28 个终点）" if sp=="dev" else "（报告组 30 人，31 个终点）"),
            "| 评测 | 组合 | M1 单用 | 上轮组合 | 本轮组合 | 原模型 | 对应外部基线 |","|---|---|---:|---:|---:|---:|---|"])
        for r in table:
            if r["split"]!=sp:continue
            ext="、".join(f"{md} {r[md]:.5f}" for md in old.EXTERNAL if r[md]!="")
            txt.append("| %s %s | %s | %.5f | %.5f | %.5f | %.5f | %s |"%(r["bench"],"↑" if r["bench"] in ("B2","B3") else "↓",r["model"],r["M1"],r["previous_addon"],r["new"],r["original"],ext))
        rd={r["model"]:r["value"] for r in after if r["split"]==sp}
        txt.append("读后 CRPS 为 M1 默认 %.5f，M1+M2 %.5f，MTGP %.5f，NCDSSM-NL %.5f。"%(rd["bridge"],rd["new"],rd["MTGP"],rd["NCDSSM-NL"]))
    txt.extend(["## 折外选择的修正强度","| 种子 | M2 | M3 | M4 | M5 |","|---|---:|---:|---:|---:|"])
    for r in ref_audit:txt.append("| "+str(r["seed"])+" | "+" | ".join(str(r["gates"][str(i)]) for i in range(2,6))+" |")
    txt.append("强度 0 表示该种子采用默认结果。未收缩候选也保存在 five_benches.csv 的 full_strength 列。paired.csv 的差值为正表示本轮组合更优，区间来自 4000 次患者配对重抽。")
    (OUT/"实验报告.md").write_text("\n\n".join(t if not t.startswith("|") else t.rstrip() for t in txt).replace("|\n\n|","|\n|")+"\n",encoding="utf8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,(sp,lbl) in zip(axes,labels.items()):
        data=[r for r in pairs if r["split"]==sp and r["control"]=="M1"]
        for i,r in enumerate(data):
            ax.plot([r["lo"],r["hi"]],[i,i],color="#446b8c");ax.plot(r["value"],i,"o",color="#a74721")
        ax.axvline(0,color="0.65",linewidth=1);ax.set_yticks(range(5),["B1","B2","B3 @50%","B4","B5"]);ax.invert_yaxis()
        ax.set_title("Development" if sp=="dev" else "Reused outer cohort");ax.set_xlabel("Improvement over frozen M1 (95% paired interval)")
    fig.savefig(OUT/"paired_improvement.png",dpi=170);plt.close(fig)
if __name__=="__main__":main()

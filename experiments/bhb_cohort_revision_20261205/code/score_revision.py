"""Compare full candidates, matched default readers, archived parents and baselines."""
import csv,json,os,pickle,sys
from pathlib import Path
import numpy as np
SRC=Path(__file__).resolve().parent;ROOT=SRC.parents[4];os.chdir(ROOT)
sys.path.insert(0,str(SRC.parent/"bhb_unified_heads_20261205"))
from score_sources import pe,b,old,ep
from score_policy import policy_scores
TMP=ROOT/"tmp"/SRC.name;OUT=ROOT/"现在的研究工作"/"实验结果"/SRC.name
LAST="bhb_locked_reader_20261205";OLD="bhb_unified_heads_20261205"
def rows(path):
    with path.open(encoding="utf-8-sig") as fp:return list(csv.DictReader(fp))
def write(name,data):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=data[0]);wr.writeheader();wr.writerows(data)
def saved(path):
    with np.load(path) as f:return dict(f)
def main():
    train,val,*_=b.read(b.PRIV/"cases_PRIVATE.pgz");train=[r for r in train if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"]
    wt=b.sc.patient_weights(train);wt/=wt.sum()
    extra=b.read(b.TMP/"outer-extra_PRIVATE.gz")
    previous={(r["split"],r["bench"]):r for r in rows(OUT.parent/LAST/"five_benches.csv")}
    table=[];unc=[];axes=[];b1=[];general=[];splitdiag=[]
    for sp in ("dev","outer"):
        _,_,am,_,aw=pe.case_data(sp,"A");keys,_,bm,y,W=pe.case_data(sp,"B")
        detailed=[r for r in val if r["task"]=="B" and r["arm"]=="blind" and r["mode"]=="natural"] if sp=="dev" else keys
        assert list(map(b.old.casekey,detailed))==list(map(b.old.casekey,keys))
        with (old.TMP/f"{sp}-controls_PRIVATE.pkl").open("rb") as fp:archive,sup=pickle.load(fp)
        def source(seed):
            o=saved(ROOT/"tmp"/OLD/f"{seed}-{sp}-bridge_PRIVATE.npz")
            z=saved(TMP/f"{seed}-{sp}_PRIVATE.npz");o.update(blind=z["blind"],read=z["default_read"]);return o
        rules=policy_scores(sp,keys,W,extra,detailed,train,None,bm,source)
        models={n:{} for n in ("new","prev","default")}
        for seed in b.SEEDS:
            z=saved(TMP/f"{seed}-{sp}_PRIVATE.npz");last=saved(ROOT/"tmp"/LAST/f"{seed}-{sp}_PRIVATE.npz");ref=source(seed)
            gain=(z["blind"]-z["default_read"])[bm]
            for n,score,post,prior,bre,en,sel in (
                ("new",z["A"],z["read"],z["blind"],z["brier"],z["energy"],z["policy"]),
                ("default",z["A"],z["default_read"],z["blind"],z["default_brier"],z["default_energy"],ref["policy"]),
                ("prev",last["A"],last["read"],last["blind"],last["brier"],last["energy"],last["policy"])):
                items=dict(B1=aw@score[am],B2=W@(prior-post)[bm],B3=pe.policy(sel[bm],ref["train_policy"],wt,W,gain)["B3_50"],
                           B4=W@bre[bm],B5=W@en[bm],read_crps=W@post[bm])
                for k,v in items.items():models[n].setdefault(k,[]).append(v)
            for j,axis in enumerate(("Na","Cl","bicarbonate_related","log_BHB","panel3","joint4")):
                circ=np.load(TMP/f"{seed}-{sp}-axes_PRIVATE.npy")
                for name,arr in (("previous",z["old_axes"][bm]),("new",z["axes"][bm]),("CircuITS",circ)):
                    axes.append(dict(split=sp,seed=seed,axis=axis,model=name,score=W[0]@arr[:,j]))
            b1.append(dict(split=sp,seed=seed,old=aw[0]@last["A"][am],new=aw[0]@z["A"][am],full_strength=aw[0]@z["raw_A"][am]))
            # Observable horizon strata share the original patient weights.
            lag=np.array([r["t"]-r["ps"] for r in detailed])
            for group,mask in (("within_3h",lag<=3),("after_3h",lag>3),("event",y>=3),("non_event",y<3)):
                if not mask.any():continue
                ss=W[0]*mask;ss/=ss.sum()
                for name,bl,rd,bs in (("previous",last["blind"],last["read"],last["brier"]),("new",z["blind"],z["read"],z["brier"])):
                    splitdiag.append(dict(split=sp,seed=seed,group=group,model=name,B2=ss@(bl-rd)[bm],B4=ss@bs[bm]))
        means={n:{k:np.mean(v,axis=0) for k,v in q.items()} for n,q in models.items()}
        for k in ("B1","B2","B3","B4","B5","read_crps"):
            high=k in ("B2","B3");v=means["new"][k];pv=means["prev"][k];dv=means["default"][k]
            for name,rv in (("previous",pv),("new_M1_default",dv)):
                unc.append(dict(split=sp,metric=k,control=name,**ep.summary((v-rv)*(1 if high else -1))))
            if k=="B1":unc.append(dict(split=sp,metric="B1_relative_percent",control="previous",**ep.summary(100*(pv-v)/pv)))
            r=dict(split=sp,bench=k,previous=pv[0],M1=dv[0],new=v[0],original=(float(previous[sp,k]["original"]) if k not in ("B3","read_crps") else rules["backend"][0]["B3_50"][0] if k=="B3" else ""))
            if k not in ("B3","read_crps"):np.testing.assert_allclose(r["previous"],float(previous[sp,k]["new"]),atol=2e-7)
            for name in old.EXTERNAL:
                if k=="B3":rv=rules[name][0]["B3_50"] if name in rules else None
                else:rv=archive.get(k,{}).get(name,sup.get(name,{}).get({"B4":"brier","read_crps":"crps"}.get(k,k)))
                r[name]="" if rv is None else rv[0]
                if rv is not None:unc.append(dict(split=sp,metric=k,control=name,**ep.summary((v-rv)*(1 if high else -1))))
            if k=="read_crps":general.append(r)
            else:table.append(r)
    write("five_benches.csv",table);write("read_crps.csv",general);write("paired.csv",unc);write("joint_axes.csv",axes);write("prior_target.csv",b1);write("strata.csv",splitdiag)
    audit=[json.loads((TMP/f"{s}-done.json").read_bytes()) for s in b.SEEDS]
    (OUT/"verification.json").write_text(json.dumps(dict(seeds=audit,bootstraps=4000),indent=2))
    text=["# 稀疏病历的化验轨迹迁移与五项配对复评",
          "A 任务在 267 名患者的 749 个窗口拟合。B 任务使用 102 名患者、147 个自然缺测报告窗。化验预测使用 590 名训练患者的 6090 个历史窗。按患者分十折生成训练预测，继承的主干有既往三折折外记录。自然缺测报告开发组 25 人、28 个终点，已用外层 30 人、31 个终点。两组均已用于研究决策。三个种子分别锁定后评分。",
          "M1 按可见化验史和未来化验预测调整血酮混合分布的中心、宽度及两个分布族的权重。M2 用预测的电解质均值和协方差转换读报器所见的报告，并以读后 CRPS 选择强度。M3 用时距、预测化验值与不确定性共同预测实际收益，加入固定半预算损失。M4 在上一轮风险读出上用报告时距和化验创新量校准概率。M5 从同一采血时间的三项训练电解质估计相关，用独立的通道预测估计条件均值和方差，对血酮联合样本中的整个面板做可逆仿射变换。各项均可选零强度。",
          "B3 在本轮同一 M1 默认读报器、同一患者等权 50% 预算下重算各选择器。B2 的读前基线随新 M1 一起评估。先看读后 CRPS 是否同步降低。B5 单轴能量分数和三维面板分数是诊断投影，不能相加还原四维分数。"]
    for sp,label in (("dev","开发组"),("outer","已用外层")):
        text.extend(["## "+label,"| Bench | 上轮 | 新 M1 单用 | 本轮组合 | 原模型 | 可参评 baseline |","|---|---:|---:|---:|---:|---|"])
        for r in table:
            if r["split"]==sp:
                base="、".join(f"{m} {r[m]:.5f}" for m in old.EXTERNAL if r[m]!="")
                text.append("| %s | %.5f | %.5f | %.5f | %.5f | %s |"%(r["bench"],r["previous"],r["M1"],r["new"],r["original"],base))
        rd=next(r for r in general if r["split"]==sp)
        imp=next(r for r in unc if r["split"]==sp and r["metric"]=="B1_relative_percent")
        text.append("B1 相对改善 %.2f%%，患者配对 95%% 区间 [%.2f%%, %.2f%%]。读后 CRPS 上轮 %.5f，本轮 M1 默认 %.5f，本轮 M1+M2 %.5f。"%(imp["value"],imp["lo"],imp["hi"],rd["previous"],rd["M1"],rd["new"]))
    text.append("每个种子的修正强度和训练折外评分见 verification.json。每种方法的配对区间见 paired.csv。")
    (OUT/"实验报告.md").write_text("\n\n".join(text).replace("|\n\n|","|\n|")+"\n",encoding="utf8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),constrained_layout=True)
    for ax,(sp,label) in zip(axs,(("dev","Development"),("outer","Reused outer"))):
        data=[r for r in unc if r["split"]==sp and r["control"]=="previous" and r["metric"] in ("B1","B2","B3","B4","B5")]
        for i,r in enumerate(data):
            ax.plot([r["lo"],r["hi"]],[i,i],color="#456681");ax.scatter(r["value"],i,color="#994629")
        ax.set_yticks(range(5),[r["metric"] for r in data]);ax.invert_yaxis();ax.axvline(0,color="0.7",lw=1);ax.set_title(label);ax.set_xlabel("Improvement over preceding round (95% interval)")
    fig.savefig(OUT/"paired_improvement.png",dpi=170);plt.close(fig)
if __name__=="__main__":main()

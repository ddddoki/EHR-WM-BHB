"""Create the public tables, report and figure, including named comparators and uncertainty."""
from pathlib import Path
import csv
import hashlib
import json
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE=Path(__file__).resolve().parent
OUT=Path("现在的研究工作/实验结果")/HERE.name
TMP=Path("tmp")/HERE.name
CAND="selective + risk readout"
FIVE={"GRU-D","MTGP","GraFITi","HealthArc","NCDSSM-NL"}
EXT=FIVE|{"EDDI","CircuITS"}
BENCH=["B1","B2","B3","B4","B5"]
LABELS=["稀疏读前 CRPS ↓","读报告的 CRPS 改善 ↑","事前选报告收益 ↑","高血酮 Brier ↓","四维联合能量分数 ↓"]
GROUPS={"dev":"开发组","outer":"已用外层"}
DATA=lambda p: list(csv.DictReader(p.open(encoding="utf-8-sig")))

def labelnum(x):return f"{float(x):.5f}"

def main():
    data=DATA(OUT/"同人模型评分.csv");pairs=DATA(OUT/"患者配对差.csv")
    ix={(r["split"],r["bench"],r["model"]):float(r["score"]) for r in data}
    dif={(r["split"],r["bench"],r["control"]):r for r in pairs}
    risk=DATA(OUT.parent/"bhb_history_risk_gate_20261204/风险评分.csv")
    for r in risk:
        if r["method"]=="fixed_75":
            sp="dev" if r["split"]=="development" else "outer"
            assert abs(ix[sp,"B4",CAND]-float(r["brier"]))<1e-10
            assert abs(ix[sp,"read_crps",CAND]-float(r["selective_crps"]))<1e-10
    old=DATA(OUT.parent/"bhb_sparse_readout_rerun_20261204/五项评测主表.csv")
    checked=[]
    for r in old:
        model,b=r["model"],r["bench"]
        if b=="B3":
            if model!="selective":continue
            model={"main":CAND,"s3":"s3","MTGP":"MTGP","internal":"internal_value"}.get(r["selector"])
        elif model=="selective":model="original selective" if b=="B4" else CAND
        if ("dev",b,model) in ix:
            err=abs(float(r["value"])-ix["dev",b,model]);checked.append(err)
            assert err<2e-6,(model,b,err)
    head=json.loads((TMP/"gpu.json").read_bytes())
    audit=dict(gpu=head,archived_comparable_primary_rows=len(checked),maximum_primary_score_difference=max(checked),
               patients_bootstrap=4000,primary_rule="paired; equal patients, then endpoints, then windows",
               threshold_mmol_L=3,selected_on_prior_outer_results=True,protocol_sha256=hashlib.sha256((HERE/"protocol.json").read_bytes()).hexdigest())
    (OUT/"复跑核验.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    summary=[]
    for sp in GROUPS:
        for i,b in enumerate(BENCH):
            a=ix[sp,b,CAND];direction=1 if b in ("B2","B3") else -1
            for group,available in (("专用模型",{f"s{i+1}"}),("原五个外部模型",FIVE),("含扩展方法的外部模型",EXT)):
                choices=[(val,m) for (split,k,m),val in ix.items() if split==sp and k==b and m in available]
                val,m=max(choices,key=lambda entry:direction*entry[0])
                d=dif[sp,b,m]
                summary.append(dict(split=sp,bench=b,metric=LABELS[i],family=group,candidate_score=a,control=m,control_score=val,
                                    improvement=float(d["improvement"]),ci_low=float(d["lo"]),ci_high=float(d["hi"]),
                                    ahead=int(direction*(a-val)>0)))
    with (OUT/"五项对照总表.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=summary[0]);writer.writeheader();writer.writerows(summary)
    final=[r for r in summary if r["family"]=="含扩展方法的外部模型"]
    doc=["# 稀疏血酮预测的固定权重风险读出：五项评测","",
         "新版本在原 selective 的连续分布之外输出单独的高血酮概率。回放覆盖原第 0 折开发组与已使用过的同院外层患者。","",
         "## 方法与选择依据","",
         "模型保留原 selective 的未来血酮边缘分布、面板与血酮联合分布及事前选择规则。报告回报后，风险读出把 selective 和直接 NCDSSM-NL 对同一阈值的概率作凸组合，输出 P(BHB ≥ 3 mmol/L)。公式为 p = 0.25 p_selective + 0.75 p_NCDSSM-NL。系数来自上一轮五档固定对照，确定时已经看过开发和外层评分。本次没有拟合新参数。概率读出与连续分布尾概率是两个单独的模型输出。","",
         "## 五项主指标","",
         "B1 用全部历史 BHB 自然缺失或人工遮挡的窗口。B2 至 B5 用自然缺失且电解质先于目标 BHB 采血回报的窗口。B2 衡量盲读 CRPS 减读后 CRPS。B3 使用训练中位数阈值，对同一个冻结预测器计算选报告收益减等读取率随机收益。B5 在读报告前评价钠、氯、碳酸氢盐及未来 log BHB 的四维联合预测。","",
         "开发组 A 为 69 人、105 个不同血酮终点，B 为 25 人、28 个终点（5 个高值）。外层 A 为 84 人、111 个终点，B 为 30 人、31 个终点（7 个高值）。各指标按种子分别评分，窗口先在终点内合并，终点再在患者内合并，最后患者等权。",""]
    for sp,label in GROUPS.items():
        doc += [f"### {label}","","| 主指标 | 新模型 | 参评外部方法最低误差或最高收益 | 新模型改善与 95% 区间 |","|---|---:|---|---|"]
        for r in final:
            if r["split"]!=sp:continue
            doc.append(f"| {r['bench']} {r['metric']} | {r['candidate_score']:.5f} | {r['control']} {r['control_score']:.5f} | {r['improvement']:+.5f} [{r['ci_low']:+.5f}, {r['ci_high']:+.5f}] |")
        doc+=[""]
        for group in ("专用模型","原五个外部模型","含扩展方法的外部模型"):
            v=[r for r in summary if r["split"]==sp and r["family"]==group]
            doc.append(f"{group}对照下，五项中有 {sum(r['ahead'] for r in v)} 项点估计领先。")
        doc+=[""]
    doc+=["改善方向已统一为正值有利于新模型。区间为同患者配对重抽 4,000 次的边际 95% 百分位区间，未对多重比较或按观测评分选出的最强对照作校正。专用模型为蓝图的 S1 至 S5。原五个外部模型为 GRU-D、GraFITi、MTGP、HealthArc 论文复现版和 NCDSSM-NL，扩展方法为 CircuITS 和 EDDI。B3 只列有事前选报告规则的方法，B5 只列能提供对应联合分布的方法。","",
          "## 读后血酮误差与风险概率",""]
    for sp,label in GROUPS.items():
        d=dif[sp,"B4","NCDSSM-NL"];s=dif[sp,"B4","original selective"]
        doc.append(f"{label}读后 CRPS 为 {ix[sp,'read_crps',CAND]:.5f}。风险读出相对原 selective 的 Brier 改善为 {float(s['improvement']):+.5f}，相对直接 NCDSSM-NL 为 {float(d['improvement']):+.5f}，后者的配对区间为 [{float(d['lo']):+.5f}, {float(d['hi']):+.5f}]。")
    doc+=["","## 相同 50% 读取预算","",
          "各规则按读前评分排序，按患者权重恰好选取一半。每次患者重抽都重排并处理边界并列。该补充诊断使用同批病例的排名。"]
    budget=DATA(OUT/"同预算选报告评分.csv")
    for sp,label in GROUPS.items():
        a=next(float(r["score"]) for r in budget if r["split"]==sp and r["model"]==CAND)
        zz=[r for r in budget if r["split"]==sp and r["model"] in EXT]
        best=max(zz,key=lambda r:float(r["score"]))
        doc.append(f"{label}新模型收益为 {a:+.5f}，可比外部规则中最高为 {best['model']} 的 {float(best['score']):+.5f}。")
    doc+=["","## 复现","",
          "在原实验目录布局下依次运行 prepare_inputs.py、本轮 GPU 推理 infer_gpu.py、specialists.py、outer_controls.py 及 HealthArc 的 health_control.py。随后运行 score_five_tasks.py、same_budget.py 和 report.py。开发组外部对照使用相同病例的归档预测重新计分，外层对照加载冻结权重复跑。所有三个种子在开发组的 A/B 分布均复现归档输出，数值误差见复跑核验。数据包含逐基线评分、配对区间、读取率及逐种子主评分。",""]
    (OUT/"实验报告.md").write_text("\n".join(doc),encoding="utf8")
    fonts={f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"]=next((f for f in ("Microsoft YaHei","SimHei","Noto Sans CJK SC") if f in fonts),"DejaVu Sans")
    fig,axes=plt.subplots(2,5,figsize=(13,4.6),layout="constrained")
    for ax,r in zip(axes.flat,final):
        v=r["improvement"];lo=r["ci_low"];hi=r["ci_high"]
        ax.axvline(0,ls="--",color="#666",lw=1)
        ax.errorbar(v,0,xerr=[[v-lo],[hi-v]],fmt="o",color="#1c635e" if v>0 else "#9c5135",capsize=4,lw=1.8)
        ax.set_title(f"{r['bench']} · {r['control']}",fontsize=10)
        ax.set_yticks([]);ax.set_xlabel(f"{v:+.5f}",fontsize=10)
        ax.tick_params(axis="x",labelsize=8);ax.spines[["left","right","top"]].set_visible(False)
    axes[0,0].set_ylabel("开发组");axes[1,0].set_ylabel("已用外层")
    fig.suptitle("与各项最强外部对照的患者配对差及 95% 区间（正值表示新模型领先）")
    fig.savefig(OUT/"五项配对差.png",dpi=170,bbox_inches="tight");plt.close(fig)
    files=[p for p in OUT.iterdir() if p.suffix in (".md",".png",".csv",".json") and p.name!="SHA256.json"]
    assert len(files)==11 and all("PRIVATE" not in p.name for p in files),[p.name for p in files]
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (OUT/"SHA256.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
    with zipfile.ZipFile(OUT/"五项复评汇总数据.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in files+[OUT/"SHA256.json"]:z.write(p,p.name)
if __name__=="__main__":main()

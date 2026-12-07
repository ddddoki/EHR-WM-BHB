"""Write the split five-row report and paired bootstrap comparison figure."""
import csv,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;OUT=HERE.parents[4]/"现在的研究工作"/"实验结果"/HERE.name
def rows(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def main():
    t=rows("five_benches.csv");p=rows("paired.csv");reads=rows("read_crps.csv")
    checks=json.loads((OUT/"checks.json").read_text());sets=checks["cohorts"]
    flow={r["split"]:{k:int(v) for k,v in r.items() if k!="split"} for r in rows("cohort_flow.csv")}
    for split,cohort in sets.items():
        f=flow[split]
        assert (f["B1_patients"],f["natural_patients"],f["natural_windows"],f["natural_targets"]) == (cohort["A_patients"],cohort["B_patients"],cohort["B_windows"],cohort["B_targets"])
    names={"B1":"B1 读前 CRPS ↓","B2":"B2 读报 CRPS 降幅 ↑","B3":"B3 半预算选报收益 ↑","B4":"B4 高血酮 Brier ↓","B5":"B5 四维联合能量分数 ↓"}
    stages=["三模型 M1","融合 M1 + 默认读报器","融合 M1 + 上轮 M3","融合 M1 + 新 M4","融合 M1 + 新 M5"]
    parts=["# 三个 M1 等权融合的固定组合",
      "固定种子为 1204、4921、7351。读前把三个已冻结的血酮分布各取三分之一。三个默认读报器均作用在同一融合先验上，见到报告后用各读报器赋予该报告的似然更新三个成员的概率。保留的 M3 来自 bhb_locked_reader_20261205，三个冻结选择分数在读前取均值，使用同一融合后端的模拟读报价值。M4、M5 来自 bhb_cohort_revision_20261205 的风险校准与同步电解质联合变换。M4 按报告后的成员概率输出风险，M5 的四维联合预测在报告揭示前按等权混合。",
      "本轮仅做冻结推理。上游复用已归档的患者预测、编码器、报告读出及校准系数。既往 A 训练为 267 人、749 个窗口，报告任务为 102 人、147 个窗口。两组都曾用于研究设计，本轮为回顾性复评。",
      "B1 到 B5 各使用相应的分支。上一配置表示相同模块分别在三个旧 M1 上运行、分别评分后取均值。原模型为历史 parent，另列它的三种子分布等权融合结果。B3 统一使用本轮默认读报后端，先合并每种选择器的种子分数再按患者权重精确读取一半，边界并列分数按同一比例分配。原模型选择器沿用默认规则。",
      "外部对照沿用归档的同患者预测。为比较融合带来的差别，另外把 CircuITS 三个预测分布等权合并。计算 B5 时，先算混合分布到实测值的距离，再扣除混合分布内部两次独立抽样距离的一半，包含全部九种种子配对。两个独立随机化 Sobol 序列各有 32768 个配对样本。"]
    indexed={(r["split"],r["bench"]):r for r in t}
    change=lambda sp,k:float(indexed[sp,k]["fixed"])-float(indexed[sp,k]["previous"])
    es=indexed["outer","B5"]
    changes={(r["split"],r["bench"],r["control"]):float(r["value"]) for r in p}
    parts.insert(1,"B1 在开发组和已用外层分别保住 %.3f%%、%.3f%% 的相对降幅；同样融合的原模型得到相同读前分数。开发组 B2、B3 相对上一配置分别提高 %.5f、%.5f，B3 点估计仍低于同预算随机读取。外层 B5 比归档 CircuITS 高 %.5f，比三种子等权融合的 CircuITS 高 %.5f；这个指标越低越好。"%(changes["dev","B1_percent","prepool"],changes["outer","B1_percent","prepool"],change("dev","B2"),change("dev","B3"),float(es["fixed"])-float(es["CircuITS"]),float(es["fixed"])-float(es["CircuITS pooled"])))
    parts.extend(["## 第 0 折的患者筛选",
                  "922 名患者按人分入训练、开发验证和外层。同一人的全部窗口归入同一组。下表每格统计至少有一个窗口满足该行条件的不同患者，后续各行依次缩小范围。",
                  "| 纳入条件 | 训练（人） | 开发验证（人） | 已用外层（人） |","|---|---:|---:|---:|"])
    for key,label in (("assigned_patients","分配到该组"),("B1_patients","未来 12 小时内有可评分的实测血酮（B1）"),
                      ("complete_panel_patients","上述窗口内有同标本三项电解质完整回报"),
                      ("report_then_target_patients","报告回报后有合格的独立血酮采血"),
                      ("natural_patients","上述窗口过去 72 小时自然无血酮记录（B2–B5 及读后 CRPS）")):
        parts.append("| %s | %d | %d | %d |"%(label,*(flow[split][key] for split in ("train","dev","outer"))))
    parts.append("外层从 66 人减至 36 人，是因为读报收益要求同一窗口内先收到完整电解质报告，再用更晚、不同标本的血酮测量评分。最后 30 人贡献 47 个窗口、31 个不同血酮终点，其中 7 名患者至少有一次 BHB ≥ 3 mmol/L。报告窗口可共用同一血酮终点。评分先按终点汇总，再按患者等权平均。[各组患者、窗口与终点计数](cohort_flow.csv)")
    for sp,label in (("dev","开发组"),("outer","已用外层")):
        ss=sets[sp];f=flow[sp];parts.extend(["## "+label,"本组共 %d 人。B1 评了 %d 人；B2–B5 及读后 CRPS 评了 %d 人、%d 个窗口、%d 个不同血酮终点。"%(f["assigned_patients"],ss["A_patients"],ss["B_patients"],ss["B_windows"],ss["B_targets"]),
        "| 评测 | 评分人数 | 固定组合 | 融合 M1 + 默认读报器 | 上一配置 | 本轮 | 原模型（归档 / 同样融合） | 各外部对照 |",
        "|---|---:|---|---:|---:|---:|---|---|"])
        for r in (v for v in t if v["split"]==sp):
            k=r["bench"];ext="、".join(name+" "+format(float(r[name]),".5f") for name in ("GRU-D","MTGP","NCDSSM-NL","GraFITi","HealthArc","CircuITS","EDDI") if r[name])
            if k!="B3":ext+="、CircuITS 同样融合 "+format(float(r["CircuITS pooled"]),".5f")
            parts.append("| %s | %d | %s | %.5f | %.5f | **%.5f** | %.5f / %.5f | %s |"%(names[k],ss["A_patients" if k=="B1" else "B_patients"],stages[int(k[-1])-1],*[float(r[i]) for i in ("M1_default","previous","fixed","original","original pooled")],ext))
        q={r["metric"]:r for r in reads if r["split"]==sp}
        parts.append("报告子集上，读前 CRPS 从 %.5f 降至 %.5f，读后 CRPS 从 %.5f 降至 %.5f。固定 M3 与默认选择器在当前队列的精确半预算分配中重新分配了 %.2f%% 的患者等权质量。"%tuple([float(q[m][k]) for m,k in (("blind_B","previous"),("blind_B","current"),("read_crps","previous"),("read_crps","current"))]+[100*ss["M3_reallocated_weight"]]))
    parts.extend(["## 配对差与不确定性","改善量为正表示固定组合更好。B1 相对改善以百分数表示，其余使用评分原单位。区间按患者配对重抽 4000 次，B3 在每次重抽中重新执行 50% 预算。",
                  "| 队列 | 指标 | 对照 | 改善量 | 95% 区间 |","|---|---|---|---:|---|"])
    for r in p:
        if (r["bench"],r["control"]) not in {("B1_percent","prepool"),("B2","prepool"),("B3","prepool"),("read_crps","prepool"),("B4","prepool"),("B5","prepool"),("B5","CircuITS"),("B5","CircuITS pooled")}:continue
        parts.append("| %s | %s | %s | %.5f | [%.5f, %.5f] |"%({"dev":"开发组","outer":"已用外层"}[r["split"]],r["bench"],{"prepool":"上一配置","CircuITS pooled":"CircuITS 同样融合"}.get(r["control"],r["control"]),*[float(r[k]) for k in ("value","lo","hi")]))
    (OUT/"实验报告.md").write_text("\n\n".join(parts).replace("|\n\n|","|\n|")+"\n",encoding="utf8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
    for a,(sp,title) in zip(ax,(("dev","Development"),("outer","Reused outer cohort"))):
        selected=[r for r in p if r["control"]=="prepool" and r["bench"] in names and r["split"]==sp]
        for i,r in enumerate(selected):
            a.plot([float(r["lo"]),float(r["hi"])],[i,i],color="#3d6380",lw=1.8);a.scatter(float(r["value"]),i,color="#af4b2d",zorder=2)
        a.axvline(0,color="0.65",lw=1);a.set_yticks(range(5),[r["bench"] for r in selected]);a.invert_yaxis();a.set_title(title);a.set_xlabel("Improvement over previous configuration (95% interval)")
    fig.savefig(OUT/"paired_improvement.png",dpi=180);plt.close(fig)
if __name__=="__main__":main()

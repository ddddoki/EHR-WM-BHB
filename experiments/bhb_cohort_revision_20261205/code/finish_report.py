"""Attach the retained-prior comparison, diagnosis and secondary B1 analysis."""
import csv,json
from pathlib import Path
SRC=Path(__file__).resolve().parent;OUT=SRC.parents[4]/"现在的研究工作"/"实验结果"/SRC.name
def table(f):
    with (OUT/f).open(encoding="utf-8-sig") as p:return list(csv.DictReader(p))
def main():
    b=table("retained_five_benches.csv");b1=table("prior_secondary.csv");paired=table("retained_paired.csv")
    parents=table("five_benches.csv");rd=table("retained_read_crps.csv");axes=table("retained_joint_axes.csv")
    dig=json.loads((OUT/"cohort_diagnostics.json").read_bytes());dec=dig["decomposition"]
    aud=json.loads((OUT/"retained_verification.json").read_bytes())
    lines=["## 固定回上轮 M1 的补充实验",
        "新的 M1 在两组的 B1 均退步后，另外锁定上轮单种子 M1 与其默认读报器。此次探索仍使用了相同的开发组与已用外层。M2 直接调整三项电解质与血酮的条件响应，近、远时距训练组各占一半损失。M3 将采血到目标的间隔分成 ≤3 小时和 >3 小时两组，每组各用精确 50% 预算，整体仍是 50%。选择器可用常数分数随机分配、默认分数、模型预期收益、阈值不确定性、时距或二者组合，按训练患者重抽后的收益减一个标准误选规则，所有人都在读报告前打分。M4 和 M5 复用第一组冻结系数，重新在保留的 M1 上运行。"]
    for sp,label in (("dev","开发组"),("outer","已用外层")):
        lines.extend(["### "+label,"| Bench | M1 单用 | 上轮组合 | 本轮组合 | 原模型 | 各外部基线 |","|---|---:|---:|---:|---:|---|"])
        for r in b:
            if r["split"]!=sp:continue
            ext="、".join(f"{m} {float(r[m]):.5f}" for m in ("GRU-D","MTGP","NCDSSM-NL","GraFITi","HealthArc","CircuITS","EDDI") if r[m])
            lines.append("| %s | %.5f | %.5f | %.5f | %.5f | %s |"%(r["bench"],*[float(r[k]) for k in ("M1","previous","new","original")],ext))
        a=next(v for v in rd if v["split"]==sp)
        lines.append("读后 CRPS 为默认 %.5f、新 M2 %.5f、MTGP %.5f、NCDSSM-NL %.5f。"%tuple(float(a[k]) for k in ("M1","new","MTGP","NCDSSM-NL")))
    dev,outer=[dig["cohorts"][sp]["all"] for sp in ("dev","outer")]
    lines.extend(["## 差异分解","上轮开发组和外层的读前 CRPS 分别为 %.5f、%.5f，读后分别为 %.5f、%.5f。按 B2 的定义，外层比开发组多出的收益等于读前差 %.5f 减去读后差 %.5f。"%(dev["blind_crps"],outer["blind_crps"],dev["read_crps"],outer["read_crps"],outer["blind_crps"]-dev["blind_crps"],outer["read_crps"]-dev["read_crps"]),
        "计算高血酮和非高血酮两层。各层使用同一患者权重体系，加和得到总体。外层相对开发组的 B2 差为 %.5f，占比差异贡献 %.5f，同层读报收益差贡献 %.5f。Brier 差为 %.5f，占比差异贡献 %.5f，层内风险误差差贡献 %.5f。这是描述性分解。"%(dec["gain"]["outer_minus_dev"],dec["gain"]["mix"],dec["gain"]["within"],dec["Brier"]["outer_minus_dev"],dec["Brier"]["mix"],dec["Brier"]["within"]),
        "两组上轮 B3 贡献如下，分项已乘以该组的患者等权比例。",
        "| 队列 | ≤3 小时 | >3 小时 |","|---|---:|---:|"])
    for sp,label in (("dev","开发组"),("outer","外层")):
        ds=dig["cohorts"][sp];lines.append("| %s | %.5f | %.5f |"%(label,ds["near"]["B3_contribution"],ds["far"]["B3_contribution"]))
    for sp,label in (("dev","开发组"),("outer","外层")):
        ds=dig["cohorts"][sp]
        lines.append("%s上轮预测的平均高血酮概率为 %.1f%%，患者等权实际比例为 %.1f%%；实际为高值的窗口平均预测 %.1f%%。"%(label,100*ds["all"]["predicted"],100*ds["all"]["observed"],100*ds["high"]["predicted"]))
    lines.append("校验中修正了一个恰好 3 小时的窗口的浮点边界归类，固定分层预算的拟合与评估均按整秒重跑。B1 局部校准候选也在修正近邻权重的数值归一化后重新拟合和评分。")
    lines.extend(["## B1 的补充检验","‘1 个点’按 CRPS 相对下降 1% 处理。补测用患者折外的局部概率积分变换校准，并比较三个冻结预测分布等权混合后再评分。主表继续分别评分三个种子后取平均。额外校准使用显式归一化、概率质量等于 1 的数值检查和单调性检查。",
                  "| 队列 | 比较 | 参照 CRPS | 候选 CRPS | 相对改善 % | 95% 区间 % |","|---|---|---:|---:|---:|---|"])
    for r in b1:
        lines.append("| %s | %s | %.5f | %.5f | %.3f | [%.3f, %.3f] |"%(r["split"],r["comparison"],*[float(r[k]) for k in ("old","new","value","lo","hi")]))
    lines.extend(["## 联合分布诊断","每格是相同标准化坐标上的一维、三维或四维能量分数。单轴投影用于定位差异，每行的各轴不能相加。","| 队列 | 轴 | 保留 M1 + 新 M5 | CircuITS |","|---|---|---:|---:|"])
    for sp in ("dev","outer"):
        for ch in ("Na","Cl","bicarbonate_related","log_BHB","panel3","joint4"):
            a=[r for r in axes if r["split"]==sp and r["axis"]==ch]
            mean=lambda m:sum(float(r["score"]) for r in a if r["model"]==m)/3
            lines.append("| %s | %s | %.5f | %.5f |"%(sp,ch,mean("retained_M1_plus_M5"),mean("CircuITS")))
    lines.append("报告的各次拟合、修正强度与选择规则见 verification.json、retained_verification.json 和 prior_secondary_verification.json。所有逐例预测留在受控环境。")
    path=OUT/"实验报告.md";doc=path.read_text(encoding="utf8").split("\n## 固定回上轮 M1 的补充实验")[0].rstrip()
    path.write_text(doc+"\n\n"+"\n\n".join(lines).replace("|\n\n|","|\n|")+"\n",encoding="utf8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
    for ax,(sp,title) in zip(axs,(("dev","Development"),("outer","Reused outer"))):
        a=[r for r in paired if r["split"]==sp and r["control"]=="previous" and r["metric"]!="read_crps"]
        for i,r in enumerate(a):
            ax.plot([float(r["lo"]),float(r["hi"])],[i,i],color="#44627b");ax.scatter(float(r["value"]),i,color="#9e4c2f")
        ax.axvline(0,color="0.7",lw=1);ax.set_yticks(range(5),[r["metric"] for r in a]);ax.set_title(title);ax.invert_yaxis();ax.set_xlabel("Improvement over previous round (95% interval)")
    fig.savefig(OUT/"retained_improvement.png",dpi=180);plt.close(fig)
if __name__=="__main__":main()

"""Generate the public comparison tables and patient-paired figure from aggregate scores."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAME=Path(__file__).resolve().parent.name
OUT=Path("现在的研究工作/实验结果")/NAME


def rows(file):
    with (OUT/file).open(encoding="utf-8-sig") as stream:return list(csv.DictReader(stream))


if __name__=="__main__":
    pts={(r["split"],r["model"],r["metric"]):float(r["value"]) for r in rows("scores.csv")}
    delta={(r["split"],r["model"],r["control"],r["metric"]):r for r in rows("paired.csv")}
    metrics=("read_crps","B1","B2","B3","B4","B5")
    labels=("读后 CRPS ↓","B1 读前 CRPS ↓","B2 报告收益 ↑","B3 选报收益 ↑","B4 Brier ↓","B5 联合能量 ↓")
    models=("parent","previous_stage5","M2","M2_M4","joint_parent_policy","revised",
            "GRU-D","NCDSSM-NL","MTGP","GraFITi","HealthArc","CircuITS","EDDI")
    parts=["# 稀疏电子病历血酮预测 · 电解质报告分支修订",
           "自然缺失组全部 102 名训练患者、147 个窗口用来拟合报告分支。B1 沿用原主模型（历史训练为 267 人、749 窗口）。三个随机种子为 1204、4921、7351。每个患者等权，先按终点归并重复窗口。开发组和已用外层分开评分，报告任务分别有 25 和 30 名患者。本次设计参考了这两个队列的既往结果，因此属于探索性复评。",
           "上轮单独接入面板协方差校准时，已用外层 B5 从 1.18247 降至 1.17939，同一步读后 CRPS 从 1.10459 升至 1.11507。两项损失对同一个参数更新可以有不同反应。",
           "本轮固定 B1 及读报告任务的整个读前血酮分布。M2 为同一患者设置两种报告生成机制，两种机制共享读前血酮分布。第一种允许电解质更新血酮，第二种允许电解质取值较分散且独立于血酮。看到报告后，用两种机制的报告似然更新权重。M4 根据读前风险、时间间隔与近期碳酸氢根修正电解质和血酮的相关性。M5 根据近期同项化验及其时效校准电解质均值和条件波动。训练使用读后 CRPS、高血酮 Brier、联合能量、面板似然和参数收缩。M3 使用训练患者折外的实际 CRPS 改善学习不同预算下的选报策略。各阶段配置见训练协议。",
           "表中 parent 为冻结主模型，previous_stage5 为上一轮的五阶段版。M2、M2_M4、joint_parent_policy 依次开放共同拟合的报告参数，均保留 parent 的选报策略。revised 在同一预测分布上启用新选报策略。中间行反映给定拟合参数和顺序时的输出变化。B3 的外部策略均用 revised 的预测分布重算。空白单元格表示缺少可比输出。",
           "## 结果"]
    for sp,title in (("dev","开发组"),("outer","已用外层")):
        lines=["| 模型 | "+" | ".join(labels)+" |","|"+"---|"*7]
        for model in models:
            values=[f"{pts[sp,model,k]:.5f}" if (sp,model,k) in pts else "—" for k in metrics]
            lines.append("| "+model+" | "+" | ".join(values)+" |")
        parts.extend(["### "+title,"\n".join(lines)])
    parts.extend(["## 模块与误差",
       "M4 在 M2 基础上让开发组读后 CRPS 从 0.85876 升至 0.87514，已用外层从 1.10426 降至 1.09415。保持 M2、M4 后加入 M5，两组的 Brier 和联合能量分数均下降，但已用外层读后 CRPS 回升至 1.10143。切换到新的 M3 策略后，在相同报告后端上，开发组选报收益下降 0.00342，已用外层上升 0.01150。精确 50% 预算的选报结果列在 scores.csv 的 B3_50。",
       "相对原主模型，整套修订的已用外层读后 CRPS 改善 0.00313，配对 95% 区间为 −0.06141 至 0.08539。B5 改善 0.01026，区间为 0.00105 至 0.01962。开发组的 B5 也有改善，但区间跨零。B5 为次要指标，区间按单项报告。外层读后 CRPS 优于直接 NCDSSM-NL，落后 MTGP；两项患者配对区间均跨零。原主模型继续作为主参照，M5 保留为联合预测候选。",
       "每个队列内按患者配对重抽 4,000 次。两项预设的读后 CRPS 比较有 Holm 校正，见 primary.csv。paired.csv 中正数表示新版有利。复评逐项核对了 parent、previous_stage5 在两个队列的全部 28 个参考分数，并验证 B2 的增量等于读后 CRPS 的减少量。",
       "![相对原主模型的患者配对改善](配对改善.png)"])
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axs=plt.subplots(1,5,figsize=(13.5,3.25),layout="constrained")
    for j,(k,label,ax) in enumerate(zip(("read_crps","B2","B3","B4","B5"),
            ("读后 CRPS","B2 报告收益","B3 选报收益","B4 Brier","B5 联合能量"),axs)):
        ax.axvline(0,color="#555",ls="--",lw=.8)
        for i,(sp,color) in enumerate((("dev","#176b70"),("outer","#aa562a"))):
            r=delta[sp,"revised","parent",k]
            v,lo,hi=[float(r[z]) for z in ("value","lo","hi")]
            ax.plot([lo,hi],[1-i,1-i],color=color);ax.scatter(v,1-i,s=30,color=color,zorder=3)
        ax.set_title(label,fontsize=11);ax.set_ylim(-.5,1.5)
        ax.set_yticks([1,0],["开发组","已用外层"] if j==0 else ["",""])
        ax.locator_params(axis="x",nbins=4)
    fig.suptitle("修订模型相对原主模型的配对改善")
    fig.supxlabel("正值表示改善，线段为患者配对 95% 区间。各指标使用独立横轴。B1 逐例相同。",fontsize=9)
    fig.savefig(OUT/"配对改善.png",dpi=155)
    plt.close(fig)
    (OUT/"实验报告.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")

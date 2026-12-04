import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAME=Path(__file__).resolve().parent.name
OUT=Path("现在的研究工作/实验结果")/NAME

def rows(f):
    with (OUT/f).open(encoding="utf-8-sig") as stream:return list(csv.DictReader(stream))

if __name__=="__main__":
    pts={(r["split"],r["model"],r["metric"]):float(r["value"]) for r in rows("scores.csv")}
    delta={(r["split"],r["model"],r["control"],r["metric"]):r for r in rows("paired.csv")}
    ks=["read_crps","B1","B2","B3","B4","B5"]
    labels=["读后 CRPS ↓","B1 读前 ↓","B2 报告收益 ↑","B3 选报收益 ↑","B4 Brier ↓","B5 能量 ↓"]
    models=["parent",*[f"stage{i}" for i in range(1,6)],"GRU-D","NCDSSM-NL","GraFITi","MTGP","HealthArc","CircuITS","EDDI"]
    parts=["# 稀疏 EHR 血酮预测的分阶段共享主模型",
    "同一冻结主模型依次接入读前尺度校准、联合面板协方差校准、事前选报、时距相关的读后更新和高血酮风险读出。风险阶段用分类及连续损失学习不同风险分支的面板似然，使最终的读前信息价值、读后概率和四维能量评分都来自同一联合分布。每个 stage 行包含此前已启用的全部模块。",
    "B1 使用训练组 267 人、749 窗。B2–B5 使用自然缺测训练组 102 人、147 窗。开发组 B1 为 69 人、报告任务 25 人；已用外层 B1 为 84 人、报告任务 30 人。两批既有队列分列。三个种子分别评分，再按患者等权汇总。区间来自 4,000 次配对患者重抽。两个外部主要读后 CRPS 比较见 primary.csv。七种外部方法按可用输出评分；外部选报规则与最终模型共享相同后端。"]
    for sp,title in (("dev","开发组"),("outer","已用外层")):
        tt=["| 模型 | "+" | ".join(labels)+" |","|"+"---|"*7]
        for m in models:
            cells=[f"{pts[sp,m,k]:.5f}" if (sp,m,k) in pts else "—" for k in ks]
            tt.append("| "+m+" | "+" | ".join(cells)+" |")
        parts.extend(["## "+title,"\n".join(tt)])
    parts.append("stage5 对父模型、直接 NCDSSM-NL 和 MTGP 的配对改善，以及每一级相对上一级的变化见 paired.csv。阶段顺序已固定，单步变化衡量该模块在当前上游条件下的增量。budgets.csv 给出 0/25/50/75/100% 读取预算下的共同后端策略 CRPS 和曲线面积。")
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axs=plt.subplots(1,6,figsize=(15,3.2),layout="constrained")
    for k,label,ax in zip(ks,labels,axs):
        for j,(sp,c) in enumerate((("dev","#19707a"),("outer","#ab5b31"))):
            r=delta[sp,"stage5","parent",k];v,lo,hi=[float(r[x]) for x in ("value","lo","hi")]
            ax.plot([lo,hi],[1-j,1-j],color=c);ax.scatter(v,1-j,color=c)
        ax.axvline(0,lw=.8,ls="--",color="grey");ax.set_title(label);ax.set_ylim(-.5,1.5)
        ax.set_yticks([1,0],["开发组","已用外层"] if k==ks[0] else ["",""]);ax.locator_params(axis="x",nbins=3)
    fig.suptitle("完整五阶段模型相对冻结主模型的患者配对改善")
    fig.supxlabel("正值表示改善，线段为 95% 区间，各指标使用独立横轴。",fontsize=9)
    fig.savefig(OUT/"阶段配对改善.png",dpi=155);plt.close(fig)
    parts.append("![完整模型与父模型的配对比较](阶段配对改善.png)")
    (OUT/"实验报告.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")

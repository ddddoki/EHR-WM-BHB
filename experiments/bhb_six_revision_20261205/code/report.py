"""Publishable aggregate tables and paired-effect figure."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAME="bhb_six_revision_20261205"
OUT=Path("现在的研究工作/实验结果")/NAME
def read(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
scores={(r["split"],r["model"],r["metric"]):float(r["value"]) for r in read("scores.csv")}
pairs={(r["split"],r["model"],r["control"],r["metric"]):r for r in read("paired.csv")}
ext=("GRU-D","NCDSSM-NL","GraFITi","MTGP","HealthArc","CircuITS","EDDI")
metrics=("read_crps","B1","B2","B3","B4","B5")
names={"main":"本轮主模型","long":"上轮长训练","orth":"上轮第三方向","retained":"保留版 selective＋报告分支"}
title={"dev":"开发组","outer":"已用外层"}
def text_value(x):return "—" if x is None else f"{x:.5f}"
def value(sp,m,k):return text_value(scores.get((sp,m,k)))
def ci(row):return f"{float(row['value']):+.5f} [{float(row['lo']):+.5f}, {float(row['hi']):+.5f}]"
def table(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","|"+"---|"*len(head)]+["| "+" | ".join(r)+" |" for r in rows])
def best(sp,k):
    eligible=[m for m in ext if (sp,m,k) in scores]
    return (max if k in ("B2","B3","B3_50") else min)(eligible,key=lambda m:scores[sp,m,k])


def figure():
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False,"font.size":9})
    fig,axes=plt.subplots(1,5,figsize=(13.6,4.1),layout="constrained")
    for i,ax in enumerate(axes,1):
        for j,(cand,control) in enumerate((("main","long"),(f"s{i}_new",f"s{i}"))):
            for k,sp in enumerate(title):
                r=pairs[sp,cand,control,f"B{i}"];offset=(1-j)+(.12 if k==0 else -.12)
                point,lo,hi=[float(r[x]) for x in ("value","lo","hi")]
                color=("#116777","#a85226")[k]
                ax.plot([lo,hi],[offset,offset],lw=1.8,color=color)
                ax.scatter(point,offset,color=color,marker=("o","D")[k],s=26,zorder=3,label=title[sp] if j==0 else None)
        ax.set_title(f"B{i}  "+("读前","读报告","选报告","高血酮","联合分布")[i-1])
        ax.axvline(0,color="#54585a",lw=.8,ls="--");ax.set_ylim(-.42,1.48)
        ax.set_yticks([1,0],["主模型","专用模型"] if i==1 else ["",""]);ax.grid(axis="x",alpha=.2)
        ax.spines[["right","top","left"]].set_visible(False);ax.tick_params(axis="y",length=0);ax.locator_params(axis="x",nbins=4)
    axes[0].legend(loc="upper left",bbox_to_anchor=(-.01,1.05),ncols=2,fontsize=8,frameon=False)
    fig.suptitle("主模型与五个专用模型的患者配对改善",fontsize=16)
    fig.supxlabel("正值表示新版改善；横线是 95% 患者重抽区间。各图按指标使用独立横轴。",fontsize=10)
    fig.savefig(OUT/"五项配对改善.png",dpi=170);plt.close(fig)


def main():
    parts=["# 稀疏 EHR 血酮预测 · 主模型与五个专用模型全量复评",
    "自然缺测开发组的主模型读后 CRPS 为 0.85586，已用外层为 1.10456。与上轮长训练相比，两组分别下降 0.02076 和 0.00143。已用外层的 MTGP 为 1.03984，上轮第三方向为 1.09481，均低于本轮主模型。在两个队列，主模型的 B5 和专用 S5 相对各自上一版的患者配对改善区间都高于零。",
    "三组冻结种子为 1204、4921、7351。复用 590 名预训练患者的 6,090 个历史窗口所训练的主干。B1 用全部 267 名合格训练患者、749 个窗口、359 个不同终点和 841 条窗口–终点训练行；B2–B5 用全部 102 名自然缺测患者、147 窗、104 个终点。开发组 B1 为 69 人、224 窗、105 个终点，报告组为 25 人、38 窗、28 个终点。已用外层 B1 为 84 人、237 窗、111 个终点，报告组为 30 人、47 窗、31 个终点。高值终点分别为 5 和 7 个。两批患者均参与过此前的模型比较。",
    "## 模型修订",
    table(["模型","此次学习或修改的结构"],[
    ["主模型","读前融合原 M1 与按最近化验水平校准的 D4。读报告时，在四成分联合分布中共同拟合第三电解质方向、历史水平残差、跨时载荷及三角协方差修正。B 任务保留原读前血酮边缘分布，从同一读后分布计算 CRPS 和 Brier。事前选择综合预计信息收益、距离终点的时间和 S3 输出。"],
    ["S1 读前","用四种已回报化验的最近水平及新鲜度，修正原 S1 的位置和尺度。"],
    ["S2 报告更新","保留原 S2 读前分布，修改条件回归和电解质协方差，训练以读后 CRPS 为主。"],
    ["S3 选报","复用 S3 自监督编码器，在训练患者上提取六个主成分，用患者互斥的读报告实际收益作为监督，拟合稳健岭回归。"],
    ["S4 高血酮","在原 S4 概率上学习有界对数几率修正，输入为报告、电解质水平、初始风险和查询时距，直接最小化 Brier。"],
    ["S5 联合分布","修正原 S5 的电解质中心与完整三角协方差，训练侧重四维能量及面板似然。"]]),
    "主干约 250.5 万参数，专用基础模型各约 151.5–151.7 万。主模型选报还调用 S3 编码器，读前校准复用冻结的 NCDSSM-NL。三种子分别训练。S1、S2、S4、S5 在旧专用模型上用训练标签拟合新增读出；主模型的 D4 读出使用患者折外预测。三次运行均在 GPU 上通过梯度与读前分布守恒检查。按患者等权，先平均同一终点的重复窗口，再平均患者内各终点。训练结束并保存权重后，回放开发和外层预测；种子分别评分后取均值。",
    "## 主模型与外部基线",
    "B1 为自然无血酮或人工全遮挡的读前 CRPS。B2–B5 只纳入过去 72 小时自然无血酮且在目标采样前收到电解质报告的窗口。B2 为同窗读前减读后 CRPS。B3 为报告值揭示前选择相对于同读取率随机策略的收益。B4 为 BHB ≥ 3 mmol/L 的 Brier。B5 为四维能量分数。读后 CRPS 用 mmol/L 原尺度。外部 B3 规则和新旧 S3 均在本轮主模型的同一报告后端重算。三个旧主模型的 B3 展示各自原流程的端到端成绩。"]
    summary_rows=[]
    for sp,group in title.items():
        rows=[]
        for m in (*names,*ext):
            row=[names.get(m,m),*[value(sp,m,k) for k in metrics]];rows.append(row)
            summary_rows.append([group,*row])
        parts.extend(["### "+group,table(["模型","读后 CRPS ↓","B1 ↓","B2 ↑","B3 ↑","B4 ↓","B5 ↓"],rows)])
        rows=[]
        for k in metrics:
            e=best(sp,k)
            rows.append([k,ci(pairs[sp,"main","long",k]),e,ci(pairs[sp,"main",e,k])])
        parts.append(table(["指标","较上轮长训练改善 [95% 区间]","最优可评外部方法","较该外部方法改善 [95% 区间]"],rows))
    parts.extend(["## 五个专用模型",
    "每项以新版专用模型对自己的旧版做患者配对。旧、新 S3 从同一批候选报告中选择，共享本轮主模型的报告后端。各模型的绝对误差、分类及联合密度支持指标可在 scores.csv 查询。"])
    rows=[];special=[]
    for sp,group in title.items():
        for i in range(1,6):
            new,old,k=f"s{i}_new",f"s{i}",f"B{i}"
            e=best(sp,k)
            row=[group,k,value(sp,old,k),value(sp,new,k),ci(pairs[sp,new,old,k]),e+" "+value(sp,e,k)]
            rows.append(row);special.append(row)
    parts.extend([table(["队列","专用任务","旧版","新版","新版改善 [95% 区间]","最优外部参照"],rows),
    "外层 S2 的读前 CRPS 为 "+value("outer","s2_new","B_blind_CRPS")+"，读后从旧版 "+value("outer","s2","read_crps")+" 降到 "+value("outer","s2_new","read_crps")+"。它的 B2 高于 MTGP，而 MTGP 的绝对读后 CRPS 仍较低。S3 在外层使用训练中位数阈值时从 "+value("outer","s3","B3")+" 降到 "+value("outer","s3_new","B3")+"；严格 50% 预算下从 "+value("outer","s3","B3_50")+" 降到 "+value("outer","s3_new","B3_50")+"。预算对齐后，专用 S3 的排序仍然退步。",
    "![主模型和各专用模型的五项配对改善](五项配对改善.png)",
    "## 新评测体系的补充指标",
    table(["队列","模型","读后 MAE ↓","RMSE ↓","WIS ↓","90% 覆盖","90% 宽度","AUROC ↑","AP ↑","njNLL ↓","50% 选报收益 ↑"],[
      [group,names.get(m,m),*[value(sp,m,k) for k in ("mae","RMSE","wis","coverage90","width90","AUROC","AP","njNLL","B3_50")]]
      for sp,group in title.items() for m in ("main","long","MTGP","NCDSSM-NL","GRU-D","CircuITS")]),
    "外层主模型的 B1、Brier 和联合能量都较上轮长训练下降。读后 MAE 从 1.5794 到 1.5906，CRPS 的微小变化没有同时带来绝对误差下降。开发组的 B3 在训练阈值及 50% 预算下均退步，外层则均改善。高血酮阳性终点少，Brier 与排序指标的变动应结合配对区间。",
    "两个队列各用相同的 4,000 次患者配对重抽。主要比较为自然缺测读后 CRPS 对 NCDSSM-NL、MTGP 的两项差值。primary.csv 给出各批的点估计、百分位区间及两侧居中重抽近似 p 值，单项比较按 Holm 调整。这些结果用于已看过患者的探索性复评。",
    "baseline 保持原训练配置，五种既有预测器按其原种子、CircuITS 按三种子。HealthArc 使用项目的论文适配实现。EDDI 负责选报，报告内容由同一后端解释。B3 附件提供 0/25/50/75/100% 预算，随机规则与各策略使用相同读取量和患者权重。原生支持指标包含 GraFITi 点头 MSE、HealthArc 原点头标准化 MAE、NCDSSM-NL 的 MSE、GRU-D 的 AUROC/AP、MTGP 的 MAE、CircuITS 的联合与边缘 NLL、EDDI 的预算曲线面积。各基线复用了冻结检查点或已核验的逐窗预测。",
    "## 数据文件",
    "主模型与全部外部参照见 main_vs_baselines.csv；专用模型前后对照见 specialists.csv。所有可评指标及区间见 scores.csv，配对差见 paired.csv，读后主比较见 primary.csv。budget.csv 逐一列出同后端预算曲线、曲线面积和阈值收益；read_rates.csv 提供实际读取率。blind_strata.csv 按历史稀疏程度分组，report_time_strata.csv 按回报至终点的时距分组。seeds.csv 和 verification.json 保存逐种子主分数、冻结权重哈希与归档复算误差。"])
    for name,header,data in [("main_vs_baselines.csv",["队列","模型","读后CRPS↓","B1↓","B2↑","B3↑","B4↓","B5↓"],summary_rows),
                             ("specialists.csv",["队列","任务","旧版","新版","配对改善及95%区间","最优外部参照"],special)]:
        with (OUT/name).open("w",encoding="utf-8-sig",newline="") as file:
            w=csv.writer(file);w.writerow(header);w.writerows(data)
    (OUT/"实验报告.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")
    figure()

if __name__=="__main__":main()

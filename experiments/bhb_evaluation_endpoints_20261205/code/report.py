"""Build the shareable endpoint supplement from aggregate scores."""
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path("现在的研究工作/实验结果/bhb_evaluation_endpoints_20261205")
def load(f):
    with (OUT/f).open(encoding="utf-8-sig") as s:return list(csv.DictReader(s))
labels={"long":"本轮长训练","retained":"上轮保留版","Training marginal":"训练人群分布","old selector":"旧选报器","random":"随机"}
def name(k):return labels.get(k,k)
def md(head,rows):
    lines=[head,["---"]*len(head),*rows]
    return "\n".join("| "+" | ".join(r)+" |" for r in lines)
def main():
    scores={(r["split"],r["model"],r["metric"]):float(r["value"]) for r in load("scores.csv")}
    models=["long","retained","Training marginal","GRU-D","NCDSSM-NL","GraFITi","MTGP","HealthArc","CircuITS"]
    budget=load("budgets.csv")
    area={(r["split"],r["model"]):float(r["value"]) for r in load("budget_area.csv") if r["metric"]=="budget_curve_area_CRPS"}
    comparative=[
        ("GRU-D","高血酮 AUROC ↑","AUROC","AUROC"),("GraFITi","未校准点头对本模型均值 MSE ↓","mean_square","raw_MSE"),
        ("NCDSSM-NL","均值 MSE ↓","mean_square","mean_square"),("MTGP","原尺度 MAE ↓","mae","mae"),
        ("HealthArc","未校准点头对本模型中位数 sMAE ↓","sMAE","raw_sMAE"),
        ("CircuITS","四维 njNLL ↓","njNLL","njNLL")]
    native_rows=[[k,desc,*[f"{scores[sp,'long',ours]:.4f} / {scores[sp,k,theirs]:.4f}" for sp in ("dev","outer")]] for k,desc,ours,theirs in comparative]
    native_rows.append(["EDDI","同后端预算–CRPS 曲线面积 ↓",*[f"{area[sp,'long']:.4f} / {area[sp,'EDDI']:.4f}" for sp in ("dev","outer")]])
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axs=plt.subplots(1,2,figsize=(9,4.2),layout="constrained")
    for ax,sp,title in zip(axs,("dev","outer"),("开发组 · 25 人","已用外层 · 30 人")):
        for k,c in zip(("long","old selector","EDDI","MTGP","CircuITS","random"),("#124e70","#ec8442","#366e4e","#974b77","#7c7143","#959595")):
            data=[r for r in budget if r["split"]==sp and r["model"]==k and r["metric"]=="policy_CRPS"]
            ax.plot([float(r["budget"])*100 for r in data],[float(r["value"]) for r in data],label=name(k),color=c,marker="o",ms=3,ls="--" if k=="random" else "-")
        ax.set(title=title,xlabel="读取报告的患者加权比例（%）",ylabel="总体策略 CRPS（mmol/L，越低越好）",xticks=[0,25,50,75,100])
        ax.grid(axis="y",alpha=.2);ax.spines[["top","right"]].set_visible(False)
    fig.legend(*axs[0].get_legend_handles_labels(),loc="outside lower center",ncol=6,frameon=False)
    fig.savefig(OUT/"budget.png",dpi=175);plt.close(fig)
    sections=["# 读报告后血酮预测的评测体系与基线主指标",
      "研究问题限定为，过去 72 小时自然缺少血酮记录、随后独立电解质报告已回报时，对未来实测 BHB 的预测分布有多准。新验证以读后原尺度 CRPS 为唯一总体主终点，保留 B1–B5 衡量五种能力。当前两组成绩已查看，本补充属于事后复评。下次检验需在新患者揭盲前锁定终点、模型、筛选和比较规则。",
      "## 终点、参照与解释",
      md(["层级","主指标及方向","参照和支持指标"],[
       ["总体","自然缺测组读后 CRPS ↓，单位 mmol/L","预先同时比较直接 NCDSSM-NL、MTGP 和上轮保留版；外部比较为前两者。配列读后 MAE、RMSE、WIS、90% 覆盖率与平均宽度。"],
       ["B1 读前分布","自然缺测或全遮挡的读前 CRPS ↓","GraFITi、GRU-D、NCDSSM-NL，另列自然缺测与同人遮挡。按可见历史采样 0/1/2/≥3 次分层；A 与 B 的绝对 CRPS 分属不同人群。"],
       ["B2 报告更新","同窗读前 CRPS 减读后 CRPS ↑","保留读前、读后两列，对照 GRU-D、MTGP 和 NCDSSM-NL。读前较差的模型可以取得较大的降幅。"],
       ["B3 事前选择","旧协议训练中位数阈值下，相对同读取率随机的 CRPS 收益 ↑","EDDI、MTGP、CircuITS、旧规则、随机；相同冻结报告后端。新验证的关键预算预定为 50%，配列 0/25/50/75/100% 策略 CRPS 与预算曲线面积 ↓。"],
       ["B4 高值概率","BHB ≥ 3 mmol/L 的 Brier ↓","GRU-D、NCDSSM-NL 和训练发生率常数。配列 AUROC、平均精确率 AP、Brier skill 及高值终点数。排序、概率准确度分列。"],
       ["B5 联合分布","Na、Cl、碳酸氢盐与未来 log BHB 在既定训练尺度上的四维能量分数 ↓","CircuITS、MTGP、NCDSSM-NL。另用相同物理坐标计算每维联合负对数似然 njNLL 及平均边缘负对数似然 mNLL。"]]),
      "患者等权，每位患者内先平均同一终点的重复窗口，再平均终点。只使用预测时可见的化验与既定时间查询。读、盲两臂共享患者、窗口、报告回报时点和 BHB 终点。B3 仅模拟已生成报告的读取决策。B1–B5 的胜项数与各项点排名作描述。CRPS、Brier 和能量分数的依据见 [Gneiting 与 Raftery](https://stat.uw.edu/research/tech-reports/strictly-proper-scoring-rules-prediction-and-estimation-revised)。",
      "## 七个外部 baseline 的原任务及本研究对应指标",
      md(["模型","原论文代表性指标","在本研究中如何公平计分","原始来源"],[
       ["GRU-D","临床分类 AUROC","用同队列 BHB ≥ 3 的预测概率评 AUROC、AP 和 Brier；另评 B2、读后 CRPS。死亡分类分数属于原任务。","[Che 等](https://www.nature.com/articles/s41598-018-24271-9)"],
       ["GraFITi","不规则时序点预测 MSE","另存原点头反变换后的 MSE，与新版分布均值比较。概率指标用训练患者折外残差校准。","[Yalavarthi 等](https://www.ismll.uni-hildesheim.de/pub/pdfs/yalavarthi_aaai_2024.pdf)"],
       ["NCDSSM-NL","插补与预测 MSE 等，随原实验任务变化","直接模型为外部参照；同报后上下文比较 MSE、CRPS 和 Brier。新版读前使用冻结 NCDSSM-NL，因此直接对照衡量在该组件上的增量。","[Ansari 等](https://proceedings.mlr.press/v202/ansari23a/ansari23a.pdf)"],
       ["MTGP","编译器预测 MAE，学校成绩任务解释方差百分比","同报告读后比较 MAE、CRPS。显式协方差另支持 B5 和事前选报。","[Bonilla 等](https://papers.neurips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf)"],
       ["HealthArc","生理轨迹标准化 MAE；住院死亡用 Uno’s C","本地按论文复现的五化验版本。比较原点头的 BHB MAE、按训练 BHB 标准差缩放的 MAE；另报告折外残差校准后 CRPS。原论文多生理量与生存终点单列。","[Zhou 等](https://arxiv.org/abs/2611.39583)"],
       ["CircuITS","主表 njNLL、mNLL；附录另列能量分数、CRPS","同四个实测值比较联合及边缘 NLL，在原 B5 尺度比较能量分数；读后 BHB 另评分。","[Klötergens 等](https://arxiv.org/html/2604.27814v1)"],
       ["EDDI","按采集数量绘制误差或负对数似然曲线，比较信息曲线面积 AUIC","适配为固定读取预算下的策略 CRPS 曲线与面积。EDDI 只负责选报告，预测后端对各规则相同。","[Ma 等](https://arxiv.org/html/1809.11142)"]]),
      "原五个外部模型沿用各自冻结拟合；单种子基线保持其实际种子数，新版和 CircuITS 各自用三个种子。S1–S5 属于任务专用内部对照，selective 和上轮保留版属于版本对照。用共同病例和共同评分比较任务适配后的模型；每个方法的可评项目由其输出决定。",
      md(["对照","论文对应的 BHB 任务指标","开发组（新版 / 对照）","已用外层（新版 / 对照）"],native_rows),
      "## 冻结预测的同患者复评",
      "以下全部附加指标以自然缺测 B 组评分。开发组 25 人、28 个独立终点（5 个高值），已用外层 30 人、31 个独立终点（7 个高值）。训练人群参照把训练组 102 人的患者等权经验分布赋给所有验证窗口，同时给出高血酮常数风险。相对技能分数为 1 − 模型损失 / 训练人群参照在同一验证集上的损失。"]
    for sp,title in (("dev","开发组"),("outer","已用外层")):
        sections.append("### "+title)
        for header,keys in [(("模型","读后 CRPS ↓","MAE ↓","RMSE ↓","WIS ↓","90% 覆盖","90% 宽度 ↓¹","CRPS skill ↑"),("crps","mae","RMSE","wis","coverage90","width90","CRPSS")),
                         (("模型","Brier ↓","AUROC ↑","AP ↑","Brier skill ↑","njNLL ↓","mNLL ↓"),("brier","AUROC","AP","BrierSkill","njNLL","mNLL"))]:
            sections.append(md(header,[[name(k),*[f"{scores[sp,k,m]:.4f}" if (sp,k,m) in scores else "—" for m in keys]] for k in models]))
    sections.extend(["¹ 短区间应结合名义 90% 的覆盖率解释。MAE 取预测中位数，MSE 取原尺度预测均值，RMSE 在患者等权且已平均种子的 MSE 上开平方。sMAE 以自然缺测训练患者的 BHB 原尺度加权标准差归一。GraFITi 与 HealthArc 的 raw_MSE、raw_MAE 和 raw_sMAE 为未加残差校准的原点头；其余概率指标按校准分布计算。WIS 使用 50%、80%、90% 中央区间和中位数。AP 为加权阶梯式平均精确率。天然高值少，重抽样中缺少相应类别时按指标的可定义性计数，详见 valid_draws。",
      "B5 附加 NLL 将每种模型的四维联合密度都换回原始电解质及 BHB 物理单位，包含尺度和非线性变换的雅可比，再除以 4。mNLL 对四个单变量边缘作等权平均。其数值只在本表的共同单位下比较。上轮保留版的读后修正独立于冻结的读前联合输出，本表仅列该版本的读后指标。训练人群参照及经验残差分布不参与连续密度比较。",
      "## 预算相同的选报实验",
      "所有规则共用长训练模型读前和读后分布。每次患者重抽后按盲评分重排，以患者等权窗口质量达到预算，边界同分按预期比例分配。0% 和 100% 端点固定；曲线面积采用五个预算点的梯形积分，越低越好。该预算依赖整批盲评分排名。训练中位数阈值版本和实际读取率继续保存在原报告中。",
      "![固定预算下的总体策略误差](budget.png)",
      "## 如何报告结论",
      "以固定长训练版本对比，开发组读后 CRPS 领先全部六个可预测 BHB 的外部方法。已用外层领先其中五个，MTGP 的读后 CRPS 和 RMSE 均更低。两组相对直接 NCDSSM-NL 的读后 CRPS 配对区间均跨零。外层 CircuITS 的 njNLL 比新版低 0.2372 nats/维，患者配对 95% 区间为 0.0264 至 0.4980。外层 GRU-D 同时领先 Brier、AUROC 与 AP。这些结果限定了不同模型适合承担的预测任务。",
      "置信区间为同患者配对的 4,000 次整群重抽，条件于现有训练队列与冻结种子。原开发组与同院外层均已查看。预先指定的下一轮外部主要比较为读后 CRPS 对直接 NCDSSM-NL 和 MTGP 的两项患者配对差，两项同时获得正向证据才主张同时优于二者。单项确认性结论对该比较族使用 Holm 调整，内部保留版作增量参照。B1–B5、原生指标及稀疏度、时距分层列效应量与区间；现有区间均为探索性、未作多重校正。新的时间段或医院须患者互斥，冻结预处理、校准、种子、读取规则和报告队列后再揭盲。",
      "原始资料见[上轮预定协议与评分](https://github.com/ddddoki/EHR-WM-BHB/tree/1399ecbe329adbccf86cd4f52542772e6cf4bcfd/experiments/bhb_full_m1_m5_20261205)。scores.csv、paired.csv、budgets.csv 和 budget_area.csv 均为汇总数据。32 个已归档 CRPS 与 Brier 单元复核最大绝对偏差小于 0.00000004。"])
    (OUT/"评测体系与基线主指标.md").write_text("\n\n".join(sections)+"\n",encoding="utf8")
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir()) if p.name!="SHA256.json" and p.is_file()}
    (OUT/"SHA256.json").write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()

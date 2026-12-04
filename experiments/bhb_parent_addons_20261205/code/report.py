import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAME="bhb_parent_addons_20261205"
OUT=Path("现在的研究工作/实验结果")/NAME


def read(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))


if __name__=="__main__":
    scores={(r["split"],r["metric"],r["mode"]):float(r["value"]) for r in read("scores.csv")}
    pairs={(r["split"],r["metric"],r["mode"]):r for r in read("paired.csv")}
    audit=json.loads((OUT/"verification.json").read_bytes())
    gates={i:sum(run["branches"][str(i)]["gate"] for run in audit["runs"]) for i in range(1,6)}
    parts=["# 冻结主模型上的五个任务模块",
           "上一轮 S1、S2、S4、S5 分别沿用自己的紧凑模型，S3 使用自己的编码器和选报读出。上轮对照测得独立专用模型的表现。本轮每个专用版本均调用同一个冻结主模型，并单独打开对应任务的残差模块。主模型版本为 f00ed7114dddfcec39aa8f3a1c571d24d5fd5c14。",
           "S1 在主模型读前混合分布上调整位置与尺度。S2 根据已回报电解质相对预测的偏差调整条件血酮分布，B 任务读前分布固定。S3 在主模型选报分数上加入时距、稀疏度和原分数修正；输入全部在读报告前可得。S4 校准主模型本身的高血酮概率。S5 校准联合分布的电解质中心与三角协方差因子。五个模块分别训练、单独对照。",
           "沿用全部合格训练数据，B1 为 267 人、749 窗，B2–B5 为自然缺测 102 人、147 窗、104 个终点。开发组 B1 有 69 人，报告任务有 25 人、28 个终点；已用外层 B1 有 84 人，报告任务有 30 人、31 个终点。三个种子各自训练和评分；先对同一终点重复窗口取均值，再平均患者内各终点，并按患者等权。95% 区间来自 4,000 次配对患者重抽。两批评价患者均已用于此前的迭代。",
           "表中“始终开启”直接检验所加模块。“训练选择”按预先固定的规则决定每个种子是否启用：新增模块在三个训练折中至少两折改善，同时按患者权重汇总的改善为正。上游主模型读出在该选择过程中冻结；这些折用于评估新增模块的条件增益。"]
    rows=["| 队列 | 指标 | 冻结主模型 | 始终开启 | 始终开启较主模型改善 [95% 区间] | 训练选择 | 开启种子数 |","|---|---|---:|---:|---|---:|---:|"]
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axes=plt.subplots(1,5,figsize=(14,3.2),layout="constrained")
    for i,ax in enumerate(axes,1):
        for j,(sp,label) in enumerate((("dev","开发组"),("outer","已用外层"))):
            k=f"B{i}";p=pairs[sp,k,"always_on"]
            diff,lo,hi=[float(p[x]) for x in ("value","lo","hi")]
            parent,addon,locked=[scores[sp,k,m] for m in ("parent","always_on","train_selected")]
            rows.append(f"| {label} | {k} | {parent:.5f} | {addon:.5f} | {diff:+.5f} [{lo:+.5f}, {hi:+.5f}] | {locked:.5f} | {gates[i]}/3 |")
            color=("#176973","#a4552a")[j]
            ax.plot([lo,hi],[1-j,1-j],color=color);ax.scatter(diff,1-j,color=color,s=26,zorder=3)
        ax.axvline(0,color="#606870",ls="--",lw=1);ax.set_title(f"B{i}");ax.set_ylim(-.55,1.55)
        ax.set_yticks([1,0],["开发组","已用外层"] if i==1 else ["",""]);ax.spines[["right","left","top"]].set_visible(False)
        ax.locator_params(axis="x",nbins=3);ax.tick_params(axis="y",length=0)
    fig.suptitle("单独开启任务模块，相对同一冻结主模型的改善")
    fig.supxlabel("正值表示改善。横线为患者配对 95% 区间，各图按自身指标使用独立横轴。",fontsize=9)
    fig.savefig(OUT/"模块配对改善.png",dpi=155);plt.close(fig)
    parts.append("\n".join(rows))
    parts.append("逐项始终开启时，S1 与 S2 在两组的点估计均退步，S3 与 S4 在开发组改善、已用外层退步。S5 在两组均小幅改善，患者配对区间均跨零。按训练折的预定规则，S1、S2、S3、S5 三个种子均回退到主模型，S4 在两个种子上启用。该 S4 方案的外层 Brier 为 0.15740，主模型为 0.15576。训练折筛选仍可能在评价患者上损失精度。")
    parts.extend(["![五个任务模块的配对增益](模块配对改善.png)",
                  "B1、B4、B5 越低越好，B2、B3 越高越好。B3 固定主模型的报告后端，另在严格 50% 读取预算下计分。S2 另存读后绝对 CRPS。scores.csv 和 paired.csv 含这两项支持指标和原始阈值下的读取率（读取率仅列入 scores.csv）。seeds.csv 含逐种子结果。",
                  f"零强度时对两个分区、三个种子的相关逐窗输出进行核验，最大绝对差 {audit['zero_strength_max_error']:.3g}。冻结主模型的 {audit['parent_scores_checked']} 个队列指标与既有归档复算最大误差 {audit['max_error']:.3g}。冻结父模型和新增权重哈希、三折增益和启用记录见 verification.json。"])
    (OUT/"实验报告.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")

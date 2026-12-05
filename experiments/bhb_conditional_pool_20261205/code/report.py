"""Render aggregate comparisons from the fixed protocol and verified patient bootstrap draws."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path("现在的研究工作/实验结果")/Path(__file__).resolve().parent.name
METRICS=("read_crps","B1","B2","B3","B4","B5")
LABELS=("读后 CRPS ↓","B1 读前 CRPS ↓","B2 读报收益 ↑","B3 选报收益 ↑","B4 Brier ↓","B5 联合能量 ↓")
MODELS={"parent":"原主模型","previous_stage5":"早期五阶段","previous_robust":"上一轮修订",
        "M1":"仅 M1","M2":"M1 + M2","M2_M4":"加入 M4","joint_parent_policy":"加入 M5、沿用原选报",
        "revised":"完整新版"}
controls=("GRU-D","NCDSSM-NL","MTGP","GraFITi","HealthArc","CircuITS","EDDI")


def table(file):
    with (OUT/file).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))


def main():
    points={(r["split"],r["model"],r["metric"]):float(r["value"]) for r in table("scores.csv")}
    paired={(r["split"],r["model"],r["control"],r["metric"]):r for r in table("paired.csv")}
    check=json.loads((OUT/"verification.json").read_bytes())
    split_names=(("dev","开发组"),("outer","已用外层"))
    parts=["# 稀疏电子病历血酮预测 · 校准电解质时保护血酮后验",
           "三个固定种子分别在相同患者上评分。A 训练组 267 名患者、749 个不同窗口，包含同一窗口的多种遮挡视图。B 训练组 102 名患者、147 个自然缺失窗口。开发组 A、B 分别为 69、25 人，已用外层分别为 84、30 人。病例先按终点、再按患者归并，患者等权。两个验证队列历次均已查看，本次是回顾性复评。",
           "M1 将原读前分布的 80% 与 20% 折外血酮残差分布合并。M2 按报告距预测终点的时间调整报告更新强度。M4 允许四个分支在高血酮阈值附近学习不同的更新幅度，训练兼顾读后 CRPS、Brier 及训练折间表现。M5 在不影响血酮后验的电解质方向上校准位置、尺度和相关性。M3 把原选报策略和一个用训练折外实测收益学习的排序器按 65% 和 35% 合并。",
           "表中按 M1、M2、M4、M5、M3 的顺序累计启用模块。B1 使用任务 A 的遮挡窗口，B2 是任务 B 同一患者读前与读后 CRPS 的差。B3 用训练阈值定预算，外部选报策略都在完整新版后端上重算。精确读取 50% 的结果单独列在 scores.csv 的 B3_50 中。空格表示该方法缺少对应输出。"]
    def val(sp,m,k):
        v=points.get((sp,m,k))
        return f"{v:.5f}" if v is not None else "—"
    for split,title in split_names:
        lines=["| 模型 | "+" | ".join(LABELS)+" |","|"+"---|"*7]
        for m in (*MODELS,*controls):
            lines.append("| "+MODELS.get(m,m)+" | "+" | ".join(val(split,m,k) for k in METRICS)+" |")
        parts.extend(["## "+title,"\n".join(lines)])
    parts.append("## 各模块的实际增量")
    steps=(("M1 读前分布","M1","parent","B1"),("M2 读后 CRPS","M2","M1","read_crps"),
           ("M4 读后 CRPS","M2_M4","M2","read_crps"),("M4 Brier","M2_M4","M2","B4"),
           ("M5 联合能量","joint_parent_policy","M2_M4","B5"),
           ("M3 选报收益","revised","joint_parent_policy","B3"),
           ("M3 精确 50% 预算","revised","joint_parent_policy","B3_50"))
    lines=["| 新增模块与指标 | 开发组改善 [95% 区间] | 已用外层改善 [95% 区间] |","|---|---|---|"]
    for name,m,c,k in steps:
        cells=[]
        for sp,_ in split_names:
            r=paired[sp,m,c,k]
            cells.append(f"{float(r['value']):+.5f} [{float(r['lo']):+.5f}, {float(r['hi']):+.5f}]")
        lines.append("| "+name+" | "+" | ".join(cells)+" |")
    parts.append("\n".join(lines))
    maxerr=max(s["post_invariance_max_error"] for s in check["seeds"])
    parts.append(f"M5 前后三个种子、两个验证队列所有输出行的读后分支权重、对数均值和标准差，最大绝对差为 {maxerr:.2e}。B3 策略比较在同一个后端进行。复算的 {check['parent_and_previous_cells']} 个历史指标最大差为 {check['max_error']:.2e}。")
    parts.append("## 结果解读")
    parts.append("相对上一轮，完整新版读后 CRPS 在开发组从 0.87087 降至 0.85809，在已用外层从 1.10143 升至 1.11040，两组的配对区间都跨零。M1 的读前分布修订在两组均提高了 CRPS。M5 在本轮同一后端内降低了两组能量分数，并保护了血酮更新，但完整新版 B5 在两组仍落后于上一轮。原主模型继续作为主参照。")
    parts.append("使用训练阈值时，M3 使开发组和外层实际读取率分别从 15.1% 升到 26.7%、从 27.0% 升到 38.5%。外层 B3 的同后端改善为 0.01768，开发组为 −0.01222。固定 50% 预算后，两组改善分别为 0.00039 和 0.00069。这组数据尚不足以认定新版在相同预算下排得更准。")
    parts.append("配对差值为正表示改善。各指标区间基于 4,000 次患者配对重抽，次要指标报告单项区间。两项预设读后 CRPS 对照在队列内进行 Holm 校正，数值见 primary.csv。")
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axs=plt.subplots(1,6,figsize=(15,3.35),layout="constrained")
    for i,(k,l,ax) in enumerate(zip(METRICS,LABELS,axs)):
        ax.axvline(0,ls="--",lw=.8,color="#666666")
        for y,(sp,c) in enumerate((("outer","#a85428"),("dev","#1d6e76"))):
            r=paired[sp,"revised","previous_robust",k]
            v,lo,hi=[float(r[x]) for x in ("value","lo","hi")]
            ax.plot([lo,hi],[y,y],color=c)
            ax.scatter(v,y,s=26,color=c,zorder=3)
        ax.set_title(l[:-2],fontsize=10);ax.set_ylim(-.5,1.5)
        ax.set_yticks([1,0],["开发组","已用外层"] if i==0 else ["",""])
        ax.locator_params(axis="x",nbins=4)
    fig.suptitle("新版相对上一轮修订的患者配对改善")
    fig.supxlabel("正值表示改善。线段为 95% 区间，各指标使用独立横轴。",fontsize=9)
    fig.savefig(OUT/"配对改善.png",dpi=150)
    plt.close(fig)
    parts.append("![相对上一轮的配对改善](配对改善.png)")
    (OUT/"实验报告.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")


if __name__=="__main__":main()

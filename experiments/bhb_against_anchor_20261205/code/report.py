"""Public aggregate report for the two prespecified baseline gaps."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path("现在的研究工作/实验结果")/Path(__file__).resolve().parent.name


def read(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))


def main():
    g={(r["split"],r["metric"],r["model"]):r for r in read("baseline_gaps.csv")}
    pts={(r["split"],r["model"],r["metric"]):float(r["value"]) for r in read("scores.csv")}
    audit=json.loads((OUT/"verification.json").read_bytes())
    names={"anchor":"保留的 anchor","previous_candidate":"上一轮完整候选","M1":"本轮 M1","M2":"本轮 M1 + M2",
           "M4_fixed":"另加固定 50% 分支交换","revised":"本轮完整候选"}
    groups=(("dev","开发组"),("outer","已用外层"))
    metrics=(("read_crps","读后 CRPS","MTGP"),("B4","高血酮 Brier","GRU-D"))
    parts=["# 保留 anchor 后的读前校准、报告更新和高血酮风险实验",
           "anchor 使用原主模型与上一轮冻结的 M5，M3 选报策略沿用原设置。本轮只训练 M1、M2、M4。以原外层第 0 折训练数据拟合，开发组和已用外层分别评分。自然缺失验证患者分别为 25 和 30 人。三个种子先分别评分，再平均。每例竞争模型使用相同的患者和终点权重。",
           "## 两项预设比较",
           "差距等于模型分数减去指定基线分数，负值表示模型领先。缩小量等于 anchor 的差距减去候选差距，正值表示向有利方向变化。区间来自相同的 4,000 次患者配对重抽。"]
    lines=["| 队列 | 指标与基线 | 基线 | anchor | 新版 | anchor 差距 | 新版差距 [95% 区间] | 缩小量 [95% 区间] |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for sp,title in groups:
        for k,tag,base in metrics:
            a=g[sp,k,"anchor"];v=g[sp,k,"revised"]
            line=[title,tag+" / "+base,*[f"{float(x):.5f}" for x in (v["baseline_score"],a["model_score"],v["model_score"])],
                  f"{float(a['gap_value']):+.5f}"]
            for prefix in ("gap","reduction"):
                line.append(f"{float(v[prefix+'_value']):+.5f} [{float(v[prefix+'_lo']):+.5f}, {float(v[prefix+'_hi']):+.5f}]")
            lines.append("| "+" | ".join(line)+" |")
    parts.append("\n".join(lines))
    parts.extend(["## M4 上限诊断","用上一轮完全相同的折外预测、训练患者权重、正则和优化区间重算。梯度是对两个权重分别求导，负值表示继续增大对应权重仍会降低目标。另用较大的读出器训练集重算一次，复用历史折外骨干输出。该敏感性试验同时改变了拟合人数和读出器训练日程。"])
    diag=["|种子|原目标 0 / 0.65 / 1|0.65 处梯度，低 / 高不确定性|原折外最优权重|较大读出器代理的最优权重|","|---|---|---|---|---|"]
    for s in audit["seeds"]:
        old=s["old_gate_diagnostic"];large=s["old_gate_larger_proxy"]
        obj=" / ".join(f"{r['objective']:.5f}" for r in old["grid"] if r["weight"] in (0,.65,1))
        grad=" / ".join(f"{x:+.5f}" for x in old["at_cap_derivatives"]["total"])
        coeff=lambda x:" / ".join(f"{v:.3f}" for v in x["weights"])
        diag.append(f"| {s['seed']} | {obj} | {grad} | {coeff(old)} | {coeff(large)} |")
    parts.append("\n".join(diag))
    parts.append("原来每个读出器只用 13–20 名患者拟合，再以其结果估计新专家的价值。改成 67–69 人、使用接近部署阶段的拟合日程后，同一套旧门控的六个系数均低于 0.65。旧结果对读出器的拟合方式敏感，不能把 0.65 解释成普适的患者权重。")
    parts.extend(["## 各模块",
           "M1 保留 anchor 的两个既有读前分布，按历史采样是否稀疏学习混合比例，并向原来的 50% 收缩。用 267 名训练患者、749 个窗口的 841 个合格视图拟合，组件代理与权重使用患者分折。M1 只改变任务 A 的读前评分。",
           "M2 用全部 102 名自然缺失训练患者的 147 个窗口学习两种强度，一种控制电解质报告区分四个血酮分支的程度，另一种控制分支内血酮对化验偏离预期的响应。历史碳酸氢根的新鲜度可调整两项强度。M4 在相对的分支间对称交换概率质量，保持读前血酮和面板的边缘概率。只用折外 Brier 学习交换比例，按患者自助重抽的第 20 百分位向零收缩。风险是同一读后连续分布中血酮达到或超过 3 mmol/L 的概率。"])
    for s in audit["seeds"]:
        v=s["M4"];p=s["M1"]["left_richer_sparse"]
        parts.append(f"- 种子 {s['seed']} 的 M1 历史读出比例为 {p[0]:.3f}（历史较丰富）、{p[1]:.3f}（稀疏）。M4 的无边界点估计为 {v['unconstrained']:.3f}，实际交换比例为 {v['fraction']:.3f}。")
    cols=("read_crps","B1","B2","B3","B3_50","B4","B5")
    for sp,title in groups:
        lines=["|模型|读后 CRPS ↓|B1 ↓|B2 ↑|B3 ↑|B3 精确 50% ↑|B4 ↓|B5 ↓|","|"+"---|"*8]
        for m in (*names,"GRU-D","NCDSSM-NL","MTGP","GraFITi","HealthArc","CircuITS","EDDI"):
            vals=[f"{pts[sp,m,k]:.5f}" if (sp,m,k) in pts else "—" for k in cols]
            lines.append("| "+" | ".join((names.get(m,m),*vals))+" |")
        parts+=["## "+title,"\n".join(lines)]
    parts.append("## 版本结论")
    parts.append("继续保留 anchor。本轮候选在已用外层相对上一次未保留候选改善了读后 CRPS 和 Brier，但比 anchor 分别高 0.00574 和 0.00087。外层的两项基线差距都扩大了。开发组两项点估计仍领先相应基线。M1 的读前分数在开发组改善、外层退步。M4 对新交换机制的无约束点估计在三个种子上都为负，实际采用比例均为零，因此本轮 M4 对读后分数的增量为零。")
    err=max(s["max_M5_error"] for s in audit["seeds"])
    parts.append(f"核对了三个种子的六个权重文件。冻结 M5 前后对应血酮后验参数的最大绝对差为 {err:.2e}，复算 {audit['parent_and_previous_cells']} 个归档指标的最大误差为 {audit['max_error']:.2e}。两项候选与基线的检验按队列进行 Holm 校正。两个验证队列此前都参与过方案讨论，本轮属于回顾性复评。")
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.4),layout="constrained")
    for ax,(k,tag,base) in zip(axes,metrics):
        for y,(sp,title) in enumerate(groups):
            v=g[sp,k,"revised"];lo,mid,hi=(float(v["reduction_"+z]) for z in ("lo","value","hi"))
            ax.plot([lo,hi],[1-y,1-y],lw=2,color="#296674")
            ax.scatter(mid,1-y,s=35,color="#15454e")
        ax.set_title(tag+" 对 "+base);ax.axvline(0,color="#666666",ls="--",lw=.8)
        ax.set_yticks([1,0],[x[1] for x in groups]);ax.set_ylim(-.5,1.5)
    fig.suptitle("相对 anchor 的基线差距变化")
    fig.supxlabel("正值表示改善，线段为 95% 患者配对区间",fontsize=9)
    fig.savefig(OUT/"两项基线差距.png",dpi=160);plt.close(fig)
    parts.append("![两项基线差距](两项基线差距.png)")
    (OUT/"实验报告.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")


if __name__=="__main__":
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    main()

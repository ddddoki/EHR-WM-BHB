"""Generate an aggregate report and paired comparison figure from the frozen replay."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path("现在的研究工作/实验结果")/Path(__file__).resolve().parent.name
METRICS=("read_crps","B1","B2","B3","B3_50","B4","B5")
LABELS=("读后 CRPS ↓","B1 读前 ↓","B2 读报收益 ↑","B3 训练阈值 ↑","B3 精确 50% ↑","B4 Brier ↓","B5 联合能量 ↓")
MODELS={"parent":"冻结原主模型","previous_stage5":"早期五阶段","previous_robust":"早期双机制修订","last_round":"上一轮完整模型",
        "anchor":"原主模型 + 冻结 M5","M2":"新 M2","M2_M4":"新 M2 + M4","joint_parent_policy":"加入冻结 M5、沿用原选报",
        "last_policy_here":"同一后端、沿用上一轮选报","fixed_policy":"同一后端、固定候选选报","revised":"完整新版"}
EXTERNAL=("GRU-D","NCDSSM-NL","MTGP","GraFITi","HealthArc","CircuITS","EDDI")


def rows(f):
    with (OUT/f).open(encoding="utf-8-sig") as stream:return list(csv.DictReader(stream))


def main():
    pts={(r["split"],r["model"],r["metric"]):float(r["value"]) for r in rows("scores.csv")}
    paired={(r["split"],r["model"],r["control"],r["metric"]):r for r in rows("paired.csv")}
    audit=json.loads((OUT/"verification.json").read_bytes())
    splits=(("dev","开发组"),("outer","已用外层"))
    parts=["# 稀疏 EHR 血酮实验 · 从额外遮挡窗口学习报告响应",
           "读前分布恢复到冻结主模型。上一轮按种子训练的 M5 原样加载，并检验启用前后同一份报告的血酮后验。M2 在原有报告响应旁增加一条从折外数据学习的响应，使用样本距终点的时间以及两条电解质方向。M4 使用训练患者折外预测拟合两端权重，按读前高血酮风险的不确定程度插值。两种响应共享报告分布与读前血酮分布，Brier 取自同一个读后分布。",
           "报告响应使用 147 个自然缺失窗口和 66 个人工遮挡窗口，合计 124 名不同患者、138 个不同终点。同一患者的自然与遮挡样本属于同一折。风险融合和选报只用 102 名自然缺失训练患者。原读前模型历史训练使用 267 名患者、749 个窗口。本轮在原开发组和已用外层复评，自然报告任务分别为 25 和 30 名患者。患者、终点、窗口分层加权，三个种子先分别评分，再求均值。",
           "M3 在看报告前用模拟报告估计原始血酮单位上的 CRPS 改善和阈值概率的变化。训练折内按精确 50% 预算选择强度，并列出事先固定的候选。各个外部选报策略均在新版血酮预测后端重算。B3 训练阈值对应的实际读取率可以变化，精确 50% 一列保持相同预算。"]
    def val(s,m,k):
        return f"{pts[s,m,k]:.5f}" if (s,m,k) in pts else "—"
    for sp,title in splits:
        lines=["| 模型 | "+" | ".join(LABELS)+" |","|"+"---|"*8]
        for m in (*MODELS,*EXTERNAL):
            lines.append("| "+MODELS.get(m,m)+" | "+" | ".join(val(sp,m,k) for k in METRICS)+" |")
        parts.extend(["## "+title,"\n".join(lines)])
    parts.append("## 配对变化")
    steps=(("恢复原读前校准","revised","last_round","B1"),("M2 的读后 CRPS","M2","parent","read_crps"),
           ("M4 的读后 CRPS","M2_M4","M2","read_crps"),("M4 的 Brier","M2_M4","M2","B4"),
           ("M5 的联合能量","joint_parent_policy","M2_M4","B5"),
           ("新版相对上一轮选报，同后端、相同 50% 预算","revised","last_policy_here","B3_50"),
           ("新版相对上一轮完整模型的读后 CRPS","revised","last_round","read_crps"),
           ("新版相对冻结原模型的读后 CRPS","revised","parent","read_crps"))
    lines=["| 检验 | 开发组改善 [95% 区间] | 已用外层改善 [95% 区间] |","|---|---|---|"]
    for title,m,c,k in steps:
        values=[]
        for sp,_ in splits:
            r=paired[sp,m,c,k]
            values.append(f"{float(r['value']):+.5f} [{float(r['lo']):+.5f}, {float(r['hi']):+.5f}]")
        lines.append("| "+title+" | "+" | ".join(values)+" |")
    parts.append("\n".join(lines))
    parts.append("## 本轮保留版本")
    parts.append("保留表中的“原主模型 + 冻结 M5”（anchor）。三颗种子逐一加载各自原主模型和上一轮 M5 的校准系数。A、报告前后血酮分布、高血酮概率和选报策略均沿用原主模型。B5 在开发组由 1.05488 降到 1.04917，在已用外层由 1.18245 降到 1.17999。外层改善的患者配对 95% 区间为 −0.00207 至 0.00709。保留版本的逐种子权重校验值见 retained.json。")
    parts.append("完整候选在外层的读后 CRPS 为 1.12422，启用新 M2 但固定 35% 响应占比时为 1.11299，保留版为 1.10456。三个种子都将 M4 的两端系数拟合到了 0.65 上限。新增的人工遮挡训练样本与新响应公式在这轮共同改变，数据不能单独归因到样本或公式。固定候选 M3 在同一后端、精确 50% 预算下比原策略在开发组和外层分别高 0.00173 和 0.01211，训练折筛选均未通过。")
    manifest={"model":"parent_plus_frozen_M5","scores_row":"anchor","chosen_after_replay":True,
              "parent":"bhb_six_revision_20261205/main","panel_calibration":"bhb_conditional_pool_20261205/M5",
              "task_A":"parent mainA", "policy":"parent main policy", "task_B":"train_response.py level 1",
              "checkpoints":[]}
    for row in audit["seeds"]:
        seed=row["seed"]
        pc=json.loads((Path("tmp/bhb_six_revision_20261205")/f"{seed}-done.json").read_bytes())
        manifest["checkpoints"].append({"seed":seed,"parent_file":f"bhb_six_revision_20261205/{seed}-freeze.pt",
              "parent_sha256":pc["fit_sha256"],"panel_file":f"bhb_conditional_pool_20261205/{seed}-pool.pt",
              "panel_sha256":row["stage5_source_sha256"],"panel_state_key":"report/calibration"})
    (OUT/"retained.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    parts.append("## 训练和核对")
    for s in audit["seeds"]:
        a,b=s["weights_low_high_uncertainty"]
        parts.append(f"- 种子 {s['seed']} 的低、高阈值不确定性混合权重为 {a:.4f}、{b:.4f}，训练选定的选报强度为 {s['policy_strength']:.2f}。")
    peak=max(s["post_invariance_max_error"] for s in audit["seeds"])
    parts.append(f"开发组与外层共复现 {audit['parent_and_previous_cells']} 个历史指标，最大差为 {audit['max_error']:.2e}。冻结 M5 前后后验参数的最大绝对差为 {peak:.2e}。配对区间来自 4,000 次患者重抽，正值表示改善。两项主要读后 CRPS 检验按队列做 Holm 校正。两个队列都参与过历次设计讨论，结果属于探索性复评。")
    fig,axes=plt.subplots(1,6,figsize=(14,3.3),layout="constrained")
    for m,ax in zip(("read_crps","B1","B2","B3_50","B4","B5"),axes):
        ax.axvline(0,color="#777",lw=.8,ls="--")
        for y,(sp,c) in enumerate((("outer","#ae592c"),("dev","#17676c"))):
            r=paired[sp,"revised","last_round",m];v,lo,hi=[float(r[x]) for x in ("value","lo","hi")]
            ax.plot([lo,hi],[y,y],color=c);ax.scatter(v,y,s=26,color=c)
        ax.set_title({"read_crps":"读后 CRPS","B3_50":"B3 精确 50%","B5":"B5 联合能量"}.get(m,m),fontsize=10)
        ax.set_yticks([1,0],["开发组","已用外层"] if ax==axes[0] else ["",""])
        ax.set_ylim(-.5,1.5);ax.locator_params(axis="x",nbins=4)
    fig.suptitle("完整新版相对上一轮的患者配对改善")
    fig.supxlabel("正值表示改善，各横轴独立。线段为患者配对 95% 区间。",fontsize=9)
    fig.savefig(OUT/"配对改善.png",dpi=150);plt.close(fig)
    parts.append("![完整模型比较](配对改善.png)")
    (OUT/"实验报告.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")


if __name__=="__main__":
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    main()

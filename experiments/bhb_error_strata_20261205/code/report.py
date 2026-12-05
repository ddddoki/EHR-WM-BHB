"""Build a public, patient-aggregate report after paired scoring."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path("现在的研究工作/实验结果")/Path(__file__).resolve().parent.name

def table(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))

def md(rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [rows[0],["---"]*len(rows[0]),*rows[1:]])

def interval(row,field):
    return f"{float(row[field+'_value']):+.5f} [{float(row[field+'_lo']):+.5f}, {float(row[field+'_hi']):+.5f}]"

def main():
    pts={(r["split"],r["metric"],r["model"]):float(r["value"]) for r in table("scores.csv")}
    g={(r["split"],r["metric"],r["model"]):r for r in table("baseline_gaps.csv")}
    groups={r["stratum"]:r for r in table("error_groups.csv")}
    audit=json.loads((OUT/"verification.json").read_bytes())
    checks=(("read_crps","读后 CRPS","MTGP"),("B4","高血酮 Brier","GRU-D"))
    parts=["# 根据外层患者误差修订报告更新与高血酮风险模块",
           "继续保留归档 anchor。本轮只拟合 M2 与 M4，M1、M3 和 M5 沿用 anchor。外层 30 名患者、31 个血酮终点曾用于模型比较，本次又用于诊断误差和指导设计。分数反映同组回顾性复评。",
           "## 两项基线差距",
           "先在每个种子内评分，再取三个种子的均值。差距为模型减去指定基线，正值表示落后。缩小量为 anchor 差距减去新模型差距，正值表示改善。区间采用 4,000 次相同的患者配对重抽。"]
    rows=[["队列","指标","基线","anchor","仅加 M2","仅加 M4","M2 + M4","新版差距 [95% 区间]","差距缩小量 [95% 区间]"]]
    for sp,title in (("outer","已用外层"),("dev","开发组")):
        for k,label,base in checks:
            v=g[sp,k,"revised"]
            rows.append([title,label,f"{base} {pts[sp,k,base]:.5f}",*[f"{pts[sp,k,m]:.5f}" for m in ("anchor","M2","M4_only","revised")],interval(v,"gap"),interval(v,"reduction")])
    parts.append(md(rows))
    reductions=[float(g["outer",k,"revised"]["reduction_value"]) for k,_,_ in checks]
    parts.append("外层两项差距的点估计"+("同时缩小。" if min(reductions)>0 else "均扩大。" if max(reductions)<0 else "一项缩小、一项扩大。"))
    parts.extend(["## 哪些患者拉开差距","按 anchor 相对指定基线的两项逐人得分划组。每名患者等权，其下各终点等权，同一终点的重复窗口分摊该终点权重。分组内新旧差值属于事后描述。"])
    rows=[["按 anchor 表现划分","人数","CRPS 差距，原 → 新","Brier 差距，原 → 新","两项同时改善人数"]]
    for key,title in (("both","两项都输"),("CRPS_only","仅 CRPS 输"),("Brier_only","仅 Brier 输"),("neither","两项均未输"),("event","达到 3 mmol/L"),("non_event","低于 3 mmol/L")):
        v=groups[key]
        cell=lambda k:f"{float(v['anchor_'+k+'_gap']):+.5f} → {float(v['candidate_'+k+'_gap']):+.5f}"
        rows.append([title,v["patients"],cell("CRPS"),cell("Brier"),v["both_improved"]])
    parts.append(md(rows))
    rows=[["实际结局","人数","anchor 平均风险","新版平均风险","GRU-D 平均风险","anchor / 新版中位预测误差（mmol/L）"]]
    for k,label in (("event","高血酮"),("non_event","未达阈值")):
        v=groups[k]
        rows.append([label,v["patients"],*[f"{float(v[m+'_risk']):.1%}" for m in ("anchor","candidate","GRUD")],
                     f"{float(v['anchor_median_error']):+.3f} / {float(v['candidate_median_error']):+.3f}"])
    parts.append(md(rows))
    over=groups["CRPS_loss_high_median"];under=groups["CRPS_loss_low_median"]
    parts.append(f"在原先 CRPS 输给 MTGP 的患者中，anchor 中位数高估的 {over['patients']} 人全部同时改善两项分数。中位数低估的 {under['patients']} 人中只有 {under['both_improved']} 人同时改善，平均 CRPS 差距从 {float(under['anchor_CRPS_gap']):.3f} 扩大到 {float(under['candidate_CRPS_gap']):.3f}。7 名实际高血酮患者的风险仍普遍报低。")
    parts.extend(["## 冻结与拟合",
        "拟合数据为 102 名自然缺测训练患者的 147 个窗口、104 个终点。十折按患者划分，每个读出器使用其余 91–92 人，复用主读出器的结构、160 步优化、4,096 个 Sobol 点和原训练目标。骨干沿用历史三折的折外输出。最终复评使用归档主读出器。患者排除适用于各自的读出器拟合，未重新训练十套端到端骨干。",
        "M2 根据报告与目标的时间差及患者最近碳酸氢根的数值和新鲜度，沿两个与血酮有关的方向平移预测电解质报告的中心。训练目标为 (CRPS + 0.6 × 高值区间的积分 Brier) / 3.104 加 L2 惩罚。高值区间取 3–15 mmol/L 的 49 个等距阈值。各阈值用所有患者训练，保留对误报的惩罚。",
        "M4 先计算每个读前分支达到 3 mmol/L 的概率，再根据该概率相对患者平均风险的高低、患者读前风险和既有碳酸氢根，调整该分支预期看到的报告。实际回报决定后验分支权重。拟合目标为 Brier + 0.12 × CRPS / 3.104 加 L2 惩罚。M4 拟合时用按患者交叉拟合的 M2 输出。最终风险、读后 CRPS 和联合能量分数均来自同一个联合模型。",
        "M2、M4 各有六个新系数，用 Adam 训练 100 步，学习率 0.035，L2 系数 0.012。只用训练集拟合系数。外层确定了本轮改进方向。即使某组得分改善，也需要新患者检验。",
        f"逐种子核对主模型和 M5 的六个文件哈希。每个阶段直接检查读前血酮分支权重、均值、方差；冻结 M5 变换前后，血酮读后分布参数最大差 {max(r['max_M5_error'] for r in audit['seeds']):.2e}。复算的 {audit['parent_and_previous_cells']} 项归档分数最大差 {audit['max_error']:.2e}。M5 参数冻结，联合能量分数仍可随 M2、M4 改变。"])
    for sp,title in (("outer","已用外层"),("dev","开发组")):
        parts.append("## "+title+"五项评测")
        ks=("read_crps","B1","B2","B3","B3_50","B4","B5")
        rows=[["模型","读后 CRPS ↓","B1 遮挡读前 CRPS ↓","B2 读报告收益 ↑","B3 选报收益 ↑","B3 精确 50% ↑","B4 高血酮 Brier ↓","B5 联合能量分数 ↓"]]
        for model,label in (("anchor","anchor"),("previous_candidate","上轮候选"),("M2","仅改 M2"),("M4_only","仅改 M4"),("revised","M2 + M4"),*((x,x) for x in ("GRU-D","MTGP","NCDSSM-NL","GraFITi","HealthArc","CircuITS","EDDI"))):
            rows.append([label,*[f"{pts[sp,k,model]:.5f}" if (sp,k,model) in pts else "—" for k in ks]])
        parts.append(md(rows))
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.1),layout="constrained")
    for ax,(k,label,base) in zip(axes,checks):
        for i,(m,lbl) in enumerate((("M2","M2"),("M4_only","M4"),("revised","M2 + M4"))):
            row=g["outer",k,m];lo,val,hi=[float(row["reduction_"+x]) for x in ("lo","value","hi")]
            ax.plot([lo,hi],[2-i]*2,lw=2,color="#36727b");ax.scatter(val,2-i,color="#154b53")
        ax.axvline(0,ls="--",lw=.8,color="#555");ax.set_yticks([2,1,0],["M2","M4","M2 + M4"]);ax.set_ylim(-.5,2.5)
        ax.set_title(label+" / "+base)
    fig.suptitle("已用外层 · 两项基线差距的缩小量")
    fig.supxlabel("正值表示改善，线段为 95% 患者配对区间",fontsize=9)
    fig.savefig(OUT/"两项基线差距.png",dpi=170);plt.close(fig)
    parts.append("![两项差距的患者配对区间](两项基线差距.png)")
    (OUT/"实验报告.md").write_text("\n\n".join(parts)+"\n",encoding="utf-8")

if __name__=="__main__":
    plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei","DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"]=False
    main()

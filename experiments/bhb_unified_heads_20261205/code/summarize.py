"""Write aggregate, retrospective cohort comparisons only."""
import csv
import json
from pathlib import Path
def report(out,names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei","DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"]=False
    def read(file):
        with (out/file).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
    pts={(r["split"],r["model"],r["metric"]):float(r["value"]) for r in read("scores.csv")}
    pair={(r["split"],r["model"],r["control"],r["metric"]):r for r in read("paired.csv")}
    aud=json.loads((out/"verification.json").read_bytes())
    def val(sp,m,k):return f"{pts[sp,m,k]:.5f}" if (sp,m,k) in pts else "—"
    def md(rows):return "\n".join("| "+" | ".join(row)+" |" for row in [rows[0],["---"]*len(rows[0]),*rows[1:]])
    parts=["# 统一 M1 与四个增量模块的三种子完整实验",
        "主表分别比较归档原主模型、保留的 anchor、上轮候选、新版各阶段、全部模块、训练折选择的版本，以及七种已拟合的外部方法。总体终点为自然缺测报告窗的读后 CRPS。开发报告组 25 人、28 个终点，已用外层 30 人、31 个终点。两个队列此前均用于研究决策，本轮为回顾性复评。",
        "训练用 590 名患者的 6,090 个历史窗口预训练。A 任务为 267 人、749 个不同窗口、841 个视图；B 任务为 102 人、147 窗、104 个终点。先按患者分十折，每个报告读出器用 91–92 名其他患者拟合，最终使用全训练集。新适配器按折预训练。继承的主干及原始预测使用已有的三折患者折外记录，十折估计条件于这些主干。",
        "统一 M1 用旧 A 读前分布作为起点。相同患者、窗口、目标、遮挡条件的 B 行逐一对应 A 行。CDF 单调校准强度在训练内取 0、0.25 或 0.5，一个标准误内选较小值。默认读出在旧 B 先验与 M1 之间对齐分位。新 M2、M4 通过归一化报告似然更新同一分布；M5 对完整报告的非信息方向使用条件单调样条；M3 在冻结后端上拟合模拟价值与真实收益之差。M3 在默认和完整两个后端分别训练。只用训练患者标签选择各自种子的保守版。"]
    met=["read_crps","B1","B2","B3","B3_50","B4","B5"]
    for sp,title in (("outer","已用外层"),("dev","开发组")):
        parts.append("## "+title)
        rows=[["模型","读后 CRPS ↓","B1 ↓","B2 ↑","B3 ↑","精确 50% ↑","B4 ↓","B5 ↓"]]
        for m in ("parent","anchor","last","bridge","M2","bridge_M3","M4","M5","linear2","linear4","linear5","M24","M245","M245_M3","selected","GRU-D","MTGP","NCDSSM-NL","GraFITi","HealthArc","CircuITS","EDDI"):
            rows.append([names.get(m,m),*[val(sp,m,k) for k in met]])
        parts.append(md(rows))
        parts.append("外部 B3 策略在本表的完整 M1–M5 后端上重算。其他阶段的 B3 数值描述各自后端；比较选择器请使用 budgets.csv 中同一 backend 的行。")
        diffs=[["完整模型对照","指标","改善量","患者配对 95% 区间"]]
        for m,k in (("anchor","read_crps"),("MTGP","read_crps"),("NCDSSM-NL","read_crps"),("GRU-D","B4"),("CircuITS","B5")):
            v=pair[sp,"M245_M3",m,k]
            diffs.append([names.get(m,m),k,f"{float(v['value']):+.5f}",f"[{float(v['lo']):+.5f}, {float(v['hi']):+.5f}]"])
        parts.append(md(diffs))
        fields=[("GRU-D","AUROC","AUROC"),("GRU-D","AP","AP"),("GraFITi","mean_square","raw_MSE"),
                ("MTGP","mae","mae"),("NCDSSM-NL","mean_square","mean_square"),("HealthArc","sMAE","raw_sMAE"),
                ("CircuITS","njNLL","njNLL"),("CircuITS","mNLL","mNLL")]
        native=[["外部模型","原任务相关指标","完整 M1–M5","同人基线"]]
        for m,k,bk in fields:native.append([m,bk,val(sp,"M245_M3",k),val(sp,m,bk)])
        curves=[r for r in read("budgets.csv") if r["split"]==sp and r["backend"]=="M245_M3" and r["budget"]=="AUIC"]
        by={r["selector"]:float(r["value"]) for r in curves}
        native.append(["EDDI","预算曲线面积",f"{by['backend']:.5f}",f"{by['EDDI']:.5f}"])
        parts.append(md(native))
    parts.extend(["## 参数与核验",
        "四个任务适配器具有各自的两层 224 维注意力块，真实 B 标签阶段主要拟合小型输出层。M3 额外用模拟价值微调选择器，再用真实收益拟合小型残差头。核对了 42 项历史指标。无报告时返回原先验；原先验不变时桥接 CRPS 在 GPU 小样本中复现解析值。完整报告下启用 M5 的后验和 CRPS 逐阶段配对核验。"])
    for s in aud["seeds"]:
        parts.append(f"- 种子 {s['seed']}，M1 系数 {s['gate']}，训练折保留 {s['selected']}，各模块推理参数 {s['params']}，训练及冻结复评用时 {s['seconds']/60:.1f} 分钟。")
    parts.append("区间使用相同的 4,000 次患者配对重抽。B1 与 B2 的读前分数属于不同人群；B2 额外列 B 组绝对读后分数。联合能量分数使用两组 16,384 个准随机样本，边缘似然使用条件重要性积分。窗口级输入与逐例预测保存在研究环境。")
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    for ax,(k,base,title) in zip(axes,(("read_crps","MTGP","读后 CRPS"),("B4","GRU-D","高血酮 Brier"))):
        for i,sp in enumerate(("dev","outer")):
            xs=[i+dx for dx in (-.24,0,.24)]
            for j,(x,m,color) in enumerate(zip(xs,("anchor","M245_M3",base),("#708590","#087c7c","#bc6c3f"))):
                ax.bar(x,pts[sp,m,k],width=.2,color=color,label=names.get(m,m) if i==0 else None)
        ax.set_xticks([0,1],["开发组","已用外层"]);ax.set_title(title+" ↓");ax.legend(fontsize=8)
    fig.savefig(out/"两项主要差距.png",dpi=165);plt.close(fig)
    parts.append("![两个队列的主要比较](两项主要差距.png)")
    (out/"实验报告.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")

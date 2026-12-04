"""Report aggregate scores, the matched-selector comparison and compute costs."""
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAME="bhb_full_m1_m5_20261205"
OUT=Path("现在的研究工作/实验结果")/NAME
PRIVATE=Path("tmp")/NAME
BENCH=["B1","B2","B3","B4","B5","read_crps"]
LABEL=["B1 读前 CRPS ↓","B2 读报告收益 ↑","B3 选报告收益 ↑","B4 高血酮 Brier ↓","B5 联合能量 ↓","读后 CRPS ↓"]
NAMES={"retained":"上轮保留版","retained_relabel":"仅换选报器","short_fixed_axis":"短训练，固定面板方向",
       "static":"短训练，静态跨时修正","short":"短训练","long":"长训练（主方案）","long_norisk":"长训练，移除 Brier 损失",
       "long_teacher":"长训练，加分布蒸馏","ensemble_teacher":"蒸馏，16 成员集成","old_selector_on_long":"长训练配旧选报器",
       "selective":"原 selective","archived risk head":"旧独立风险头"}
def read(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
scores={(r["split"],r["metric"],r["model"]):float(r["score"]) for r in read("scores.csv")}
pair={(r["split"],r["metric"],r["candidate"],r["control"]):r for r in read("paired.csv")}
model_selectors={(r["split"],r["metric"],r["backend"],r["selector"]):float(r["score"]) for r in read("selectors.csv")}
external=["GRU-D","MTGP","GraFITi","NCDSSM-NL","HealthArc","CircuITS","EDDI"]
runtime=json.loads((OUT/"runtime.json").read_bytes())
def fmt(x):
    return "—" if x is None else f"{x:.5f}"
def ci(r):
    return f"{float(r['score']):+.5f} [{float(r['lo']):+.5f}, {float(r['hi']):+.5f}]"
def table(header,rows):
    return "\n".join(["| "+" | ".join(header)+" |","|"+"|".join(["---"]*len(header))+"|",*["| "+" | ".join(row)+" |" for row in rows]])
def baseline(sp,m):
    candidates={k:scores[sp,m,k] for k in external if (sp,m,k) in scores}
    return (max if m in ("B2","B3") else min)(candidates.items(),key=lambda kv:kv[1])
def draw():
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False,"font.size":10})
    fig,axs=plt.subplots(1,5,figsize=(16,4.8),layout="constrained")
    colors=["#215c86","#a74f29"]
    for ax,m,label in zip(axs,BENCH,LABEL):
        for i,(model,title) in enumerate([("long","长训练"),("ensemble_teacher","16 成员")]):
            for j,sp in enumerate(("dev","outer")):
                r=pair[sp,m,model,"retained"];v,l,h=map(float,[r["score"],r["lo"],r["hi"]]);y=1-i+(.09 if j==0 else -.09)
                ax.plot([l,h],[y,y],color=colors[j],lw=1.6);ax.scatter(v,y,color=colors[j],marker="o" if j==0 else "D",s=28,zorder=3,
                    label=(("开发组","已用外层")[j] if i==0 else None))
        ax.axvline(0,color="#6a7278",ls="--",lw=1);ax.set_ylim(-.5,1.5)
        ax.set_yticks([1,0],["长训练","16 成员"] if m=="B1" else ["",""])
        ax.set_title(label.split(" ",1)[1][:-2]+"\n"+m,fontweight="bold");ax.grid(axis="x",alpha=.18)
        ax.spines[["left","right","top"]].set_visible(False);ax.tick_params(axis="y",length=0)
        ax.locator_params(axis="x",nbins=4)
    axs[0].legend(frameon=False,loc="lower left",fontsize=8)
    fig.suptitle("相对上轮保留版的患者配对改善",fontsize=17,fontweight="bold")
    fig.supxlabel("正值代表改善  ·  线段为 95% 患者配对区间  ·  各项横轴尺度独立",fontsize=10)
    fig.savefig(OUT/"five.png",dpi=170);plt.close(fig)
def main():
    draw()
    parts=["# 稀疏 EHR 血酮预测的 M1–M5 全流程实验",
    "长训练改善了两批患者的读前 CRPS 点估计，读后 CRPS 仍以上轮保留分支较好。已用外层的四维联合能量分数改善 0.00345，患者配对 95% 区间为 0.00114 至 0.00586。长训练在五项主评分上超过保留版的点估计，开发组有 4 项，已用外层有 2 项。与各项可参评的最强外部对照比较，两组均为 0/5。",
    "完整重训新增校准、联合报告分支和选报器，复用原有 2,505,094 参数主干、冻结的 NCDSSM-NL 及训练患者折外预测。原主干预训练池为 590 人、6,090 窗。本轮 A 使用 267 人、749 窗、359 个血酮终点，B 使用 102 人、147 个自然缺测窗口、104 个血酮终点。一个人有多个窗口时，先在同一终点内平均，再在患者内平均。",
    "新增 M1 用历史采样次数、最近采样时间、可计算的两次同项化验趋势及预测时距修正 A 的位置和尺度，共 14 个参数。B 的每个分支保留原有血酮边缘分布及患者权重。M2 可以向钠减氯的方向旋转面板分支。M3 用采样至预测终点的间隔修正跨时载荷。M4 条件化得到读后分布，从同一分布取 BHB ≥ 3 mmol/L 的概率。M5 在看见报告前预测读取的实际 CRPS 收益，训练标签来自与被预测患者分开的拟合块。该任务给定面板时间和预测时距。",
    "B 训练损失为读后 CRPS / 3.104 + 0.40 × 四维能量分数 + 0.10 × 面板负对数似然 + 0.45 × Brier + 0.04 × 参数平方和。M2–M4 共 13 个新的共享参数，静态对照有 9 个。M5 使用患者加权岭回归。仅换选择器那组完全复用上轮报告后端，包括其读出系数 0.220601、0.552085。旧独立风险头的两源固定权重另列比较。",
    "短、长训练使用相同的 13 参数结构。短预算为 40 次更新、每次 64 对 Sobol 样本，长预算为 180 次更新、每次 4,096 对，每个拟合轮换四张确定性采样表。加蒸馏的对照向上轮保留版的整个读后分布拟合。16 个成员中一个等权拟合，其余按患者做指数随机重加权。读前等权合并联合分布，读后按各成员给已见面板的似然合并。种子内先形成一个集成分布再评分；三个训练种子的评分最后平均。",
    "开发组 B1 有 69 人，B2–B5 有 25 人、28 个终点、5 个高值。已用外层 B1 有 84 人，B2–B5 有 30 人、31 个终点、7 个高值。B1 含自然无记录及人工全遮挡；B2–B5 只含过去 72 小时自然无血酮记录的窗口。开发和外层均来自同院。外层以前已多次评价。区间使用相同的 4,000 次患者重抽，条件于三个冻结种子，未做多重比较校正。",
    "![五项配对改善](five.png)"]
    for sp,title in (("dev","开发组"),("outer","已用外层")):
        parts.append("## "+title)
        models=[*NAMES,"NCDSSM-NL","GRU-D","MTGP","GraFITi","HealthArc","CircuITS","EDDI"]
        parts.append(table(["模型",*LABEL],[[NAMES.get(k,k),*[fmt(scores.get((sp,m,k))) for m in BENCH]] for k in models]))
        parts.append("上表外部 B3 规则均配主方案的报告后端。上轮保留版和原 selective 各自沿用当时的后端与选择规则。B3 阈值固定在各自训练评分中位数，参照匹配实际读取率的随机规则。严格读取 50% 的结果见 selectors.csv。")
        rows=[]
        for m,lab in zip(BENCH,LABEL):
            ext,exval=baseline(sp,m)
            rows.append([lab,ci(pair[sp,m,"long","retained"]),ci(pair[sp,m,"long","short"]),ext+" "+fmt(exval),ci(pair[sp,m,"long",ext])])
        parts.append(table(["指标","长训练较保留版改善 [95% 区间]","长训练较短训练改善 [95% 区间]","可参评外部最佳","长训练较该外部方法改善 [95% 区间]"],rows))
    parts.extend(["## 计算投入和分支诊断",
        table(["配置","每个种子实测秒数","单卡峰值已分配显存"],[
          [title," / ".join(f"{x['seconds']:.1f}" for x in records),f"{max(x['peak_MiB'] for x in records):,.1f} MiB"] for title,records in [
          ("短训练",[s["budgets"]["short"] for s in runtime["seeds"]]),("长训练",[s["budgets"]["long"] for s in runtime["seeds"]]),("16 成员蒸馏（含单成员输出）",runtime["ensembles"])]]),
        "主实验在 node1 的三张 NVIDIA L20 上并行执行，固定面板方向对照在 node2 上执行。时间含各分支的六个患者互斥的小拟合和一次全训练集拟合。显存为 PyTorch 峰值已分配内存。未计入历史主干预训练。比较单成员蒸馏和普通长训练时，两者的 Sobol 规模和更新数相同。",
        table(["B3 分解","旧报告后端，旧规则","新报告后端，旧规则","新报告后端，新规则","旧报告后端，仅重训规则"],[
            [title,*[fmt(scores[sp,"B3",m]) for m in ("retained","old_selector_on_long","long","retained_relabel")]] for sp,title in (("dev","开发组"),("outer","已用外层"))]),
        "外层新报告后端配旧规则时 B3 为 0.05566，配新规则后为 −0.00444，配对变化 −0.06010，95% 区间为 −0.10259 至 −0.01856。训练中位数阈值在外层让新规则读取约 80.7% 的报告，旧规则读取约 53.3%。把两者读取预算均定为 50% 后，B3 仍从 0.06817 降至 −0.00400，提示报告排序也有问题。两组上两种规则的相对表现方向不同。",
        "训练内此前查到旧 D4 和保留后端的收益标签有 41/147 窗符号相反。为隔离患者，本轮在原主干每一折内把患者再一分为二，互换拟合与生成收益标签的角色。每个局部后端只有一小块训练患者，折外标签的精度仍受限。",
        "从短训练加到长训练，外层读后 CRPS 改善 0.00121，开发组反向变化 0.00017。16 成员蒸馏集成的读后 CRPS 为 0.87577 / 1.10531，相对保留版 0.87300 / 1.10403 的两组配对区间均跨零。M1 在两次及以上采样的两组子集中改善较多，一次采样的外层子集中为 1.2683，对照 1.2662。这些分层由同一批患者计算，每个患者可出现在不同窗口分组中。",
        "完整开发及外层得分见 scores.csv。同患者差值见 paired.csv，每种后端重新评价各事前规则的结果见 selectors.csv。blind_strata.csv 按自然缺失、人工遮挡和历史采样次数给出 M1 的 CRPS、覆盖率及区间宽度。",
        "## 可复核性",
        f"归档保留版在两组患者的 B1–B5 及读后 CRPS 共 12 项重算，最大绝对偏差为 {runtime['replay_max_error']:.2g}。按种子核验读前不变。对 16 成员输出逐种子、逐队列抽取三例，按联合高斯混合公式独立复算读后权重、均值、标准差，再以原积分实现核对四维能量算法。冻结参照与运行协议见 code 目录。固定面板方向对照属于补充的结构诊断。旧规则接到新后端的分析在首次查看主评分后补做。"])
    (OUT/"实验报告.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(PRIVATE.glob("*-heads.pt"))}
    assert len(hashes)==9
    (OUT/"checkpoint_hashes.json").write_text(json.dumps(hashes,indent=2),encoding="utf8")
    sums={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(OUT.iterdir()) if f.is_file() and f.name!="SHA256.json"}
    (OUT/"SHA256.json").write_text(json.dumps(sums,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()

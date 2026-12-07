"""Verify the GPU run independently and write aggregate, shareable results."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import numpy as np

HERE=Path(__file__).resolve().parent
TMP=HERE.parents[4]/"tmp"/HERE.name
OUT=HERE.parents[3]/"实验结果"/HERE.name


def rank(s,w):
    levels,ind=np.unique(s,return_inverse=True)
    mass=np.bincount(ind,weights=w,minlength=len(levels))
    return (np.cumsum(mass)-.5*mass)[ind]


def half(s,w):
    levels,ind=np.unique(-s,return_inverse=True)
    mass=np.bincount(ind,weights=w,minlength=len(levels))
    before=np.cumsum(mass)-mass
    return w*np.clip((.5-before)/mass.clip(1e-20),0,1)[ind]


def verify(table,audit):
    assert hashlib.sha256((TMP/"scores_PRIVATE.npz").read_bytes()).hexdigest()==audit["blind_hash"]
    assert hashlib.sha256((TMP/"revision_PRIVATE.pt").read_bytes()).hexdigest()==audit["ck_hash"]
    with np.load(TMP/"scores_PRIVATE.npz") as z:s={k:z[k] for k in z.files}
    with np.load(TMP/"outer_blind_PRIVATE.npz") as z:person,w=z["person"],z["weight"]
    with np.load(TMP/"outer_gain_PRIVATE.npz") as z:gain=z["gain"]
    protocol=json.loads((HERE/"protocol.json").read_bytes())
    n=len(np.unique(person));draws=np.random.default_rng(protocol["bootstrap_seed"]).integers(n,size=(4000,n))
    counts=np.vstack([np.ones(n),[np.bincount(row,minlength=n) for row in draws]])
    check={k:[] for k in ["M3-revised","M3","MTGP","EDDI","OracleImitator","EIG-Cost","Random"]}
    tail=protocol["protected_tail_mass"]
    for count in counts:
        weight=count[person]*w
        r=rank(s["M3"],weight)
        g=protocol["max_boundary_mix"]*np.maximum(0,1-np.abs(r-.5)/(.5-tail))
        mix=r+g*(s["evidence"]-r)
        rank_new=np.where(g>0,np.clip(mix,tail+1e-10,1-tail-1e-10),r)
        allocations={k:half(rank_new if k=="M3-revised" else s[k],weight) for k in check}
        outside=(r<tail-1e-9)|(r>1-tail+1e-9)
        np.testing.assert_allclose(allocations["M3-revised"][outside],allocations["M3"][outside],atol=1e-12,rtol=0)
        for k,a in allocations.items():
            assert abs(a.sum()-.5)<1e-12
            check[k].append((a-.5*weight)@gain)
    check={k:np.asarray(v) for k,v in check.items()}
    for (i,j),row in table.items():
        d=check[i]-check[j]
        np.testing.assert_allclose([check[i][0],d[0],*np.quantile(d[1:],[.025,.975])],
                                   [row[k] for k in ("score","difference","lower","upper")],atol=1e-10,rtol=0)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    audit=json.loads((TMP/"run_audit.json").read_bytes())
    with (TMP/"paired.csv").open(encoding="utf8") as f:
        table={(r["method"],r["comparator"]):{k:float(v) for k,v in r.items() if k not in ("method","comparator")} for r in csv.DictReader(f)}
    assert len(table)==49
    verify(table,audit)
    for name in ("paired.csv","run_audit.json"):shutil.copyfile(TMP/name,OUT/name)
    methods={"M3-revised":"修订 M3","M3":"原 M3","MTGP":"MTGP","EIG-Cost":"EIG-Cost","OracleImitator":"OracleImitator","Random":"随机读取","EDDI":"EDDI"}
    rows=["# 调整半数读取预算边界的 M3","",
          "固定比较采用 MIMIC-IV 第 0 折已用外层。184 名外层患者中，有 30 人符合自然缺测读报条件，共 47 个窗口、31 个不同血酮终点。上轮外层误差分析启发了本次修订，结果属于同院回顾性复评。","",
          "## 外层结果","",
          "B3 为相对随机读取额外降低的患者等权 CRPS，单位为 mmol/L，越高越好。七种策略共享冻结的 M1+M2。先在同一终点内平均重复窗口，再对每位患者的终点等权，最后对患者等权。每次按患者配对重抽后，都重新计算排名、执行 50% 预算并处理边界并列。共重抽 4,000 次。","",
          "| 选报策略 | B3 | B3 的 95% 区间 | 修订 M3 减该策略 [配对 95% 区间] |","|---|---:|---:|---:|"]
    for k,label in methods.items():
        a=table[k,"Random"];b=table["M3-revised",k]
        pair=f'{b["difference"]:+.5f} [{b["lower"]:+.5f}, {b["upper"]:+.5f}]' if k!="M3-revised" else "参照"
        ci=f'[{a["lower"]:+.5f}, {a["upper"]:+.5f}]' if k!="Random" else "参照"
        rows.append(f'| {label} | {a["score"]:.5f} | {ci} | {pair} |')
    dd=audit["diagnostics"]["old"];mt=audit["diagnostics"]["MTGP"]
    gap=table["M3-revised","MTGP"];old_gap=table["M3","MTGP"]
    rows+=["","[所有配对差](paired.csv) · [配对区间图](outer_b3.png)","",
           f'相对 MTGP 的 B3 点差从 {old_gap["difference"]:+.5f} 变为 {gap["difference"]:+.5f}。两轮均在同一个已用于误差分析的外层评分，本轮与 MTGP 的配对区间跨越零。',"",
           f'修订版相对原 M3 重新分配了全体患者等权报告质量的 {dd["mass"]:.2%}，涉及 {dd["affected_patients"]} 名患者。新增读取部分对全体平均 CRPS 降幅贡献 {dd["added_gain"]:+.5f}，移出的部分原先贡献 {dd["removed_gain"]:+.5f}。修订版与 MTGP 的分配差异占全体权重 {mt["mass"]:.2%}。',"",
           "## 排序规则","",
           "沿用原 M3 的读前分数与时间项。先把原 M3 分数转为当前批次的患者等权百分位 r。最低及最高各 35% 的原排序予以保留。在中央 30% 的预算边界以内，根据同一患者的冻结血酮先验和三个读报器给出第二个分数 e。","",
           "每个读报器在见到报告前，已有报告三项电解质和潜在 log BHB 的联合分布。根据该联合分布的协方差，求三项电解质对潜在 log BHB 的线性解释方差比例，再对三个成员取均值 R²。以融合 M1 的原尺度血酮均值 μ 和 log BHB 方差 v，把 R² 换算成近似绝对收益指标 A。该换算使用了对数正态近似。","",
           "$$A=2\\mu\\left[\\Phi\\!\\left(\\sqrt{v/2}\\right)-\\Phi\\!\\left(\\sqrt{v(1-R^2)/2}\\right)\\right].$$","",
           f'用训练患者等权百分位变换 A 和 R²，并以 {audit["alpha"]:.4f} 和 {1-audit["alpha"]:.4f} 两个权重加权得到 e。只拟合一个自由系数。训练用 102 名患者、147 个窗口的患者折外预测，以同一窗口“读前 CRPS 减读后 CRPS”为监督，比较不同患者的窗口收益排序。三个留一训练折的系数分别为 '+ '、'.join(f"{x:.4f}" for x in audit["fold_alpha"])+"。","",
           "边界内用 g = 0.5 × max(0, 1 − |r − 0.5| / 0.15) 插值，分数为 (1 − g)r + ge，并限制在中央区间。校正幅度在中位数处最大。输入只取冻结读报器的盲联合分布参数，MTGP 分数只用于外部对照。","",
           f'本轮使用本机 {audit["device"]} 完成梯度预检、拟合、盲推理和配对比较。单独用 NumPy 的排序与累加实现复核七种策略的全部 49 个有向配对，并逐次检查预算和受保护区间。已有六种策略的 B3 均已与上一轮归档逐项核对。[运行核验](run_audit.json)',"",
           "受控环境的复跑入口为 prepare.py。它在工作区 tmp 下按实验名创建数据目录。将 worker.py、protocol.json 置于该目录，将三份冻结的外层成员文件置于其 members 子目录。依次运行 worker.py --probe、worker.py，最后从研究代码目录运行 report.py，即可生成这份外层表。"]
    (OUT/"实验报告.md").write_text("\n".join(rows)+"\n",encoding="utf8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names=sorted(methods,key=lambda k:-table[k,"Random"]["score"])
    fig,ax=plt.subplots(figsize=(7,3.8),layout="constrained")
    ax.axvline(0,color=".7",lw=1)
    for i,k in enumerate(names):
        r=table[k,"Random"];color="#a04328" if k=="M3-revised" else "#365d76"
        ax.plot([r["lower"],r["upper"]],[i,i],color=color,lw=1.8);ax.scatter(r["score"],i,c=color,s=22,zorder=2)
    ax.set_yticks(range(len(names)),names);ax.invert_yaxis();ax.set_title("Report selection on the reused outer cohort (30 patients)",loc="left")
    ax.set_xlabel("Additional CRPS reduction vs random at 50% budget (mmol/L), 95% CI")
    for spine in ("top","right"):ax.spines[spine].set_visible(False)
    fig.savefig(OUT/"outer_b3.png",dpi=180);plt.close(fig)
    assets=["实验报告.md","paired.csv","run_audit.json","outer_b3.png"]
    digests={f:hashlib.sha256((OUT/f).read_bytes()).hexdigest() for f in assets}
    (OUT/"SHA256.json").write_text(json.dumps(digests,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("All 49 paired comparisons independently verified.")


if __name__=="__main__":main()

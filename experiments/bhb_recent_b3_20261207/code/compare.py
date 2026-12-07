"""Score blinded B3 rankings with the same fixed forecaster and patient draws."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent / "bhb_b3_two_selectors_20261207"),
    str(HERE.parent / "bhb_fixed_three_prior_20261205"),
]
from score_fixed import OUT as PRIOR_OUT, ROOT, b, half, pe, rows, saved, selectors, TMP

PRIVATE = ROOT / "tmp" / HERE.name
OUT = PRIOR_OUT.parent / HERE.name


def matched_scores(path, cases):
    with np.load(path, allow_pickle=False) as archive:
        if "keys" in archive:
            assert list(map(tuple, archive["keys"])) == [b.old.casekey(r) for r in cases]
            field = "score"
        else:
            field = "outer_score"
        result = archive[field]
    assert result.shape == (len(cases),) and np.isfinite(result).all()
    return result


def write_table(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def interval(x):
    return np.quantile(x[1:], [.025, .975])


def report(table):
    labels = {
        "DuetWorld M3": "DuetWorld M3",
        "ACTMED (local surrogate)": "ACTMED（本地代理）",
        "EIG-Cost (joint panel)": "EIG-Cost（整面板联合）",
        "EIG-Cost (feature max)": "EIG-Cost（单项最大）",
        "OracleImitator (CRPS)": "OracleImitator（CRPS 适配）",
        "Random": "随机读取",
    }
    text = [
        "# 外层 B3 的新选报基线复评",
        "",
        "第 0 折已用外层的自然缺测报告组有 30 名患者、47 个窗口、31 个不同血酮终点。所有策略只改变在同一患者等权 50% 预算内读哪些报告。选中报告后统一由冻结的三成员 M1+M2 更新概率分布。每个窗口按同一实测 BHB 计算读前与读后 CRPS 差。",
        "",
        "B3 是相对同预算随机读取的额外 CRPS 降幅，单位为 mmol/L，越大越好。先在终点内平均窗口，再在患者内平均终点，最后患者等权。4,000 次患者配对重抽在每次重抽内重新分配精确预算，边界同分按同一比例分配。外层此前参与过模型设计，本次结果是同院回顾性复评。",
        "",
        "| 选择规则 | B3 ↑ | B3 的 95% 区间 | DuetWorld 减该规则的配对差 [95% 区间] |",
        "|---|---:|---:|---:|",
    ]
    for r in table:
        method = r["selector"]
        gain_range = "参照" if method == "Random" else f'[{r["lower"]:+.5f}, {r["upper"]:+.5f}]'
        diff = "参照" if method == "DuetWorld M3" else (
            f'{r["duetworld_minus_selector"]:+.5f} [{r["paired_lower"]:+.5f}, {r["paired_upper"]:+.5f}]')
        text.append(f'| {labels.get(method, method)} | {r["b3"]:+.5f} | {gain_range} | {diff} |')
    text.extend([
        "",
        "## 新基线的适配",
        "",
        "各适配均使用原训练分区的 102 名自然缺测报告患者和 147 个窗口。外层排序输入只包括读报告前的化验史与预先提供的查询时距。真实报告数值和实测血酮由冻结评测器揭示并评分。",
        "",
        "- **ACTMED**（NeurIPS 2025）。直接执行作者代码中的 Bernoulli KL 评分。用训练患者拟合带正则的条件联合高斯代理，预先固定 1,024 个 Sobol 面板情景，计算读完整份面板对 BHB ≥ 3 mmol/L 风险的预期 KL。原方法中的在线 LLM 模拟与风险预测在这次适配中由同一本地代理实现，单份报告使用相同成本。[论文](https://papers.nips.cc/paper_files/paper/2025/hash/7c42e8a9eb471d225a4abec5e79d0153-Abstract-Conference.html) · [作者代码](https://github.com/Sr933/actmed/tree/e16a7b59b1fd17f1615f3f51343eeb209cf45fc8)",
        "- **EIG-Cost**（2026 年 medRxiv）。在 PyTorch/CUDA 移植作者的掩码分类器与条件变分自编码器，输出三类 BHB 的预期熵降。原实现口径用各电解质单项信息增益的最大值代表整份面板，重新训练三个种子的外层分数逐项复现归档。另一次适配将三项电解质作为一个联合动作直接估计预期熵降，列作敏感性结果。两种都用统一单位成本、300 次模拟和预设的 50% 预算。[预印本](https://www.medrxiv.org/content/10.64898/2026.08.30.26361745v1.full) · [作者代码](https://github.com/JosephBingham/EIG_Cost/tree/da1d0ce86832a764ab7a5479f278839b9fd26f12)",
        "- **OracleImitator**（2026 年 11 月预印本）。按文章实现教师蒸馏，将候选动作适配为读取或跳过。教师信号为训练患者三折折外读报校准后得到的读前与读后 CRPS 差。学生以温度 0.5 的软目标学习读取概率，并辅以三类 BHB 预测。重新训练三个种子的外层分数逐项复现归档。[预印本](https://arxiv.org/html/2611.26598v1)",
        "",
        "本次训练在 NVIDIA GeForce RTX 5060 Laptop GPU 上执行。三个随机种子为 1204、4921、7351。既有的 M3、MTGP、CircuITS 和 EDDI 分数在新表中均从同一后端复算，并与原评分相符。",
        "",
        "[外层指标](outer_b3.csv) · [全部患者配对差](outer_b3_pairwise.csv) · [结果图](outer_b3.png) · [运行核验](run_audit.json)",
    ])
    (OUT / "实验报告.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases, _, mask, _, weights = pe.case_data("outer", "B")
    assert weights.shape == (4001, 47)
    fixed = saved(TMP / "outer-fixed_PRIVATE.npz")
    controls = selectors("outer", cases, b.read(b.TMP / "outer-extra_PRIVATE.gz"), mask)
    gain = (fixed["blind"] - fixed["read"])[mask]
    ranks = {"DuetWorld M3": fixed["policy"][mask], "MTGP": controls["MTGP"], "CircuITS": controls["CircuITS"],
             "EDDI": controls["EDDI"], "Random": np.zeros(len(cases))}
    products = {
        "OracleImitator (CRPS)": "oracle_replay/OracleImitator_PRIVATE.npz",
        "EIG-Cost (feature max)": "oracle_replay/EIG-Cost_PRIVATE.npz",
        "EIG-Cost (joint panel)": "eig_joint_out_PRIVATE.npz",
        "ACTMED (local surrogate)": "actmed_PRIVATE.npz",
    }
    repeat_checks = {}
    for label, path in products.items():
        ranks[label] = matched_scores(PRIVATE / path, cases)
        if path.startswith("oracle_replay"):
            reference = PRIVATE.parent / "bhb_b3_two_selectors_20261207" / Path(path).name
            with np.load(PRIVATE / path, allow_pickle=False) as new, np.load(reference, allow_pickle=False) as old:
                for key in ("keys", "members", "score"):
                    np.testing.assert_array_equal(new[key], old[key])
                repeat_checks[label] = {"matched_seeds": len(new["members"]), "matched_windows": len(new["score"])}
    curves = {label: half(rank, weights, gain) for label, rank in ranks.items()}
    archive = next(r for r in rows(PRIOR_OUT / "five_benches.csv") if r["split"] == "outer" and r["bench"] == "B3")
    for method, name in (("DuetWorld M3", "fixed"), ("MTGP", "MTGP"), ("EDDI", "EDDI"), ("CircuITS", "CircuITS")):
        np.testing.assert_allclose(curves[method][0], float(archive[name]), rtol=0, atol=1e-10)
    np.testing.assert_allclose(curves["Random"], 0, atol=1e-12, rtol=0)
    table = []
    for name, vals in sorted(curves.items(), key=lambda item: -item[1][0]):
        lo, hi = interval(vals)
        diff = curves["DuetWorld M3"] - vals
        low, high = interval(diff)
        table.append(dict(selector=name, b3=float(vals[0]), lower=float(lo), upper=float(hi),
                          duetworld_minus_selector=float(diff[0]), paired_lower=float(low), paired_upper=float(high)))
    write_table(OUT / "outer_b3.csv", table)
    pairwise = []
    for first, v1 in curves.items():
        for second, v2 in curves.items():
            delta = v1 - v2
            lo, hi = interval(delta)
            pairwise.append(dict(selector=first, comparator=second, difference=float(delta[0]),
                                 lower=float(lo), upper=float(hi)))
    write_table(OUT / "outer_b3_pairwise.csv", pairwise)
    counts = dict(patients=len({c["pid"] for c in cases}), windows=len(cases),
                  endpoints=len({c["target"] for c in cases}))
    assert counts == {"patients": 30, "windows": 47, "endpoints": 31}
    audit = dict(outer=counts, patient_bootstraps=4000, budget=.5, observed_references_match=True,
                 fresh_training_matches_archive=repeat_checks,
                 forecaster_digest=hashlib.sha256((TMP / "outer-fixed_PRIVATE.npz").read_bytes()).hexdigest())
    repeated_actmed = PRIVATE / "actmed_replay_PRIVATE.npz"
    if repeated_actmed.is_file():
        original = PRIVATE / products["ACTMED (local surrogate)"]
        assert repeated_actmed.read_bytes() == original.read_bytes()
        audit["actmed_repeat_identical"] = True
    (OUT / "run_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    draw(table)
    report(table)
    print(json.dumps(table))


def draw(table):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 4.25), layout="constrained")
    used = [r for r in table if r["selector"] != "Random"]
    for i, r in enumerate(used):
        color = "#136b67" if r["selector"] == "DuetWorld M3" else "#596b80"
        ax.hlines(i, r["lower"], r["upper"], color=color, linewidth=2)
        ax.scatter(r["b3"], i, color=color, s=31, zorder=3)
    ax.axvline(0, color="#a2a8ae", linewidth=1, linestyle="--")
    ax.set_yticks(range(len(used)), [r["selector"] for r in used])
    ax.invert_yaxis()
    ax.set_xlabel("Additional CRPS gain over random reading (mmol/L)")
    ax.set_title("Outer cohort · 50% report-reading budget", loc="left")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=.17)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "outer_b3.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()

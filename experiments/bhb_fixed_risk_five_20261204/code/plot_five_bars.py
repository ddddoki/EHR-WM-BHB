"""Plot the five development benchmarks with the comparator set from the summary table."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, transforms
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

ORIGINAL = "original"
LATEST = "selective + risk readout"
PRIOR = "original selective"
COLORS = {ORIGINAL: "#647d96", LATEST: "#007c70", PRIOR: "#92bdb3"}
BASELINE_COLOR = "#c4ced9"
INK = "#172e43"
MUTED = "#4e6272"
NAMES = {ORIGINAL: "原主模型", LATEST: "最新修订版", PRIOR: "修订版·原风险头",
         "compact-D4-pre": "紧凑 D4", "s3": "S3 选择规则"}

# Each axis begins at zero or includes negative values for a signed metric.
PANELS = [
    ("B1", "全遮挡读前 CRPS", "越低越好", (0.035, .511, .294, .268),
     [ORIGINAL, LATEST, "compact-D4-pre", "GraFITi"], [0, .4, .8, 1.2], 5),
    ("B2", "读报告后的 CRPS 降幅", "越高越好", (.355, .511, .291, .268),
     [ORIGINAL, LATEST, "NCDSSM-NL", "GRU-D"], [0, .05, .10, .15], 4),
    ("B3", "事前选报告的收益", "越高越好", (.679, .511, .283, .268),
     [ORIGINAL, LATEST, "s3"], [-.005, 0, .005, .010, .015], 4),
    ("B4", "高血酮 Brier", "越低越好", (.035, .125, .435, .279),
     [ORIGINAL, PRIOR, LATEST, "NCDSSM-NL", "HealthArc"], [0, .05, .10, .15, .20], 6),
    ("B5", "四维联合能量分数", "越低越好", (.529, .125, .433, .279),
     [ORIGINAL, LATEST, "MTGP", "NCDSSM-NL", "compact-D4-pre"], [0, .4, .8, 1.2, 1.4], 4),
]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def values(current, archive):
    a = read(archive)
    scores = {(r["bench"], r["model"]): float(r["score"])
              for r in read(current) if r["split"] == "dev"}
    for bench, *_ in PANELS:
        selector = "main" if bench == "B3" else ""
        original, = [row for row in a if row["bench"] == bench and row["model"] == ORIGINAL
                     and row["selector"] == selector]
        scores[bench, ORIGINAL] = float(original["value"])
        old, = [row for row in a if row["bench"] == bench and row["model"] == "selective"
                and row["selector"] == selector]
        check = PRIOR if bench == "B4" else LATEST
        assert abs(scores[bench, check] - float(old["value"])) < 1e-10
    return scores


def tick_label(x, _):
    return ("0" if abs(x) < 1e-10 else f"{x:.3f}".rstrip("0").rstrip(".")).replace("-", "−")


def draw_panel(fig, spec, scores):
    bench, title, direction, (left, bottom, width, height), models, ticks, digits = spec
    right = left + width
    fig.text(left, bottom + height + .020, bench, fontsize=12, color="#526d82", weight="bold")
    fig.text(left + .032, bottom + height + .020, title, fontsize=14.5, color=INK, weight="bold")
    fig.text(right, bottom + height + .023, direction, ha="right", fontsize=9, color=MUTED)
    plot_left = left + (.074 if bench == "B4" else .063)
    plot_right = right - (.064 if digits == 6 else .049)
    ax = fig.add_axes([plot_left, bottom, plot_right - plot_left, height*.94])
    coords = transforms.blended_transform_factory(fig.transFigure, ax.transData)
    for i, m in enumerate(models):
        value = scores[bench, m]
        active = m == LATEST
        ax.barh(i, value, height=.46, color=COLORS.get(m, BASELINE_COLOR), zorder=2)
        label_opts = dict(transform=coords, va="center", clip_on=False,
                          weight="bold" if active else "normal", color=COLORS[LATEST] if active else INK)
        ax.text(left, i, NAMES.get(m, m), fontsize=10.5, **label_opts)
        ax.text(right, i, f"{value:.{digits}f}".replace("-", "−"), fontsize=11,
                ha="right", **label_opts)
    ax.set_ylim(max(len(models),4)-.4, -.6)
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(tick_label))
    ax.set_yticks([])
    ax.tick_params(axis="x", colors=MUTED, length=0, labelsize=8.5, pad=4)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e2e9ed", linewidth=.65, zorder=0)
    ax.axvline(0, color="#8092a0", lw=.85, zorder=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--current", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei") if f in fonts)
    plt.rcParams.update({"font.family": font, "pdf.fonttype": 42, "axes.unicode_minus": False})
    scores = values(args.current, args.archive)
    fig = plt.figure(figsize=(15, 8.2), facecolor="white")
    fig.text(.035, .935, "血酮预测模型与基线的五项比较", fontsize=24, weight="bold", color=INK)
    fig.text(.035, .883, "开发组  ·  B1 为 69 名患者，B2–B5 为 25 名患者  ·  患者等权点估计",
             fontsize=12, color=MUTED)
    legend = [Patch(facecolor=c, edgecolor="none", label=t) for c,t in
              ((COLORS[LATEST], "最新修订版"),(COLORS[ORIGINAL],"原主模型"),(BASELINE_COLOR,"截图所列基线"))]
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.968,.966), frameon=False,
               ncol=3, handlelength=1.15, handletextpad=.45, columnspacing=1.25, fontsize=10.5)
    for spec in PANELS:
        draw_panel(fig, spec, scores)
    fig.text(.035, .044, "B3 衡量相对同读取率随机策略的收益，S3 使用修订版预测器。"
             "    B4 对应 BHB ≥ 3 mmol/L，浅绿色柱为加入固定权重模块前的修订版。", color=MUTED, fontsize=10.5)
    args.out.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(args.out/f"开发组五项基线对比.{extension}", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

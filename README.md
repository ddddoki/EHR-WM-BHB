# EHR-WM-BHB

稀疏电子病历下的血 β-羟丁酸（BHB）概率预测实验。2026-12-04 的实验在 MIMIC-IV v3.1 固定第 0 折上，比较 GRU-D、NCDSSM-NL、GraFITi、多任务高斯过程和 HealthArc。

## 世界模型蓝图实验 · 2026-12-04

这轮比较 S1、G4 和固定 D4 的分支、面板预训练与电解质报告读取效果。Bench A 使用全部 749 个训练窗口。Bench B 的自然缺测主分析包含 25 名内层验证患者。结果目录保留原定 1,024 条轨迹的评分、最高 1,048,576 条轨迹的复核、训练损失和单卡显存实测。

- [实验报告](experiments/bhb_blueprint_run_20261204/results/实验报告.md)
- [各项汇总数据与图表](experiments/bhb_blueprint_run_20261204/results)
- [完整实验数据包](experiments/bhb_blueprint_run_20261204/results/蓝图实验数据.zip) · [单文件 SHA-256 清单](experiments/bhb_blueprint_run_20261204/results/SHA256.json)

## 五个现有模型的基线实验 · 2026-12-04

- [实验报告与指标说明](experiments/bhb_five_20261204/results/五个基线对照实验报告.md)
- [五个模型的患者等权对照图](experiments/bhb_five_20261204/results/五个基线患者等权对照.png)
- [各模型的汇总数据](experiments/bhb_five_20261204/results)
- [本轮实验脚本快照](experiments/bhb_five_20261204/code)

`*-A.json` 记录截止时刻预测，使用 267 名训练患者的 749 个窗口、69 名验证患者。`*-B.json` 记录中间电解质报告的盲预测与揭示后预测，使用 124 名训练患者、28 名验证患者。CRPS 以 mmol/L 计，越低越好。报告收益为同一患者的盲预测 CRPS 减去读后 CRPS。

仓库保存患者等权的汇总统计。重新训练需要获授权的 MIMIC-IV 数据、原项目的分折和回放工具、第三方模型依赖。运行记录含分折和源码校验值。

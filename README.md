# EHR-WM-BHB

稀疏电子病历下的血 β-羟丁酸（BHB）概率预测实验。2026-12-04 的实验在 MIMIC-IV v3.1 固定第 0 折上，比较 GRU-D、NCDSSM-NL、GraFITi、多任务高斯过程和 HealthArc。

## CircuITS 与 EDDI 面板级适配 · 2026-12-04

CircuITS 预测电解质与未来血酮的联合分布，EDDI 在报告揭示前估计其信息价值。五项评测沿用同一患者分折和三个训练种子。

- [实验报告](experiments/bhb_circuits_eddi_20261204/results/实验报告.md) · [14 张汇总表与训练配置](experiments/bhb_circuits_eddi_20261204/results) · [完整数据包](experiments/bhb_circuits_eddi_20261204/results/两基线评测数据.zip)
- [6 个复现脚本](experiments/bhb_circuits_eddi_20261204/code)。评分和打包脚本使用原研究工作区的目录结构、获授权的病例分折和冻结预测。

## 扩大模型与化验预训练 · 2026-12-04

比较 1.43 万与 156.7 万参数的历史事件 Transformer，以及固定 D4 方向在 0、10、20 轮化验预训练下的表现。沿用同一批验证患者和九项评测，提供三个训练种子的评分、同人配对区间与百万轨迹复核。

- [实验报告与主表](experiments/bhb_large_pretrain_20261204/results/实验报告.md)
- [九项评测数据](experiments/bhb_large_pretrain_20261204/results) · [完整数据包](experiments/bhb_large_pretrain_20261204/results/大模型九项评测数据.zip)
- [模型与评分代码](experiments/bhb_large_pretrain_20261204/code)

## 九项评测 v2 · 2026-12-04

在原蓝图上加入高血酮事件概率、区间覆盖、同人遮挡、真实双终点变化、面板预测和模拟稳定性评测。首轮使用已训练的模型，在相同验证患者上计算配对差。

- [九项 Bench 的定义与评分规则](experiments/bhb_multibench_v2_20261204/results/评测方案.md)
- [首轮结果与模型对照](experiments/bhb_multibench_v2_20261204/results/首轮评分.md)
- [五个基线补评报告](experiments/bhb_five_supp_20261204/results/补充实验报告.md) · [11 张汇总表及数据包](experiments/bhb_five_supp_20261204/results)
- [汇总数据和图表](experiments/bhb_multibench_v2_20261204/results)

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

## 电解质报告更新模块 · 2026-12-04

[九项实验评分及配对结果](experiments/bhb_modular_report_20261204/results/实验报告.md) · [聚合数据](experiments/bhb_modular_report_20261204/results/模块改进九项评测.zip) · [模型代码](experiments/bhb_modular_report_20261204/code)

## 稀疏 EHR 患者加权分支 · 2026-12-04

[五项实验评分及配对结果](experiments/bhb_sparse_routing5_20261204/results/实验报告.md) · [聚合数据](experiments/bhb_sparse_routing5_20261204/results/五项评测数据.zip) · [模型代码](experiments/bhb_sparse_routing5_20261204/code)

## 稀疏血酮预测的读出层修订 · 2026-12-04

[实验报告](experiments/bhb_sparse_readout_20261204/results/实验报告.md) · [患者等权聚合评分](experiments/bhb_sparse_readout_20261204/results/血酮读出改进数据.zip) · [模型与推理代码](experiments/bhb_sparse_readout_20261204/code)

[稀疏血酮模型三卡复跑记录](experiments/bhb_sparse_readout_rerun_20261204/results/实验报告.md)

[稀疏血酮读报告修正的两项患者等权实验](experiments/bhb_report_risk_20261204/results/实验报告.md) · [配对评分与数据包](experiments/bhb_report_risk_20261204/results/报告读出实验聚合数据.zip)

[稀疏血酮风险读出与标准 Brier 评分](experiments/bhb_brier_pool_20261204/results/实验报告.md) · [配对评分与数据包](experiments/bhb_brier_pool_20261204/results/高血酮风险池聚合数据.zip)

[固定 50:50 血酮融合的外层留出评价](experiments/bhb_equal_pool_holdout_20261204/results/实验报告.md) · [配对评分与数据包](experiments/bhb_equal_pool_holdout_20261204/results/留出集汇总数据.zip)

[患者化验决定的高血酮概率权重与五档固定对照](experiments/bhb_history_risk_gate_20261204/results/实验报告.md) · [配对评分与数据包](experiments/bhb_history_risk_gate_20261204/results/风险分支汇总数据.zip)

[固定风险读出模块在五项评测中的同人对照](experiments/bhb_fixed_risk_five_20261204/results/实验报告.md) · [配对评分与数据包](experiments/bhb_fixed_risk_five_20261204/results/五项复评汇总数据.zip)

[开发组五项基线对比柱状图](experiments/bhb_fixed_risk_five_20261204/results/figures/开发组五项基线对比.png)

[固定读前校准的电解质报告更新分支：B2 与读后 CRPS](experiments/bhb_report_innovation_20261204/results/实验报告.md) · [配对结果](experiments/bhb_report_innovation_20261204/results/paired.csv)

[保留的报告分支五项同患者复评](experiments/bhb_innovation_five_20261204/results/实验报告.md) · [评分及基线排名](experiments/bhb_innovation_five_20261204/results/comparisons.csv)

[M1–M5 改版设计与折外标签核查](experiments/bhb_m1_m5_design_20261204/results) · [旧 D4 与保留分支的收益标签对照](experiments/bhb_m1_m5_design_20261204/results/training_label_audit.json)

## M1–M5 全流程与训练预算对照 · 2026-12-05

三个种子比较短训练、长训练、报告分布蒸馏和 16 成员集成，并单独检验事前选报规则。在同一批患者上复评五项指标及读后 CRPS。

[实验报告](experiments/bhb_full_m1_m5_20261205/results/实验报告.md) · [五项评分和配对区间](experiments/bhb_full_m1_m5_20261205/results) · [模型代码与运行说明](experiments/bhb_full_m1_m5_20261205/code)

[评测体系与七个基线的论文主指标](experiments/bhb_evaluation_endpoints_20261205/results/评测体系与基线主指标.md) · [同患者补评数据与固定预算曲线](experiments/bhb_evaluation_endpoints_20261205/results) · [冻结预测复评代码](experiments/bhb_evaluation_endpoints_20261205/code)

## 主模型与五个专用模型全量复评 · 2026-12-05

三种子在开发与已用外层患者上比较读后 CRPS、五个 bench、七种外部方法及固定读取预算。

[实验报告](experiments/bhb_six_revision_20261205/results/实验报告.md) · [主模型与全部外部对照](experiments/bhb_six_revision_20261205/results/main_vs_baselines.csv) · [五个专用模型的前后比较](experiments/bhb_six_revision_20261205/results/specialists.csv) · [冻结协议与代码](experiments/bhb_six_revision_20261205/code)

## 冻结主模型上的五种任务模块 · 2026-12-05

每项单独启用，逐窗验证零强度回到主模型，报告两个已用队列的患者配对差。[模型与结果](experiments/bhb_parent_addons_20261205/results/实验报告.md) · [配对区间](experiments/bhb_parent_addons_20261205/results/paired.csv) · [训练协议](experiments/bhb_parent_addons_20261205/code/protocol.json)

## 分阶段共享主模型 · 2026-12-05

[五阶段模型与基线对照](experiments/bhb_shared_stages_20261205/results/实验报告.md) · [患者配对增益](experiments/bhb_shared_stages_20261205/results/paired.csv)

## 稀疏血酮预测的报告分支修订 · 2026-12-05

[模型、五项评测与外部对照](experiments/bhb_robust_panel_20261205/results/实验报告.md) · [患者配对结果](experiments/bhb_robust_panel_20261205/results/paired.csv) · [预设训练协议](experiments/bhb_robust_panel_20261205/code/protocol.json)

## 校准电解质时保护血酮后验 · 2026-12-05

[分模块结果与七种外部基线](experiments/bhb_conditional_pool_20261205/results/实验报告.md) · [患者配对区间](experiments/bhb_conditional_pool_20261205/results/paired.csv)

## 从额外遮挡窗口学习血酮报告响应 · 2026-12-05

[五项评测、同预算选报与基线](experiments/bhb_latent_response_20261205/results/实验报告.md) · [患者配对区间](experiments/bhb_latent_response_20261205/results/paired.csv)

## 冻结 anchor 的门控诊断与两项基线比较 · 2026-12-05

[分模块复评和旧权重诊断](experiments/bhb_against_anchor_20261205/results/实验报告.md) · [读后 CRPS 对 MTGP、Brier 对 GRU-D](experiments/bhb_against_anchor_20261205/results/baseline_gaps.csv)

## 按外层误差修订 M2 与 M4 · 2026-12-05

[十折读出器与三种子复评](experiments/bhb_error_strata_20261205/results/实验报告.md) · [两项基线差距](experiments/bhb_error_strata_20261205/results/baseline_gaps.csv) · [患者分组汇总](experiments/bhb_error_strata_20261205/results/error_groups.csv)

## 统一 M1 与四个百万参数增量模块 · 2026-12-05

[分模块实验报告](experiments/bhb_unified_heads_20261205/results/实验报告.md) · [全量评分](experiments/bhb_unified_heads_20261205/results/scores.csv) · [患者配对区间](experiments/bhb_unified_heads_20261205/results/paired.csv)

## 固定 M1 和默认读报器的四模块复评

[五项比较](experiments/bhb_locked_reader_20261205/results/实验报告.md) · [评分表](experiments/bhb_locked_reader_20261205/results/five_benches.csv) · [配对区间](experiments/bhb_locked_reader_20261205/results/paired.csv)

## 稀疏病历的化验轨迹迁移与五项复评

[实验与误差分解](experiments/bhb_cohort_revision_20261205/results/实验报告.md) · [固定 M1 的五项比较](experiments/bhb_cohort_revision_20261205/results/retained_five_benches.csv) · [配对区间](experiments/bhb_cohort_revision_20261205/results/retained_paired.csv)

## 三个 M1 等权融合的固定组合

[固定组合与评测](experiments/bhb_fixed_three_prior_20261205/results/实验报告.md) · [两组五项比较](experiments/bhb_fixed_three_prior_20261205/results/five_benches.csv) · [配对区间](experiments/bhb_fixed_three_prior_20261205/results/paired.csv)

## B3 外层选报对照

[六种策略、同一读报器与患者配对差](experiments/bhb_b3_two_selectors_20261207/results/实验报告.md)

## M3 半预算边界的修订

[同一读报器的七种策略与外层配对差](experiments/bhb_m3_boundary_20261207/results/实验报告.md)

## 外层 B3 的新选报基线复评

[同一读报器下的 ACTMED、EIG-Cost 与 OracleImitator 对照](experiments/bhb_recent_b3_20261207/results/实验报告.md) · [全部配对差](experiments/bhb_recent_b3_20261207/results/outer_b3_pairwise.csv)

## VeriWorld · 报告价值预测与配对回放 · 2026-12-16

三轮实验分别检验模型能否利用报告改善预测、准确估计收益，以及在预算内优先选择报告。这三种能力可以分离。BHB 两个评价队列均曾参与模型改进，跨任务评估包含重叠人群，结果仅作探索性分析。

| 轮次 | 研究内容 | 归档 |
|---|---|---|
| R1 | BHB 估值校准、误差分解与四档预算 | [报告](experiments/veriworld_20261216_r1/results/实验报告.md) · [原始半预算对照图](experiments/veriworld_20261216_r1/results/figure3) · [代码](experiments/veriworld_20261216_r1/code) |
| R2 | 乳酸、镁、磷、肌酐复评与更新机制消融 | [报告](experiments/veriworld_20261216_r2/results/实验报告.md) · [跨任务结果](experiments/veriworld_20261216_r2/results/replication.csv) · [代码](experiments/veriworld_20261216_r2/code) |
| R3 | 价值分解纠偏、自适应更新与同均值对照 | [报告](experiments/veriworld_20261216_r3/results/实验报告.md) · [920 项统计量及区间](experiments/veriworld_20261216_r3/results/metrics.csv) · [代码](experiments/veriworld_20261216_r3/code) |

每轮的 results/SHA256.json 覆盖该轮代码和汇总文件。各轮报告可直接从公开统计量重建。完整回放另需获授权的 MIMIC-IV 环境与冻结模型。

## VeriWorld · 未来采血时间与合成真值检验 · 2026-12-17

移除未来目标采血时间后，读取报告仍改善乳酸和镁预测。半预算下，按 V 排序相对随机读取的增益在镁上为正，乳酸区间跨零。合成回放检验了两类误差的抵消、正交扰动和预算阈值附近的排序损失。

[实验报告](experiments/veriworld_p0_20261217_v1/results/实验报告.md) · [半预算对照图](experiments/veriworld_p0_20261217_v1/results/timing.pdf) · [临床回放](experiments/veriworld_p0_20261217_v1/results/timing.csv) · [合成检验](experiments/veriworld_p0_20261217_v1/results/regret.csv) · [复现代码](experiments/veriworld_p0_20261217_v1/code)

## VeriWorld · 世界模型对照与患者级五折复评 · 2026-12-17

比较 VeriWorld 直接估值、EHR-WM 和 Health-WM 任务适配版及现有基线。原外层验证与 132 人五折内部验证使用不同读报器，五折包含原外层患者。另对不提供未来采血时间的乳酸和镁任务重新训练三种骨干网络。

[实验报告](experiments/veriworld_wm_20261217_v1/results/实验报告.md) · [预算曲线](experiments/veriworld_wm_20261217_v1/results/selection.pdf) · [四档预算与配对差](experiments/veriworld_wm_20261217_v1/results/budget_runs.csv) · [较大样本任务](experiments/veriworld_wm_20261217_v1/results/larger_tasks.csv) · [复现说明](experiments/veriworld_wm_20261217_v1/code/README.md)

## VeriWorld · CRPS 估值与互信息融合 · 2026-12-17

同一个冻结读报器下，按预期 CRPS 降幅直接排序在 BHB 全预算平均收益上居首。取两种百分位中的较大值在半预算下得到最高点估计，与原版的配对差异区间跨零。另报告训练折外权重、逐一剔除、紧凑版和其他指标的复评。

[实验报告](experiments/veriworld_mi_fusion_20261217_v1/results/实验报告.md) · [预算曲线与配对差](experiments/veriworld_mi_fusion_20261217_v1/results/fusion.png) · [BHB 汇总](experiments/veriworld_mi_fusion_20261217_v1/results/bhb.csv) · [半预算邻域](experiments/veriworld_mi_fusion_20261217_v1/results/neighborhood.csv) · [复现代码](experiments/veriworld_mi_fusion_20261217_v1/code)

## VeriWorld · 四分之一预算下的排序与价值校正 · 2026-12-17

在 BHB 固定读报器的 25% 预算回放中，历史信息校正的收益为 0.11364，先验四分位距排序为 0.11258。配对差异区间跨零，更换读报器后未保持领先。各条规则单独评估，包含预算优化、机制消融和模拟精度检查。

[实验报告](experiments/veriworld_quarter_20261217_v1/results/实验报告.md) · [对比图](experiments/veriworld_quarter_20261217_v1/results/quarter.png) · [机制消融](experiments/veriworld_quarter_20261217_v1/results/alignment.csv) · [复核](experiments/veriworld_quarter_20261217_v1/results/sensitivity.csv) · [复现代码](experiments/veriworld_quarter_20261217_v1/code)

## VeriWorld · 统一预算自适应排序 · 2026-12-17

同一预算条件评分层在原版冻结读报器上取得四档高于论文对照的点估计。相对历史最高值前三档并列，75% 略低。配对区间均跨零，更换读报器后未保持优势。更正此前的四分之一预算比较，R3 单残差排序的 0.11482 高于历史校正的 0.11364。

[实验报告](experiments/veriworld_budget_adaptive_20261217_v1/results/实验报告.md) · [跨预算图](experiments/veriworld_budget_adaptive_20261217_v1/results/budget.png) · [逐档对照](experiments/veriworld_budget_adaptive_20261217_v1/results/support_frozen_tests.csv) · [评分函数](experiments/veriworld_budget_adaptive_20261217_v1/code/selector.py) · [复现说明](experiments/veriworld_budget_adaptive_20261217_v1/code)

## VeriWorld · 选读与全读的配对比较 · 2026-12-17

在原有 BHB 验证窗口中，50% 选读与全读的平均 CRPS 分别为 0.95666 和 0.96178 mmol/L。全读减选读的配对差为 0.00512（95% 区间 −0.05488 至 0.03870）。读取后 CRPS 升高的患者加权比例在选中组为 6.7%，跳过组为 53.3%。本次事后分析不能证明选读优于或非劣于全读。

[实验报告](experiments/veriworld_full_read_audit_20261217_v1/results/实验报告.md) · [结果图](experiments/veriworld_full_read_audit_20261217_v1/results/selective_vs_full.png) · [配对区间](experiments/veriworld_full_read_audit_20261217_v1/results/paired.csv) · [复核代码](experiments/veriworld_full_read_audit_20261217_v1/code)

## 2026-12-18 · VeriWorld 四指标预算自适应回放

在前 72 小时无同项结果的条件下，镁在四个预算点相对随机读取的逐点 95% 区间均高于零。允许近期结果时，乳酸、镁和磷酸盐也达到这一条件，肌酐在 25% 至 75% 三个预算点低于随机。完整模型相对直接按 V 排序的 32 个配对区间均包含零。BHB 本轮没有通过独立性核验的新增患者。

[实验报告](experiments/veriworld_p0_expand_20261218_v1/results/实验报告.md) · [预算曲线](experiments/veriworld_p0_expand_20261218_v1/results/budgets.svg) · [完整结果](experiments/veriworld_p0_expand_20261218_v1/results/results.csv) · [复现代码](experiments/veriworld_p0_expand_20261218_v1/code)


## 2026-12-18 · BHB 预算自适应选择器的患者级嵌套验证

在 132 名既有患者中，采用五个患者外折和四个内折重训读报器与完整预算选择器。四层重训版在 50% 预算下相对随机读取的 CRPS 收益为 0.0443，点态 95% 区间为 0.0124–0.0777，与固定 R 分支相同。紧凑版的区间跨零。四层重训版使用原生边际分布，未重建历史校准栈。本实验属于内部验证，仍使用已知目标采血时刻。

[实验报告](experiments/veriworld_nested_bhb_20261218_v1/results/实验报告.md) · [对照图](experiments/veriworld_nested_bhb_20261218_v1/results/nested.svg) · [四层重训](experiments/veriworld_nested_bhb_20261218_v1/results/large_results/results.csv) · [紧凑复核](experiments/veriworld_nested_bhb_20261218_v1/results/compact_results/results.csv) · [复现代码](experiments/veriworld_nested_bhb_20261218_v1/code)

## 2026-12-18 · BHB 多预算选择器的探索与稳定性核查

132 名既有患者的五折探索中，联合校准候选在四个预算下的收益点估计均超过上一轮 12 个对照。四档平均收益从 0.03732 提高至 0.05789。对各档最强对照的配对区间均跨零，在 132 次逐人删除检查中有 44 次仍同时领先。候选使用 MTGP 与实际采血时刻，经过三轮同队列探索选出。

[实验报告](experiments/veriworld_nested_upgrade_20261218_v1/results/实验报告.md) · [对照图](experiments/veriworld_nested_upgrade_20261218_v1/results/upgrade.svg) · [配对区间](experiments/veriworld_nested_upgrade_20261218_v1/results/results4/hurdles.csv) · [删除检查](experiments/veriworld_nested_upgrade_20261218_v1/results/deletions.csv) · [复现代码](experiments/veriworld_nested_upgrade_20261218_v1/code)

## 2026-12-18 · BHB 多预算排序稳定性与负收益筛查

在既有 132 名患者上复评 11 个变体。上一版在原四档均领先 12 个历史对照，在 14 档中领先 12 档。负收益筛查在 50% 预算增加收益 0.00152，在 75% 减少 0.00102。逐患者删除、同报告共享决策和配对区间均提示优势有限。保留上一版作后续验证候选。

[实验报告](experiments/veriworld_selection_stability_20261218_v1/results/实验报告.md) · [对照图](experiments/veriworld_selection_stability_20261218_v1/results/stability.svg) · [配对区间](experiments/veriworld_selection_stability_20261218_v1/results/risk_budgets.csv) · [收益分解](experiments/veriworld_selection_stability_20261218_v1/results/risk_accounting.csv) · [复现代码](experiments/veriworld_selection_stability_20261218_v1/code)

## 2026-12-18 · VeriWorld 预算门控的配对消融与跨预算迁移

在既有 132 名 BHB 患者上固定读报器和四个排序分支，预算门控相对内层选择的固定权重在四档平均增加 0.00847，配对 95% 区间为 [−0.00077, 0.01273]。与平均门控权重相比仅增加 0.00139。另附 14×14 迁移、截断点分析、直接效用学习、原双分支四指标复评和合成数据检验。

[实验报告](experiments/veriworld_budget_mechanism_20261218_v1/results/实验报告.md) · [对照图](experiments/veriworld_budget_mechanism_20261218_v1/results/mechanism.svg) · [配对区间](experiments/veriworld_budget_mechanism_20261218_v1/results/summary.csv) · [四指标复评](experiments/veriworld_budget_mechanism_20261218_v1/results/markers/markers.md) · [复现代码](experiments/veriworld_budget_mechanism_20261218_v1/code)

## 2026-12-18 · VeriWorld 采血时间盲测、组件消融与跨指标迁移

在 BHB 嵌套回放中检验去除未来采血时间和移除排序组件的影响，在四个其他指标的八项任务上检验四分支预算策略。

[实验报告](experiments/veriworld_p0_20261218_v2/实验报告.md) · [配对比较](experiments/veriworld_p0_20261218_v2/ablate/both/contrasts.csv) · [跨指标结果](experiments/veriworld_p0_20261218_v2/markers/results/gains.csv) · [复现说明](experiments/veriworld_p0_20261218_v2/BUILD.md)

## 2026-12-18 · VeriWorld 未知目标采血时间下的模拟估值与预算门控

比较模拟估值校准、向前积分的 GP、预算入选策略与对应消融。包含配对区间、患者删除敏感性以及表现更好的简单排序对照。

[实验报告](experiments/veriworld_p02_blind_20261218_v1/实验报告.md) · [配对比较](experiments/veriworld_p02_blind_20261218_v1/membership/paired.csv) · [估值误差](experiments/veriworld_p02_blind_20261218_v1/membership/calibration.csv) · [复现说明](experiments/veriworld_p02_blind_20261218_v1/BUILD.md)

## 2026-12-18 · VeriWorld 无 GP 的两阶段模拟估值和预算门控

未知未来采血时间下的四轮探索。比较两阶段校准、预算门控和历史信息回退，分解 50% 预算时的正收益和损失。

[实验报告](experiments/veriworld_nogp_20261218_v1/实验报告.md) · [配对比较](experiments/veriworld_nogp_20261218_v1/reliable/paired.csv) · [收益分解](experiments/veriworld_nogp_20261218_v1/diagnostic/switches.csv) · [复现说明](experiments/veriworld_nogp_20261218_v1/BUILD.md)

## 2026-12-18 · VeriWorld 冻结主模型与三项 P0 实验

在未知未来 BHB 采血时间、无 GP 的设定下，评价读报与估值模块，分解 50% 预算的差距，比较世界模型在共享读报器下的选读收益。

[实验报告](experiments/veriworld_frozen_p0_20261218_v1/实验报告.md) · [消融结果](experiments/veriworld_frozen_p0_20261218_v1/results/ablation/paired.csv) · [半预算分析](experiments/veriworld_frozen_p0_20261218_v1/results/half/paired.csv) · [世界模型比较](experiments/veriworld_frozen_p0_20261218_v1/results/world/gains.csv) · [运行说明](experiments/veriworld_frozen_p0_20261218_v1/BUILD.md)

## 2026-12-19 · VeriWorld 读前选择策略与直接回归基线

在未知未来采血时间的 BHB 配对回放中，新增岭回归、k 近邻和高斯核岭回归，比较 12 种策略的四档预算表现。

[实验报告](experiments/veriworld_selector_bench_20261219_v1/results/实验报告.md) · [对比图](experiments/veriworld_selector_bench_20261219_v1/results/comparison.png) · [预算收益](experiments/veriworld_selector_bench_20261219_v1/results/gains.csv) · [配对结果](experiments/veriworld_selector_bench_20261219_v1/results/paired.csv) · [运行说明](experiments/veriworld_selector_bench_20261219_v1/BUILD.md)

## 2026-12-19 · VeriWorld 三种能力的配对比较

在相同的五折患者划分上重新拟合三种外部 BHB 读报器，分别核对各自的全读收益以及 12 种策略在共同读报器上的估值和预算排序。

[实验报告](experiments/veriworld_capabilities_20261219_v1/results/实验报告.md) · [对比表](experiments/veriworld_capabilities_20261219_v1/results/table.png) · [数据](experiments/veriworld_capabilities_20261219_v1/results/table.csv) · [统计量和配对区间](experiments/veriworld_capabilities_20261219_v1/results/capabilities.csv) · [复现说明](experiments/veriworld_capabilities_20261219_v1/BUILD.md)

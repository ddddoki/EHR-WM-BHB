# VeriWorld · R3

从仓库根目录运行 `python -X utf8 experiments/veriworld_20261216_r3/code/report.py` 可仅用公开汇总文件重建本轮报告与 CSV，不需要患者数据。请保留三轮实验的相对目录结构。第三轮会复核第二轮的 58 项基线。

完整模型回放另需获授权的数据、原始冻结模型和私有缓存。设置环境变量 `VERIWORLD_FROZEN_ROOT` 指向私有模型根目录。单独复制各轮代码到私有工作区的同名目录运行，勿在公开检出目录生成缓存或提交个体级文件。

# 第三轮实验复跑

依赖第二轮同级代码、授权环境内已有的冻结缓存和第一轮 BHB 折外结果。模型不会重新训练，读前估值头和读后门控在 GPU 上独立拟合。不要将 PRIVATE、原始数据或逐例输出复制到本地。对已查看的汇总进行探索性扩展。

## 服务器

在获授权的私有工作区将三轮的代码分别放在同级的 veriworld_20261216_r1、veriworld_20261216_r2 和 veriworld_20261216_r3 目录。将 R2、R3 设为第二、三轮绝对路径，PY 设为包含 CUDA 版 PyTorch 和 NumPy 的 Python 解释器，VERIWORLD_FROZEN_ROOT 沿用第一轮的私有模型根目录。示例 GPU 编号是原始运行记录，复跑时按空闲资源选择。不要覆盖已有实验。

~~~bash
set -eu
umask 077
cd "$R2"
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES=4 "$PY" -u "$R3/prep.py" bhb 7 8 9 4 27 28 29 24 > "$R3/prep.log"
cd "$R3"
for script in fit check
do
 CUDA_VISIBLE_DEVICES=4 "$PY" -u "$script.py" outer dev 7 8 9 4 > "$script-A.log" &
 a=$!
 CUDA_VISIBLE_DEVICES=5 "$PY" -u "$script.py" 27 28 29 24 > "$script-B.log" &
 b=$!
 wait "$a"
 wait "$b"
done
CUDA_VISIBLE_DEVICES=5 "$PY" -u compare.py outer dev 7 8 9 4 27 28 29 24 > diagnostic.log
~~~

## 分析

prep 从冻结缓存读取数据并重建 BHB 的 D。fit 为主实验，check 和 compare 是主结果可见后追加的敏感性与同均值分析。GPU 双精度，五折患者划分种子 20261217，患者配对 bootstrap 种子 20261216。主实验候选岭系数 0.01、0.1、0.5、2、10、100、1e6。最后一项近似只拟合截距，但保留非零斜率，排序可与常数打平策略不同。每次拟合只使用训练折均值与尺度。相同的拟合流程用于所有评估设置。BHB 的训练来源是十折折外预测，另四项用已参与世界模型检查点筛选的验证集拟合纠偏模型。不能据此作独立确认。

指标 G10、G25、G50、G75 表示占不同预算时相对于随机读取的额外收益，所有策略统一使用原条件读取器。joint 为按 50% 预算选择并按指定强度更新时相对隐藏基线的绝对收益。percent 为全读时相对隐藏基线的百分比改善，差值单位为百分点。前缀 adaptive 是截断仿射门控，bounded 是非线性补充实验。mse 越小越好，bias 是预测收益减真实收益的加权均值。收益类指标越大越好。计量单位与上一轮相同。

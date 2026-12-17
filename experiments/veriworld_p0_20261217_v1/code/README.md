# VeriWorld P0 复现

合成实验仅需 Python 和 NumPy。在空目录中运行 synthetic.py 得到 synthetic.csv、regret.csv、coverage.csv。用 Matplotlib 运行 figure.py 可从归档的 ../results/timing.csv 生成同目录下的图。临床回放仅在有权访问 MIMIC-IV v3.1 的私有环境中运行。禁止上传个体数据、预测及权重。

## 临床复跑

参见 [R2 代码说明](../../veriworld_20261216_r2/code/README.md)。在独立私有目录中准备同级 veriworld_20261216_r2，包含原始 world.py、cases_PRIVATE.bin、任务 7 和 8 的三种子冻结权重及对应回放 npz。将本目录的 Python 脚本复制到全新的私有工作目录。旧检查点会被复用，务必保持新目录为空。选择有余量的 GPU 并显式设置 CUDA_VISIBLE_DEVICES。

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ln -s ../veriworld_20261216_r2/cases_PRIVATE.bin .
python -Bu world.py 7 8
python -Bu evaluate.py 7 8
python -Bu match.py
python -Bu paired.py
python -Bu synthetic.py
```

本次使用 Python 3.11.16、NumPy 2.0.2、PyTorch 2.5.1+cu124 和一张共享 NVIDIA L20。训练和模型回放用 GPU，配对重采样及离散合成实验用单线程 CPU。训练与首次评分共约 69 秒。固定种子 1204、4921、7351，AdamW 最多 16 轮，按验证损失选择。乳酸最优轮次依次为 15、16、13，镁为 15、15、16。每次估值采用两个独立扰动的 256 点 Sobol 序列。

world.py 使用与 R2 相同的结构，在构造查询时移除目标时间信息。evaluate.py 先保存只依赖读前信息的分数，再计算揭示后收益。match.py 按原始批大小 64 和 256 验证已知时间归档，核对划分和非时间输入，训练验证集上的简单回归。若改变批大小或硬件，数值复核可能未通过，须先检查差异。paired.py 仅对已知时间版载入 short。4,000 次配对抽样使用随机种子 20261217 加任务号，仅在本次复评中共用患者权重，因此旧版区间与本轮可能略有差异。

synthetic.py 使用随机种子 20261217。regret.csv 的 cutoff_rhs 为最优与当前分配差绝对值乘以到真实阈值距离的总体均值。bound 为估值均方误差乘以两倍较小预算份额后的平方根。coverage.csv 报告各个样本量下均值加减 1.959964 倍样本标准误的经验覆盖率。

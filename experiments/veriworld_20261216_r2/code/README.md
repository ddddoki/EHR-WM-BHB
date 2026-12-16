# VeriWorld · R2

从仓库根目录运行 `python -X utf8 experiments/veriworld_20261216_r2/code/report.py` 可仅用公开汇总文件重建本轮报告与 CSV，不需要患者数据。请保留三轮实验的相对目录结构。第三轮会复核第二轮的 58 项基线。

完整模型回放另需获授权的数据、原始冻结模型和私有缓存。设置环境变量 `VERIWORLD_FROZEN_ROOT` 指向私有模型根目录。单独复制各轮代码到私有工作区的同名目录运行，勿在公开检出目录生成缓存或提交个体级文件。

# VeriWorld 第二轮实验复跑

仅适用于具有受控 MIMIC-IV v3.1 访问权限的研究环境。使用单独私有目录，umask 077。保留原始数据及患者级文件在授权环境内。本归档不含未纳入分析的补充审核脚本。原 BHB 依赖同级 veriworld_20261216_r1 的冻结输出。跨任务不使用原 BHB 患者。

1. 使用配置了 NumPy、PyTorch 和 CUDA 的 Python 环境以及 g++。设置 T 为 MIMIC-IV v3.1 的 hosp 目录。以 g++ -std=c++17 -O3 加 -lz 分别编译 scan.cpp、flags.cpp、cohorts.cpp 到同名可执行文件。先跑 ./scan "$T/labevents.csv.gz" 和 ./flags "$T/labevents.csv.gz"，再跑 ./cohorts "$T/patients.csv.gz" "$T/admissions.csv.gz"。验证排除了 1819 名有 BHB 的患者，测试人数与 replication.csv 一致。
2. 查询 nvidia-smi，显式设置 CUDA_VISIBLE_DEVICES 到空闲卡。以下各脚本会先做梯度检查。可以按任务分卡，避免同一任务重复启动。使用全新目录，因为 world.py 会跳过已有检查点。
3. 在当前作业目录中按顺序执行以下命令。脚本必须位于该目录。这里的 4、7、8、9 分别表示肌酐、乳酸、镁、磷，编号加 20 表示允许既往结果。

```bash
python -u world.py 4 7 8 9 24 27 28 29
python -u evaluate.py 4 7 8 9 24 27 28 29
python -u stats.py outer dev 4 7 8 9 24 27 28 29
python -u extras.py outer dev 4 7 8 9 24 27 28 29
python -u sensitivity.py 4 7 8 9 24 27 28 29
python -u collect.py
```

4. 在 results/logs 下放置汇总的 aggregate.json、sensitivity.json 以及 cohorts.log，然后运行本目录的 report.py。原始记录、患者级预测、权重和受限审核材料不包含在这些汇总内。
5. 配置为本轮探索版本。统计量对校准器和检查点条件化。用于论文前需另外锁定队列、窗口、模型和主要对照，尤其不能将已查看的 BHB 补充样本当作未接触的数据。

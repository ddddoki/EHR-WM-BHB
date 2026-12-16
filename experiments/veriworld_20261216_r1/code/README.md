# VeriWorld · R1

从仓库根目录运行 `python -X utf8 experiments/veriworld_20261216_r1/code/report.py` 可仅用公开汇总文件重建本轮报告与 CSV，不需要患者数据。请保留三轮实验的相对目录结构。第三轮会复核第二轮的 58 项基线。

完整模型回放另需获授权的数据、原始冻结模型和私有缓存。设置环境变量 `VERIWORLD_FROZEN_ROOT` 指向私有模型根目录。单独复制各轮代码到私有工作区的同名目录运行，勿在公开检出目录生成缓存或提交个体级文件。

本轮为内部复评，未上传受限数据。完整实验仅限获授权的原研究环境复跑。请使用新的非共享作业目录，避免覆盖既有结果。

1. 从本地工作区根目录运行 code/reference.py，准备已归档的权重、匿名分组和冻结排序参考表。两个 PRIVATE 文件只在受控环境使用。
2. 将以上两个文件与本目录脚本置于 node1 私有目录。沿用 ehr-world-model 环境及原始冻结文件目录。先确认 GPU 空闲并通过 CUDA_VISIBLE_DEVICES 指定空闲 GPU。运行 frozen.py 做梯度检查，随后运行 replay.py。
3. 在三张空闲卡上分别运行 train_oof.py 1204、train_oof.py 4921、train_oof.py 7351。确认三个任务均输出 train_ready 后，依次运行 align.py、controls_locked.py 和 statistics_replay.py。前三个种子的训练模型是已有存档，本次重建折外预测并重新拟合消融模型。
4. 只复制汇总 JSON 至本地结果目录，将汇总文件放入 results 后执行本目录的 report.py 生成报告和两个表格。所有 PRIVATE 文件均不得发布。

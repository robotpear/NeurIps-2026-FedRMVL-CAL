# FedRMVL-CAL

[English](README.md) · **简体中文**

论文 **Reliable Federated Multi-View Learning via Conflict-Aware Evidence Calibration**（NeurIPS 2026）的代码实现。作者为 Daoyuan Li、Zuyuan Yang、Hao Yang 和 Jiawen Kang。

FedRMVL-CAL 为每个视图训练一个证据分类器。客户端在本地预留样本上进行校准，并上传采样后的证据。服务器通过自适应证据融合（AEF）聚合这些证据，再将融合证据和冲突信息广播给客户端，供下一轮训练使用。

## 方法概览

[![FedRMVL-CAL 框架流程图，涵盖本地校准与证据学习、证据压缩上传及服务器自适应融合](docs/figures/fedrmvl-cal-framework.png)](docs/figures/fedrmvl-cal-framework.png)

*论文图 2。FedRMVL-CAL 的训练和通信流程。*

[![冲突示意图，展示两个未经校准的视图分类器对家猫和美洲狮的预测冲突如何被放大](docs/figures/conflict-illustration.png)](docs/figures/conflict-illustration.png)

*论文图 1。未经校准的预测可能放大跨视图冲突。*

## 安装与数据

使用 Python 3.11，在仓库根目录安装指定版本的依赖。

```bash
python -m pip install -r requirements.txt
```

将 Caltech101-20 特征文件放在 `datasets/Caltech101-20.mat`。输入为预处理好的 MATLAB 文件，包含 `x1_train`、`x1_test`、`x2_train`、`x2_test` 等特征矩阵，以及共享的标签数组 `gt_train` 和 `gt_test`。每行对应一个样本，同一划分内各视图必须使用相同的样本顺序。标签是从 0 或 1 开始的连续整数。

可以用 `--dataset` 选择其他数据集，也可以用 `--data-path` 指定已有文件。[数据集配置](config/dataset_config.py) 列出了可选名称、特征维度、类别数和默认批大小。数据文件保存在本地。

## 训练与验证

```bash
# 在 CPU 上快速验证
python fed_train.py --dataset Caltech101-20 --epochs 2 --device cpu --output-dir runs/smoke

# 完整实验
python fed_train.py --dataset Caltech101-20 --output-dir runs/clean

# 最多对两个测试视图加入高斯噪声
python fed_train.py --dataset Caltech101-20 --enable_view_noise 1 --noise_sigma 1.0 --noise_ratio 0.5 --output-dir runs/noisy
```

默认设置为 300 轮通信和随机种子 52。Adam 的学习率为 `0.01`，权重衰减为 `1e-4`。程序使用 MATLAB 文件中已有的训练和测试划分，再从训练集中预留 10% 的样本用于校准。有 CUDA 时默认使用 GPU，否则使用 CPU。

| 设置 | 命令行选项 | 默认值 |
| --- | --- | ---: |
| 通信轮数 | `--epochs` | 300 |
| 校准数据比例 | `--beta` | 0.1 |
| Pinball 损失分位数 | `--tau` | 0.1 |
| 校准损失权重 | `--mu1` | 1 |
| 全局对齐权重 | `--lambda_g` | 0.1 |
| 每次上传的证据行数上限 | `--compress_dim` | 3000 |

运行 `python fed_train.py --help` 查看全部选项。`--use_nonconformity 0` 可关闭校准损失，`--uncertainty_sampling 0` 可切换为均匀采样。

测试时对同一样本的各视图 Dirichlet 浓度取均值，并报告准确率、负对数似然（NLL）、Brier 分数和期望校准误差（ECE）。经验覆盖率与平均预测集合大小按固定概率阈值 0.1 计算。

## 结果文件

以下路径均相对于 `--output-dir`。

| 文件 | 内容 |
| --- | --- |
| `results/<dataset>_acc_values.npy` | 各轮测试准确率 |
| `results/<dataset>_conflict_matrix.npy` | 最后一轮训练各视图之间的冲突矩阵 |
| `reliable/reliable_<dataset>.pdf` | 最后一轮可靠性图 |
| `uncertainty/<dataset>_uncertainty_hist.png` | 最后一轮测试不确定性直方图 |

```bash
python conflictplot.py --input runs/clean/results/Caltech101-20_conflict_matrix.npy
```

## 引用

```bibtex
@inproceedings{li2026fedrmvlcal,
  title     = {Reliable Federated Multi-View Learning via Conflict-Aware Evidence Calibration},
  author    = {Li, Daoyuan and Yang, Zuyuan and Yang, Hao and Kang, Jiawen},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

代码采用 [MIT 许可证](LICENSE)。

# FedRMVL-CAL

**English** · [简体中文](README.zh-CN.md)

Implementation of **Reliable Federated Multi-View Learning via Conflict-Aware Evidence Calibration** (NeurIPS 2026) by Daoyuan Li, Zuyuan Yang, Hao Yang, and Jiawen Kang.

FedRMVL-CAL trains one evidential classifier per view. Clients calibrate on held-out local samples and upload selected evidence rows. The server uses adaptive evidence fusion (AEF) to combine those rows and broadcasts fused evidence and conflict information for the next round.

## Method

[![Framework diagram showing local calibration and evidential learning, compressed uploads, and server-side adaptive evidence fusion](docs/figures/fedrmvl-cal-framework.png)](docs/figures/fedrmvl-cal-framework.png)

*Figure 2 from the paper. FedRMVL-CAL training and communication workflow.*

[![Two uncalibrated view-specific classifiers produce increasingly conflicting cat and puma predictions](docs/figures/conflict-illustration.png)](docs/figures/conflict-illustration.png)

*Figure 1 from the paper. Uncalibrated predictions can amplify cross-view conflict.*

## Installation and data

Use Python 3.11 and install the pinned dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

Place the Caltech101-20 feature file at `datasets/Caltech101-20.mat`. The repository expects a prepared MATLAB file with matrices `x1_train`, `x1_test`, `x2_train`, `x2_test`, and so on, and shared label arrays `gt_train` and `gt_test`. Each row represents one sample. All views within a split must have the same sample order. Labels are consecutive integers starting at 0 or 1.

Select another dataset with `--dataset` or point to an existing file with `--data-path`. [Dataset configuration](config/dataset_config.py) defines the available names, feature dimensions, class counts, and batch sizes. Data files are kept locally.

## Training and evaluation

```bash
# CPU smoke test
python fed_train.py --dataset Caltech101-20 --epochs 2 --device cpu --output-dir runs/smoke

# Full experiment
python fed_train.py --dataset Caltech101-20 --output-dir runs/clean

# Gaussian noise in up to two test views
python fed_train.py --dataset Caltech101-20 --enable_view_noise 1 --noise_sigma 1.0 --noise_ratio 0.5 --output-dir runs/noisy
```

The default run uses 300 communication rounds, seed 52, and Adam with learning rate `0.01` and weight decay `1e-4`. It reserves 10% of the supplied training split for calibration. The implementation uses the train/test split supplied in the MATLAB file. Device selection defaults to CUDA when available and otherwise uses CPU.

| Setting | CLI option | Default |
| --- | --- | ---: |
| Communication rounds | `--epochs` | 300 |
| Calibration fraction | `--beta` | 0.1 |
| Pinball quantile | `--tau` | 0.1 |
| Calibration loss weight | `--mu1` | 1 |
| Global alignment weight | `--lambda_g` | 0.1 |
| Maximum evidence rows per upload | `--compress_dim` | 3000 |

Run `python fed_train.py --help` for all options. Set `--use_nonconformity 0` to disable the calibration loss or `--uncertainty_sampling 0` to sample upload rows uniformly.

The test pipeline averages same-sample Dirichlet concentrations across views and reports accuracy, negative log-likelihood (NLL), Brier score, and expected calibration error (ECE). Empirical coverage and average prediction-set size use a fixed probability threshold of 0.1.

## Outputs

The following paths are relative to `--output-dir`.

| Output | Contents |
| --- | --- |
| `results/<dataset>_acc_values.npy` | Test accuracy by round |
| `results/<dataset>_conflict_matrix.npy` | Pairwise view conflict from the final training round |
| `reliable/reliable_<dataset>.pdf` | Final reliability diagram |
| `uncertainty/<dataset>_uncertainty_hist.png` | Final test uncertainty histogram |

```bash
python conflictplot.py --input runs/clean/results/Caltech101-20_conflict_matrix.npy
```

## Citation

```bibtex
@inproceedings{li2026fedrmvlcal,
  title     = {Reliable Federated Multi-View Learning via Conflict-Aware Evidence Calibration},
  author    = {Li, Daoyuan and Yang, Zuyuan and Yang, Hao and Kang, Jiawen},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

Code is available under the [MIT License](LICENSE).

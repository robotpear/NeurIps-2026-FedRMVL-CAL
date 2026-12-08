import argparse
from pathlib import Path
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from client import Client, ce_loss
from config.dataset_config import DATASET_CONFIGS, DEFAULT_DATASET
from conformal_score import compute_loss_scores_nonconformity
from cov import evaluate_classification_coverage, get_avg_set_size
from data2 import Client_data
from online_quantile import P2QuantileEstimator
from reliableplot import compute_confidence_and_accuracy, generate_reliability_diagrams, save_uncertainty_plot
from server import AdaptiveEvidenceFusion, build_evidence_packet, compute_pairwise_conflict_matrix


DEFAULT_SEED = 52
PROJECT_ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def split_train_conformal_indices(targets, beta, classnum):
    """Reserve at least one training sample per class and prefer class diversity in calibration."""
    desired_size = max(int(beta * len(targets)), 1)
    shuffled = [np.random.permutation(np.flatnonzero(targets == cls)) for cls in range(classnum)]
    eligible = [cls for cls, indices in enumerate(shuffled) if len(indices) >= 2]
    selected = set(np.random.permutation(eligible)[:desired_size])

    conformal = [indices[0] for cls, indices in enumerate(shuffled) if cls in selected]
    extra_pool = np.concatenate([
        indices[int(cls in selected):-1] for cls, indices in enumerate(shuffled)
    ])
    extra_count = desired_size - len(conformal)
    conformal.extend(np.random.permutation(extra_pool)[:extra_count])
    conformal = np.asarray(conformal, dtype=np.int64)
    if not len(conformal):
        raise ValueError("The calibration split needs at least one class with two training samples.")

    train = np.setdiff1d(np.arange(len(targets)), conformal)
    return train, conformal


def build_loaders(args, cfg):
    dims = cfg["dims"]
    noisy_views = set()
    if args.enable_view_noise:
        noisy_views = set(np.random.choice(len(dims), size=min(2, len(dims)), replace=False))

    train_sets, test_sets = [], []
    for view, dim in enumerate(dims, start=1):
        train = Client_data(args.data_path, view)
        test = Client_data(
            args.data_path,
            view,
            train=False,
            add_noise=view - 1 in noisy_views,
            sigma=args.noise_sigma,
            noise_ratio=args.noise_ratio,
        )
        if train.X.shape[1] != dim or test.X.shape[1] != dim:
            raise ValueError(f"View {view} must have {dim} features in both splits.")
        train_sets.append(train)
        test_sets.append(test)

    train_labels = train_sets[0].y
    test_labels = test_sets[0].y
    if not np.array_equal(np.unique(train_labels), np.arange(cfg["classnum"])):
        raise ValueError(f"Training labels must include all {cfg['classnum']} configured classes.")
    if np.any((test_labels < 0) | (test_labels >= cfg["classnum"])):
        raise ValueError(f"Test labels must be in [0, {cfg['classnum'] - 1}].")

    # Every view uses the same split and row order across rounds so packets can
    # address the same training sample by row index.
    if args.split_conformal:
        train_idx, conf_idx = split_train_conformal_indices(train_labels, args.beta, cfg["classnum"])
        missing = np.setdiff1d(np.arange(cfg["classnum"]), train_labels[conf_idx])
        if missing.size:
            warnings.warn(f"Calibration split missing classes: {missing.tolist()}")
        train_bs = max(1, int((1 - args.beta) * args.train_bs))
        conf_bs = max(1, int(args.beta * args.train_bs))
        conformal_loaders = [DataLoader(Subset(view, conf_idx.tolist()), batch_size=conf_bs) for view in train_sets]
    else:
        train_idx = np.arange(len(train_labels))
        train_bs = args.train_bs
        conformal_loaders = [None] * len(dims)

    shared_order = np.random.permutation(train_idx).tolist()
    train_loaders = [DataLoader(Subset(view, shared_order), batch_size=train_bs) for view in train_sets]
    test_loaders = [DataLoader(view, batch_size=args.test_bs) for view in test_sets]
    return train_loaders, test_loaders, conformal_loaders


def use_calibration_loss(args):
    return args.split_conformal and args.use_nonconformity and args.mu1 > 0


def calibration_loss(evidence, labels, args, tracker, prior, update_tracker):
    return compute_loss_scores_nonconformity(
        evidence,
        labels,
        tau=args.tau,
        eta=args.eta_cali,
        conflict_prior=prior,
        quantile_tracker=tracker,
        update_tracker=update_tracker,
    )


def local_round(model, train_loader, conformal_loader, args, tracker, round_idx, packet):
    model.train()
    local_alphas, losses = [], []
    for data, target in train_loader:
        alpha, _, loss = model(data.to(args.device), target.to(args.device), round_idx)
        local_alphas.append(alpha)
        losses.append(loss)

    local_alpha = torch.cat(local_alphas)
    combined_loss = torch.cat(losses).mean()

    if conformal_loader is not None and use_calibration_loss(args):
        # Calibration rows belong to a separate split. Use the broadcast mean
        # conflict as their prior, so training indices never cross split boundaries.
        prior = None if packet is None else packet.mean_conflict
        penalties = []
        for data, target in conformal_loader:
            evidence = model.infer(data.to(args.device))
            loss = calibration_loss(evidence, target.to(args.device), args, tracker, prior, update_tracker=True)
            penalties.append(loss * target.numel())
        combined_loss = combined_loss + args.mu1 * torch.stack(penalties).sum() / len(conformal_loader.dataset)

    if packet is not None and args.lambda_g > 0:
        global_alpha = packet.reconstruct_alpha(len(train_loader.dataset), args.global_align_mean_only)
        # The broadcast is a fixed target. Gradients update the local probabilities.
        alignment = F.kl_div(
            F.log_softmax(local_alpha, dim=1),
            F.softmax(global_alpha, dim=1),
            reduction="batchmean",
        )
        combined_loss = combined_loss + args.lambda_g * alignment

    return local_alpha.detach(), combined_loss


@torch.no_grad()
def run_test(models, test_loaders, args, cfg, tracker, packet, round_idx):
    for model in models:
        model.eval()

    probabilities, labels, uncertainties = [], [], []
    loss_sum = torch.zeros((), device=args.device)
    prior = packet.mean_conflict
    step = round_idx + 1
    for view_batches in zip(*test_loaders, strict=True):
        target = view_batches[0][1].to(args.device)
        alphas, local_losses = [], []
        for model, (data, _) in zip(models, view_batches, strict=True):
            alpha, evidence, loss = model(data.to(args.device), target, step)
            alphas.append(alpha)
            loss = loss.mean()
            if use_calibration_loss(args):
                loss = loss + args.mu1 * calibration_loss(evidence, target, args, tracker, None, update_tracker=False)
            local_losses.append(loss)

        # Aggregate concentrations from the same held-out rows across views.
        # Training packets share only their mean conflict with the test split.
        fused_alpha = torch.stack(alphas).mean(dim=0).clamp(1.0 + 1e-6, 1e6)
        global_loss = ce_loss(target, fused_alpha, cfg["classnum"], step, args.lambda_epochs).mean()
        batch_loss = torch.stack(local_losses).sum() + args.lambda_g * global_loss
        if use_calibration_loss(args):
            batch_loss = batch_loss + args.mu1 * calibration_loss(
                fused_alpha - 1.0, target, args, tracker, prior, update_tracker=False
            )

        loss_sum += batch_loss * target.numel()
        probabilities.append(F.softmax(fused_alpha, dim=1))
        labels.append(target)
        uncertainties.append(cfg["classnum"] / fused_alpha.sum(dim=1))

    predictions = torch.cat(probabilities).cpu().numpy().astype(np.float64)
    targets = torch.cat(labels).cpu().numpy()
    uncertainty = torch.cat(uncertainties).cpu().numpy()
    true_prob = predictions[np.arange(len(targets)), targets]
    accuracy = np.mean(predictions.argmax(axis=1) == targets)
    nll = -np.log(np.clip(true_prob, np.finfo(np.float64).eps, 1.0)).mean()
    brier = np.mean(np.sum(predictions ** 2, axis=1) - 2 * true_prob + 1)
    confidence, bin_accuracy, counts = compute_confidence_and_accuracy(predictions, targets, num_bins=10)
    ece = float(np.average(np.abs(bin_accuracy - confidence), weights=counts))

    if step == args.epochs:
        generate_reliability_diagrams(confidence, bin_accuracy, counts, ece, args.dataset, args.output_dir / "reliable")
        evaluate_classification_coverage(predictions, targets)
        get_avg_set_size(predictions)
        save_uncertainty_plot(uncertainty, args.dataset, args.output_dir / "uncertainty")

    return loss_sum.item() / len(targets), accuracy, nll, brier, ece


def fedtrain(args, cfg, models, optimizers, loaders):
    train_loaders, test_loaders, conformal_loaders = loaders
    tracker = P2QuantileEstimator(args.tau)
    fusion = AdaptiveEvidenceFusion(cfg["classnum"], eta=args.eta_aef)
    schedulers = [StepLR(opt, step_size=50, gamma=0.9) for opt in optimizers]  # Decay every 50 rounds.
    packet = None
    results = []

    with tqdm(range(args.epochs), desc="Training Progress") as progress:
        for round_idx in progress:
            for optimizer in optimizers:
                optimizer.zero_grad()

            alphas, losses = [], []
            for model, train, conformal in zip(models, train_loaders, conformal_loaders, strict=True):
                alpha, loss = local_round(model, train, conformal, args, tracker, round_idx, packet)
                alphas.append(alpha)
                losses.append(loss)
            packet = build_evidence_packet(
                alphas, fusion, packet, args.compress_dim, args.uncertainty_sampling, DEFAULT_SEED, round_idx
            )
            torch.stack(losses).mean().backward()
            for optimizer, scheduler in zip(optimizers, schedulers, strict=True):
                optimizer.step()
                scheduler.step()

            loss, acc, nll, brier, ece = run_test(models, test_loaders, args, cfg, tracker, packet, round_idx)
            results.append((acc, nll, brier, ece))
            progress.set_postfix(Acc=f"{acc:.4f}", Loss=f"{loss:.4f}", ECE=f"{ece:.4f}",
                                 LR=f"{schedulers[0].get_last_lr()[0]:.6f}")
            if use_calibration_loss(args) and (round_idx + 1) % 5 == 0:
                quantile = tracker.current_value(default=args.tau)
                tqdm.write(f"[Quantile] round={round_idx + 1}, tau={args.tau:.4f}, q_hat={quantile:.6f}")

    conflict_matrix = compute_pairwise_conflict_matrix(alphas, cfg["classnum"])
    return np.asarray(results), conflict_matrix


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate FedRMVL-CAL.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=sorted(DATASET_CONFIGS), default=DEFAULT_DATASET,
                        help="Dataset configuration.")
    parser.add_argument("--data-path", type=Path,
                        help="Override the configured MATLAB file, including prepared noisy datasets.")
    parser.add_argument("--device", default="auto", help="PyTorch device (auto selects CUDA if available).")
    parser.add_argument("--output-dir", type=Path, default=Path("."), help="Root directory for experiment outputs.")
    parser.add_argument("--train_bs", type=int, help="Training batch size before the calibration split.")
    parser.add_argument("--test_bs", type=int, help="Test batch size.")
    parser.add_argument("--epochs", type=int, default=300, help="Number of communication rounds.")
    parser.add_argument("--lambda-epochs", type=int, default=1000, help="Annealing horizon for the evidential KL term.")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate for the client optimizers.")
    parser.add_argument("--split_conformal", type=int, choices=(0, 1), default=1, help="Enable the calibration split.")
    parser.add_argument("--mu1", type=float, default=1, help="Weight of the conformal calibration loss.")
    parser.add_argument("--lambda_g", type=float, default=0.1, help="Weight of the global alignment loss.")
    parser.add_argument("--compress_dim", type=int, default=3000, help="Maximum number of evidence rows in each upload.")
    parser.add_argument("--uncertainty_sampling", type=int, choices=(0, 1), default=1,
                        help="Sample uploaded rows by uncertainty (1) or uniformly (0).")
    parser.add_argument("--beta", type=float, default=0.1, help="Fraction of the training split reserved for calibration.")
    parser.add_argument("--use_nonconformity", type=int, choices=(0, 1), default=1,
                        help="Enable the nonconformity-based calibration loss.")
    parser.add_argument("--tau", type=float, default=0.1, help="Quantile level for the pinball loss.")
    parser.add_argument("--enable_view_noise", type=int, choices=(0, 1), default=0,
                        help="Inject Gaussian noise into up to two randomly selected test views.")
    parser.add_argument("--noise_ratio", type=float, default=0.5, help="Fraction of test rows perturbed per noisy view.")
    parser.add_argument("--noise_sigma", type=float, default=1.0, help="Standard deviation of added Gaussian noise.")
    parser.add_argument("--eta_aef", type=float, default=1, help="Scale of the AEF historical conflict prior.")
    parser.add_argument("--eta_cali", type=float, default=1, help="Scale of the conflict prior in calibration.")
    parser.add_argument("--global_align_mean_only", type=int, choices=(0, 1), default=0,
                        help="Align to the broadcast mean (1) or reconstruct sampled concentrations (0).")
    args = parser.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    args.data_path = args.data_path if args.data_path is not None else PROJECT_ROOT / cfg["data_path"]
    args.train_bs = cfg["train_bs"] if args.train_bs is None else args.train_bs
    args.test_bs = cfg["test_bs"] if args.test_bs is None else args.test_bs
    for name in ("epochs", "lambda_epochs", "compress_dim", "train_bs", "test_bs"):
        if getattr(args, name) < 1:
            parser.error(f"{name} must be at least 1.")
    if args.split_conformal and not 0 < args.beta < 1:
        parser.error("--beta must be between 0 and 1 when the calibration split is enabled.")
    if not 0 <= args.noise_ratio <= 1 or args.noise_sigma < 0:
        parser.error("--noise_ratio must be in [0, 1] and --noise_sigma must be nonnegative.")
    if args.lr <= 0 or min(args.mu1, args.lambda_g, args.eta_aef, args.eta_cali) < 0:
        parser.error("--lr must be positive. Loss weights and conflict scales must be nonnegative.")

    tau_clipped = float(np.clip(args.tau, 1e-3, 1 - 1e-3))
    if tau_clipped != args.tau:
        warnings.warn(f"tau clipped to [0.001, 0.999] from {args.tau}.")
        args.tau = tau_clipped
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = torch.device(args.device)
    if args.device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select --device cpu or install a CUDA-enabled PyTorch build.")
    return args, cfg


def main():
    args, cfg = parse_args()
    set_seed(DEFAULT_SEED)
    loaders = build_loaders(args, cfg)
    models = [Client(cfg["classnum"], dim, args.lambda_epochs).to(args.device) for dim in cfg["dims"]]
    # Adam L2 regularization coefficient used for all views.
    optimizers = [Adam(model.parameters(), lr=args.lr, weight_decay=1e-4) for model in models]
    results, matrix = fedtrain(args, cfg, models, optimizers, loaders)

    acc, nll, brier, ece = results.T
    last_acc = acc[-5:]
    print(f"Final accuracy: last {len(last_acc)} rounds mean={last_acc.mean():.4f}, "
          f"std={last_acc.std():.4f}, max={acc.max():.4f}")
    print(f"Minimum NLL: {nll.min():.4f} | Minimum Brier score: {brier.min():.4f}")
    for step in range(max(0, len(acc) - 5), len(acc)):
        print(f"Round {step + 1}: ECE={ece[step]:.4f}, NLL={nll[step]:.4f}")

    result_dir = args.output_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    np.save(result_dir / f"{args.dataset}_acc_values.npy", acc)
    matrix_path = result_dir / f"{args.dataset}_conflict_matrix.npy"
    np.save(matrix_path, matrix)
    print(f"Conflict matrix saved: {matrix_path}")


if __name__ == "__main__":
    main()

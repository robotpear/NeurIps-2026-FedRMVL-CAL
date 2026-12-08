from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter


def compute_confidence_and_accuracy(predictions, targets, num_bins=10):
    """Return mean confidence, accuracy and count for each equal-width bin."""
    confidences = predictions.max(axis=1)
    correct = predictions.argmax(axis=1) == targets
    indices = np.clip(np.floor(confidences * num_bins).astype(int), 0, num_bins - 1)
    counts = np.bincount(indices, minlength=num_bins)
    confidence_sum = np.bincount(indices, weights=confidences, minlength=num_bins)
    correct_sum = np.bincount(indices, weights=correct, minlength=num_bins)
    denominators = np.maximum(counts, 1)
    return confidence_sum / denominators, correct_sum / denominators, counts


def generate_reliability_diagrams(bin_confidences, accuracies, bin_counts, ece, dataset_name, output_dir="reliable"):
    """Save a reliability diagram and its expected calibration error to PDF."""
    bin_size = 1.0 / len(bin_counts)
    centers = (np.arange(len(bin_counts)) + 0.5) * bin_size

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(centers, accuracies, width=bin_size, alpha=0.8, color="#003f5c", label="Accuracy")
    ax.plot([0, 1], [0, 1], "r--", linewidth=2, label="Ideal calibration")
    nonempty = bin_counts > 0
    ax.plot(centers[nonempty], bin_confidences[nonempty], color="#2f9c5a", marker="o", label="Mean confidence")
    ax.set(xlabel="Confidence", ylabel="Accuracy", title="Reliability Diagram", xlim=(0, 1), ylim=(0, 1))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.text(0.05, 0.90, f"ECE: {ece:.4f}", transform=ax.transAxes)
    fig.tight_layout()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"reliable_{dataset_name}.pdf")
    plt.close(fig)


def save_uncertainty_plot(uncertainty, dataset_name, output_dir="uncertainty"):
    """Save the distribution of fused evidential uncertainty."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(uncertainty, bins=40, color="#2d6a4f", alpha=0.85, edgecolor="white")
    ax.set(xlabel="Uncertainty u", ylabel="Count", title=f"Uncertainty Distribution - {dataset_name}")
    fig.tight_layout()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{dataset_name}_uncertainty_hist.png", dpi=180)
    plt.close(fig)

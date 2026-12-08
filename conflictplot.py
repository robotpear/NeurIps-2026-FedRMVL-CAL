import argparse
import os

import matplotlib.pyplot as plt
import numpy as np


def compute_threshold(matrix: np.ndarray, explicit_threshold: float | None) -> float:
    """Return highlight threshold for the conflict matrix."""
    if explicit_threshold is not None:
        return float(explicit_threshold)

    off_diagonal = matrix[~np.eye(matrix.shape[0], dtype=bool)]
    if off_diagonal.size == 0:
        return float(matrix.max())
    return float(np.quantile(off_diagonal, 0.9))


def plot_conflict_heatmap(matrix: np.ndarray, threshold: float) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    heatmap = ax.imshow(matrix, cmap="YlOrRd")
    cbar = fig.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Conflict", rotation=270, labelpad=12, fontsize=12)
    cbar.ax.tick_params(labelsize=11)

    num_views = matrix.shape[0]
    ax.set_xticks(range(num_views))
    ax.set_yticks(range(num_views))
    ax.set_xlabel("View / Client", fontsize=13, fontweight="bold")
    ax.set_ylabel("View / Client", fontsize=13, fontweight="bold")
    ax.tick_params(axis="both", labelsize=12)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")

    vmax = matrix.max() if matrix.size else 1.0
    mid_val = 0.6 * vmax

    for i in range(num_views):
        for j in range(num_views):
            value = matrix[i, j]
            text_color = "white" if value > mid_val else "black"
            weight = "bold" if value >= threshold and i != j else "normal"
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", color=text_color, fontweight=weight, fontsize=11)
            if value >= threshold and i != j:
                rect = plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="blue", linewidth=2)
                ax.add_patch(rect)

    ax.set_xlim(-0.5, num_views - 0.5)
    ax.set_ylim(num_views - 0.5, -0.5)
    plt.tight_layout()
    return fig, ax


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize pairwise conflict matrix between clients/views.")
    parser.add_argument("--input", type=str, default=None, help="Path to a saved conflict matrix (.npy).")
    parser.add_argument(
        "--dataset",
        type=str,
        default="Caltech101-20",
        help="Dataset name; when provided the script expects results/<dataset>_conflict_matrix.npy.",
    )
    parser.add_argument("--output", type=str, default=None, help="Output path for the generated figure (PDF or PNG).")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional explicit threshold for highlighting high-conflict regions.",
    )
    args = parser.parse_args()

    if not args.input:
        args.input = os.path.join("results", f"{args.dataset}_conflict_matrix.npy")

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Conflict matrix not found at {args.input}")

    matrix = np.load(args.input)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Conflict matrix must be a square 2D array.")

    threshold = compute_threshold(matrix, args.threshold)
    fig, ax = plot_conflict_heatmap(matrix, threshold)

    output_path = args.output
    if output_path is None:
        base = os.path.splitext(os.path.basename(args.input))[0]
        output_dir = os.path.dirname(args.input)
        output_path = os.path.join(output_dir, f"{base}_heatmap.pdf")

    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved conflict heatmap to {output_path}")


if __name__ == "__main__":
    main()

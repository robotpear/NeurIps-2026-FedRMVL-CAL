import numpy as np


def evaluate_classification_coverage(probabilities, y_true, threshold=0.1):
    """Return empirical coverage of sets formed by a fixed probability cutoff."""
    included = probabilities[np.arange(len(y_true)), y_true] >= threshold
    coverage = included.mean()
    print(f"Coverage (probability >= {threshold:g}): {coverage:.4f}")
    return coverage


def get_avg_set_size(probabilities, threshold=0.1):
    """Return the mean and per-sample sizes of fixed-cutoff prediction sets."""
    set_sizes = (probabilities >= threshold).sum(axis=1)
    avg_set_size = set_sizes.mean()
    print(f"Average set size: {avg_set_size:.2f}")
    return avg_set_size, set_sizes

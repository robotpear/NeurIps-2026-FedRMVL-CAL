from pathlib import Path

import numpy as np
import scipy.io as sio
from torch.utils.data import Dataset


class Client_data(Dataset):
    """Load a single view from the training or test split of a MATLAB dataset."""

    def __init__(self, root, view, train=True, add_noise=False, sigma=1.0, noise_ratio=0.5):
        path = Path(root)
        if path.suffix.lower() != ".mat":
            path = Path(f"{path}.mat")

        split = "train" if train else "test"
        x_key = f"x{view}_{split}"
        y_key = f"gt_{split}"
        required_keys = {x_key, y_key, "gt_train"}
        dataset = sio.loadmat(path, variable_names=list(required_keys))
        missing = required_keys.difference(dataset)
        if missing:
            raise ValueError(f"{path} is missing keys: {', '.join(sorted(missing))}")

        features = dataset[x_key]
        labels = np.asarray(dataset[y_key]).reshape(-1)
        if features.ndim != 2 or len(features) != len(labels) or not len(labels):
            raise ValueError(f"{path}: {x_key} must have one feature row per {y_key} label")
        if not np.isfinite(features).all():
            raise ValueError(f"{path}: {x_key} must contain finite features")
        if not np.all(np.isfinite(labels)) or not np.all(labels == np.floor(labels)):
            raise ValueError(f"{path}: {y_key} must contain finite integer class labels")

        self.X = normalize(features)
        if add_noise:
            apply_gaussian_noise(self.X, sigma, noise_ratio)

        # Standard MATLAB datasets use 1-based labels. Use the training labels
        # to identify the label base even when the test split omits some classes.
        self.y = labels.astype(np.int64) - int(np.min(dataset["gt_train"]) == 1)

    def __getitem__(self, index):
        return self.X[index], self.y[index]

    def __len__(self):
        return len(self.y)


def apply_gaussian_noise(x, sigma=1.0, noise_ratio=0.5):
    """Perturb the selected feature rows in place."""
    noise_count = round(noise_ratio * len(x))
    if sigma <= 0 or noise_count == 0:
        return
    indices = np.random.choice(len(x), size=noise_count, replace=False)
    x[indices] += np.random.normal(0.0, sigma, size=x[indices].shape).astype(np.float32)


def normalize(x, clip_quantiles=(0.01, 0.99)):
    """Clip each feature to its 1st and 99th percentiles before min-max scaling."""
    x = x.astype(np.float32, copy=False)
    lower, upper = np.quantile(x, clip_quantiles, axis=0).astype(np.float32)
    spread = np.maximum(upper - lower, 1e-6)
    return (np.clip(x, lower, upper) - lower) / spread

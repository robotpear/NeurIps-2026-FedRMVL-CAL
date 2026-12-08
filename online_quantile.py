"""Online quantile estimation utilities.

This module provides a lightweight implementation of the P\u00b2 algorithm
for tracking a single quantile in streaming data without storing the full
history. The estimator is parameter free apart from the desired quantile
level and works well for online calibration tasks.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Union

NumberLike = Union[int, float]


class P2QuantileEstimator:
    """Track a target quantile using the P\u00b2 algorithm (Jain & Chlamtac, 1985).

    The estimator only keeps five markers and therefore has constant memory
    footprint. It works for any quantile strictly between 0 and 1.
    """

    def __init__(self, quantile: float):
        if not (0.0 < quantile < 1.0):
            raise ValueError("quantile must lie strictly between 0 and 1")
        self.quantile = float(quantile)
        self._buffer: list[float] = []
        self._initialised = False
        self._q = [0.0] * 5  # marker heights
        self._n = [0] * 5  # marker positions
        self._n_desired = [0.0] * 5
        self._dn = [0.0] * 5

    def __len__(self) -> int:
        """Return the number of processed samples (approximate)."""
        if not self._initialised:
            return len(self._buffer)
        return self._n[-1]

    def reset(self) -> None:
        """Clear all state."""
        self._buffer.clear()
        self._initialised = False
        self._q = [0.0] * 5
        self._n = [0] * 5
        self._n_desired = [0.0] * 5
        self._dn = [0.0] * 5

    def update(self, values: Optional[Union[Sequence[NumberLike], Iterable[NumberLike]]] = None) -> None:
        """Update the estimator with a batch of values.

        Args:
            values: Iterable of numeric values. ``None`` or empty iterables are ignored.
        """
        if values is None:
            return

        # Accept tensors / numpy arrays without importing heavy deps
        if hasattr(values, "detach"):
            values = values.detach().cpu().view(-1).tolist()
        elif hasattr(values, "tolist"):
            values = list(values.tolist())
        else:
            values = list(values)

        for value in values:
            self._add_sample(float(value))

    def current_value(self, default: Optional[float] = None) -> Optional[float]:
        """Return the current quantile estimate.

        Args:
            default: Fallback value when not enough samples have been seen.

        Returns:
            The estimated quantile as a float, or ``default`` if unavailable.
        """
        if not self._initialised:
            if not self._buffer:
                return default
            data = sorted(self._buffer)
            idx = int(round((len(data) - 1) * self.quantile))
            idx = max(0, min(idx, len(data) - 1))
            return float(data[idx])
        return float(self._q[2])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _add_sample(self, x: float) -> None:
        if not self._initialised:
            self._buffer.append(x)
            if len(self._buffer) == 5:
                self._buffer.sort()
                for i in range(5):
                    self._q[i] = self._buffer[i]
                    self._n[i] = i + 1
                p = self.quantile
                self._n_desired[0] = 1.0
                self._n_desired[1] = 1.0 + 2.0 * p
                self._n_desired[2] = 1.0 + 4.0 * p
                self._n_desired[3] = 3.0 + 2.0 * p
                self._n_desired[4] = 5.0
                self._dn[0] = 0.0
                self._dn[1] = p / 2.0
                self._dn[2] = p
                self._dn[3] = (1.0 + p) / 2.0
                self._dn[4] = 1.0
                self._initialised = True
            return

        # Step 1: update marker positions
        if x < self._q[0]:
            self._q[0] = x
            k = 0
        elif x >= self._q[4]:
            self._q[4] = x
            k = 3
        else:
            k = 0
            for i in range(4):
                if self._q[i] <= x < self._q[i + 1]:
                    k = i
                    break
        for i in range(k + 1, 5):
            self._n[i] += 1
        for i in range(5):
            self._n_desired[i] += self._dn[i]

        # Step 2: adjust intermediate markers
        for i in range(1, 4):
            d = self._n_desired[i] - self._n[i]
            if (d >= 1 and self._n[i + 1] - self._n[i] > 1) or (
                d <= -1 and self._n[i - 1] - self._n[i] < -1
            ):
                d_sign = 1 if d > 0 else -1
                q_new = self._parabolic_update(i, d_sign)
                if self._q[i - 1] < q_new < self._q[i + 1]:
                    self._q[i] = q_new
                else:
                    self._q[i] = self._linear_update(i, d_sign)
                self._n[i] += d_sign

    def _parabolic_update(self, i: int, d_sign: int) -> float:
        n, q = self._n, self._q
        denom = n[i + 1] - n[i - 1]
        if denom == 0:
            return self._linear_update(i, d_sign)
        term1 = (n[i] - n[i - 1] + d_sign) * (q[i + 1] - q[i]) / (n[i + 1] - n[i])
        term2 = (n[i + 1] - n[i] - d_sign) * (q[i] - q[i - 1]) / (n[i] - n[i - 1])
        return q[i] + d_sign * (term1 + term2) / denom

    def _linear_update(self, i: int, d_sign: int) -> float:
        n, q = self._n, self._q
        idx = i + d_sign
        denom = n[idx] - n[i]
        if denom == 0:
            return q[i]
        return q[i] + d_sign * (q[idx] - q[i]) / denom


__all__ = ["P2QuantileEstimator"]

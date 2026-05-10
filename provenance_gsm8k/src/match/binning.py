from __future__ import annotations

from typing import Any

import numpy as np


def quantile_bins(values: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float32)
    q = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(values, q)
    edges = np.unique(edges)
    if len(edges) <= 2:
        bins = np.zeros_like(values, dtype=int)
        return bins, edges
    bins = np.digitize(values, edges[1:-1], right=False)
    return bins.astype(int), edges


def adaptive_quantile_binning(
    values: np.ndarray,
    target_bins: int,
    min_bin_size: int,
    min_bins: int = 5,
) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float32)
    n = len(values)
    if n == 0:
        return {"bins": np.array([], dtype=int), "edges": np.array([], dtype=np.float32), "n_bins": 0}

    b = min(target_bins, max(1, n // max(1, min_bin_size)))
    b = max(min_bins, b) if n >= min_bins * min_bin_size else max(1, b)

    while b >= 1:
        bins, edges = quantile_bins(values, b)
        counts = np.bincount(bins, minlength=max(1, bins.max() + 1))
        nonzero = counts[counts > 0]
        if len(nonzero) == 0:
            b -= 1
            continue
        if nonzero.min() >= min_bin_size or b == 1:
            return {
                "bins": bins,
                "edges": edges,
                "n_bins": int(len(nonzero)),
                "target_bins": int(target_bins),
                "used_bins": int(b),
                "counts": counts.astype(int).tolist(),
            }
        b -= 1

    bins = np.zeros_like(values, dtype=int)
    return {
        "bins": bins,
        "edges": np.array([float(values.min()), float(values.max())], dtype=np.float32),
        "n_bins": 1,
        "target_bins": int(target_bins),
        "used_bins": 1,
        "counts": [int(n)],
    }

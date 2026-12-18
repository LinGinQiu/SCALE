"""Spectrum-regularized expansion of observed minority support."""

from __future__ import annotations

import numpy as np
from sklearn.covariance import oas
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd


def spectral_support_expansion(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    minority_class: int,
    random_state: int,
    max_rank: int,
    gaussian_fraction: float,
    neighbors: int,
    target_fraction: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Expand one target class with low-rank Gaussian and interpolated samples."""
    x = _matrix(features, "features")
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or len(y) != len(x):
        raise ValueError("labels must be a vector matching features")
    if not 0.0 <= float(gaussian_fraction) <= 1.0:
        raise ValueError("gaussian_fraction must lie in [0, 1]")
    if int(max_rank) < 1 or int(neighbors) < 1:
        raise ValueError("max_rank and neighbors must be positive")
    if not 0.0 < float(target_fraction) <= 1.0:
        raise ValueError("target_fraction must lie in (0, 1]")

    _, counts = np.unique(y, return_counts=True)
    minority_indices = np.flatnonzero(y == minority_class)
    if not len(minority_indices):
        raise ValueError("minority_class is absent from labels")
    minority_count = len(minority_indices)
    largest_count = int(np.max(counts))
    target_count = minority_count + int(
        np.ceil(float(target_fraction) * (largest_count - minority_count))
    )
    needed = target_count - minority_count
    if needed <= 0:
        return x, y, {
            "generated": 0,
            "rank": 0,
            "status": "already_balanced",
            "target_count": target_count,
        }

    minority_x = np.asarray(x[minority_indices], dtype=np.float64)
    generator = np.random.RandomState(int(random_state))
    if len(minority_x) == 1:
        synthetic = np.repeat(minority_x, needed, axis=0)
        rank, shrinkage = 0, 1.0
        n_gaussian, n_interpolated = 0, needed
        status = "single_case_repeat_fallback"
    else:
        n_gaussian = max(0, min(needed, int(round(gaussian_fraction * needed))))
        n_interpolated = needed - n_gaussian
        mean = np.mean(minority_x, axis=0, keepdims=True)
        centered = minority_x - mean
        rank = min(int(max_rank), len(minority_x) - 1, x.shape[1])
        if rank < 1:
            gaussian = np.repeat(mean, n_gaussian, axis=0)
            shrinkage = 1.0
        else:
            _, _, components = randomized_svd(
                centered, n_components=rank, n_iter=3, random_state=int(random_state)
            )
            scores = centered @ components.T
            covariance, shrinkage = oas(scores, assume_centered=True)
            covariance = 0.5 * (covariance + covariance.T)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            factor = eigenvectors * np.sqrt(np.clip(eigenvalues, 1e-8, None))[None, :]
            noise = generator.normal(size=(n_gaussian, rank)) @ factor.T
            gaussian = mean + noise @ components

        if n_interpolated:
            k = min(int(neighbors), len(minority_x) - 1)
            nearest = NearestNeighbors(n_neighbors=k + 1).fit(minority_x)
            neighbor_indices = nearest.kneighbors(
                minority_x, n_neighbors=k + 1, return_distance=False
            )[:, 1:]
            bases = generator.randint(0, len(minority_x), size=n_interpolated)
            slots = generator.randint(0, k, size=n_interpolated)
            partners = neighbor_indices[bases, slots]
            interpolation = generator.uniform(size=(n_interpolated, 1))
            interpolated = minority_x[bases] + interpolation * (
                minority_x[partners] - minority_x[bases]
            )
        else:
            interpolated = np.empty((0, x.shape[1]), dtype=np.float64)
        synthetic = np.concatenate((gaussian, interpolated), axis=0)
        status = "spectral_oas_plus_interpolation"

    synthetic = np.nan_to_num(synthetic).astype(np.float32, copy=False)
    expanded_x = np.concatenate((x, synthetic), axis=0)
    expanded_y = np.concatenate(
        (y, np.full(needed, minority_class, dtype=y.dtype)), axis=0
    )
    order = generator.permutation(len(expanded_y))
    metadata = {
        "generated": needed,
        "gaussian_generated": n_gaussian,
        "interpolated_generated": n_interpolated,
        "rank": rank,
        "oas_shrinkage": float(shrinkage),
        "target_count": target_count,
        "status": status,
    }
    return expanded_x[order], expanded_y[order], metadata


def _matrix(values: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float32)
    if result.ndim != 2 or not len(result) or not result.shape[1]:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values")
    return result

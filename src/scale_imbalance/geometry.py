"""Training-fitted local coordinates used by SCALE.

The transform is self-contained and accepts any finite frozen feature matrix.
Only training features and labels are used to fit preprocessing, reference
regions, residual scaling, and supervised residual directions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler, normalize

EPS = 1e-8


@dataclass(frozen=True)
class LocalReferenceFrame:
    """Training-local reference frame fitted by SCALE."""

    centers: np.ndarray
    radii: np.ndarray
    diagonal_variances: np.ndarray
    assignments: np.ndarray
    local_stats: np.ndarray


def fit_transform_local_geometry(
    X_train_features,
    y_train,
    X_test_features,
    k: int = 4,
    tau: float = 1.0,
    lda_components: int = 2,
    seed: int = 2025,
    preprocess: bool = True,
    adaptive_k: bool = True,
    standardize_residual: bool = True,
    local_scale: str = "scalar",
    diagonal_shrinkage: float = 0.1,
    anchor_weight_power: float = 0.0,
):
    """Fit SCALE's local geometry and transform training/query features.

    Parameters
    ----------
    X_train_features : array-like, shape (n_train, n_features)
        Training feature matrix.
    y_train : array-like, shape (n_train,)
        Training labels. Used only for residual LDA directions and local
        class-composition metadata.
    X_test_features : array-like, shape (n_test, n_features)
        Test feature matrix to transform. Test labels are not required.
    k : int, default=4
        Maximum number of KMeans local reference regions.
    tau : float, default=1.0
        Soft-assignment temperature.
    lda_components : int, default=2
        Maximum number of supervised residual directions. Set to zero to use
        the full residual without an LDA-projected residual block.
    seed : int, default=2025
        Random seed for KMeans.
    preprocess : bool, default=True
        If true, fit column standardization on training features and apply
        row-wise L2 normalization to train and test features.
    adaptive_k : bool, default=True
        If true, cap the requested number of regions at
        ``round(sqrt(n_train))``. The cap stabilizes small-support tasks.
    standardize_residual : bool, default=True
        If true, standardize the full residual block using training residuals
        before appending it. The LDA directions are still fitted on the
        unstandardized residual, matching the benchmark protocol.
    local_scale : {"scalar", "diagonal"}, default="scalar"
        Use either one robust radial scale per region or a shrinkage-stabilized
        diagonal variance for each region and feature coordinate.
    diagonal_shrinkage : float, default=0.1
        Shrinkage toward the global diagonal variance when ``local_scale`` is
        ``"diagonal"``.
    anchor_weight_power : float, default=0.0
        Exponent applied to balanced class weights during KMeans fitting.
        Zero retains ordinary unlabeled KMeans; one gives every class equal
        total anchor-fitting mass. Intermediate values provide partial balance.

    Returns
    -------
    X_train_augmented : ndarray
        Augmented training features ``[z_raw, r_full, r_lda]``.
    X_query_augmented : ndarray
        Augmented test features ``[z_raw, r_full, r_lda]``.
    info : dict
        Metadata about the fitted local-coordinate transform.
    """
    X_train = _as_2d_float(X_train_features, "X_train_features")
    X_test = _as_2d_float(X_test_features, "X_test_features")
    y_train = np.asarray(y_train)
    if len(X_train) != len(y_train):
        raise ValueError(
            f"X_train_features and y_train have inconsistent lengths: "
            f"{len(X_train)} != {len(y_train)}"
        )
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            f"Train/test feature dimensions differ: "
            f"{X_train.shape[1]} != {X_test.shape[1]}"
        )

    if preprocess:
        X_train, X_test = _preprocess_feature_space(X_train, X_test)

    requested_k = max(1, int(k))
    effective_k = _effective_region_count(
        n_train=len(X_train),
        requested_k=requested_k,
        adaptive=bool(adaptive_k),
    )
    anchor_sample_weights = _class_balance_sample_weights(
        y_train, power=anchor_weight_power
    )
    frame = _fit_reference_frame(
        X_train,
        y_train,
        k=effective_k,
        seed=seed,
        diagonal_shrinkage=diagonal_shrinkage,
        sample_weights=anchor_sample_weights,
    )
    train_residual, train_stats = local_reference_components(
        X_train, frame, tau=tau, local_scale=local_scale
    )
    test_residual, test_stats = local_reference_components(
        X_test, frame, tau=tau, local_scale=local_scale
    )

    directions, lda_status = _fit_lda_directions(
        train_residual,
        y_train,
        n_components=lda_components,
    )
    train_lda, test_lda = _project_residual_features(
        train_residual,
        test_residual,
        directions,
    )

    if standardize_residual:
        residual_scaler = StandardScaler()
        train_residual_out = residual_scaler.fit_transform(train_residual)
        test_residual_out = residual_scaler.transform(test_residual)
    else:
        train_residual_out = train_residual
        test_residual_out = test_residual

    X_train_augmented = np.concatenate([X_train, train_residual_out, train_lda], axis=1)
    X_query_augmented = np.concatenate([X_test, test_residual_out, test_lda], axis=1)
    X_train_augmented = X_train_augmented.astype(np.float32, copy=False)
    X_query_augmented = X_query_augmented.astype(np.float32, copy=False)

    info = {
        "k": requested_k,
        "effective_k": int(len(frame.centers)),
        "tau": float(tau),
        "seed": int(seed),
        "preprocess": bool(preprocess),
        "adaptive_k": bool(adaptive_k),
        "standardize_residual": bool(standardize_residual),
        "local_scale": str(local_scale),
        "diagonal_shrinkage": float(diagonal_shrinkage),
        "anchor_weight_power": float(anchor_weight_power),
        "raw_dim": int(X_train.shape[1]),
        "residual_dim": int(train_residual.shape[1]),
        "lda_dim": int(train_lda.shape[1]),
        "output_dim": int(X_train_augmented.shape[1]),
        "lda_status": lda_status,
        "mean_radius": float(np.mean(frame.radii)),
        "mean_local_purity": float(np.mean(frame.local_stats[:, 0])),
        "mean_train_local_purity": float(np.mean(train_stats[:, 0])),
        "mean_test_local_purity": float(np.mean(test_stats[:, 0])),
    }
    return X_train_augmented, X_query_augmented, info


def _effective_region_count(n_train: int, requested_k: int, adaptive: bool) -> int:
    if n_train < 1:
        raise ValueError("local geometry requires at least one training sample")
    upper = int(n_train)
    if adaptive:
        upper = min(upper, max(2, int(round(np.sqrt(n_train)))))
    return max(1, min(int(requested_k), upper))


def local_reference_components(
    X_features,
    frame: LocalReferenceFrame,
    tau: float = 1.0,
    local_scale: str = "scalar",
):
    """Compute signed residuals and local statistics under a fitted frame."""
    X = _as_2d_float(X_features, "X_features")
    affinities = _soft_reference_affinity(X, frame.centers, tau=tau)
    local_center = affinities @ frame.centers
    if local_scale == "scalar":
        local_radius = affinities @ frame.radii[:, None]
        residual = (X - local_center) / np.clip(local_radius, 1e-3, None)
    elif local_scale == "diagonal":
        local_variance = affinities @ frame.diagonal_variances
        residual = (X - local_center) / np.sqrt(
            np.clip(local_variance, 1e-4, None)
        )
    else:
        raise ValueError(f"unsupported local_scale: {local_scale}")
    local_stats = affinities @ frame.local_stats
    return residual.astype(np.float32), local_stats.astype(np.float32)


def _as_2d_float(X, name: str) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"{name} must be a 2D feature matrix, got shape {X.shape}")
    return np.nan_to_num(X)


def _preprocess_feature_space(X_train: np.ndarray, X_test: np.ndarray):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)
    X_train = normalize(X_train, norm="l2", axis=1).astype(np.float32)
    X_test = normalize(X_test, norm="l2", axis=1).astype(np.float32)
    return X_train, X_test


def _fit_reference_frame(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k: int,
    seed: int,
    diagonal_shrinkage: float,
    sample_weights: np.ndarray | None,
) -> LocalReferenceFrame:
    k_eff = max(1, min(int(k), len(X_train)))
    if k_eff == 1:
        assignments = np.zeros(len(X_train), dtype=np.int64)
        if sample_weights is None:
            centers = X_train.mean(axis=0, keepdims=True)
        else:
            centers = np.average(X_train, axis=0, weights=sample_weights)[None, :]
    else:
        kmeans = KMeans(n_clusters=k_eff, random_state=int(seed), n_init=10)
        assignments = kmeans.fit_predict(
            X_train, sample_weight=sample_weights
        ).astype(np.int64)
        centers = kmeans.cluster_centers_.astype(np.float32)

    shrinkage = float(diagonal_shrinkage)
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("diagonal_shrinkage must lie in [0, 1]")
    global_variance = np.clip(np.var(X_train, axis=0), 1e-4, None).astype(np.float32)
    radii = np.zeros(k_eff, dtype=np.float32)
    diagonal_variances = np.zeros((k_eff, X_train.shape[1]), dtype=np.float32)
    local_stats = np.zeros((k_eff, 3), dtype=np.float32)
    for idx in range(k_eff):
        members = np.flatnonzero(assignments == idx)
        if len(members) == 0:
            radii[idx] = 1.0
            diagonal_variances[idx] = global_variance
            continue
        centered_members = X_train[members] - centers[idx]
        distances = np.sqrt(_pairwise_sqdist(X_train[members], centers[idx : idx + 1]))
        radii[idx] = max(float(np.median(distances)), 1e-3)
        if len(members) >= 2:
            local_variance = np.var(centered_members, axis=0).astype(np.float32)
        else:
            local_variance = global_variance
        diagonal_variances[idx] = np.clip(
            (1.0 - shrinkage) * local_variance + shrinkage * global_variance,
            1e-4,
            None,
        )
        labels, counts = np.unique(y_train[members], return_counts=True)
        probs = counts.astype(np.float32) / max(float(counts.sum()), 1.0)
        purity = float(probs.max())
        entropy = -float(np.sum(probs * np.log(np.clip(probs, EPS, None))))
        entropy /= max(float(np.log(max(len(labels), 2))), EPS)
        support_mass = float(len(members)) / max(float(len(X_train)), 1.0)
        local_stats[idx] = [purity, entropy, support_mass]

    return LocalReferenceFrame(
        centers=centers.astype(np.float32),
        radii=radii,
        diagonal_variances=diagonal_variances,
        assignments=assignments,
        local_stats=local_stats,
    )


def _class_balance_sample_weights(y: np.ndarray, power: float) -> np.ndarray | None:
    power = float(power)
    if not 0.0 <= power <= 1.0:
        raise ValueError("anchor_weight_power must lie in [0, 1]")
    if power == 0.0:
        return None
    labels, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    base = len(y) / (len(labels) * counts.astype(np.float64))
    class_weights = np.power(base, power)
    sample_weights = class_weights[inverse]
    sample_weights /= float(np.mean(sample_weights))
    return sample_weights.astype(np.float64)


def _soft_reference_affinity(X: np.ndarray, centers: np.ndarray, tau: float):
    distances = _pairwise_sqdist(X, centers)
    tau = max(float(tau), EPS)
    logits = -distances / tau
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= np.clip(weights.sum(axis=1, keepdims=True), EPS, None)
    return weights.astype(np.float32)


def _pairwise_sqdist(X: np.ndarray, Y: np.ndarray):
    x2 = np.sum(X * X, axis=1, keepdims=True)
    y2 = np.sum(Y * Y, axis=1, keepdims=True).T
    return np.maximum(x2 + y2 - 2.0 * X @ Y.T, 0.0)


def _fit_lda_directions(X: np.ndarray, y: np.ndarray, n_components: int):
    X = _as_2d_float(X, "residual")
    y = np.asarray(y)
    if int(n_components) <= 0:
        return np.zeros((0, X.shape[1]), dtype=np.float32), "disabled"
    labels = np.unique(y)
    max_components = min(max(1, int(n_components)), max(1, len(labels) - 1), X.shape[1])
    if len(labels) < 2:
        return np.zeros((0, X.shape[1]), dtype=np.float32), "single_class"

    try:
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(X, y)
        coef = np.asarray(lda.coef_, dtype=np.float32)
        if coef.ndim == 1:
            coef = coef[None, :]
        if len(labels) == 2:
            directions = coef[:1]
        else:
            centered = coef - coef.mean(axis=0, keepdims=True)
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            directions = vh[:max_components]
        directions = _normalize_directions(directions, max_components)
        if len(directions):
            return directions, "lda_lsqr_shrinkage"
    except Exception:
        pass

    directions = _class_mean_svd_directions(X, y, max_components)
    directions = _normalize_directions(directions, max_components)
    if len(directions):
        return directions, "fallback_class_mean_svd"
    return np.zeros((0, X.shape[1]), dtype=np.float32), "failed_zero_dim"


def _class_mean_svd_directions(X: np.ndarray, y: np.ndarray, max_components: int):
    labels = np.unique(y)
    if len(labels) < 2:
        return np.zeros((0, X.shape[1]), dtype=np.float32)
    means = np.vstack([X[y == label].mean(axis=0) for label in labels])
    centered = means - means.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    return vh[:max_components].astype(np.float32)


def _normalize_directions(directions: np.ndarray, max_components: int):
    directions = np.asarray(directions, dtype=np.float32)
    if directions.ndim == 1:
        directions = directions[None, :]
    norms = np.linalg.norm(directions, axis=1)
    keep = norms > 1e-8
    directions = directions[keep]
    norms = norms[keep]
    if len(directions) == 0:
        return directions.astype(np.float32)
    return (directions / norms[:, None])[:max_components].astype(np.float32)


def _project_residual_features(
    train_residual: np.ndarray,
    test_residual: np.ndarray,
    directions: np.ndarray,
):
    if directions.shape[0] == 0:
        train_projection = np.zeros((len(train_residual), 0), dtype=np.float32)
        test_projection = np.zeros((len(test_residual), 0), dtype=np.float32)
        return train_projection, test_projection

    train_projection = np.nan_to_num(train_residual) @ directions.T
    test_projection = np.nan_to_num(test_residual) @ directions.T
    mean = train_projection.mean(axis=0, keepdims=True)
    std = train_projection.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    train_projection = (train_projection - mean) / std
    test_projection = (test_projection - mean) / std
    return train_projection.astype(np.float32), test_projection.astype(np.float32)

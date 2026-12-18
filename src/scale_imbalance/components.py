"""SCALE component construction on frozen representations."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from .geometry import fit_transform_local_geometry
from .heads import predict_balanced_logistic, predict_rbf, scale_gamma
from .support import spectral_support_expansion


def validate_inputs(x, y, query, minority_class, random_state):
    x = _matrix(x, "training features")
    query = _matrix(query, "query features")
    if x.shape[1] != query.shape[1]:
        raise ValueError("training and query feature dimensions differ")
    labels = np.asarray(y)
    if labels.ndim != 1 or len(labels) != len(x) or not np.issubdtype(labels.dtype, np.number):
        raise ValueError("training labels must be a numeric vector matching training features")
    if np.iscomplexobj(labels) or not np.isfinite(labels).all() or np.any(labels != np.floor(labels)):
        raise ValueError("training labels must be finite integers")
    labels = labels.astype(np.int64, copy=False)
    if len(np.unique(labels)) < 2:
        raise ValueError("at least two training classes are required")
    minority_class = _integer(minority_class, "minority_class")
    if minority_class not in labels:
        raise ValueError("minority_class is absent from training labels")
    random_state = _integer(random_state, "random_state")
    if not 0 <= random_state < 2**32:
        raise ValueError("random_state must be in [0, 2**32)")
    return x, labels, query, minority_class, random_state


def residual_coordinates(matrix, raw_dim: int, weight: float):
    matrix = _matrix(matrix, "geometry")
    if not 1 <= int(raw_dim) <= matrix.shape[1] or float(weight) < 0:
        raise ValueError("invalid raw_dim or residual weight")
    if float(weight) == 1.0:
        return matrix
    if float(weight) == 0.0:
        return matrix[:, :raw_dim]
    scaled = matrix[:, raw_dim:] * np.float32(np.sqrt(float(weight)))
    return np.concatenate((matrix[:, :raw_dim], scaled), axis=1)


class ComponentFitter:
    """Fit SCALE's anchor and experts for one fit/query split."""

    def __init__(self, x, y, query, minority_class, random_state):
        self.x, self.y, self.query, self.minority_class, self.random_state = validate_inputs(
            x, y, query, minority_class, random_state
        )
        self.geometries = OrderedDict()
        self.predictions = {}
        self.support_key = None
        self.support = None

    def anchor(self, c):
        key = ("anchor", c)
        if key not in self.predictions:
            self.predictions[key] = predict_balanced_logistic(
                self.x, self.y, self.query, c=c, random_state=self.random_state
            )
        return self.predictions[key]

    def components(self, parameters):
        p = dict(parameters)
        geometry_key = (p["k"], p["tau"], p["lda_components"])
        if geometry_key not in self.geometries:
            self.geometries[geometry_key] = _prepare_geometry(
                self.x,
                self.y,
                self.query,
                k=p["k"],
                tau=p["tau"],
                lda_components=p["lda_components"],
                random_state=self.random_state,
            )
            if len(self.geometries) > 2:
                self.geometries.popitem(last=False)
        self.geometries.move_to_end(geometry_key)
        prepared = self.geometries[geometry_key]

        anchor = self.anchor(p["logistic_c"])
        linear_key = ("linear", geometry_key, p["logistic_c"])
        if linear_key not in self.predictions:
            self.predictions[linear_key] = predict_balanced_logistic(
                prepared["train_native"],
                self.y,
                prepared["query_native"],
                c=p["logistic_c"],
                random_state=self.random_state,
            )

        raw_dim = prepared["raw_dim"]
        train_rbf = residual_coordinates(prepared["train_geometry"], raw_dim, p["residual_weight"])
        query_rbf = residual_coordinates(prepared["query_geometry"], raw_dim, p["residual_weight"])
        reference_gamma = scale_gamma(train_rbf) * p["gamma_multiplier"]
        rbf_key = (
            geometry_key,
            p["residual_weight"],
            p["head_mode"],
            p["rbf_c"],
            p["gamma_multiplier"],
        )
        observed_key = ("observed", rbf_key)
        if observed_key not in self.predictions:
            self.predictions[observed_key] = predict_rbf(
                train_rbf,
                self.y,
                query_rbf,
                c=p["rbf_c"],
                gamma_multiplier=p["gamma_multiplier"],
                mode=p["head_mode"],
                reference_gamma=reference_gamma,
                original_n=len(self.y),
            )

        support_key = (
            geometry_key,
            p["residual_weight"],
            p["sse_max_rank"],
            p["sse_gaussian_fraction"],
            p["sse_neighbors"],
            p["sse_target_fraction"],
        )
        expanded_key = ("expanded", rbf_key, support_key)
        if expanded_key not in self.predictions:
            if self.support_key != support_key:
                self.support = spectral_support_expansion(
                    train_rbf,
                    self.y,
                    minority_class=self.minority_class,
                    random_state=self.random_state,
                    max_rank=p["sse_max_rank"],
                    gaussian_fraction=p["sse_gaussian_fraction"],
                    neighbors=p["sse_neighbors"],
                    target_fraction=p["sse_target_fraction"],
                )
                self.support_key = support_key
            expanded_x, expanded_y, _ = self.support
            self.predictions[expanded_key] = predict_rbf(
                expanded_x,
                expanded_y,
                query_rbf,
                c=p["rbf_c"],
                gamma_multiplier=p["gamma_multiplier"],
                mode=p["head_mode"],
                reference_gamma=reference_gamma,
                original_n=len(self.y),
            )
        return {
            "anchor": anchor,
            "linear": self.predictions[linear_key],
            "observed_rbf": self.predictions[observed_key],
            "expanded_rbf": self.predictions[expanded_key],
        }


def _prepare_geometry(x, y, query, *, k, tau, lda_components, random_state):
    train_augmented, query_augmented, info = fit_transform_local_geometry(
        x,
        y,
        query,
        k=k,
        tau=tau,
        lda_components=lda_components,
        seed=random_state,
        preprocess=True,
        adaptive_k=True,
        standardize_residual=True,
        local_scale="scalar",
        diagonal_shrinkage=0.1,
    )
    raw_dim = int(info["raw_dim"])
    residual_dim = int(info["residual_dim"])
    lda_start = raw_dim + residual_dim
    train_lda = train_augmented[:, lda_start:]
    query_lda = query_augmented[:, lda_start:]
    return {
        "train_native": np.concatenate((x, train_lda), axis=1).astype(np.float32),
        "query_native": np.concatenate((query, query_lda), axis=1).astype(np.float32),
        "train_geometry": np.concatenate((train_augmented[:, :raw_dim], train_lda), axis=1),
        "query_geometry": np.concatenate((query_augmented[:, :raw_dim], query_lda), axis=1),
        "raw_dim": raw_dim,
        "info": info,
    }


def _matrix(values, name):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not len(values) or not values.shape[1]:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")
    return values


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    scalar = np.asarray(value)
    if scalar.ndim != 0 or not np.issubdtype(scalar.dtype, np.number):
        raise ValueError(f"{name} must be an integer")
    numeric = float(scalar)
    if not np.isfinite(numeric) or numeric != np.floor(numeric):
        raise ValueError(f"{name} must be an integer")
    return int(numeric)

"""Classifier heads and one-way consensus used by SCALE."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


COMPONENT_NAMES = ("anchor", "linear", "observed_rbf", "expanded_rbf")
CONSENSUS_LEVELS = (1, 2, 3, 4)


def predict_balanced_logistic(x, y, query, *, c: float, random_state: int):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=float(c),
            class_weight="balanced",
            max_iter=5000,
            solver="lbfgs",
            random_state=int(random_state),
        ),
    )
    model.fit(x, y)
    classifier = model[-1]
    if np.max(np.atleast_1d(classifier.n_iter_)) >= 5000:
        raise RuntimeError("balanced logistic model did not converge")
    return model.predict(query)


def predict_rbf(
    x,
    y,
    query,
    *,
    c: float,
    gamma_multiplier: float,
    mode: str,
    reference_gamma: float,
    original_n: int,
):
    if mode == "original":
        gamma = rbf_gamma(x, gamma_multiplier)
        weights = None
    elif mode == "balanced_reference":
        gamma = float(reference_gamma)
        weights = class_mass_weights(y, original_n)
    else:
        raise ValueError(f"unknown head mode: {mode}")
    model = SVC(C=float(c), gamma=gamma, kernel="rbf", cache_size=512)
    model.fit(x, y, sample_weight=weights)
    if model.fit_status_ != 0:
        raise RuntimeError("RBF SVM did not converge")
    return model.predict(query)


def consensus_prediction(anchor, experts, minority_class: int, q: int):
    """Keep the anchor unless at least ``q`` experts vote for the target class."""
    anchor = np.asarray(anchor)
    experts = [np.asarray(prediction) for prediction in experts]
    if q not in CONSENSUS_LEVELS:
        raise ValueError(f"q must be one of {CONSENSUS_LEVELS}")
    if anchor.ndim != 1 or any(prediction.shape != anchor.shape for prediction in experts):
        raise ValueError("anchor and expert predictions must have equal vector shapes")
    if q == 4:
        return anchor.copy()
    votes = sum((prediction == minority_class).astype(np.uint8) for prediction in experts)
    prediction = anchor.copy()
    prediction[(anchor != minority_class) & (votes >= q)] = minority_class
    return prediction


def scale_gamma(x) -> float:
    """Balanced-reference bandwidth on the observed float32 coordinate."""
    x = np.asarray(x)
    variance = float(np.var(x))
    return 1.0 / (x.shape[1] * variance) if variance > 1e-12 else 1.0 / x.shape[1]


def rbf_gamma(x, multiplier: float):
    """Original-mode bandwidth, including sklearn's literal scale call."""
    if float(multiplier) <= 0:
        raise ValueError("gamma_multiplier must be positive")
    if float(multiplier) == 1.0:
        return "scale"
    x = np.asarray(x, dtype=np.float64)
    variance = float(np.var(x))
    reference = 1.0 / (x.shape[1] * variance) if variance != 0.0 else 1.0
    return float(multiplier) * reference


def class_mass_weights(y, original_n: int):
    _, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    return original_n / (len(counts) * counts[inverse].astype(float))

"""Public functional API for SCALE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .components import ComponentFitter, validate_inputs
from .search import TrainingObjective, policy_predictions, run_search


@dataclass(frozen=True)
class ScaleResult:
    """Predictions and training-only selection metadata returned by SCALE."""

    predictions: np.ndarray
    component_predictions: dict[str, np.ndarray]
    parameters: dict[str, object]
    consensus_q: int
    oof_balanced_accuracy: float
    oof_macro_f1: float
    trials: tuple[dict[str, object], ...]


def fit_predict_scale(
    x_train,
    y_train,
    x_query,
    *,
    minority_class: int | None = None,
    n_trials: int = 100,
    cv: int = 3,
    random_state: int = 2025,
    history_path: str | Path | None = None,
) -> ScaleResult:
    """Select SCALE on training folds, refit on all training data, and predict.

    Query labels are intentionally absent from this API. When ``minority_class``
    is omitted, the least frequent training class is used; ties are resolved by
    the smallest integer label.
    """
    labels = np.asarray(y_train)
    if minority_class is None:
        if labels.ndim != 1 or len(labels) == 0:
            raise ValueError("training labels must be a non-empty vector")
        classes, counts = np.unique(labels, return_counts=True)
        minority_class = int(classes[np.argmin(counts)])
    x_train, labels, x_query, minority_class, random_state = validate_inputs(
        x_train, labels, x_query, minority_class, random_state
    )
    objective = TrainingObjective(
        x_train,
        labels,
        minority_class,
        random_state=random_state,
        cv=cv,
    )
    best, trials = run_search(
        objective,
        random_state=random_state,
        n_trials=n_trials,
        history_path=history_path,
    )
    fitter = ComponentFitter(
        x_train, labels, x_query, minority_class, random_state
    )
    components = fitter.components(best["parameters"])
    predictions = policy_predictions(components, minority_class)[best["selected_q"] - 1]
    return ScaleResult(
        predictions=predictions,
        component_predictions=components,
        parameters=best["parameters"],
        consensus_q=best["selected_q"],
        oof_balanced_accuracy=best["balanced_accuracy"],
        oof_macro_f1=best["macro_f1"],
        trials=tuple(trials),
    )

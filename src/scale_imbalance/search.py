"""Training-only Optuna selection for SCALE."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import optuna
import sklearn
from sklearn.model_selection import StratifiedKFold

from .components import ComponentFitter, validate_inputs
from .heads import CONSENSUS_LEVELS, consensus_prediction


SEARCH_SPACE = {
    # Keep this insertion order: Optuna's seeded proposal sequence depends on it.
    "k": [4, 8],
    "tau": [1.0],
    "lda_components": [1, 2],
    "logistic_c": [0.1, 1.0, 10.0],
    "rbf_c": [1.0, 10.0, 100.0],
    "gamma_multiplier": [0.25, 1.0, 4.0],
    "sse_max_rank": [8, 16],
    "sse_gaussian_fraction": [1.0],
    "sse_neighbors": [3],
    "sse_target_fraction": [1.0],
    "residual_weight": [0.0, 0.5, 1.0, 2.0],
    "head_mode": ["original", "balanced_reference"],
}

DEFAULT_PARAMETERS = {
    "k": 4,
    "tau": 1.0,
    "lda_components": 2,
    "logistic_c": 1.0,
    "rbf_c": 10.0,
    "gamma_multiplier": 1.0,
    "sse_max_rank": 8,
    "sse_gaussian_fraction": 1.0,
    "sse_neighbors": 3,
    "sse_target_fraction": 1.0,
    "residual_weight": 1.0,
    "head_mode": "original",
}


def validate_parameters(parameters):
    if set(parameters) != set(SEARCH_SPACE):
        raise ValueError("parameters must contain every declared SCALE hyperparameter exactly once")
    if any(parameters[name] not in choices for name, choices in SEARCH_SPACE.items()):
        raise ValueError("configuration lies outside the declared SCALE search space")
    return dict(parameters)


def policy_predictions(components, minority_class):
    experts = [
        components["linear"],
        components["observed_rbf"],
        components["expanded_rbf"],
    ]
    return np.stack(
        [
            consensus_prediction(components["anchor"], experts, minority_class, q)
            for q in CONSENSUS_LEVELS
        ]
    )


class TrainingObjective:
    """Pooled out-of-fold objective with no access to query labels."""

    def __init__(self, x, y, minority_class, *, random_state=2025, cv=3):
        if isinstance(cv, bool) or not isinstance(cv, int) or cv < 2:
            raise ValueError("cv must request at least two folds")
        x, y, _, minority_class, random_state = validate_inputs(
            x, y, np.asarray(x)[:1], minority_class, random_state
        )
        self.y = y
        self.minority_class = minority_class
        self.random_state = random_state
        self.used_folds = min(cv, int(np.unique(y, return_counts=True)[1].min()))
        if self.used_folds < 2:
            raise ValueError("each class needs at least two training examples")
        self.splits = list(
            StratifiedKFold(
                n_splits=self.used_folds,
                shuffle=True,
                random_state=random_state,
            ).split(x, y)
        )
        self.identity = {
            "training_features": _array_fingerprint(x),
            "training_labels": _array_fingerprint(y),
            "minority_class": int(minority_class),
            "folds": [
                {
                    "fit": _array_fingerprint(np.asarray(fit, dtype=np.int64)),
                    "hold": _array_fingerprint(np.asarray(hold, dtype=np.int64)),
                }
                for fit, hold in self.splits
            ],
        }
        self.fitters = []
        for fold, (fit, hold) in enumerate(self.splits):
            fold_seed = (random_state + 1009 * (fold + 1)) % 2**32
            self.fitters.append(
                ComponentFitter(x[fit], y[fit], x[hold], minority_class, fold_seed)
            )
        self.cache = {}

    def evaluate(self, parameters):
        parameters = validate_parameters(parameters)
        key = tuple(parameters[name] for name in SEARCH_SPACE)
        if key not in self.cache:
            predictions = np.empty((len(CONSENSUS_LEVELS), len(self.y)), dtype=np.int64)
            for fitter, (_, hold) in zip(self.fitters, self.splits):
                predictions[:, hold] = policy_predictions(
                    fitter.components(parameters), self.minority_class
                )
            self.cache[key] = predictions
        predictions = self.cache[key]
        scores = [
            {"q": q, **classification_metrics(self.y, predictions[index])}
            for index, q in enumerate(CONSENSUS_LEVELS)
        ]
        best = min(
            range(len(scores)),
            key=lambda index: (
                -scores[index]["balanced_accuracy"],
                -scores[index]["macro_f1"],
                scores[index]["q"],
            ),
        )
        return scores[best], scores


def run_search(
    objective: TrainingObjective,
    *,
    random_state=2025,
    n_trials=100,
    history_path=None,
):
    """Run a reproducible TPE search and optionally checkpoint completed trials."""
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    history_path = Path(history_path) if history_path is not None else None
    if int(random_state) != objective.random_state:
        raise ValueError("search random_state must match the objective random_state")
    contract = {
        "schema_version": 2,
        "random_state": int(random_state),
        "n_trials": n_trials,
        "cv": objective.used_folds,
        "search_space": SEARCH_SPACE,
        "default_parameters": DEFAULT_PARAMETERS,
        "startup_trials": 30,
        "consensus_levels": list(CONSENSUS_LEVELS),
        "objective": "pooled training OOF balanced accuracy; best q including anchor-only",
        "task_identity": objective.identity,
        "versions": {
            "numpy": np.__version__,
            "optuna": optuna.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    records = []
    if history_path is not None and history_path.exists():
        saved = json.loads(history_path.read_text())
        if saved["contract"] != contract:
            raise ValueError("saved search contract does not match this run")
        records = saved["trials"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state, n_startup_trials=30),
        pruner=optuna.pruners.NopPruner(),
    )
    study.enqueue_trial(DEFAULT_PARAMETERS)
    for index in range(n_trials):
        trial = study.ask()
        parameters = {
            name: trial.suggest_categorical(name, choices)
            for name, choices in SEARCH_SPACE.items()
        }
        if index < len(records):
            record = records[index]
            if record["trial"] != index or record["parameters"] != parameters:
                raise ValueError("saved TPE history does not reproduce")
            study.tell(trial, record["balanced_accuracy"])
            continue
        selected, scores = objective.evaluate(parameters)
        record = {
            "trial": index,
            "parameters": parameters,
            "selected_q": selected["q"],
            "balanced_accuracy": selected["balanced_accuracy"],
            "macro_f1": selected["macro_f1"],
            "q_scores": scores,
        }
        study.tell(trial, selected["balanced_accuracy"])
        records.append(record)
        if history_path is not None:
            _atomic_json(history_path, {"contract": contract, "trials": records})
    best = min(
        records,
        key=lambda record: (
            -record["balanced_accuracy"],
            -record["macro_f1"],
            record["trial"],
            record["selected_q"],
        ),
    )
    return dict(best), records


def classification_metrics(y, prediction):
    y, prediction = np.asarray(y), np.asarray(prediction)
    labels = np.unique(y)
    if prediction.shape != y.shape or not np.isin(prediction, labels).all():
        raise ValueError("prediction shape or labels do not match the task")
    recalls, f1s = [], []
    for label in labels:
        true, predicted = y == label, prediction == label
        true_positive = int(np.sum(true & predicted))
        recalls.append(true_positive / int(np.sum(true)))
        denominator = int(np.sum(true)) + int(np.sum(predicted))
        f1s.append(2 * true_positive / denominator if denominator else 0.0)
    return {"balanced_accuracy": float(np.mean(recalls)), "macro_f1": float(np.mean(f1s))}


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _array_fingerprint(values):
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()

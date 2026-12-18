import json
import math

import numpy as np
import pytest
from sklearn.datasets import make_classification

from scale_imbalance import DEFAULT_PARAMETERS, SEARCH_SPACE, fit_predict_scale
from scale_imbalance.components import validate_inputs
from scale_imbalance.heads import (
    CONSENSUS_LEVELS,
    consensus_prediction,
    rbf_gamma,
    scale_gamma,
)


EXPECTED_SPACE = {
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

EXPECTED_DEFAULT = {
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


def _task(random_state=11):
    x, y = make_classification(
        n_samples=72,
        n_features=8,
        n_informative=6,
        n_redundant=0,
        weights=[0.75, 0.25],
        random_state=random_state,
    )
    return x[:60], y[:60], x[60:]


def test_current_compact_protocol_is_exact():
    assert SEARCH_SPACE == EXPECTED_SPACE
    assert list(SEARCH_SPACE) == list(EXPECTED_SPACE)
    assert math.prod(map(len, SEARCH_SPACE.values())) == 1728
    assert DEFAULT_PARAMETERS == EXPECTED_DEFAULT
    assert CONSENSUS_LEVELS == (1, 2, 3, 4)


def test_fit_predict_returns_complete_training_selected_result(tmp_path):
    x, y, query = _task()
    result = fit_predict_scale(
        x,
        y,
        query,
        minority_class=1,
        n_trials=2,
        cv=2,
        random_state=2025,
        history_path=tmp_path / "history.json",
    )
    assert result.predictions.shape == (len(query),)
    assert set(result.parameters) == set(SEARCH_SPACE)
    assert result.consensus_q in CONSENSUS_LEVELS
    assert result.trials[0]["parameters"] == EXPECTED_DEFAULT
    assert len(result.trials) == 2
    assert (tmp_path / "history.json").exists()
    contract = json.loads((tmp_path / "history.json").read_text())["contract"]
    assert contract["startup_trials"] == 30
    assert contract["consensus_levels"] == [1, 2, 3, 4]
    assert contract["task_identity"]["training_features"]


def test_consensus_is_one_way_to_the_minority_class():
    anchor = np.array([0, 0, 1, 2])
    experts = [
        np.array([1, 0, 0, 1]),
        np.array([1, 2, 0, 1]),
        np.array([0, 1, 2, 1]),
    ]
    prediction = consensus_prediction(anchor, experts, minority_class=1, q=2)
    np.testing.assert_array_equal(prediction, np.array([1, 0, 1, 1]))


def test_q4_is_exact_anchor_only_fallback():
    anchor = np.array([0, 2, 1, 0])
    experts = [np.ones_like(anchor) for _ in range(3)]
    prediction = consensus_prediction(anchor, experts, minority_class=1, q=4)
    np.testing.assert_array_equal(prediction, anchor)
    assert prediction is not anchor


def test_history_is_bound_to_the_training_task(tmp_path):
    history = tmp_path / "history.json"
    x, y, query = _task()
    fit_predict_scale(
        x,
        y,
        query,
        minority_class=1,
        n_trials=1,
        cv=2,
        random_state=2025,
        history_path=history,
    )
    changed = x.copy()
    changed[0, 0] += 1.0
    with pytest.raises(ValueError, match="contract"):
        fit_predict_scale(
            changed,
            y,
            query,
            minority_class=1,
            n_trials=1,
            cv=2,
            random_state=2025,
            history_path=history,
        )


def test_gamma_conventions():
    constant = np.ones((5, 4), dtype=np.float32)
    assert rbf_gamma(constant, 1.0) == "scale"
    assert rbf_gamma(constant, 4.0) == 4.0
    assert scale_gamma(constant) == 0.25

    tiny = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-7]], dtype=np.float32)
    expected = 4.0 / (tiny.shape[1] * np.asarray(tiny, dtype=np.float64).var())
    assert rbf_gamma(tiny, 4.0) == pytest.approx(expected)


@pytest.mark.parametrize("name,value", [("minority", 1.9), ("seed", 2025.9)])
def test_non_integer_public_parameters_are_rejected(name, value):
    x, y, query = _task()
    minority = value if name == "minority" else 1
    seed = value if name == "seed" else 2025
    with pytest.raises(ValueError, match="must be an integer"):
        validate_inputs(x, y, query, minority, seed)


def test_empty_training_labels_have_a_public_error():
    with pytest.raises(ValueError, match="non-empty"):
        fit_predict_scale(np.empty((0, 3)), np.array([]), np.ones((1, 3)), n_trials=1)


def test_query_labels_are_not_part_of_the_public_api():
    import inspect

    assert "y_query" not in inspect.signature(fit_predict_scale).parameters

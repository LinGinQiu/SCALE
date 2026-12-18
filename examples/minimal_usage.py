"""Small self-contained SCALE example using synthetic frozen features."""

from sklearn.datasets import make_classification
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

from scale_imbalance import fit_predict_scale


x, y = make_classification(
    n_samples=160,
    n_features=12,
    n_informative=8,
    weights=[0.8, 0.2],
    random_state=7,
)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25, stratify=y, random_state=7
)

result = fit_predict_scale(
    x_train,
    y_train,
    x_test,
    minority_class=1,
    n_trials=5,
    random_state=2025,
)
print(f"Selected voting threshold q = {result.consensus_q}")
print(f"Test balanced accuracy = {balanced_accuracy_score(y_test, result.predictions):.3f}")

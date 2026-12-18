# SCALE

**Support Calibration with Anchored Local Experts for Imbalanced Time-Series Classification**

Accepted at **ICLR 2027**.

SCALE classifies imbalanced time series from frozen encoder features. A class-balanced
classifier makes the initial prediction. Three experts can change it to the minority
class when enough of them agree. SCALE selects the voting threshold and model
parameters by cross-validation on the training set.

> **Release status**
>
> The core SCALE implementation, a runnable example, and tests are available now.
> We are preparing the benchmark scripts, experimental results, and instructions
> for reproducing the paper.

## Quick start

With Python 3.10 or later, run the following from the repository root.

```bash
python -m pip install .
python examples/minimal_usage.py
```

The [example](examples/minimal_usage.py) uses synthetic features and runs five
search trials. It requires no dataset or encoder downloads.

## Use your own embeddings

Pass two feature matrices with one row per time series and the same number of
columns. Use integer class labels for the training set.

```python
from scale_imbalance import fit_predict_scale

result = fit_predict_scale(x_train, y_train, x_test, minority_class=1)
y_pred = result.predictions
```

Omit `minority_class` to select the least frequent training class automatically.
The default search uses 100 trials and three stratified folds, with fewer folds
when necessary. Each class needs at least two training examples.

To run the [tests](tests/test_scale.py), install the test dependencies with
`python -m pip install -e '.[test]'` and run `python -m pytest`.

# Convex hull-based feature selection

Select a small set of features for classification using class-specific convex hulls. This repository provides the original `convex_feature_select` API and the CHFS2 research workflow in one Python distribution.

## How the two steps work

For each candidate subset, construct a closed convex hull for each class using the training rows. The score $\Delta_{CH}$ is the fraction of training points that belong to exactly one hull. A larger value indicates less overlap at the observed points.

1. Rank the candidate subsets by $\Delta_{CH}$. A classifier is optional at this stage.
2. If requested, evaluate the top *m* candidates with a classifier and keep the subset with the highest mean validation score.

With complete data and exact geometry, adding a feature cannot decrease the geometric score. Classifier accuracy has no such guarantee. Use `sizes="up_to"` to search smaller subsets too. The number of combinations can grow rapidly, even for modest input widths.

## Installation

Use Python 3.10 or newer. From a clone of this repository, install the package or the full development environment.

```bash
python -m pip install -e .
python -m pip install -e ".[dev,signal,reference]"
```

The `reference` extra provides POT and skrebate. The `signal` extra adds PyWavelets for alternative wavelet transforms. The default Ricker workflow uses NumPy. For locked dependencies use `uv sync --locked --all-extras`.

## Quick start

Both selectors use the same geometric scoring code. Fit only on training rows. Keep any learned preprocessing inside the candidate classifier pipeline.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from convex_feature_select import CHFSSelector, ConvexHullFeatureSelector

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
model = make_pipeline(StandardScaler(), SVC())

# Existing API with a full list of (column tuple, score) pairs.
selector = ConvexHullFeatureSelector(
    n_features_to_select=2, top_m=4, estimator=model, cv=4
).fit(X_train, y_train)
print(selector.summary())

# CHFS2 transformer with a bounded shortlist and reusable validation records.
pipeline = make_pipeline(CHFSSelector(k=2, top_m=4, estimator=model, cv=4), model)
pipeline.fit(X_train, y_train)
selected = pipeline[0].get_support(indices=True)
predictions = pipeline.predict(X_test)
```

| Interface | Screening only | Classifier step | Ranking |
| --- | --- | --- | --- |
| `ConvexHullFeatureSelector` | Omit the estimator or set `top_m=1` | Pass an estimator with `top_m>1`. Custom scoring is supported. | Full ranking of evaluated subsets. `max_subsets` caps enumeration. |
| `CHFSSelector` | Set `top_m=0` (default) | A positive budget enables stratified, optionally grouped inner CV. The default estimator is a scaled RBF SVM. | Retains the shortlist. `top_m` limits storage and validation, not enumeration. |

CHFS2 projects rank-deficient classes into their affine spans and checks the residual before testing membership. Complete training points belong to their own closed hulls by construction. These corrections can change scores on degenerate or near-boundary samples compared with earlier versions.

## Research workflows

The [main notebook](Run_CHFS2.ipynb) opens in planning mode. Set `RUN = True` to execute the selected configuration. The notebooks and [method notes](docs/methods.md) include instructions in Chinese.

```bash
chfs2 plan examples/quickstart.toml
chfs2 run examples/quickstart.toml --out runs/demo
chfs2 aggregate runs/demo
```

Use a new directory for each experiment. To continue an interrupted run, add `--resume` to the run command. The manifest checks the input fingerprint, split assignments, protocol, code and dependency versions before reusing checkpoints. To run just one stage, try `chfs2 stage examples/quickstart.toml dch --out runs/staged --fold 0`.

- [Quick start](examples/quickstart.toml) uses synthetic data without a download. [Full comparison](examples/comparison.toml) adds MMD, Sinkhorn, ReliefF and an exhaustive wrapper.
- [Signal preparation](Make_SHM_CSV.ipynb) and [SHM configuration](examples/shm.toml) prepare one trace per source file. Within-class pairing happens **after splitting** and only on training rows. If several measurements come from one specimen, use its group ID at both validation levels. Precomputed mixtures with shared parents cannot be treated as independent rows.
- [Synthetic studies](Synthetic_studies.ipynb) compare convex and non-convex class geometry. [Runtime studies](Scaling_and_figures.ipynb) generate measurements and draw figures from CSV files.
- [Breast cancer](examples/example1_breast_cancer.py), [Iris](examples/example2_multiclass_pipeline.py) and [metric-only](examples/example3_metric_only.py) examples continue to use the original interface.

The experiment runner computes rankings on each outer training partition, uses inner scores to choose among shortlisted candidates, and evaluates on held-out outer rows. Inner scores are conditional on the shortlist. Use outer predictions for performance estimates and predefine the budgets you compare.

## Tests

```bash
python -m pytest -q
```

## Existing API

### `ConvexHullFeatureSelector`

Scikit-learn compatible estimator (implements `fit`, `transform`, `fit_transform`).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `n_features_to_select` | int | 3 | Cardinality of selected subset |
| `top_m` | int | 50 | Top-m subsets shortlisted for Step 2 |
| `estimator` | sklearn classifier | None | Used in Step 2; if None, skips Step 2 |
| `cv` | int | 5 | Cross-validation folds |
| `scoring` | str | `'accuracy'` | CV scoring metric |
| `max_subsets` | int | None | Cap on Step 1 search space |
| `n_jobs` | int | 1 | Parallel jobs for CV |
| `verbose` | int | 0 | Verbosity (0/1/2) |

**Fitted attributes:**

| Attribute | Description |
|---|---|
| `selected_features_` | Tuple of selected feature indices |
| `delta_ch_score_` | Δ_CH value of the selected subset |
| `cv_score_` | Mean CV accuracy (None if Step 2 skipped) |
| `ranking_` | Full Step 1 ranking `[(indices, delta_ch), …]` |
| `n_features_in_` | Number of input features |

**Methods:** `fit`, `transform`, `fit_transform`, `get_support`, `get_feature_names_out`, `summary`

---

### `delta_ch(X, y, feature_indices=None)`

Compute Δ_CH for a single feature subset.

```python
from convex_feature_select import delta_ch
score = delta_ch(X, y, feature_indices=[2, 7, 21])
```

---

### `rank_subsets(X, y, n_features_to_select, *, max_subsets=None)`

Rank all C(n_features, k) subsets by Δ_CH.

```python
from convex_feature_select import rank_subsets
ranking = rank_subsets(X, y, n_features_to_select=3)
# [(feature_tuple, delta_ch_score), …] sorted descending
```

---

## License

MIT — see [LICENSE](LICENSE).

---

## Citation

If you use this package in academic work, please cite:

```bibtex
@article{du2025convex,
  title   = {Feature selection for classification models using feature space
             geometric structure revealed by convex hulls},
  author  = {Du, Dongjin and Karve, Pranav and Mahadevan, Sankaran},
  journal = {(under review)},
  year    = {2025},
}
```

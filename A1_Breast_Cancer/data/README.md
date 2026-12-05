# A1 — Breast Cancer Wisconsin (Diagnostic)

No download is required: the dataset ships with scikit-learn.

```python
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer(as_frame=True)   # 569 x 30, target 0=malignant, 1=benign
```

Original source: UCI Machine Learning Repository, dataset id 17
<https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic>

If you prefer the UCI copy:

```python
from ucimlrepo import fetch_ucirepo
bc = fetch_ucirepo(id=17)
X, y = bc.data.features, bc.data.targets
```

The notebook maps the target so that **malignant = 1** (positive class).

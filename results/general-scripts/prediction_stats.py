"""
Loading of per-image prediction tables and the statistics used by
evaluate_predictions.py and evaluate_corner_test.py.

Needs only numpy and scipy. "Score" always means: higher = more likely Drusen.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

K_FOLDS = 10


# Loading

class Table:
    """Columns of the predictions.csv files of all folds as numpy arrays."""

    def __init__(self, rows):
        self.image = np.array([r["image_name"] for r in rows])
        self.patient = np.array([r["patient_id"] for r in rows])
        self.fold = np.array([int(r["fold"]) for r in rows])
        self.y = np.array([int(r["label"]) for r in rows])
        self.pred = np.array([int(r["pred"]) for r in rows])
        self.softmax = np.array([float(r["score"]) for r in rows])
        self.is_diffusion = rows[0]["votes_1"] != ""
        if self.is_diffusion:
            self.votes = np.array([[int(r["votes_0"]), int(r["votes_1"])] for r in rows])
            self.n = int(self.votes[0].sum())
            if not (self.votes.sum(1) == self.n).all():
                raise ValueError("Images were evaluated with different N")
            self.margin = np.array([float(r["error_0"]) - float(r["error_1"]) for r in rows])
        else:
            self.margin = np.array([float(r["logit_1"]) - float(r["logit_0"]) for r in rows])

    def __len__(self):
        return len(self.y)

    def logit(self, kind):
        """Uncalibrated log-odds of Drusen.

        margin  diffusion: error(no Drusen) - error(Drusen); ResNet50: logit difference.
                The softmax score of predictions.csv is the sigmoid of this value.
        votes   log-odds of the vote share (+0.5 per class, so that 0 and N votes stay finite)
        """
        if kind == "margin":
            return self.margin
        return np.log((self.votes[:, 1] + 0.5) / (self.votes[:, 0] + 0.5))


def load_cv(root, split, k_folds=K_FOLDS):
    """Join {root}/fold{i}/{split}/predictions.csv over all folds."""
    rows, header = [], None
    for i in range(k_folds):
        path = Path(root) / f"fold{i}" / split / "predictions.csv"
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            fold_rows = list(reader)
        if "error_0" not in reader.fieldnames:
            raise ValueError(f"{path} was written by an older inference.py (no error/logit columns); re-run it")
        if any(r["fold"] != str(i) for r in fold_rows):
            raise ValueError(f"{path} contains rows of another fold")
        rows += fold_rows
    names = [r["image_name"] for r in rows]
    if len(set(names)) != len(names):
        raise ValueError(f"An image appears more than once in the {split} tables of {root}")
    return Table(rows)


# Metrics

def auc(y, s):
    """Mann-Whitney AUC with tie correction."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def within_fold_auc(y, s, fold):
    """AUC over pairs from the same fold only, i.e. scored by the same model."""
    hits = pairs = 0.0
    for f in np.unique(fold):
        m = fold == f
        n = y[m].sum() * (1 - y[m]).sum()
        if n:
            hits += auc(y[m], s[m]) * n
            pairs += n
    return hits / pairs if pairs else np.nan


def average_precision(y, s):
    precision, recall = pr_points(y, s)
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def _cumulative(y, s):
    """True/false positives when predicting Drusen for score >= each distinct value (descending)."""
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last]
    return tp, last + 1 - tp, s[last]


def pr_points(y, s):
    tp, fp, _ = _cumulative(y, s)
    return tp / (tp + fp), tp / max(y.sum(), 1)


def roc_points(y, s):
    tp, fp, _ = _cumulative(y, s)
    return np.r_[0, fp / (len(y) - y.sum())], np.r_[0, tp / y.sum()]


def class_metrics(y, pred):
    tp = np.sum((pred == 1) & (y == 1))
    tn = np.sum((pred == 0) & (y == 0))
    fp = np.sum((pred == 1) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "accuracy": (tp + tn) / len(y),
            "sensitivity": np.divide(tp, tp + fn),
            "specificity": np.divide(tn, tn + fp),
            "precision": np.divide(tp, tp + fp),
            "f1": np.divide(2 * tp, 2 * tp + fp + fn),
        }


# Thresholds and calibration (fitted on validation predictions only)

def threshold_at_specificity(y, s, target):
    """Lowest threshold (predict Drusen if score >= threshold) with specificity >= target."""
    tp, fp, values = _cumulative(y, s)
    ok = 1 - fp / (len(y) - y.sum()) >= target - 1e-12
    return values[np.flatnonzero(ok)[-1]] if ok.any() else np.nextafter(values[0], np.inf)


def threshold_at_sensitivity(y, s, target):
    """Highest threshold with sensitivity >= target."""
    tp, fp, values = _cumulative(y, s)
    return values[np.flatnonzero(tp / y.sum() >= target - 1e-12)[0]]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -700, 700)))


def nll(y, z):
    return float(np.mean(np.logaddexp(0, z) - y * z))


def fit_temperature(y, z):
    """Temperature T minimising the log loss of sigmoid(z / T)."""
    scale = max(float(np.std(z)), 1e-12)
    result = minimize_scalar(lambda log_t: nll(y, z / (scale * np.exp(log_t))),
                             bounds=(-10, 10), method="bounded")
    return scale * float(np.exp(result.x))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def reference_mask(valid, test, fold):
    """Validation rows usable for test fold `fold`: no image and no patient of that fold.

    The Drusen validation images of fold i are the Drusen test images of fold i+1 (the
    negatives are mostly different images of the same patient group), and a single
    validation fold has only 9-14 images per class. Thresholds and temperatures for test
    fold i are therefore fitted on the validation predictions of all folds, without the
    images of every patient in test fold i.
    """
    return ~np.isin(valid.patient, test.patient[test.fold == fold])


# Uncertainty

def risk_coverage(uncertainty, correct):
    """Error rate among the k most certain images, k = 1..n.

    Images with equal uncertainty are exchangeable: their errors are spread evenly over
    the tied positions, so the curve does not depend on the order of the table.
    """
    values, group = np.unique(uncertainty, return_inverse=True)
    rate = np.bincount(group, weights=1.0 - correct) / np.bincount(group)
    errors = np.cumsum(rate[np.sort(group)])
    k = np.arange(1, len(correct) + 1)
    return k / len(correct), errors / k


def aurc(uncertainty, correct):
    return float(risk_coverage(uncertainty, correct)[1].mean())


def error_auroc(uncertainty, correct):
    return auc(1 - correct.astype(int), uncertainty)


# Bootstrap

def cluster_resamples(patient, n_boot, seed):
    """Row indices of n_boot resamples in which patients (not images) are drawn."""
    rng = np.random.default_rng(seed)
    _, group = np.unique(patient, return_inverse=True)
    members = [np.flatnonzero(group == g) for g in range(group.max() + 1)]
    return [np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
            for _ in range(n_boot)]


def summarize(point, samples):
    """{metric: value} and a list of such dicts -> {metric: {value, ci95}}."""
    out = {}
    for key, value in point.items():
        values = np.array([s[key] for s in samples], dtype=float)
        values = values[np.isfinite(values)]
        ci = np.percentile(values, [2.5, 97.5]).tolist() if len(values) else [None, None]
        out[key] = {"value": float(value), "ci95": ci}
    return out

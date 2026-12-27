"""
Pooled evaluation of the 10-fold cross-validation from the per-image tables:
confidence intervals, paired model comparison, operating points, calibration and
uncertainty.

Input: for every model a directory written by configs/evaluation/<model>.yaml,
    {root}/fold{0..9}/{test,valid}/predictions.csv   (and test/predictions_draws.npz)

Usage (first model = reference; every other model is compared with it):
    python results/general-scripts/evaluate_predictions.py \
        --model diffusion=/checkpoints/final-models/evaluation/unet-finetuned \
        --model resnet50=/checkpoints/final-models/evaluation/baseline-resnet50 \
        --archive diffusion=results/fundus-unet/finetuned-model/cv_results/10_fold_cv_summary_n501.json \
        --output /checkpoints/final-models/evaluation/report

Output: evaluation.json, evaluation.md and three figures. They contain only aggregated
numbers and curves, no file names or patient keys.

How the numbers are made:
- Every test image is scored by the one fold model that did not see it; all 222
  predictions are pooled. "auc" uses all pairs, "auc_within_fold" only pairs scored by
  the same model (it does not depend on the scores of different models being comparable).
- 95% CI: percentile bootstrap over patients. Model differences use the same resamples
  for both models. Trained models, thresholds and temperatures stay fixed, so the CIs
  describe the sampling of patients, not the variation between training runs.
- "Default" metrics use the class the model outputs (majority vote / argmax).
- Thresholds and temperatures for test fold i come from the validation predictions of
  all folds without the patients of test fold i, never from the test fold.
- Sensitivity at a fixed specificity read off the test ROC curve is also given, marked
  as descriptive, because its threshold is chosen on the test data.
- For the diffusion model two scores exist: the error margin (used for the archived AUC)
  and the vote share (used for its class decision). --score auto takes the one with the
  higher AUC on the validation predictions; both test AUCs are always reported.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import prediction_stats as ps

REPO = Path(__file__).resolve().parents[2]
TARGETS = (0.90, 0.95)
N_GRID = (1, 3, 5, 11, 25, 51, 101, 251, 501)
COLORS = ["#257de0", "#f47230", "#00b894"]        # fixed per position of --model
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


class Model:
    def __init__(self, name, root, score):
        self.name, self.root = name, Path(root)
        self.test, self.valid = ps.load_cv(root, "test"), ps.load_cv(root, "valid")
        kinds = ["margin", "votes"] if self.test.is_diffusion else ["margin"]
        self.valid_auc = {k: ps.auc(self.valid.y, self.valid.logit(k)) for k in kinds}
        self.kind = max(kinds, key=self.valid_auc.get) if score == "auto" or len(kinds) == 1 else score
        self.z = self.test.logit(self.kind)
        self.fit_on_validation()

    def fit_on_validation(self):
        t, v, zv = self.test, self.valid, self.valid.logit(self.kind)
        self.temperature = np.zeros(ps.K_FOLDS)
        self.p_calibrated = np.zeros(len(t))
        self.operating = {}
        for rule, fit in (("spec", ps.threshold_at_specificity), ("sens", ps.threshold_at_sensitivity)):
            for target in TARGETS:
                pred = np.zeros(len(t), dtype=int)
                for f in range(ps.K_FOLDS):
                    ref, m = ps.reference_mask(v, t, f), t.fold == f
                    pred[m] = self.z[m] >= fit(v.y[ref], zv[ref], target)
                self.operating[f"{rule}{round(100 * target)}"] = pred
        for f in range(ps.K_FOLDS):
            ref, m = ps.reference_mask(v, t, f), t.fold == f
            self.temperature[f] = ps.fit_temperature(v.y[ref], zv[ref])
            self.p_calibrated[m] = ps.sigmoid(self.z[m] / self.temperature[f])
        self.p_raw = ps.sigmoid(self.z)
        # Uncertainty: diffusion = Bernoulli variance of the vote share (Favero et al.);
        # ResNet50 = softmax entropy. Both are 0 for a certain and maximal for a tied decision.
        if t.is_diffusion:
            share = t.votes[:, 1] / t.n
            self.uncertainty = share * (1 - share)
        else:
            q = np.logaddexp(0, -np.abs(self.z))          # -log p of the predicted class
            self.uncertainty = q + np.abs(self.z) * ps.sigmoid(-np.abs(self.z))

    def metrics(self, i):
        t = self.test
        y, z = t.y[i], self.z[i]
        out = {f"default_{k}": v for k, v in ps.class_metrics(y, t.pred[i]).items()}
        out["auc"] = ps.auc(y, z)
        out["auc_within_fold"] = ps.within_fold_auc(y, z, t.fold[i])
        out["average_precision"] = ps.average_precision(y, z)
        for name, pred in self.operating.items():
            m = ps.class_metrics(y, pred[i])
            out[f"val_{name}_sensitivity"] = m["sensitivity"]
            out[f"val_{name}_specificity"] = m["specificity"]
        fpr, tpr = ps.roc_points(y, z)
        for target in TARGETS:
            out[f"roc_sensitivity_at_spec{round(100 * target)}"] = tpr[1 - fpr >= target - 1e-12].max()
            out[f"roc_specificity_at_sens{round(100 * target)}"] = 1 - fpr[tpr >= target - 1e-12].min()
        out["brier_raw"] = ps.brier(y, self.p_raw[i])
        out["brier_calibrated"] = ps.brier(y, self.p_calibrated[i])
        correct = (t.pred[i] == y).astype(float)
        out["uncertainty_error_auroc"] = ps.error_auroc(self.uncertainty[i], correct)
        out["aurc"] = ps.aurc(self.uncertainty[i], correct)
        return out

    def score_diagnostics(self):
        """Is the softmax score of predictions.csv saturated, and do both scores agree?"""
        t = self.test
        out = {
            "score_used": self.kind,
            "validation_auc": self.valid_auc,
            "test_auc": {k: ps.auc(t.y, t.logit(k)) for k in self.valid_auc},
            "test_auc_softmax_column": ps.auc(t.y, t.softmax),
            "softmax_exactly_0_or_1": int(np.sum((t.softmax == 0) | (t.softmax == 1))),
            "softmax_distinct_values": len(np.unique(t.softmax)),
            "errors": int(np.sum(t.pred != t.y)),
            "temperature_per_fold": self.temperature.tolist(),
        }
        if t.is_diffusion:
            out["class_by_margin_differs_from_vote"] = int(np.sum((t.margin > 0) != (t.pred == 1)))
        return out

    def n_ablation(self):
        """Metrics for smaller N, using the first n of the stored evaluations of every image."""
        paths = [self.root / f"fold{f}" / "test" / "predictions_draws.npz" for f in range(ps.K_FOLDS)]
        if not self.test.is_diffusion or not all(p.exists() for p in paths):
            return None
        files = [np.load(p) for p in paths]
        errors = np.concatenate([f["errors"] for f in files])
        y = np.concatenate([f["labels"] for f in files])
        if not np.array_equal(y, self.test.y):
            raise ValueError(f"{self.name}: predictions_draws.npz does not match predictions.csv")
        out = {}
        for n in sorted({n for n in N_GRID if n <= errors.shape[2]} | {errors.shape[2]}):
            e = errors[:, :, :n].astype(np.float64)
            votes = np.sum(e[:, 1] < e[:, 0], axis=1)
            out[n] = {**ps.class_metrics(y, (votes > n / 2).astype(int)),
                      "auc_votes": ps.auc(y, votes), "auc_margin": ps.auc(y, (e[:, 0] - e[:, 1]).mean(1))}
        return {n: {k: float(v) for k, v in m.items()} for n, m in out.items()}


def check_archive(model, path):
    """Per-fold metrics recomputed from the table vs. the archived CV summary (4 decimals)."""
    with open(path) as f:
        archived = json.load(f)["per_fold"]
    names = {"accuracy": "accuracy", "f1": "f1", "precision": "precision", "recall": "sensitivity"}
    worst = 0.0
    for fold, old in enumerate(archived):
        m = model.test.fold == fold
        new = ps.class_metrics(model.test.y[m], model.test.pred[m])
        new = {k: new[v] for k, v in names.items()} | {"auc": ps.auc(model.test.y[m], model.test.softmax[m])}
        worst = max([worst] + [abs(new[k] - old[k]) for k in old])
    return {"file": str(path), "max_abs_difference": worst, "identical_to_4_decimals": bool(worst < 1e-4)}


def overlap_images(model):
    """Test images whose patient also has an image in the split the fold model was trained on.

    The split is the split_prefix recorded in the run manifest of the evaluation.
    """
    sys.path.insert(0, str(REPO))
    from utils.predictions import patient_id, read_split
    table = model.test
    mask = np.zeros(len(table), dtype=bool)
    for f in range(ps.K_FOLDS):
        with open(model.root / f"fold{f}" / "run_manifest.jsonl") as manifest:
            prefix = json.loads(manifest.readlines()[-1])["config"]["split_prefix"]
        train = {patient_id(r["image_name"], str(REPO)) for r in read_split(str(REPO), prefix, "train")[1]}
        mask |= (table.fold == f) & np.isin(table.patient, list(train))
    return mask


def align(models):
    """Same images in the same order for all models (needed for the paired bootstrap)."""
    first = models[0].test
    for m in models[1:]:
        for name in ("image", "patient", "fold", "y"):
            if not np.array_equal(getattr(first, name), getattr(m.test, name)):
                raise ValueError(f"{m.name} and {models[0].name} were evaluated on different images")


# Figures

def figures(models, resamples, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / name, dpi=200)
        plt.close(fig)

    def band(ax, x, curves, color):
        low, high = np.nanpercentile(curves, [2.5, 97.5], axis=0)
        ax.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)

    x = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for model, color in zip(models, COLORS):
        y, z = model.test.y, model.z

        def roc(i):
            fpr, tpr = ps.roc_points(y[i], z[i])
            return np.array([tpr[fpr <= v + 1e-12].max() for v in x])

        def pr(i):
            precision, recall = ps.pr_points(y[i], z[i])
            return np.array([precision[recall >= v - 1e-12].max() for v in x])

        samples = resamples[:1000]
        band(axes[0], x, [roc(i) for i in samples], color)
        band(axes[1], x, [pr(i) for i in samples], color)
        everything = np.arange(len(y))
        axes[0].step(x, roc(everything), where="post", color=color, linewidth=2,
                     label=f"{model.name} (AUC {ps.auc(y, z):.3f})")
        axes[1].plot(x, pr(everything), color=color, linewidth=2,
                     label=f"{model.name} (AP {ps.average_precision(y, z):.3f})")
        default = ps.class_metrics(y, model.test.pred)
        axes[0].plot(1 - default["specificity"], default["sensitivity"], "o", markersize=9, color=color,
                     markeredgecolor="white", markeredgewidth=2, zorder=5)
        axes[1].plot(default["sensitivity"], default["precision"], "o", markersize=9, color=color,
                     markeredgecolor="white", markeredgewidth=2, zorder=5)
    axes[0].plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":")
    axes[0].set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(-0.01, 1), ylim=(0, 1.02), title="ROC")
    axes[1].set(xlabel="Sensitivity (recall)", ylabel="Precision (balanced test set)", xlim=(0, 1.01),
                ylim=(0, 1.02), title="Precision–recall (interpolated)")
    for ax in axes:
        ax.plot([], [], "o", color=MUTED, markersize=7, label="default decision")
        ax.legend(loc="lower right" if ax is axes[0] else "lower left")
    save(fig, "roc_pr.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, attribute, title in ((axes[0], "p_raw", "Uncalibrated"),
                                 (axes[1], "p_calibrated", "Temperature scaled (validation data)")):
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":")
        for model, color in zip(models, COLORS):
            p, y = getattr(model, attribute), model.test.y
            bins = np.array_split(np.argsort(p, kind="stable"), 8)
            ax.plot([p[b].mean() for b in bins], [y[b].mean() for b in bins], "o-", color=color, linewidth=2,
                    markersize=8, markeredgecolor="white", markeredgewidth=1.5, clip_on=False,
                    label=f"{model.name} (Brier {ps.brier(y, p):.3f})")
        ax.set(xlabel="Predicted probability of Drusen", xlim=(0, 1), ylim=(0, 1), title=title)
        ax.legend(loc="upper left")
    axes[0].set_ylabel("Observed fraction of Drusen (8 equal-sized bins)")
    save(fig, "calibration.png")

    fig, ax = plt.subplots(figsize=(7, 4.8))
    for model, color in zip(models, COLORS):
        correct = (model.test.pred == model.test.y).astype(float)
        coverage, _ = ps.risk_coverage(model.uncertainty, correct)
        band(ax, coverage, [np.interp(coverage, *ps.risk_coverage(model.uncertainty[i], correct[i]))
                            for i in resamples[:1000]], color)
        ax.plot(*ps.risk_coverage(model.uncertainty, correct), color=color, linewidth=2,
                label=f"{model.name} (AURC {ps.aurc(model.uncertainty, correct):.3f})")
    ax.set(xlabel="Coverage (most certain images kept)", ylabel="Error rate on kept images", xlim=(0, 1))
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    save(fig, "risk_coverage.png")



# Report

def fmt(entry, sign=False):
    low, high = entry["ci95"]
    f = "{:+.3f}" if sign else "{:.3f}"
    return f.format(entry["value"]) + (f" [{f.format(low)}, {f.format(high)}]" if low is not None else "")


def markdown(report, names):
    first = names[0]
    lines = ["# Pooled cross-validation results", "",
             f"{report['n_images']} images, {report['n_patients']} patients, "
             f"{report['n_boot']} patient-level bootstrap resamples, 95% CI in brackets.", "",
             "| Metric | " + " | ".join(names) + " | " + " | ".join(f"{first} − {n}" for n in names[1:]) + " |",
             "|---" * (2 * len(names)) + "|"]
    if len(names) == 1:
        lines[-2:] = [f"| Metric | {first} |", "|---|---|"]
    for key in report["models"][first]["metrics"]:
        cells = [fmt(report["models"][n]["metrics"][key]) for n in names]
        cells += [fmt(report["differences"][n][key], sign=True) for n in names[1:]]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines += ["", "`default_*`: class as output by the model. `val_*`: threshold set on validation data. "
              "`roc_*`: read off the test ROC curve, descriptive only.", ""]
    for n in names:
        entry = report["models"][n]
        lines += [f"## {n}", "", "```json",
                  json.dumps({k: v for k, v in entry.items() if k not in ("metrics", "n_ablation")}, indent=2), "```", ""]
        if entry["n_ablation"]:
            keys = list(next(iter(entry["n_ablation"].values())))
            lines += ["| N | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
            lines += [f"| {k} | " + " | ".join(f"{m[c]:.3f}" for c in keys) + " |" for k, m in entry["n_ablation"].items()]
            lines.append("")
    return "\n".join(lines)


def named(text):
    name, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected name=path, got {text!r}")
    return name, value


def main():
    parser = argparse.ArgumentParser(description="Pooled evaluation of cross-validated models.")
    parser.add_argument("--model", action="append", type=named, required=True, metavar="NAME=ROOT")
    parser.add_argument("--archive", action="append", type=named, default=[], metavar="NAME=SUMMARY_JSON",
                        help="Archived CV summary this model's default metrics must reproduce.")
    parser.add_argument("--score", choices=["auto", "margin", "votes"], default="auto",
                        help="Continuous score of the diffusion models (default: better one on validation data).")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if len(args.model) > len(COLORS):
        parser.error(f"at most {len(COLORS)} models per report")
    names = [n for n, _ in args.model]
    if len(set(names)) != len(names) or not {n for n, _ in args.archive} <= set(names):
        parser.error("--model names must be unique and --archive must refer to one of them")

    models = [Model(name, root, args.score) for name, root in args.model]
    align(models)
    table = models[0].test
    resamples = ps.cluster_resamples(table.patient, args.n_boot, args.seed)
    everything = np.arange(len(table))

    report = {"n_images": len(table), "n_patients": len(np.unique(table.patient)),
              "n_boot": args.n_boot, "seed": args.seed, "models": {}, "differences": {}}
    point = {m.name: m.metrics(everything) for m in models}
    samples = {m.name: [m.metrics(i) for i in resamples] for m in models}
    archive = dict(args.archive)
    for m in models:
        overlap = overlap_images(m)
        without = m.metrics(everything[~overlap])
        report["models"][m.name] = {
            "metrics": ps.summarize(point[m.name], samples[m.name]),
            "scores": m.score_diagnostics(),
            "without_images_of_training_patients": {
                "images_removed": int(overlap.sum()),
                **{k: float(without[k]) for k in ("default_accuracy", "default_sensitivity",
                                                  "default_specificity", "auc")}},
            "n_ablation": m.n_ablation(),
        }
        if m.name in archive:
            report["models"][m.name]["archive_check"] = check_archive(m, archive[m.name])
    for name in names[1:]:
        report["differences"][name] = ps.summarize(
            {k: point[names[0]][k] - point[name][k] for k in point[name]},
            [{k: a[k] - b[k] for k in a} for a, b in zip(samples[names[0]], samples[name])])

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "evaluation.json", "w") as f:
        json.dump(report, f, indent=2)
    text = markdown(report, names)
    (out / "evaluation.md").write_text(text, encoding="utf-8")
    figures(models, resamples, out)
    print(text)
    print(f"Saved: {out}/evaluation.json, evaluation.md, roc_pr.png, calibration.png, risk_coverage.png")
    failed = [n for n, e in report["models"].items() if not e.get("archive_check", {}).get("identical_to_4_decimals", True)]
    if failed:
        raise SystemExit(f"WARNING: {failed} do not reproduce the archived cross-validation results.")


if __name__ == "__main__":
    main()

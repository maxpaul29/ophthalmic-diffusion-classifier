"""
Aggregate k-fold cross-validation test results into mean +/- std per metric.

Reads inference_result.json from each fold's archived best_checkpoint
(written by experiments/fundus-unet/inference.py), and reports the mean and
standard deviation per metric across all folds — the number that should
actually be reported in the thesis instead of a single fold's point estimate.

With --predictions, it also joins the per-image tables of all folds
(fold{i}/<predictions>, written by the inference scripts, see
utils/predictions.py) into one table cv_<name of the file> in --cv-root, e.g.
fold{i}/predictions_n51.csv -> cv_predictions_n51.csv: one row per test image
of the cross-validation, every image appears exactly once over the folds.

run.py calls this automatically as the last step of every cross-validation
config (configs/*/cv*.yaml, step "aggregate"). Manual usage:
    python results/general-scripts/aggregate_cv_results.py \
        --cv-root /checkpoints/final-models/unet-finetuned/cv/10-folds-holdout \
        --k-folds 10
"""

import argparse
import csv
import json
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Aggregate k-fold CV inference results.")
    parser.add_argument("--cv-root", required=True,
                        help="Directory containing fold{i}/<checkpoint-subdir>/inference_result.json for each fold.")
    parser.add_argument("--k-folds", type=int, required=True, help="Number of folds.")
    parser.add_argument("--checkpoint-subdir", default="best_checkpoint",
                        help="Name of the archived checkpoint subdirectory within each fold{i}/ "
                             "(default: best_checkpoint, i.e. the diffusion UNet's naming; use "
                             "best_checkpoint_<variant> for the baseline classifier).")
    parser.add_argument("--predictions", default=None,
                        help="Per-image table of each fold, relative to fold{i}/ (e.g. predictions_n51.csv "
                             "or best_checkpoint_resnet50/predictions.csv); joined into cv_<file name>.")
    args = parser.parse_args()

    cv_root = Path(args.cv_root)
    per_metric = {}
    per_fold = []

    for i in range(args.k_folds):
        result_path = cv_root / f"fold{i}" / args.checkpoint_subdir / "inference_result.json"
        if not result_path.exists():
            raise FileNotFoundError(f"Missing result for fold {i}: {result_path}")
        with open(result_path) as f:
            fold_result = json.load(f)
        per_fold.append(fold_result)
        for metric, value in fold_result.items():
            per_metric.setdefault(metric, []).append(value)

    print(f"Loaded {args.k_folds} fold results from {cv_root}\n")

    print("Per-fold results:")
    for i, fold_result in enumerate(per_fold):
        print(f"  fold {i}: {fold_result}")

    print("\nAggregated (mean +/- std over folds):")
    summary = {}
    for metric, values in per_metric.items():
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        summary[metric] = {"mean": round(mean, 4), "std": round(std, 4)}
        print(f"  {metric:>10}: {mean:.4f} +/- {std:.4f}")

    summary_path = cv_root / "cv_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"per_fold": per_fold, "summary": summary}, f, indent=2)
    print(f"\nSaved: {summary_path}")

    if args.predictions:
        join_predictions(cv_root, args.k_folds, args.predictions)


def join_predictions(cv_root, k_folds, name):
    paths = [cv_root / f"fold{i}" / name for i in range(k_folds)]
    missing = [p for p in paths if not p.exists()]
    if len(missing) == k_folds:
        # Folds evaluated before the inference scripts wrote per-image tables.
        print(f"No fold has {name}; per-image table not joined (re-run the inference step to create it).")
        return
    if missing:
        raise FileNotFoundError(f"Missing per-image table for {len(missing)} fold(s): {[str(p) for p in missing]}")
    header, rows, n_evaluations = None, [], set()
    for i, path in enumerate(paths):
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if header is None:
                header = reader.fieldnames
            elif reader.fieldnames != header:
                raise ValueError(f"Columns of {path} differ from fold 0")
            fold_rows = list(reader)
        if any(str(r["fold"]) != str(i) for r in fold_rows):
            raise ValueError(f"{path} contains rows of another fold")
        n_evaluations.update(r["n_evaluations"] for r in fold_rows)
        rows.extend(fold_rows)

    names = [r["image_name"] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError("An image appears in more than one test fold")
    if len(n_evaluations) > 1:
        raise ValueError(f"Folds were evaluated with different N: {sorted(n_evaluations)}")

    out_path = cv_root / f"cv_{Path(name).name}"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    accuracy = sum(int(r["correct"]) for r in rows) / len(rows)
    print(f"Saved: {out_path} ({len(rows)} images from {k_folds} folds, pooled accuracy {accuracy:.4f})")


if __name__ == "__main__":
    main()

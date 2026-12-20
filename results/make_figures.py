"""
Regenerate every result figure in results/ from the archived logs and result
files next to it. No value in any figure is typed in by hand.

    python results/make_figures.py                  # all figures, written in place
    python results/make_figures.py --list           # which figure comes from which file
    python results/make_figures.py --only finetuned-holdout-loss cv-finetuned-accuracy
    python results/make_figures.py --out-dir /tmp/figs   # write elsewhere (same sub-paths), e.g. to compare

Works from any working directory; needs only matplotlib. Paths below are
relative to results/. Which experiment config produced each input file is
listed in results/RESULTS.md.
"""

import argparse
import os
import sys

RESULTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(RESULTS_DIR, "plotting"))

import figures as fig  # noqa: E402
from data import load_inference_sweep, load_json, parse_training_log  # noqa: E402

FT = "fundus-unet/finetuned-model"
SC = "fundus-unet/training-from-scratch"


def _holdout_run(log):
    return lambda: parse_training_log(os.path.join(RESULTS_DIR, log))[None]


def _cv_runs(log):
    return lambda: parse_training_log(os.path.join(RESULTS_DIR, log))


def _training_figures(key, label, log, plot_dir, loss_name, grid_title):
    """Validation-metric and loss figures of one hold-out training run."""
    run = _holdout_run(log)
    entries = [
        (f"{key}-{m}", f"{label}: validation {m} per evaluation epoch", log,
         f"{plot_dir}/{m}.png", lambda out, m=m: fig.metric_curve(run(), m, out))
        for m in fig.METRICS
    ]
    entries += [
        (f"{key}-all-metrics", f"{label}: all validation metrics", log,
         f"{plot_dir}/all_metrics.png", lambda out: fig.all_metrics(run(), out)),
        (f"{key}-metrics-grid", f"{label}: one panel per validation metric", log,
         f"{plot_dir}/metrics_grid.png", lambda out: fig.metrics_grid(run(), grid_title, out)),
        (f"{key}-loss", f"{label}: training loss per epoch", log,
         f"{plot_dir}/{loss_name}", lambda out: fig.train_loss(run(), out)),
    ]
    return entries


# (name, description, input (relative to results/), output (relative to results/), function(output_path))
FIGURES = (
    _training_figures("finetuned-holdout", "Fine-tuned, hold-out",
                      f"{FT}/hold_out_results/training_log.log", f"{FT}/hold_out_results/plots",
                      "finetune_loss.png", "Fundus UNet — Finetuning Metrics")
    + [
        ("finetuned-holdout-accuracy-vs-n",
         "Fine-tuned, hold-out: test accuracy vs. number of Monte-Carlo evaluations N",
         f"{FT}/hold_out_results/inference_result_n*.json",
         f"{FT}/hold_out_results/plots/accuracy_vs_steps.png",
         lambda out: fig.accuracy_vs_n(load_inference_sweep(os.path.join(RESULTS_DIR, FT, "hold_out_results")), out)),
        ("finetuned-holdout-uncertainty-filtering",
         "Fine-tuned, hold-out: test accuracy after removing the most uncertain images (N=501)",
         f"{FT}/hold_out_results/uncertainty_results_n501/uncertainty_predictions.json",
         f"{FT}/hold_out_results/uncertainty_results_n501/uncertainty_filtering.png",
         lambda out: fig.uncertainty_filtering(load_json(os.path.join(
             RESULTS_DIR, FT, "hold_out_results/uncertainty_results_n501/uncertainty_predictions.json")), out)),
        ("finetuned-holdout-difference-colorbar",
         "Fine-tuned, hold-out: colour legend for the 'Difference' panel of the counterfactual images",
         "— (fixed by explain.py's plotting: cmap 'jet', scaled per image)",
         f"{FT}/hold_out_results/inference_images/difference_colorbar.png",
         lambda out: fig.difference_colorbar(out)),
        ("cv-finetuned-accuracy", "Fine-tuned, 10-fold CV: validation accuracy per fold",
         f"{FT}/cv_results/10_fold_cv_training_log.log",
         f"{FT}/cv_results/plots/cv_accuracy_per_fold.png",
         lambda out: fig.cv_metric_per_fold(_cv_runs(f"{FT}/cv_results/10_fold_cv_training_log.log")(), "accuracy", out)),
        ("cv-finetuned-f1", "Fine-tuned, 10-fold CV: validation F1 per fold",
         f"{FT}/cv_results/10_fold_cv_training_log.log",
         f"{FT}/cv_results/plots/cv_f1_per_fold.png",
         lambda out: fig.cv_metric_per_fold(_cv_runs(f"{FT}/cv_results/10_fold_cv_training_log.log")(), "f1", out)),
    ]
    + _training_figures("scratch-holdout", "From scratch, hold-out",
                        f"{SC}/hold_out_results/training_log.log", f"{SC}/hold_out_results/plots",
                        "from_scratch_loss.png", "Fundus UNet — From-Scratch Training Metrics")
)


def main():
    names = [f[0] for f in FIGURES]
    assert len(names) == len(set(names)), "duplicate figure name"

    parser = argparse.ArgumentParser(description="Regenerate the result figures in results/.")
    parser.add_argument("--list", action="store_true", help="list the figures with their input and output files")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="only these figures (names from --list)")
    parser.add_argument("--out-dir", help="write to this directory (same sub-paths) instead of into results/")
    args = parser.parse_args()

    if args.list:
        for name, desc, src, out, _ in FIGURES:
            print(f"{name}\n    {desc}\n    from: results/{src}\n    to:   results/{out}")
        return

    selected = FIGURES
    if args.only:
        unknown = sorted(set(args.only) - set(names))
        if unknown:
            parser.error(f"unknown figure(s): {', '.join(unknown)} (see --list)")
        selected = [f for f in FIGURES if f[0] in args.only]

    out_root = os.path.abspath(args.out_dir) if args.out_dir else RESULTS_DIR
    for name, desc, _, out, make in selected:
        print(f"{name}: {desc}")
        make(os.path.join(out_root, out))
    print(f"\n{len(selected)} figure(s) written under {out_root}")


if __name__ == "__main__":
    main()

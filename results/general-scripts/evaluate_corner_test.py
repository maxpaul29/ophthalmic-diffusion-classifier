"""
Evaluation of the corner test, see dataset/make_corner_test.py.

Compares, image by image, the predictions on the modified test images with those on the
original ones: how many predicted classes change, and how far the score moves towards
Drusen (positive) or away from it (negative).

    python results/general-scripts/evaluate_corner_test.py \
        --model diffusion=/checkpoints/final-models/evaluation/unet-finetuned \
        --model resnet50=/checkpoints/final-models/evaluation/baseline-resnet50 \
        --output /checkpoints/final-models/evaluation/report

Reading the result: a shift for "corners" is caused by the black corners alone;
"rotated_reflect" shows the effect of the rotation without black corners. The shift is
given in units of the standard deviation of the original scores of the same model, because
the raw scales of the models are not comparable. CIs: bootstrap over patients.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import prediction_stats as ps
from evaluate_predictions import named

VARIANTS = ("corners", "rotated_black", "rotated_reflect")
CLASSES = {0: "no Drusen", 1: "Drusen"}


def compare(original, changed, kind, resamples):
    if not (np.array_equal(original.patient, changed.patient) and np.array_equal(original.fold, changed.fold)
            and np.array_equal(original.y, changed.y)):
        raise ValueError("Original and modified images do not match row by row")
    z = original.logit(kind)
    shift = (changed.logit(kind) - z) / z.std()

    def stats(i):
        out = {}
        for c in CLASSES:
            j = i[original.y[i] == c]
            before, after = original.pred[j], changed.pred[j]
            out[f"{c}_called_drusen_before"] = before.mean()
            out[f"{c}_called_drusen_after"] = after.mean()
            out[f"{c}_changed_to_drusen"] = np.mean((before == 0) & (after == 1))
            out[f"{c}_changed_to_no_drusen"] = np.mean((before == 1) & (after == 0))
            out[f"{c}_score_shift_sd"] = shift[j].mean()
        return out

    return ps.summarize(stats(np.arange(len(z))), [stats(i) for i in resamples])


def cell(entry, percent=True):
    values = [entry["value"], *entry["ci95"]]
    f = (lambda v: f"{100 * v:.1f}%") if percent else (lambda v: f"{v:+.2f}")
    return f"{f(values[0])} [{f(values[1])}, {f(values[2])}]"


def main():
    parser = argparse.ArgumentParser(description="Evaluate the corner test.")
    parser.add_argument("--model", action="append", type=named, required=True, metavar="NAME=ROOT")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    report = {}
    lines = ["# Corner test", "", "Share of images called Drusen before and after the change, share of changed "
             "decisions, and mean score shift in SD (positive = towards Drusen), 95% CI.", "",
             "| Model | Score | Variant | True class | Before | After | → Drusen | → no Drusen | Shift |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, root in args.model:
        original = ps.load_cv(root, "test")
        resamples = ps.cluster_resamples(original.patient, args.n_boot, args.seed)
        for kind in ("votes", "margin") if original.is_diffusion else ("margin",):
            for variant in VARIANTS:
                r = compare(original, ps.load_cv(root, variant), kind, resamples)
                report.setdefault(name, {}).setdefault(kind, {})[variant] = r
                for c, label in CLASSES.items():
                    lines.append(f"| {name} | {kind} | {variant} | {label} | " + " | ".join(
                        cell(r[f"{c}_{k}"]) for k in ("called_drusen_before", "called_drusen_after",
                                                      "changed_to_drusen", "changed_to_no_drusen"))
                        + f" | {cell(r[f'{c}_score_shift_sd'], percent=False)} |")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "corner_test.json").write_text(json.dumps(report, indent=2))
    (out / "corner_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved: {out}/corner_test.json, corner_test.md")


if __name__ == "__main__":
    main()

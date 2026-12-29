#!/usr/bin/env python3
"""
Check that the experiment configs in configs/ reproduce the runs behind results/.

Every training run printed its full CONFIG into its log (the line starting with
"{'config': {"). This script rebuilds the CONFIG of the corresponding step with
run.py (without running anything) and compares the two, parameter by parameter.

Only the machine-specific path parameters are not compared value-by-value:
  - checkpoint_folder      only read by inference/explain (not by training); the
                           checkpoint directory layout was reorganised (see
                           configs/README.md, "Checkpoint layout").
  - pretrained_checkpoint  compared as "set / not set" for fine-tuning runs; it
                           is ignored by train.py, so the from-scratch logs that
                           still recorded a path are accepted as well.

Usage (from the repository root, needs only PyYAML):
    python scripts/check_configs_against_logs.py
"""

import ast
import os
import sys

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)

import run  # noqa: E402

# Paths as they were inside the Docker container when the logged runs happened.
ENV = {"PROJECT_ROOT": "/workspace", "DATA_ROOT": "/data", "CHECKPOINT_ROOT": "/checkpoints/final-models"}

# log file -> (experiment config, step whose CONFIG the log printed)
LOGS = {
    "results/fundus-classifier/res-net-50/hold_out_results/training_log.log":
        ("configs/baseline-resnet50/holdout.yaml", "train"),
    "results/fundus-classifier/res-net-50/cv_results/10_fold_cv_training_log.log":
        ("configs/baseline-resnet50/cv.yaml", "train"),
    "results/fundus-classifier/res-net-50/cv_results_negaug/10_fold_cv_training_log.log":
        ("configs/baseline-resnet50/cv_negaug.yaml", "train"),
    "results/fundus-unet/finetuned-model/hold_out_results/training_log.log":
        ("configs/unet-finetuned/holdout.yaml", "finetune"),
    "results/fundus-unet/finetuned-model/cv_results/10_fold_cv_training_log.log":
        ("configs/unet-finetuned/cv.yaml", "finetune"),
    "results/fundus-unet/finetuned-model/cv_results_negaug/10_fold_cv_training_log.log":
        ("configs/unet-finetuned/cv_negaug.yaml", "finetune"),
    "results/fundus-unet/training-from-scratch/hold_out_results/training_log.log":
        ("configs/unet-scratch/holdout.yaml", "train"),
    "results/fundus-unet/training-from-scratch/cv_results/10_fold_cv_training_log.log":
        ("configs/unet-scratch/cv.yaml", "train"),
}

SKIP = {"checkpoint_folder", "pretrained_checkpoint"}


def logged_configs(path):
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("{'config': {"):
                yield ast.literal_eval(line.strip())["config"]


def fold_of(split_prefix):
    return int(split_prefix.rsplit("fold", 1)[1]) if "-fold" in split_prefix else None


def main():
    failures = 0
    checked = 0
    for log, (config_path, step) in LOGS.items():
        logged = list(logged_configs(os.path.join(REPO_DIR, log)))
        if not logged:
            print(f"FAIL {log}: no logged CONFIG found")
            failures += 1
            continue
        for old in logged:
            fold = fold_of(old["split_prefix"])
            plan = run.build_plan(os.path.join(REPO_DIR, config_path), env=ENV, steps=[step],
                                  folds=None if fold is None else [fold])
            new = next(a["config"] for a in plan if a["kind"] == "launch")
            problems = []
            if set(old) != set(new):
                problems.append(f"parameter set differs: only in log {sorted(set(old) - set(new))}, "
                                f"only in config {sorted(set(new) - set(old))}")
            for key in sorted(set(old) & set(new)):
                if key in SKIP:
                    continue
                if old[key] != new[key] or type(old[key]) is not type(new[key]):
                    problems.append(f"{key}: log={old[key]!r} config={new[key]!r}")
            if step == "finetune" and not (old.get("pretrained_checkpoint") and new.get("pretrained_checkpoint")):
                problems.append("pretrained_checkpoint must be set for fine-tuning")
            checked += 1
            where = f"{log} [{old['split_prefix']}]"
            if problems:
                failures += 1
                print(f"FAIL {where} vs {config_path}:{step}")
                for p in problems:
                    print(f"     {p}")
            else:
                print(f"ok   {where} == {config_path}:{step}")
    print(f"\n{checked} logged run configurations checked, {failures} mismatch(es).")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

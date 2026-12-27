"""
Per-image prediction table (predictions.csv) for the inference scripts.

The classifiers record one entry per evaluated test image (label, predicted
class, positive-class score and, for the diffusion classifier, the votes per
class) in dataloader order. The test dataloader does not shuffle, so entry i
belongs to row i of dataset/splits/{split_prefix}-test.csv; this module adds
the image name, patient id and fold from there and writes one CSV row per image.
Every label is checked against the split CSV, so a mismatch in order or count
stops with an error instead of writing a misaligned table.

Columns:
    image_name     path relative to the data root, as in the split CSV
    patient_id     patient key used to build the folds (patient_key() in
                   dataset/splits/create_splits_scripts/create_drusen_cv_splits.py)
    fold           fold index for drusen-fold{i} splits, empty for the hold-out split
    label          true class (1 = Drusen)
    pred           predicted class
    correct        1 if pred == label else 0
    score          positive-class probability p(c=1|x) (diffusion: softmax over
                   the negative mean reconstruction errors; ResNet50: softmax over the logits)
    votes_0/1      votes per class of the majority vote (diffusion only)
    n_evaluations  N, the number of evaluations per class (diffusion only)
    uncertainty    Bernoulli variance p(1-p) of the winning vote share (diffusion only)
    error_0/1      mean reconstruction error per class over the N evaluations (diffusion
                   only); score = softmax of the negative errors, but unlike the score
                   they do not saturate at 0 or 1
    logit_0/1      logits per class (ResNet50 only); score = their softmax

With the CONFIG key save_draws, the diffusion classifier also writes
predictions_draws.npz (no names or patient keys): errors (images, classes, N),
timesteps (images, N) and labels, rows in the order of predictions.csv.

The table contains clinic file names and patient keys; it is written next to the
checkpoints and is not part of the repository (see .gitignore).
"""

import csv
import importlib.util
import os
import re
from pathlib import Path

import numpy as np

COLUMNS = ["image_name", "patient_id", "fold", "label", "pred", "correct", "score",
           "votes_0", "votes_1", "n_evaluations", "uncertainty",
           "error_0", "error_1", "logit_0", "logit_1"]

_SPLIT_HELPERS = None


def _split_helpers(project_root):
    """Load original_id() and patient_key() from the script that built the folds."""
    global _SPLIT_HELPERS
    if _SPLIT_HELPERS is None:
        path = os.path.join(project_root, "dataset", "splits", "create_splits_scripts",
                            "create_drusen_cv_splits.py")
        spec = importlib.util.spec_from_file_location("_create_drusen_cv_splits", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _SPLIT_HELPERS = (module.original_id, module.patient_key)
    return _SPLIT_HELPERS


def patient_id(image_name, project_root):
    original_id, patient_key = _split_helpers(project_root)
    return patient_key(original_id(Path(image_name)))


def fold_of(split_prefix):
    match = re.search(r"-fold(\d+)$", split_prefix or "")
    return int(match.group(1)) if match else ""


def read_split(project_root, split_prefix, split="test", csv_path=None):
    path = csv_path or os.path.join(project_root, "dataset", "splits", f"{split_prefix}-{split}.csv")
    with open(path, newline="") as f:
        return path, list(csv.DictReader(f))


def build_rows(records, project_root, split_prefix, split="test", csv_path=None):
    split_path, split_rows = read_split(project_root, split_prefix, split, csv_path)
    if len(records) != len(split_rows):
        raise ValueError(
            f"{len(records)} predictions for {len(split_rows)} images in {split_path}; "
            "evaluation_batches may have cut the test set short, or more than one process was used.")
    fold = fold_of(split_prefix)
    rows = []
    for i, (record, split_row) in enumerate(zip(records, split_rows)):
        if int(split_row["target"]) != record["label"]:
            raise ValueError(
                f"Label mismatch at row {i} of {split_path} ({split_row['image_name']}): "
                f"split CSV says {split_row['target']}, the dataloader gave {record['label']}.")
        votes = record.get("votes")
        if votes is not None:
            n = sum(votes)
            share = max(votes) / n
            vote_columns = {"votes_0": votes[0], "votes_1": votes[1], "n_evaluations": n,
                            "uncertainty": share * (1 - share)}
        else:
            vote_columns = {"votes_0": "", "votes_1": "", "n_evaluations": "", "uncertainty": ""}
        errors = record.get("mean_errors") or ["", ""]
        logits = record.get("logits") or ["", ""]
        rows.append({
            "image_name": split_row["image_name"],
            "patient_id": patient_id(split_row["image_name"], project_root),
            "fold": fold,
            "label": record["label"],
            "pred": record["pred"],
            "correct": int(record["label"] == record["pred"]),
            "score": record["score"],
            **vote_columns,
            "error_0": errors[0], "error_1": errors[1],
            "logit_0": logits[0], "logit_1": logits[1],
        })
    return rows


def write_predictions_csv(records, project_root, split_prefix, output_path, split="test", csv_path=None):
    """Write one row per evaluated image to output_path; returns the number of rows."""
    rows = build_rows(records, project_root, split_prefix, split, csv_path)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {output_path} ({len(rows)} images)")
    return len(rows)


def write_draws(records, output_path):
    """Write the error and timestep of every single evaluation (CONFIG key save_draws)."""
    np.savez_compressed(
        output_path,
        errors=np.stack([r["errors"] for r in records]).astype(np.float32),
        timesteps=np.stack([r["timesteps"] for r in records]).astype(np.float32),
        labels=np.array([r["label"] for r in records]),
    )
    print(f"Saved: {output_path}")

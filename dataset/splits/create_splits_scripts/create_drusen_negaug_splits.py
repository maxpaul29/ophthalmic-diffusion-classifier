"""
Build the cross-validation splits drusen-negaug-fold{i} from drusen-fold{i}: same folds,
but the non-Drusen training images are augmented in the same proportion as the Drusen ones.

In drusen-fold{i}-train.csv, 9 of 10 Drusen images are augmented variants (rotation with
black corners, scaling, colour, elastic deformation) while every non-Drusen image is an
untouched original. A model can therefore use traces of the augmentation as a sign of
Drusen. Here, 90% of the non-Drusen training images are replaced by one augmented version
of themselves. They are replaced, not multiplied, because there are already about 750
different ones per fold, so the class balance stays as it was.

Differences to drusen-fold{i}:
- train: 90% of the non-Drusen names point to their augmented version, written by
  dataset/augment_non_drusen.py. The choice is made once for the whole image pool, so an
  image is used in the same version in every fold.
- train: a non-Drusen image is left out of a fold if its patient is in the validation or
  test set of that fold. This can happen because the two classes were divided into folds
  separately; it affects one image, in folds 5 and 6. Afterwards every fold is checked:
  the script stops if a patient of either class is in more than one split.
- valid and test: byte-identical copies, so models trained on either version of the
  splits can be compared image by image.

Needs only the existing split CSVs, no images:
    python dataset/splits/create_splits_scripts/create_drusen_negaug_splits.py
"""

import argparse
import csv
import random
import shutil
from itertools import combinations
from pathlib import Path

from create_drusen_cv_splits import original_id, patient_key

SPLITS_DIR = Path(__file__).resolve().parents[1]
SOURCE, TARGET = "drusen-fold", "drusen-negaug-fold"
AUGMENTED_DIR = "keineDrusen/augmented"


def read(path):
    with open(path, newline="") as f:
        return [(row["image_name"], int(row["target"])) for row in csv.DictReader(f)]


def patient(image_name):
    return patient_key(original_id(Path(image_name)))


def augmented_name(image_name):
    """Name of the augmented version; the _aug suffix keeps the patient key unchanged."""
    return f"{AUGMENTED_DIR}/{Path(image_name).stem}_aug01.png"


def non_drusen_pool(k_folds):
    """All non-Drusen training images of the source folds, sorted by name."""
    return sorted({name for i in range(k_folds)
                   for name, target in read(SPLITS_DIR / f"{SOURCE}{i}-train.csv") if target == 0})


def check_patients(fold, rows_by_split):
    """Stop if a patient of either class is in more than one split of a fold."""
    patients = {split: {patient(name) for name, _ in rows} for split, rows in rows_by_split.items()}
    for a, b in combinations(patients, 2):
        shared = patients[a] & patients[b]
        if shared:
            raise SystemExit(f"Fold {fold}: {len(shared)} patient(s) in both {a} and {b}: {sorted(shared)}")


def main():
    parser = argparse.ArgumentParser(description="Create CV splits with augmented non-Drusen training images.")
    parser.add_argument("--k-folds", type=int, default=10)
    parser.add_argument("--augmented-share", type=float, default=0.9,
                        help="Share of non-Drusen images replaced (default 0.9, as in the Drusen class).")
    parser.add_argument("--output-dir", default=str(SPLITS_DIR))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source = {(i, s): SPLITS_DIR / f"{SOURCE}{i}-{s}.csv" for i in range(args.k_folds)
              for s in ("train", "valid", "test")}
    pool = non_drusen_pool(args.k_folds)
    replaced = set(random.Random(args.seed).sample(pool, round(args.augmented_share * len(pool))))
    print(f"Non-Drusen pool: {len(pool)} images, {len(replaced)} replaced by their augmented version")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.k_folds):
        held_out = {patient(name) for split in ("valid", "test") for name, _ in read(source[i, split])}
        train = read(source[i, "train"])
        rows = [(augmented_name(name) if name in replaced else name, target)
                for name, target in train if target == 1 or patient(name) not in held_out]
        check_patients(i, {"train": rows, "valid": read(source[i, "valid"]), "test": read(source[i, "test"])})
        with open(out / f"{TARGET}{i}-train.csv", "w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["image_name", "target"])
            writer.writerows(rows)
        for split in ("valid", "test"):
            shutil.copyfile(source[i, split], out / f"{TARGET}{i}-{split}.csv")
        negatives = [name for name, target in rows if target == 0]
        augmented = sum(name.startswith(AUGMENTED_DIR) for name in negatives)
        print(f"{TARGET}{i}-train: drusen={len(rows) - len(negatives)}, non_drusen={len(negatives)} "
              f"({augmented / len(negatives):.1%} augmented), left out={len(train) - len(rows)}")


if __name__ == "__main__":
    main()

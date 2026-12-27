"""
Create the augmented non-Drusen images used by the splits drusen-negaug-fold{i}.

Every image name in drusen-negaug-fold{i}-train.csv that points to keineDrusen/augmented/
is made from its original with augment() of augment_drusen.py, i.e. with the same
transformations and default settings as the augmented Drusen images. The random numbers
depend only on the seed and the image's position in the sorted image pool, so a repeated
run gives the same images.

    python dataset/augment_non_drusen.py --data-path /data

The images contain clinic file names and stay in the data folder.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DATASET_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(DATASET_DIR), str(DATASET_DIR / "splits" / "create_splits_scripts")]

from augment_drusen import augment  # noqa: E402
from create_drusen_negaug_splits import (  # noqa: E402
    AUGMENTED_DIR, SPLITS_DIR, TARGET, augmented_name, non_drusen_pool, read)


def main():
    parser = argparse.ArgumentParser(description="Augment the non-Drusen training images.")
    parser.add_argument("--data-path", required=True, help="Image root the split CSVs are relative to.")
    parser.add_argument("--k-folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = Path(args.data_path)
    needed = {name for i in range(args.k_folds)
              for name, _ in read(SPLITS_DIR / f"{TARGET}{i}-train.csv") if name.startswith(AUGMENTED_DIR)}
    jobs = [(k, name) for k, name in enumerate(non_drusen_pool(args.k_folds)) if augmented_name(name) in needed]
    if len(jobs) != len(needed):
        raise SystemExit("The drusen-negaug splits do not match the drusen-fold splits; re-create them.")
    missing = [name for _, name in jobs if not (data / name).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(jobs)} original images not found under {data}, e.g. {missing[0]}")

    (data / AUGMENTED_DIR).mkdir(parents=True, exist_ok=True)
    for k, name in jobs:
        image = np.array(Image.open(data / name).convert("RGB"))
        rng = np.random.default_rng([args.seed, k])
        Image.fromarray(augment(image, rng, use_noise=False, use_erasing=False)).save(data / augmented_name(name))
    print(f"Done. Wrote {len(jobs)} augmented images to {data / AUGMENTED_DIR}")


if __name__ == "__main__":
    main()

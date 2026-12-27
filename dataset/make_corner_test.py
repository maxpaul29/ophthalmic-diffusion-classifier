"""
Images for the corner test: does a model take the black corners
of rotated images as a sign of Drusen?

In training, only Drusen images were rotated (augment_drusen.py), so black corners occur
only in that class. This script writes three variants of every test image of the 10 folds:

    corners          unrotated image, only the black corners of a rotation are added
    rotated_black    rotated, black corners (as in the training augmentation)
    rotated_reflect  same rotation, corners filled by reflection (no black corners)

All three use the same angle per image: 20-70 degrees plus a random multiple of 90, so
that the corners are always clearly visible. No scaling, colour or elastic change.

For every fold and variant it also writes an image list {output-dir}/{variant}-fold{i}.csv
in the row order of drusen-fold{i}-test.csv, for the CONFIG key eval_csv. Because order
and seed are the same, a diffusion model sees the same noise for every variant.

Images and lists contain clinic file names: keep them in the data folder.

Usage:
    python dataset/make_corner_test.py --data-path /data --output-dir /data/corner_test
"""

import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

VARIANTS = ("corners", "rotated_black", "rotated_reflect")


def make_variants(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)

    def warp(x, border):
        return cv2.warpAffine(x, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border, borderValue=0)

    inside = warp(np.ones((h, w), dtype=np.float32), cv2.BORDER_CONSTANT)
    return {
        "corners": np.round(img * inside[..., None]).astype(np.uint8),
        "rotated_black": warp(img, cv2.BORDER_CONSTANT),
        "rotated_reflect": warp(img, cv2.BORDER_REFLECT_101),
    }


def main():
    parser = argparse.ArgumentParser(description="Create the images and lists of the corner test.")
    parser.add_argument("--data-path", required=True, help="Image root the split CSVs are relative to.")
    parser.add_argument("--output-dir", required=True, help="Must be inside --data-path.")
    parser.add_argument("--k-folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data, out = Path(args.data_path).resolve(), Path(args.output_dir).resolve()
    relative = out.relative_to(data)          # fails if the output is outside the data folder
    splits = Path(__file__).resolve().parent / "splits"
    rng = np.random.default_rng(args.seed)

    written = 0
    for fold in range(args.k_folds):
        with open(splits / f"drusen-fold{fold}-test.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        lists = {v: [] for v in VARIANTS}
        for row in rows:
            image = np.array(Image.open(data / row["image_name"]).convert("RGB"))
            angle = rng.uniform(20, 70) + 90 * rng.integers(4)
            for variant, pixels in make_variants(image, angle).items():
                # Same file name (the patient key is derived from it), one folder per variant.
                name = relative / variant / Path(row["image_name"]).with_suffix(".png")
                os.makedirs((data / name).parent, exist_ok=True)
                Image.fromarray(pixels).save(data / name)
                lists[variant].append({"image_name": name.as_posix(), "target": row["target"]})
                written += 1
        for variant, entries in lists.items():
            with open(out / f"{variant}-fold{fold}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["image_name", "target"])
                writer.writeheader()
                writer.writerows(entries)
    print(f"Done. Wrote {written} images and {len(VARIANTS) * args.k_folds} lists to {out}")


if __name__ == "__main__":
    main()

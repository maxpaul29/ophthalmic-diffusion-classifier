
# Overview of CSV splits in this folder

- **chexpert-train.csv / chexpert-valid.csv / chexpert-test.csv**: Train/validation/test (80/10/10) splits for experiments using the CheXpert dataset. Original datasplits from Favero et al.
- **isic-train.csv / isic-valid.csv / isic-test.csv**: Train/validation/test (80/10/10) splits for the ISIC skin-lesion dataset. Original datasplits from Favero et al.
- **drusen-no-aug-train.csv / drusen-no-aug-valid.csv / drusen-no-aug-test.csv**: Train/validation/test (80/10/10) splits for the private Drusen dataset, without data augmentation and balanced classes (filled up to the number of drusen with random images from the non-drusen set). The private dataset contained 111 images showing optic disc drusen.
- **drusen-train.csv / drusen-valid.csv / drusen-test.csv**: Train/validation/test (80/10/10) splits for the private Drusen dataset, used for Phase-2 Finetuning and Training from Scratch experiment on clinical environment. The Train Set was expaned by 10 augmented variants of drusen and kept balanced between non-drusen and drusen class, leading to (0.8 * 111 * 10) drusen images in train, 111 * 0.1 drusen in test & valid split and filled up to same number of non-drusen images.
- **drusen-fold0-... - drusen-fold9-...**: 10-fold cross-validation splits for the private augmented Drusen dataset, for cross validating the Phase-2 Finetuning and Training from Scratch. Each fold produces `-train.csv`, `-valid.csv` and `-test.csv` (used for CV evaluation and reporting mean±std) with balanced classes and augmented variants only in train splits. The non-drusen pool used across all 10 folds is restricted to exactly the non-drusen images already present in drusen-train/valid/test.csv above, so the CV run and the hold-out split draw from the identical image pool (only the train/valid/test partitioning differs).
- **drusen-negaug-fold0-... - drusen-negaug-fold9-...**: the same 10 folds, but 90% of the non-drusen training images are replaced by one augmented version of themselves, the same proportion as in the drusen class. Valid and test are identical copies of `drusen-fold{i}`. In folds 5 and 6 one non-drusen training image is left out, because the drusen image of the same patient is in valid (fold 5) or test (fold 6); in `drusen-fold5` and `drusen-fold6` this overlap is present.

Scripts that produce these CSVs
- **create_splits_scripts/create_drusen_aug_split.py**
	- Builds balanced Drusen train/valid/test CSVs when augmented Drusen variants are available.
	- Splits by original-eye group to prevent augmentation leakage (all augmented variants of an eye stay together), and further by patient (see `patient_key()`), so a patient's images never end up split across train/valid/test.
	- Validation and test keep only untouched originals (`_aug00`); augmented variants are used for training only.
	- Enforces 50:50 class balance by sub-sampling non-drusen images (configurable).

- **create_splits_scripts/create_drusen_cv_splits.py**
	- Produces k-fold cross-validation splits for Drusen (grouped by original eye, and by patient — see `patient_key()`).
	- Each fold: `test` = fold i originals, `valid` = fold (i+1) originals, `train` = remaining folds (augmented variants allowed in train).
	- Balances non-drusen vs. drusen per split and writes `drusen-fold{i}-{train,valid,test}.csv` files, drawing the non-drusen pool for each fold fresh and independently from `--non-drusen-dir`.
	- Provides the Drusen-side grouping/partitioning logic (`patient_key()`, `original_id()`, `make_folds()`, ...) that `create_drusen_cv_from_holdout.py` below reuses; not used directly to produce the `drusen-fold{i}-*.csv` files currently shipped in this folder.
‚
- **create_splits_scripts/create_drusen_cv_from_holdout.py**
	- Produces the `drusen-fold0-...` – `drusen-fold9-...` CSVs actually shipped in this folder, so the 10-fold CV and the fixed `drusen-train/valid/test` hold-out split are directly comparable (same data pool, only the partitioning differs).
	- Imports and reuses `create_drusen_cv_splits.py`'s grouping/partitioning functions (`patient_key()`, `original_id()`, `is_original_variant()`, `make_folds()`) rather than reimplementing them.
	- Drusen (target=1): read fresh from `--drusen-dir` as in `create_drusen_cv_splits.py`, since this always yields the same 111 originals regardless of experiment.
	- Non-Drusen (target=0): instead of sampling `--non-drusen-dir` independently per fold, the candidate pool is restricted to exactly the union of non-drusen `image_name`s already used in `drusen-train.csv` / `drusen-valid.csv` / `drusen-test.csv` (passed in via `--holdout-train/valid/test`), then grouped by patient and partitioned into folds the same way.
	- Use this (instead of `create_drusen_cv_splits.py` directly) whenever the CV run needs to be compared one-to-one against the hold-out split.

- **create_splits_scripts/create_drusen_negaug_splits.py**
	- Produces `drusen-negaug-fold{i}-*.csv` from the shipped `drusen-fold{i}-*.csv` (needs no images). The augmented images themselves are created by `dataset/augment_non_drusen.py`.

- **create_splits_scripts/create_drusen_split.py**
	- Creates train/valid/test CSVs for Drusen WITHOUT augmentation.
	- Splits by patient (see `patient_key()` in `create_drusen_cv_splits.py`) and (optionally) enforces 50:50 balancing by sub-sampling.

Which experiments use which splits (parameter `split_prefix` in the experiment configs, see [configs/README.md](../../configs/README.md))
- `drusen` (hold-out split): `configs/{unet-finetuned,unet-scratch,baseline-resnet50}/holdout*.yaml`.
- `drusen-fold{i}` (10-fold CV): `configs/{unet-finetuned,unet-scratch,baseline-resnet50}/cv.yaml` and `cv_eval_n501.yaml`, one run per fold i = 0..9.
- `drusen-negaug-fold{i}`: `configs/{unet-finetuned,baseline-resnet50}/cv_negaug.yaml`.
- `drusen-no-aug`, `chexpert`, `isic`: not used by any experiment config on this branch.
- `pretrain-mogon` (Phase-1 pretraining on public images, 409,317 / 8,527 / 8,527 images = 96/2/2, single class): on the `drusen-mogon` branch only, together with its generating script `create_splits_scripts/create_pretrain_mogon_split.py`.

Notes
- Filenames follow the pattern `<dataset>[-foldX]-{train,valid,test}.csv`.
- CSV format: two columns `image_name,target` where `image_name` is relative to the `--data-path` used by the script and `target` is `1` for positive (drusen) and `0` for non-drusen.
- When using augmented Drusen data, prefer the `_aug`-aware scripts to avoid leakage and ensure honest evaluation.



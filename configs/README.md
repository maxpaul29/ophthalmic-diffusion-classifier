# Experiment configurations

Every Drusen experiment of this project is defined by **exactly one YAML file** in this
folder and started with **one command**:

```bash
python run.py configs/<experiment>.yaml            # run it
python run.py configs/<experiment>.yaml --dry-run  # show every step's CONFIG, change nothing
```

Inside Docker (the environment the reported results were produced in, see [DOCKER.md](../DOCKER.md)):

```bash
EXPERIMENT=configs/<experiment>.yaml docker compose up -d                   # detached, with e-mail notifications
docker compose run --rm odc python run.py configs/<experiment>.yaml          # attached
```

The configs reproduce the original runs exactly: for every training run the configuration
printed in its log under `results/` is identical to what the matching config produces
(checked by `python scripts/check_configs_against_logs.py`, see [Verification](#verification)).

---

## 1. Experiments

Step names are what `--steps` selects. "Requires" means the experiment evaluates checkpoints
produced by another experiment and trains nothing itself.

### Main comparison (10-fold cross-validation, reported as mean ± std)

| Config | Steps (per fold) | What it does | Archived results |
|---|---|---|---|
| [`unet-finetuned/cv.yaml`](unet-finetuned/cv.yaml) | `finetune`, `inference_n51`, then `aggregate` | Diffusion classifier, fine-tuned from the MOGON Phase-1 checkpoint (500 epochs, lr 1e-5); test with N=51 | `results/fundus-unet/finetuned-model/cv_results/` (`10_fold_cv_summary_n51.json`, training log) |
| [`unet-finetuned/cv_eval_n501.yaml`](unet-finetuned/cv_eval_n501.yaml) | `inference_n501`, then `aggregate` | Re-evaluates the fold checkpoints with N=501. Requires `unet-finetuned/cv.yaml` | `…/finetuned-model/cv_results/10_fold_cv_summary_n501.json` |
| [`unet-scratch/cv.yaml`](unet-scratch/cv.yaml) | `train`, `inference_n51`, then `aggregate` | Diffusion classifier trained from scratch (500 epochs, lr 1e-4); test with N=51 | `results/fundus-unet/training-from-scratch/cv_results/` (training log) |
| [`unet-scratch/cv_eval_n501.yaml`](unet-scratch/cv_eval_n501.yaml) | `inference_n501`, then `aggregate` | Re-evaluates the fold checkpoints with N=501. Requires `unet-scratch/cv.yaml` | `…/training-from-scratch/cv_results/10_fold_cv_summary_n501.json` |
| [`baseline-resnet50/cv.yaml`](baseline-resnet50/cv.yaml) | `train`, `inference`, then `aggregate` | ResNet50 from ImageNet weights (100 epochs) | `results/fundus-classifier/res-net-50/cv_results/` |

All three use the same folds (`dataset/splits/drusen-fold{0..9}-*.csv`, see
[SPLITS.md](../dataset/splits/SPLITS.md)), which draw from the same image pool as the hold-out split.

**Augmentation of both classes.** In the folds above only the Drusen images are augmented.
[`unet-finetuned/cv_negaug.yaml`](unet-finetuned/cv_negaug.yaml) and
[`baseline-resnet50/cv_negaug.yaml`](baseline-resnet50/cv_negaug.yaml) repeat the two trainings with
the non-Drusen training images augmented in the same proportion (splits
`drusen-negaug-fold{i}`, same validation and test images; everything else unchanged). Create
the images once with `python dataset/augment_non_drusen.py --data-path /data`. Checkpoints go
to `…/cv/10-folds-negaug/`. Results:
[results/RESULTS.md](../results/RESULTS.md#augmentation-of-both-classes-corner-test-and-pooled-evaluation).

### Fixed hold-out split (`dataset/splits/drusen-{train,valid,test}.csv`)

| Config | Steps | What it does | Archived results |
|---|---|---|---|
| [`unet-finetuned/holdout.yaml`](unet-finetuned/holdout.yaml) | `finetune`, `inference_n51` | Fine-tuning from the MOGON checkpoint (500 epochs, lr 1e-5) | `results/fundus-unet/finetuned-model/hold_out_results/` (training log, `inference_result_n51.json`, plots, training images) |
| [`unet-finetuned/holdout_sampling_sweep.yaml`](unet-finetuned/holdout_sampling_sweep.yaml) | `inference_n1` … `inference_n501` | Accuracy vs. number of evaluations N ∈ {1, 3, 5, 11, 25, 51, 101, 251, 501}. Requires `unet-finetuned/holdout.yaml` | `…/hold_out_results/inference_result_n*.json`, `plots/accuracy_vs_steps.png` |
| [`unet-finetuned/holdout_uncertainty.yaml`](unet-finetuned/holdout_uncertainty.yaml) | `inference_n501_uncertainty` | Per-image uncertainty p(1−p) of the majority vote, N=501. Requires `unet-finetuned/holdout.yaml` | `…/hold_out_results/uncertainty_results_n501/` |
| [`unet-finetuned/holdout_explain.yaml`](unet-finetuned/holdout_explain.yaml) | `explain_s{50,256}_cfg{W}_t{T}` (7 combinations) | Counterfactual image pairs (Drusen ↔ no Drusen). Requires `unet-finetuned/holdout.yaml` | `…/hold_out_results/inference_images/` |
| [`unet-scratch/holdout.yaml`](unet-scratch/holdout.yaml) | `train`, `inference_n51`, `inference_n501` | Training from scratch (**700** epochs, lr 1e-4) | `results/fundus-unet/training-from-scratch/hold_out_results/` |
| [`baseline-resnet50/holdout.yaml`](baseline-resnet50/holdout.yaml) | `train`, `inference` | ResNet50 from ImageNet weights (100 epochs) | `results/fundus-classifier/res-net-50/hold_out_results/` |

### Pooled evaluation of the cross-validations (paper)

| Config | Steps (per fold) | What it does |
|---|---|---|
| [`evaluation/unet-finetuned.yaml`](evaluation/unet-finetuned.yaml) | `test`, `valid`, `corners`, `rotated_black`, `rotated_reflect` | Evaluates the fold checkpoints of `unet-finetuned/cv.yaml` with N=501 and keeps every single evaluation |
| [`evaluation/unet-scratch.yaml`](evaluation/unet-scratch.yaml) | `test`, `valid` | Same for `unet-scratch/cv.yaml` |
| [`evaluation/baseline-resnet50.yaml`](evaluation/baseline-resnet50.yaml) | `test`, `valid`, `corners`, `rotated_black`, `rotated_reflect` | Same for `baseline-resnet50/cv.yaml` |
| `evaluation/unet-finetuned-negaug.yaml`, `evaluation/baseline-resnet50-negaug.yaml` | as above | Same for the two `cv_negaug.yaml` |

They train nothing and write only to `${CHECKPOINT_ROOT}/evaluation/<model>/fold{i}/<step>/`. The
last three steps are the corner test and need the images made by `dataset/make_corner_test.py`.
The tables are analysed with `evaluate_predictions.py` and `evaluate_corner_test.py` in
`results/general-scripts/` (usage and definitions in the scripts).

Inference steps accept four optional parameters, which no training config sets: `eval_split`
(`valid` instead of the test split), `eval_csv` (an own image list `image_name,target`),
`result_dir` (where the results go; default: next to the checkpoint) and `save_draws`
(diffusion only: write `predictions_draws.npz` with the error and timestep of every evaluation).

### Phase-1 pretraining — on the `drusen-mogon` branch

The pretraining that produced the `pretrain-mogon` checkpoint, the starting point of all
`unet-finetuned` experiments, ran on the MOGON HPC cluster (SLURM, Python 3.12 venv, no Docker)
and is kept, with its code, splits and results, on the branch
[`drusen-mogon`](https://github.com/maxpaul29/ophthalmic-diffusion-classifier/tree/drusen-mogon)
(state used: tag [`drusen-mogon-thesis-submission`](https://github.com/maxpaul29/ophthalmic-diffusion-classifier/tree/drusen-mogon-thesis-submission), commit `b0d362f`). It has no config on this branch. To reproduce it, check out
that branch and submit `scripts/odc_fundus_job.sbatch`, which runs `scripts/run.sh` with the
parameters in `scripts/unet/fundus-unet.sh`.

Key facts of the run used in the thesis (SLURM job 456118, log
`scripts/logs/odc_456118.out` on that branch):

- Data: ~426k public fundus images, single class (all `target=0`), split randomly
  96/2/2 into 409,317 train / 8,527 valid / 8,527 test images
  (`dataset/splits/pretrain-mogon-*.csv` there). The test split is not used.
- Training: 30 epochs, batch size 128, no gradient accumulation, lr 1e-4, one A100 GPU
  (~47 min per epoch); all other parameters as in [base/unet.yaml](base/unet.yaml) except
  `split_prefix: pretrain-mogon`, `save_image_epochs: 2` and `evaluation_batches: 8`
  (`uncertainty_estimation` did not exist yet in that code).
- Checkpoint selection: no classification metrics (split prefix contains "pretrain"); every
  2 epochs and in the last epoch the validation loss is computed on the first 9 validation
  batches (1,152 of the 8,527 images, same images each time). Best: epoch 29, validation loss
  0.000289 — this checkpoint is `${CHECKPOINT_ROOT}/pretrain-mogon/best_checkpoint` (checked: its
  `experiment_state.pth` records `epoch: 30`, i.e. after epoch index 29, and `best_metric: 0.000289`).
- A later continuation of this run to 50 epochs (job 519942) was an additional experiment;
  its checkpoint is not used by any experiment on this branch.

### Typical order to reproduce everything

```bash
python run.py configs/baseline-resnet50/cv.yaml
python run.py configs/unet-finetuned/cv.yaml
python run.py configs/unet-finetuned/cv_eval_n501.yaml
python run.py configs/unet-scratch/cv.yaml
python run.py configs/unet-scratch/cv_eval_n501.yaml

python run.py configs/baseline-resnet50/holdout.yaml
python run.py configs/unet-finetuned/holdout.yaml
python run.py configs/unet-finetuned/holdout_sampling_sweep.yaml
python run.py configs/unet-finetuned/holdout_uncertainty.yaml
python run.py configs/unet-finetuned/holdout_explain.yaml
python run.py configs/unet-scratch/holdout.yaml
```

To only re-evaluate published checkpoints (no training), unpack them as described in
[Section 4](#4-checkpoint-layout) and run the inference/explain steps, e.g.
`python run.py configs/unet-finetuned/holdout.yaml --steps inference_n51`.

### Per-image predictions (`predictions.csv`)

Every inference step (diffusion classifier and ResNet50) writes, next to
`inference_result.json`, a table with one row per test image
(`utils/predictions.py`):

| Column | Content |
|---|---|
| `image_name` | image path as in the split CSV |
| `patient_id` | patient key used to build the folds (`patient_key()` in `create_drusen_cv_splits.py`) |
| `fold` | fold index for `drusen-fold{i}`, empty for the hold-out split |
| `label`, `pred`, `correct` | true class (1 = Drusen), predicted class, 1 if both agree |
| `score` | positive-class probability (diffusion: softmax over the negative mean reconstruction errors; ResNet50: softmax over the logits); the AUC is computed from it |
| `votes_0`, `votes_1`, `n_evaluations` | votes per class of the majority vote and N (diffusion only) |
| `uncertainty` | Bernoulli variance p(1−p) of the winning vote share (diffusion only), the same value as in `uncertainty_predictions.json` |
| `error_0`, `error_1` | mean reconstruction error per class (diffusion only); `score` is the softmax of their negatives, but the errors do not saturate at 0 or 1 |
| `logit_0`, `logit_1` | logits per class (ResNet50 only) |

The rows follow the order of the split CSV (the test loader does not shuffle); every label
is checked against the CSV, so a misaligned table cannot be written. The configs copy the
table to `predictions_n{N}.csv` next to `inference_result_n{N}.json`, and the `aggregate`
step joins the folds into one table per cross-validation in `cv_root`
(`cv_predictions_n51.csv`, `cv_predictions_n501.csv`; ResNet50: `cv_predictions.csv`), with
every test image of the 10 folds exactly once. The tables contain clinic file names and
patient keys; they stay with the checkpoints and are excluded from the repository by
`.gitignore`.

Writing the table does not change any prediction or metric: the votes and scores are values
the classifier computed anyway, and no extra random numbers are drawn (tested against the
previous code with the same seed).

**Creating the tables for the archived runs.** The reported runs were evaluated before this
table existed. Re-running only their inference steps with the existing checkpoints creates
the tables (no training; a few minutes per fold for N=501):

```bash
python run.py configs/unet-finetuned/cv.yaml --steps inference_n51,aggregate
python run.py configs/unet-finetuned/cv_eval_n501.yaml
python run.py configs/unet-scratch/cv.yaml --steps inference_n51,aggregate
python run.py configs/unet-scratch/cv_eval_n501.yaml
python run.py configs/baseline-resnet50/cv.yaml --steps inference,aggregate

python run.py configs/unet-finetuned/holdout.yaml --steps inference_n51
python run.py configs/unet-finetuned/holdout_sampling_sweep.yaml
python run.py configs/unet-finetuned/holdout_uncertainty.yaml
python run.py configs/unet-scratch/holdout.yaml --steps inference_n51,inference_n501
python run.py configs/baseline-resnet50/holdout.yaml --steps inference
```

These runs also overwrite the per-fold `inference_result.json` and the CV summaries in the
checkpoint folders. Their metrics must equal the archived ones in `results/`
(`10_fold_cv_summary_*.json`, `inference_result_n*.json`); this is at the same time the
check that evaluating a checkpoint is reproducible (see the README, *Reproducibility*).
They were run on the clinical PC in December 2026: all 16 compared results (the three
cross-validations, all hold-out runs including the sampling sweep, and the per-image
uncertainties) were identical to the archive, so the per-image tables belong exactly to
the reported numbers. The cross-validation from scratch with N=51 had no archived summary;
its table and summary are new.

---

## 2. File format

```yaml
extends: ../base/unet.yaml        # inherit shared parameters (base/unet.yaml or base/baseline.yaml)

description: >                    # what the experiment does (documentation only)
results: results/...              # where its archived results are (documentation only)

output_dir: ${CHECKPOINT_ROOT}/unet-finetuned/holdout   # where this experiment's checkpoints/outputs go

params:                           # parameters for ALL steps of this experiment
  pretrained_checkpoint: ${CHECKPOINT_ROOT}/pretrain-mogon/best_checkpoint

cross_validation:                 # optional: run all steps once per fold
  k_folds: 10
  params:                         # per-fold parameters (${FOLD} = 0..k-1)
    split_prefix: drusen-fold${FOLD}
  aggregate:                      # after the last fold: mean ± std over all folds
    cv_root: ${CHECKPOINT_ROOT}/unet-finetuned/cv/10-folds-holdout
    checkpoint_subdir: best_checkpoint
    summary_name: cv_summary_n51.json       # copy of cv_summary.json under this name
    predictions: predictions_n51.csv        # per-image table of each fold, joined into cv_predictions_n51.csv

steps:                            # executed in this order
  - name: finetune                # name used by --steps
    script: finetune              # experiments/<experiment_dir>/{train,finetune,inference,explain}.py
    params:                       # parameters for this step only
      learning_rate: 0.00001
    collect:                      # after the step: move (default) or copy outputs
      - {from: "${EXPERIMENT_PATH}/best_checkpoint", to: "${OUTPUT_DIR}/best_checkpoint"}
```

**How `params` become the `CONFIG`.** For each step, run.py merges, in this order:
`base/*.yaml` → the experiment's `params` → `cross_validation.params` (per fold) → the step's
`params` → `--set` overrides. The result is passed as the `CONFIG` environment variable
(JSON) to the script via the same `accelerate launch` call as before. The training code
itself did not change, so the base files contain exactly the parameter set the scripts have
always read; [base/unet.yaml](base/unet.yaml) and [base/baseline.yaml](base/baseline.yaml)
comment what each one does.

Two details are kept exactly as in the original pipeline, although they look surprising:

- **Inference steps keep `learning_rate: 0.0001`**, also for fine-tuned models.
  `inference.py`/`explain.py` only build an optimizer to restore the checkpoint state; the
  learning rate has no effect on any result.
- **`unet-scratch/holdout.yaml` trains for 700 epochs**, all other UNet runs for 500 —
  this is what the archived hold-out run used (see its `training_log.log`).

**Variables** usable in any string, written `${NAME}`:

| Variable | Meaning | Default (= Docker container) |
|---|---|---|
| `PROJECT_ROOT` | repository root | env `PROJECT_ROOT`, else the folder containing `run.py` |
| `DATA_ROOT` | root of the fundus images; split CSV paths are relative to it | env `DATA_ROOT`, else `/data` |
| `CHECKPOINT_ROOT` | root of all checkpoints and run outputs | env `CHECKPOINT_ROOT`, else `/checkpoints/final-models` |
| `OUTPUT_DIR` | the experiment's `output_dir` (per fold for CV) | — |
| `EXPERIMENT_PATH` | `PROJECT_ROOT` + `experiment_dir`; where the scripts write `checkpoints/`, `best_checkpoint/`, `training_images/`, `inference_images/` | — |
| `FOLD` | current fold (cross-validation only) | — |

Unknown keys, unknown variables or a misspelled step name stop run.py with an error before
anything runs.

**Experiment tracking.** `use_comet` and `comet_*` are read from the environment variables
`USE_COMET`, `COMET_PROJECT_NAME`, `COMET_WORKSPACE`, `COMET_EXPERIMENT_NAME` and
`COMET_API_KEY` if they are set; API keys never go into a config file.

---

## 3. run.py options

| Option | Effect |
|---|---|
| `--dry-run` | Print every step's full `CONFIG`, the script it starts and all file moves; run nothing. |
| `--steps a,b` | Run only these steps (in config order). For cross-validation, `aggregate` selects the final aggregation, e.g. `--steps aggregate` to re-aggregate only. |
| `--start-fold i` | Cross-validation: resume at fold `i` (earlier folds are skipped, e.g. after an interruption). |
| `--folds 0,3` | Cross-validation: run only these folds. |
| `--set key=value` | Override one parameter (value parsed as JSON, e.g. `--set resume=1`). **Deviates from the published configuration**; printed as a warning and recorded in the run manifest. |

**Run manifest.** Before each step, run.py appends one line to
`${OUTPUT_DIR}/run_manifest.jsonl`: time, config file, git commit (and whether the working
tree had uncommitted changes), overrides, step, fold and the full `CONFIG`. Together with
the training log this documents exactly how every checkpoint was produced.

**Collecting outputs.** The scripts in `experiments/` always write into
`${EXPERIMENT_PATH}`. A `collect` entry moves (or copies) such an output to the experiment's
`output_dir` right after the step, replacing an existing target (e.g. from an interrupted
attempt). This is what keeps folds and experiments from overwriting each other.

---

## 4. Checkpoint layout

All checkpoints and run outputs live under `${CHECKPOINT_ROOT}` (in Docker:
`/checkpoints/final-models`, i.e. `$CHECKPOINT_PATH/final-models` on the host). The configs
read and write exactly these paths:

```text
${CHECKPOINT_ROOT}/
├── pretrain-mogon/
│   └── best_checkpoint/                  Phase-1 checkpoint (model.safetensors, model_1…, model_2…) — input of all fine-tuning
├── unet-finetuned/
│   ├── holdout/
│   │   ├── best_checkpoint/              evaluated by all unet-finetuned/holdout*.yaml
│   │   ├── checkpoints/                  last training state (for resume)
│   │   ├── training_images/              ┐
│   │   ├── inference_result_n{N}.json    │
│   │   ├── uncertainty_results_n501/     │ written by new runs
│   │   ├── explain/sampling_steps_{S}/inference_images_cfg_{W}_t_{T}/{active,inactive}/
│   │   └── run_manifest.jsonl            ┘
│   └── cv/
│       └── 10-folds-holdout/             the 10-fold CV reported in the thesis
│           ├── fold{0..9}/
│           │   ├── best_checkpoint/      incl. inference_result.json of the last evaluation
│           │   └── checkpoints/, training_images/, inference_result_n{N}.json, run_manifest.jsonl   (new runs)
│           └── cv_summary.json, cv_summary_n51.json, cv_summary_n501.json
├── unet-scratch/                         same structure as unet-finetuned (cv/10-folds-holdout/)
└── baseline-resnet50/
    ├── holdout/
    │   ├── best_checkpoint_resnet50/
    │   └── checkpoint_resnet50/
    └── cv/
        └── 10-fold-hold-out/
            ├── fold{0..9}/best_checkpoint_resnet50/
            └── cv_summary.json
```

The CV folder names (`10-folds-holdout` for the UNets, `10-fold-hold-out` for the baseline)
are the names the archived runs used; they are kept so that the paths in the logs under
`results/` still point at the same checkpoints. "10 folds, hold-out" refers to the fact that
the folds are drawn from exactly the image pool of the hold-out split (see
[SPLITS.md](../dataset/splits/SPLITS.md)).

**What the archived checkpoints contain.** For the runs the thesis reports, only what is
needed for evaluation was kept: per fold the `best_checkpoint` (no intermediate training
state or training images), per hold-out run `best_checkpoint` and the last training state.
The results, logs and images of these runs are archived in `results/`
([RESULTS.md](../results/RESULTS.md)). Folders marked "new runs" above are created when an
experiment is run again.

**Published checkpoints.** The hold-out checkpoints are available via the link in the
[README](../README.md#model-checkpoints). Unpack them so that the checkpoint files
(`model.safetensors`, …) lie directly in:

| Archive | Directory |
|---|---|
| `pretrained_best_checkpoint.zip` | `${CHECKPOINT_ROOT}/pretrain-mogon/best_checkpoint/` |
| `finetuned_best_checkpoint.zip` | `${CHECKPOINT_ROOT}/unet-finetuned/holdout/best_checkpoint/` |
| `from_scratch_best_checkpoint.zip` | `${CHECKPOINT_ROOT}/unet-scratch/holdout/best_checkpoint/` |
| `resnet50_baseline_best_checkpoint.zip` | `${CHECKPOINT_ROOT}/baseline-resnet50/holdout/best_checkpoint_resnet50/` |

**Reorganisation of the checkpoint folders.** Before the configs existed, the checkpoint
folders had grown different names over time; the logs under `results/` still record these
paths (relative to `/checkpoints/final-models`). When the configs were introduced, the
checkpoints were moved once into the layout above:

| Path in the original runs (logs) | Path now |
|---|---|
| `drusen-unet/new-run/pretrain/pretrain-mogon` (CV runs); the hold-out fine-tuning log records the relative path `checkpoints/final-models/drusen-unet/pretrain-mogon` | `pretrain-mogon/best_checkpoint` |
| `drusen-unet/new-finetune/best_checkpoint` | `unet-finetuned/holdout/best_checkpoint` |
| `drusen-unet/new-run/finetuning/cv/10-folds-holdout/fold{i}` | `unet-finetuned/cv/10-folds-holdout/fold{i}` |
| `drusen-unet/new-from-scratch/best_checkpoint` | `unet-scratch/holdout/best_checkpoint` |
| `drusen-unet/new-from-scratch/cv/10-folds-holdout/fold{i}` | `unet-scratch/cv/10-folds-holdout/fold{i}` |
| `fundus-classifier/best_checkpoint_resnet50` | `baseline-resnet50/holdout/best_checkpoint_resnet50` |
| `fundus-classifier/cv/fold{i}` | `baseline-resnet50/cv/10-fold-hold-out/fold{i}` |

An earlier 10-fold CV of both UNet variants (folder `cv/10-folds`), which is not part of the
reported results and has no archived results in `results/`, was deleted during the
reorganisation.

These paths only tell the scripts where to read and write checkpoints. They are not part of
the model or training configuration and do not influence any result.

---

## Verification

```bash
python scripts/check_configs_against_logs.py
```

rebuilds, without running anything, the `CONFIG` of every training run whose log is archived
in `results/` (hold-out runs and every logged CV fold: 44 runs) and compares it parameter by
parameter with the configuration printed in that log. It needs only PyYAML and must report
`0 mismatch(es)`. Only `checkpoint_folder` (a path, see above) is not compared by value, and
`pretrained_checkpoint` is compared as "set / not set" — the from-scratch logs still recorded a
pretrained path that `train.py` never reads.

When the configs were introduced, the `CONFIG` of every step (104 `accelerate launch` calls
across all experiments, folds and sweeps) was additionally compared against what the former
bash pipeline (`scripts/run.sh` with `scripts/unet/fundus-unet.sh`,
`scripts/baseline-classifier/fundus-classifier.sh` and `scripts/cross-validation/*.sh`)
produced: identical apart from the checkpoint paths and the 700 epochs of the from-scratch
hold-out run, for which the configs follow the archived log (the bash default had since been
changed to 500). The removed bash scripts remain available in the git history.

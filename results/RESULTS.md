# Results Directory Overview

`results/` is the **archive of the results reported in the thesis**: metrics, logs, plots and
selected images, copied here from the runs' output directories. Every result in it was produced
by exactly one experiment config in [`configs/`](../configs/README.md); the table below says which.

`run.py` never writes into `results/` — re-running an experiment writes to
`${CHECKPOINT_ROOT}/<experiment>/` (see [configs/README.md, Section 4](../configs/README.md#4-checkpoint-layout)),
so the archived results cannot be overwritten by accident. To compare a new run with the archive,
compare the files listed in the column "Run output".

Phase-1 pretraining (MOGON, unconditioned, ~400,000 public fundus images) is not part of this
tree; its logs live on the `drusen-mogon` branch.

---

## Which config produced which result

`CR` = `${CHECKPOINT_ROOT}`. Paths in the first column are relative to `results/`.

| Archived result | Config (step) | Run output |
|---|---|---|
| **Baseline ResNet50** | | |
| `fundus-classifier/res-net-50/hold_out_results/training_log.log` | `baseline-resnet50/holdout.yaml` (`train`) | console output |
| `fundus-classifier/res-net-50/hold_out_results/inference_result.json` | `baseline-resnet50/holdout.yaml` (`inference`) | `CR/baseline-resnet50/holdout/best_checkpoint_resnet50/inference_result.json` |
| `fundus-classifier/res-net-50/cv_results/10_fold_cv_training_log.log` | `baseline-resnet50/cv.yaml` | console output |
| `fundus-classifier/res-net-50/cv_results/10_fold_cv_summary.json` | `baseline-resnet50/cv.yaml` (`aggregate`) | `CR/baseline-resnet50/cv/10-fold-hold-out/cv_summary.json` |
| **Diffusion classifier, fine-tuned** | | |
| `fundus-unet/finetuned-model/hold_out_results/training_log.log`, `training_images/` | `unet-finetuned/holdout.yaml` (`finetune`) | console output, `CR/unet-finetuned/holdout/training_images/` |
| `fundus-unet/finetuned-model/hold_out_results/inference_n51_log.log` | `unet-finetuned/holdout.yaml` (`inference_n51`) | console output |
| `fundus-unet/finetuned-model/hold_out_results/inference_result_n{1,3,5,11,25,51,101,251,501}.json` | `unet-finetuned/holdout_sampling_sweep.yaml` (`inference_n{N}`) | `CR/unet-finetuned/holdout/inference_result_n{N}.json` |
| `fundus-unet/finetuned-model/hold_out_results/uncertainty_results_n501/uncertainty_predictions.json` | `unet-finetuned/holdout_uncertainty.yaml` | `CR/unet-finetuned/holdout/uncertainty_results_n501/uncertainty_predictions.json` |
| `fundus-unet/finetuned-model/hold_out_results/inference_images/sampling_steps_{S}/inference_images_cfg_{W}_t_{T}/` | `unet-finetuned/holdout_explain.yaml` (`explain_s{S}_cfg{W}_t{T}`) | `CR/unet-finetuned/holdout/explain/sampling_steps_{S}/inference_images_cfg_{W}_t_{T}/` |
| `fundus-unet/finetuned-model/cv_results/10_fold_cv_training_log.log` | `unet-finetuned/cv.yaml` | console output |
| `fundus-unet/finetuned-model/cv_results/10_fold_cv_summary_n51.json` | `unet-finetuned/cv.yaml` (`aggregate`) | `CR/unet-finetuned/cv/10-folds-holdout/cv_summary_n51.json` |
| `fundus-unet/finetuned-model/cv_results/10_fold_cv_summary_n501.json` | `unet-finetuned/cv_eval_n501.yaml` (`aggregate`) | `CR/unet-finetuned/cv/10-folds-holdout/cv_summary_n501.json` |
| **Diffusion classifier, from scratch** | | |
| `fundus-unet/training-from-scratch/hold_out_results/training_log.log`, `training_images/` | `unet-scratch/holdout.yaml` (`train`) | console output, `CR/unet-scratch/holdout/training_images/` |
| `fundus-unet/training-from-scratch/hold_out_results/inference_n51_log.log` | `unet-scratch/holdout.yaml` (`inference_n51`) | console output |
| `fundus-unet/training-from-scratch/hold_out_results/results_inference_n501.json` | `unet-scratch/holdout.yaml` (`inference_n501`) | `CR/unet-scratch/holdout/inference_result_n501.json` |
| `fundus-unet/training-from-scratch/cv_results/10_fold_cv_training_log.log` | `unet-scratch/cv.yaml` | console output |
| `fundus-unet/training-from-scratch/cv_results/10_fold_cv_summary_n501.json` | `unet-scratch/cv_eval_n501.yaml` (`aggregate`) | `CR/unet-scratch/cv/10-folds-holdout/cv_summary_n501.json` |

Plots (`plots/`, `uncertainty_filtering.png`) are made afterwards from these files with the
scripts listed below.

**Consistency check.** `python scripts/check_configs_against_logs.py` compares the configuration
printed in every training log above with the one the matching config produces (must report
`0 mismatch(es)`), see [configs/README.md](../configs/README.md#verification).

### Notes on the archived logs

Recorded here so that the archive can be read correctly. None of these affects a reported number.

- **ResNet50 CV log** covers folds 0–4 (a run with 5 folds). Folds 5–9 come from a separate run
  whose console log is not archived; `10_fold_cv_summary.json` contains all 10 folds.
- **From-scratch CV log** covers folds 4–9. Folds 0–3 come from a separate session whose console
  log is not archived; the summary contains all 10 folds.
- **From-scratch logs record a `pretrained_checkpoint` path** (and the CV log a non-empty one). It
  was never used: `train.py` does not read this parameter, so these runs did start from random
  initialisation. The configs set it to `""`.
- **From-scratch hold-out run: 700 epochs**, unlike all other UNet runs (500); the config follows
  the log. Its best checkpoint was selected before `train.py`'s selection metric was corrected from
  recall to F1 — see [CHANGELOG.md, Section 3.8](../CHANGELOG.md#38-checkpoint-selection-for-drusen-classification)
  for why this did not change the selected checkpoint.
- **`checkpoint_folder` in training logs** is a path that training does not use (only
  inference/explain read it), so some logs show folder names of other experiments. The checkpoint
  folders themselves were reorganised when the configs were introduced (old → new table in
  [configs/README.md, Section 4](../configs/README.md#4-checkpoint-layout)).
- **N=51 cross-validation results** are only archived for the fine-tuned model
  (`10_fold_cv_summary_n51.json`); for the from-scratch model only the N=501 summary is archived.

---

## Directory layout

- `fundus-classifier/res-net-50/`: discriminative baseline (ResNet50, ImageNet-pretrained).
  - `hold_out_results/`: `training_log.log`, `inference_result.json`.
  - `cv_results/`: `10_fold_cv_training_log.log`, `10_fold_cv_summary.json`.
- `fundus-unet/finetuned-model/`: diffusion classifier fine-tuned from the MOGON Phase-1 checkpoint.
  - `hold_out_results/`
    - `training_log.log`: fine-tuning log.
    - `inference_result_n*.json`, `inference_n51_log.log`: test results/log for N Monte-Carlo evaluations per class (`evaluation_per_stage`).
    - `plots/`: loss/metric plots and their scripts (`plot_loss_finetuned_model_single_run.py`, `plot_metrics_finetuned_model_single_run.py`), `accuracy_vs_steps.png`.
    - `training_images/`: samples saved at the evaluation epochs (`active` = Drusen / `inactive` = no Drusen).
    - `inference_images/`: counterfactuals from `explain.py`, by sampling steps and cfg_w/from_t.
    - `uncertainty_results_n501/`: per-image uncertainty predictions and the uncertainty-filtering plot.
  - `cv_results/`: 10-fold cross-validation (same image pool as the hold-out split, see [SPLITS.md](../dataset/splits/SPLITS.md)).
    - `10_fold_cv_training_log.log`: log of all 10 folds.
    - `10_fold_cv_summary_n51.json`, `10_fold_cv_summary_n501.json`: per-fold metrics and mean ± std for N=51 / N=501.
    - `plots/`: per-fold accuracy/F1 plots and their scripts.
- `fundus-unet/training-from-scratch/`: diffusion classifier trained from scratch on the Drusen data.
  - `hold_out_results/`: training log, inference log/result, plots, training images.
  - `cv_results/`: `10_fold_cv_training_log.log`, `10_fold_cv_summary_n501.json`.

## general-plot-scripts

- `plot_cv_accuracy.py`, `plot_cv_f1.py`: per-fold accuracy / F1 of a cross-validation.
- `plot_accuracy_vs_steps.py`: accuracy against the number of Monte-Carlo evaluations N.
- `plot_difference_colorbar.py`: colour bars for counterfactual difference maps.
- `plot_loss.py`, `plot_metrics.py`: training loss and validation metric curves from a training log.
- `plot_uncertainty_filtering.py`: accuracy after removing the most uncertain test images.

These are the general-purpose templates that the experiment-specific plotting scripts inside each
`hold_out_results/plots/` or `cv_results/plots/` folder are adapted from; their input/output paths
are set at the top of each script.

## general-scripts

- `aggregate_cv_results.py`: aggregates the per-fold `inference_result.json` files of a cross-validation into mean ± std per metric (the numbers reported in the thesis). `run.py` calls it as the `aggregate` step of every cross-validation config.

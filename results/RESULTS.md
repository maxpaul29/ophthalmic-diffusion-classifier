# Results Directory Overview

`results/` is the **archive of the results of the thesis and of the experiments added afterwards**:
metrics, logs, plots and selected images, copied here from the runs' output directories. The
[table below](#which-config-produced-which-result) says which experiment config in
[`configs/`](../configs/README.md) produced which result.

`run.py` never writes into `results/` — re-running an experiment writes to
`${CHECKPOINT_ROOT}/<experiment>/` (see [configs/README.md, Section 4](../configs/README.md#4-checkpoint-layout)),
so the archived results cannot be overwritten by accident. To compare a new run with the archive,
compare the files listed in the column "Run output".

## Where to look first

| Results | Training data | Location |
|---|---|---|
| **Current: diffusion vs. ResNet50**, 10-fold CV pooled over 222 test images | both classes augmented | [summary below](#augmentation-of-both-classes-corner-test-and-pooled-evaluation), `cv-evaluation/negaug/` |
| Comparison of the original with the new models | both | `cv-evaluation/original/`, `cv-evaluation/ablation-*/` |
| Thesis: 10-fold CV (mean ± std over folds) | original (only Drusen augmented) | `cv_results/` of each model |
| Thesis: hold-out split (20 test images), uncertainty, counterfactuals | original (only Drusen augmented) | `hold_out_results/` of each model |

Results of one model are in the folder of that model (`cv_results/` = original training,
`cv_results_negaug/` = both classes augmented); comparisons between models are in `cv-evaluation/`.

Phase-1 pretraining (MOGON, unconditioned, ~426,000 public fundus images) is not part of this
tree; its log (`scripts/logs/odc_456118.out`), loss plot and sample images are on the
`drusen-mogon` branch under `results/fundus-unet/pretraining/`, see
[configs/README.md](../configs/README.md#phase-1-pretraining--on-the-drusen-mogon-branch).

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
| `fundus-classifier/res-net-50/cv_results_negaug/10_fold_cv_training_log.log` | `baseline-resnet50/cv_negaug.yaml` | console output |
| `fundus-classifier/res-net-50/cv_results_negaug/10_fold_cv_summary.json` | `baseline-resnet50/cv_negaug.yaml` (`aggregate`) | `CR/baseline-resnet50/cv/10-folds-negaug/cv_summary.json` |
| **Diffusion classifier, fine-tuned** | | |
| `fundus-unet/finetuned-model/hold_out_results/training_log.log`, `training_images/` | `unet-finetuned/holdout.yaml` (`finetune`) | console output, `CR/unet-finetuned/holdout/training_images/` |
| `fundus-unet/finetuned-model/hold_out_results/inference_n51_log.log` | `unet-finetuned/holdout.yaml` (`inference_n51`) | console output |
| `fundus-unet/finetuned-model/hold_out_results/inference_result_n{1,3,5,11,25,51,101,251,501}.json` | `unet-finetuned/holdout_sampling_sweep.yaml` (`inference_n{N}`) | `CR/unet-finetuned/holdout/inference_result_n{N}.json` |
| `fundus-unet/finetuned-model/hold_out_results/uncertainty_results_n501/uncertainty_predictions.json` | `unet-finetuned/holdout_uncertainty.yaml` | `CR/unet-finetuned/holdout/uncertainty_results_n501/uncertainty_predictions.json` |
| `fundus-unet/finetuned-model/hold_out_results/inference_images/sampling_steps_{S}/inference_images_cfg_{W}_t_{T}/` | `unet-finetuned/holdout_explain.yaml` (`explain_s{S}_cfg{W}_t{T}`) | `CR/unet-finetuned/holdout/explain/sampling_steps_{S}/inference_images_cfg_{W}_t_{T}/` |
| `fundus-unet/finetuned-model/cv_results/10_fold_cv_training_log.log` | `unet-finetuned/cv.yaml` | console output |
| `fundus-unet/finetuned-model/cv_results/10_fold_cv_summary_n51.json` | `unet-finetuned/cv.yaml` (`aggregate`) | `CR/unet-finetuned/cv/10-folds-holdout/cv_summary_n51.json` |
| `fundus-unet/finetuned-model/cv_results/10_fold_cv_summary_n501.json` | `unet-finetuned/cv_eval_n501.yaml` (`aggregate`) | `CR/unet-finetuned/cv/10-folds-holdout/cv_summary_n501.json` |
| `fundus-unet/finetuned-model/cv_results_negaug/10_fold_cv_training_log.log` | `unet-finetuned/cv_negaug.yaml` | console output |
| `fundus-unet/finetuned-model/cv_results_negaug/10_fold_cv_summary_n51.json` | `unet-finetuned/cv_negaug.yaml` (`aggregate`) | `CR/unet-finetuned/cv/10-folds-negaug/cv_summary_n51.json` |
| **Diffusion classifier, from scratch** | | |
| `fundus-unet/training-from-scratch/hold_out_results/training_log.log`, `training_images/` | `unet-scratch/holdout.yaml` (`train`) | console output, `CR/unet-scratch/holdout/training_images/` |
| `fundus-unet/training-from-scratch/hold_out_results/inference_n51_log.log` | `unet-scratch/holdout.yaml` (`inference_n51`) | console output |
| `fundus-unet/training-from-scratch/hold_out_results/results_inference_n501.json` | `unet-scratch/holdout.yaml` (`inference_n501`) | `CR/unet-scratch/holdout/inference_result_n501.json` |
| `fundus-unet/training-from-scratch/cv_results/10_fold_cv_training_log.log` | `unet-scratch/cv.yaml` | console output |
| `fundus-unet/training-from-scratch/cv_results/10_fold_cv_summary_n501.json` | `unet-scratch/cv_eval_n501.yaml` (`aggregate`) | `CR/unet-scratch/cv/10-folds-holdout/cv_summary_n501.json` |
| **Pooled evaluation and corner test** | | |
| `cv-evaluation/original/` | `evaluation/{unet-finetuned,unet-scratch,baseline-resnet50}.yaml` | tables in `CR/evaluation/<model>/`, analysed with `general-scripts/evaluate_{predictions,corner_test}.py` |
| `cv-evaluation/negaug/` | `evaluation/{unet-finetuned,baseline-resnet50}-negaug.yaml` | as above |
| `cv-evaluation/ablation-{diffusion,resnet50}/` | the tables of both | as above |

Plots (`plots/`, `uncertainty_filtering.png`, `difference_colorbar.png`) are made afterwards from
these files with `python results/make_figures.py`, see [Figures](#figures).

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
- **N=51 cross-validation results** are only archived for the fine-tuned models
  (`10_fold_cv_summary_n51.json`); for the from-scratch model only the N=501 summary is archived.

---

## Augmentation of both classes: corner test and pooled evaluation

In the original folds only the Drusen training images are augmented, so rotated images with
black corners occur only in that class. `cv-evaluation/` tests whether the models use this as a
sign of Drusen, and compares them with models trained on augmented images of both classes
(`cv_negaug.yaml`, splits `drusen-negaug-fold{i}`). All numbers are pooled over the 222 test images
of the 10 folds (111 per class, 169 patients), with 95% bootstrap intervals over patients.

**Corner test.** Share of the non-Drusen test images whose predicted class changes from "no Drusen"
to "Drusen" after the image was modified:

| Model | Training data | Black corners only | Rotated, black corners | Rotated, reflected border |
|---|---|---|---|---|
| ResNet50 | original | 74.8% [66.7, 82.5] | 87.4% [81.0, 93.3] | 2.7% [0.0, 6.1] |
| ResNet50 | both classes augmented | 0.9% [0.0, 2.8] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| Diffusion | original | 45.0% [35.6, 54.9] | 59.5% [50.0, 68.5] | 64.9% [56.2, 73.4] |
| Diffusion | both classes augmented | 7.2% [2.8, 12.5] | 8.1% [3.5, 13.5] | 13.5% [7.5, 20.0] |

- Original ResNet50: the black corners act as a sign of Drusen. Decisions change only towards
  Drusen, and hardly at all when the same rotation has no black corners.
- Original diffusion classifier: it depends strongly on traces of the augmentation, but not on the
  corners alone. Corners added to an unrotated image change decisions in both directions
  (45% of the non-Drusen images to Drusen, 32% of the Drusen images to no Drusen); rotated images
  are mostly called Drusen, with or without black corners.
- After training with augmented images of both classes, these effects are small. The validation and
  test images are not augmented, so this behaviour does not show in the usual test results.
- A remainder is left: the new diffusion classifier still calls more non-Drusen images Drusen when
  they are rotated with a reflected border; in training, the borders of rotated images are black.

**Performance on the unmodified test images:**

| Model | Training data | Accuracy | Sensitivity | Specificity | AUC | Errors |
|---|---|---|---|---|---|---|
| ResNet50 | original | 0.874 [0.823, 0.922] | 0.775 [0.680, 0.860] | 0.973 [0.939, 1.000] | 0.963 [0.925, 0.988] | 28 |
| ResNet50 | both classes augmented | 0.896 [0.848, 0.940] | 0.847 [0.760, 0.921] | 0.946 [0.901, 0.983] | 0.974 [0.953, 0.989] | 23 |
| Diffusion (N=501) | original | 0.892 [0.849, 0.932] | 0.946 [0.899, 0.983] | 0.838 [0.767, 0.908] | 0.958 [0.930, 0.980] | 24 |
| Diffusion (N=501) | both classes augmented | 0.892 [0.847, 0.934] | 0.901 [0.829, 0.963] | 0.883 [0.820, 0.938] | 0.966 [0.940, 0.986] | 24 |

- New minus original models: accuracy +0.000 [-0.047, +0.047] and AUC +0.008 [-0.010, +0.026] for the
  diffusion classifier, +0.023 [-0.019, +0.061] and +0.012 [-0.015, +0.048] for ResNet50. No difference
  is demonstrated, so there is no sign that the original test results were inflated by the corners
  (the test images are not augmented).
- New diffusion classifier minus new ResNet50: accuracy -0.005 [-0.054, +0.049], AUC
  -0.009 [-0.033, +0.013], sensitivity +0.054 [-0.026, +0.140]. No difference is demonstrated. The higher
  sensitivity of the original diffusion classifier (+0.171 [+0.093, +0.257]) is therefore not
  confirmed with the new training data.
- Every model was trained once per fold; the intervals do not include the variation between
  repeated trainings.

**Operating points.** The default decisions of the two models lie at different points of their ROC curves,
so their sensitivities are not directly comparable. Here the threshold is set to reach a specificity of
90% or 95% on validation predictions (without patients of the respective test fold) and applied to the
test images:

| Model | Training data | Sensitivity (90% rule) | Specificity (90% rule) | Sensitivity (95% rule) | Specificity (95% rule) |
|---|---|---|---|---|---|
| ResNet50 | original | 0.919 [0.846, 0.975] | 0.910 [0.853, 0.963] | 0.829 [0.734, 0.911] | 0.955 [0.913, 0.991] |
| ResNet50 | both classes augmented | 0.928 [0.871, 0.976] | 0.910 [0.852, 0.961] | 0.919 [0.860, 0.971] | 0.928 [0.874, 0.973] |
| Diffusion (N=501) | original | 0.847 [0.758, 0.928] | 0.910 [0.853, 0.963] | 0.739 [0.644, 0.829] | 0.964 [0.925, 0.991] |
| Diffusion (N=501) | both classes augmented | 0.892 [0.819, 0.956] | 0.910 [0.853, 0.958] | 0.811 [0.720, 0.891] | 0.973 [0.939, 1.000] |

- With the 90% rule, the sensitivity advantage of the original diffusion classifier at the default
  decision (+0.171 [+0.093, +0.257]) is gone (-0.072 [-0.175, +0.027]): it came mainly from a more
  liberal threshold. For the new models the difference is -0.036 [-0.103, +0.027].
- With the 95% rule, the new ResNet50 has the higher sensitivity (-0.108 [-0.190, -0.032], diffusion minus
  ResNet50), but also the lower specificity on the test images, so this does not show a better model.

**Calibration and uncertainty.** Calibrated = temperature scaling fitted on validation predictions; it does
not change decisions. Uncertainty is the variance of the vote share (diffusion) or the softmax entropy
(ResNet50). Error detection AUROC: how well it separates wrong from correct predictions (0.5 = chance).
AURC: mean error rate over all shares of most certain images kept (lower is better).

| Model | Training data | Brier, uncalibrated | Brier, calibrated | Error detection AUROC | AURC |
|---|---|---|---|---|---|
| ResNet50 | original | 0.102 [0.063, 0.146] | 0.089 [0.058, 0.123] | 0.830 [0.706, 0.925] | 0.042 [0.013, 0.086] |
| ResNet50 | both classes augmented | 0.084 [0.047, 0.123] | 0.079 [0.046, 0.116] | 0.886 [0.835, 0.930] | 0.019 [0.008, 0.034] |
| Diffusion (N=501) | original | 0.132 [0.119, 0.147] | 0.089 [0.065, 0.116] | 0.800 [0.721, 0.865] | 0.031 [0.016, 0.052] |
| Diffusion (N=501) | both classes augmented | 0.109 [0.094, 0.125] | 0.075 [0.050, 0.103] | 0.870 [0.794, 0.928] | 0.022 [0.010, 0.039] |

- The uncalibrated vote share of the diffusion classifier is too cautious; after calibration no difference
  between the new models is demonstrated (-0.004 [-0.040, +0.031]).
- Both new models are mostly less certain when they are wrong; no advantage of either is demonstrated
  (error detection -0.016 [-0.108, +0.061]).

**Number of evaluations N** (new diffusion classifier): accuracy 0.874 / 0.887 / 0.892 for N = 11 / 51 / 501.

**From-scratch model** (original training data only, in `cv-evaluation/original/`): accuracy
0.887 [0.833, 0.936], AUC 0.949 [0.912, 0.977]; fine-tuned minus from scratch
+0.005 [-0.051, +0.063] and +0.009 [-0.024, +0.044]. The two were trained with different learning rates, so this
does not isolate the effect of the pretraining.

Files in `cv-evaluation/` (`evaluation.md`/`.json`: all metrics, also operating points, calibration,
uncertainty and smaller N; `corner_test.md`/`.json`; ROC/PR, calibration and risk-coverage figures):

- `original/`: models of `cv.yaml` (including from scratch), `negaug/`: models of `cv_negaug.yaml`.
- `ablation-diffusion/`, `ablation-resnet50/`: new (`neu`) minus original (`alt`) models.

The re-evaluation of the original models reproduces their archived CV summaries. The archived
hold-out results, training samples and counterfactual images are from models trained on the original
data.

---

## Directory layout

- `fundus-classifier/res-net-50/`: discriminative baseline (ResNet50, ImageNet-pretrained).
  - `hold_out_results/`: `training_log.log`, `inference_result.json`.
  - `cv_results/`: `10_fold_cv_training_log.log`, `10_fold_cv_summary.json`.
  - `cv_results_negaug/`: the same for the training with both classes augmented (log covers all 10 folds).
- `fundus-unet/finetuned-model/`: diffusion classifier fine-tuned from the MOGON Phase-1 checkpoint.
  - `hold_out_results/`
    - `training_log.log`: fine-tuning log.
    - `inference_result_n*.json`, `inference_n51_log.log`: test results/log for N Monte-Carlo evaluations per class (`evaluation_per_stage`).
    - `plots/`: validation-metric and loss curves of the training run, `accuracy_vs_steps.png`.
    - `training_images/`: samples saved at the evaluation epochs (`active` = Drusen / `inactive` = no Drusen).
    - `inference_images/`: counterfactuals from `explain.py`, by sampling steps and cfg_w/from_t (the thesis shows cfg_w 7.5, from_t 0.3, see [Counterfactual images](#counterfactual-images)), and `difference_colorbar.png`.
    - `uncertainty_results_n501/`: per-image uncertainty predictions and the uncertainty-filtering plot.
  - `cv_results/`: 10-fold cross-validation (same image pool as the hold-out split, see [SPLITS.md](../dataset/splits/SPLITS.md)).
    - `10_fold_cv_training_log.log`: log of all 10 folds.
    - `10_fold_cv_summary_n51.json`, `10_fold_cv_summary_n501.json`: per-fold metrics and mean ± std for N=51 / N=501.
    - `plots/`: validation accuracy / F1 per fold over training.
  - `cv_results_negaug/`: training log and N=51 summary of the training with both classes augmented; the N=501 results are in `cv-evaluation/negaug/`.
- `fundus-unet/training-from-scratch/`: diffusion classifier trained from scratch on the Drusen data.
  - `hold_out_results/`: training log, inference log/result, plots, training images.
  - `cv_results/`: `10_fold_cv_training_log.log`, `10_fold_cv_summary_n501.json`.
- `cv-evaluation/`: pooled evaluation and corner test, see [above](#augmentation-of-both-classes-corner-test-and-pooled-evaluation).

## Figures

All figures in `results/` except those in `cv-evaluation/` (written by `general-scripts/evaluate_predictions.py`)
are generated by one script from the archived files next to them;
no plotted value is typed in by hand:

```bash
python results/make_figures.py           # regenerate all figures in place
python results/make_figures.py --list    # which figure comes from which file
```

It needs only matplotlib and works from any directory. `results/plotting/data.py` reads the
training logs (`train_loss` per epoch, validation metrics at every evaluation epoch, folds of a
cross-validation log) and the result JSONs; `results/plotting/figures.py` contains the plot
functions; the list of figures with their input and output files is `FIGURES` in
`make_figures.py`.

| Figure (under `results/`) | Data (under `results/`) |
|---|---|
| `fundus-unet/finetuned-model/hold_out_results/plots/{accuracy,f1,precision,recall,auc,all_metrics,metrics_grid}.png` | `…/finetuned-model/hold_out_results/training_log.log` (validation metrics, every 25 epochs) |
| `fundus-unet/finetuned-model/hold_out_results/plots/finetune_loss.png` | same log (training loss per epoch) |
| `fundus-unet/finetuned-model/hold_out_results/plots/accuracy_vs_steps.png` | `…/finetuned-model/hold_out_results/inference_result_n{1,…,501}.json` (test accuracy vs. N) |
| `fundus-unet/finetuned-model/hold_out_results/uncertainty_results_n501/uncertainty_filtering.png` | `…/uncertainty_results_n501/uncertainty_predictions.json` |
| `fundus-unet/finetuned-model/hold_out_results/inference_images/difference_colorbar.png` | — (legend for the "Difference" panel, see below) |
| `fundus-unet/finetuned-model/cv_results/plots/cv_{accuracy,f1}_per_fold.png` | `…/finetuned-model/cv_results/10_fold_cv_training_log.log` (validation metrics of all 10 folds) |
| `fundus-unet/training-from-scratch/hold_out_results/plots/{accuracy,f1,precision,recall,auc,all_metrics,metrics_grid}.png` | `…/training-from-scratch/hold_out_results/training_log.log` |
| `fundus-unet/training-from-scratch/hold_out_results/plots/from_scratch_loss.png` | same log (training loss per epoch) |

The training curves show the **validation** split evaluated during training (every
`save_image_epochs` = 25 epochs and in the last epoch); the reported test results are in the
inference JSONs and CV summaries. Per-fold curves are drawn only for the original fine-tuned CV; of
the other logs, only those in `cv_results_negaug/` also cover all 10 folds (see the notes above).

Before `make_figures.py` existed, these figures were made by plot scripts into which the values
had been copied from the logs by hand. When the scripts were replaced, every copied value was
compared with the values read from the logs (metrics and loss of both hold-out runs, accuracy
and F1 of all 10 CV folds): all identical. The only visible change is that the last evaluation
point of a training run is now drawn at its actual epoch (499 / 699) instead of 500 / 700.

### Counterfactual images

`inference_images/sampling_steps_{S}/inference_images_cfg_{W}_t_{T}/{active,inactive}/` are
written directly by `explain.py` (step `explain_s{S}_cfg{W}_t{T}` of
`configs/unet-finetuned/holdout_explain.yaml`), one image per test image: input,
counterfactual, and their absolute grey-value difference. `active` = counterfactual towards
"Drusen", `inactive` = towards "no Drusen"; the title states the true label.

- **Shown in the thesis: guidance scale `cfg_w` = 7.5, start time `from_t` = 0.3**
  (`inference_images_cfg_7_5_t_0_3`).
- The other combinations (cfg_w 4.5 / 7.5 / 8.5, from_t 0.3 / 0.5, 50 / 256 sampling steps) are the
  parameter search that led to this setting and are kept for completeness.
- The "Difference" panel is scaled per image (matplotlib default, colormap `jet`), so its colours
  are not comparable across images; `difference_colorbar.png` is the matching legend without numbers.

## general-scripts

- `aggregate_cv_results.py`: aggregates the per-fold `inference_result.json` files of a cross-validation into mean ± std per metric (the numbers reported in the thesis). `run.py` calls it as the `aggregate` step of every cross-validation config. With `--predictions` it also joins the per-image tables of the folds into one `cv_predictions_*.csv`.
- `evaluate_predictions.py`: pooled metrics over the 10 folds with patient-level bootstrap CIs, paired model comparison, operating points, calibration and uncertainty, from the tables written by `configs/evaluation/*.yaml`.
- `evaluate_corner_test.py`: evaluation of the corner test (images from `dataset/make_corner_test.py`).
- `prediction_stats.py`: statistics shared by the two scripts.

The per-image prediction tables (`predictions*.csv`, `cv_predictions*.csv`: score, votes, prediction, label, patient and fold per test image) are not part of this directory: they contain clinic file names and patient keys and stay next to the checkpoints (see [configs/README.md](../configs/README.md#per-image-predictions-predictionscsv)).

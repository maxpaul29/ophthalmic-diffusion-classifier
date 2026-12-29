# Changelog

All modifications relative to the upstream repository [faverogian/med-diffusion-classifier](https://github.com/faverogian/med-diffusion-classifier) (Favero et al., MIDL 2025) are documented here.

The implementation was developed and executed in two separate computational environments:

1. **MOGON HPC environment** – used primarily for large-scale pretraining on publicly available fundus images.
2. **Clinical PC environment** – used for fine-tuning the pretrained model on the clinical Drusen dataset and the training from scratch run, directly on Drusen set.

The two environments are maintained in separate Git branches (`drusen-mogon` and `drusen`) because they use different Python versions, dependency configurations, and execution environments. The changes are therefore documented separately where they are specific to one environment.

---

# 1. Common Modifications

The following modifications are shared between the MOGON and Clinical PC implementations or represent conceptual extensions of the original Favero et al. framework.

## 1.1 Adaptation to Fundus Image Classification

The original framework was adapted from the existing ISIC-based implementation to support fundus image classification.

A dedicated dataset implementation was created:

```text
dataset/fundus.py
```

The dataset loader was adapted with respect to:

* class names,
* dataset paths,
* CSV file paths.

The overall dataset loading logic remains based on the original framework.

## 1.2 Fundus UNet Experiment Pipeline

A dedicated experiment directory was created:

```text
experiments/fundus-unet/
```

The following components were introduced:

```text
train.py
finetune.py
inference.py
explain.py
```

The scripts are based on the corresponding existing implementations and were adapted for the fundus dataset. The finetune script was created as a new script, based on the train script for ISIC Dataset.

The modifications include:

* dataset-specific imports,
* function names,
* dataset references,
* configuration handling,
* checkpoint handling.

This experiment folder, is called by a new introduced `fundus-unet.sh` file, created into

```text
scripts/
```

The modifications, which differ the script from `isic-unet.sh`, include:

* experiment folder reference,
* dataset reference,
* introduction of a finetuning option,
* configuration handling,
* creation of a pretrained checkpoint reference.

Also in 

```text
scripts/run.sh
```

the option for finetuning and for selecting the fundus dataset was included.

> On the `drusen` branch, `fundus-unet.sh` and the fundus options of `run.sh` were later replaced by one config file per experiment and `run.py` (Section 3.13); the experiment scripts in `experiments/fundus-unet/` are unchanged.


## 1.3 AUC Evaluation Metric

The original evaluation framework was extended to include the Area Under the ROC Curve (AUC).

### Metric Implementation

`utils/metrics.py` was extended with:

* a new AUC metric,
* a `requires_scores` property to distinguish metrics requiring continuous prediction scores.

### Diffusion Classifier

The diffusion classifier was modified to optionally return continuous classification scores.

The classification procedure was extended with a `return_scores` parameter.

The resulting scores are passed to the evaluation procedure and used to calculate the AUC.

AUC was integrated into:

* training (isic, chexpert, fundus),
* fine-tuning (fundus),
* inference (isic, chexpert, fundus).

The reported evaluation metrics therefore include:

* accuracy,
* F1-score,
* precision,
* recall,
* AUC.

## 1.4 Fine-Tuning and Checkpoint Resumption

The fine-tuning implementation was extended to support continued training from existing checkpoints.

Fine-tuning can be resumed either from:

* the latest available checkpoint, or
* a user-specified checkpoint.

This allows training to be continued without restarting the complete fine-tuning process.

## 1.5 Evaluation and Visualization

Additional utilities were introduced to facilitate the analysis of training and evaluation results.

These include:

* metric plotting,
* loss plotting,
* evaluation of accuracy as a function of the number of diffusion classification steps (`results/general-plot-scripts/plot_accuracy_vs_steps.py`).

> These plot scripts were later replaced by `results/make_figures.py` (Section 3.14).

The inference and explanation procedures were also adapted to support the corresponding experiment configurations and checkpoints.

## 1.6 Dataset Split Prefix

The dataset handling was extended with a configurable:

```text
split_prefix
```

parameter.

This parameter determines which CSV split files are used for a specific experiment.

The parameter was propagated through the fundus training, fine-tuning, inference, and explanation pipelines.

This mechanism allows different dataset splits to be selected without modifying the underlying dataset implementation and to select automatically the matching training metric (loss vs. classification metrics).

## 1.7 Single-Class Fundus Pretraining

A two-stage training strategy was introduced.

The first stage consists of pretraining on a large dataset containing unconditioned fundus images.

Because this dataset contains only one class, the standard classification-based checkpoint selection of the original framework cannot be applied.

The diffusion classifier was therefore extended to support training with:

```text
metrics = None
```

The following modifications were introduced:

* handling of missing checkpoint trackers,
* epoch-level training-loss calculation,
* validation-loss calculation,
* skipping of unnecessary classification passes,
* validation-loss-based best-checkpoint selection,
* continued saving of the latest checkpoint.

This allows the diffusion model to be pretrained without calculating classification metrics for the single-class dataset, which is automatically selected based on the previous created `split_prefix` parameter.

---

# 2. MOGON HPC Branch

The MOGON branch contains all modifications required for large-scale pretraining and execution on the MOGON high-performance computing system.

The MOGON environment was used primarily for pretraining the diffusion model on a large collection of publicly available fundus images.

The MOGON branch does **not** use Docker for training execution.

---

## 2.1 Python and Dependency Configuration

The MOGON implementation uses:

```text
Python 3.12.3
```

This version was selected because it was the available Python version on the MOGON system.

---

## 2.2 MOGON Job Execution

A MOGON-specific SLURM job scripts was created to execute training and inference jobs on the cluster.

The `run.sh` scripts was adapted with respect to:

* paths,
* dataset locations,
* checkpoint locations,
* execution commands,
* cluster-specific environment configuration.

---

## 2.3 Runtime Dataset Staging

To reduce access to the shared Lustre filesystem during training, the dataset handling was adapted to copy the required data to the local scratch directory of the current SLURM job:

```text
/localscratch/${SLURM_JOB_ID}/dataset
```

The dataset is subsequently unpacked at runtime.

The relevant scripts and job configurations were adapted to support this workflow.

---

## 2.4 Large-Scale Fundus Pretraining

A large-scale pretraining dataset was created from publicly available fundus datasets.

Therefore `splits/create_splits_scripts/create_pretrain_mogon_split.py` was created, to build the pretaining csv split files from the large pool of images.

The resulting MOGON splits contains 426,371 images, referenced in new created csv files:

```text
splits/pretrain-mogon-train.csv
splits/pretrain-mogon-valid.csv
splits/pretrain-mogon-test.csv
```

The splits contain approximately:

* 409,317 training images,
* 8,527 validation images,
* 8,527 test images,

following a random split of about 96/2/2 (`--valid-frac 0.02 --test-frac 0.02`, the script's defaults).

The pretraining configuration was adapted to the larger dataset.

The number of training epochs, evaluation frequency and evaluation batches were adjusted to match the experiment details and to reduce computational costs.

In `dataset/splits/SPLITS.md` an a bit more detailed documentation of the availbale datasplits is been created. 

---

# 3. Clinical PC Branch

The Clinical PC branch contains the modifications required for fine-tuning the pretrained diffusion model on the clinical optic disc drusen dataset and for a compared training from scratch run.

The Clinical PC environment differs from the MOGON environment in terms of:

* Python version,
* dependency configuration,
* available hardware,
* execution environment.

Unlike the MOGON branch, the Clinical PC branch uses **Docker** to provide a reproducible training environment.

---

## 3.1 Python and Dependency Configuration

The Clinical PC branch uses a Python version compatible with the Docker-based training environment: Python 3.11.11

The Python version and dependencies are therefore defined by the Docker configuration rather than by the MOGON HPC environment.

---

## 3.2 Docker-Based Execution Environment

A dedicated containerized training environment was introduced for the Clinical PC.

The following files were added:

```text
Dockerfile
docker-compose.yml
.dockerignore
docker.md
```

The Docker environment defines:

* the Python version,
* required Python dependencies,
* GPU support,
* the training environment,
* the execution configuration.

This ensures that the Drusen fine-tuning and from-scratch experiments can be reproduced independently of the host system configuration.

---

## 3.3 Drusen Dataset Preparation

The Clinical PC branch introduces the dataset preparation pipeline for optic disc drusen.

Dedicated scripts were created into `dataset/` and `dataset/splits` for:

* Drusen-specific data augmentation,
* dataset splitting,
* generating dataset splits without augmentation.

The resulting dataset configuration is used for the subsequent fine-tuning and from-scratch experiments. In `dataset/splits/SPLITS.md` an a bit more detailed documentation of the availbale datasplits is been created and in the thesis the final used splits and dataset preparation are detailed. The metadata for the split used for fine-tuning and from-scratch is shown in Section 3.10 of this Changelog.

While reviewing the splits, it turned out that grouping by original image alone was not sufficient, since the same patient can contribute several original images (e.g. both eyes, repeat visits). All three splitting scripts were therefore updated to group by patient instead, so every image of one patient always ends up in the same split. Therefore patterns in image naming were recognized, which lead to the patiens groups and were respected for splitting.

---

## 3.4 Two-Stage Training Strategy

The Clinical PC branch uses the pretrained model obtained from the MOGON pretraining stage.

The training procedure therefore consists of:

```text
MOGON:
Large-scale unconditioned fundus pretraining
                │
                ▼
Clinical PC:
Fine-tuning on non-drusen + Drusen images
```

The Clinical PC branch is therefore dependent on the pretrained checkpoint generated by the MOGON branch.

---

## 3.5 From-Scratch Training Strategy

To compare the Two-Stage Training Strategy with a training from scratch directly on the drusen data, without any pretraining strategy, also this experiment is done. Therefore all modifications and changes (listed here) as for the two-stage training strategy are the same. Just the training is started without any pretrained weights and a few training hyperparameter adaptions, shown concretely in Section 3.7 of this Changelog. This is controlled via `FUNCTION=train`, which runs the existing `train.py` entrypoint (previously used for MOGON Phase-1 pretraining) directly on the Drusen dataset instead of `finetune.py`.

---

## 3.6 Drusen Fine-Tuning and From-Scratch Dataset

For fine-tuning and the from-scratch run a balanced dataset containing:

* 920 non-drusen and 920 Drusen fundus images for training,
* 9 non-drusen and 9 Drusen fundus images for validation,
* 10 non-drusen and 10 Drusen fundus images for testing,

was used.

This data was referenced in the new created csv files:
```text
splits/drusen-train.csv
splits/drusen-valid.csv
splits/drusen-test.csv
```

The dataset split is selected using the configurable `split_prefix` mechanism introduced in the common fundus pipeline.

---

## 3.7 Fine-Tuning and Training from Scratch Configuration

The fine-tuning and Training from Scratch configuration was adapted to the smaller clinical dataset and available GPU memory.

The configuration uses:

```text
BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 8
```

This results in an effective batch size of approximately 128, with a small adaption in `diffusion_classifier.py` to accumulate also over the EMA.

Fine-tuning's epoch budget was raised from an initial 400 to 500 epochs. Training from scratch otherwise follows the fine-tuning configuration except for learning rate and epoch count: its hold-out run uses `1e-4` (matching Mogon Phase-1 pretraining) over 700 epochs, matching the ISIC default and accounting for the randomly initialized model having to learn the fundus representation from scratch. 

Also, a few lines were added in `diffusion_classifier.py` to empty cuda cache, and reduce memory usage.

To run `explain.py`a further fix was nessesary, to adapt the numbers of iterations to the configured batch size.

---

## 3.8 Checkpoint Selection for Drusen Classification

The checkpoint selection strategy was adapted for the Drusen classification task.

The selection criterion was set to the F1-score to provide a balanced consideration of precision and recall for the drusen experiment. This is also in line with the used metric by Favero et al.

Drusen-specific checkpoint naming and checkpoint folder creation was introduced to distinguish the resulting models from other fundus experiments.

While reviewing this during cross-validation, `train.py` (used for training from scratch) was found to still select its best checkpoint by `recall` instead of `f1`, inconsistent with the criterion above. This was fixed so both `train.py` and `finetune.py` use `f1`. All cross-validated training-from-scratch results were produced after this fix; only the earlier hold-out single-run result predates it, and a manual check confirmed the bug had no effect there either — the checkpoint it had already selected coincided with that run's highest-F1 epoch.

---

## 3.9 Clinical PC Training Monitoring

Because the training was performed on a local clinical workstation, additional notification and monitoring functionality was introduced.

This includes:

* training completion notifications,
* periodic training updates,
* additional logging,
* progress monitoring.

The following components were introduced or adapted:

```text
entrypoint_with_notify.sh
notify_email.py
```

The Docker configuration was adapted accordingly.

---

## 3.10 K-Fold Cross-Validation for Drusen Fine-Tuning

Given the limited number of available Drusen cases (111 original images), a single hold-out train/valid/test split was considered insufficient to provide a robust estimate of test performance. A k-fold cross-validation procedure was therefore introduced for the fine-tuning stage.

### Dataset Splitting

A dedicated split generation script was added:

```text
dataset/splits/create_drusen_cv_splits.py
```

The script partitions the original Drusen images into k folds at the group level, so that augmented variants of the same original image are never split across folds. For each fold, one part is used as the test set, one as the validation set, and the remaining folds are used for training (including their augmented variants). Class balance and evaluation restricted to original, non-augmented images are preserved as in the existing single-split logic.

By default, this draws a fresh random non-drusen subsample independently per fold, so the resulting cross-validation is not restricted to the same image pool as the hold-out split. To allow a direct comparison against the hold-out split, a second script was added:

```text
dataset/splits/create_splits_scripts/create_drusen_cv_from_holdout.py
```

which reuses `create_drusen_cv_splits.py`'s grouping and partitioning logic, but restricts the non-drusen candidate pool to exactly the non-drusen images already used in the hold-out `drusen-train/valid/test.csv` split, so the reported cross-validation and the hold-out-split result are computed over the identical image pool. This is the script used to produce the `drusen-fold{i}-*.csv` files shipped in `dataset/splits/`.

### Fold-Aware Configuration

> The bash configuration and orchestration described in the rest of this section (and in Sections 3.11, 3.12, 4 and 4.1) has been replaced by one config file per experiment and `run.py` (Section 3.13). The behaviour — fold splits, per-fold training, checkpoint archiving, inference, aggregation — is unchanged; the text below documents how the archived results were originally produced.

The fine-tuning configuration (`fundus-unet.sh`) was extended with a configurable `FOLD` parameter. When set, it overrides `SPLIT_PREFIX` (selecting `drusen-fold{FOLD}` instead of the hold-out `drusen` split) and `CHECKPOINT_FOLDER` (pointing inference at the corresponding fold's archived checkpoint, under `cv/10-folds-holdout/fold{FOLD}/`). The default, non-CV single-split workflow remains unchanged when `FOLD` is unset. `PRETRAINED_CHECKPOINT` was also given a default value pointing at the Mogon Phase-1 checkpoint, so a single fine-tuning run no longer needs it to be set explicitly.

### Run Orchestration

To orchestrate the resulting k independent fine-tuning and inference runs, a new script was introduced:

```text
scripts/cross-validation/run_drusen_cv.sh
```

which, for each fold, runs fine-tuning followed by inference, and archives the fold's checkpoint out of the shared experiment folder before the next fold starts, so that subsequent folds do not overwrite previous results. Because the experiment folder and the archive location reside on separate Docker volumes, archiving is implemented as an idempotent move (clearing any pre-existing target first) rather than a plain rename, so it can be safely re-run after an interrupted attempt. A `START_FOLD` parameter additionally allows resuming a cross-validation run from a specific fold, so already-completed and archived folds are not repeated.

`inference.py` was extended to additionally write the evaluation results to a JSON file alongside the checkpoint used for the run, so they can be collected programmatically. A new aggregation script was introduced:

```text
results/general-scripts/aggregate_cv_results.py
```

which collects the per-fold test results and computes the mean and standard deviation across all folds, providing the final reported classification performance.

### Unattended Execution

Cross-validation runs unattended on the clinical workstation through the same notification wrapper as the normal single run:

```text
scripts/entrypoint_with_notify.sh
```

No separate cross-validation entrypoint exists: cross-validation is triggered directly through `scripts/run.sh` itself, so the wrapper's existing log capture, hourly progress e-mails, and final completion e-mail apply to a cross-validation run exactly as they do to a normal single run, without any dedicated script.

Every parameter needed to select and run a fold is declared as an overridable default (`"${VAR:-default}"`) rather than a fixed value, consistently across `scripts/run.sh`, `scripts/unet/fundus-unet.sh`, and the cross-validation orchestration scripts in `scripts/cross-validation/`. This includes, among others, `MODEL`, `FUNCTION`, `DATA`, `BACKBONE`/`VARIANT` (baseline classifier), `CROSS_VALIDATION`, `K_FOLDS`, `START_FOLD`, `PRETRAIN_CHECKPOINT` (pretrained finetuning CV), and `FOLD`/`DRUSEN_MODEL_DIR` (set internally per fold by the orchestration scripts). Deliberately, none of this is exposed through `docker-compose.yml` or `.env`: what a container run does is configured in exactly one place per concern — the corresponding default value is edited directly in `scripts/run.sh` (model/function/CV selection) or `scripts/unet/fundus-unet.sh` (UNet-specific settings) — rather than being spread across the compose file, `.env`, and ad-hoc `-e` flags. `docker-compose.yml`'s `environment:` section is reserved for host-specific configuration that is not an experiment choice: the mounted data/checkpoint paths and the e-mail notification credentials.

---

## 3.11 Cross-Validation for Training from Scratch and Unified CV Invocation

To assess whether Mogon Phase-1 pretraining meaningfully improves Drusen classification performance, a cross-validated training-from-scratch baseline was added, so it can be compared to the pretrained-and-finetuned CV results on the same folds rather than on a single split.

A dedicated orchestration script was introduced:

```text
scripts/cross-validation/run_drusen_scratch_cv.sh
```

which mirrors `run_drusen_cv.sh`, but calls `train.py` instead of `finetune.py` for each fold, without a pretrained checkpoint, and archives its checkpoints under a separate `drusen-unet-scratch` location so the two CV runs never share or overwrite each other's checkpoints. `scripts/unet/fundus-unet.sh` was extended with a `DRUSEN_MODEL_DIR` variable to control this archive location. While integrating this, it was discovered that `PRETRAINED_CHECKPOINT` was unconditionally re-exported to its default value in `fundus-unet.sh`, silently discarding an explicitly empty value set by a calling script; the assignment was changed from `"${VAR:-default}"` to `"${VAR-default}"`, which only substitutes the default when the variable is entirely unset.

To invoke the resulting three cross-validation variants (pretrained finetuning, training from scratch, baseline classifier) consistently, `scripts/run.sh` was extended with a `CROSS_VALIDATION` flag. When set to `1`, it dispatches to the matching orchestration script based on the selected `MODEL`/`FUNCTION` instead of running the normal single-run workflow; `CROSS_VALIDATION=0` (default) leaves the existing behaviour completely unchanged. Since each orchestration script itself calls `run.sh` again once per fold to perform the actual train/inference run, `CROSS_VALIDATION` is explicitly reset to `0` before dispatching, so this inherited-environment re-entry takes the normal single-run path instead of re-triggering the same orchestration script from fold 0 indefinitely.

---

## 3.12 Uncertainty Quantification for Drusen Classification

Favero et al. note that the diffusion classifier inherently produces an uncertainty estimate for each prediction. This uncertainty was not previously exposed by the codebase and was added to evaluate whether filtering out uncertain predictions improves accuracy on the remaining Drusen test data, reproducing the corresponding analysis from the paper.

`DiffusionClassifier.classify()` (`diffusion/diffusion_classifier.py`) was extended with a `return_uncertainty` option. When enabled, it additionally returns, per sample, the Bernoulli variance `p * (1 - p)` of the winning class's vote share over the N evaluations already tallied for majority voting — 0 for a unanimous vote, 0.25 for an evenly split one. `evaluate()` and `inference()` were extended with a matching `collect_uncertainty` option that records, per test sample, the true label, predicted class, correctness, and this uncertainty value; all other call sites were updated for the resulting additional return value, with no change in behaviour when the option is left disabled.

This is exposed as a `UNCERTAINTY_ESTIMATION` flag in `scripts/unet/fundus-unet.sh` (default `false`) and, when enabled, `inference.py` additionally writes a `uncertainty_predictions.json` file alongside the checkpoint's evaluation results. A new plotting script was added:

```text
results/general-plot-scripts/plot_uncertainty_filtering.py
```

which sorts test samples by decreasing uncertainty, progressively removes the most uncertain ones, and recomputes accuracy on the remaining data at each step, reproducing the "removed data vs. accuracy" plot of Favero et al. (Now part of `results/make_figures.py`, Section 3.14.)

---

## 3.13 One Configuration File per Experiment

For the publication, every experiment had to be identifiable and reproducible from one place. Previously, what a run did was the combination of default values edited in `scripts/run.sh` and `scripts/unet/fundus-unet.sh` (or `scripts/baseline-classifier/fundus-classifier.sh`), `${VAR:-default}` values inherited from the cross-validation scripts, and manual edits for variations (e.g. `EVALUATION_PER_STAGE`, `CFG_W`, `SAMPLING_STEPS`, `FROM_T`). This was replaced by one YAML file per experiment and a single launcher:

```text
configs/base/unet.yaml, configs/base/baseline.yaml    shared parameters
configs/unet-finetuned/*.yaml                         fine-tuned diffusion classifier (hold-out, CV, N sweep, uncertainty, counterfactuals)
configs/unet-scratch/*.yaml                           diffusion classifier from scratch (hold-out, CV)
configs/baseline-resnet50/*.yaml                      ResNet50 baseline (hold-out, CV)
configs/README.md                                     format, list of experiments, checkpoint layout
run.py                                                launcher: python run.py configs/<experiment>.yaml
scripts/check_configs_against_logs.py                 consistency check against the archived training logs
```

**No change to the experiments.** The training, fine-tuning, inference and explanation scripts in `experiments/` and all model code are untouched; they still receive their parameters as the `CONFIG` JSON environment variable. `run.py` builds this `CONFIG` from the config file and starts each script with the same `accelerate launch` call as before. When the change was made, the `CONFIG` of all 104 script calls of all experiments, folds and sweeps was compared with what the former bash pipeline produced: all parameters were identical except the checkpoint paths and one deliberate exception — the from-scratch hold-out run is configured with the 700 epochs it was actually trained with (recorded in its log), while the bash default had since been changed to 500. `scripts/check_configs_against_logs.py` additionally compares the configs with the configurations printed in all 24 archived training logs (0 mismatches).

**What `run.py` adds around the unchanged scripts:**

* every experiment declares its steps in order (e.g. `finetune` → `inference_n51`); cross-validation configs run them once per fold and then aggregate with `results/general-scripts/aggregate_cv_results.py`, as the former `scripts/cross-validation/*.sh` did;
* after each step, outputs are moved from the experiment folder to the experiment's own output directory (`collect:`), as the CV scripts already did for checkpoints — now also for hold-out runs, training images and counterfactual images, so experiments never overwrite each other;
* sweeps that used to require editing a script between runs (N ∈ {1, …, 501}; seven sampling-steps/cfg_w/from_t combinations) are explicit steps of one config each;
* `--dry-run` prints the complete `CONFIG` of every step without running anything; `--steps`, `--start-fold`/`--folds` and `--set` replace the former `FUNCTION`, `START_FOLD` and ad-hoc variable edits;
* before each step, the git commit, the config file and the full `CONFIG` are appended to `run_manifest.jsonl` in the output directory.

**Checkpoint layout.** The output folders had grown inconsistent names (e.g. `drusen-unet/new-finetune`, `drusen-unet/new-run/finetuning/cv/10-folds-holdout`, `drusen-unet/new-from-scratch`, `fundus-classifier/cv`). They were moved into one tree per experiment: `${CHECKPOINT_ROOT}/{unet-finetuned,unet-scratch}/{holdout,cv/10-folds-holdout/fold<i>}`, `${CHECKPOINT_ROOT}/baseline-resnet50/{holdout,cv/10-fold-hold-out/fold<i>}` and `${CHECKPOINT_ROOT}/pretrain-mogon/best_checkpoint`. The CV folder names of the reported runs were kept; an earlier, unreported UNet CV (`cv/10-folds`) was deleted. `configs/README.md` lists old and new paths. Paths are not part of the model or training configuration.

**Docker.** `docker-compose.yml` now passes `DATA_ROOT`, `CHECKPOINT_ROOT` and the experiment to run (`EXPERIMENT`, optional `RUN_ARGS`) into the container; `scripts/entrypoint_with_notify.sh` runs `python run.py "$EXPERIMENT"` with the same log capture and e-mail notifications as before.

**Removed** (still available in the git history): `scripts/unet/fundus-unet.sh`, `scripts/baseline-classifier/fundus-classifier.sh`, `scripts/cross-validation/run_drusen_cv.sh`, `run_drusen_scratch_cv.sh`, `run_baseline_cv.sh`. `scripts/run.sh` was restored to its upstream version (plus a note) and is only used for the original CheXpert/ISIC experiments of Favero et al.

**Recorded while comparing with the logs.** The `${VAR-default}` fix for `PRETRAINED_CHECKPOINT` described in Section 3.11 was no longer present in `fundus-unet.sh` (`${VAR:-default}` again), so the from-scratch runs recorded the default pretrained path in their `CONFIG`. This had no effect, because `train.py` never reads `pretrained_checkpoint`; the from-scratch configs now set it to `""`. Further notes on the archived logs are in `results/RESULTS.md`.


---

## 3.14 Figures Generated from the Archived Results

The figures in `results/` used to be made by plot scripts (`results/general-plot-scripts/*.py` and adapted copies in each `plots/` folder) into which the plotted values — training loss per epoch, validation metrics per evaluation epoch, per-fold CV curves — had been copied from the training logs by hand, and whose input/output paths no longer matched the `results/` layout. They were replaced by:

```text
results/make_figures.py        list of all figures (input file -> output file); python results/make_figures.py regenerates all
results/plotting/data.py       reads training logs (train_loss, validation metrics, CV folds) and result JSONs
results/plotting/figures.py    plot functions, same visual style as the former scripts
```

Every value that had been copied by hand was compared with the value read from the log (all metrics and the loss of both hold-out runs, accuracy and F1 of all 10 CV folds): all identical, so the archived figures were correct. The figures were regenerated in place; the only visible change is that the last evaluation point is drawn at its actual epoch (499/699 instead of 500/700). Of the former colour-bar script, only the legend without numbers was kept (`inference_images/difference_colorbar.png`): `explain.py` scales each "Difference" panel to its own range (the fixed-scale variant had been reverted), so a colour bar with absolute values would not match the archived images. `results/RESULTS.md` lists each figure with its data and documents which counterfactual setting the thesis shows (cfg_w 7.5, from_t 0.3).

---

## 3.15 Removal of the Unused Clinic Pretraining Split

An early attempt at Phase-1 pretraining on the clinical PC used the private non-Drusen images (`split_prefix: pretrain`, 4,357 / 242 / 242 images from `create_pretrain_split.py`, 90/5/5). Its four runs were stopped after 25–100 of 500 epochs because of hardware limits (logs `training01–04.log`, removed from the repository in July 2026), and no checkpoint of them was used. The pretraining used in the thesis is the MOGON run on public images (`pretrain-mogon`, Section 2.4, on the `drusen-mogon` branch). The split CSVs `pretrain-{train,valid,test}.csv` and `create_pretrain_split.py` were therefore removed, so that the only pretraining split mentioned on this branch is the one that was used. The `split_prefix == "pretrain"` check in `experiments/fundus-unet/train.py` was left unchanged; no experiment on this branch triggers it.

---

## 3.16 Documentation of Seeds and Determinism

The README previously only stated that every run uses `seed: 42`. The Reproducibility section now states what the seed covers: splits and offline augmentation are exactly reproducible; every training, fine-tuning, baseline and evaluation script seeds Python, NumPy and PyTorch via `accelerate.utils.set_seed`; training is not bit-for-bit reproducible on the GPU (non-deterministic default kernels, fp16 mixed precision), while evaluating a given checkpoint repeats its results on the same hardware and software (verified later by re-running all evaluations, Section 3.18). No code was changed; in particular no deterministic GPU mode was added, because the reported runs were made without it.

---

## 3.17 Removal of the CheXpert Comparison Images

`experiments/chexpert-unet/inference_images/` contained 50 images (`active/`, `inactive/`) from an early CheXpert inference/explanation run made in June 2026 as a sanity check of the original framework. They were not part of the original repository, are not used in the thesis or paper, and are derived from CheXpert images, whose data use agreement restricts redistribution. They were removed; the CheXpert code itself is unchanged upstream code.

---

## 3.18 Per-Image Prediction Tables

Until now, only aggregated metrics were stored per evaluation (`inference_result.json`, and for the hold-out uncertainty run label, prediction and uncertainty without the image name). Per-image analyses — paired comparisons between the models on the same images, bootstrap confidence intervals, pooled ROC curves over all folds, uncertainty analyses on the whole cross-validation, patient-level evaluation — need one row per image.

* `DiffusionClassifier.classify()` can additionally return the votes per class (`return_votes`), and `evaluate()` records label, predicted class, positive-class score and votes of every classified image (`per_image_predictions`). `Classifier.evaluate()` (ResNet50) records label, predicted class and softmax score. Both values were computed before and are now kept; no random numbers are added, so predictions and metrics are unchanged. This was tested by running the old and new `evaluate()` with the same seed on synthetic data (identical predictions, scores, metric inputs and uncertainty JSON for N = 1, 7, 51).
* `utils/predictions.py` writes them as `predictions.csv` next to `inference_result.json`, adding image name, patient id (`patient_key()` of the split script) and fold from the split CSV; each label is checked against the CSV.
* The configs copy the table to `predictions_n{N}.csv`; the `aggregate` step (new key `predictions`) joins the folds into `cv_predictions_*.csv` and checks that every image occurs once and all folds used the same N. Folds evaluated before this change are skipped with a note.
* The tables contain clinic file names and patient keys and are excluded from the repository (`.gitignore`).

For the archived runs, the tables were created by re-running only the inference steps with the existing checkpoints (commands in `configs/README.md`). All 16 compared results — the three cross-validations, every hold-out run including the sampling sweep, and the per-image uncertainties — were identical to the archived results, AUC included. This also verifies that evaluating a checkpoint is reproducible (Section 3.16), which had only been expected until then.

---

## 3.19 Pooled Evaluation of the Cross-Validations

Preparation of the additional paper experiments (corner test of the augmentation, pooled metrics with confidence intervals, operating points, calibration, uncertainty):

* `predictions.csv` additionally contains the mean reconstruction error per class (diffusion) or the logits (ResNet50), because the softmax score can saturate at 0 or 1. With `save_draws`, the error and timestep of every single evaluation are stored, so one run with N=501 also gives the results for smaller N.
* The inference scripts can evaluate the validation split (`eval_split`) or an own image list (`eval_csv`) and write to a separate folder (`result_dir`). Without these parameters they behave as before.
* `configs/evaluation/` evaluates the existing fold checkpoints; `results/general-scripts/evaluate_predictions.py` and `evaluate_corner_test.py` analyse the tables; `dataset/make_corner_test.py` creates the images of the corner test.
* No prediction changes: old and new evaluation code were run with the same seed on synthetic data (diffusion with N = 1, 7, 51 and the baseline classifier); classes, scores, votes, metrics and, for the diffusion classifier, the state of the random generator afterwards are identical.

---

## 3.20 Augmentation of the Non-Drusen Training Images

In the original folds, 9 of 10 Drusen training images are augmented (rotation with black corners, scaling, colour, elastic deformation), but no non-Drusen image is, so a model can take traces of the augmentation as a sign of Drusen. To test this, both classes can now be trained with the same share of augmented images:

* `create_drusen_negaug_splits.py` writes the splits `drusen-negaug-fold{i}`: 90% of the non-Drusen training images are replaced by one augmented version; they are not multiplied, so the class balance is unchanged. Validation and test images are identical to `drusen-fold{i}`.
* In folds 5 and 6, one non-Drusen training image is left out, because the Drusen image of the same patient (according to the file name) is in the validation set of fold 5 and in the test set of fold 6. The other folds contain the same images as before.
* `dataset/augment_non_drusen.py` creates the images with the unchanged `augment()` of `augment_drusen.py`.
* `configs/{unet-finetuned,baseline-resnet50}/cv_negaug.yaml` differ from `cv.yaml` only in the split and the output paths. The original splits, configs and results are unchanged.

---

## 3.21 Results with Both Classes Augmented

The trainings and evaluations of Sections 3.19 and 3.20 were run on the clinical PC; results and interpretation are in `results/RESULTS.md`, files in `results/cv-evaluation/` and the `cv_results_negaug/` folders.

* The original models depend on traces of the augmentation (ResNet50: black corners as a sign of Drusen; diffusion: mainly rotated images are called Drusen). Adding only the corners changed 75% (ResNet50) and 45% (diffusion) of the non-Drusen test images from "no Drusen" to "Drusen". With both classes augmented it is 1% and 7%.
* On the unmodified test images, no difference in accuracy or AUC between original and new models is demonstrated, nor between the new diffusion classifier and the new ResNet50.
* `scripts/check_configs_against_logs.py` now also checks the 20 new training runs.

---

# 4. Baseline Classifier

A separate discriminative baseline pipeline was implemented to provide a comparison with the diffusion-based classifier.

The baseline implementation is maintained separately from the diffusion-based UNet pipeline, in both branches, but runned on the Clinical Environment.

A dedicated fundus classifier configuration was created and adapted from the existing classifier implementation:

```text
scripts/baseline-classifier/fundus-classifier.sh
```

The baseline pipeline, was extended to:

```text
experiments/fudus-classifier/
```

Containing:

* train.py,
* inference.p,

both adapted from the scripts in `isic-classifier`, with modifications containing:

* dataloader adaption,
* configurable dataset split prefixes,
* AUC evaluation,
* fix of the AUC metric receiving hard predictions instead of continuous scores.

A ResNet50-based baseline using ImageNet-pretrained weights was evaluated with this setting.

## 4.1 K-Fold Cross-Validation for the Baseline Classifier

To allow a like-for-like comparison with the diffusion classifier's cross-validated performance, the k-fold cross-validation procedure was extended to the baseline classifier, reusing the same 10 fold splits (Section 3.10), including their hold-out-restricted non-drusen pool.

Unlike the diffusion classifier, the baseline has no separate pretraining and fine-tuning stages: each fold trains directly from ImageNet-pretrained weights, so no shared pretrain checkpoint needs to be passed between folds.

`scripts/baseline-classifier/fundus-classifier.sh` was extended with the same `FOLD`-aware override of `SPLIT_PREFIX` and `CHECKPOINT_FOLDER` introduced for the diffusion classifier. `experiments/fundus-classifier/inference.py` was extended to additionally write its evaluation results to a JSON file alongside the checkpoint used for the run, matching the diffusion classifier's inference output.

A dedicated orchestration script was introduced:

```text
scripts/cross-validation/run_baseline_cv.sh
```

which, for each fold, trains the baseline from scratch and runs inference on the held-out test split, archiving the fold's checkpoint out of the shared experiment folder before the next fold starts, using the same idempotent-move pattern as `run_drusen_cv.sh`. Since the baseline's checkpoint directories are named after the selected backbone variant (`checkpoint_<variant>` / `best_checkpoint_<variant>`) rather than the diffusion classifier's fixed `checkpoints` / `best_checkpoint`, the existing aggregation script was extended with a `--checkpoint-subdir` option so it can locate and aggregate either classifier's fold results:

```text
results/general-scripts/aggregate_cv_results.py
```

---

# 5. Branch Relationship

The two branches represent different stages of the overall experimental pipeline.

The intended workflow is:

```text
                 Original Favero et al. Framework
                              │
                              ▼
                  Common Fundus Adaptations
                              │
                 ┌────────────┴────────────┐
                 │                         │
                 ▼                         ▼
          MOGON Branch              Clinical PC Branch
          Python 3.12.3             Python 3.11.11
          No Docker                 Docker environment
          HPC / SLURM               Local GPU workstation
                 │                         │
                 ▼                         │
      Large-scale unconditioned            │
      fundus pretraining                   │
                 │                         │
                 └─────── Checkpoint ──────┘
                              │
                              ▼
                    Drusen Fine-Tuning
                              │
                              ▼
                    ODD Classification
```

The MOGON branch and Clinical PC branch should therefore not be interpreted as two independent implementations of the complete framework.

Instead, they represent **two consecutive stages of the experimental workflow**:

1. **MOGON:** large-scale pretraining of the diffusion model on unconditioned fundus images.
2. **Clinical PC:** transfer of the pretrained model and fine-tuning on the clinical Drusen dataset.

The different Python versions, dependency configurations, and execution environments are intentional and are documented separately to ensure reproducibility.

---

# 6. Summary of Environment-Specific Modifications

| Component             | MOGON Branch                      | Clinical PC Branch                |
| --------------------- | --------------------------------- | --------------------------------- |
| Purpose               | Large-scale pretraining           | Drusen fine-tuning                |
| Environment           | MOGON HPC                         | Local clinical workstation        |
| Execution             | SLURM job scripts                 | Docker Compose                    |
| Docker                | No                                | Yes                               |
| Python                | 3.12.3                            | 3.11.11                           |
| Dataset               | Large-scale public fundus dataset | Clinical non-drusen + Drusen dataset |
| Training data         | ~400,000 fundus images            | 920 non-drusen + 920 Drusen images   |
| Training strategy     | unconditioned pretraining         | Fine-tuning of pretrained model   |
| Batch size            | 128                               | 16                                |
| Gradient accumulation | 1                                 | 8                                 |
| Effective batch size  | ~128                              | ~128                              |
| Checkpoint selection  | Validation loss                   | Classification metric             |
| Main objective        | Learn fundus image representation | Adapt to ODD classification       |
| Hardware adaptation   | HPC / GPU memory                  | Local GPU memory                  |
| Dataset staging       | MOGON local scratch               | Local filesystem / Docker volume  |
| Notifications         | HPC/job monitoring                | Docker-based notification scripts |

---

# 7. Overview of Changes Relative to the Original Framework

The following modifications distinguish the adapted implementation from the original Favero et al. framework:

1. Adaptation of the original framework to fundus image classification, including the creation of a dedicated fundus dataset loader.
2. Creation of a dedicated fundus UNet experiment pipeline for training, fine-tuning, inference, and explanation, together with the corresponding execution scripts and configuration handling.
3. Addition of AUC as an evaluation metric and extension of the diffusion classifier to provide the continuous prediction scores required for its calculation.
4. Extension of fine-tuning with checkpoint resumption from either the latest or a user-specified checkpoint.
5. Addition of evaluation and visualization utilities for metric and loss plotting and for analyzing classification accuracy as a function of the number of diffusion classification steps.
6. Introduction of configurable dataset split prefixes, including automatic selection of the corresponding checkpoint-selection strategy based on the selected split.
7. Extension of the diffusion classifier to support large-scale single-class fundus pretraining, including epoch-level training- and validation-loss calculation, skipping of unnecessary classification passes, and validation-loss-based checkpoint selection.
8. Creation of a separate MOGON HPC execution environment and Git branch using Python 3.12.3.
9. Introduction of MOGON-specific SLURM job execution and local-scratch dataset staging.
10. Creation of a large-scale pretraining dataset from publicly available fundus datasets and introduction of the corresponding unconditioned fundus pretraining stage.
11. Creation of a separate Clinical PC execution environment and Git branch for Drusen-specific experiments.
12. Introduction of a Docker-based Clinical PC execution environment using Python 3.11.11.
13. Introduction of Drusen-specific dataset preparation, augmentation, and splitting, including patient-level grouping to prevent images from the same patient from being distributed across different splits.
14. Introduction of the two-stage training strategy in which the MOGON-pretrained fundus model is fine-tuned on the clinical Drusen dataset.
15. Introduction of a training-from-scratch strategy on the same Drusen dataset as a direct comparison with the two-stage pretrained-and-finetuned approach.
16. Adaptation of the fine-tuning and from-scratch training configurations to the smaller clinical dataset and available GPU memory, including batch-size and gradient-accumulation adjustments and corresponding EMA handling.
17. Introduction of Drusen-specific F1-based checkpoint selection and checkpoint organization for classification experiments.
18. Addition of monitoring and notification functionality for unattended training on the Clinical PC.
19. Introduction of k-fold cross-validation for Drusen fine-tuning, including patient-aware fold generation, fold-aware configuration, run orchestration, checkpoint archiving, unattended execution, and automated result aggregation.
20. Generalization of environment-variable handling across the execution scripts to support externally configured and orchestrated runs without values being overwritten by fixed defaults.
21. Introduction of cross-validated training-from-scratch experiments on the same folds as pretrained fine-tuning, together with a unified `CROSS_VALIDATION` mechanism for invoking the different cross-validation workflows.
22. Addition of per-sample uncertainty quantification based on the Bernoulli variance of the majority-voting vote share, together with uncertainty-based filtering analysis and visualization.
23. Introduction of a separate discriminative baseline pipeline for comparison with the diffusion-based classifier, including a ResNet50 baseline initialized with ImageNet-pretrained weights.
24. Extension of the k-fold cross-validation procedure to the discriminative baseline, reusing the diffusion classifier's fold splits and generalized result-aggregation infrastructure.
25. Replacement of the bash-based experiment configuration and orchestration by one YAML config file per experiment and a single launcher (`run.py`), verified to reproduce the configuration of every archived run, together with a unified checkpoint layout and per-run manifests.
26. Generation of all result figures directly from the archived logs and result files (`results/make_figures.py`) instead of hand-copied values.

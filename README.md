# Ophthalmic Diffusion Classifier

**Author:** Maximilian Paul
**Institution:** Johannes Gutenberg University Mainz
**Context:** Bachelor's thesis — *Exploring Generative AI Models for Ophthalmic Disease Classification: A Conditional Diffusion Classifier for Optic Disc Drusen*

This repository extends the official implementation of

> **Conditional Diffusion Models are Medical Image Classifiers that Provide Explainability and Uncertainty for Free** (MIDL 2025)
> Gian Favero\*, Parham Saremi\*, Emily Kaczmarek, Brennan Nichyporuk, Tal Arbel
> Original repository: https://github.com/faverogian/med-diffusion-classifier

for **Optic Disc Drusen (ODD) classification on fundus images**, using a conditional diffusion model as a classifier (via reconstruction error, following the original framework) and comparing it against a discriminative ResNet50 baseline.

The original Favero et al. README is preserved unmodified at the bottom of this file. Everything above it is specific to this thesis.

---

## What this project adds

Starting from the original two-dataset (CheXpert/ISIC) framework, this thesis:

- **Adapts the pipeline to fundus images** and introduces a two-stage training strategy: large-scale unconditioned pretraining on public fundus images, followed by fine-tuning on a private, clinically-sourced Optic Disc Drusen dataset.
- **Designs a label-preserving offline augmentation strategy** for the scarce Drusen class, together with patient-level split safeguards across all dataset-splitting scripts to prevent leakage between train/valid/test.
- **Compares fine-tuning against training from scratch** directly on the Drusen data, to assess whether the pretraining stage is actually beneficial for this task.
- **Applies and extends the existing ResNet50 discriminative baseline** to the fundus/drusen task for a like-for-like comparison with the diffusion classifier
- **Introduces k-fold cross-validation** for all three of the above (finetuned, from-scratch, baseline) to address the small size of the private Drusen dataset, as a single train/valid/test split might not provide a fully robust performance estimate.
- **Adds an uncertainty quantification analysis**: the diffusion classifier's Monte Carlo majority vote is used to derive a per-sample uncertainty estimate, and accuracy is reported as a function of how much of the most uncertain data is filtered out — reproducing an analysis from Favero et al. on this new task.
- **Adds an AUC metric** and continuous-score support throughout the classification pipeline.
- **Provides a fully Dockerized, reproducible execution environment** for the clinical workstation, including unattended (detached) execution with e-mail progress notifications.
- **Defines every experiment as one config file** (`configs/`), started with a single `python run.py <config>` command and verified against the configurations recorded in the archived result logs.
- **Splits the work across two Git branches** for two different compute environments (see below), since large-scale pretraining and clinical fine-tuning happened on different infrastructure with different constraints.

Every one of these changes is documented in detail — see [Documentation map](#documentation-map) below for where.

---

## Repository & branch structure

The `main` branch is an unmodified fork of the original Favero et al. framework, preserved as a reference point for what was changed. The thesis workflow itself spans two environments, tracked as two additional branches:

```text
              Original Favero et al. Framework
                            │
                            ▼
                Common Fundus Adaptations
                            │
               ┌────────────┴────────────┐
               ▼                         ▼
        `drusen-mogon` branch      `drusen` branch
        MOGON HPC, SLURM           Clinical PC, Docker
        Large-scale unconditioned  Fine-tuning / from-scratch
        fundus pretraining         training on Drusen data,
               │                   cross-validation, baseline,
               │                   uncertainty analysis
               └────────── checkpoint ─────┘
                              │
                              ▼
                    Drusen Fine-Tuning
                              │
                              ▼
                    ODD Classification
```

These are **not** two independent copies of the framework — they are two consecutive stages of one pipeline, kept on separate branches because they use different Python versions, dependencies, and execution environments (no Docker on the HPC side; SLURM job scripts instead of `docker compose`). See [CHANGELOG.md, Section 5](CHANGELOG.md#5-branch-relationship) for the full rationale.

**If you are trying to reproduce the thesis results, you want the `drusen` branch** — it contains everything needed to fine-tune the (already-pretrained) diffusion model, train it from scratch for comparison, train the baseline, run cross-validation for all three, and reproduce the uncertainty analysis and the counterfactuals — each as one config file in [`configs/`](configs/README.md), run in Docker. **To reproduce the Phase-1 pretraining itself, use the `drusen-mogon` branch**; the key facts of that run and how to start it are summarised in [configs/README.md](configs/README.md#phase-1-pretraining--on-the-drusen-mogon-branch).

---

## Model Checkpoints

The model checkpoints underlying the hold-out results reported in the thesis
(pretrained, fine-tuned, from-scratch, and ResNet50 baseline) are hosted
separately due to their file size.

Access to the checkpoints is provided via Google Drive:
**[Model Checkpoints](https://drive.google.com/drive/folders/1PqefvYJNePQY6H5P_XEfv-k1EdAoyMdY?usp=sharing)**

Where to unpack each archive so the experiment configs find it is listed in [configs/README.md, Section 4](configs/README.md#4-checkpoint-layout).

---

## Documentation map

Each concern has exactly one authoritative document:

| Document | Covers |
|---|---|
| **README.md** (this file) | High-level overview, what the project does, where to find everything else |
| [**configs/README.md**](configs/README.md) | Every experiment as one config file: list of experiments and the results they produced, config format, `run.py` options, checkpoint layout, verification against the result logs |
| [**DOCKER.md**](DOCKER.md) | Setup of the Docker environment on the clinical PC and how to start an experiment in it (detached, with e-mail notifications) |
| [**CHANGELOG.md**](CHANGELOG.md) | Exhaustive, line-by-line record of every modification relative to the original Favero et al. framework, organized by branch/topic — the primary reference for *what was changed and why* |
| [**dataset/splits/SPLITS.md**](dataset/splits/SPLITS.md) | What each dataset split CSV contains, how it was generated, and which script produced it |
| [**results/RESULTS.md**](results/RESULTS.md) | Layout of the `results/` directory: logs, plots, and metrics for every experiment, and which config produced each of them |

**If you only read one other document, read `configs/README.md`** — it is the practical entry point for running and reproducing any experiment.

---

## Running an experiment

Every experiment is **one YAML file in [`configs/`](configs/README.md)** and is started with **one command**:

```bash
python run.py configs/unet-finetuned/cv.yaml             # run it
python run.py configs/unet-finetuned/cv.yaml --dry-run   # show every step's full configuration, run nothing
```

The config contains all parameters of the experiment (shared values come from `configs/base/`), its steps (e.g. fine-tune → evaluate, per fold for cross-validation) and where its outputs go. `run.py` passes them to the unchanged training/inference scripts in `experiments/`.

| Experiment | Config | Results |
|---|---|---|
| Diffusion classifier, fine-tuned from MOGON pretraining — 10-fold CV (N=51 / N=501) | `unet-finetuned/cv.yaml`, `unet-finetuned/cv_eval_n501.yaml` | `results/fundus-unet/finetuned-model/cv_results/` |
| Diffusion classifier, from scratch — 10-fold CV (N=51 / N=501) | `unet-scratch/cv.yaml`, `unet-scratch/cv_eval_n501.yaml` | `results/fundus-unet/training-from-scratch/cv_results/` |
| ResNet50 baseline — 10-fold CV | `baseline-resnet50/cv.yaml` | `results/fundus-classifier/res-net-50/cv_results/` |
| Both classes augmented: fine-tuned diffusion and ResNet50 — 10-fold CV, corner test | `unet-finetuned/cv_negaug.yaml`, `baseline-resnet50/cv_negaug.yaml`, `evaluation/*.yaml` | `results/cv-evaluation/`, `…/cv_results_negaug/` |
| Fine-tuned / from-scratch / ResNet50 — hold-out split | `unet-finetuned/holdout.yaml`, `unet-scratch/holdout.yaml`, `baseline-resnet50/holdout.yaml` | `…/hold_out_results/` |
| Accuracy vs. number of Monte-Carlo evaluations N | `unet-finetuned/holdout_sampling_sweep.yaml` | `results/fundus-unet/finetuned-model/hold_out_results/` |
| Uncertainty estimation | `unet-finetuned/holdout_uncertainty.yaml` | `…/hold_out_results/uncertainty_results_n501/` |
| Counterfactual explanations | `unet-finetuned/holdout_explain.yaml` | `…/hold_out_results/inference_images/` |

The full list with steps, the order to run them in, the checkpoint layout and the published checkpoints is in [configs/README.md](configs/README.md).

On the clinical PC everything runs in Docker ([DOCKER.md](DOCKER.md)):

```bash
docker compose build                                                  # once
EXPERIMENT=configs/unet-finetuned/cv.yaml docker compose up -d        # detached, with e-mail notifications
docker compose logs -f                                                # follow progress
```

---

## Reproducibility

- **One config per experiment**: all parameters of a run are in its file in [`configs/`](configs/README.md); nothing is configured by editing scripts or environment variables (apart from machine-specific paths and tracking credentials). Each run writes a manifest (`run_manifest.jsonl`) with the git commit and the exact configuration of every step next to its checkpoints.
- **Configs verified against the archived runs**: the configuration printed in every training log in `results/` is identical to what the matching config produces — `python scripts/check_configs_against_logs.py` checks this (see [configs/README.md](configs/README.md#verification)).
- **Figures generated from the archived results**: `python results/make_figures.py` regenerates every figure in `results/` directly from the training logs and result files next to it — no plotted value is typed in by hand (see [results/RESULTS.md](results/RESULTS.md#figures)).
- **Environment**: pinned via Docker (`Dockerfile`, `docker-compose.yml`) — Python 3.11.11, CUDA 12.4, all dependencies in `requirements.txt`. No manual environment setup is needed on the clinical PC; see [DOCKER.md](DOCKER.md).
- **Data & checkpoints stay local**: mounted as Docker volumes, never copied into the image — see [DOCKER.md, Section 6](DOCKER.md#6-notes).
- **Fixed seed**: every run uses `seed: 42` (set in `configs/base/`, confirmed for every archived run by the config check). What this covers, step by step:
  - *Dataset splits and offline augmentation* — seeded (`--seed 42` in the split scripts and in `dataset/augment_drusen.py`) and computed on the CPU: re-running them on the same input gives identical CSVs and images.
  - *Training, fine-tuning, baseline* — every script calls `accelerate.utils.set_seed(seed)`, which seeds Python, NumPy and PyTorch (CPU and CUDA); data shuffling, diffusion noise and timesteps, and the condition dropout all draw from these generators. Data loading adds no randomness (images are only resized and normalised; augmentation happened offline). Training is nevertheless **not bit-for-bit reproducible**: PyTorch's default GPU kernels (in particular in the backward pass) are not deterministic and the runs use fp16 mixed precision, so small numerical differences accumulate over hundreds of epochs. Re-training with the same config gives a comparable, not an identical, model. Deterministic GPU mode (`torch.use_deterministic_algorithms`) was not used, because the reported runs were made without it. The spread over the 10 cross-validation folds (mean ± SD) indicates how much results vary between training runs.
  - *Evaluation (classification, uncertainty, counterfactuals)* — seeded the same way; the Monte-Carlo noise of the N evaluations per class is drawn from the seeded generator in a fixed order (the test loader does not shuffle). With the same checkpoint, the same N and the same hardware/software, an evaluation repeats its results exactly. **This was verified** in December 2026 by re-running every evaluation of the archived checkpoints on the clinical PC: the metrics of all 10 folds of the three cross-validations (N=51 and N=501 for the diffusion classifier, ResNet50), of all hold-out runs (including N = 1 … 501 of the sampling sweep) and the per-image uncertainties are identical to the archived results in `results/`, AUC included. The reported test numbers can therefore be recomputed from the published checkpoints. Different GPUs or library versions may change individual scores slightly.
- **Deterministic splits**: all dataset splits (hold-out split and 10-fold cross-validation) are generated by versioned scripts in `dataset/splits/`, documented in [SPLITS.md](dataset/splits/SPLITS.md) — re-running a split script with the same input reproduces the same CSVs.
- **Cross-validation everywhere it matters**: fine-tuning, from-scratch training, and the baseline are all evaluated via the same 10-fold procedure over the hold-out split's exact image pool, reported as mean ± standard deviation rather than a single train/valid/test split, given the small size of the private Drusen dataset (111 original images).

---

## License

This project is licensed under the MIT License (see [LICENSE](LICENSE)), inherited from the original Favero et al. repository.

## Citation

If you use this code, please cite the original paper this work builds on:

```bibtex
@misc{favero2025conditionaldiffusionmodelsmedical,
      title={Conditional Diffusion Models are Medical Image Classifiers that Provide Explainability and Uncertainty for Free},
      author={Gian Mario Favero and Parham Saremi and Emily Kaczmarek and Brennan Nichyporuk and Tal Arbel},
      year={2025},
      eprint={2502.03687},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2502.03687},
}
```

---
The original Favero et al. README is preserved unmodified below.

# **Medical Diffusion Classifier: Official PyTorch Implementation**  

**Venue**: MIDL 2025  
**Paper**: Conditional Diffusion Models are Medical Image Classifiers that Provide Explainability and Uncertainty for Free  
**Authors:**  Gian Favero\*, Parham Saremi\*, Emily Kaczmarek, Brennan Nichyporuk, Tal Arbel  
**Institution(s):**  Mila - Quebec AI Institute, McGill University

<p align="center">
<a href="https://arxiv.org/abs/2502.03687" alt="arXiv">
    <img src="https://img.shields.io/badge/arXiv-2410.05203-b31b1b.svg?style=flat" /></a>
<a href="https://faverogian.github.io/med-diffusion-classifier.github.io/" alt="webpage">
    <img src="https://img.shields.io/badge/Webpage-darkviolet" /></a>
<img src="https://img.shields.io/github/license/faverogian/med-diffusion-classifier" />
<img src="https://views.whatilearened.today/views/github/faverogian/med-diffusion-classifier.svg" />
  
<p align="center">
<picture>
  <img src="https://faverogian.github.io/med-diffusion-classifier.github.io/static/images/architecture.png">
</picture>
</p>

## Requirements

* Use Linux (recommended) for best performance, compatibility, and reproducibility.
* All testing, training, inference completed with A100 NVIDIA GPUs (single or multiple).
* 64-bit Python 3.10 and PyTorch 2.6. See https://pytorch.org for PyTorch install instructions.
* Python virtual environment (recommended) to manage libraries, packages for this repository.

## Getting Started

First, clone this repository.

### Installing Packages

Required packages are provided in the `requirements.txt` file and can be installed using the following command:

```bash
pip install -r requirements.txt
```

FlashAttention can be installed for faster inference time (especially for DiT models). The wheel file can be downloaded from [FlashAttention GitHub](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.7.4.post1). We used `flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl` for our CUDA and Torch version. After downloading the wheel file, install it with:

```bash
wget https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

pip install flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```

### Data Preparation

We use the CheXpert and ISIC datasets in our paper. Our train/validation/test CSV files for both datasets are in the `splits` folder.

### Downloading Model Weights

All trained models can be downloaded from [this link](https://drive.google.com/drive/folders/1x7CKrbS8pxS45EXzpUKhpusBYCLgH82Y?usp=drive_link). Alternatively, use the following command with `gdown`:

```bash
gdown --folder 1x7CKrbS8pxS45EXzpUKhpusBYCLgH82Y
```

### Configuration

Before using the models, modify the `scripts/run.sh` file:

- `PROJECT_ROOT`: Absolute path to the root directory of the diffusion-classifier repository.
- `DATA_ROOT`: Absolute path to the data directory containing `isic_mel_balanced/`, `chexpert/`, and `sd_isic_chexpert/` folders.
- `INFERENCE_CHECKPOINT_FOLDER`: Absolute path to the directory where the downloaded model weights are stored.

If you want to use CometML for experiment tracking, set the COMET variables in `run.sh`. Additionally, you must set `USE_COMET=1` to enable tracking.

All training/inference hyperparameters are defined in their corresponding bash scripts. For example, the CheXpert-UNet hyperparameters are specified in `scripts/unet/chexpert-unet.sh`.

Below, we describe various use cases that are easily achievable with simple customizations to our code. In any case, launching the desired experiment is done via `bash scripts/run.sh` from the parent folder of the repository.

## Using Pre-Trained Models

Scripts to run inference with all models are provided in the `scripts` folder. However to launch each script you only have to modify the `run.sh` file to select which model and data you want to run. For instance, to run the UNet model's inference on the CheXpert dataset, you'll need to set `MODEL=unet`, `DATA=chexpert`, `FUNCTION=inference`. 

### Baselines

Baseline classifiers for both datasets can be evaluated using scripts in `scripts/run.sh`. You can change the `VARIANT` and `BACKBONE` environment variables to run different models. Available models:

| VARIANT                              | BACKBONE     |
|--------------------------------------|--------------|
| resnet18                             | resnet       |
| resnet50                             | resnet       |
| efficientnet_b0                      | efficientnet |
| efficientnet_b4                      | efficientnet |
| swin_base_patch4_window7_224         | swin         |
| vit_base_patch16_224                 | vit          |
| vit_small_patch16_224                | vit          |

To evaluate on CheXpert, modify the `run.sh` file:

```bash
export MODEL="baseline" 
export FUNCTION="inference"
export DATA="chexpert" 
```

Or on ISIC:

```bash
export MODEL="baseline"
export FUNCTION="inference"
export DATA="chexpert" 
```

### Inference: Diffusion Models

Use the following instructions to run inference with diffusion models.

For faster inference, set the `FLASH_ATTENTION` variable to `true` for DiT and UNet models.

**CheXpert-UNet:**
```bash
export MODEL="unet"
export FUNCTION="inference"
export DATA="chexpert" 
```

**ISIC-UNet:**
```bash
export MODEL="unet"
export FUNCTION="inference"
export DATA="isic" 
```

**CheXpert-DiT:**
```bash
export MODEL="dit"
export FUNCTION="inference"
export DATA="chexpert" 
```

**ISIC-DiT:**
```bash
export MODEL="dit"
export FUNCTION="inference"
export DATA="isic" 
```

**CheXpert-StableDiffusion:**
```bash
export MODEL="sd"
export FUNCTION="inference"
export DATA="chexpert" 
```

**ISIC-StableDiffusion:**
```bash
export MODEL="sd"
export FUNCTION="inference"
export DATA="dit" 
```

### Counterfactual Generation

Counterfactual generation is currently supported only for UNet models. To generate counterfactuals for the UNet models, modify the script to run `explain.py` instead of `inference.py`. This can be easily done by changing the `FUNCTION` value to `explain`:

```bash
export MODEL="unet"
export FUNCTION="explain"
export DATA="chexpert" 
```

To improve visual quality, increase `SAMPLING_STEPS` to at least 256 in the unet scripts (`scripts/unet/chexpert-unet.sh` and `scripts/unet/isic-unet.sh`). `CFG_W` refers to the classifier-free guidance scale.

The images will be saved in the `inference_images` directory located within the experiment folder.

## Training Models

Similar to counterfactual generation, training different models is as simple as changing the `FUNCTION` to `train`. For example, to train the UNet model on CheXpert data you should use the following environment variables:

```
export MODEL="unet"
export FUNCTION="train"
export DATA="chexpert" 
```

**Note:** The Stable Diffusion model is jointly trained on both ISIC and CheXpert datasets. To train on a single dataset, modify the `metadata.jsonl` placed in `data/sd_isic_chexpert` file and adjust the training data folder accordingly.

In order to train the Stable Diffusion model, the diffusers package should be installed [from source](https://huggingface.co/docs/diffusers/installation#install-from-source). To do this you can run the following command:

```
pip install git+https://github.com/huggingface/diffusers
```

The output directory for the Stable Diffusion model can be set in its `train.sh` script, while other models will save their checkpoints within their respective experiment folders.

## License

This project is licensed under the MIT License. See the LICENSE file for details.

## Citation

```bibtex
@misc{favero2025conditionaldiffusionmodelsmedical,
      title={Conditional Diffusion Models are Medical Image Classifiers that Provide Explainability and Uncertainty for Free}, 
      author={Gian Mario Favero and Parham Saremi and Emily Kaczmarek and Brennan Nichyporuk and Tal Arbel},
      year={2025},
      eprint={2502.03687},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2502.03687}, 
}
```

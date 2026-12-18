# Docker Setup

This guide describes how to install, start, and configure the project in a Docker container — e.g. on a Windows PC with an NVIDIA GPU (the clinical workstation used for the Drusen experiments).

---

## 1. Prerequisites

The following must be installed once on the host:

| Software | Purpose |
|---|---|
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) | Container runtime (Windows: enable the WSL2 backend) |
| NVIDIA GPU driver ≥ 525 | GPU access from inside the container |
| [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) | Enables `--gpus all` / `runtime: nvidia` in Docker |

Verify the setup:
```bash
docker run --gpus all --rm nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
```
Your GPU should show up in the output.

---

## 2. Installation

### 2.1 Build the image (once, ~5–10 minutes)
```bash
docker compose build
```
The image is based on `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` (Python 3.11, CUDA 12.4) and is roughly 8 GB. Rebuilding is only necessary when `requirements.txt` or `Dockerfile` change — code changes take effect immediately because the project directory is mounted live, not baked into the image.

### 2.2 Set the data and checkpoint paths

Data and checkpoints typically live on an external drive, not inside the project folder. Both are mounted as volumes into the container — `DATA_PATH` → `/data`, `CHECKPOINT_PATH` → `/checkpoints`.

Create a `.env` file in the project root (loaded automatically by Docker Compose):
```
DATA_PATH=/path/to/the/fundus-data
CHECKPOINT_PATH=/path/to/the/external-drive/checkpoints
```

If `CHECKPOINT_PATH`/`DATA_PATH` are not set, Docker Compose falls back to `./checkpoints` / `./dataset/data` inside the project folder.

Inside the container, these are always mounted at the fixed paths `/data` and `/checkpoints`. `docker-compose.yml` passes them to `run.py` as `DATA_ROOT=/data` and `CHECKPOINT_ROOT=/checkpoints/final-models`, so all experiment outputs end up in `$CHECKPOINT_PATH/final-models/` on the host (layout: [configs/README.md, Section 4](configs/README.md#4-checkpoint-layout)). You never need to edit these paths yourself.

### 2.3 Set up e-mail notifications (optional)

By default the container runs through `scripts/entrypoint_with_notify.sh`: it captures the full training log to `training.log`, sends an hourly e-mail with the complete log while the run is still in progress, and sends a final summary e-mail once it finishes (success or failure), via `scripts/notification/notify_email.py`.

Example for GMX Mail - Create an app password:
1. In your GMX account: **Settings → Security → App passwords** → create a new app password (do not use your normal login password).
2. Add to the `.env` file in the project root:
```
SMTP_USER=yourname@gmx.de
SMTP_PASSWORD=the-app-password
NOTIFY_EMAIL_TO=yourname@gmx.de
```
`SMTP_HOST`/`SMTP_PORT` don't need to be set for GMX (default: `mail.gmx.net:587`).

If `SMTP_USER`/`SMTP_PASSWORD` are left unset, the notification step is skipped without failing the run — training proceeds normally, just without e-mails.

`.env` is only used for host paths (Section 2.2), mail credentials and, optionally, the experiment to start (Section 3). **All parameters of an experiment are in its config file** — never in `.env`, `docker-compose.yml` or `-e` flags.

---

## 3. Choosing what to run

Every experiment is one YAML file in `configs/`; the complete list (with the results each one produced) is in [configs/README.md](configs/README.md#1-experiments). To run one, you only name its file — nothing needs to be edited:

```bash
EXPERIMENT=configs/unet-finetuned/cv.yaml docker compose up -d
```

`EXPERIMENT` is passed into the container, where `scripts/entrypoint_with_notify.sh` runs `python run.py $EXPERIMENT`. Options for `run.py` go into `RUN_ARGS`, e.g. to resume a cross-validation at fold 4:

```bash
EXPERIMENT=configs/unet-finetuned/cv.yaml RUN_ARGS="--start-fold 4" docker compose up -d
```

Both can also be set in `.env` instead of on the command line (`EXPERIMENT=configs/unet-finetuned/cv.yaml`). Starting the container without `EXPERIMENT` stops immediately with an error message.

Before starting a long run, check what it will do:

```bash
docker compose run --rm odc python run.py configs/unet-finetuned/cv.yaml --dry-run
```

This prints, for every step and fold, the complete configuration passed to the training/inference script and all checkpoint moves, without running anything.

---

## 4. Starting the container

### 4.1 Detached, survives logging off

To keep training running after logging off the clinical PC, start **detached** (`-d`), not with `docker compose run` (which is bound to your terminal):

```bash
EXPERIMENT=configs/<experiment>.yaml docker compose up -d
```

Follow logs live at any time (also after logging back in):
```bash
docker compose logs -f
```

Check container status:
```bash
docker compose ps
```

Stop it:
```bash
docker compose down
```

**Important:** logging off is fine as long as Docker Desktop keeps running (it runs as a Windows service / WSL2 background process, independent of your logged-in session). The PC must **not** be shut down or put to **sleep/hibernate** — that also stops the WSL2 VM and therefore the container.

### 4.2 Interactive shell (debugging, manual commands)

```bash
docker compose run --rm odc bash
```
This opens a shell *inside* the container with the same volume mounts (`/workspace`, `/data`, `/checkpoints`) and environment (`DATA_ROOT`, `CHECKPOINT_ROOT`), without the notify wrapper — useful for debugging, or for running manual recovery commands. Inside, run any experiment with `python run.py configs/<experiment>.yaml`. Exit with `exit`; `--rm` cleans the container up automatically (your data stays on the mounted volumes).

An attached one-off run without opening a shell first:

```bash
docker compose run --rm odc python run.py configs/<experiment>.yaml
```

---

## 5. Common tasks

All of them name a config from [configs/README.md](configs/README.md#1-experiments); `run.py` options are described in [configs/README.md, Section 3](configs/README.md#3-runpy-options).

| Task | Command |
|---|---|
| Run a complete experiment (e.g. fine-tuning cross-validation) | `EXPERIMENT=configs/unet-finetuned/cv.yaml docker compose up -d` |
| Resume a cross-validation after an interruption at fold 4 | `EXPERIMENT=configs/unet-finetuned/cv.yaml RUN_ARGS="--start-fold 4" docker compose up -d` |
| Only evaluate existing checkpoints (no training) | `EXPERIMENT=configs/unet-finetuned/cv_eval_n501.yaml docker compose up -d`, or a single step: `RUN_ARGS="--steps inference_n51"` with `configs/unet-finetuned/holdout.yaml` |
| Re-aggregate the folds of a finished cross-validation | `docker compose run --rm odc python run.py configs/unet-finetuned/cv.yaml --steps aggregate` |
| Generate the counterfactual images | `EXPERIMENT=configs/unet-finetuned/holdout_explain.yaml docker compose up -d` |
| See what a config would run | `docker compose run --rm odc python run.py configs/<experiment>.yaml --dry-run` |

To try a variation (e.g. a different N), copy the config, change the value and run the copy, so the variation is documented as a file of its own. `--set key=value` is available for one-off tests; it is recorded in the run manifest as a deviation from the config.

### 5.1 Other datasets/models inherited from the original framework

The CheXpert/ISIC experiments (`MODEL=unet|dit|sd|baseline`, `DATA=chexpert|isic`) of the upstream Favero et al. framework are still started the original way, via `bash scripts/run.sh`. They are not part of the Drusen experiments this thesis is built around and are not covered further here.

---

## 6. Notes

- **No data loss.** The training scripts write their checkpoints and sample images into the project directory (`/workspace/experiments/...`, mounted live); `run.py` moves them after each step to the experiment's output directory on the mounted checkpoint drive (`CHECKPOINT_PATH` → `/checkpoints/final-models/<experiment>/`). Both persist after the container stops.
- **Patient data stays local.** The data and checkpoint paths are only mounted as volumes — no files are copied into the image or transmitted anywhere.
- **`Input/output error` while moving checkpoints** (seen mid-cross-validation) is a host storage fault, not a bug in the scripts — check `df -h` on the host and whether `CHECKPOINT_PATH` points at a drive/network share that stayed connected throughout the run.
- Rebuilding the image (`docker compose build`) is only needed after changing `requirements.txt` or `Dockerfile`.

---

## Appendix: Manual `docker run` reference

If Docker Compose is unavailable, the equivalent manual invocation of one experiment (without e-mail notifications):

**Linux / macOS:**
```bash
docker run --gpus all --rm --shm-size=8g \
  -v "$(pwd):/workspace" \
  -v "/path/to/data:/data" \
  -v "/path/to/checkpoints:/checkpoints" \
  -w /workspace \
  -e PROJECT_ROOT=/workspace \
  -e DATA_ROOT=/data \
  -e CHECKPOINT_ROOT=/checkpoints/final-models \
  ophthalmic-diffusion-classifier \
  python run.py configs/unet-finetuned/cv.yaml
```

**Windows (PowerShell):**
```powershell
docker run --gpus all --rm --shm-size=8g `
  -v "${PWD}:/workspace" `
  -v "D:\fundus-data:/data" `
  -v "E:\checkpoints:/checkpoints" `
  -w /workspace `
  -e PROJECT_ROOT=/workspace `
  -e DATA_ROOT=/data `
  -e CHECKPOINT_ROOT=/checkpoints/final-models `
  ophthalmic-diffusion-classifier `
  python run.py configs/unet-finetuned/cv.yaml
```

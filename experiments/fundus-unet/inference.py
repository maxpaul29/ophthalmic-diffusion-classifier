# Project path
import sys
import os
import json

# Get project root from environment variable
projectroot = os.environ['PROJECT_ROOT']
if projectroot not in sys.path:
    sys.path.insert(1, projectroot)
os.chdir(projectroot)

# Project imports
from nets.unet import UNetCondition2D
from dataset.fundus import FundusDataLoader
from diffusion.diffusion_classifier import DiffusionClassifier
from utils.metrics import Accuracy, F1, Precision, Recall, AUC
from utils.predictions import write_draws, write_predictions_csv
from utils.wavelet import wavelet_enc_2

# Third party imports
import torch
from diffusers.optimization import get_cosine_schedule_with_warmup
from diffusers.models import AutoencoderKL
import accelerate

# Training configuration
class TrainingConfig:
    def __init__(self):
        config_str = os.environ.get('CONFIG')
        if config_str is None:
            raise ValueError("CONFIG environment variable is not set")

        self.config = json.loads(config_str)
        self.project_root = self.config['project_root']
        self.experiment_dir = self.config['experiment_dir']

        # Construct experiment path
        self.experiment_path = os.path.join(f"{self.project_root}{self.experiment_dir}")

    def __getattr__(self, name):
        return self.config.get(name)
    
def fundus_plotter(output_dir: str, batches: list, samples: list, epoch: int, process_idx: int):
    """
    Plot Fundus samples and save them to the output_dir

    output_dir: str
        The output directory to save the plots
    batches: list
        List of batches of images
    samples: list
        List of samples
    epoch: int
        The epoch number of the training
    process_idx: int
        The process index

    Returns
        image_path: str
            The path to the saved image
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    for i, (batch, sample) in enumerate(zip(batches, samples)):
        images = batch["images"]
        prompts = batch["prompt"]
        samples = sample

        for j in range(1): # batch size

            if config.wavelet_transform:
                sample_item = samples[j] * 2 # [-2, 2]
                sample_item = wavelet_enc_2(sample_item) # [-1, 1]

                image = images[j] * 2 # [-2, 2]
                image = wavelet_enc_2(image) # [-1, 1]
            else:
                sample_item = samples[j]
                image = images[j]

            pred = sample_item.cpu().detach().numpy() / 2 + 0.5 # [-1, 1] -> [0, 1]
            image = image.cpu().detach().numpy() / 2 + 0.5 # [-1, 1] -> [0, 1]
            
            prompt = prompts[j]
            activity = "active" if prompt else "inactive"

            fig, axs = plt.subplots(1, 2, figsize=(5, 5))

            axs[0].imshow(pred.transpose(1, 2, 0))
            axs[0].axis('off')
            axs[0].set_title("Sample Prediction")
            axs[1].imshow(image.transpose(1, 2, 0))
            axs[1].axis('off')
            axs[1].set_title("Sample Image")
                
            # Set top row title
            fig.suptitle(f"Patient status: {activity}", fontsize=16)
            plt.tight_layout()

            # Make path for patient
            patient_path = os.path.join(output_dir, f"{activity}")
            os.makedirs(patient_path, exist_ok=True)
            image_path = os.path.join(patient_path, f"epoch_{epoch}_sample_{j}_process_{process_idx}.png")
            plt.savefig(image_path, dpi=300)
            plt.close()

    return image_path

def main():
    global config
    config = TrainingConfig()

    # Set seed
    accelerate.utils.set_seed(config.seed)

    data = FundusDataLoader(
        data_path=config.data_path,
        wavelet_transform=config.wavelet_transform,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        split_prefix=config.split_prefix or "fundus"
    )

    train_loader = data.get_train_loader()
    val_loader = data.get_val_loader()
    # Optional CONFIG keys (all absent in the training configs): eval_split / eval_csv
    # choose what is evaluated (default: test split), result_dir where the results go
    # (default: next to the checkpoint), save_draws keeps every single evaluation.
    result_dir = config.result_dir or config.checkpoint_folder
    os.makedirs(result_dir, exist_ok=True)
    eval_loader = data.get_eval_loader(config.eval_split, config.eval_csv, config.evaluation_batches)

    # Define model - somewhat aligned with simple diffusion ImageNet 128 model
    unet = UNetCondition2D(
        sample_size=config.image_size if not config.wavelet_transform else config.image_size//2,
        in_channels=config.image_channels if not config.wavelet_transform else 4*config.image_channels,
        out_channels=config.image_channels if not config.wavelet_transform else 4*config.image_channels,
        layers_per_block=2,  # how many ResNet layers to use per UNet block
        block_out_channels=(128, 128, 256, 512, 1024),  # the number of output channels for each UNet block
        down_block_types=(
            "DownBlock2D",
            "DownBlock2D",
            "DownBlock2D",
            "CrossAttnDownBlock2D",
            "DownBlock2D",
        ),
        up_block_types=(
            "UpBlock2D",
            "CrossAttnUpBlock2D",
            "UpBlock2D",
            "UpBlock2D",
            "UpBlock2D",
        ),
        mid_block_type="UNetMidBlock2DCrossAttn",
        encoder_hid_dim=512,
        encoder_hid_dim_type='text_proj',
        cross_attention_dim=512,
    )
    if config.flash_attention:
        from xformers.ops import MemoryEfficientAttentionFlashAttentionOp
        unet.enable_xformers_memory_efficient_attention(attention_op=MemoryEfficientAttentionFlashAttentionOp)

    # Create the diffusion classifier object before the optimizer so the encoder
    # is instantiated and can be included in the parameter groups — matching the
    # parameter group layout of the training checkpoint exactly.
    diffusion_classifier = DiffusionClassifier(
        backbone=unet,
        config=config,
    )

    # Define optimizer and scheduler
    params = list(unet.parameters())
    if diffusion_classifier.encoder is not None:
        params += list(diffusion_classifier.encoder.parameters())
    optimizer = torch.optim.Adam(params, lr=config.learning_rate)
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.lr_warmup_steps,
        num_training_steps=len(train_loader) * config.num_epochs,
    )


    metrics = [Accuracy("accuracy"), F1("f1"), Precision("precision"), Recall("recall"), AUC("auc")]

    # Collect per-sample uncertainty (Favero et al. Bernoulli-variance estimate)
    # only for the plain single-split run, controlled via the CONFIG's optional
    # "uncertainty_estimation" flag (absent/false -> no behaviour change, no cost).
    collect_uncertainty = bool(config.uncertainty_estimation)

    # Train the model
    metric_output, _, _, predictions = diffusion_classifier.inference(
                        train_dataloader=train_loader,
                        val_dataloader=eval_loader,
                        optimizer=optimizer,
                        lr_scheduler=lr_scheduler,
                        metrics=metrics,
                        plot_function=None,
                        classification=config.classification,
                        checkpoint_folder=config.checkpoint_folder,
                        collect_uncertainty=collect_uncertainty,
                    )

    results = [{k: round(v.item(), 4) for k, v in d.items()} for d in metric_output]
    print(results)

    # Also write the results as JSON (default: next to the checkpoint used for this run),
    # so a cross-validation orchestrator (aggregate_cv_results.py) can read
    # each fold's metrics back in without parsing console output.
    merged = {}
    for d in results:
        merged.update(d)
    result_path = os.path.join(result_dir, "inference_result.json")
    with open(result_path, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"Saved: {result_path}")

    # One row per evaluated image: label, prediction, score, votes, patient and fold.
    if config.classification:
        write_predictions_csv(
            diffusion_classifier.per_image_predictions,
            project_root=config.project_root,
            split_prefix=config.split_prefix or "fundus",
            output_path=os.path.join(result_dir, "predictions.csv"),
            split=config.eval_split or "test",
            csv_path=config.eval_csv,
        )
        if config.save_draws:
            write_draws(diffusion_classifier.per_image_predictions,
                        os.path.join(result_dir, "predictions_draws.npz"))

    if collect_uncertainty:
        predictions_path = os.path.join(result_dir, "uncertainty_predictions.json")
        with open(predictions_path, "w") as f:
            json.dump(predictions, f, indent=2)
        print(f"Saved: {predictions_path}")

    # Empty cache
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()

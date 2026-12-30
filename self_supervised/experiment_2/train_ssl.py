import torch
import random
import argparse
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm
from ssl_dataset import EchoSSLDataset
from simclr_model import SimCLR, nt_xent_loss
from video_sampler import VideoAwareBatchSampler

BASE_DIR = Path(__file__).resolve().parent
FRAMES_DIR = BASE_DIR / "frames"
WEIGHTS_DIR = BASE_DIR / "weights"
RESULTS_DIR = BASE_DIR / "results"

WEIGHTS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

CHECKPOINT = WEIGHTS_DIR / "ssl_checkpoint.pth"

BATCH_SIZE = 8
LEARNING_RATE = 0.0001
TEMPERATURE = 0.5
SEED = 42


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available")

    device = torch.device("cuda")

    dataset = EchoSSLDataset(FRAMES_DIR)

    sampler = VideoAwareBatchSampler(
        dataset.image_paths,
        batch_size=BATCH_SIZE,
        seed=SEED
    )

    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=0,
        pin_memory=True
    )

    model = SimCLR().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = []
    start_epoch = 0

    if args.resume:

        if not CHECKPOINT.exists():
            raise FileNotFoundError("Checkpoint not found")

        checkpoint = torch.load(
            CHECKPOINT,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"]
        history = checkpoint["history"]
        sampler.epoch = start_epoch

        torch.set_rng_state(checkpoint["torch_rng_state"])
        torch.cuda.set_rng_state_all(
            checkpoint["cuda_rng_states"]
        )

        print("Resuming from completed epoch:", start_epoch)

    elif CHECKPOINT.exists():

        raise RuntimeError(
            "Checkpoint already exists. Use --resume."
        )

    print("\nExperiment 2 Training Started")
    print("Device:", device)
    print("Training images:", len(dataset))
    print("Distinct videos:", len(sampler.groups))
    print("Batch size:", BATCH_SIZE)
    print("Batches per epoch:", len(loader))
    print("Target epochs:", args.epochs)
    print("Negative examples per anchor:", 14)

    for epoch in range(start_epoch, args.epochs):

        model.train()
        total_loss = 0.0

        torch.cuda.reset_peak_memory_stats()

        progress = tqdm(
            loader,
            desc=f"Epoch {epoch + 1}/{args.epochs}"
        )

        for view1, view2 in progress:

            view1 = view1.to(device)
            view2 = view2.to(device)

            optimizer.zero_grad(set_to_none=True)

            _, z1 = model(view1)
            _, z2 = model(view2)

            loss = nt_xent_loss(
                z1, z2, TEMPERATURE
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss detected")

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        average_loss = total_loss / len(loader)

        peak_memory = (
            torch.cuda.max_memory_allocated() / 1024**2
        )

        history.append({
            "epoch": epoch + 1,
            "loss": average_loss,
            "peak_gpu_memory_mb": peak_memory
        })

        print(
            f"\nEpoch {epoch + 1}/{args.epochs} "
            f"Average Loss: {average_loss:.6f}"
        )

        print(
            f"Peak GPU memory: {peak_memory:.2f} MB"
        )

        temporary = WEIGHTS_DIR / "checkpoint_temp.pth"

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "encoder_state_dict": model.encoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "architecture": "EfficientNet-B0",
            "method": "SimCLR",
            "dataset": "EchoNet-Dynamic",
            "experiment": 2,
            "rhd_trained": False,
            "batch_size": BATCH_SIZE,
            "temperature": TEMPERATURE,
            "learning_rate": LEARNING_RATE,
            "video_aware_sampling": True,
            "seed": SEED,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all()
        }, temporary)

        temporary.replace(CHECKPOINT)

        torch.save(
            model.encoder.state_dict(),
            WEIGHTS_DIR / "ssl_efficientnet_b0.pth"
        )

        pd.DataFrame(history).to_csv(
            RESULTS_DIR / "training_loss.csv",
            index=False
        )

        plt.figure(figsize=(8, 5))

        plt.plot(
            [h["epoch"] for h in history],
            [h["loss"] for h in history],
            marker="o"
        )

        plt.xlabel("Epoch")
        plt.ylabel("Contrastive Loss")
        plt.title("Experiment 2 - SimCLR Training Loss")
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR / "training_loss.png",
            dpi=200
        )

        plt.close()

        print("Checkpoint saved successfully!")


if __name__ == "__main__":

    try:
        main()
        print("\nTraining target completed successfully!")
        print("RHD-specific training: Not performed")

    except KeyboardInterrupt:
        print("\nTraining stopped by user.")
        print("Resume from the last completed checkpoint.")

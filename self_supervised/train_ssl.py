import torch
import random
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

BASE_DIR = Path(__file__).resolve().parent
FRAMES_DIR = BASE_DIR / "frames"
WEIGHTS_DIR = BASE_DIR / "weights"
RESULTS_DIR = BASE_DIR / "results"

WEIGHTS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

EPOCHS = 5
BATCH_SIZE = 2
LEARNING_RATE = 0.0001
TEMPERATURE = 0.5
SEED = 42

def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dataset = EchoSSLDataset(FRAMES_DIR)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=True,
        pin_memory=device.type == "cuda"
    )

    model = SimCLR().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = []

    print("Self-Supervised Training Started")
    print("Device:", device)
    print("Training images:", len(dataset))
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0.0

        progress = tqdm(
            loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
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
                raise RuntimeError("Non-finite loss detected.")

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        average_loss = total_loss / len(loader)

        history.append({
            "epoch": epoch + 1,
            "loss": average_loss
        })

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"Average Loss: {average_loss:.6f}"
        )

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "encoder_state_dict": model.encoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "architecture": "EfficientNet-B0",
            "method": "SimCLR",
            "dataset": "EchoNet-Dynamic",
            "rhd_trained": False,
            "batch_size": BATCH_SIZE,
            "temperature": TEMPERATURE,
            "learning_rate": LEARNING_RATE,
            "seed": SEED
        }, WEIGHTS_DIR / "ssl_checkpoint.pth")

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
        plt.title("SimCLR Self-Supervised Training Loss")
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR / "training_loss.png",
            dpi=150
        )

        plt.close()

    torch.save(
        model.encoder.state_dict(),
        WEIGHTS_DIR / "ssl_efficientnet_b0.pth"
    )

    print("\nTraining completed successfully!")
    print("Pretrained encoder weights saved.")
    print("Training loss CSV and graph saved.")
    print("RHD-specific training: Not performed")


if __name__ == "__main__":
    main()

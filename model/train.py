"""Transfer-learning training pipeline for EfficientNet-B0 on a separate RHD-labelled dataset."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback when tqdm is not installed in website env
    class _SimpleTqdm:
        def __init__(self, iterable, **_kwargs):
            self._iterable = iterable

        def __iter__(self):
            return iter(self._iterable)

        def set_postfix(self, **_kwargs):
            return None

    def tqdm(iterable, **kwargs):
        return _SimpleTqdm(iterable, **kwargs)

from backend.inference import CLASS_MAPPING, SCREENING_LABELS, build_rhd_efficientnet_b0
from backend.preprocessing import PreprocessingConfig
from model.dataset_loader import RHDEchocardiogramDataset, load_rhd_splits
from model.evaluate import evaluate_model_on_records, save_confusion_matrix_plot


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_training_curves(history: dict[str, list[float]], output_path: Path) -> Path:
    """Plot training/validation accuracy and loss curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)

    axes[0].plot(epochs, history["train_acc"], label="Train Accuracy", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_acc"], label="Validation Accuracy", marker="s", markersize=3)
    axes[0].set_title("Training & Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[1].plot(epochs, history["val_loss"], label="Validation Loss", marker="s", markersize=3)
    axes[1].set_title("Training & Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def train_rhd_model(
    csv_path: Path,
    checkpoint_out: Path = Path("model/weights/rhd_efficientnet_b0.pth"),
    epochs: int = 30,
    batch_size: int = 2,
    learning_rate: float = 1e-4,
    seed: int = 42,
    early_stopping_patience: int = 6,
    use_imagenet_pretrained: bool = True,
    preprocessing_config: PreprocessingConfig | None = None,
    curves_out: Path = Path("reports/training_curves.png"),
    cm_out: Path = Path("reports/test_confusion_matrix.png"),
    verbose: bool = True,
) -> dict[str, Any]:
    """Train EfficientNet-B0 on a validated RHD-labelled CSV with class-balanced patient-level splits."""
    set_reproducible_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits, csv_summary = load_rhd_splits(csv_path, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=seed)
    pre_cfg = (preprocessing_config or PreprocessingConfig()).validated()

    train_ds = RHDEchocardiogramDataset(splits.train_records, preprocessing_config=pre_cfg, augment=True, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)

    model = build_rhd_efficientnet_b0(num_classes=2, use_imagenet_pretrained=use_imagenet_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
        "val_sensitivity": [],
        "val_specificity": [],
        "val_patient_acc": [],
        "val_patient_f1": [],
    }
    best_val_loss = float("inf")
    best_state_dict: dict[str, Any] | None = None
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        batch_iter = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{epochs}",
            leave=False,
            disable=not verbose,
        )
        for inputs, targets in batch_iter:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item()) * inputs.size(0)
            preds = torch.argmax(logits, dim=1)
            train_correct += int((preds == targets).sum().item())
            train_total += inputs.size(0)
            if verbose:
                batch_iter.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = train_loss_sum / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        val_eval = evaluate_model_on_records(
            model=model,
            records=splits.val_records,
            device=device,
            preprocessing_config=pre_cfg,
            batch_size=batch_size,
            criterion=criterion,
        )
        val_loss = float(val_eval["loss"])
        val_acc = float(val_eval["accuracy"])
        val_patient = val_eval["patient_level_metrics"]

        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["val_precision"].append(float(val_eval["precision"]))
        history["val_recall"].append(float(val_eval["recall"]))
        history["val_f1"].append(float(val_eval["f1_score"]))
        history["val_sensitivity"].append(float(val_eval["sensitivity"]))
        history["val_specificity"].append(float(val_eval["specificity"]))
        history["val_patient_acc"].append(float(val_patient["accuracy"]))
        history["val_patient_f1"].append(float(val_patient["f1_score"]))

        if verbose:
            print(
                f"Epoch {epoch}/{epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_eval['f1_score']:.4f} "
                f"val_sens={val_eval['sensitivity']:.4f} val_spec={val_eval['specificity']:.4f} | "
                f"val_pat_acc={val_patient['accuracy']:.4f} val_pat_f1={val_patient['f1_score']:.4f}"
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= early_stopping_patience:
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch} (best_epoch={best_epoch}).")
                break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    test_metrics = evaluate_model_on_records(
        model=model,
        records=splits.test_records,
        device=device,
        preprocessing_config=pre_cfg,
        batch_size=batch_size,
        criterion=criterion,
    )

    save_training_curves(history, curves_out)
    save_confusion_matrix_plot(test_metrics["confusion_matrix"], cm_out, title="Test Frame-Level Confusion Matrix")
    patient_cm_out = cm_out.with_name(f"{cm_out.stem}_patient.png")
    save_confusion_matrix_plot(
        test_metrics["patient_level_metrics"]["confusion_matrix"],
        patient_cm_out,
        title="Test Patient-Level Confusion Matrix",
    )

    patient_splits_info = {
        "split_strategy": "Class-balanced patient-level stratification",
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "random_seed": seed,
        "train_samples": len(splits.train_records),
        "val_samples": len(splits.val_records),
        "test_samples": len(splits.test_records),
        "train_patients": splits.train_patients,
        "val_patients": splits.val_patients,
        "test_patients": splits.test_patients,
        "train_patient_ids": splits.train_patient_ids,
        "val_patient_ids": splits.val_patient_ids,
        "test_patient_ids": splits.test_patient_ids,
        "train_class_counts": splits.train_class_counts,
        "val_class_counts": splits.val_class_counts,
        "test_class_counts": splits.test_class_counts,
    }

    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    training_metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "device_used": str(device),
        "dataset_csv": str(csv_path.resolve()),
        "dataset_summary": csv_summary,
        "patient_splits": patient_splits_info,
        "hyperparameters": {
            "optimizer": "AdamW",
            "loss_function": "CrossEntropyLoss",
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "max_epochs": epochs,
            "epochs_completed": len(history["train_loss"]),
            "best_epoch": best_epoch,
            "random_seed": seed,
            "imagenet_pretrained": use_imagenet_pretrained,
        },
        "history": history,
    }

    pre_dict = pre_cfg.to_dict()
    # Ensure pure JSON/tensor types so torch.load(..., weights_only=True) remains safe
    pre_dict["imagenet_mean"] = list(pre_dict["imagenet_mean"])
    pre_dict["imagenet_std"] = list(pre_dict["imagenet_std"])

    payload = {
        "rhd_trained": True,
        "architecture": "EfficientNet-B0",
        "model_version": "1.0.0",
        "class_mapping": CLASS_MAPPING,
        "screening_labels": SCREENING_LABELS,
        "preprocessing_config": pre_dict,
        "patient_splits": patient_splits_info,
        "training_metadata": training_metadata,
        "evaluation_results": test_metrics,
        "model_state_dict": best_state_dict or {k: v.cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, checkpoint_out)

    return {
        "checkpoint_path": str(checkpoint_out.resolve()),
        "device_used": str(device),
        "best_epoch": best_epoch,
        "patient_splits": patient_splits_info,
        "preprocessing_config": pre_dict,
        "evaluation_results": test_metrics,
        "training_curves_path": str(curves_out),
        "confusion_matrix_path": str(cm_out),
        "patient_confusion_matrix_path": str(patient_cm_out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 for RHD screening on a labelled dataset.")
    parser.add_argument("--csv", required=True, help="Path to RHD-labelled CSV (file_path, patient_id, label).")
    parser.add_argument("--out", default="model/weights/rhd_efficientnet_b0.pth", help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=6)
    args = parser.parse_args()

    result = train_rhd_model(
        csv_path=Path(args.csv),
        checkpoint_out=Path(args.out),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        early_stopping_patience=args.patience,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Frame-level and patient-level evaluation metrics, confusion matrix, and plots for RHD EfficientNet-B0."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from backend.inference import load_trusted_checkpoint
from backend.preprocessing import PreprocessingConfig
from model.dataset_loader import RHDEchocardiogramDataset, load_rhd_splits


def compute_classification_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, Sensitivity, Specificity, and Confusion Matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "total_samples": len(y_true),
    }


def compute_patient_level_metrics(
    records: list[dict[str, Any]],
    probs_rhd: list[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Aggregate frame-level RHD probabilities by patient_id and compute patient-level metrics."""
    grouped_probs: dict[str, list[float]] = defaultdict(list)
    grouped_labels: dict[str, set[int]] = defaultdict(set)

    for rec, prob in zip(records, probs_rhd):
        pid = str(rec["patient_id"])
        grouped_probs[pid].append(float(prob))
        grouped_labels[pid].add(int(rec["label"]))

    pat_true: list[int] = []
    pat_pred: list[int] = []
    patient_summaries: list[dict[str, Any]] = []

    for pid in sorted(grouped_probs.keys()):
        labels = grouped_labels[pid]
        if len(labels) > 1:
            raise ValueError(f"Patient '{pid}' has conflicting ground-truth labels during evaluation.")
        true_lbl = next(iter(labels))
        probs = grouped_probs[pid]
        mean_prob = float(sum(probs) / len(probs))
        pred_lbl = 1 if mean_prob >= threshold else 0
        pat_true.append(true_lbl)
        pat_pred.append(pred_lbl)
        patient_summaries.append(
            {
                "patient_id": pid,
                "num_frames": len(probs),
                "true_label": true_lbl,
                "predicted_label": pred_lbl,
                "mean_rhd_probability": round(mean_prob, 6),
            }
        )

    metrics = compute_classification_metrics(pat_true, pat_pred)
    metrics["total_patients"] = len(pat_true)
    metrics["aggregation_method"] = "Mean predicted RHD probability per patient"
    metrics["threshold"] = threshold
    metrics["per_patient_predictions"] = patient_summaries
    return metrics


def save_confusion_matrix_plot(cm: list[list[int]], output_path: Path, title: str = "EfficientNet-B0 Confusion Matrix") -> Path:
    """Save confusion matrix figure using Matplotlib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax)

    labels = ["Non-RHD (0)", "RHD (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    thresh = arr.max() / 2.0 if arr.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(arr[i, j]),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def evaluate_model_on_records(
    model: torch.nn.Module,
    records: list[dict[str, Any]],
    device: torch.device,
    preprocessing_config: PreprocessingConfig | None = None,
    batch_size: int = 2,
    threshold: float = 0.5,
    criterion: nn.Module | None = None,
) -> dict[str, Any]:
    """Run deterministic frame-level and patient-level evaluation on a list of labelled records."""
    dataset = RHDEchocardiogramDataset(records, preprocessing_config=preprocessing_config, augment=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    probs_rhd: list[float] = []
    loss_sum = 0.0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets_dev = targets.to(device)
            logits = model(inputs)
            if criterion is not None:
                loss_sum += float(criterion(logits, targets_dev).item()) * inputs.size(0)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = (probs >= threshold).astype(int).tolist()
            y_true.extend(targets.numpy().astype(int).tolist())
            y_pred.extend(preds)
            probs_rhd.extend([float(p) for p in probs])

    frame_metrics = compute_classification_metrics(y_true, y_pred)
    frame_metrics["threshold"] = threshold
    patient_metrics = compute_patient_level_metrics(records, probs_rhd, threshold=threshold)

    result: dict[str, Any] = {
        **frame_metrics,
        "frame_level_metrics": frame_metrics,
        "patient_level_metrics": patient_metrics,
    }
    if criterion is not None:
        result["loss"] = round(loss_sum / max(len(y_true), 1), 5)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained RHD EfficientNet-B0 checkpoint.")
    parser.add_argument("--csv", required=True, help="Path to RHD-labelled CSV (file_path, patient_id, label).")
    parser.add_argument("--weights", default="model/weights/rhd_efficientnet_b0.pth", help="Checkpoint path.")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot-out", default="reports/evaluation_confusion_matrix.png")
    args = parser.parse_args()

    model, status = load_trusted_checkpoint(Path(args.weights))
    if not status.available or model is None:
        raise RuntimeError(status.message)

    splits, _ = load_rhd_splits(Path(args.csv), seed=args.seed)
    pre_cfg = PreprocessingConfig.from_dict(status.preprocessing_config)
    metrics = evaluate_model_on_records(
        model=model,
        records=splits.test_records,
        device=torch.device(status.device),
        preprocessing_config=pre_cfg,
        batch_size=args.batch_size,
        threshold=args.threshold,
    )
    save_confusion_matrix_plot(metrics["confusion_matrix"], Path(args.plot_out), title="Frame-Level Confusion Matrix")
    patient_plot = Path(args.plot_out).with_name(f"{Path(args.plot_out).stem}_patient.png")
    save_confusion_matrix_plot(
        metrics["patient_level_metrics"]["confusion_matrix"],
        patient_plot,
        title="Patient-Level Confusion Matrix",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

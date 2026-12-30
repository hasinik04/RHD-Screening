"""EfficientNet-B0 model definition, trusted checkpoint loading, and RHD screening inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from backend.config import CLASSIFICATION_THRESHOLD, RHD_MODEL_WEIGHTS_PATH
from backend.preprocessing import PreprocessingConfig, preprocess_file_for_model

CLASS_MAPPING: dict[int, str] = {
    0: "Non-RHD",
    1: "RHD",
}

SCREENING_LABELS: dict[int, str] = {
    0: "No RHD Indication",
    1: "Possible RHD",
}


def build_rhd_efficientnet_b0(
    num_classes: int = 2,
    use_imagenet_pretrained: bool = False,
) -> nn.Module:
    """Build EfficientNet-B0 architecture with a 2-class screening head."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if use_imagenet_pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


@dataclass
class ModelStatus:
    """Availability and metadata of the trained RHD EfficientNet-B0 checkpoint."""

    available: bool
    architecture: str
    checkpoint_path: str
    message: str
    model_version: str | None = None
    device: str = "cpu"
    class_mapping: dict[int, str] | None = None
    screening_labels: dict[int, str] | None = None
    preprocessing_config: dict[str, Any] | None = None
    patient_splits: dict[str, Any] | None = None
    training_metadata: dict[str, Any] | None = None
    evaluation_results: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "architecture": self.architecture,
            "checkpoint_path": self.checkpoint_path,
            "message": self.message,
            "model_version": self.model_version,
            "device": self.device,
            "class_mapping": {str(k): v for k, v in (self.class_mapping or CLASS_MAPPING).items()},
            "screening_labels": {str(k): v for k, v in (self.screening_labels or SCREENING_LABELS).items()},
            "preprocessing_config": self.preprocessing_config,
            "patient_splits": self.patient_splits,
            "training_metadata": self.training_metadata,
            "evaluation_results": self.evaluation_results,
        }


def _resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_trusted_checkpoint(weights_path: Path | None = None) -> tuple[nn.Module | None, ModelStatus]:
    """Load a verified RHD-trained checkpoint safely; never falls back to ImageNet-only weights."""
    target_path = (weights_path or RHD_MODEL_WEIGHTS_PATH).resolve()
    device = _resolve_device()

    if not target_path.is_file():
        return None, ModelStatus(
            available=False,
            architecture="EfficientNet-B0",
            checkpoint_path=str(target_path),
            message=(
                "RHD-trained model required. Standalone open-upload classifier checkpoint is not loaded; "
                "SimCLR 1280-D retrieval and the 11-subject 3-fold CV cohort module operate separately."
            ),
            device=str(device),
        )

    try:
        checkpoint = torch.load(target_path, map_location=device, weights_only=True)
    except Exception as exc:
        return None, ModelStatus(
            available=False,
            architecture="EfficientNet-B0",
            checkpoint_path=str(target_path),
            message=f"RHD-trained model required. Failed to load trusted checkpoint: {exc}",
            device=str(device),
        )

    if not isinstance(checkpoint, dict) or not checkpoint.get("rhd_trained", False):
        return None, ModelStatus(
            available=False,
            architecture="EfficientNet-B0",
            checkpoint_path=str(target_path),
            message="RHD-trained model required. Checkpoint does not declare trained RHD weights.",
            device=str(device),
        )

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict) or not state_dict:
        return None, ModelStatus(
            available=False,
            architecture="EfficientNet-B0",
            checkpoint_path=str(target_path),
            message="RHD-trained model required. Checkpoint is missing model_state_dict.",
            device=str(device),
        )

    model = build_rhd_efficientnet_b0(num_classes=2, use_imagenet_pretrained=False)
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        return None, ModelStatus(
            available=False,
            architecture="EfficientNet-B0",
            checkpoint_path=str(target_path),
            message=f"RHD-trained model required. Incompatible checkpoint weights: {exc}",
            device=str(device),
        )

    model.to(device)
    model.eval()

    raw_class_map = checkpoint.get("class_mapping", CLASS_MAPPING)
    class_mapping = {int(k): str(v) for k, v in raw_class_map.items()}
    raw_screening = checkpoint.get("screening_labels", SCREENING_LABELS)
    screening_labels = {int(k): str(v) for k, v in raw_screening.items()}

    return model, ModelStatus(
        available=True,
        architecture=str(checkpoint.get("architecture", "EfficientNet-B0")),
        checkpoint_path=str(target_path),
        message="Trained RHD EfficientNet-B0 model loaded and ready.",
        model_version=str(checkpoint.get("model_version", "1.0.0")),
        device=str(device),
        class_mapping=class_mapping,
        screening_labels=screening_labels,
        preprocessing_config=checkpoint.get("preprocessing_config"),
        patient_splits=checkpoint.get("patient_splits") or (checkpoint.get("training_metadata") or {}).get("patient_splits"),
        training_metadata=checkpoint.get("training_metadata"),
        evaluation_results=checkpoint.get("evaluation_results"),
    )


def get_model_status(weights_path: Path | None = None) -> ModelStatus:
    """Check trained RHD model availability without keeping the model in memory."""
    _, status = load_trusted_checkpoint(weights_path)
    return status


def run_frame_inference(
    frame_paths: list[Path],
    input_type: str,
    weights_path: Path | None = None,
    threshold: float = CLASSIFICATION_THRESHOLD,
    preprocessing_config: PreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Run frame-level EfficientNet-B0 inference when valid RHD-trained weights are available."""
    if not frame_paths:
        raise ValueError("No frames provided for inference.")

    model, status = load_trusted_checkpoint(weights_path)
    if not status.available or model is None:
        return {
            "model_available": False,
            "message": status.message,
            "architecture": status.architecture,
            "model_version": None,
            "analysed_frames": 0,
            "frame_predictions": [],
            "predicted_class": None,
            "predicted_class_index": None,
            "screening_label": None,
            "confidence_score": None,
            "prediction_distribution": None,
            "experimental_video_summary": None,
        }

    cfg = preprocessing_config or PreprocessingConfig.from_dict(status.preprocessing_config)

    device = torch.device(status.device)
    tensors = []
    for fpath in frame_paths:
        tensor_chw, _ = preprocess_file_for_model(fpath, cfg)
        tensors.append(tensor_chw)

    batch = torch.stack(tensors, dim=0).to(device)
    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    class_map = status.class_mapping or CLASS_MAPPING
    screening_map = status.screening_labels or SCREENING_LABELS
    thr = float(threshold)

    frame_predictions: list[dict[str, Any]] = []
    rhd_probs: list[float] = []
    non_rhd_count = 0
    rhd_count = 0

    for idx, prob_row in enumerate(probs):
        prob_non_rhd = float(prob_row[0])
        prob_rhd = float(prob_row[1])
        pred_idx = 1 if prob_rhd >= thr else 0
        confidence = prob_rhd if pred_idx == 1 else prob_non_rhd
        if pred_idx == 1:
            rhd_count += 1
        else:
            non_rhd_count += 1
        rhd_probs.append(prob_rhd)
        frame_predictions.append(
            {
                "frame_position": idx,
                "predicted_class_index": pred_idx,
                "predicted_class": class_map.get(pred_idx, str(pred_idx)),
                "screening_label": screening_map.get(pred_idx, str(pred_idx)),
                "prob_non_rhd": round(prob_non_rhd, 6),
                "prob_rhd": round(prob_rhd, 6),
                "confidence_score": round(confidence, 6),
            }
        )

    mean_rhd_prob = float(sum(rhd_probs) / len(rhd_probs))
    mean_non_rhd_prob = 1.0 - mean_rhd_prob
    overall_idx = 1 if mean_rhd_prob >= thr else 0
    overall_conf = mean_rhd_prob if overall_idx == 1 else mean_non_rhd_prob

    video_summary = None
    if input_type == "video":
        video_summary = {
            "aggregation_method": "Mean predicted RHD probability",
            "aggregation_status": "Experimental and requires video-level validation",
            "threshold": thr,
            "mean_rhd_probability": round(mean_rhd_prob, 6),
            "mean_non_rhd_probability": round(mean_non_rhd_prob, 6),
            "min_rhd_probability": round(float(min(rhd_probs)), 6),
            "max_rhd_probability": round(float(max(rhd_probs)), 6),
            "predicted_class_index": overall_idx,
            "predicted_class": class_map.get(overall_idx, str(overall_idx)),
            "screening_label": screening_map.get(overall_idx, str(overall_idx)),
        }

    return {
        "model_available": True,
        "message": status.message,
        "architecture": status.architecture,
        "model_version": status.model_version,
        "threshold": thr,
        "analysed_frames": len(frame_predictions),
        "frame_predictions": frame_predictions,
        "predicted_class_index": overall_idx,
        "predicted_class": class_map.get(overall_idx, str(overall_idx)),
        "screening_label": screening_map.get(overall_idx, str(overall_idx)),
        "confidence_score": round(overall_conf, 6),
        "prediction_distribution": [
            {"label": class_map.get(0, "Non-RHD"), "screening_label": screening_map.get(0, "No RHD Indication"), "count": non_rhd_count},
            {"label": class_map.get(1, "RHD"), "screening_label": screening_map.get(1, "Possible RHD"), "count": rhd_count},
        ],
        "experimental_video_summary": video_summary,
    }

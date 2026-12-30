"""Genuine Gradient-weighted Class Activation Mapping (Grad-CAM) for EfficientNet-B0."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from backend.inference import CLASS_MAPPING, SCREENING_LABELS, load_trusted_checkpoint
from backend.preprocessing import PreprocessingConfig, preprocess_file_for_model


class EfficientNetGradCAM:
    """Compute real Grad-CAM heatmaps from EfficientNet-B0's final convolutional layer."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = model.features[-1]
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._forward_hook)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _backward_hook(
        self,
        _module: torch.nn.Module,
        _grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_output and grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> dict[str, Any]:
        """Compute normalized [0, 1] Grad-CAM map using actual model gradients."""
        self.activations = None
        self.gradients = None
        self.model.zero_grad(set_to_none=True)

        if input_tensor.ndim == 3:
            input_batch = input_tensor.unsqueeze(0)
        else:
            input_batch = input_tensor

        device = next(self.model.parameters()).device
        input_batch = input_batch.to(device).requires_grad_(True)

        logits = self.model(input_batch)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

        predicted_class_index = int(torch.argmax(logits, dim=1).item())
        if target_class is None:
            selected_class = predicted_class_index
        else:
            selected_class = int(target_class)
            if selected_class not in (0, 1):
                raise ValueError(f"target_class must be 0 or 1; got {selected_class}.")

        score = logits[0, selected_class]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

        # Global average pooling over spatial dimensions of gradients
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        cam_np = cam.squeeze().detach().cpu().numpy().astype(np.float32)
        if cam_np.size == 0:
            zero_valued = True
            constant_valued = False
            cam_norm = np.zeros((1, 1), dtype=np.float32)
        else:
            max_val = float(np.max(cam_np))
            min_val = float(np.min(cam_np))
            denom = max_val - min_val
            zero_valued = max_val <= 1e-8
            constant_valued = (not zero_valued) and (denom <= 1e-8)
            if zero_valued or constant_valued:
                cam_norm = np.zeros_like(cam_np, dtype=np.float32)
            else:
                cam_norm = (cam_np - min_val) / denom

        return {
            "heatmap_lowres": cam_norm,
            "zero_valued": zero_valued,
            "constant_valued": constant_valued,
            "non_informative": zero_valued or constant_valued,
            "predicted_class_index": predicted_class_index,
            "target_class_index": selected_class,
            "prob_non_rhd": float(probs[0]),
            "prob_rhd": float(probs[1]),
            "confidence_score": float(probs[predicted_class_index]),
            "target_class_probability": float(probs[selected_class]),
        }


def colorize_and_overlay_heatmap(
    base_bgr: np.ndarray,
    heatmap_01: np.ndarray,
    opacity: float = 0.45,
    non_informative: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resize [0, 1] heatmap to match base_bgr, apply JET colormap, and blend overlay.

    For zero-valued or constant heatmaps, avoids painting a misleading solid-blue JET overlay
    and returns the unmodified base image as the overlay.
    """
    h, w = base_bgr.shape[:2]
    resized_01 = cv2.resize(heatmap_01.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    resized_01 = np.clip(resized_01, 0.0, 1.0)

    is_flat = non_informative or float(np.max(resized_01)) <= 1e-8 or float(np.ptp(resized_01)) <= 1e-8
    if is_flat:
        zero_map = np.zeros((h, w), dtype=np.float32)
        blank_heatmap_bgr = np.zeros_like(base_bgr)
        return zero_map, blank_heatmap_bgr, base_bgr.copy()

    heatmap_uint8 = np.uint8(np.round(resized_01 * 255.0))
    colormap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    alpha = float(np.clip(opacity, 0.05, 0.95))
    overlay_bgr = cv2.addWeighted(base_bgr, 1.0 - alpha, colormap_bgr, alpha, 0)
    return resized_01, colormap_bgr, overlay_bgr


def generate_gradcam_for_frame(
    frame_path: Path,
    output_dir: Path,
    frame_prefix: str,
    opacity: float = 0.45,
    target_class: int | None = None,
    weights_path: Path | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Generate and save unrestricted Grad-CAM heatmap and overlay for a single frame."""
    model, status = load_trusted_checkpoint(weights_path)
    if not status.available or model is None:
        return {
            "model_available": False,
            "message": status.message,
            "heatmap_path": None,
            "overlay_path": None,
            "raw_heatmap_npy_path": None,
        }

    cfg = preprocessing_config or PreprocessingConfig.from_dict(status.preprocessing_config)

    tensor_chw, stages = preprocess_file_for_model(frame_path, cfg)
    orig_bgr = stages["original_bgr"]

    cam_engine = EfficientNetGradCAM(model)
    try:
        cam_result = cam_engine.generate_heatmap(tensor_chw, target_class=target_class)
    finally:
        cam_engine.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    non_informative = bool(cam_result["non_informative"])
    resized_01, colormap_bgr, overlay_bgr = colorize_and_overlay_heatmap(
        orig_bgr,
        cam_result["heatmap_lowres"],
        opacity=opacity,
        non_informative=non_informative,
    )

    heatmap_path = output_dir / f"{frame_prefix}_gradcam_heatmap.png"
    overlay_path = output_dir / f"{frame_prefix}_gradcam_overlay.png"
    raw_npy_path = output_dir / f"{frame_prefix}_gradcam_raw.npy"

    cv2.imwrite(str(heatmap_path), colormap_bgr)
    cv2.imwrite(str(overlay_path), overlay_bgr)
    np.save(str(raw_npy_path), resized_01)

    class_map = status.class_mapping or CLASS_MAPPING
    screening_map = status.screening_labels or SCREENING_LABELS
    pred_idx = cam_result["predicted_class_index"]
    target_idx = cam_result["target_class_index"]

    status_msg = (
        "Grad-CAM heatmap is zero or spatially constant for the selected target class; "
        "colored overlay omitted to avoid misleading attribution."
        if non_informative
        else "Grad-CAM heatmap generated from EfficientNet-B0 gradients."
    )

    return {
        "model_available": True,
        "message": status_msg,
        "target_layer": "EfficientNet-B0.features[-1]",
        "predicted_class_index": pred_idx,
        "predicted_class": class_map.get(pred_idx, str(pred_idx)),
        "screening_label": screening_map.get(pred_idx, str(pred_idx)),
        "confidence_score": round(cam_result["confidence_score"], 6),
        "target_class_index": target_idx,
        "target_class": class_map.get(target_idx, str(target_idx)),
        "target_screening_label": screening_map.get(target_idx, str(target_idx)),
        "target_class_probability": round(cam_result["target_class_probability"], 6),
        "prob_non_rhd": round(cam_result["prob_non_rhd"], 6),
        "prob_rhd": round(cam_result["prob_rhd"], 6),
        "zero_valued_heatmap": cam_result["zero_valued"],
        "constant_heatmap": cam_result["constant_valued"],
        "non_informative_heatmap": non_informative,
        "opacity": float(np.clip(opacity, 0.05, 0.95)),
        "heatmap_path": heatmap_path,
        "overlay_path": overlay_path,
        "raw_heatmap_npy_path": raw_npy_path,
        "legend": {
            "red": "Higher relative contribution",
            "yellow": "Moderate relative contribution",
            "blue": "Lower relative contribution",
        },
    }

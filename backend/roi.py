"""Lightweight anatomical Mitral Valve ROI soft-mask visualization using OpenCV and NumPy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.gradcam import colorize_and_overlay_heatmap


@dataclass
class ROIConfig:
    """Normalized adjustable ROI parameters for mitral valve plane visualization."""

    center_x: float = 0.50
    center_y: float = 0.50
    width: float = 0.36
    height: float = 0.28
    mask_strength: float = 0.85

    def clamped(self) -> "ROIConfig":
        return ROIConfig(
            center_x=float(np.clip(self.center_x, 0.05, 0.95)),
            center_y=float(np.clip(self.center_y, 0.05, 0.95)),
            width=float(np.clip(self.width, 0.10, 0.95)),
            height=float(np.clip(self.height, 0.10, 0.95)),
            mask_strength=float(np.clip(self.mask_strength, 0.0, 1.0)),
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def build_gaussian_roi_mask(image_height: int, image_width: int, roi: ROIConfig) -> np.ndarray:
    """Create a smooth 2D Gaussian soft mask in [1 - strength, 1.0] without modifying probabilities."""
    cfg = roi.clamped()
    cx = cfg.center_x * image_width
    cy = cfg.center_y * image_height
    sigma_x = max((cfg.width * image_width) / 2.2, 1.0)
    sigma_y = max((cfg.height * image_height) / 2.2, 1.0)

    ys, xs = np.mgrid[0:image_height, 0:image_width].astype(np.float32)
    gaussian = np.exp(-(((xs - cx) ** 2) / (2.0 * sigma_x**2) + ((ys - cy) ** 2) / (2.0 * sigma_y**2)))
    # Blend between uniform 1.0 (strength=0) and pure Gaussian focus (strength=1)
    soft_mask = (1.0 - cfg.mask_strength) + cfg.mask_strength * gaussian
    return np.clip(soft_mask, 0.0, 1.0).astype(np.float32)


def draw_roi_boundary(base_bgr: np.ndarray, roi: ROIConfig) -> np.ndarray:
    """Draw a clear visible anatomical ROI boundary (ellipse + center crosshair) on a copy of the frame."""
    cfg = roi.clamped()
    h, w = base_bgr.shape[:2]
    annotated = base_bgr.copy()

    cx = int(round(cfg.center_x * w))
    cy = int(round(cfg.center_y * h))
    ax_w = max(int(round((cfg.width * w) / 2.0)), 4)
    ax_h = max(int(round((cfg.height * h) / 2.0)), 4)

    # Subtle outer dark stroke for contrast + bright teal boundary (#0D9488 -> BGR (136, 148, 13))
    cv2.ellipse(annotated, (cx, cy), (ax_w, ax_h), 0, 0, 360, (15, 23, 42), 2, cv2.LINE_AA)
    cv2.ellipse(annotated, (cx, cy), (ax_w, ax_h), 0, 0, 360, (180, 212, 20), 1, cv2.LINE_AA)

    x1 = max(cx - ax_w, 0)
    y1 = max(cy - ax_h, 0)
    x2 = min(cx + ax_w, w - 1)
    y2 = min(cy + ax_h, h - 1)
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (180, 212, 20), 1, cv2.LINE_AA)
    cv2.drawMarker(annotated, (cx, cy), (180, 212, 20), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)
    return annotated


def apply_roi_visualization(
    frame_path: Path,
    output_dir: Path,
    frame_prefix: str,
    roi: ROIConfig,
    raw_heatmap_npy_path: Path | None = None,
    opacity: float = 0.45,
) -> dict[str, Any]:
    """Produce ROI boundary image and, when raw Grad-CAM exists, ROI-focused Grad-CAM visualization."""
    base_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if base_bgr is None or base_bgr.size == 0:
        raise ValueError(f"Failed to read frame image for ROI: {frame_path}")

    cfg = roi.clamped()
    h, w = base_bgr.shape[:2]
    output_dir.mkdir(parents=True, exist_ok=True)

    roi_boundary_bgr = draw_roi_boundary(base_bgr, cfg)
    boundary_path = output_dir / f"{frame_prefix}_roi_boundary.png"
    cv2.imwrite(str(boundary_path), roi_boundary_bgr)

    mask = build_gaussian_roi_mask(h, w, cfg)
    mask_vis_path = output_dir / f"{frame_prefix}_roi_mask.png"
    cv2.imwrite(str(mask_vis_path), np.uint8(np.round(mask * 255.0)))

    roi_heatmap_path = None
    roi_overlay_path = None
    has_gradcam = raw_heatmap_npy_path is not None and raw_heatmap_npy_path.is_file()

    if has_gradcam:
        raw_heatmap = np.load(str(raw_heatmap_npy_path)).astype(np.float32)
        if raw_heatmap.shape[:2] != (h, w):
            raw_heatmap = cv2.resize(raw_heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
        focused = np.clip(raw_heatmap * mask, 0.0, 1.0)
        max_f = float(np.max(focused))
        ptp_f = float(np.ptp(focused))
        non_informative_roi = max_f <= 1e-8 or ptp_f <= 1e-8
        if not non_informative_roi:
            focused = focused / max_f
        else:
            focused = np.zeros_like(focused, dtype=np.float32)

        _, roi_cmap_bgr, roi_overlay_bgr = colorize_and_overlay_heatmap(
            base_bgr,
            focused,
            opacity=opacity,
            non_informative=non_informative_roi,
        )
        roi_overlay_with_box = draw_roi_boundary(roi_overlay_bgr, cfg)

        roi_heatmap_path = output_dir / f"{frame_prefix}_roi_gradcam_heatmap.png"
        roi_overlay_path = output_dir / f"{frame_prefix}_roi_gradcam_overlay.png"
        cv2.imwrite(str(roi_heatmap_path), roi_cmap_bgr)
        cv2.imwrite(str(roi_overlay_path), roi_overlay_with_box)

    return {
        "roi_config": cfg.to_dict(),
        "target_view": "Apical Four-Chamber",
        "target_region": "Mitral valve plane",
        "boundary_image_path": boundary_path,
        "mask_image_path": mask_vis_path,
        "roi_heatmap_path": roi_heatmap_path,
        "roi_overlay_path": roi_overlay_path,
        "has_gradcam_focus": has_gradcam,
        "note": (
            "ROI soft mask is a user-adjustable visual filter applied only to the Grad-CAM display. "
            "It preserves unrestricted Grad-CAM, does not alter classification probabilities, and does not "
            "claim automatic valve localization."
        ),
    }

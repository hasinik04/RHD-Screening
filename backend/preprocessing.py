"""Consistent echocardiogram preprocessing pipeline for training, inference, and visual comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from backend.config import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    INPUT_IMAGE_SIZE,
    MEDIAN_KERNEL_SIZE,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class PreprocessingConfig:
    """Configurable preprocessing parameters shared across training and inference."""

    median_kernel_size: int = MEDIAN_KERNEL_SIZE
    clahe_clip_limit: float = CLAHE_CLIP_LIMIT
    clahe_tile_grid_size: int = CLAHE_TILE_GRID_SIZE
    target_width: int = INPUT_IMAGE_SIZE
    target_height: int = INPUT_IMAGE_SIZE
    imagenet_mean: tuple[float, float, float] = IMAGENET_MEAN
    imagenet_std: tuple[float, float, float] = IMAGENET_STD

    def validated(self) -> "PreprocessingConfig":
        k = int(self.median_kernel_size)
        if k < 1:
            k = 1
        elif k % 2 == 0:
            k += 1
        clip = max(0.1, float(self.clahe_clip_limit))
        tile = max(2, int(self.clahe_tile_grid_size))
        w = max(32, int(self.target_width))
        h = max(32, int(self.target_height))
        return PreprocessingConfig(
            median_kernel_size=k,
            clahe_clip_limit=clip,
            clahe_tile_grid_size=tile,
            target_width=w,
            target_height=h,
            imagenet_mean=self.imagenet_mean,
            imagenet_std=self.imagenet_std,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "PreprocessingConfig":
        """Construct a validated PreprocessingConfig from saved checkpoint metadata."""
        if not isinstance(raw, dict):
            return cls().validated()
        mean_raw = raw.get("imagenet_mean", IMAGENET_MEAN)
        std_raw = raw.get("imagenet_std", IMAGENET_STD)
        return cls(
            median_kernel_size=int(raw.get("median_kernel_size", MEDIAN_KERNEL_SIZE)),
            clahe_clip_limit=float(raw.get("clahe_clip_limit", CLAHE_CLIP_LIMIT)),
            clahe_tile_grid_size=int(raw.get("clahe_tile_grid_size", CLAHE_TILE_GRID_SIZE)),
            target_width=int(raw.get("target_width", INPUT_IMAGE_SIZE)),
            target_height=int(raw.get("target_height", INPUT_IMAGE_SIZE)),
            imagenet_mean=tuple(float(v) for v in mean_raw),
            imagenet_std=tuple(float(v) for v in std_raw),
        ).validated()


def apply_median_filtering(bgr_image: np.ndarray, kernel_size: int) -> np.ndarray:
    """Step 1: Apply median filtering for speckle noise reduction without altering input array."""
    if kernel_size <= 1:
        return bgr_image.copy()
    return cv2.medianBlur(bgr_image, kernel_size)


def apply_clahe(bgr_image: np.ndarray, clip_limit: float, tile_grid_size: int) -> np.ndarray:
    """Step 2: Apply CLAHE on luminance channel to preserve echocardiogram structure."""
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size), int(tile_grid_size)),
    )
    if bgr_image.ndim == 2:
        enhanced = clahe.apply(bgr_image)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    # Check if frame is effectively grayscale stored as 3 channels
    if np.array_equal(bgr_image[:, :, 0], bgr_image[:, :, 1]) and np.array_equal(
        bgr_image[:, :, 1], bgr_image[:, :, 2]
    ):
        enhanced = clahe.apply(bgr_image[:, :, 0])
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_bgr_stages(
    bgr_image: np.ndarray,
    config: PreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Run full 6-step preprocessing and return visual stages plus normalized PyTorch tensor."""
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError("Input image is empty.")

    cfg = (config or PreprocessingConfig()).validated()

    # Preserve original raw frame
    original_bgr = bgr_image.copy()

    # Step 1: Median filtering
    median_bgr = apply_median_filtering(original_bgr, cfg.median_kernel_size)

    # Step 2: CLAHE contrast enhancement
    clahe_bgr = apply_clahe(median_bgr, cfg.clahe_clip_limit, cfg.clahe_tile_grid_size)

    # Step 3: Resize to 224 x 224
    resized_bgr = cv2.resize(
        clahe_bgr,
        (cfg.target_width, cfg.target_height),
        interpolation=cv2.INTER_AREA
        if (original_bgr.shape[0] > cfg.target_height or original_bgr.shape[1] > cfg.target_width)
        else cv2.INTER_LINEAR,
    )

    # Step 4: Channel conversion (BGR -> RGB, 3 channels)
    rgb_uint8 = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

    # Step 5: Pixel normalization to [0, 1]
    rgb_float_01 = rgb_uint8.astype(np.float32) / 255.0

    # Step 6: Model input normalization (single-pass ImageNet standardization, avoiding duplicate normalization)
    mean = np.array(cfg.imagenet_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(cfg.imagenet_std, dtype=np.float32).reshape(1, 1, 3)
    normalized_hwc = (rgb_float_01 - mean) / std
    tensor_chw = torch.from_numpy(np.transpose(normalized_hwc, (2, 0, 1))).contiguous()

    return {
        "original_bgr": original_bgr,
        "median_bgr": median_bgr,
        "clahe_bgr": clahe_bgr,
        "final_rgb_uint8": rgb_uint8,
        "pixel_normalized_01": rgb_float_01,
        "model_tensor": tensor_chw,
        "config": cfg.to_dict(),
    }


def preprocess_file_for_model(
    image_path: Path,
    config: PreprocessingConfig | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Load an image from disk and preprocess it identically for training or inference."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError(f"Failed to read image at {image_path}")
    stages = preprocess_bgr_stages(bgr, config)
    return stages["model_tensor"], stages


def save_preprocessing_stage_images(
    image_path: Path,
    output_dir: Path,
    frame_prefix: str,
    config: PreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Process one frame and save all visual comparison stage images without modifying the original."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError(f"Failed to read frame image: {image_path}")

    stages = preprocess_bgr_stages(bgr, config)

    orig_out = output_dir / f"{frame_prefix}_original.png"
    median_out = output_dir / f"{frame_prefix}_median.png"
    clahe_out = output_dir / f"{frame_prefix}_clahe.png"
    final_out = output_dir / f"{frame_prefix}_final.png"

    cv2.imwrite(str(orig_out), stages["original_bgr"])
    cv2.imwrite(str(median_out), stages["median_bgr"])
    cv2.imwrite(str(clahe_out), stages["clahe_bgr"])
    cv2.imwrite(str(final_out), cv2.cvtColor(stages["final_rgb_uint8"], cv2.COLOR_RGB2BGR))

    return {
        "original_path": orig_out,
        "median_path": median_out,
        "clahe_path": clahe_out,
        "final_path": final_out,
        "pixel_range": [
            float(stages["pixel_normalized_01"].min()),
            float(stages["pixel_normalized_01"].max()),
        ],
        "tensor_shape": list(stages["model_tensor"].shape),
        "config": stages["config"],
    }

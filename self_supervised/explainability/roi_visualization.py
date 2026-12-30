import numpy as np
import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "explainability"
TEST = BASE / "experiment_2"

names = np.load(
    TEST / "results" / "test_filenames.npy"
)

image = cv2.imread(
    str(TEST / "test_frames" / str(names[0]))
)

assert image is not None

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image, (224, 224))

heatmap = np.load(
    OUTPUT / "similarity_heatmap.npy"
)

assert heatmap.shape == (224, 224)
assert np.isfinite(heatmap).all()

# Adjustable manual ROI parameters
center_x = 0.50
center_y = 0.65
width = 0.36
height = 0.28
strength = 0.85
opacity = 0.45

y, x = np.mgrid[0:224, 0:224]
x = x / 223
y = y / 223

mask = np.exp(
    -0.5 * (
        ((x - center_x) / (width / 2)) ** 2
        + ((y - center_y) / (height / 2)) ** 2
    )
)

soft_mask = (1 - strength) + strength * mask

guided_heatmap = heatmap * soft_mask

def create_overlay(cam):
    colored = cv2.applyColorMap(
        np.uint8(255 * np.clip(cam, 0, 1)),
        cv2.COLORMAP_JET
    )

    colored = cv2.cvtColor(
        colored, cv2.COLOR_BGR2RGB
    )

    alpha = opacity * cam[..., None]

    return np.uint8(
        image * (1 - alpha) + colored * alpha
    )

original_overlay = create_overlay(heatmap)
guided_overlay = create_overlay(guided_heatmap)

fig, axes = plt.subplots(1, 5, figsize=(20, 5))

axes[0].imshow(image)
axes[0].set_title("Original Echocardiogram")

axes[1].imshow(image)
axes[1].add_patch(
    Ellipse(
        (center_x * 223, center_y * 223),
        width * 223,
        height * 223,
        edgecolor="lime",
        facecolor="none",
        linewidth=2
    )
)
axes[1].set_title("Manual ROI")

axes[2].imshow(mask, cmap="gray", vmin=0, vmax=1)
axes[2].set_title("Gaussian ROI Mask")

axes[3].imshow(original_overlay)
axes[3].set_title("Original Grad-CAM")

axes[4].imshow(guided_overlay)
axes[4].set_title("ROI-Guided Grad-CAM")

for ax in axes:
    ax.axis("off")

fig.suptitle(
    "Manual Valve-Region ROI Guided Visualization",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    OUTPUT / "roi_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

np.save(OUTPUT / "roi_mask.npy", mask)
np.save(
    OUTPUT / "roi_guided_heatmap.npy",
    guided_heatmap
)

assert np.all(guided_heatmap <= heatmap + 1e-7)

print("ROI-Guided Visualization")
print("ROI center:", center_x, center_y)
print("ROI width:", width)
print("ROI height:", height)
print("Mask strength:", strength)
print("Heatmap shape:", guided_heatmap.shape)
print("Original heatmap preserved: True")
print("Outside-region attenuation: PASSED")
print("Saved: roi_comparison.png")
print("ROI visualization completed!")

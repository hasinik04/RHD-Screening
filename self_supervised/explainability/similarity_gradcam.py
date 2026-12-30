import sys
import torch
import numpy as np
import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch.nn.functional as F

from pathlib import Path
from torchvision import transforms
from torchvision.models import efficientnet_b0

BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "explainability"

sys.path.insert(0, str(BASE))

from ssl_dataset import EchoSSLDataset

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DB = BASE / "retrieval"
TEST = BASE / "experiment_2"

reference_features = np.load(DB / "reference_features.npy")
reference_names = np.load(DB / "reference_filenames.npy")

test_features = np.load(
    TEST / "results" / "test_experiment_1_features.npy"
)

test_names = np.load(
    TEST / "results" / "test_filenames.npy"
)

query_name = str(test_names[0])
query_path = TEST / "test_frames" / query_name

query_feature = test_features[0]
query_feature = query_feature / np.linalg.norm(query_feature)

scores = reference_features @ query_feature
best_index = int(np.argmax(scores))

reference = torch.tensor(
    reference_features[best_index],
    dtype=torch.float32,
    device=device
).unsqueeze(0)

model = efficientnet_b0(weights=None)
model.classifier = torch.nn.Identity()

state = torch.load(
    BASE / "experiment_1" / "weights" / "ssl_efficientnet_b0.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state, strict=True)
model = model.to(device).eval()

source = EchoSSLDataset(TEST / "test_frames")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

image = source.preprocess(query_path)
x = transform(image).unsqueeze(0).to(device)

captured = {}

def capture_activation(module, inputs, output):
    captured["activation"] = output
    output.retain_grad()

hook = model.features[-1].register_forward_hook(
    capture_activation
)

model.zero_grad(set_to_none=True)

features = model(x)

similarity = F.cosine_similarity(
    features, reference, dim=1
)

similarity.backward()

activation = captured["activation"].detach()
gradients = captured["activation"].grad.detach()

assert torch.isfinite(gradients).all()

weights = gradients.mean(
    dim=(2, 3), keepdim=True
)

cam = torch.relu(
    (weights * activation).sum(dim=1)
)

cam = cam.squeeze().cpu().numpy()

assert np.isfinite(cam).all()

cam_range = float(cam.max() - cam.min())
valid_heatmap = cam_range > 1e-12

if valid_heatmap:
    cam = (cam - cam.min()) / cam_range
else:
    cam = np.zeros_like(cam)

hook.remove()

original = cv2.imread(str(query_path))
original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
original = cv2.resize(original, (224, 224))

heatmap = cv2.resize(cam, (224, 224))

colored = cv2.applyColorMap(
    np.uint8(255 * heatmap),
    cv2.COLORMAP_JET
)

colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

if valid_heatmap:
    overlay = cv2.addWeighted(
        original, 0.55, colored, 0.45, 0
    )
else:
    overlay = original.copy()

reference_image = cv2.imread(
    str(BASE / "frames" / str(reference_names[best_index]))
)

reference_image = cv2.cvtColor(
    reference_image, cv2.COLOR_BGR2RGB
)

fig, axes = plt.subplots(1, 4, figsize=(16, 5))

axes[0].imshow(original)
axes[0].set_title("Query Echocardiogram")

axes[1].imshow(reference_image)
axes[1].set_title("Retrieved Reference")

axes[2].imshow(
    heatmap, cmap="jet", vmin=0, vmax=1
)
axes[2].set_title(
    "Similarity Grad-CAM" if valid_heatmap
    else "No usable heatmap"
)

axes[3].imshow(overlay)
axes[3].set_title("Grad-CAM Overlay")

for ax in axes:
    ax.axis("off")

fig.suptitle(
    "Similarity-Targeted Grad-CAM - Research Visualization"
)

plt.tight_layout()

plt.savefig(
    OUTPUT / "gradcam_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

np.save(OUTPUT / "similarity_heatmap.npy", heatmap)

print("Similarity-Targeted Grad-CAM")
print("Device:", device)
print("Query:", query_name)
print("Reference:", reference_names[best_index])
print("Cosine similarity:", similarity.item())
print("Gradients finite:", torch.isfinite(gradients).all().item())
print("Gradient norm:", gradients.norm().item())
print("Raw heatmap range:", cam_range)
print("Non-constant heatmap:", valid_heatmap)
print("Heatmap shape:", heatmap.shape)
print("Saved: gradcam_comparison.png")
print("Saved: similarity_heatmap.npy")
print("Grad-CAM execution completed!")

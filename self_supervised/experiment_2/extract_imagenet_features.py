import torch
import numpy as np

from pathlib import Path
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)
from torch.utils.data import DataLoader
from tqdm import tqdm
from extract_features import ValidationDataset

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

dataset = ValidationDataset()

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

model = efficientnet_b0(
    weights=EfficientNet_B0_Weights.DEFAULT
)

model.classifier = torch.nn.Identity()
model = model.to(device)
model.eval()

features = []
filenames = []

print("ImageNet Feature Extraction")
print("Device:", device)
print("Validation images:", len(dataset))

with torch.inference_mode():

    for images, names in tqdm(loader):

        images = images.to(device)
        output = model(images)

        features.append(output.cpu().numpy())
        filenames.extend(names)

features = np.concatenate(features, axis=0)
filenames = np.asarray(filenames)

assert features.shape == (len(dataset), 1280)
assert np.isfinite(features).all()

reference_names = np.load(
    RESULTS_DIR / "validation_filenames.npy"
)

assert np.array_equal(
    filenames,
    reference_names
)

np.save(
    RESULTS_DIR / "imagenet_features.npy",
    features
)

print("\nImageNet feature extraction completed!")
print("Feature shape:", features.shape)
print("All features finite:", np.isfinite(features).all())
print("Validation alignment: PASSED")
print("Saved: imagenet_features.npy")

import torch
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from ssl_dataset import EchoSSLDataset
from tqdm import tqdm

BASE = Path(__file__).resolve().parent
FRAMES = BASE / "test_frames"
RESULTS = BASE / "results"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class TestDataset(Dataset):
    def __init__(self):
        self.source = EchoSSLDataset(FRAMES)
        self.paths = self.source.image_paths
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = self.source.preprocess(path)
        return self.transform(image), path.name

dataset = TestDataset()
assert len(dataset) == 2000

loader = DataLoader(
    dataset, batch_size=8,
    shuffle=False, num_workers=0
)

models = [
    ("random", None),
    ("experiment_1", BASE.parent / "experiment_1" / "weights" / "ssl_efficientnet_b0.pth"),
    ("experiment_2", BASE / "weights" / "ssl_efficientnet_b0.pth"),
    ("imagenet", "imagenet")
]

print("Independent Test Feature Extraction")
print("Device:", device)
print("Test frames:", len(dataset))

# Reproduce the original random baseline initialization.
torch.manual_seed(42)
_ = efficientnet_b0(weights=None)
del _

reference_names = None

for name, weights in models:

    print("\nExtracting:", name)

    if weights == "imagenet":
        model = efficientnet_b0(
            weights=EfficientNet_B0_Weights.DEFAULT
        )
    else:
        model = efficientnet_b0(weights=None)

    model.classifier = torch.nn.Identity()

    if weights is not None and weights != "imagenet":
        state = torch.load(
            weights, map_location="cpu",
            weights_only=True
        )
        model.load_state_dict(state, strict=True)

    model = model.to(device).eval()

    features = []
    filenames = []

    with torch.inference_mode():
        for images, names in tqdm(loader):
            output = model(images.to(device))
            features.append(output.cpu().numpy())
            filenames.extend(names)

    features = np.concatenate(features, axis=0)
    filenames = np.asarray(filenames)

    assert features.shape == (2000, 1280)
    assert np.isfinite(features).all()

    if reference_names is None:
        reference_names = filenames
    else:
        assert np.array_equal(reference_names, filenames)

    np.save(RESULTS / f"test_{name}_features.npy", features)

    print("Feature shape:", features.shape)
    print("All features finite:", np.isfinite(features).all())

    del model
    torch.cuda.empty_cache()

np.save(RESULTS / "test_filenames.npy", reference_names)

print("\nIndependent test feature extraction completed!")
print("All four encoders processed successfully.")

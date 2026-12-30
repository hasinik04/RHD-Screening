import torch
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_b0
from ssl_dataset import EchoSSLDataset
from tqdm import tqdm

BASE = Path(__file__).resolve().parent
FRAMES = BASE / "frames"
OUTPUT = BASE / "retrieval"

OUTPUT.mkdir(exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

class RetrievalDataset(Dataset):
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

dataset = RetrievalDataset()

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

model = efficientnet_b0(weights=None)
model.classifier = torch.nn.Identity()

weights = torch.load(
    BASE / "experiment_1" / "weights" / "ssl_efficientnet_b0.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(weights, strict=True)
model = model.to(device).eval()

features = []
filenames = []

print("Building Retrieval Feature Database")
print("Device:", device)
print("Reference images:", len(dataset))

with torch.inference_mode():
    for images, names in tqdm(loader):
        output = model(images.to(device))
        output = torch.nn.functional.normalize(
            output, p=2, dim=1
        )

        features.append(output.cpu().numpy())
        filenames.extend(names)

features = np.concatenate(features, axis=0)

assert features.shape == (len(dataset), 1280)
assert np.isfinite(features).all()
assert np.allclose(
    np.linalg.norm(features, axis=1), 1.0,
    atol=1e-5
)

np.save(OUTPUT / "reference_features.npy", features)
np.save(OUTPUT / "reference_filenames.npy", np.asarray(filenames))

print("\nRetrieval database created successfully!")
print("Feature shape:", features.shape)
print("All features finite:", np.isfinite(features).all())
print("L2 normalization: PASSED")
print("Database location:", OUTPUT)

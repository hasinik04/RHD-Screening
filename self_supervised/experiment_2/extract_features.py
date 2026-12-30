import torch
import numpy as np

from pathlib import Path
from torchvision import transforms
from torchvision.models import efficientnet_b0
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from ssl_dataset import EchoSSLDataset

BASE_DIR = Path(__file__).resolve().parent
FRAMES_DIR = BASE_DIR.parent / "validation_frames"
WEIGHTS = BASE_DIR / "weights" / "ssl_efficientnet_b0.pth"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


class ValidationDataset(Dataset):

    def __init__(self):

        self.source = EchoSSLDataset(FRAMES_DIR)
        self.image_paths = self.source.image_paths

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        path = self.image_paths[index]
        image = self.source.preprocess(path)

        return self.transform(image), path.name


def main():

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

    model = efficientnet_b0(weights=None)
    model.classifier = torch.nn.Identity()

    state = torch.load(
        WEIGHTS,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state, strict=True)
    model = model.to(device)
    model.eval()

    features = []
    filenames = []

    print("Experiment 2 Feature Extraction")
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
        BASE_DIR.parent / "experiment_1" /
        "results" / "validation_filenames.npy"
    )

    assert np.array_equal(filenames, reference_names), (
        "Validation filenames do not match Experiment 1"
    )

    np.save(
        RESULTS_DIR / "ssl_features.npy",
        features
    )

    np.save(
        RESULTS_DIR / "validation_filenames.npy",
        filenames
    )

    print("\nFeature extraction completed successfully!")
    print("Feature shape:", features.shape)
    print("All features finite:", np.isfinite(features).all())
    print("Experiment 1 validation alignment: PASSED")
    print("Results saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()

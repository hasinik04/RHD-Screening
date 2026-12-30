import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from torchvision import transforms
from torchvision.models import efficientnet_b0
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from ssl_dataset import EchoSSLDataset

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

class ValidationDataset(Dataset):

    def __init__(self):

        self.dataset = EchoSSLDataset(
            BASE_DIR / "validation_frames"
        )

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):

        path = self.dataset.image_paths[index]
        image = self.dataset.preprocess(path)

        return self.transform(image), path.name


def create_encoder(pretrained=False):

    model = efficientnet_b0(weights=None)
    model.classifier = nn.Identity()

    if pretrained:

        weights = torch.load(
            BASE_DIR / "weights" / "ssl_efficientnet_b0.pth",
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(weights, strict=True)

    return model.to(device).eval()


def extract_features(model, loader, name):

    features = []
    filenames = []

    with torch.inference_mode():

        for images, names in tqdm(loader, desc=name):

            images = images.to(device)
            output = model(images)

            features.append(output.cpu().numpy())
            filenames.extend(names)

    features = np.concatenate(features, axis=0)

    if not np.isfinite(features).all():
        raise RuntimeError("Non-finite features detected")

    return features, filenames


def main():

    dataset = ValidationDataset()

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0
    )

    print("Device:", device)
    print("Validation images:", len(dataset))

    pretrained_model = create_encoder(pretrained=True)

    ssl_features, filenames = extract_features(
        pretrained_model,
        loader,
        "Pretrained encoder"
    )

    del pretrained_model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    random_model = create_encoder(pretrained=False)

    random_features, random_names = extract_features(
        random_model,
        loader,
        "Untrained encoder"
    )

    assert filenames == random_names

    np.save(
        RESULTS_DIR / "ssl_features.npy",
        ssl_features
    )

    np.save(
        RESULTS_DIR / "random_features.npy",
        random_features
    )

    np.save(
        RESULTS_DIR / "validation_filenames.npy",
        np.array(filenames)
    )

    print("\nFeature extraction completed!")
    print("Pretrained features:", ssl_features.shape)
    print("Untrained features:", random_features.shape)
    print("All features finite: True")
    print("Features saved successfully!")


if __name__ == "__main__":
    main()

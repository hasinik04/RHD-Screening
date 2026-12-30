
import cv2
import torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class EchoSSLDataset(Dataset):

    def __init__(self, frames_dir):

        self.image_paths = sorted(
            Path(frames_dir).glob("*.png")
        )

        if not self.image_paths:
            raise ValueError("No PNG images found.")

        self.clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),

            transforms.RandomRotation(10),

            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.image_paths)

    def preprocess(self, image_path):

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Unable to read {image_path}"
            )

        image = cv2.medianBlur(image, 3)

        lab = cv2.cvtColor(
            image, cv2.COLOR_BGR2LAB
        )

        l, a, b = cv2.split(lab)

        l = self.clahe.apply(l)

        lab = cv2.merge((l, a, b))

        image = cv2.cvtColor(
            lab, cv2.COLOR_LAB2RGB
        )

        return Image.fromarray(image)

    def __getitem__(self, index):

        image = self.preprocess(
            self.image_paths[index]
        )

        view1 = self.transform(image)
        view2 = self.transform(image)

        return view1, view2


if __name__ == "__main__":

    frames_dir = (
        Path(__file__).resolve().parent / "frames"
    )

    dataset = EchoSSLDataset(frames_dir)

    view1, view2 = dataset[0]

    print("Dataset loaded successfully!")
    print("Total images:", len(dataset))
    print("View 1 shape:", view1.shape)
    print("View 2 shape:", view2.shape)
    print("All values finite:",
          bool(torch.isfinite(view1).all()
               and torch.isfinite(view2).all()))
    print("Views different:",
          not torch.equal(view1, view2))
    print("Preprocessing and augmentation completed!")

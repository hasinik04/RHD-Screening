import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0


class SimCLR(nn.Module):
    def __init__(self, projection_dim=128):
        super().__init__()

        self.encoder = efficientnet_b0(weights=None)
        feature_dim = self.encoder.classifier[1].in_features
        self.encoder.classifier = nn.Identity()

        self.projector = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, projection_dim)
        )

    def forward(self, x):
        features = self.encoder(x)
        projections = self.projector(features)
        projections = F.normalize(projections, dim=1)
        return features, projections


def nt_xent_loss(z1, z2, temperature=0.5):
    batch_size = z1.size(0)

    if batch_size < 2:
        raise ValueError("Batch size must be at least 2.")

    z = torch.cat([z1, z2], dim=0)
    z = F.normalize(z, dim=1)

    similarity = torch.matmul(z, z.T) / temperature

    mask = torch.eye(
        2 * batch_size,
        dtype=torch.bool,
        device=z.device
    )

    similarity = similarity.masked_fill(mask, float("-inf"))

    targets = (
        torch.arange(2 * batch_size, device=z.device)
        + batch_size
    ) % (2 * batch_size)

    return F.cross_entropy(similarity, targets)


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = SimCLR().to(device)

    x1 = torch.randn(2, 3, 224, 224).to(device)
    x2 = torch.randn(2, 3, 224, 224).to(device)

    features, z1 = model(x1)
    _, z2 = model(x2)

    loss = nt_xent_loss(z1, z2)
    loss.backward()

    print("SimCLR model created successfully!")
    print("Device:", device)
    print("Feature shape:", features.shape)
    print("Projection shape:", z1.shape)
    print("Contrastive loss:", loss.item())
    print("Finite loss:", torch.isfinite(loss).item())
    print("Backward pass completed successfully!")

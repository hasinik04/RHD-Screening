import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

ssl = np.load(RESULTS_DIR / "ssl_features.npy")
random = np.load(RESULTS_DIR / "random_features.npy")
names = np.load(RESULTS_DIR / "validation_filenames.npy")

df = pd.read_csv(BASE_DIR / "validation_subset.csv")

ef_map = {
    Path(str(row["FileName"])).stem: float(row["EF"])
    for _, row in df.iterrows()
}

video_ids = [
    name.rsplit("_frame_", 1)[0]
    for name in names
]

ef = np.array([ef_map[v] for v in video_ids])

ssl_pca = PCA(n_components=2)
random_pca = PCA(n_components=2)

ssl_2d = ssl_pca.fit_transform(ssl)
random_2d = random_pca.fit_transform(random)

np.save(RESULTS_DIR / "ssl_pca.npy", ssl_2d)
np.save(RESULTS_DIR / "random_pca.npy", random_2d)

fig, axes = plt.subplots(
    1, 2, figsize=(14, 6),
    constrained_layout=True
)

for ax, features, title, pca in [
    (axes[0], random_2d, "Untrained EfficientNet-B0", random_pca),
    (axes[1], ssl_2d, "SimCLR Pretrained EfficientNet-B0", ssl_pca)
]:

    scatter = ax.scatter(
        features[:, 0],
        features[:, 1],
        c=ef,
        cmap="viridis",
        vmin=ef.min(),
        vmax=ef.max(),
        s=10,
        alpha=0.7
    )

    variance = pca.explained_variance_ratio_ * 100

    ax.set_title(title)
    ax.set_xlabel(f"PC1 ({variance[0]:.2f}%)")
    ax.set_ylabel(f"PC2 ({variance[1]:.2f}%)")
    ax.grid(alpha=0.2)

fig.colorbar(
    scatter,
    ax=axes,
    label="Ejection Fraction (%)"
)

fig.suptitle(
    "PCA Comparison of Echocardiographic Features"
)

plt.savefig(
    RESULTS_DIR / "pca_comparison.png",
    dpi=200
)

plt.close()

print("PCA visualization completed!")
print("Pretrained PCA shape:", ssl_2d.shape)
print("Untrained PCA shape:", random_2d.shape)

print(
    "Pretrained explained variance:",
    ssl_pca.explained_variance_ratio_.sum() * 100
)

print(
    "Untrained explained variance:",
    random_pca.explained_variance_ratio_.sum() * 100
)

print("PCA comparison graph saved successfully!")

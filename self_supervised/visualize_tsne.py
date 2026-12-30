import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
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

ef = np.array([
    ef_map[name.rsplit("_frame_", 1)[0]]
    for name in names
])

def compute_tsne(features, name):

    print("Processing:", name)

    features = features.astype(np.float64)
    features = features - features.mean(axis=0)

    scale = np.sqrt(np.mean(features ** 2))

    if scale == 0:
        raise ValueError("Constant features detected")

    features = features / scale

    reduced = PCA(
        n_components=50,
        random_state=42
    ).fit_transform(features)

    embedding = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        max_iter=1000,
        random_state=42
    ).fit_transform(reduced)

    return embedding

random_2d = compute_tsne(
    random, "Untrained encoder"
)

ssl_2d = compute_tsne(
    ssl, "SimCLR pretrained encoder"
)

np.save(RESULTS_DIR / "random_tsne.npy", random_2d)
np.save(RESULTS_DIR / "ssl_tsne.npy", ssl_2d)

fig, axes = plt.subplots(
    1, 2, figsize=(14, 6),
    constrained_layout=True
)

for ax, embedding, title in [
    (axes[0], random_2d, "Untrained EfficientNet-B0"),
    (axes[1], ssl_2d, "SimCLR Pretrained EfficientNet-B0")
]:

    scatter = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=ef,
        cmap="viridis",
        vmin=ef.min(),
        vmax=ef.max(),
        s=10,
        alpha=0.7
    )

    ax.set_title(title)
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.grid(alpha=0.2)

fig.colorbar(
    scatter,
    ax=axes,
    label="Ejection Fraction (%)"
)

fig.suptitle(
    "t-SNE Comparison of Echocardiographic Features"
)

plt.savefig(
    RESULTS_DIR / "tsne_comparison.png",
    dpi=200
)

plt.close()

print("\nt-SNE visualization completed!")
print("Pretrained t-SNE shape:", ssl_2d.shape)
print("Untrained t-SNE shape:", random_2d.shape)
print("t-SNE comparison graph saved successfully!")

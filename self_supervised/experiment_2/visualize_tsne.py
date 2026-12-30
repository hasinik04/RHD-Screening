import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent

EXP1 = ROOT / "experiment_1" / "results"
EXP2 = BASE_DIR / "results"

filenames = np.load(EXP2 / "validation_filenames.npy")

assert np.array_equal(
    filenames,
    np.load(EXP1 / "validation_filenames.npy")
)

metadata = pd.read_csv(ROOT / "validation_subset.csv")

ef_mapping = {
    Path(str(row["FileName"])).stem: float(row["EF"])
    for _, row in metadata.iterrows()
}

ef_values = np.array([
    ef_mapping[name.rsplit("_frame_", 1)[0]]
    for name in filenames
])

models = [
    (
        "Untrained EfficientNet-B0",
        np.load(EXP1 / "random_features.npy"),
        "random"
    ),
    (
        "Experiment 1 - SimCLR",
        np.load(EXP1 / "ssl_features.npy"),
        "experiment_1"
    ),
    (
        "Experiment 2 - SimCLR",
        np.load(EXP2 / "ssl_features.npy"),
        "experiment_2"
    )
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5.5),
    constrained_layout=True
)

for ax, (name, features, key) in zip(axes, models):

    print("\nProcessing:", name, flush=True)

    assert features.shape == (len(filenames), 1280)
    assert np.isfinite(features).all()

    features = features.astype(np.float64)

    features = features - features.mean(
        axis=0, keepdims=True
    )

    scale = np.sqrt(np.mean(features ** 2))

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid feature scale")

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

    assert np.isfinite(embedding).all()

    scatter = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=ef_values,
        cmap="viridis",
        vmin=ef_values.min(),
        vmax=ef_values.max(),
        s=10,
        alpha=0.75
    )

    ax.set_title(name)
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.grid(alpha=0.2)

    np.save(
        EXP2 / f"{key}_tsne.npy",
        embedding
    )

    print("Embedding shape:", embedding.shape)
    print("Completed:", name)

fig.colorbar(
    scatter,
    ax=axes.tolist(),
    label="Ejection Fraction (%)",
    shrink=0.85
)

fig.suptitle(
    "t-SNE Comparison of Echocardiographic Features",
    fontsize=16
)

fig.savefig(
    EXP2 / "tsne_comparison.png",
    dpi=250,
    bbox_inches="tight"
)

plt.close(fig)

print("\nt-SNE visualization completed successfully!")
print("Graph saved: tsne_comparison.png")

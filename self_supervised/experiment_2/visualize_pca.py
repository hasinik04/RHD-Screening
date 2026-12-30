import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.decomposition import PCA

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent

EXP1 = ROOT / "experiment_1" / "results"
EXP2 = BASE_DIR / "results"

random_features = np.load(EXP1 / "random_features.npy")
exp1_features = np.load(EXP1 / "ssl_features.npy")
exp2_features = np.load(EXP2 / "ssl_features.npy")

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

video_ids = [
    name.rsplit("_frame_", 1)[0]
    for name in filenames
]

ef_values = np.array([
    ef_mapping[video_id]
    for video_id in video_ids
])

models = [
    ("Untrained EfficientNet-B0", random_features, "random"),
    ("Experiment 1 - SimCLR", exp1_features, "experiment_1"),
    ("Experiment 2 - SimCLR", exp2_features, "experiment_2")
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5.5),
    constrained_layout=True
)

results = []

for ax, (name, features, key) in zip(axes, models):

    assert features.shape == (len(filenames), 1280)
    assert np.isfinite(features).all()

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(features)

    variance = pca.explained_variance_ratio_ * 100

    scatter = ax.scatter(
        reduced[:, 0],
        reduced[:, 1],
        c=ef_values,
        cmap="viridis",
        vmin=ef_values.min(),
        vmax=ef_values.max(),
        s=10,
        alpha=0.75
    )

    ax.set_title(name)
    ax.set_xlabel(f"PC1 ({variance[0]:.2f}%)")
    ax.set_ylabel(f"PC2 ({variance[1]:.2f}%)")
    ax.grid(alpha=0.2)

    np.save(EXP2 / f"{key}_pca.npy", reduced)

    results.append({
        "model": name,
        "PC1_variance_percent": variance[0],
        "PC2_variance_percent": variance[1],
        "total_variance_percent": variance.sum()
    })

    print(f"\n{name}")
    print(f"PC1 variance: {variance[0]:.4f}%")
    print(f"PC2 variance: {variance[1]:.4f}%")
    print(f"Total explained variance: {variance.sum():.4f}%")

fig.colorbar(
    scatter,
    ax=axes.tolist(),
    label="Ejection Fraction (%)",
    shrink=0.85
)

fig.suptitle(
    "PCA Comparison of Echocardiographic Features",
    fontsize=16
)

fig.savefig(
    EXP2 / "pca_comparison.png",
    dpi=250,
    bbox_inches="tight"
)

plt.close(fig)

pd.DataFrame(results).to_csv(
    EXP2 / "pca_results.csv",
    index=False
)

print("\nPCA visualization completed successfully!")
print("Graph saved: pca_comparison.png")
print("Results saved: pca_results.csv")

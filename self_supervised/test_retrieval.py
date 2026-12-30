import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

BASE = Path(__file__).resolve().parent
DB = BASE / "retrieval"
TEST = BASE / "experiment_2"
RESULTS = TEST / "results"

reference_features = np.load(DB / "reference_features.npy")
reference_names = np.load(DB / "reference_filenames.npy")

test_features = np.load(
    RESULTS / "test_experiment_1_features.npy"
)

test_names = np.load(
    RESULTS / "test_filenames.npy"
)

query_index = 0
query = test_features[query_index]
query_name = str(test_names[query_index])

norm = np.linalg.norm(query)
assert norm > 0

query = query / norm

scores = reference_features @ query
ranked_indices = np.argsort(-scores)

def video_id(name):
    return Path(str(name)).stem.rsplit("_frame_", 1)[0]

selected = []
seen_videos = {video_id(query_name)}

for idx in ranked_indices:

    vid = video_id(reference_names[idx])

    if vid in seen_videos:
        continue

    selected.append(idx)
    seen_videos.add(vid)

    if len(selected) == 5:
        break

assert len(selected) == 5

print("Similar Echocardiogram Retrieval")
print("Query image:", query_name)

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

query_image = Image.open(
    TEST / "test_frames" / query_name
)

axes.flat[0].imshow(query_image, cmap="gray")
axes.flat[0].set_title("Query Image")
axes.flat[0].axis("off")

for rank, idx in enumerate(selected, start=1):

    name = str(reference_names[idx])
    score = float(scores[idx])

    print(f"Rank {rank}: {name} | Similarity: {score:.6f}")

    image = Image.open(BASE / "frames" / name)

    axes.flat[rank].imshow(image, cmap="gray")
    axes.flat[rank].set_title(
        f"Rank {rank}\nCosine similarity: {score:.4f}"
    )
    axes.flat[rank].axis("off")

fig.suptitle(
    "SimCLR-Based Echocardiogram Retrieval",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    DB / "retrieval_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nRetrieval completed successfully!")
print("Distinct reference videos: 5")
print("Same-video matches: Excluded")
print("Saved: retrieval_comparison.png")

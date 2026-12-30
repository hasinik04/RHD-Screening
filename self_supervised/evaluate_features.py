import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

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

video_ids = np.array([
    name.rsplit("_frame_", 1)[0]
    for name in names
])

unique_videos = np.unique(video_ids)

def aggregate(features):

    return np.array([
        features[video_ids == video].mean(axis=0)
        for video in unique_videos
    ], dtype=np.float64)

ssl_video = aggregate(ssl)
random_video = aggregate(random)

ef = np.array([
    ef_map[video] for video in unique_videos
])

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for name, features in [
    ("Untrained EfficientNet-B0", random_video),
    ("SimCLR Pretrained EfficientNet-B0", ssl_video)
]:

    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0)
    )

    predictions = cross_val_predict(
        model, features, ef, cv=cv
    )

    mae = mean_absolute_error(ef, predictions)
    rmse = np.sqrt(mean_squared_error(ef, predictions))
    r2 = r2_score(ef, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print("\nModel:", name)
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

baseline = np.zeros_like(ef)

for train_idx, test_idx in cv.split(ef):
    baseline[test_idx] = ef[train_idx].mean()

results.append({
    "Model": "Mean EF Baseline",
    "MAE": mean_absolute_error(ef, baseline),
    "RMSE": np.sqrt(mean_squared_error(ef, baseline)),
    "R2": r2_score(ef, baseline)
})

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR / "feature_evaluation.csv",
    index=False
)

print("\nVideos evaluated:", len(unique_videos))
print("Cross-validation folds: 5")
print("\n", results_df.to_string(index=False))
print("\nFeature evaluation completed!")

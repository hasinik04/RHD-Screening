import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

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

video_ids = np.array([
    name.rsplit("_frame_", 1)[0]
    for name in filenames
])

unique_videos = np.unique(video_ids)

y = np.array([
    ef_mapping[video]
    for video in unique_videos
])

models = [
    (
        "Untrained EfficientNet-B0",
        np.load(EXP1 / "random_features.npy")
    ),
    (
        "Experiment 1 - SimCLR",
        np.load(EXP1 / "ssl_features.npy")
    ),
    (
        "Experiment 2 - SimCLR",
        np.load(EXP2 / "ssl_features.npy")
    )
]

models.append(("ImageNet EfficientNet-B0", np.load(EXP2 / "imagenet_features.npy")))

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

splits = list(cv.split(unique_videos))

results = []

predictions = pd.DataFrame({
    "video_id": unique_videos,
    "actual_ef": y
})


def evaluate(name, actual, predicted):

    return {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }


print("Quantitative Feature Evaluation")
print("Validation frames:", len(filenames))
print("Distinct videos:", len(unique_videos))
print("Cross-validation folds: 5")

for name, features in models:

    assert features.shape == (len(filenames), 1280)
    assert np.isfinite(features).all()

    video_features = np.stack([
        features[video_ids == video].mean(axis=0)
        for video in unique_videos
    ])

    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0)
    )

    predicted = cross_val_predict(
        model,
        video_features,
        y,
        cv=splits
    )

    results.append(
        evaluate(name, y, predicted)
    )

    predictions[name] = predicted

    print("Completed:", name)

baseline_predictions = np.zeros_like(y)

for train_index, test_index in splits:

    baseline_predictions[test_index] = (
        y[train_index].mean()
    )

results.append(
    evaluate(
        "Mean EF Baseline",
        y,
        baseline_predictions
    )
)

predictions["Mean EF Baseline"] = baseline_predictions

results_df = pd.DataFrame(results)

results_df.to_csv(
    EXP2 / "final_feature_evaluation.csv",
    index=False
)

predictions.to_csv(
    EXP2 / "final_ef_predictions.csv",
    index=False
)

print("\nFinal Evaluation Results:\n")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nQuantitative evaluation completed!")
print("Results saved: feature_evaluation.csv")
print("Predictions saved: ef_predictions.csv")


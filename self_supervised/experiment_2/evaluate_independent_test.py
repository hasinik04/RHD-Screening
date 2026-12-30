import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
EXP1 = BASE.parent / "experiment_1" / "results"

val_names = np.load(RESULTS / "validation_filenames.npy")
test_names = np.load(RESULTS / "test_filenames.npy")

val_csv = pd.read_csv(BASE.parent / "validation_subset.csv")
test_csv = pd.read_csv(BASE / "test_subset.csv")

def aggregate(features, names, metadata):
    video_ids = np.array([
        Path(str(name)).stem.rsplit("_frame_", 1)[0]
        for name in names
    ])

    ef_map = {
        Path(str(row.FileName)).stem: float(row.EF)
        for row in metadata.itertuples()
    }

    unique_ids = np.unique(video_ids)

    X = np.array([
        features[video_ids == vid].mean(axis=0)
        for vid in unique_ids
    ])

    y = np.array([
        ef_map[vid] for vid in unique_ids
    ])

    return X, y, unique_ids

models = [
    (
        "Experiment 1 - SimCLR",
        EXP1 / "ssl_features.npy",
        RESULTS / "test_experiment_1_features.npy"
    ),
    (
        "Experiment 2 - SimCLR",
        RESULTS / "ssl_features.npy",
        RESULTS / "test_experiment_2_features.npy"
    ),
    (
        "ImageNet EfficientNet-B0",
        RESULTS / "imagenet_features.npy",
        RESULTS / "test_imagenet_features.npy"
    )
]

rows = []
predictions = {}

def evaluate(name, actual, predicted):
    rows.append({
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    })

print("Independent Test Evaluation")

for name, val_path, test_path in models:

    X_val, y_val, val_ids = aggregate(
        np.load(val_path), val_names, val_csv
    )

    X_test, y_test, test_ids = aggregate(
        np.load(test_path), test_names, test_csv
    )

    assert len(X_val) == 100
    assert len(X_test) == 100
    assert not set(val_ids).intersection(test_ids)

    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0)
    )

    model.fit(X_val, y_val)
    predicted = model.predict(X_test)

    evaluate(name, y_test, predicted)
    predictions[name] = predicted

    print("Completed:", name)

baseline = np.full(len(y_test), y_val.mean())

evaluate("Mean EF Baseline", y_test, baseline)
predictions["Mean EF Baseline"] = baseline

results = pd.DataFrame(rows)

results.to_csv(
    RESULTS / "independent_test_evaluation.csv",
    index=False
)

prediction_table = pd.DataFrame({
    "video_id": test_ids,
    "actual_ef": y_test,
    **predictions
})

prediction_table.to_csv(
    RESULTS / "independent_test_predictions.csv",
    index=False
)

print("\nRegression training videos:", len(y_val))
print("Independent test videos:", len(y_test))

print("\nIndependent Test Results:\n")
print(results.to_string(index=False))

print("\nIndependent test evaluation completed!")

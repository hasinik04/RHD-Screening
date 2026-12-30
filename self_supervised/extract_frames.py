
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

import sys

PROJECT_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "backend" / "config.py").is_file()
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import resolve_echonet_data_dir

DATA_DIR = resolve_echonet_data_dir()

if DATA_DIR is None:
    raise FileNotFoundError(
        "Configure ECHONET_DATASET_PATH before extracting frames."
    )

VIDEO_DIR = DATA_DIR / "Videos"

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "train_subset.csv"
OUTPUT_DIR = BASE_DIR / "frames"

MAX_FRAMES = 20

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)

total_saved = 0

for index, row in df.iterrows():
    video_name = str(row["FileName"])
    video_path = VIDEO_DIR / f"{video_name}.avi"

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Unable to open: {video_name}")
        cap.release()
        continue

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_count <= 0:
        cap.release()
        continue

    frame_indices = np.linspace(
        0,
        frame_count - 1,
        min(MAX_FRAMES, frame_count),
        dtype=int
    )

    saved = 0

    for frame_index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ret, frame = cap.read()

        if ret:
            filename = f"{video_name}_frame_{frame_index:04d}.png"
            output_path = OUTPUT_DIR / filename

            if cv2.imwrite(str(output_path), frame):
                saved += 1
                total_saved += 1

    cap.release()

    print(f"[{index + 1}/{len(df)}] {video_name}: {saved} frames")

print("\nFrame extraction completed!")
print(f"Total videos selected: {len(df)}")
print(f"Total frames saved: {total_saved}")
print(f"Output folder: {OUTPUT_DIR}")

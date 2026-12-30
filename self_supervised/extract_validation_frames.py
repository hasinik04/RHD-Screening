import cv2
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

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

OUTPUT_DIR = BASE_DIR / "validation_frames"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(BASE_DIR / "validation_subset.csv")

total_saved = 0
failed_videos = 0

for index, row in df.iterrows():

    video_name = Path(str(row["FileName"])).stem
    video_path = VIDEO_DIR / f"{video_name}.avi"

    cap = cv2.VideoCapture(str(video_path))

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if not cap.isOpened() or frame_count <= 0:
        print("Unable to read:", video_name)
        failed_videos += 1
        cap.release()
        continue

    frame_indices = np.linspace(
        0, frame_count - 1,
        min(20, frame_count),
        dtype=int
    )

    saved = 0

    for frame_index in frame_indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))

        success, frame = cap.read()

        if success:

            output_path = OUTPUT_DIR / (
                f"{video_name}_frame_{frame_index:04d}.png"
            )

            if cv2.imwrite(str(output_path), frame):
                saved += 1
                total_saved += 1

    cap.release()

    print(f"[{index + 1}/{len(df)}] {video_name}: {saved} frames")

print("\nValidation frame extraction completed!")
print("Total videos:", len(df))
print("Unreadable videos:", failed_videos)
print("Total frames saved:", total_saved)

"""Read-only EchoNet-Dynamic dataset discovery, metadata lookup, and safe path resolution."""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.config import DATASET_CONFIG, is_within_directory, resolve_echonet_data_dir


@lru_cache(maxsize=1)
def _load_filelist_index(csv_path_str: str) -> dict[str, dict[str, Any]]:
    """Index FileList.csv by video stem without loading video files into memory."""
    csv_path = Path(csv_path_str)
    index: dict[str, dict[str, Any]] = {}
    if not csv_path.is_file():
        return index

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            name = (row.get("FileName") or "").strip()
            if not name:
                continue
            stem = Path(name).stem
            index[stem] = {
                "file_name": name,
                "split": row.get("Split", ""),
                "fps": _safe_float(row.get("FPS")),
                "number_of_frames": _safe_int(row.get("NumberOfFrames")),
                "frame_width": _safe_int(row.get("FrameWidth")),
                "frame_height": _safe_int(row.get("FrameHeight")),
            }
    return index


def _safe_int(val: Any) -> int | None:
    try:
        return int(float(val)) if val not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _safe_float(val: Any) -> float | None:
    try:
        return float(val) if val not in (None, "") else None
    except (TypeError, ValueError):
        return None


def get_dataset_summary() -> dict[str, Any]:
    """Return EchoNet-Dynamic availability and metadata without scanning all 10k+ videos unless requested."""
    data_dir = resolve_echonet_data_dir()
    if data_dir is None:
        return {
            "available": False,
            "dataset_name": "EchoNet-Dynamic",
            "configured_path": DATASET_CONFIG.get("configured_root_path"),
            "resolved_data_path": None,
            "has_rhd_labels": False,
            "limitation": "EchoNet-Dynamic does not provide confirmed RHD-specific diagnosis labels.",
            "message": "Configured EchoNet-Dynamic dataset folder was not found.",
        }

    videos_dir = data_dir / "Videos"
    file_list_csv = data_dir / "FileList.csv"
    volume_tracings_csv = data_dir / "VolumeTracings.csv"

    return {
        "available": True,
        "dataset_name": "EchoNet-Dynamic",
        "configured_path": DATASET_CONFIG.get("configured_root_path"),
        "resolved_data_path": str(data_dir),
        "videos_dir": str(videos_dir),
        "file_list_exists": file_list_csv.is_file(),
        "volume_tracings_exists": volume_tracings_csv.is_file(),
        "has_rhd_labels": False,
        "read_only": True,
        "limitation": (
            "EchoNet-Dynamic does not provide confirmed RHD-specific diagnosis labels and is used strictly "
            "for technical testing and preprocessing experiments."
        ),
    }


def list_dataset_videos(
    limit: int = 5,
    offset: int = 0,
    search: str = "",
) -> dict[str, Any]:
    """List available EchoNet-Dynamic AVI videos (read-only) with pagination and optional search."""
    summary = get_dataset_summary()
    if not summary["available"]:
        return {**summary, "videos": [], "total_available": 0, "returned": 0}

    data_dir = Path(summary["resolved_data_path"])
    videos_dir = data_dir / "Videos"
    file_list_csv = data_dir / "FileList.csv"
    meta_index = _load_filelist_index(str(file_list_csv))

    safe_limit = max(1, min(int(limit), 50))
    safe_offset = max(0, int(offset))
    query = (search or "").strip().lower()

    matched_files: list[Path] = []
    # Stream directory entries so we don't needlessly stat all 10,030 files when only initial 5 are requested
    all_avi = sorted(p for p in videos_dir.iterdir() if p.is_file() and p.suffix.lower() == ".avi")
    if query:
        filtered = [p for p in all_avi if query in p.name.lower()]
    else:
        filtered = all_avi

    total_count = len(filtered)
    matched_files = filtered[safe_offset : safe_offset + safe_limit]

    videos: list[dict[str, Any]] = []
    for avi_path in matched_files:
        stat = avi_path.stat()
        meta = meta_index.get(avi_path.stem, {})
        fps = meta.get("fps")
        n_frames = meta.get("number_of_frames")
        duration = round(n_frames / fps, 2) if fps and n_frames and fps > 0 else None
        videos.append(
            {
                "video_name": avi_path.name,
                "video_stem": avi_path.stem,
                "file_size_bytes": stat.st_size,
                "file_size_kb": round(stat.st_size / 1024.0, 2),
                "format": "AVI",
                "split": meta.get("split") or "UNKNOWN",
                "fps": fps,
                "number_of_frames": n_frames,
                "duration_sec": duration,
                "frame_width": meta.get("frame_width"),
                "frame_height": meta.get("frame_height"),
                "rhd_label_status": "Unlabelled for RHD (EchoNet-Dynamic provides EF/volume metadata only)",
            }
        )

    return {
        **summary,
        "total_available": total_count,
        "offset": safe_offset,
        "limit": safe_limit,
        "returned": len(videos),
        "videos": videos,
    }


def resolve_dataset_video_path(video_name: str) -> Path:
    """Resolve and validate that video_name refers strictly to an AVI inside the EchoNet Videos folder."""
    summary = get_dataset_summary()
    if not summary["available"]:
        raise FileNotFoundError("EchoNet-Dynamic dataset directory is not available.")

    if not video_name or "/" in video_name or "\\" in video_name or ".." in video_name:
        raise ValueError("Invalid dataset video name.")

    videos_dir = Path(summary["resolved_data_path"]) / "Videos"
    candidate = (videos_dir / video_name).resolve()

    if not is_within_directory(candidate, videos_dir):
        raise PermissionError("Access denied: path escapes configured EchoNet-Dynamic dataset folder.")
    if candidate.suffix.lower() != ".avi" or not candidate.is_file():
        raise FileNotFoundError(f"Dataset AVI video '{video_name}' was not found.")
    return candidate

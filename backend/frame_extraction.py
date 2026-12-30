"""Video validation, uniform temporal frame extraction, and browser preview helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from backend.config import ALLOWED_IMAGE_EXTENSIONS, ALLOWED_VIDEO_EXTENSIONS, MAX_FRAMES_PER_VIDEO


@dataclass
class ExtractedFrameInfo:
    """Metadata for a single extracted echocardiogram frame."""

    frame_position: int
    source_frame_index: int
    timestamp_sec: float
    width: int
    height: int
    image_path: Path


@dataclass
class ExtractionResult:
    """Result of validating and extracting frames from an image or video."""

    input_type: str
    total_video_frames: int
    extracted_count: int
    fps: float
    duration_sec: float
    width: int
    height: int
    short_video_handled: bool
    frames: list[ExtractedFrameInfo]
    limitation_note: str


def validate_image_file(file_path: Path) -> tuple[int, int]:
    """Validate that file_path is a readable, non-corrupted image and return (width, height)."""
    ext = file_path.suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format '{ext}'. Allowed: jpg, jpeg, png.")

    try:
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValueError("Image has invalid dimensions.")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Corrupted or unreadable image file: {exc}") from exc

    bgr = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError("Corrupted or unreadable image content (OpenCV decode failed).")
    return width, height


def validate_video_file(file_path: Path) -> tuple[int, float, float, int, int]:
    """Validate a video file and return (frame_count, fps, duration_sec, width, height)."""
    ext = file_path.suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video format '{ext}'. Allowed: mp4, avi.")

    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Corrupted or unreadable video file: unable to open video stream.")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise ValueError("Corrupted video file: unable to decode initial frame.")

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        if reported_count <= 0:
            count = 1
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                count += 1
            reported_count = count

        effective_fps = fps if fps > 0 else 30.0
        duration_sec = reported_count / effective_fps if reported_count > 0 else 0.0
        return reported_count, effective_fps, duration_sec, width, height
    finally:
        cap.release()


def compute_uniform_indices(total_frames: int, max_frames: int) -> list[int]:
    """Compute sorted unique frame indices using uniform temporal sampling."""
    if total_frames <= 0:
        return []
    if total_frames <= max_frames:
        return list(range(total_frames))

    raw_indices = np.linspace(0, total_frames - 1, num=max_frames, dtype=int)
    unique_indices = sorted(set(int(i) for i in raw_indices))
    if len(unique_indices) < max_frames:
        for candidate in range(total_frames):
            if candidate not in unique_indices:
                unique_indices.append(candidate)
            if len(unique_indices) == max_frames:
                break
        unique_indices.sort()
    return unique_indices


def extract_frames_from_input(
    input_path: Path,
    output_dir: Path,
    max_frames: int = MAX_FRAMES_PER_VIDEO,
    progress_callback: Callable[[int, str], None] | None = None,
) -> ExtractionResult:
    """Extract frames from an echocardiogram image or video without modifying the source file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ext = input_path.suffix.lower()

    if ext in ALLOWED_IMAGE_EXTENSIONS:
        if progress_callback:
            progress_callback(40, "Validating single echocardiogram image")
        width, height = validate_image_file(input_path)
        bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        dest_path = output_dir / "frame_000.png"
        cv2.imwrite(str(dest_path), bgr)
        if progress_callback:
            progress_callback(100, "Image prepared (video frame extraction skipped)")
        return ExtractionResult(
            input_type="image",
            total_video_frames=1,
            extracted_count=1,
            fps=0.0,
            duration_sec=0.0,
            width=width,
            height=height,
            short_video_handled=False,
            frames=[
                ExtractedFrameInfo(
                    frame_position=0,
                    source_frame_index=0,
                    timestamp_sec=0.0,
                    width=width,
                    height=height,
                    image_path=dest_path,
                )
            ],
            limitation_note="Single-frame image input; temporal cardiac cycle information is not available.",
        )

    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported file format '{ext}'.")

    if progress_callback:
        progress_callback(10, "Validating video stream")
    reported_count, fps, duration_sec, width, height = validate_video_file(input_path)
    max_frames = max(1, min(int(max_frames), MAX_FRAMES_PER_VIDEO))

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError("Unable to open video file for frame extraction.")

    all_frames: list[np.ndarray] = []
    try:
        # Read sequentially when video is short or to guarantee accurate frame decoding across AVI codecs.
        if reported_count <= 400:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                all_frames.append(frame)
            actual_total = len(all_frames)
            if actual_total == 0:
                raise ValueError("Video contains zero readable frames.")
            indices = compute_uniform_indices(actual_total, max_frames)
            selected_pairs = [(idx, all_frames[idx]) for idx in indices]
        else:
            actual_total = reported_count
            indices = compute_uniform_indices(actual_total, max_frames)
            selected_pairs = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    selected_pairs.append((idx, frame))
    finally:
        cap.release()

    if not selected_pairs:
        raise ValueError("No valid frames could be extracted from the video.")

    duration_sec = actual_total / fps if fps > 0 else duration_sec
    short_video = actual_total < max_frames
    extracted_frames: list[ExtractedFrameInfo] = []
    total_sel = len(selected_pairs)

    for pos, (src_idx, frame) in enumerate(selected_pairs):
        frame_path = output_dir / f"frame_{pos:03d}.png"
        cv2.imwrite(str(frame_path), frame)
        fh, fw = frame.shape[:2]
        ts = round(src_idx / fps, 3) if fps > 0 else 0.0
        extracted_frames.append(
            ExtractedFrameInfo(
                frame_position=pos,
                source_frame_index=src_idx,
                timestamp_sec=ts,
                width=fw,
                height=fh,
                image_path=frame_path,
            )
        )
        if progress_callback:
            pct = 20 + int(((pos + 1) / total_sel) * 80)
            progress_callback(pct, f"Extracted frame {pos + 1} of {total_sel}")

    return ExtractionResult(
        input_type="video",
        total_video_frames=actual_total,
        extracted_count=len(extracted_frames),
        fps=round(fps, 2),
        duration_sec=round(duration_sec, 2),
        width=width,
        height=height,
        short_video_handled=short_video,
        frames=extracted_frames,
        limitation_note=(
            "Uniform temporal sampling does not guarantee coverage of all clinically relevant cardiac phases "
            "(such as exact end-diastole or end-systole)."
        ),
    )


def build_avi_preview_mp4(source_video: Path, output_mp4: Path) -> Path | None:
    """Create a browser-compatible preview video when possible; returns None if codec unsupported."""
    cap = cv2.VideoCapture(str(source_video))
    if not cap.isOpened():
        return None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        ok, first = cap.read()
        if not ok or first is None:
            return None
        h, w = first.shape[:2]
        # Try H.264 / mp4v codecs; some Windows OpenCV builds lack H.264 encoder, so verify non-empty output.
        for fourcc_str in ("avc1", "H264", "mp4v"):
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            writer = cv2.VideoWriter(str(output_mp4), fourcc, fps, (w, h))
            if not writer.isOpened():
                writer.release()
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frames_written = 0
            while frames_written < 300:
                ok_r, frame = cap.read()
                if not ok_r or frame is None:
                    break
                writer.write(frame)
                frames_written += 1
            writer.release()
            if output_mp4.exists() and output_mp4.stat().st_size > 1024:
                return output_mp4
            if output_mp4.exists():
                output_mp4.unlink(missing_ok=True)
        return None
    finally:
        cap.release()

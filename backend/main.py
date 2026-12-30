"""FastAPI application for RHD Screening AI research prototype."""

from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

from backend.config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    CLASSIFICATION_THRESHOLD,
    CORS_ORIGINS,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MAX_FRAMES_PER_VIDEO,
    REPORTS_DIR,
    RESEARCH_DISCLAIMER,
    TEMP_SESSIONS_DIR,
    is_within_directory,
    sanitize_filename,
)
from backend.dataset_service import (
    get_dataset_summary,
    list_dataset_videos,
    resolve_dataset_video_path,
)
from backend.frame_extraction import (
    build_avi_preview_mp4,
    extract_frames_from_input,
    validate_image_file,
    validate_video_file,
)
from backend.auth import get_current_user, get_db
from contextlib import closing
from backend.gradcam import generate_gradcam_for_frame
from backend.inference import get_model_status, run_frame_inference
from backend.preprocessing import PreprocessingConfig, save_preprocessing_stage_images
from backend.report_generator import generate_pdf_report, generate_rhd_research_pdf_report
from backend.rhd_research_service import (
    get_rhd_research_results,
    get_rhd_subject_detail,
    is_rhd_research_available,
    list_rhd_research_subjects,
    resolve_rhd_research_artifact,
    resolve_rhd_subject_image,
)
from backend.roi import ROIConfig, apply_roi_visualization
from backend.ssl_service import (
    apply_ssl_roi_visualization,
    generate_similarity_gradcam,
    get_research_results_summary,
    get_ssl_status,
    is_ssl_available,
    resolve_research_artifact,
    resolve_ssl_reference_image,
    retrieve_similar_echocardiograms,
)

app = FastAPI(
    title="RHD Screening AI Research API",
    version="1.0.0",
    description="Explainable deep learning prototype for valve-focused Rheumatic Heart Disease screening.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Private API cache protection
@app.middleware("http")
async def protect_private_api_cache(request: Request, call_next):
    # CSRF origin protection
    is_api = request.url.path.startswith("/api/")
    unsafe_method = request.method.upper() not in {
        "GET", "HEAD", "OPTIONS"
    }

    blocked = False

    if is_api and unsafe_method:
        origin = request.headers.get("origin")
        fetch_site = request.headers.get(
            "sec-fetch-site", ""
        ).lower()

        trusted_origins = {
            item.rstrip("/")
            for item in CORS_ORIGINS
            if item != "*"
        }

        if fetch_site == "cross-site":
            blocked = True

        if origin is not None:
            if origin not in trusted_origins:
                blocked = True

        if origin is None and fetch_site:
            blocked = True

    if blocked:
        response = JSONResponse(
            status_code=403,
            content={
                "detail": "Request blocked by CSRF protection."
            },
        )
    else:
        response = await call_next(request)

    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        response.headers["X-Content-Type-Options"] = "nosniff"

    return response


# API authentication protection
# In-memory session registry; all files are isolated in TEMP_SESSIONS_DIR/<analysis_id>
SESSIONS: dict[str, dict[str, Any]] = {}


class DatasetSelectRequest(BaseModel):
    video_name: str = Field(..., min_length=1, max_length=128)


class ExtractFramesRequest(BaseModel):
    analysis_id: str
    max_frames: int = Field(default=MAX_FRAMES_PER_VIDEO, ge=1, le=MAX_FRAMES_PER_VIDEO)


class PreprocessRequest(BaseModel):
    analysis_id: str
    median_kernel_size: int = Field(default=3, ge=1, le=15)
    clahe_clip_limit: float = Field(default=2.0, ge=0.1, le=10.0)
    clahe_tile_grid_size: int = Field(default=8, ge=2, le=32)
    target_width: int = Field(default=224, ge=64, le=512)
    target_height: int = Field(default=224, ge=64, le=512)


class AnalyseRequest(BaseModel):
    analysis_id: str
    threshold: float = Field(default=CLASSIFICATION_THRESHOLD, ge=0.05, le=0.95)


class GradCAMRequest(BaseModel):
    analysis_id: str
    frame_position: int = Field(default=0, ge=0)
    opacity: float = Field(default=0.45, ge=0.05, le=0.95)
    target_class: int | None = Field(default=None, ge=0, le=1)


class ROIRequest(BaseModel):
    analysis_id: str
    frame_position: int = Field(default=0, ge=0)
    center_x: float = Field(default=0.50, ge=0.05, le=0.95)
    center_y: float = Field(default=0.50, ge=0.05, le=0.95)
    width: float = Field(default=0.36, ge=0.10, le=0.95)
    height: float = Field(default=0.28, ge=0.10, le=0.95)
    mask_strength: float = Field(default=0.85, ge=0.0, le=1.0)
    opacity: float = Field(default=0.45, ge=0.05, le=0.95)


class ReportRequest(BaseModel):
    analysis_id: str
    frame_position: int = Field(default=0, ge=0)


class SSLRetrieveRequest(BaseModel):
    analysis_id: str
    frame_position: int = Field(default=0, ge=0)
    top_k: int = Field(default=5, ge=1, le=10)


class SSLGradCAMRequest(BaseModel):
    analysis_id: str
    frame_position: int = Field(default=0, ge=0)
    reference_filename: str | None = Field(default=None, max_length=160)
    opacity: float = Field(default=0.45, ge=0.05, le=0.95)


class SSLROIRequest(BaseModel):
    analysis_id: str
    frame_position: int = Field(default=0, ge=0)
    center_x: float = Field(default=0.50, ge=0.05, le=0.95)
    center_y: float = Field(default=0.65, ge=0.05, le=0.95)
    width: float = Field(default=0.36, ge=0.10, le=0.95)
    height: float = Field(default=0.28, ge=0.10, le=0.95)
    mask_strength: float = Field(default=0.85, ge=0.0, le=1.0)
    opacity: float = Field(default=0.45, ge=0.05, le=0.95)


# Session ownership protection
def _get_session_or_404(
    analysis_id: str,
    user: dict[str, Any],
) -> dict[str, Any]:
    session = SESSIONS.get(analysis_id)
    if session is None or session.get("owner_id") != user["id"]:
        raise HTTPException(
            status_code=404,
            detail="Analysis session not found."
        )
    return session


# Persistent PDF ownership protection
def _init_report_ownership():
    with closing(get_db()) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS report_ownership (
                file_name TEXT PRIMARY KEY,
                owner_id INTEGER NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


def _register_report_owner(file_name: str, owner_id: int):
    with closing(get_db()) as conn:
        conn.execute(
            "INSERT INTO report_ownership (file_name, owner_id) VALUES (?, ?)",
            (file_name, owner_id),
        )
        conn.commit()


def _verify_report_owner(file_name: str, owner_id: int):
    with closing(get_db()) as conn:
        row = conn.execute(
            "SELECT owner_id FROM report_ownership WHERE file_name = ?",
            (file_name,),
        ).fetchone()

    if row is None or row["owner_id"] != owner_id:
        raise HTTPException(
            status_code=404,
            detail="Requested PDF report was not found."
        )


_init_report_ownership()


def _session_file_url(analysis_id: str, abs_path: str | Path | None) -> str | None:
    if not abs_path:
        return None
    p = Path(abs_path)
    session_dir = (TEMP_SESSIONS_DIR / analysis_id).resolve()
    try:
        rel = p.resolve().relative_to(session_dir)
    except ValueError:
        return None
    return f"/api/analysis/{analysis_id}/file/{rel.as_posix()}"


def _update_progress(session: dict[str, Any], progress: int, stage: str, status: str = "processing") -> None:
    session["progress"] = max(0, min(100, int(progress)))
    session["current_stage"] = stage
    session["status"] = status
    session["updated_at"] = time.time()


def _create_session_base(
    source_type: str,
    file_name: str,
    input_type: str,
    file_size_bytes: int,
    source_path: Path,
    session_dir: Path,
    analysis_id: str,
    owner_id: int,
    duration_sec: float = 0.0,
    fps: float = 0.0,
    width: int = 0,
    height: int = 0,
    total_frames: int = 1,
) -> dict[str, Any]:
    preview_url = None
    if input_type == "image":
        preview_url = _session_file_url(analysis_id, source_path)
    else:
        # Always provide a browser-compatible MJPEG stream for AVI/MP4 plus optional MP4 if codec supported
        preview_url = f"/api/analysis/{analysis_id}/video-preview"
        if source_path.suffix.lower() == ".mp4":
            preview_url = _session_file_url(analysis_id, source_path)

    session: dict[str, Any] = {
        "analysis_id": analysis_id,
        "owner_id": owner_id,
        "source_type": source_type,
        "file_name": file_name,
        "input_type": input_type,
        "file_size_bytes": file_size_bytes,
        "file_size_mb": round(file_size_bytes / (1024 * 1024), 4),
        "duration_sec": round(duration_sec, 2),
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "total_video_frames": total_frames,
        "session_dir": str(session_dir),
        "source_path": str(source_path),
        "preview_url": preview_url,
        "mjpeg_preview_url": f"/api/analysis/{analysis_id}/video-preview" if input_type == "video" else None,
        "status": "ready",
        "progress": 100,
        "current_stage": "Input validated and session initialized",
        "created_at": time.time(),
        "updated_at": time.time(),
        "extraction": None,
        "preprocessing": None,
        "analysis": None,
        "gradcam": None,
        "roi": None,
        "ssl_retrieval": None,
        "ssl_gradcam": None,
        "ssl_roi": None,
        "report": None,
    }
    SESSIONS[analysis_id] = session
    return session


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Backend health check with dataset, RHD model, and self-supervised model availability."""
    dataset_info = get_dataset_summary()
    model_info = get_model_status()
    ssl_info = get_ssl_status()
    return {
        "status": "ok",
        "service": "RHD Screening AI Backend",
        "max_file_size_mb": MAX_FILE_SIZE_MB,
        "max_frames_per_video": MAX_FRAMES_PER_VIDEO,
        "dataset_available": dataset_info["available"],
        "model_available": model_info.available,
        "ssl_available": ssl_info["available"],
        "ssl_reference_count": ssl_info["reference_count"],
        "rhd_research_available": is_rhd_research_available(),
        "disclaimer": RESEARCH_DISCLAIMER,
    }


@app.get("/api/model/status", dependencies=[Depends(get_current_user)])
def model_status() -> dict[str, Any]:
    """Report trained RHD EfficientNet-B0 availability and checkpoint metadata."""
    return get_model_status().to_dict()


@app.get("/api/dataset/videos", dependencies=[Depends(get_current_user)])
def dataset_videos(
    limit: int = Query(default=5, ge=1, le=50),
    offset: int = Query(default=0, ge=0),
    search: str = Query(default=""),
) -> dict[str, Any]:
    """List available local EchoNet-Dynamic AVI videos without modifying or copying the dataset."""
    return list_dataset_videos(limit=limit, offset=offset, search=search)


@app.post("/api/dataset/select", dependencies=[Depends(get_current_user)])
def select_dataset_video(payload: DatasetSelectRequest, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Create an isolated analysis session referencing an existing EchoNet-Dynamic AVI video (read-only)."""
    try:
        avi_path = resolve_dataset_video_path(payload.video_name)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        frame_count, fps, duration, width, height = validate_video_file(avi_path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    analysis_id = uuid.uuid4().hex
    session_dir = (TEMP_SESSIONS_DIR / analysis_id).resolve()
    session_dir.mkdir(parents=True, exist_ok=True)

    # Read directly from configured dataset path; never copy or modify dataset files
    session = _create_session_base(
        source_type="echonet_dataset",
        file_name=avi_path.name,
        input_type="video",
        file_size_bytes=avi_path.stat().st_size,
        source_path=avi_path,
        session_dir=session_dir,
        analysis_id=analysis_id,
        owner_id=user['id'],
        duration_sec=duration,
        fps=fps,
        width=width,
        height=height,
        total_frames=frame_count,
    )

    return {
        "analysis_id": analysis_id,
        "source_type": "echonet_dataset",
        "file_name": session["file_name"],
        "input_type": session["input_type"],
        "file_size_bytes": session["file_size_bytes"],
        "file_size_mb": session["file_size_mb"],
        "duration_sec": session["duration_sec"],
        "fps": session["fps"],
        "width": session["width"],
        "height": session["height"],
        "total_video_frames": session["total_video_frames"],
        "preview_url": session["preview_url"],
        "mjpeg_preview_url": session["mjpeg_preview_url"],
        "dataset_limitation": (
            "EchoNet-Dynamic does not provide confirmed RHD diagnosis labels and is used for technical testing only."
        ),
    }


@app.post("/api/upload", dependencies=[Depends(get_current_user)])
async def upload_echocardiogram(file: UploadFile = File(...), user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Validate and store an uploaded echocardiogram image or video in an isolated session folder."""
    raw_name = file.filename or "upload"
    safe_name = sanitize_filename(raw_name)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed formats: jpg, jpeg, png, mp4, avi.",
        )

    analysis_id = uuid.uuid4().hex
    session_dir = (TEMP_SESSIONS_DIR / analysis_id).resolve()
    upload_dir = session_dir / "input"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest_path = (upload_dir / safe_name).resolve()

    if not is_within_directory(dest_path, session_dir):
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Invalid file path.")

    total_bytes = 0
    try:
        with dest_path.open("wb") as out_fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum configured size limit of {MAX_FILE_SIZE_MB} MB.",
                    )
                out_fh.write(chunk)
    except HTTPException:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise
    finally:
        await file.close()

    if total_bytes == 0:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        if ext in ALLOWED_IMAGE_EXTENSIONS:
            width, height = validate_image_file(dest_path)
            input_type = "image"
            frame_count, fps, duration = 1, 0.0, 0.0
        else:
            frame_count, fps, duration, width, height = validate_video_file(dest_path)
            input_type = "video"
    except ValueError as exc:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    session = _create_session_base(
        source_type="upload",
        file_name=safe_name,
        input_type=input_type,
        file_size_bytes=total_bytes,
        source_path=dest_path,
        session_dir=session_dir,
        analysis_id=analysis_id,
        owner_id=user['id'],
        duration_sec=duration,
        fps=fps,
        width=width,
        height=height,
        total_frames=frame_count,
    )

    from backend.image_quality import assess_image_quality

    session["image_quality"] = None

    if input_type == "image":
        try:
            session["image_quality"] = assess_image_quality(dest_path)
        except (ValueError, OSError):
            session["image_quality"] = {
                "status": "review_required",
                "warnings": ["Unable to assess image quality."],
                "echocardiogram_verified": False
            }

    if ext == ".avi":
        mp4_preview = build_avi_preview_mp4(dest_path, session_dir / "preview.mp4")
        if mp4_preview is not None:
            session["mp4_preview_url"] = _session_file_url(analysis_id, mp4_preview)

    return {
        "analysis_id": analysis_id,
        "source_type": "upload",
        "file_name": session["file_name"],
        "input_type": session["input_type"],
        "file_size_bytes": session["file_size_bytes"],
        "file_size_mb": session["file_size_mb"],
        "duration_sec": session["duration_sec"],
        "fps": session["fps"],
        "width": session["width"],
        "height": session["height"],
        "total_video_frames": session["total_video_frames"],
        "image_quality": session.get("image_quality"),
        "preview_url": session["preview_url"],
        "mjpeg_preview_url": session["mjpeg_preview_url"],
    }


@app.post("/api/extract-frames", dependencies=[Depends(get_current_user)])
def extract_frames_endpoint(payload: ExtractFramesRequest, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Extract up to 20 uniformly sampled frames (or bypass extraction for single images)."""
    session = _get_session_or_404(payload.analysis_id, user)
    session_dir = Path(session["session_dir"])
    frames_dir = session_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir, ignore_errors=True)

    _update_progress(session, 5, "Starting frame extraction")

    def progress_cb(pct: int, msg: str) -> None:
        _update_progress(session, pct, msg)

    try:
        result = extract_frames_from_input(
            input_path=Path(session["source_path"]),
            output_dir=frames_dir,
            max_frames=payload.max_frames,
            progress_callback=progress_cb,
        )
    except ValueError as exc:
        _update_progress(session, 0, f"Extraction failed: {exc}", status="error")
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    frames_payload = [
        {
            "frame_position": f.frame_position,
            "source_frame_index": f.source_frame_index,
            "timestamp_sec": f.timestamp_sec,
            "width": f.width,
            "height": f.height,
            "image_path": str(f.image_path),
            "url": _session_file_url(payload.analysis_id, f.image_path),
        }
        for f in result.frames
    ]

    extraction_data = {
        "input_type": result.input_type,
        "total_video_frames": result.total_video_frames,
        "extracted_count": result.extracted_count,
        "fps": result.fps,
        "duration_sec": result.duration_sec,
        "width": result.width,
        "height": result.height,
        "short_video_handled": result.short_video_handled,
        "limitation_note": result.limitation_note,
        "frames": frames_payload,
    }
    session["extraction"] = extraction_data
    session["preprocessing"] = None
    session["analysis"] = None
    session["gradcam"] = None
    session["roi"] = None
    session["ssl_retrieval"] = None
    session["ssl_gradcam"] = None
    session["ssl_roi"] = None
    _update_progress(session, 100, "Frame extraction complete", status="ready")

    return {"analysis_id": payload.analysis_id, **extraction_data}


@app.post("/api/preprocess", dependencies=[Depends(get_current_user)])
def preprocess_endpoint(payload: PreprocessRequest, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Run Median Filtering + CLAHE + 224x224 resizing + normalization across extracted frames."""
    session = _get_session_or_404(payload.analysis_id, user)
    if not session.get("extraction"):
        extract_frames_endpoint(ExtractFramesRequest(analysis_id=payload.analysis_id), user=user)

    frames = session["extraction"]["frames"]
    session_dir = Path(session["session_dir"])
    pre_dir = session_dir / "preprocessed"
    if pre_dir.exists():
        shutil.rmtree(pre_dir, ignore_errors=True)

    cfg = PreprocessingConfig(
        median_kernel_size=payload.median_kernel_size,
        clahe_clip_limit=payload.clahe_clip_limit,
        clahe_tile_grid_size=payload.clahe_tile_grid_size,
        target_width=payload.target_width,
        target_height=payload.target_height,
    ).validated()

    _update_progress(session, 10, "Running image preprocessing pipeline")
    processed_frames: list[dict[str, Any]] = []
    total = len(frames)

    for idx, frame in enumerate(frames):
        prefix = f"frame_{frame['frame_position']:03d}"
        stage_info = save_preprocessing_stage_images(
            image_path=Path(frame["image_path"]),
            output_dir=pre_dir,
            frame_prefix=prefix,
            config=cfg,
        )
        processed_frames.append(
            {
                "frame_position": frame["frame_position"],
                "source_frame_index": frame["source_frame_index"],
                "timestamp_sec": frame["timestamp_sec"],
                "original_path": str(stage_info["original_path"]),
                "median_path": str(stage_info["median_path"]),
                "clahe_path": str(stage_info["clahe_path"]),
                "final_path": str(stage_info["final_path"]),
                "original_url": _session_file_url(payload.analysis_id, stage_info["original_path"]),
                "median_url": _session_file_url(payload.analysis_id, stage_info["median_path"]),
                "clahe_url": _session_file_url(payload.analysis_id, stage_info["clahe_path"]),
                "final_url": _session_file_url(payload.analysis_id, stage_info["final_path"]),
                "pixel_range": stage_info["pixel_range"],
                "tensor_shape": stage_info["tensor_shape"],
            }
        )
        pct = 15 + int(((idx + 1) / max(total, 1)) * 85)
        _update_progress(session, pct, f"Preprocessed frame {idx + 1} of {total}")

    preprocessing_data = {
        "config": cfg.to_dict(),
        "total_preprocessed": len(processed_frames),
        "frames": processed_frames,
    }
    session["preprocessing"] = preprocessing_data
    _update_progress(session, 100, "Preprocessing complete", status="ready")
    return {"analysis_id": payload.analysis_id, **preprocessing_data}


@app.post("/api/analyse", dependencies=[Depends(get_current_user)])
def analyse_endpoint(payload: AnalyseRequest, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Run full pipeline (extraction + preprocessing + EfficientNet-B0 screening if trained weights exist)."""
    session = _get_session_or_404(payload.analysis_id, user)
    if not session.get("extraction"):
        extract_frames_endpoint(ExtractFramesRequest(analysis_id=payload.analysis_id), user=user)
    if not session.get("preprocessing"):
        preprocess_endpoint(PreprocessRequest(analysis_id=payload.analysis_id), user=user)

    _update_progress(session, 40, "Checking trained RHD EfficientNet-B0 model availability")
    frame_paths = [Path(f["image_path"]) for f in session["extraction"]["frames"]]

    pre_cfg_dict = (session.get("preprocessing") or {}).get("config") or {}
    cfg = PreprocessingConfig(
        median_kernel_size=pre_cfg_dict.get("median_kernel_size", 3),
        clahe_clip_limit=pre_cfg_dict.get("clahe_clip_limit", 2.0),
        clahe_tile_grid_size=pre_cfg_dict.get("clahe_tile_grid_size", 8),
        target_width=pre_cfg_dict.get("target_width", 224),
        target_height=pre_cfg_dict.get("target_height", 224),
    )

    _update_progress(session, 70, "Running EfficientNet-B0 inference check")
    inference_result = run_frame_inference(
        frame_paths=frame_paths,
        input_type=session["input_type"],
        threshold=payload.threshold,
        preprocessing_config=cfg,
    )

    session["analysis"] = inference_result
    stage_msg = (
        "Classification complete"
        if inference_result["model_available"]
        else "Preprocessing complete (RHD-trained model required for classification)"
    )
    _update_progress(session, 100, stage_msg, status="ready")

    return {
        "analysis_id": payload.analysis_id,
        "input_type": session["input_type"],
        "extracted_frames": session["extraction"]["extracted_count"],
        **inference_result,
    }


@app.post("/api/gradcam", dependencies=[Depends(get_current_user)])
def gradcam_endpoint(payload: GradCAMRequest, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Generate genuine Grad-CAM heatmap for the requested frame using trained RHD weights."""
    session = _get_session_or_404(payload.analysis_id, user)
    if not session.get("extraction"):
        extract_frames_endpoint(ExtractFramesRequest(analysis_id=payload.analysis_id), user=user)

    frames = session["extraction"]["frames"]
    if payload.frame_position >= len(frames):
        raise HTTPException(
            status_code=400,
            detail=f"frame_position {payload.frame_position} out of range (0..{len(frames) - 1}).",
        )

    target_frame = frames[payload.frame_position]
    gradcam_dir = Path(session["session_dir"]) / "gradcam"
    prefix = f"frame_{payload.frame_position:03d}"

    _update_progress(session, 50, f"Generating Grad-CAM for frame {payload.frame_position}")
    result = generate_gradcam_for_frame(
        frame_path=Path(target_frame["image_path"]),
        output_dir=gradcam_dir,
        frame_prefix=prefix,
        opacity=payload.opacity,
        target_class=payload.target_class,
    )

    if not result["model_available"]:
        session["gradcam"] = result
        _update_progress(session, 100, "Grad-CAM disabled: RHD-trained model required", status="ready")
        return {
            "analysis_id": payload.analysis_id,
            "frame_position": payload.frame_position,
            **result,
        }

    gradcam_payload = {
        "analysis_id": payload.analysis_id,
        "frame_position": payload.frame_position,
        "model_available": True,
        "message": result["message"],
        "target_layer": result["target_layer"],
        "predicted_class_index": result["predicted_class_index"],
        "predicted_class": result["predicted_class"],
        "screening_label": result["screening_label"],
        "confidence_score": result["confidence_score"],
        "target_class_index": result["target_class_index"],
        "target_class": result["target_class"],
        "target_screening_label": result["target_screening_label"],
        "target_class_probability": result["target_class_probability"],
        "prob_non_rhd": result["prob_non_rhd"],
        "prob_rhd": result["prob_rhd"],
        "zero_valued_heatmap": result["zero_valued_heatmap"],
        "constant_heatmap": result["constant_heatmap"],
        "non_informative_heatmap": result["non_informative_heatmap"],
        "opacity": result["opacity"],
        "legend": result["legend"],
        "heatmap_path": str(result["heatmap_path"]),
        "overlay_path": str(result["overlay_path"]),
        "raw_heatmap_npy_path": str(result["raw_heatmap_npy_path"]),
        "heatmap_url": _session_file_url(payload.analysis_id, result["heatmap_path"]),
        "overlay_url": _session_file_url(payload.analysis_id, result["overlay_path"]),
    }
    session["gradcam"] = gradcam_payload
    _update_progress(session, 100, "Grad-CAM heatmap ready", status="ready")
    return gradcam_payload


@app.post("/api/roi", dependencies=[Depends(get_current_user)])
def roi_endpoint(payload: ROIRequest, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Generate adjustable Mitral Valve ROI boundary and ROI-focused Grad-CAM visualization."""
    session = _get_session_or_404(payload.analysis_id, user)
    if not session.get("extraction"):
        extract_frames_endpoint(ExtractFramesRequest(analysis_id=payload.analysis_id), user=user)

    frames = session["extraction"]["frames"]
    if payload.frame_position >= len(frames):
        raise HTTPException(
            status_code=400,
            detail=f"frame_position {payload.frame_position} out of range (0..{len(frames) - 1}).",
        )

    target_frame = frames[payload.frame_position]
    roi_dir = Path(session["session_dir"]) / "roi"
    prefix = f"frame_{payload.frame_position:03d}"

    raw_npy = None
    gradcam_info = session.get("gradcam")
    if (
        gradcam_info
        and gradcam_info.get("model_available")
        and gradcam_info.get("frame_position") == payload.frame_position
        and gradcam_info.get("raw_heatmap_npy_path")
    ):
        raw_npy = Path(gradcam_info["raw_heatmap_npy_path"])
    else:
        candidate_npy = Path(session["session_dir"]) / "gradcam" / f"{prefix}_gradcam_raw.npy"
        if candidate_npy.is_file():
            raw_npy = candidate_npy

    roi_cfg = ROIConfig(
        center_x=payload.center_x,
        center_y=payload.center_y,
        width=payload.width,
        height=payload.height,
        mask_strength=payload.mask_strength,
    )
    roi_result = apply_roi_visualization(
        frame_path=Path(target_frame["image_path"]),
        output_dir=roi_dir,
        frame_prefix=prefix,
        roi=roi_cfg,
        raw_heatmap_npy_path=raw_npy,
        opacity=payload.opacity,
    )

    roi_payload = {
        "analysis_id": payload.analysis_id,
        "frame_position": payload.frame_position,
        "roi_config": roi_result["roi_config"],
        "target_view": roi_result["target_view"],
        "target_region": roi_result["target_region"],
        "has_gradcam_focus": roi_result["has_gradcam_focus"],
        "note": roi_result["note"],
        "boundary_image_path": str(roi_result["boundary_image_path"]),
        "boundary_url": _session_file_url(payload.analysis_id, roi_result["boundary_image_path"]),
        "mask_url": _session_file_url(payload.analysis_id, roi_result["mask_image_path"]),
        "roi_heatmap_path": str(roi_result["roi_heatmap_path"]) if roi_result["roi_heatmap_path"] else None,
        "roi_overlay_path": str(roi_result["roi_overlay_path"]) if roi_result["roi_overlay_path"] else None,
        "roi_heatmap_url": _session_file_url(payload.analysis_id, roi_result["roi_heatmap_path"]),
        "roi_overlay_url": _session_file_url(payload.analysis_id, roi_result["roi_overlay_path"]),
    }
    session["roi"] = roi_payload
    return roi_payload


def _session_pre_cfg(session: dict[str, Any]) -> PreprocessingConfig:
    pre_cfg_dict = (session.get("preprocessing") or {}).get("config") or {}
    return PreprocessingConfig.from_dict(pre_cfg_dict)


@app.get("/api/ssl/status", dependencies=[Depends(get_current_user)])
def ssl_status_endpoint() -> dict[str, Any]:
    """Report Experiment 1 SimCLR encoder & retrieval database availability."""
    return get_ssl_status()


@app.post("/api/ssl/retrieve", dependencies=[Depends(get_current_user)])
def ssl_retrieve_endpoint(payload: SSLRetrieveRequest, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Extract 1280-D SimCLR embedding and retrieve top-5 distinct-video EchoNet reference frames."""
    session = _get_session_or_404(payload.analysis_id, user)
    if not session.get("extraction"):
        extract_frames_endpoint(ExtractFramesRequest(analysis_id=payload.analysis_id), user=user)

    frames = session["extraction"]["frames"]
    if payload.frame_position >= len(frames):
        raise HTTPException(
            status_code=400,
            detail=f"frame_position {payload.frame_position} out of range (0..{len(frames) - 1}).",
        )

    target_frame = frames[payload.frame_position]
    _update_progress(session, 60, f"Running SimCLR 1280-D retrieval for frame {payload.frame_position}")
    try:
        retrieval = retrieve_similar_echocardiograms(
            frame_path=Path(target_frame["image_path"]),
            source_file_name=session.get("file_name"),
            top_k=payload.top_k,
            preprocessing_config=_session_pre_cfg(session),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Self-supervised retrieval failed: {exc}") from exc

    res = {
        "analysis_id": payload.analysis_id,
        "frame_position": payload.frame_position,
        **retrieval,
    }
    session["ssl_retrieval"] = res
    _update_progress(session, 100, "Self-supervised retrieval complete", status="ready")
    return res


@app.post("/api/ssl/gradcam", dependencies=[Depends(get_current_user)])
def ssl_gradcam_endpoint(payload: SSLGradCAMRequest, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Compute dynamic similarity-targeted Grad-CAM against the selected reference frame."""
    session = _get_session_or_404(payload.analysis_id, user)
    if not session.get("extraction"):
        extract_frames_endpoint(ExtractFramesRequest(analysis_id=payload.analysis_id), user=user)

    frames = session["extraction"]["frames"]
    if payload.frame_position >= len(frames):
        raise HTTPException(
            status_code=400,
            detail=f"frame_position {payload.frame_position} out of range (0..{len(frames) - 1}).",
        )

    target_frame = frames[payload.frame_position]
    ssl_dir = Path(session["session_dir"]) / "ssl_gradcam"
    prefix = f"frame_{payload.frame_position:03d}"

    _update_progress(session, 65, f"Generating similarity Grad-CAM for frame {payload.frame_position}")
    try:
        result = generate_similarity_gradcam(
            frame_path=Path(target_frame["image_path"]),
            output_dir=ssl_dir,
            frame_prefix=prefix,
            reference_filename=payload.reference_filename,
            source_file_name=session.get("file_name"),
            opacity=payload.opacity,
            preprocessing_config=_session_pre_cfg(session),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Similarity Grad-CAM failed: {exc}") from exc

    if not result.get("available"):
        session["ssl_gradcam"] = result
        return {"analysis_id": payload.analysis_id, "frame_position": payload.frame_position, **result}

    ssl_cam_payload = {
        "analysis_id": payload.analysis_id,
        "frame_position": payload.frame_position,
        **result,
        "query_224_url": _session_file_url(payload.analysis_id, result["query_224_path"]),
        "heatmap_url": _session_file_url(payload.analysis_id, result["heatmap_path"]),
        "overlay_url": _session_file_url(payload.analysis_id, result["overlay_path"]),
    }
    session["ssl_gradcam"] = ssl_cam_payload
    _update_progress(session, 100, "Similarity Grad-CAM ready", status="ready")
    return ssl_cam_payload


@app.post("/api/ssl/roi", dependencies=[Depends(get_current_user)])
def ssl_roi_endpoint(payload: SSLROIRequest, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Apply adjustable Gaussian ROI mask on similarity-targeted Grad-CAM without modifying similarity."""
    session = _get_session_or_404(payload.analysis_id, user)
    if not session.get("extraction"):
        extract_frames_endpoint(ExtractFramesRequest(analysis_id=payload.analysis_id), user=user)

    frames = session["extraction"]["frames"]
    if payload.frame_position >= len(frames):
        raise HTTPException(
            status_code=400,
            detail=f"frame_position {payload.frame_position} out of range (0..{len(frames) - 1}).",
        )

    target_frame = frames[payload.frame_position]
    ssl_roi_dir = Path(session["session_dir"]) / "ssl_roi"
    prefix = f"frame_{payload.frame_position:03d}"

    raw_npy = None
    ssl_cam = session.get("ssl_gradcam")
    if (
        ssl_cam
        and ssl_cam.get("available")
        and ssl_cam.get("frame_position") == payload.frame_position
        and ssl_cam.get("raw_heatmap_npy_path")
    ):
        raw_npy = Path(ssl_cam["raw_heatmap_npy_path"])
    else:
        candidate = Path(session["session_dir"]) / "ssl_gradcam" / f"{prefix}_ssl_gradcam_raw.npy"
        if candidate.is_file():
            raw_npy = candidate

    roi_cfg = ROIConfig(
        center_x=payload.center_x,
        center_y=payload.center_y,
        width=payload.width,
        height=payload.height,
        mask_strength=payload.mask_strength,
    )
    roi_result = apply_ssl_roi_visualization(
        frame_path=Path(target_frame["image_path"]),
        output_dir=ssl_roi_dir,
        frame_prefix=prefix,
        roi=roi_cfg,
        raw_heatmap_npy_path=raw_npy,
        opacity=payload.opacity,
    )
    ssl_roi_payload = {
        "analysis_id": payload.analysis_id,
        "frame_position": payload.frame_position,
        **roi_result,
        "boundary_url": _session_file_url(payload.analysis_id, roi_result["boundary_image_path"]),
        "mask_url": _session_file_url(payload.analysis_id, roi_result["mask_image_path"]),
        "roi_heatmap_url": _session_file_url(payload.analysis_id, roi_result["roi_heatmap_path"]),
        "roi_overlay_url": _session_file_url(payload.analysis_id, roi_result["roi_overlay_path"]),
    }
    session["ssl_roi"] = ssl_roi_payload
    return ssl_roi_payload


@app.get("/api/ssl/reference-image/{filename}", dependencies=[Depends(get_current_user)])
def ssl_reference_image(filename: str) -> FileResponse:
    """Serve a validated reference frame strictly from self_supervised/frames/."""
    try:
        img_path = resolve_ssl_reference_image(filename)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path=str(img_path))


@app.get("/api/ssl/research-results", dependencies=[Depends(get_current_user)])
def ssl_research_results() -> dict[str, Any]:
    """Return actual saved training loss, PCA/t-SNE, validation, and test results."""
    return get_research_results_summary()


@app.get("/api/ssl/artifact/{artifact_key}", dependencies=[Depends(get_current_user)])
def ssl_research_artifact(artifact_key: str) -> FileResponse:
    """Serve an allowlisted research figure from self_supervised experiment results."""
    try:
        art_path = resolve_research_artifact(artifact_key)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path=str(art_path))


@app.get("/api/rhd-research/subjects", dependencies=[Depends(get_current_user)])
def rhd_research_subjects() -> dict[str, Any]:
    """List the 11 de-identified RHD research subjects and 3-fold CV metadata."""
    return list_rhd_research_subjects()


@app.get("/api/rhd-research/subject/{subject_id}", dependencies=[Depends(get_current_user)])
def rhd_research_subject_detail(subject_id: str) -> dict[str, Any]:
    """Return held-out fold screening result, Grad-CAM, and fixed-prior ROI details for a research subject."""
    try:
        return get_rhd_subject_detail(subject_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load subject details: {exc}") from exc


@app.get("/api/rhd-research/results", dependencies=[Depends(get_current_user)])
def rhd_research_results() -> dict[str, Any]:
    """Return all saved RHD research metrics, comparisons, ablation, ROI stats, confusion matrix, and ROC."""
    return get_rhd_research_results()


@app.get("/api/rhd-research/image/{subject_id}/{image_key}", dependencies=[Depends(get_current_user)])
def rhd_research_subject_image(subject_id: str, image_key: str) -> FileResponse:
    """Serve whitelisted standardized/Grad-CAM/ROI PNGs only (never exposes original DICOM files)."""
    try:
        img_path = resolve_rhd_subject_image(subject_id, image_key)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path=str(img_path))


@app.get("/api/rhd-research/artifact/{artifact_key}", dependencies=[Depends(get_current_user)])
def rhd_research_artifact(artifact_key: str) -> FileResponse:
    """Serve an allowlisted RHD research figure from rhd_dataset/results or valve_roi."""
    try:
        art_path = resolve_rhd_research_artifact(artifact_key)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path=str(art_path))



# Persistent research report metadata
def _init_research_report_metadata():
    with closing(get_db()) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS research_report_metadata (
                file_name TEXT PRIMARY KEY,
                owner_id INTEGER NOT NULL,
                subject_id TEXT NOT NULL,
                report_id TEXT NOT NULL,
                report_type TEXT NOT NULL,
                generated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_research_report_owner_subject
            ON research_report_metadata(owner_id, subject_id)
        """)
        conn.commit()


def _save_research_report_metadata(report_info, subject_id, owner_id):
    _init_research_report_metadata()

    with closing(get_db()) as conn:
        conn.execute("""
            INSERT INTO research_report_metadata (
                file_name, owner_id, subject_id,
                report_id, report_type, generated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
        """, (
            report_info["file_name"],
            owner_id,
            subject_id,
            report_info["report_id"],
            report_info["report_type"],
            report_info["generated_at"],
        ))
        conn.commit()


@app.get(
    "/api/rhd-research/report/{subject_id}/restore",
    dependencies=[Depends(get_current_user)]
)
def restore_rhd_subject_report(
    subject_id: str,
    user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    """Restore the latest available research PDF owned by this user."""

    _init_research_report_metadata()

    with closing(get_db()) as conn:
        rows = conn.execute("""
            SELECT file_name, report_id, report_type, generated_at
            FROM research_report_metadata
            WHERE owner_id = ? AND subject_id = ?
            ORDER BY rowid DESC
        """, (user["id"], subject_id)).fetchall()

    for row in rows:
        file_name, report_id, report_type, generated_at = row

        if sanitize_filename(file_name) != file_name:
            continue

        candidate = (REPORTS_DIR / file_name).resolve()

        if not is_within_directory(candidate, REPORTS_DIR):
            continue

        if not candidate.is_file():
            continue

        _verify_report_owner(file_name, user["id"])

        return {
            "subject_id": subject_id,
            "report_id": report_id,
            "report_type": report_type,
            "generated_at": generated_at,
            "file_name": file_name,
            "download_url": f"/api/report/{file_name}/download",
            "disclaimer": RESEARCH_DISCLAIMER,
        }

    raise HTTPException(
        status_code=404,
        detail="No saved research report found."
    )


@app.post("/api/rhd-research/report/{subject_id}", dependencies=[Depends(get_current_user)])
def rhd_research_report_endpoint(subject_id: str, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Generate a downloadable PDF research screening report for one of the 11 research subjects."""
    try:
        detail = get_rhd_subject_detail(subject_id)
        results = get_rhd_research_results()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    report_info = generate_rhd_research_pdf_report(detail, results)
    _register_report_owner(report_info["file_name"], user["id"])
    _save_research_report_metadata(
        report_info, subject_id, user["id"]
    )
    return {
        "subject_id": subject_id,
        "report_id": report_info["report_id"],
        "report_type": report_info["report_type"],
        "generated_at": report_info["generated_at"],
        "file_name": report_info["file_name"],
        "download_url": f"/api/report/{report_info['file_name']}/download",
        "disclaimer": RESEARCH_DISCLAIMER,
    }


@app.post("/api/report", dependencies=[Depends(get_current_user)])
def report_endpoint(payload: ReportRequest, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Generate a downloadable PDF screening or technical processing report."""
    session = _get_session_or_404(payload.analysis_id, user)
    if not session.get("extraction"):
        extract_frames_endpoint(ExtractFramesRequest(analysis_id=payload.analysis_id), user=user)
    if not session.get("preprocessing"):
        preprocess_endpoint(PreprocessRequest(analysis_id=payload.analysis_id), user=user)
    if not session.get("analysis"):
        analyse_endpoint(AnalyseRequest(analysis_id=payload.analysis_id), user=user)

    if is_ssl_available():
        if not session.get("ssl_retrieval") or session["ssl_retrieval"].get("frame_position") != payload.frame_position:
            ssl_retrieve_endpoint(SSLRetrieveRequest(analysis_id=payload.analysis_id, frame_position=payload.frame_position), user=user)
        if not session.get("ssl_gradcam") or session["ssl_gradcam"].get("frame_position") != payload.frame_position:
            top_ref = (session.get("ssl_retrieval") or {}).get("matches", [{}])[0].get("reference_filename")
            ssl_gradcam_endpoint(
                SSLGradCAMRequest(
                    analysis_id=payload.analysis_id,
                    frame_position=payload.frame_position,
                    reference_filename=top_ref,
                ), user=user
            )
        if not session.get("ssl_roi") or session["ssl_roi"].get("frame_position") != payload.frame_position:
            ssl_roi_endpoint(SSLROIRequest(analysis_id=payload.analysis_id, frame_position=payload.frame_position), user=user)

    _update_progress(session, 80, "Generating PDF report")
    report_info = generate_pdf_report(session, frame_position=payload.frame_position)
    _register_report_owner(report_info["file_name"], user["id"])
    session["report"] = report_info
    _update_progress(session, 100, "PDF report generated", status="ready")

    return {
        "analysis_id": payload.analysis_id,
        "report_id": report_info["report_id"],
        "report_type": report_info["report_type"],
        "generated_at": report_info["generated_at"],
        "file_name": report_info["file_name"],
        "download_url": f"/api/report/{report_info['file_name']}/download",
        "disclaimer": RESEARCH_DISCLAIMER,
    }


@app.get("/api/report/{report_file_name}/download", dependencies=[Depends(get_current_user)])
def download_report(report_file_name: str, user: dict = Depends(get_current_user)) -> FileResponse:
    """Serve a generated PDF report from the reports directory."""
    safe_name = sanitize_filename(report_file_name)
    if safe_name != report_file_name:
        raise HTTPException(status_code=404, detail="Report not found.")
    _verify_report_owner(safe_name, user["id"])
    candidate = (REPORTS_DIR / safe_name).resolve()
    if not is_within_directory(candidate, REPORTS_DIR) or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Requested PDF report was not found.")
    return FileResponse(
        path=str(candidate),
        media_type="application/pdf",
        filename=candidate.name,
        headers={"Cache-Control": "private, no-store"},
    )



# Secure browser refresh restoration
def _public_restore_data(value):
    if isinstance(value, dict):
        return {
            key: _public_restore_data(item)
            for key, item in value.items()
            if not (
                key.lower().endswith("_path")
                or key.lower().endswith("_paths")
                or key.lower().endswith("_dir")
                or key.lower() in {
                    "path", "paths", "owner_id", "directory"
                }
            )
        }

    if isinstance(value, (list, tuple)):
        return [_public_restore_data(item) for item in value]

    if isinstance(value, Path):
        return None

    return value


@app.get(
    "/api/analysis/{analysis_id}/restore",
    dependencies=[Depends(get_current_user)]
)
def restore_analysis_session(
    analysis_id: str,
    user: dict = Depends(get_current_user)
) -> dict[str, Any]:
    """Restore an authenticated user's existing analysis results."""

    session = _get_session_or_404(analysis_id, user)

    session_fields = (
        "analysis_id",
        "source_type",
        "file_name",
        "input_type",
        "file_size_bytes",
        "file_size_mb",
        "duration_sec",
        "fps",
        "width",
        "height",
        "total_video_frames",
        "image_quality",
        "preview_url",
        "mjpeg_preview_url",
        "mp4_preview_url",
        "status",
        "progress",
        "current_stage",
    )

    metadata = {
        key: session.get(key)
        for key in session_fields
    }

    if session["source_type"] == "echonet_dataset":
        metadata["dataset_limitation"] = (
            "EchoNet-Dynamic does not provide confirmed RHD "
            "diagnosis labels and is used for technical testing only."
        )

    def restore_result(key):
        result = session.get(key)

        if result is None:
            return None

        result = _public_restore_data(result)

        if isinstance(result, dict):
            result["analysis_id"] = analysis_id

        return result

    report = restore_result("report")

    if report and report.get("file_name"):
        _verify_report_owner(report["file_name"], user["id"])

        report["download_url"] = (
            f"/api/report/{report['file_name']}/download"
        )

    return {
        "session": metadata,
        "extraction": restore_result("extraction"),
        "preprocessing": restore_result("preprocessing"),
        "analysis": restore_result("analysis"),
        "gradcam": restore_result("gradcam"),
        "roi": restore_result("roi"),
        "sslRetrieval": restore_result("ssl_retrieval"),
        "sslGradcam": restore_result("ssl_gradcam"),
        "sslRoi": restore_result("ssl_roi"),
        "report": report,
    }


@app.get("/api/analysis/{analysis_id}/status", dependencies=[Depends(get_current_user)])
def analysis_status(analysis_id: str, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Return real processing progress and completed stages for a session."""
    session = _get_session_or_404(analysis_id, user)
    return {
        "analysis_id": analysis_id,
        "status": session["status"],
        "progress": session["progress"],
        "current_stage": session["current_stage"],
        "input_type": session["input_type"],
        "file_name": session["file_name"],
        "has_extraction": session["extraction"] is not None,
        "has_preprocessing": session["preprocessing"] is not None,
        "has_analysis": session["analysis"] is not None,
        "has_gradcam": session["gradcam"] is not None,
        "has_roi": session["roi"] is not None,
        "has_ssl_retrieval": session["ssl_retrieval"] is not None,
        "has_ssl_gradcam": session["ssl_gradcam"] is not None,
        "has_ssl_roi": session["ssl_roi"] is not None,
        "has_report": session["report"] is not None,
    }


@app.get("/api/analysis/{analysis_id}/file/{subpath:path}", dependencies=[Depends(get_current_user)])
def get_session_file(analysis_id: str, subpath: str, user: dict = Depends(get_current_user)) -> FileResponse:
    """Serve extracted frames, preprocessed images, Grad-CAM, or ROI artifacts within a session."""
    session = _get_session_or_404(analysis_id, user)
    session_dir = Path(session["session_dir"]).resolve()
    candidate = (session_dir / subpath).resolve()
    if not is_within_directory(candidate, session_dir) or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Session artifact not found.")
    return FileResponse(path=str(candidate))


@app.get("/api/analysis/{analysis_id}/video-preview", dependencies=[Depends(get_current_user)])
def video_preview_stream(analysis_id: str, user: dict = Depends(get_current_user)) -> StreamingResponse:
    """Stream any OpenCV-readable video (including AVI) as browser-compatible MJPEG."""
    session = _get_session_or_404(analysis_id, user)
    if session["input_type"] != "video":
        raise HTTPException(status_code=400, detail="Video preview is only available for video sessions.")
    video_path = Path(session["source_path"])
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Source video not found.")

    def frame_generator():
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            delay = 1.0 / max(min(fps, 60.0), 5.0)
            loops = 0
            while loops < 3:
                ok, frame = cap.read()
                if not ok or frame is None:
                    loops += 1
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok_enc:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                    )
                time.sleep(delay)
        finally:
            cap.release()

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.delete("/api/analysis/{analysis_id}", dependencies=[Depends(get_current_user)])
def delete_analysis_session(analysis_id: str, user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Delete an analysis session and clean up all temporary files."""
    session = _get_session_or_404(analysis_id, user)
    SESSIONS.pop(analysis_id, None)

    session_dir = Path(session["session_dir"]).resolve()
    if is_within_directory(session_dir, TEMP_SESSIONS_DIR) and session_dir.exists():
        shutil.rmtree(session_dir, ignore_errors=True)

    return {
        "analysis_id": analysis_id,
        "deleted": True,
        "message": "Analysis session and temporary files cleaned up.",
    }
from backend.auth import router as auth_router

app.include_router(auth_router)
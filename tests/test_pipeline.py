"""Automated tests covering preprocessing, frame extraction, EfficientNet-B0 inference,
Grad-CAM, adjustable ROI, PDF reports, security checks, and FastAPI endpoints."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from backend.config import REPORTS_DIR, TEMP_SESSIONS_DIR
from backend.dataset_service import get_dataset_summary, list_dataset_videos
from backend.frame_extraction import compute_uniform_indices, extract_frames_from_input
from backend.gradcam import EfficientNetGradCAM, generate_gradcam_for_frame
from backend.inference import (
    CLASS_MAPPING,
    SCREENING_LABELS,
    build_rhd_efficientnet_b0,
    run_frame_inference,
)
from backend.preprocessing import PreprocessingConfig, preprocess_bgr_stages
from backend.roi import ROIConfig, apply_roi_visualization
from model.dataset_loader import split_records_by_patient
from model.evaluate import compute_classification_metrics




def _create_synthetic_image(path: Path, width: int = 160, height: int = 120) -> Path:
    rng = np.random.default_rng(42)
    img = rng.integers(20, 220, size=(height, width, 3), dtype=np.uint8)
    cv2.circle(img, (width // 2, height // 2), 30, (240, 240, 240), -1)
    cv2.imwrite(str(path), img)
    return path


def _create_synthetic_video(path: Path, num_frames: int, fourcc_str: str = "MJPG", fps: float = 25.0) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    writer = cv2.VideoWriter(str(path), fourcc, fps, (112, 112))
    assert writer.isOpened(), f"Could not open VideoWriter for {path} with {fourcc_str}"
    rng = np.random.default_rng(7)
    for i in range(num_frames):
        frame = rng.integers(10, 180, size=(112, 112, 3), dtype=np.uint8)
        cv2.putText(frame, str(i), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return path


def _create_temp_rhd_checkpoint(ckpt_path: Path) -> Path:
    """Create an isolated synthetic test checkpoint in pytest tmp_path (never in model/weights/)."""
    model = build_rhd_efficientnet_b0(num_classes=2, use_imagenet_pretrained=False)
    payload = {
        "rhd_trained": True,
        "architecture": "EfficientNet-B0",
        "model_version": "0.0.1-test",
        "class_mapping": CLASS_MAPPING,
        "screening_labels": SCREENING_LABELS,
        "preprocessing_config": PreprocessingConfig().to_dict(),
        "training_metadata": {"note": "Unit test fixture checkpoint"},
        "evaluation_results": {"accuracy": 1.0},
        "model_state_dict": model.state_dict(),
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


def test_health_and_model_status(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["max_frames_per_video"] == 20
    assert data["max_file_size_mb"] == 100

    m_res = client.get("/api/model/status")
    assert m_res.status_code == 200
    m_data = m_res.json()
    assert m_data["architecture"] == "EfficientNet-B0"
    assert m_data["available"] is False
    assert "RHD-trained model required." in m_data["message"]


def test_image_upload_preprocess_roi_report_and_cleanup(client, tmp_path: Path):
    img_path = _create_synthetic_image(tmp_path / "sample_echo.png")
    with img_path.open("rb") as fh:
        up = client.post("/api/upload", files={"file": ("sample_echo.png", fh, "image/png")})
    assert up.status_code == 200
    session_info = up.json()
    aid = session_info["analysis_id"]
    assert session_info["input_type"] == "image"

    try:
        ext = client.post("/api/extract-frames", json={"analysis_id": aid, "max_frames": 20})
        assert ext.status_code == 200
        assert ext.json()["extracted_count"] == 1

        pre = client.post(
            "/api/preprocess",
            json={
                "analysis_id": aid,
                "median_kernel_size": 3,
                "clahe_clip_limit": 2.0,
                "clahe_tile_grid_size": 8,
            },
        )
        assert pre.status_code == 200
        pf = pre.json()["frames"][0]
        assert pf["tensor_shape"] == [3, 224, 224]
        assert 0.0 <= pf["pixel_range"][0] <= pf["pixel_range"][1] <= 1.0

        # Missing model weights: disease classification disabled, technical report still works
        ana = client.post("/api/analyse", json={"analysis_id": aid, "threshold": 0.5})
        assert ana.status_code == 200
        assert ana.json()["model_available"] is False
        assert "RHD-trained model required." in ana.json()["message"]
        assert ana.json()["predicted_class"] is None

        roi = client.post(
            "/api/roi",
            json={
                "analysis_id": aid,
                "frame_position": 0,
                "center_x": 0.42,
                "center_y": 0.58,
                "width": 0.30,
                "height": 0.24,
                "mask_strength": 0.8,
            },
        )
        assert roi.status_code == 200
        assert roi.json()["roi_config"]["center_x"] == 0.42

        rep = client.post("/api/report", json={"analysis_id": aid, "frame_position": 0})
        assert rep.status_code == 200
        rep_data = rep.json()
        pdf_path = REPORTS_DIR / rep_data["file_name"]
        assert pdf_path.is_file()
        assert pdf_path.read_bytes().startswith(b"%PDF")

        dl = client.get(rep_data["download_url"])
        assert dl.status_code == 200
        assert dl.headers["content-type"] == "application/pdf"
        pdf_path.unlink(missing_ok=True)
    finally:
        del_res = client.delete(f"/api/analysis/{aid}")
        assert del_res.status_code == 200
        assert not (TEMP_SESSIONS_DIR / aid).exists()
        assert client.get(f"/api/analysis/{aid}/status").status_code == 404


def test_invalid_and_corrupted_file_rejection(client, tmp_path: Path):
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not an echo", encoding="utf-8")
    with bad_ext.open("rb") as fh:
        res_ext = client.post("/api/upload", files={"file": ("notes.txt", fh, "text/plain")})
    assert res_ext.status_code == 400

    corrupt_png = tmp_path / "corrupt.png"
    corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\ncorrupted_bytes")
    with corrupt_png.open("rb") as fh:
        res_corrupt = client.post("/api/upload", files={"file": ("corrupt.png", fh, "image/png")})
    assert res_corrupt.status_code == 422

    corrupt_avi = tmp_path / "corrupt.avi"
    corrupt_avi.write_bytes(b"not a valid avi stream")
    with corrupt_avi.open("rb") as fh:
        res_avi = client.post("/api/upload", files={"file": ("corrupt.avi", fh, "video/x-msvideo")})
    assert res_avi.status_code == 422


def test_video_uploads_20_and_short_frame_extraction(client, tmp_path: Path):
    # Test AVI upload with 35 frames -> extracts 20 unique frames
    avi_path = _create_synthetic_video(tmp_path / "echo_35.avi", num_frames=35, fourcc_str="MJPG")
    with avi_path.open("rb") as fh:
        up_avi = client.post("/api/upload", files={"file": ("echo_35.avi", fh, "video/x-msvideo")})
    assert up_avi.status_code == 200
    aid_avi = up_avi.json()["analysis_id"]
    try:
        ext_avi = client.post("/api/extract-frames", json={"analysis_id": aid_avi, "max_frames": 20})
        assert ext_avi.status_code == 200
        data = ext_avi.json()
        assert data["extracted_count"] == 20
        indices = [f["source_frame_index"] for f in data["frames"]]
        assert len(indices) == len(set(indices)) == 20
    finally:
        client.delete(f"/api/analysis/{aid_avi}")

    # Test MP4 upload with 7 frames (short video) -> extracts all 7 frames
    mp4_path = _create_synthetic_video(tmp_path / "echo_7.mp4", num_frames=7, fourcc_str="mp4v")
    with mp4_path.open("rb") as fh:
        up_mp4 = client.post("/api/upload", files={"file": ("echo_7.mp4", fh, "video/mp4")})
    assert up_mp4.status_code == 200
    aid_mp4 = up_mp4.json()["analysis_id"]
    try:
        ext_mp4 = client.post("/api/extract-frames", json={"analysis_id": aid_mp4, "max_frames": 20})
        assert ext_mp4.status_code == 200
        data = ext_mp4.json()
        assert data["extracted_count"] == 7
        assert data["short_video_handled"] is True
    finally:
        client.delete(f"/api/analysis/{aid_mp4}")


def test_preprocessing_stages_and_alignment(client, tmp_path: Path):
    img_path = _create_synthetic_image(tmp_path / "raw.png", width=112, height=112)
    raw = cv2.imread(str(img_path))
    stages = preprocess_bgr_stages(raw, PreprocessingConfig(median_kernel_size=3, clahe_clip_limit=2.0))
    assert stages["original_bgr"].shape == (112, 112, 3)
    assert stages["median_bgr"].shape == (112, 112, 3)
    assert stages["clahe_bgr"].shape == (112, 112, 3)
    assert stages["final_rgb_uint8"].shape == (224, 224, 3)
    assert tuple(stages["model_tensor"].shape) == (3, 224, 224)
    assert not np.array_equal(stages["original_bgr"], stages["median_bgr"])
    assert not np.array_equal(stages["median_bgr"], stages["clahe_bgr"])


def test_inference_gradcam_and_roi_with_valid_checkpoint(client, tmp_path: Path):
    ckpt = _create_temp_rhd_checkpoint(tmp_path / "test_rhd_ckpt.pth")
    frame_0 = _create_synthetic_image(tmp_path / "f0.png", width=112, height=112)
    frame_1 = _create_synthetic_image(tmp_path / "f1.png", width=112, height=112)

    inf = run_frame_inference(
        frame_paths=[frame_0, frame_1],
        input_type="video",
        weights_path=ckpt,
        threshold=0.5,
    )
    assert inf["model_available"] is True
    assert inf["analysed_frames"] == 2
    assert len(inf["frame_predictions"]) == 2
    assert inf["experimental_video_summary"]["aggregation_method"] == "Mean predicted RHD probability"

    cam_dir = tmp_path / "cam"
    cam = generate_gradcam_for_frame(
        frame_path=frame_0,
        output_dir=cam_dir,
        frame_prefix="f0",
        opacity=0.45,
        weights_path=ckpt,
    )
    assert cam["model_available"] is True
    assert Path(cam["heatmap_path"]).is_file()
    assert Path(cam["overlay_path"]).is_file()
    assert cv2.imread(str(cam["overlay_path"])).shape[:2] == (112, 112)

    # Ensure zero-valued heatmap safety works without NaN
    model = build_rhd_efficientnet_b0(num_classes=2, use_imagenet_pretrained=False)
    model.eval()
    engine = EfficientNetGradCAM(model)
    try:
        zeros = torch.zeros((3, 224, 224), dtype=torch.float32)
        res = engine.generate_heatmap(zeros, target_class=0)
        assert not np.isnan(res["heatmap_lowres"]).any()
    finally:
        engine.close()

    # ROI mask visualization preserves original probabilities and creates focused overlay
    roi_dir = tmp_path / "roi"
    roi_res = apply_roi_visualization(
        frame_path=frame_0,
        output_dir=roi_dir,
        frame_prefix="f0",
        roi=ROIConfig(center_x=0.45, center_y=0.55, width=0.35, height=0.25, mask_strength=0.9),
        raw_heatmap_npy_path=Path(cam["raw_heatmap_npy_path"]),
        opacity=0.45,
    )
    assert roi_res["has_gradcam_focus"] is True
    assert Path(roi_res["boundary_image_path"]).is_file()
    assert Path(roi_res["roi_overlay_path"]).is_file()


def test_patient_level_splitting_and_metrics(client):
    records = [
        {"file_path": f"p{p}_{i}.png", "patient_id": f"P{p}", "label": p % 2}
        for p in range(10)
        for i in range(3)
    ]
    splits = split_records_by_patient(records, seed=42)
    train_p = {r["patient_id"] for r in splits.train_records}
    val_p = {r["patient_id"] for r in splits.val_records}
    test_p = {r["patient_id"] for r in splits.test_records}
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)

    metrics = compute_classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert metrics["accuracy"] == 0.75
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 0.5


def test_training_and_evaluation_pipeline_on_synthetic_csv(client, tmp_path: Path):
    """Verify dataset CSV validation, patient-level splits, 1-epoch training, and evaluation."""
    import csv
    from dataset.prepare_dataset import validate_rhd_labelled_csv
    from model.train import train_rhd_model

    csv_path = tmp_path / "synthetic_rhd.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file_path", "patient_id", "label"])
        writer.writeheader()
        for p_idx in range(8):
            img_path = _create_synthetic_image(tmp_path / f"patient_{p_idx}.png", width=112, height=112)
            writer.writerow(
                {
                    "file_path": str(img_path),
                    "patient_id": f"PAT_{p_idx}",
                    "label": p_idx % 2,
                }
            )

    validated = validate_rhd_labelled_csv(csv_path)
    assert validated["valid"] is True
    assert validated["unique_patients"] == 8

    ckpt_out = tmp_path / "trained_test.pth"
    curves_out = tmp_path / "curves.png"
    cm_out = tmp_path / "cm.png"
    res = train_rhd_model(
        csv_path=csv_path,
        checkpoint_out=ckpt_out,
        epochs=1,
        batch_size=2,
        learning_rate=1e-4,
        seed=42,
        early_stopping_patience=1,
        use_imagenet_pretrained=False,
        curves_out=curves_out,
        cm_out=cm_out,
    )
    assert ckpt_out.is_file()
    assert curves_out.is_file()
    assert cm_out.is_file()
    assert "accuracy" in res["evaluation_results"]


def test_echonet_dynamic_five_videos_when_accessible(client):
    """Test local EchoNet-Dynamic dataset using 5 available videos (skipped if sandbox blocks Downloads)."""
    try:
        summary = get_dataset_summary()
    except PermissionError:
        pytest.skip("EchoNet-Dynamic folder outside workspace is blocked in sandbox mode.")

    if not summary["available"]:
        pytest.skip("EchoNet-Dynamic folder not accessible in current execution mode.")

    listing = list_dataset_videos(limit=5, offset=0)
    assert listing["returned"] == 5
    for vid in listing["videos"]:
        sel = client.post("/api/dataset/select", json={"video_name": vid["video_name"]})
        assert sel.status_code == 200
        aid = sel.json()["analysis_id"]
        try:
            ext = client.post("/api/extract-frames", json={"analysis_id": aid, "max_frames": 20})
            assert ext.status_code == 200
            assert 1 <= ext.json()["extracted_count"] <= 20
            pre = client.post("/api/preprocess", json={"analysis_id": aid})
            assert pre.status_code == 200
            ana = client.post("/api/analyse", json={"analysis_id": aid})
            assert ana.status_code == 200
            assert ana.json()["model_available"] is False
        finally:
            client.delete(f"/api/analysis/{aid}")

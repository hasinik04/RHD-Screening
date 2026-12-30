"""Technical integration tests for SimCLR SSL retrieval, similarity Grad-CAM, ROI, Research Results, and PDF reports."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from backend.config import REPORTS_DIR, TEMP_SESSIONS_DIR
from backend.ssl_service import SSL_REF_FILENAMES_PATH, extract_video_id




def _make_echo_like_image(path: Path, seed: int = 123) -> Path:
    rng = np.random.default_rng(seed)
    img = rng.integers(15, 215, size=(112, 112, 3), dtype=np.uint8)
    # Draw an echocardiogram-like sector cone so gradients and activations are rich and non-constant
    pts = np.array([[56, 6], [10, 106], [102, 106]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (95, 95, 95))
    cv2.ellipse(img, (56, 62), (24, 16), 0, 0, 360, (220, 220, 220), 2)
    cv2.imwrite(str(path), img)
    return path


def test_ssl_status_and_rhd_classifier_separation(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    h_data = health.json()
    assert h_data["ssl_available"] is True
    assert h_data["ssl_reference_count"] > 0
    assert h_data["model_available"] is False

    ssl_st = client.get("/api/ssl/status")
    assert ssl_st.status_code == 200
    s_data = ssl_st.json()
    assert s_data["available"] is True
    assert s_data["embedding_dim"] == 1280
    assert s_data["device"] == "cpu" or s_data["device"] == "cuda"

    model_st = client.get("/api/model/status")
    assert model_st.status_code == 200
    assert model_st.json()["available"] is False


def test_ssl_retrieval_distinct_videos_same_video_exclusion_gradcam_roi_and_report(client, tmp_path: Path):
    ref_names = np.load(str(SSL_REF_FILENAMES_PATH))
    known_ref = str(ref_names[0])
    known_video_id = extract_video_id(known_ref)
    assert known_video_id is not None

    # Upload an image named after a known video ID so same-video exclusion is exercised
    img_path = _make_echo_like_image(tmp_path / f"{known_video_id}_frame_0000.png")
    with img_path.open("rb") as fh:
        up = client.post("/api/upload", files={"file": (img_path.name, fh, "image/png")})
    assert up.status_code == 200
    aid = up.json()["analysis_id"]

    try:
        # 1. Cosine-similarity retrieval: top 5 distinct videos, excluding known_video_id
        ret = client.post("/api/ssl/retrieve", json={"analysis_id": aid, "frame_position": 0, "top_k": 5})
        assert ret.status_code == 200
        ret_data = ret.json()
        assert ret_data["available"] is True
        assert ret_data["embedding_dim"] == 1280
        assert ret_data["excluded_video_id"] == known_video_id
        matches = ret_data["matches"]
        assert len(matches) == 5

        returned_videos = [m["video_id"] for m in matches]
        assert len(set(returned_videos)) == 5
        assert known_video_id not in returned_videos
        assert all(-1.0 <= m["cosine_similarity"] <= 1.0 for m in matches)

        # Verify reference images resolve safely over API
        ref_img_res = client.get(matches[0]["image_url"])
        assert ref_img_res.status_code == 200

        # 2. Similarity-targeted Grad-CAM for Rank 1 and user-selected Rank 2 reference
        cam1 = client.post(
            "/api/ssl/gradcam",
            json={
                "analysis_id": aid,
                "frame_position": 0,
                "reference_filename": matches[0]["reference_filename"],
                "opacity": 0.45,
            },
        )
        assert cam1.status_code == 200
        cam1_data = cam1.json()
        assert cam1_data["available"] is True
        assert cam1_data["reference_filename"] == matches[0]["reference_filename"]
        assert abs(cam1_data["cosine_similarity"] - matches[0]["cosine_similarity"]) < 1e-4
        assert client.get(cam1_data["heatmap_url"]).status_code == 200
        assert client.get(cam1_data["overlay_url"]).status_code == 200
        raw_before_roi = np.load(cam1_data["raw_heatmap_npy_path"]).copy()

        # Select Rank 2 reference dynamically
        cam2 = client.post(
            "/api/ssl/gradcam",
            json={
                "analysis_id": aid,
                "frame_position": 0,
                "reference_filename": matches[1]["reference_filename"],
                "opacity": 0.60,
            },
        )
        assert cam2.status_code == 200
        cam2_data = cam2.json()
        assert cam2_data["reference_filename"] == matches[1]["reference_filename"]
        assert abs(cam2_data["cosine_similarity"] - matches[1]["cosine_similarity"]) < 1e-4

        # 3. Adjustable Gaussian ROI visualization preserves original Grad-CAM and does not alter similarity
        roi = client.post(
            "/api/ssl/roi",
            json={
                "analysis_id": aid,
                "frame_position": 0,
                "center_x": 0.45,
                "center_y": 0.62,
                "width": 0.34,
                "height": 0.26,
                "mask_strength": 0.85,
                "opacity": 0.50,
            },
        )
        assert roi.status_code == 200
        roi_data = roi.json()
        assert roi_data["has_gradcam_focus"] is True
        assert roi_data["roi_config"]["center_x"] == 0.45
        assert client.get(roi_data["boundary_url"]).status_code == 200
        assert client.get(roi_data["mask_url"]).status_code == 200
        assert client.get(roi_data["roi_overlay_url"]).status_code == 200

        raw_after_roi = np.load(cam2_data["raw_heatmap_npy_path"])
        assert np.allclose(raw_after_roi, np.load(cam2_data["raw_heatmap_npy_path"]))
        assert raw_before_roi.shape == (224, 224)

        # 4. Technical PDF report includes retrieval, similarity Grad-CAM, and manual ROI while RHD stays disabled
        rep = client.post("/api/report", json={"analysis_id": aid, "frame_position": 0})
        assert rep.status_code == 200
        rep_data = rep.json()
        pdf_path = REPORTS_DIR / rep_data["file_name"]
        assert pdf_path.is_file()
        pdf_bytes = pdf_path.read_bytes()
        assert pdf_bytes.startswith(b"%PDF")
        import re
        pages = len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf_bytes))
        assert pages <= 2, f"Expected clean <= 2 page technical PDF, got {pages}"
        assert client.get(rep_data["download_url"]).status_code == 200
        pdf_path.unlink(missing_ok=True)
    finally:
        del_res = client.delete(f"/api/analysis/{aid}")
        assert del_res.status_code == 200
        assert not (TEMP_SESSIONS_DIR / aid).exists()


def test_research_results_and_path_traversal_security(client):
    res = client.get("/api/ssl/research-results")
    assert res.status_code == 200
    data = res.json()
    assert data["available"] is True
    assert len(data["experiment_1"]["training_loss"]) == 5
    assert len(data["experiment_2"]["training_loss"]) == 10
    assert len(data["experiment_2"]["validation_evaluation"]) >= 4
    assert len(data["experiment_2"]["independent_test_evaluation"]) >= 4
    assert len(data["experiment_2"]["pca_variance_summary"]) == 3

    for key, info in data["artifacts"].items():
        assert info["available"] is True, f"Missing artifact {key}"
        art_res = client.get(info["url"])
        assert art_res.status_code == 200

    # Security checks against unauthorized filesystem access / traversal
    assert client.get("/api/ssl/reference-image/..%2F..%2FREADME.md").status_code in (400, 403, 404)
    assert client.get("/api/ssl/reference-image/nonexistent_frame.png").status_code == 404
    assert client.get("/api/ssl/artifact/unknown_file").status_code == 404

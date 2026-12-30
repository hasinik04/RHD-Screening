"""Technical integration tests for the 11-subject RHD research cohort, results dashboard, PDF reports, and safety."""

from __future__ import annotations

from pathlib import Path


from backend.config import REPORTS_DIR




def test_rhd_research_subjects_and_held_out_fold_details(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["rhd_research_available"] is True
    # Arbitrary upload RHD classifier must stay disabled
    assert health.json()["model_available"] is False

    res = client.get("/api/rhd-research/subjects")
    assert res.status_code == 200
    data = res.json()
    assert data["available"] is True
    assert data["cohort_size"] == 11
    assert data["clinical_verification_status"] == "Source screening labels verified: 11/11 matched."
    assert len(data["subjects"]) == 11

    # Inspect a subject with valid nonconstant maps (01-027) and one with a known constant grayscale map (01-108)
    s1 = client.get("/api/rhd-research/subject/01-027")
    assert s1.status_code == 200
    d1 = s1.json()
    assert d1["fold"] == 1
    assert d1["assigned_screening_status"] == "Negative"
    assert d1["experimental_prediction"] == 0
    assert abs(d1["experimental_screening_score"] - d1["saved_oof_score"]) < 1e-4
    assert d1["grayscale"]["is_constant_heatmap"] is False
    assert d1["color_doppler"]["is_constant_heatmap"] is False
    assert client.get(d1["grayscale"]["original_url"]).status_code == 200
    assert client.get(d1["grayscale"]["overlay_url"]).status_code == 200
    assert client.get(d1["grayscale"]["roi_overlay_url"]).status_code == 200
    assert client.get(d1["color_doppler"]["original_url"]).status_code == 200
    assert client.get(d1["color_doppler"]["roi_overlay_url"]).status_code == 200

    s_const = client.get("/api/rhd-research/subject/01-108")
    assert s_const.status_code == 200
    dc = s_const.json()
    assert dc["grayscale"]["is_constant_heatmap"] is True
    assert dc["grayscale"]["cam_range"] == 0.0
    assert dc["color_doppler"]["is_constant_heatmap"] is False


def test_rhd_research_results_metrics_and_artifacts(client):
    res = client.get("/api/rhd-research/results")
    assert res.status_code == 200
    data = res.json()
    assert data["available"] is True

    hl = data["summary_highlights"]
    assert hl["subjects"] == 11
    assert hl["accuracy_pct"] == 81.82
    assert hl["precision_pct"] == 100.0
    assert hl["sensitivity_pct"] == 75.0
    assert hl["specificity_pct"] == 100.0
    assert hl["f1_score_pct"] == 85.71
    assert hl["balanced_accuracy_pct"] == 87.5
    assert hl["roc_auc"] == 0.8333
    assert hl["doppler_only_roc_auc"] == 0.9167
    assert hl["nonconstant_gradcam_maps"] == 19
    assert hl["total_gradcam_maps"] == 22
    assert hl["roi_concentration_before_pct"] == 8.88
    assert hl["roi_concentration_after_pct"] == 21.87

    assert len(data["model_comparison"]) == 3
    assert len(data["modality_ablation"]) == 3
    assert len(data["roi_quantitative_metrics"]) == 19
    assert len(data["roi_quantitative_summary"]) == 2
    assert len(data["occlusion_metrics"]) == 19
    assert len(data["cv_predictions"]) == 11

    cm = data["confusion_matrix"]
    assert (cm["tn"], cm["fp"], cm["fn"], cm["tp"]) == (3, 0, 2, 6)
    assert len(data["roc_curve_points"]) >= 3

    for key, info in data["artifacts"].items():
        assert info["available"] is True, f"Missing RHD artifact {key}"
        assert client.get(info["url"]).status_code == 200


def test_rhd_research_security_and_pdf_report(client):
    # Reject unknown subjects, unknown image keys, path traversal, and never expose DICOM files
    assert client.get("/api/rhd-research/subject/nonexistent").status_code == 404
    assert client.get("/api/rhd-research/image/01-027/unknown_key").status_code == 404
    assert client.get("/api/rhd-research/image/..%2Fdicom/gray_original").status_code in (400, 403, 404)
    assert client.get("/api/rhd-research/artifact/bad_key").status_code == 404

    rep = client.post("/api/rhd-research/report/01-027")
    assert rep.status_code == 200
    rep_data = rep.json()
    assert rep_data["subject_id"] == "01-027"
    pdf_path = REPORTS_DIR / rep_data["file_name"]
    assert pdf_path.is_file()
    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF")

    # Verify clean 2-page pagination (no nearly empty page 3)
    page_count = pdf_bytes.count(b"/Type /Page\n") + pdf_bytes.count(b"/Type /Page ")
    assert page_count == 2, f"Expected 2 pages, got {page_count}"

    dl = client.get(rep_data["download_url"])
    assert dl.status_code == 200
    assert dl.headers["content-type"] == "application/pdf"
    pdf_path.unlink(missing_ok=True)

    # Also verify a 1.0000-score subject with constant grayscale heatmap (01-108)
    rep2 = client.post("/api/rhd-research/report/01-108")
    assert rep2.status_code == 200
    pdf2_path = REPORTS_DIR / rep2.json()["file_name"]
    assert pdf2_path.is_file()
    pdf2_bytes = pdf2_path.read_bytes()
    page_count2 = pdf2_bytes.count(b"/Type /Page\n") + pdf2_bytes.count(b"/Type /Page ")
    assert page_count2 == 2, f"Expected 2 pages for 01-108, got {page_count2}"
    pdf2_path.unlink(missing_ok=True)

"""Read-only service for the 11-subject RHD screening research cohort, fold classifiers, Grad-CAM, ROI, and results."""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve

from backend.config import BASE_DIR, is_within_directory

RHD_DIR = (BASE_DIR / "rhd_dataset").resolve()
RHD_RESULTS_DIR = RHD_DIR / "results"
RHD_WEIGHTS_DIR = RHD_DIR / "weights"
RHD_GRADCAM_DIR = RHD_DIR / "gradcam"
RHD_VALVE_ROI_DIR = RHD_DIR / "valve_roi"

# Explicitly forbid any access to original DICOM directory
RHD_DICOM_DIR = RHD_DIR / "dicom"

ALLOWLISTED_RESULT_ARTIFACTS: dict[str, Path] = {
    "confusion_matrix": RHD_RESULTS_DIR / "confusion_matrix.png",
    "roc_curve": RHD_RESULTS_DIR / "roc_curve.png",
    "model_comparison": RHD_RESULTS_DIR / "model_comparison.png",
    "roi_quantitative_comparison": RHD_RESULTS_DIR / "roi_quantitative_comparison.png",
    "roi_mask": RHD_VALVE_ROI_DIR / "roi_mask.png",
}


def _read_csv_rows(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            parsed: dict[str, Any] = {}
            for k, v in row.items():
                if v is None:
                    parsed[k] = None
                    continue
                val = v.strip()
                if val in ("True", "False"):
                    parsed[k] = val == "True"
                    continue
                # Preserve patient/subject identifiers like 01-027 as strings
                if k in ("patient_id", "Patient", "Modality", "Model", "modality", "screening_status", "label_source", "roi_type"):
                    parsed[k] = val
                    continue
                try:
                    if "." in val or "e" in val.lower():
                        parsed[k] = float(val)
                    else:
                        parsed[k] = int(val)
                except ValueError:
                    parsed[k] = val
            rows.append(parsed)
    return rows


def is_rhd_research_available() -> bool:
    """Return True when the completed rhd_dataset results, metadata, and fold classifiers exist."""
    required = [
        RHD_DIR / "patient_labels.csv",
        RHD_RESULTS_DIR / "cv_predictions.csv",
        RHD_RESULTS_DIR / "evaluation_metrics.csv",
        RHD_RESULTS_DIR / "patient_features.npy",
        RHD_RESULTS_DIR / "patient_metadata.csv",
        RHD_GRADCAM_DIR / "gradcam_manifest.csv",
        RHD_WEIGHTS_DIR / "screening_fold_1.joblib",
        RHD_WEIGHTS_DIR / "screening_fold_2.joblib",
        RHD_WEIGHTS_DIR / "screening_fold_3.joblib",
    ]
    return all(p.is_file() for p in required)


@lru_cache(maxsize=3)
def _load_fold_classifier(fold: int) -> Any:
    if fold not in (1, 2, 3):
        raise ValueError(f"Invalid fold {fold}; expected 1, 2, or 3.")
    clf_path = (RHD_WEIGHTS_DIR / f"screening_fold_{fold}.joblib").resolve()
    if not is_within_directory(clf_path, RHD_WEIGHTS_DIR) or not clf_path.is_file():
        raise FileNotFoundError(f"Fold classifier for fold {fold} not found.")
    return joblib.load(clf_path)


@lru_cache(maxsize=1)
def _load_patient_feature_matrix() -> tuple[np.ndarray, dict[str, dict[str, Any]]]:
    feats = np.load(str(RHD_RESULTS_DIR / "patient_features.npy"))
    meta_rows = _read_csv_rows(RHD_RESULTS_DIR / "patient_metadata.csv")
    index_map: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(meta_rows):
        sid = str(row["patient_id"])
        index_map[sid] = {"row_index": idx, **row}
    return feats, index_map


@lru_cache(maxsize=1)
def _get_subject_allowlist() -> dict[str, dict[str, Any]]:
    labels_rows = {str(r["patient_id"]): r for r in _read_csv_rows(RHD_DIR / "patient_labels.csv")}
    cv_rows = {str(r["patient_id"]): r for r in _read_csv_rows(RHD_RESULTS_DIR / "cv_predictions.csv")}
    allowlist: dict[str, dict[str, Any]] = {}
    for sid, cv in cv_rows.items():
        lbl_info = labels_rows.get(sid, {})
        allowlist[sid] = {
            "subject_id": sid,
            "fold": int(cv["fold"]),
            "assigned_label": int(cv["label"]),
            "assigned_screening_status": str(
                lbl_info.get("screening_status") or ("Positive" if int(cv["label"]) == 1 else "Negative")
            ),
            "label_source": str(lbl_info.get("label_source") or "WHF23-scr"),
            "saved_oof_prediction": int(cv["prediction"]),
            "saved_oof_score": float(cv["positive_score"]),
        }
    return allowlist


def _subject_image_paths(subject_id: str) -> dict[str, Path]:
    """Return strict whitelisted PNG paths for a valid de-identified subject ID (never DICOM)."""
    allowlist = _get_subject_allowlist()
    if subject_id not in allowlist:
        raise FileNotFoundError(f"Research subject '{subject_id}' not found.")

    gdir = (RHD_GRADCAM_DIR / subject_id).resolve()
    rdir = (RHD_VALVE_ROI_DIR / subject_id).resolve()

    candidates = {
        "gray_original": gdir / "grayscale_original.png",
        "gray_heatmap": gdir / "grayscale_heatmap.png",
        "gray_overlay": gdir / "grayscale_overlay.png",
        "gray_roi_overlay": rdir / "grayscale_roi_overlay.png",
        "doppler_original": gdir / "color_doppler_original.png",
        "doppler_heatmap": gdir / "color_doppler_heatmap.png",
        "doppler_overlay": gdir / "color_doppler_overlay.png",
        "doppler_roi_overlay": rdir / "color_doppler_roi_overlay.png",
    }
    return candidates


def resolve_rhd_subject_image(subject_id: str, image_key: str) -> Path:
    """Resolve and validate a subject's Grad-CAM / ROI / standardized PNG without exposing DICOMs."""
    if not subject_id or "/" in subject_id or "\\" in subject_id or ".." in subject_id:
        raise ValueError("Invalid subject ID.")
    paths = _subject_image_paths(subject_id)
    target = paths.get(image_key)
    if target is None:
        raise FileNotFoundError(f"Unknown subject image key '{image_key}'.")
    resolved = target.resolve()
    if is_within_directory(resolved, RHD_DICOM_DIR):
        raise PermissionError("Access to original DICOM files is prohibited.")
    if not (is_within_directory(resolved, RHD_GRADCAM_DIR) or is_within_directory(resolved, RHD_VALVE_ROI_DIR)):
        raise PermissionError("Access denied: path escapes allowed RHD visualization directories.")
    if not resolved.is_file():
        raise FileNotFoundError(f"Image '{image_key}' not available for subject '{subject_id}'.")
    return resolved


def resolve_rhd_research_artifact(artifact_key: str) -> Path:
    """Resolve an allowlisted RHD research figure inside rhd_dataset/results or valve_roi."""
    target = ALLOWLISTED_RESULT_ARTIFACTS.get(artifact_key)
    if target is None:
        raise FileNotFoundError(f"Unknown RHD research artifact '{artifact_key}'.")
    resolved = target.resolve()
    if not is_within_directory(resolved, RHD_DIR) or not resolved.is_file():
        raise FileNotFoundError(f"Artifact file unavailable: {artifact_key}")
    return resolved


def list_rhd_research_subjects() -> dict[str, Any]:
    """Return all 11 de-identified RHD research subjects with held-out fold metadata."""
    if not is_rhd_research_available():
        return {"available": False, "subjects": [], "message": "RHD research dataset/results not found."}

    allowlist = _get_subject_allowlist()
    gradcam_rows = _read_csv_rows(RHD_GRADCAM_DIR / "gradcam_manifest.csv")
    gradcam_by_subj: dict[str, dict[str, Any]] = {}
    for row in gradcam_rows:
        sid = str(row["patient_id"])
        mod = str(row["modality"])
        gradcam_by_subj.setdefault(sid, {})[mod] = {
            "valid_heatmap": bool(row["valid_heatmap"]),
            "cam_range": float(row["cam_range"]),
            "gradient_norm": float(row["gradient_norm"]),
        }

    subjects: list[dict[str, Any]] = []
    for sid in sorted(allowlist.keys()):
        base = allowlist[sid]
        gc = gradcam_by_subj.get(sid, {})
        gray_valid = bool((gc.get("grayscale") or {}).get("valid_heatmap", False))
        doppler_valid = bool((gc.get("color_doppler") or {}).get("valid_heatmap", False))
        subjects.append(
            {
                **base,
                "predicted_screening_status": "Possible RHD (Experimental)" if base["saved_oof_prediction"] == 1 else "No RHD Indication (Experimental)",
                "grayscale_nonconstant_gradcam": gray_valid,
                "doppler_nonconstant_gradcam": doppler_valid,
            }
        )

    return {
        "available": True,
        "cohort_size": len(subjects),
        "preprocessed_images_count": 440,
        "cross_validation": "3-fold patient-level cross-validation",
        "encoder": "SimCLR Pretrained EfficientNet-B0 (Experiment 1)",
        "clinical_verification_status": "Source screening labels verified: 11/11 matched.",
        "label_verification_summary": {
            "workbook_name": "clinical_data_and_classifications.xlsx",
            "worksheets_matched": ["Final", "WHF23-scr"],
            "total_subjects": 11,
            "positive_screening_labels": 8,
            "negative_screening_labels": 3,
            "matching_labels": "11/11",
            "label_mismatches": 0,
            "label_type_note": (
                "WHF23-scr entries are screening labels rather than confirmed diagnostic classifications; "
                "source workbook agreement does not establish clinical diagnostic accuracy."
            ),
        },
        "disclaimer": (
            "Academic research prototype on 11 subjects (440 preprocessed RHD images) using SimCLR features "
            "and held-out logistic regression under 3-fold patient-level cross-validation. Screening labels (8 Positive, "
            "3 Negative) verified 11/11 against source workbook (0 mismatches), but WHF23-scr screening labels are not "
            "diagnostic classifications, source label agreement does not establish clinical diagnostic accuracy, and "
            "arbitrary uploads are excluded from held-out fold classification."
        ),
        "subjects": subjects,
    }


def get_rhd_subject_detail(subject_id: str) -> dict[str, Any]:
    """Compute held-out fold screening inference and load Grad-CAM, ROI, and occlusion metrics for one subject."""
    if not is_rhd_research_available():
        raise FileNotFoundError("RHD research dataset/results are not available.")

    allowlist = _get_subject_allowlist()
    if subject_id not in allowlist:
        raise FileNotFoundError(f"Research subject '{subject_id}' not found.")

    info = allowlist[subject_id]
    fold = info["fold"]

    # Run actual held-out fold classifier on the subject's extracted 2560-D feature vector
    feats, meta_map = _load_patient_feature_matrix()
    row_idx = int(meta_map[subject_id]["row_index"])
    patient_vec = feats[row_idx].reshape(1, -1)
    clf = _load_fold_classifier(fold)
    live_prob = float(clf.predict_proba(patient_vec)[0, 1])
    live_pred = int(clf.predict(patient_vec)[0])

    gradcam_rows = [r for r in _read_csv_rows(RHD_GRADCAM_DIR / "gradcam_manifest.csv") if str(r["patient_id"]) == subject_id]
    roi_rows = [r for r in _read_csv_rows(RHD_RESULTS_DIR / "roi_quantitative_metrics.csv") if str(r["Patient"]) == subject_id]
    occ_rows = [r for r in _read_csv_rows(RHD_RESULTS_DIR / "occlusion_metrics.csv") if str(r["Patient"]) == subject_id]

    gradcam_by_mod = {str(r["modality"]): r for r in gradcam_rows}
    roi_by_mod = {str(r["Modality"]): r for r in roi_rows}
    occ_by_mod = {str(r["Modality"]): r for r in occ_rows}

    paths = _subject_image_paths(subject_id)

    def _modality_bundle(modality_key: str, prefix: str) -> dict[str, Any]:
        gc = gradcam_by_mod.get(modality_key, {})
        valid_hm = bool(gc.get("valid_heatmap", False))
        cam_range = float(gc.get("cam_range", 0.0))
        grad_norm = float(gc.get("gradient_norm", 0.0))
        return {
            "modality": modality_key,
            "valid_heatmap": valid_hm,
            "is_constant_heatmap": not valid_hm,
            "cam_range": round(cam_range, 6),
            "gradient_norm": round(grad_norm, 6),
            "heatmap_note": (
                "Nonconstant gradient-based Grad-CAM heatmap generated."
                if valid_hm
                else "Constant/zero Grad-CAM heatmap (cam_range=0.0): colored overlay omitted to avoid misleading attribution."
            ),
            "original_url": f"/api/rhd-research/image/{subject_id}/{prefix}_original",
            "heatmap_url": f"/api/rhd-research/image/{subject_id}/{prefix}_heatmap",
            "overlay_url": f"/api/rhd-research/image/{subject_id}/{prefix}_overlay",
            "roi_overlay_url": f"/api/rhd-research/image/{subject_id}/{prefix}_roi_overlay",
            "original_path": str(paths[f"{prefix}_original"]),
            "heatmap_path": str(paths[f"{prefix}_heatmap"]),
            "overlay_path": str(paths[f"{prefix}_overlay"]),
            "roi_overlay_path": str(paths[f"{prefix}_roi_overlay"]),
            "roi_metrics": roi_by_mod.get(modality_key),
            "occlusion_metrics": occ_by_mod.get(modality_key),
        }

    return {
        "available": True,
        "subject_id": subject_id,
        "fold": fold,
        "encoder": "SimCLR Pretrained EfficientNet-B0 (Experiment 1)",
        "classifier": f"Held-out Fold {fold} Logistic Regression (2560-D Grayscale+Doppler)",
        "assigned_label": info["assigned_label"],
        "assigned_screening_status": info["assigned_screening_status"],
        "label_source": info["label_source"],
        "clinical_verification_status": "Source screening labels verified: 11/11 matched.",
        "label_verification_note": (
            "Verified 11/11 matching WHF23-scr screening labels across Final and WHF23-scr worksheets in "
            "clinical_data_and_classifications.xlsx (8 Positive, 3 Negative, 0 mismatches). WHF23-scr screening "
            "labels are distinct from confirmed diagnostic classifications, and source label agreement does not "
            "establish clinical diagnostic accuracy."
        ),
        "experimental_prediction": live_pred,
        "experimental_prediction_label": "Possible RHD (Experimental)" if live_pred == 1 else "No RHD Indication (Experimental)",
        "experimental_screening_score": round(live_prob, 6),
        "saved_oof_prediction": info["saved_oof_prediction"],
        "saved_oof_score": round(info["saved_oof_score"], 6),
        "score_disclaimer": (
            "Experimental screening score is an out-of-fold classifier output from a 11-subject 3-fold CV study. "
            "It is NOT a clinically calibrated disease probability."
        ),
        "roi_explanation": (
            "The valve-focused ROI applies a fixed Gaussian spatial prior (center=(0.50, 0.65), sigma=(0.18, 0.14), "
            "soft_mask = 0.15 + 0.85 * mask) to the visualization only. It is NOT verified automatic valve detection "
            "and does not alter classifier scores."
        ),
        "grayscale": _modality_bundle("grayscale", "gray"),
        "color_doppler": _modality_bundle("color_doppler", "doppler"),
    }


def get_rhd_research_results() -> dict[str, Any]:
    """Load all 7 saved RHD evaluation CSVs, confusion matrix, ROC points, and summary statistics."""
    if not is_rhd_research_available():
        return {"available": False, "message": "RHD research results directory not found."}

    eval_rows = _read_csv_rows(RHD_RESULTS_DIR / "evaluation_metrics.csv")
    eval_map = {str(r["Metric"]): float(r["Value"]) for r in eval_rows}

    model_comp = _read_csv_rows(RHD_RESULTS_DIR / "model_comparison.csv")
    modality_ablation = _read_csv_rows(RHD_RESULTS_DIR / "modality_ablation.csv")
    roi_metrics = _read_csv_rows(RHD_RESULTS_DIR / "roi_quantitative_metrics.csv")
    roi_summary = _read_csv_rows(RHD_RESULTS_DIR / "roi_quantitative_summary.csv")
    occlusion_metrics = _read_csv_rows(RHD_RESULTS_DIR / "occlusion_metrics.csv")
    cv_predictions = _read_csv_rows(RHD_RESULTS_DIR / "cv_predictions.csv")
    gradcam_manifest = _read_csv_rows(RHD_GRADCAM_DIR / "gradcam_manifest.csv")

    y_true = [int(r["label"]) for r in cv_predictions]
    y_pred = [int(r["prediction"]) for r in cv_predictions]
    y_score = [float(r["positive_score"]) for r in cv_predictions]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    roc_points = [
        {"fpr": round(float(x), 4), "tpr": round(float(y), 4), "threshold": round(float(t), 4) if np.isfinite(t) else 1.0}
        for x, y, t in zip(fpr, tpr, thresholds)
    ]

    nonconstant_count = sum(1 for r in gradcam_manifest if bool(r.get("valid_heatmap")))
    total_gradcam_maps = len(gradcam_manifest)

    roi_before_mean = float(np.mean([float(r["ROI Concentration Before"]) for r in roi_metrics])) if roi_metrics else 0.0
    roi_after_mean = float(np.mean([float(r["ROI Concentration After"]) for r in roi_metrics])) if roi_metrics else 0.0

    doppler_row = next((r for r in modality_ablation if str(r["Modality"]).lower().startswith("doppler")), {})

    summary_highlights = {
        "subjects": len(cv_predictions),
        "cross_validation": "3-fold patient-level cross-validation",
        "accuracy_pct": round(eval_map.get("Accuracy", 0.0) * 100.0, 2),
        "precision_pct": round(eval_map.get("Precision", 0.0) * 100.0, 2),
        "sensitivity_pct": round(eval_map.get("Sensitivity", 0.0) * 100.0, 2),
        "specificity_pct": round(eval_map.get("Specificity", 0.0) * 100.0, 2),
        "f1_score_pct": round(eval_map.get("F1-score", 0.0) * 100.0, 2),
        "balanced_accuracy_pct": round(eval_map.get("Balanced Accuracy", 0.0) * 100.0, 2),
        "roc_auc": round(eval_map.get("ROC-AUC", 0.0), 4),
        "doppler_only_roc_auc": round(float(doppler_row.get("ROC-AUC", 0.0)), 4),
        "nonconstant_gradcam_maps": nonconstant_count,
        "total_gradcam_maps": total_gradcam_maps,
        "roi_concentration_before_pct": round(roi_before_mean, 2),
        "roi_concentration_after_pct": round(roi_after_mean, 2),
    }

    artifacts = {
        key: {
            "available": path.is_file(),
            "url": f"/api/rhd-research/artifact/{key}" if path.is_file() else None,
        }
        for key, path in ALLOWLISTED_RESULT_ARTIFACTS.items()
    }

    return {
        "available": True,
        "project_title": "Grad-CAM Based Explainable Deep Learning for Valve-Focused Rheumatic Heart Disease Screening",
        "summary_highlights": summary_highlights,
        "evaluation_metrics": eval_rows,
        "model_comparison": model_comp,
        "modality_ablation": modality_ablation,
        "roi_quantitative_metrics": roi_metrics,
        "roi_quantitative_summary": roi_summary,
        "occlusion_metrics": occlusion_metrics,
        "cv_predictions": cv_predictions,
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "roc_curve_points": roc_points,
        "artifacts": artifacts,
        "limitations": [
            "Small cohort size of 11 research subjects (440 preprocessed RHD images) evaluated with 3-fold patient-level cross-validation.",
            "Source screening labels verified: 11/11 matched (8 Positive, 3 Negative, 0 mismatches across Final and WHF23-scr worksheets in clinical_data_and_classifications.xlsx); WHF23-scr screening classifications are distinct from clinical diagnostic classifications, and source agreement does not establish clinical diagnostic accuracy.",
            "Experimental screening scores are not clinically calibrated disease probabilities.",
            "Held-out fold classifiers are not enabled for arbitrary uploaded images or videos.",
            "3 of 22 Grad-CAM maps (grayscale 01-108, 01-513, 01-584) produced zero/constant activations and are explicitly identified.",
            "Valve-focused ROI uses a fixed Gaussian spatial prior, not verified automatic mitral valve detection.",
        ],
    }

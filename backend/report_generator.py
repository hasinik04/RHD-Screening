"""PDF screening and technical processing report generator using ReportLab."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.config import REPORTS_DIR, RESEARCH_DISCLAIMER

PROJECT_TITLE = "Grad-CAM Based Explainable Deep Learning for Valve-Focused Rheumatic Heart Disease Screening"


def _safe_image(path_str: str | Path | None, max_width: float = 2.6 * inch, max_height: float = 2.0 * inch) -> RLImage | Paragraph:
    if not path_str:
        return Paragraph("Not available", getSampleStyleSheet()["Normal"])
    p = Path(path_str)
    if not p.is_file():
        return Paragraph("Image file unavailable", getSampleStyleSheet()["Normal"])
    img = RLImage(str(p))
    iw, ih = img.imageWidth, img.imageHeight
    if iw > 0 and ih > 0:
        scale = min(max_width / iw, max_height / ih)
        img.drawWidth = iw * scale
        img.drawHeight = ih * scale
    else:
        img.drawWidth = max_width
        img.drawHeight = max_height
    return img


def _draw_research_footer(canvas: Any, doc: Any) -> None:
    """Draw a subtle navy/teal footer with page number on every page."""
    canvas.saveState()
    page_w, page_h = A4

    canvas.setFillColor(colors.HexColor("#0F172A"))
    canvas.rect(0, page_h - 8, page_w, 8, fill=1, stroke=0)

    canvas.setFont("Helvetica-Bold", 8)
    canvas.setFillColor(colors.HexColor("#0D9488"))
    canvas.drawString(
        doc.leftMargin,
        page_h - 23,
        "RHD SCREENING AI | RESEARCH REPORT",
    )
    y = 0.34 * inch
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, y + 10, page_w - doc.rightMargin, y + 10)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(
        doc.leftMargin,
        y,
        "RHD Screening AI — Academic Research Prototype (Not a Confirmed Medical Diagnosis)",
    )
    canvas.drawRightString(page_w - doc.rightMargin, y, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf_report(session_data: dict[str, Any], frame_position: int = 0) -> dict[str, Any]:
    """Generate a cleanly wrapped, paginated PDF screening or technical processing report."""
    report_id = f"RHD-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    timestamp_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    output_path = REPORTS_DIR / f"{report_id}.pdf"

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=14.5,
        leading=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=3,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=9.0,
        leading=12,
        textColor=colors.HexColor("#0D9488"),
        spaceAfter=5,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=10.5,
        leading=13.5,
        textColor=colors.HexColor("#0D9488"),
        spaceBefore=7,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontSize=9.0,
        leading=12,
        textColor=colors.HexColor("#1E293B"),
    )
    cell_label_style = ParagraphStyle(
        "TechCellLabel",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.0,
        leading=10.5,
        textColor=colors.HexColor("#0F172A"),
        wordWrap="LTR",
    )
    cell_value_style = ParagraphStyle(
        "TechCellValue",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.0,
        leading=10.5,
        textColor=colors.HexColor("#1E293B"),
        wordWrap="LTR",
    )
    table_header_style = ParagraphStyle(
        "TechTableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.0,
        leading=10.5,
        textColor=colors.white,
        wordWrap="LTR",
    )
    disclaimer_style = ParagraphStyle(
        "DisclaimerStyle",
        parent=styles["Normal"],
        fontSize=8.2,
        leading=11.2,
        textColor=colors.HexColor("#7F1D1D"),
        backColor=colors.HexColor("#FEF2F2"),
        borderColor=colors.HexColor("#FECACA"),
        borderWidth=0.6,
        borderPadding=6,
    )

    extraction = session_data.get("extraction") or {}
    preprocessing = session_data.get("preprocessing") or {}
    analysis = session_data.get("analysis") or {}
    gradcam = session_data.get("gradcam") or {}
    roi = session_data.get("roi") or {}
    ssl_retrieval = session_data.get("ssl_retrieval") or {}
    ssl_gradcam = session_data.get("ssl_gradcam") or {}
    ssl_roi = session_data.get("ssl_roi") or {}

    model_available = bool(analysis.get("model_available"))
    has_ssl = bool(ssl_retrieval.get("available") or ssl_gradcam.get("available"))
    report_type = (
        "Explainable AI Screening Report"
        if model_available
        else "Technical Processing Report — SimCLR Encoder Active; Open-Upload RHD Classification Disabled"
    )

    frames_list = extraction.get("frames") or []
    pre_frames = preprocessing.get("frames") or []

    safe_pos = max(0, min(int(frame_position), max(len(frames_list) - 1, 0)))
    orig_frame_path = frames_list[safe_pos]["image_path"] if frames_list else None
    pre_frame_path = None
    for pf in pre_frames:
        if pf.get("frame_position") == safe_pos:
            pre_frame_path = pf.get("final_path")
            break
    if pre_frame_path is None and pre_frames:
        pre_frame_path = pre_frames[0].get("final_path")

    gradcam_heatmap_path = gradcam.get("heatmap_path") if gradcam.get("model_available") else None
    gradcam_overlay_path = gradcam.get("overlay_path") if gradcam.get("model_available") else None
    roi_overlay_path = roi.get("roi_overlay_path") or roi.get("boundary_image_path")

    pre_cfg = preprocessing.get("config") or {}
    pre_techniques = (
        f"1) Median Filtering (kernel={pre_cfg.get('median_kernel_size', 3)}), "
        f"2) CLAHE (clip={pre_cfg.get('clahe_clip_limit', 2.0)}, "
        f"grid={pre_cfg.get('clahe_tile_grid_size', 8)}x{pre_cfg.get('clahe_tile_grid_size', 8)}), "
        f"3) Resize ({pre_cfg.get('target_width', 224)}x{pre_cfg.get('target_height', 224)}), "
        "4) RGB Channel Conversion, 5) Pixel Normalization [0, 1], 6) ImageNet Tensor Standardization"
    )

    left_margin = 0.55 * inch
    right_margin = 0.55 * inch
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=left_margin,
        rightMargin=right_margin,
        topMargin=0.52 * inch,
        bottomMargin=0.52 * inch,
    )
    usable_width = A4[0] - left_margin - right_margin
    half_col_w = usable_width / 2.0
    img_max_w = half_col_w - 0.25 * inch
    img_max_h = 1.40 * inch

    story: list[Any] = [
        Paragraph(PROJECT_TITLE, title_style),
        Paragraph(f"<b>{report_type}</b>", subtitle_style),
    ]

    open_ckpt_status = (
        str(analysis.get("model_version") or "Loaded")
        if model_available
        else "Not Available for External Inputs"
    )
    meta_pairs = [
        ("Report ID", report_id, "Generated At", timestamp_str),
        ("File Name", escape(str(session_data.get("file_name", "N/A"))), "Input Type", str(session_data.get("input_type", "N/A")).upper()),
        ("Source", str(session_data.get("source_type", "upload")), "Video Duration", f"{extraction.get('duration_sec', 0.0)} s" if session_data.get("input_type") == "video" else "N/A (Image)"),
        ("Extracted Frames", str(extraction.get("extracted_count", 0)), "Disease-Classified Frames", str(analysis.get("analysed_frames", 0))),
        ("Model Architecture", f"{analysis.get('architecture', 'EfficientNet-B0')} (SimCLR Pretrained)", "RHD Classification", open_ckpt_status),
    ]
    meta_rows = [
        [
            Paragraph(k1, cell_label_style),
            Paragraph(v1, cell_value_style),
            Paragraph(k2, cell_label_style),
            Paragraph(v2, cell_value_style),
        ]
        for k1, v1, k2, v2 in meta_pairs
    ]
    meta_table = Table(
        meta_rows,
        colWidths=[usable_width * 0.19, usable_width * 0.31, usable_width * 0.19, usable_width * 0.31],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    story.extend([meta_table, Spacer(1, 6)])

    # Input Image Quality Assessment Section
    if (
        session_data.get("source_type") == "upload"
        and session_data.get("input_type") == "image"
    ):
        quality = session_data.get("image_quality") or {}

        story.append(
            Paragraph("Input Image Quality Assessment", section_style)
        )

        quality_status = {
            "basic_checks_passed": "Basic Technical Checks Passed",
            "review_required": "Review Required",
        }.get(quality.get("status"), "Assessment Not Available")

        quality_pairs = [
            (
                "Resolution",
                f"{quality.get('width', session_data.get('width', 'N/A'))} x "
                f"{quality.get('height', session_data.get('height', 'N/A'))} px",
                "Sharpness",
                str(quality.get("blur_score", "N/A")),
            ),
            (
                "Brightness",
                str(quality.get("brightness", "N/A")),
                "Contrast",
                str(quality.get("contrast", "N/A")),
            ),
            (
                "Quality Status",
                quality_status,
                "Echo Verification",
                "Not Automatically Verified",
            ),
        ]

        quality_rows = [
            [
                Paragraph(k1, cell_label_style),
                Paragraph(escape(v1), cell_value_style),
                Paragraph(k2, cell_label_style),
                Paragraph(escape(v2), cell_value_style),
            ]
            for k1, v1, k2, v2 in quality_pairs
        ]

        quality_table = Table(
            quality_rows,
            colWidths=[
                usable_width * 0.19,
                usable_width * 0.31,
                usable_width * 0.19,
                usable_width * 0.31,
            ],
        )

        quality_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
            ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))

        story.append(quality_table)
        story.append(Spacer(1, 4))

        for warning in quality.get("warnings") or []:
            story.append(
                Paragraph(
                    "<b>Quality Warning:</b> " + escape(str(warning)),
                    body_style,
                )
            )

        story.append(
            Paragraph(
                "<b>Quality Limitation:</b> These provisional technical "
                "checks do not establish echocardiogram authenticity "
                "or clinical suitability. Monitor photographs and "
                "unrelated objects may pass these checks. Manual "
                "confirmation is not recorded in this report.",
                body_style,
            )
        )

    # Preprocessing Section
    story.append(Paragraph("Preprocessing Pipeline", section_style))
    story.append(Paragraph(pre_techniques, body_style))
    story.append(Spacer(1, 4))

    frame_images_table = Table(
        [
            [
                Paragraph("<b>Original Echocardiogram Frame</b>", cell_label_style),
                Paragraph("<b>Preprocessed Frame (224x224)</b>", cell_label_style),
            ],
            [
                _safe_image(orig_frame_path, max_width=img_max_w, max_height=img_max_h),
                _safe_image(pre_frame_path, max_width=img_max_w, max_height=img_max_h),
            ],
        ],
        colWidths=[half_col_w, half_col_w],
    )
    frame_images_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend([frame_images_table, Spacer(1, 5)])

    # Screening & Model Output Section
    story.append(Paragraph("Screening Assessment & Model Status", section_style))
    if model_available:
        conf_pct = f"{float(analysis.get('confidence_score', 0.0)) * 100:.2f}%"
        pred_text = (
            f"<b>Screening Prediction:</b> {analysis.get('screening_label')} "
            f"(Class: {analysis.get('predicted_class')})<br/>"
            f"<b>Model Confidence Score:</b> {conf_pct} "
            f"<i>(Confidence reflects model softmax probability, not clinical accuracy.)</i>"
        )
        story.append(Paragraph(pred_text, body_style))

        frame_preds = analysis.get("frame_predictions") or []
        if frame_preds:
            rhd_cnt = sum(1 for f in frame_preds if f["predicted_class_index"] == 1)
            non_rhd_cnt = len(frame_preds) - rhd_cnt
            story.append(
                Paragraph(
                    f"<b>Frame-Level Prediction Summary:</b> {len(frame_preds)} frames analysed "
                    f"({rhd_cnt} Possible RHD, {non_rhd_cnt} No RHD Indication).",
                    body_style,
                )
            )
        vid_sum = analysis.get("experimental_video_summary")
        if vid_sum:
            story.append(
                Paragraph(
                    f"<b>Experimental Video-Level Summary:</b> Mean RHD probability = "
                    f"{vid_sum.get('mean_rhd_probability', 0.0):.4f} "
                    f"(Threshold: {vid_sum.get('threshold', 0.5)}; Status: {vid_sum.get('aggregation_status')}).",
                    body_style,
                )
            )
    else:
        active_ops = "technical frame extraction, preprocessing, and user-selected ROI visualization"
        if has_ssl:
            active_ops += ", plus unsupervised SimCLR 1280-D retrieval and similarity-targeted Grad-CAM"
        story.append(
            Paragraph(
                "<b>Model Status:</b> The pretrained SimCLR EfficientNet-B0 encoder is active for 1280-D similarity retrieval "
                "and similarity Grad-CAM, while open-upload RHD classification is disabled (standalone open-upload RHD checkpoint "
                "not loaded). The 11-subject 3-fold CV cohort classifiers (Source screening labels verified: 11/11 matched; "
                "WHF23-scr screening classifications are distinct from diagnostic classifications) remain restricted to cohort data. "
                f"For this input, {active_ops} were performed.",
                body_style,
            )
        )

    # Explainable AI & Valve-Focused ROI Section
    if model_available and gradcam_heatmap_path:
        story.append(Paragraph("Explainable AI (Grad-CAM) & Valve-Focused ROI", section_style))
        xai_table = Table(
            [
                [
                    Paragraph("<b>Unrestricted Grad-CAM Overlay</b>", cell_label_style),
                    Paragraph("<b>Valve-Focused ROI Visualization</b>", cell_label_style),
                ],
                [
                    _safe_image(gradcam_overlay_path or gradcam_heatmap_path, max_width=img_max_w, max_height=img_max_h),
                    _safe_image(roi_overlay_path, max_width=img_max_w, max_height=img_max_h),
                ],
            ],
            colWidths=[half_col_w, half_col_w],
        )
        xai_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.extend([xai_table, Spacer(1, 5)])
        story.append(
            Paragraph(
                "<b>Explainable AI Interpretation:</b> Grad-CAM highlights spatial regions in the final convolutional "
                "layer of EfficientNet-B0 that contributed most strongly to the selected output class "
                "(Red = higher relative contribution, Yellow = moderate, Blue = lower). "
                "The valve-focused ROI applies a user-adjustable Gaussian soft mask around the selected mitral valve "
                "plane for visual inspection only and does not modify model probabilities or constitute confirmed localization.",
                body_style,
            )
        )
    elif not has_ssl:
        story.append(Paragraph("Explainable AI (Grad-CAM) & Valve-Focused ROI", section_style))
        if roi_overlay_path:
            story.append(_safe_image(roi_overlay_path, max_width=img_max_w, max_height=1.45 * inch))
            story.append(Spacer(1, 4))
        story.append(
            Paragraph(
                "Disease-specific Grad-CAM heatmaps are omitted for arbitrary uploads because no standalone open-upload RHD checkpoint "
                "is loaded. Manual ROI boundary visualization remains available for anatomical inspection.",
                body_style,
            )
        )

    # Self-Supervised Feature Retrieval, Similarity Grad-CAM & Manual ROI Section
    if has_ssl:
        matches = ssl_retrieval.get("matches") or []
        if matches:
            ret_rows = [
                [
                    Paragraph("Rank", table_header_style),
                    Paragraph("Reference Frame", table_header_style),
                    Paragraph("Video ID", table_header_style),
                    Paragraph("Cosine Sim", table_header_style),
                ]
            ]
            for m in matches[:5]:
                ret_rows.append(
                    [
                        Paragraph(f"#{m.get('rank')}", cell_value_style),
                        Paragraph(str(m.get("reference_filename", "")), cell_value_style),
                        Paragraph(str(m.get("video_id", "")), cell_value_style),
                        Paragraph(f"{float(m.get('cosine_similarity', 0.0)):.4f}", cell_value_style),
                    ]
                )
            ret_table = Table(
                ret_rows,
                colWidths=[usable_width * 0.10, usable_width * 0.44, usable_width * 0.28, usable_width * 0.18],
            )
            ret_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 4),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            story.append(
                KeepTogether(
                    [
                        Paragraph("Self-Supervised Feature Retrieval (SimCLR EfficientNet-B0)", section_style),
                        Paragraph(
                            "Unsupervised 1280-D cosine-similarity retrieval against the local EchoNet-Dynamic reference "
                            "database (distinct videos only; same-video matches excluded when known). "
                            "<i>Measures visual similarity, not RHD disease diagnosis.</i>",
                            body_style,
                        ),
                        Spacer(1, 3),
                        ret_table,
                    ]
                )
            )

        # Transition cleanly to Page 2 so Page 2 holds Similarity Grad-CAM, Manual ROI, Limitations & Disclaimer
        story.append(PageBreak())

        if ssl_gradcam.get("available"):
            ssl_vis_table = Table(
                [
                    [
                        Paragraph("<b>Retrieved Reference Frame</b>", cell_label_style),
                        Paragraph("<b>Similarity Grad-CAM Overlay</b>", cell_label_style),
                    ],
                    [
                        _safe_image(ssl_gradcam.get("reference_image_path"), max_width=img_max_w, max_height=1.90 * inch),
                        _safe_image(ssl_gradcam.get("overlay_path") or ssl_gradcam.get("heatmap_path"), max_width=img_max_w, max_height=1.90 * inch),
                    ],
                    [
                        Paragraph("<b>Manual ROI Boundary</b>", cell_label_style),
                        Paragraph("<b>ROI-Guided Similarity Grad-CAM</b>", cell_label_style),
                    ],
                    [
                        _safe_image(ssl_roi.get("boundary_image_path") or roi.get("boundary_image_path"), max_width=img_max_w, max_height=1.90 * inch),
                        _safe_image(ssl_roi.get("roi_overlay_path") or roi_overlay_path, max_width=img_max_w, max_height=1.90 * inch),
                    ],
                ],
                colWidths=[half_col_w, half_col_w],
            )
            ssl_vis_table.setStyle(
                TableStyle(
                    [
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            ssl_block: list[Any] = [
                Paragraph("Similarity Grad-CAM & User-Selected ROI", section_style),
                Paragraph(
                    f"<b>Selected Reference:</b> {ssl_gradcam.get('reference_filename')} "
                    f"(Video: {ssl_gradcam.get('reference_video_id')}) | "
                    f"<b>Cosine Similarity:</b> {float(ssl_gradcam.get('cosine_similarity', 0.0)):.4f} | "
                    f"<b>Nonconstant Heatmap:</b> {'Yes' if ssl_gradcam.get('valid_heatmap') else 'No (Zero/Constant)'}",
                    body_style,
                ),
                Spacer(1, 4),
                ssl_vis_table,
            ]
            roi_cfg = ssl_roi.get("roi_config") or roi.get("roi_config") or {}
            if roi_cfg:
                ssl_block.extend(
                    [
                        Spacer(1, 4),
                        Paragraph(
                            f"<b>Manual ROI Parameters:</b> Center=({roi_cfg.get('center_x', 0.5):.2f}, "
                            f"{roi_cfg.get('center_y', 0.65):.2f}), Width={roi_cfg.get('width', 0.36):.2f}, "
                            f"Height={roi_cfg.get('height', 0.28):.2f}, Mask Strength={roi_cfg.get('mask_strength', 0.85):.2f}. "
                            "ROI masking attenuates outside-region visualization only and does not alter cosine similarity scores.",
                            body_style,
                        ),
                    ]
                )
            story.extend(ssl_block)

    # Limitations & Clinical Recommendation kept cleanly together so no solitary trailing page is emitted
    limitations = [
        "EchoNet-Dynamic does not include confirmed RHD diagnosis labels and cannot be used alone to train or validate an RHD classifier.",
        "Self-supervised SimCLR features and cosine-similarity retrieval capture unsupervised visual similarity, not RHD disease diagnosis.",
        "The 11-subject RHD research cohort (440 preprocessed images; Source screening labels verified: 11/11 matched) uses patient-level 3-fold CV held-out logistic regression and is not enabled for arbitrary uploads; WHF23-scr screening classifications are distinct from diagnostic classifications.",
        "Uniform temporal sampling (up to 20 frames) does not guarantee coverage of all clinically relevant cardiac phases; video-level probability aggregation is experimental.",
        "Grad-CAM and manual ROI visualizations indicate relative gradient sensitivity and user-selected focus; they are not confirmed valve pathology localization.",
    ]
    closing_flowables: list[Any] = [
        Paragraph("Model & Dataset Limitations", section_style),
        *[Paragraph(f"• {item}", body_style) for item in limitations],
        Paragraph("Clinical Follow-Up Recommendation", section_style),
        Paragraph(
            "Any screening output or echocardiographic irregularity should be reviewed by a qualified cardiologist "
            "using full standard-of-care Doppler echocardiography and clinical examination.",
            body_style,
        ),
        Spacer(1, 6),
        Paragraph(f"<b>RESEARCH DISCLAIMER:</b> {RESEARCH_DISCLAIMER}", disclaimer_style),
    ]
    story.append(KeepTogether(closing_flowables))

    doc.build(story, onFirstPage=_draw_research_footer, onLaterPages=_draw_research_footer)
    return {
        "report_id": report_id,
        "report_type": report_type,
        "generated_at": timestamp_str,
        "file_path": str(output_path),
        "file_name": output_path.name,
    }


def generate_rhd_research_pdf_report(
    subject_detail: dict[str, Any],
    research_results: dict[str, Any],
) -> dict[str, Any]:
    """Generate a cleanly wrapped, paginated ReportLab PDF research screening report."""
    report_id = f"RHD-RES-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    timestamp_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    output_path = REPORTS_DIR / f"{report_id}.pdf"

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ResearchReportTitle",
        parent=styles["Heading1"],
        fontSize=14.5,
        leading=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=3,
    )
    subtitle_style = ParagraphStyle(
        "ResearchSubtitle",
        parent=styles["Normal"],
        fontSize=9.0,
        leading=12,
        textColor=colors.HexColor("#0D9488"),
        spaceAfter=4,
    )
    section_style = ParagraphStyle(
        "ResearchSectionHeader",
        parent=styles["Heading2"],
        fontSize=10.5,
        leading=13.5,
        textColor=colors.HexColor("#0D9488"),
        spaceBefore=7,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "ResearchBodyText",
        parent=styles["Normal"],
        fontSize=9.0,
        leading=12,
        textColor=colors.HexColor("#1E293B"),
    )
    cell_label_style = ParagraphStyle(
        "ResearchCellLabel",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.0,
        leading=10.5,
        textColor=colors.HexColor("#0F172A"),
        wordWrap="LTR",
    )
    cell_value_style = ParagraphStyle(
        "ResearchCellValue",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.0,
        leading=10.5,
        textColor=colors.HexColor("#1E293B"),
        wordWrap="LTR",
    )
    table_header_style = ParagraphStyle(
        "ResearchTableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.0,
        leading=10.5,
        textColor=colors.white,
        wordWrap="LTR",
    )
    callout_style = ParagraphStyle(
        "ResearchCallout",
        parent=styles["Normal"],
        fontSize=8.0,
        leading=11.0,
        textColor=colors.HexColor("#0F172A"),
        backColor=colors.HexColor("#F0F7FF"),
        borderColor=colors.HexColor("#0D9488"),
        borderWidth=0.6,
        borderPadding=6,
    )
    disclaimer_style = ParagraphStyle(
        "ResearchDisclaimerStyle",
        parent=styles["Normal"],
        fontSize=8.2,
        leading=11.2,
        textColor=colors.HexColor("#7F1D1D"),
        backColor=colors.HexColor("#FEF2F2"),
        borderColor=colors.HexColor("#FECACA"),
        borderWidth=0.6,
        borderPadding=6,
    )

    hl = research_results.get("summary_highlights") or {}
    gray = subject_detail.get("grayscale") or {}
    doppler = subject_detail.get("color_doppler") or {}
    occ_all = research_results.get("occlusion_metrics") or []

    left_margin = 0.55 * inch
    right_margin = 0.55 * inch
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=left_margin,
        rightMargin=right_margin,
        topMargin=0.52 * inch,
        bottomMargin=0.55 * inch,
    )
    usable_width = A4[0] - left_margin - right_margin  # ~7.17 inches

    def _kv_table(pairs: list[tuple[str, str, str, str]]) -> Table:
        wrapped_rows = [
            [
                Paragraph(k1, cell_label_style),
                Paragraph(v1, cell_value_style),
                Paragraph(k2, cell_label_style),
                Paragraph(v2, cell_value_style),
            ]
            for k1, v1, k2, v2 in pairs
        ]
        col_w = [usable_width * 0.19, usable_width * 0.31, usable_width * 0.19, usable_width * 0.31]
        tbl = Table(wrapped_rows, colWidths=col_w, repeatRows=0)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                    ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        return tbl

    score_val = float(subject_detail.get("experimental_screening_score", 0.0))
    meta_pairs = [
        ("Report ID", report_id, "Generated At", timestamp_str),
        ("Research Subject ID", str(subject_detail.get("subject_id")), "CV Fold", f"Fold {subject_detail.get('fold')} (Held-Out)"),
        (
            "Assigned Screening Label",
            f"{subject_detail.get('assigned_screening_status')} ({subject_detail.get('label_source')} — screening classification only)",
            "Label Verification",
            str(subject_detail.get("clinical_verification_status")),
        ),
        (
            "Experimental Prediction",
            str(subject_detail.get("experimental_prediction_label")),
            "Experimental Score",
            f"{score_val:.4f} (Uncalibrated out-of-fold score)",
        ),
        ("Encoder", str(subject_detail.get("encoder")), "Classifier", str(subject_detail.get("classifier"))),
    ]

    story: list[Any] = [
        Paragraph(PROJECT_TITLE, title_style),
        Paragraph("<b>Experimental RHD Research Screening Report (Academic Research Prototype)</b>", subtitle_style),
        _kv_table(meta_pairs),
        Spacer(1, 6),
        Paragraph(
            "<b>Label & Score Calibration Note:</b> Source screening labels verified: 11/11 matched across Final and WHF23-scr "
            "worksheets in <font name='Helvetica-Bold'>clinical_data_and_classifications.xlsx</font> (8 Positive, 3 Negative, 0 mismatches). "
            "Screening classifications (WHF23-scr) are distinct from clinical diagnostic classifications, and source label agreement does <b>not</b> "
            "establish clinical diagnostic accuracy or clinical validation. Experimental scores are uncalibrated linear outputs; rounding to "
            "1.0000 (or 0.0000) reflects decision-margin saturation rather than clinical certainty.",
            callout_style,
        ),
        Spacer(1, 4),
        Paragraph("Model Explanations: Grad-CAM & Fixed Spatial Prior ROI", section_style),
        Paragraph(
            f"<b>Grayscale Grad-CAM:</b> {gray.get('heatmap_note')}<br/>"
            f"<b>Color Doppler Grad-CAM:</b> {doppler.get('heatmap_note')}<br/>"
            f"<b>ROI Note:</b> {subject_detail.get('roi_explanation')}",
            body_style,
        ),
        Spacer(1, 5),
    ]

    img_col_w = usable_width / 3.0
    img_max_w = img_col_w - 0.18 * inch
    img_max_h = 1.85 * inch
    vis_table = Table(
        [
            [
                Paragraph("<b>Grayscale Original</b>", cell_label_style),
                Paragraph("<b>Grayscale Grad-CAM Overlay</b>", cell_label_style),
                Paragraph("<b>Grayscale ROI-Guided Overlay</b>", cell_label_style),
            ],
            [
                _safe_image(gray.get("original_path"), max_width=img_max_w, max_height=img_max_h),
                _safe_image(gray.get("overlay_path"), max_width=img_max_w, max_height=img_max_h),
                _safe_image(gray.get("roi_overlay_path"), max_width=img_max_w, max_height=img_max_h),
            ],
            [
                Paragraph("<b>Color Doppler Original</b>", cell_label_style),
                Paragraph("<b>Doppler Grad-CAM Overlay</b>", cell_label_style),
                Paragraph("<b>Doppler ROI-Guided Overlay</b>", cell_label_style),
            ],
            [
                _safe_image(doppler.get("original_path"), max_width=img_max_w, max_height=img_max_h),
                _safe_image(doppler.get("overlay_path"), max_width=img_max_w, max_height=img_max_h),
                _safe_image(doppler.get("roi_overlay_path"), max_width=img_max_w, max_height=img_max_h),
            ],
        ],
        colWidths=[img_col_w, img_col_w, img_col_w],
    )
    vis_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F8FAFC")),
                ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#F8FAFC")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(vis_table)

    # Clean transition to Page 2 so Page 1 holds visual explanation cleanly and Page 2 holds quantitative metrics & boundaries
    story.append(PageBreak())

    # Occlusion Faithfulness Section (from rhd_dataset/results/occlusion_metrics.csv)
    occ_header = [
        Paragraph("Scope / Modality", table_header_style),
        Paragraph("High Activation Drop", table_header_style),
        Paragraph("Low Activation Drop", table_header_style),
        Paragraph("Random Region Drop", table_header_style),
    ]
    occ_rows: list[list[Paragraph]] = [occ_header]

    for mod_label, mod_data in [("Subject Grayscale", gray), ("Subject Color Doppler", doppler)]:
        om = mod_data.get("occlusion_metrics")
        if om:
            occ_rows.append(
                [
                    Paragraph(mod_label, cell_label_style),
                    Paragraph(f"{float(om.get('High Activation Drop', 0.0)):.6f}", cell_value_style),
                    Paragraph(f"{float(om.get('Low Activation Drop', 0.0)):.6f}", cell_value_style),
                    Paragraph(f"{float(om.get('Random Region Drop', 0.0)):.6f}", cell_value_style),
                ]
            )
        else:
            occ_rows.append(
                [
                    Paragraph(mod_label, cell_label_style),
                    Paragraph("Excluded (constant map)", cell_value_style),
                    Paragraph("Excluded (constant map)", cell_value_style),
                    Paragraph("Excluded (constant map)", cell_value_style),
                ]
            )

    if occ_all:
        def _mean_col(rows_subset: list[dict[str, Any]], col: str) -> float:
            vals = [float(r.get(col, 0.0)) for r in rows_subset]
            return sum(vals) / len(vals) if vals else 0.0

        gray_occ = [r for r in occ_all if str(r.get("Modality")) == "grayscale"]
        dop_occ = [r for r in occ_all if str(r.get("Modality")) == "color_doppler"]
        for lbl, subset in [
            (f"Cohort Mean (All {len(occ_all)} Maps)", occ_all),
            (f"Cohort Grayscale Mean ({len(gray_occ)} Maps)", gray_occ),
            (f"Cohort Doppler Mean ({len(dop_occ)} Maps)", dop_occ),
        ]:
            if subset:
                occ_rows.append(
                    [
                        Paragraph(lbl, cell_label_style),
                        Paragraph(f"{_mean_col(subset, 'High Activation Drop'):.6f}", cell_value_style),
                        Paragraph(f"{_mean_col(subset, 'Low Activation Drop'):.6f}", cell_value_style),
                        Paragraph(f"{_mean_col(subset, 'Random Region Drop'):.6f}", cell_value_style),
                    ]
                )

    occ_col_w = [usable_width * 0.34, usable_width * 0.22, usable_width * 0.22, usable_width * 0.22]
    occ_table = Table(occ_rows, colWidths=occ_col_w, repeatRows=1)
    occ_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("BACKGROUND", (0, 3), (-1, -1), colors.HexColor("#F8FAFC")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )

    story.append(
        KeepTogether(
            [
                Paragraph("Occlusion Faithfulness Evaluation (occlusion_metrics.csv)", section_style),
                Paragraph(
                    "Measures predicted-class probability drop when occluding 64×64 high-activation, low-activation, "
                    "and 10 random patches across the 19 nonconstant Grad-CAM maps (constant maps excluded). "
                    "Small or near-zero drops on saturated-margin subjects indicate limited individual-patch sensitivity. These findings do not independently establish accurate anatomical localization.",
                    body_style,
                ),
                Spacer(1, 4),
                occ_table,
                Spacer(1, 8),
            ]
        )
    )

    findings_pairs = [
        ("Accuracy", f"{hl.get('accuracy_pct', 81.82)}%", "Precision", f"{hl.get('precision_pct', 100.0)}%"),
        ("Sensitivity", f"{hl.get('sensitivity_pct', 75.0)}%", "Specificity", f"{hl.get('specificity_pct', 100.0)}%"),
        ("F1-score", f"{hl.get('f1_score_pct', 85.71)}%", "Balanced Accuracy", f"{hl.get('balanced_accuracy_pct', 87.5)}%"),
        ("Combined ROC-AUC", f"{hl.get('roc_auc', 0.8333)}", "Doppler-only ROC-AUC", f"{hl.get('doppler_only_roc_auc', 0.9167)}"),
        (
            "Nonconstant Grad-CAM Maps",
            f"{hl.get('nonconstant_gradcam_maps', 19)} / {hl.get('total_gradcam_maps', 22)}",
            "ROI Concentration",
            f"{hl.get('roi_concentration_before_pct', 8.88)}% -> {hl.get('roi_concentration_after_pct', 21.87)}%",
        ),
    ]
    story.append(
        KeepTogether(
            [
                Paragraph("Cohort Experimental Findings (11 Subjects, 3-Fold Patient-Level CV)", section_style),
                _kv_table(findings_pairs),
                Spacer(1, 8),
            ]
        )
    )

    lim_items = [Paragraph(f"• {item}", body_style) for item in (research_results.get("limitations") or [])]
    story.append(
        KeepTogether(
            [
                Paragraph("Research Limitations & Safety Boundaries", section_style),
                *lim_items,
                Spacer(1, 8),
                Paragraph(f"<b>ACADEMIC RESEARCH DISCLAIMER:</b> {RESEARCH_DISCLAIMER}", disclaimer_style),
            ]
        )
    )

    doc.build(story, onFirstPage=_draw_research_footer, onLaterPages=_draw_research_footer)
    return {
        "report_id": report_id,
        "report_type": "Experimental RHD Research Screening Report",
        "subject_id": subject_detail.get("subject_id"),
        "generated_at": timestamp_str,
        "file_path": str(output_path),
        "file_name": output_path.name,
    }

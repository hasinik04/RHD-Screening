import React, { useState } from "react";
import { Download, FileText, Loader2, Printer, RotateCcw, ShieldAlert } from "lucide-react";
import { api } from "../api/client";

export default function ScreeningReportPage({
  session,
  extraction,
  preprocessing,
  analysis,
  gradcam,
  roi,
  sslRetrieval,
  sslGradcam,
  sslRoi,
  selectedRhdSubject,
  rhdSubjectReport,
  onRhdSubjectReportGenerated,
  report,
  selectedFrameIdx,
  onReportGenerated,
  onResetAll,
  onNavigate,
}) {
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [reportScope, setReportScope] = useState(selectedRhdSubject && !session ? "rhd_subject" : "session");

  if (!session && !selectedRhdSubject) {
    return (
      <div className="card">
        <h2 className="card-title">
          <FileText size={20} color="#0D9488" /> Screening Report
        </h2>
        <p style={{ color: "var(--text-muted)" }}>
          No active echocardiogram session or RHD research subject. Start an analysis or select one of the 11
          research subjects to generate a downloadable PDF report.
        </p>
        <button className="btn btn-primary" onClick={() => onNavigate("analysis")}>
          Start Analysis
        </button>
      </div>
    );
  }

  const activeScope = reportScope === "rhd_subject" && selectedRhdSubject ? "rhd_subject" : session ? "session" : "rhd_subject";

  const handleGeneratePdf = async () => {
    setBusy(true);
    setErrorMsg("");
    try {
      if (activeScope === "rhd_subject" && selectedRhdSubject) {
        const res = await api.generateRhdSubjectReport(selectedRhdSubject.subject_id);
        onRhdSubjectReportGenerated(res);
      } else {
        const res = await api.generateReport(session.analysis_id, selectedFrameIdx);
        onReportGenerated(res);
      }
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const activeReport = activeScope === "rhd_subject" ? rhdSubjectReport : report;

  const frames = extraction?.frames || [];
  const preFrames = preprocessing?.frames || [];
  const activeFrame = frames[selectedFrameIdx] || frames[0];
  const activePre = preFrames[selectedFrameIdx] || preFrames[0];

  return (
    <div>
      <div className="card no-print">
        <div className="card-header">
          <h2 className="card-title">
            <FileText size={20} color="#0D9488" /> Screening & Technical Report Generator
          </h2>
          <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap", alignItems: "center" }}>
            {session && selectedRhdSubject && (
              <div className="tabs">
                <button
                  className={`tab-btn ${activeScope === "session" ? "active" : ""}`}
                  onClick={() => setReportScope("session")}
                >
                  Uploaded / SimCLR Session
                </button>
                <button
                  className={`tab-btn ${activeScope === "rhd_subject" ? "active" : ""}`}
                  onClick={() => setReportScope("rhd_subject")}
                >
                  RHD Subject ({selectedRhdSubject.subject_id})
                </button>
              </div>
            )}
            <button className="btn btn-primary" disabled={busy} onClick={handleGeneratePdf}>
              {busy ? <Loader2 size={16} className="spin" /> : <FileText size={16} />}
              {activeReport ? "Regenerate PDF Report" : "Generate PDF Report"}
            </button>
            {activeReport?.download_url && (
              <a className="btn btn-dark" href={activeReport.download_url} download={activeReport.file_name} style={{ textDecoration: "none" }}>
                <Download size={16} /> Download Report as PDF
              </a>
            )}
            <button className="btn btn-outline" onClick={() => window.print()}>
              <Printer size={16} /> Print Report
            </button>
            <button className="btn btn-danger-outline" onClick={onResetAll}>
              <RotateCcw size={16} /> Start New Analysis
            </button>
          </div>
        </div>
        {errorMsg && <div className="banner banner-danger">{errorMsg}</div>}
      </div>

      {activeScope === "rhd_subject" && selectedRhdSubject ? (
        <div className="card">
          <div style={{ borderBottom: "2px solid var(--border)", paddingBottom: "0.85rem", marginBottom: "1rem" }}>
            <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--secondary)", textTransform: "uppercase" }}>
              Experimental RHD Research Screening Report (11-Subject Cohort, 3-Fold CV)
            </div>
            <h2 style={{ margin: "0.25rem 0", color: "var(--primary)", fontSize: "1.25rem" }}>
              Grad-CAM Based Explainable Deep Learning for Valve-Focused Rheumatic Heart Disease Screening
            </h2>
            <div style={{ fontSize: "0.83rem", color: "var(--text-muted)" }}>
              Report ID: <span className="mono">{rhdSubjectReport?.report_id || "Pending PDF generation"}</span> | Generated:{" "}
              {rhdSubjectReport?.generated_at || "Not yet exported"}
            </div>
          </div>

          <div className="grid-4" style={{ marginBottom: "1rem" }}>
            <div className="metric-box">
              <div className="metric-label">Research Subject ID</div>
              <div className="metric-value mono">{selectedRhdSubject.subject_id}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">CV Fold &amp; Screening Label</div>
              <div style={{ fontWeight: 700 }}>
                Fold {selectedRhdSubject.fold} • {selectedRhdSubject.assigned_screening_status} (
                {selectedRhdSubject.label_source} — screening only)
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Held-Out Fold Prediction</div>
              <div style={{ fontWeight: 700 }}>{selectedRhdSubject.experimental_prediction_label}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Experimental Score</div>
              <div className="metric-value mono">
                {Number(selectedRhdSubject.experimental_screening_score).toFixed(4)}
              </div>
            </div>
          </div>

          <div className="banner banner-warning">
            <ShieldAlert size={19} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              <strong>{selectedRhdSubject.clinical_verification_status}</strong>{" "}
              WHF23-scr screening classifications are distinct from diagnostic classifications, and source label
              agreement does not establish clinical diagnostic accuracy. {selectedRhdSubject.score_disclaimer}{" "}
              {selectedRhdSubject.roi_explanation}
            </div>
          </div>

          <div className="grid-4" style={{ marginBottom: "1rem" }}>
            <div className="metric-box" style={{ background: "#ffffff" }}>
              <div className="metric-label" style={{ marginBottom: 6 }}>Grayscale Grad-CAM</div>
              <img src={selectedRhdSubject.grayscale?.overlay_url} alt="Grayscale Grad-CAM" className="img-frame" />
            </div>
            <div className="metric-box" style={{ background: "#ffffff" }}>
              <div className="metric-label" style={{ marginBottom: 6 }}>Grayscale ROI-Guided</div>
              <img src={selectedRhdSubject.grayscale?.roi_overlay_url} alt="Grayscale ROI" className="img-frame" />
            </div>
            <div className="metric-box" style={{ background: "#ffffff" }}>
              <div className="metric-label" style={{ marginBottom: 6 }}>Doppler Grad-CAM</div>
              <img src={selectedRhdSubject.color_doppler?.overlay_url} alt="Doppler Grad-CAM" className="img-frame" />
            </div>
            <div className="metric-box" style={{ background: "#ffffff" }}>
              <div className="metric-label" style={{ marginBottom: 6 }}>Doppler ROI-Guided</div>
              <img src={selectedRhdSubject.color_doppler?.roi_overlay_url} alt="Doppler ROI" className="img-frame" />
            </div>
          </div>

          <div className="banner banner-danger" style={{ marginBottom: 0 }}>
            <ShieldAlert size={19} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              <strong>Disclaimer:</strong>{" "}
              {rhdSubjectReport?.disclaimer ||
                "This report is generated by an experimental AI research prototype for academic purposes. It is not a confirmed medical diagnosis and must not replace professional clinical evaluation."}
            </div>
          </div>
        </div>
      ) : (
        <div className="card">
        <div style={{ borderBottom: "2px solid var(--border)", paddingBottom: "0.85rem", marginBottom: "1rem" }}>
          <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "var(--secondary)", textTransform: "uppercase" }}>
            {analysis?.model_available ? "Explainable AI Screening Report" : "Technical Processing Report"}
          </div>
          <h2 style={{ margin: "0.25rem 0", color: "var(--primary)", fontSize: "1.25rem" }}>
            Grad-CAM Based Explainable Deep Learning for Valve-Focused Rheumatic Heart Disease Screening
          </h2>
          <div style={{ fontSize: "0.83rem", color: "var(--text-muted)" }}>
            Report ID: <span className="mono">{report?.report_id || "Pending PDF generation"}</span> | Generated:{" "}
            {report?.generated_at || "Not yet exported"}
          </div>
        </div>

        <div className="grid-4" style={{ marginBottom: "1rem" }}>
          <div className="metric-box">
            <div className="metric-label">Uploaded File</div>
            <div style={{ fontWeight: 700, wordBreak: "break-all" }} className="mono">
              {session.file_name}
            </div>
          </div>
          <div className="metric-box">
            <div className="metric-label">Input Type / Duration</div>
            <div style={{ fontWeight: 700 }}>
              {session.input_type?.toUpperCase()} /{" "}
              {session.input_type === "video" ? `${session.duration_sec} s` : "N/A"}
            </div>
          </div>
          <div className="metric-box">
            <div className="metric-label">Extracted / Analysed Frames</div>
            <div style={{ fontWeight: 700 }}>
              {extraction?.extracted_count ?? 0} / {analysis?.analysed_frames ?? 0}
            </div>
          </div>
          <div className="metric-box">
            <div className="metric-label">Model Architecture / Version</div>
            <div style={{ fontWeight: 700 }}>
              {analysis?.architecture || "EfficientNet-B0"} ({analysis?.model_version || "Not Loaded"})
            </div>
          </div>
        </div>

        <div className="metric-box" style={{ marginBottom: "1rem" }}>
          <div className="metric-label">Screening Prediction & Confidence</div>
          {analysis?.model_available ? (
            <div style={{ marginTop: "0.35rem" }}>
              <strong>{analysis.screening_label}</strong> (Class: {analysis.predicted_class}) — Confidence:{" "}
              <strong>{(analysis.confidence_score * 100).toFixed(2)}%</strong>
              {analysis.experimental_video_summary && (
                <div style={{ fontSize: "0.84rem", color: "var(--text-muted)", marginTop: "0.25rem" }}>
                  Experimental Video Summary: Mean RHD probability ={" "}
                  {(analysis.experimental_video_summary.mean_rhd_probability * 100).toFixed(2)}% (
                  {analysis.experimental_video_summary.aggregation_status})
                </div>
              )}
            </div>
          ) : (
            <div style={{ marginTop: "0.35rem", color: "var(--warning)" }}>
              <strong>SimCLR Encoder Active • Open-Upload RHD Classification Disabled.</strong>{" "}
              Technical processing report mode: standalone open-upload disease classification is disabled, while frame
              extraction, preprocessing comparison, SimCLR 1280-D retrieval &amp; similarity Grad-CAM, and manual ROI
              visualization remain active.
            </div>
          )}
        </div>

        <div className="grid-4" style={{ marginBottom: "1rem" }}>
          <div className="metric-box" style={{ background: "#ffffff" }}>
            <div className="metric-label" style={{ marginBottom: 6 }}>Original Frame</div>
            {activeFrame && <img src={activeFrame.url} alt="Original" className="img-frame" />}
          </div>
          <div className="metric-box" style={{ background: "#ffffff" }}>
            <div className="metric-label" style={{ marginBottom: 6 }}>Preprocessed (224×224)</div>
            {activePre && <img src={activePre.final_url} alt="Preprocessed" className="img-frame" />}
          </div>
          <div className="metric-box" style={{ background: "#ffffff" }}>
            <div className="metric-label" style={{ marginBottom: 6 }}>
              {gradcam?.model_available ? "RHD Grad-CAM Overlay" : "Similarity Grad-CAM Overlay"}
            </div>
            {gradcam?.model_available && gradcam.overlay_url ? (
              <img src={gradcam.overlay_url} alt="RHD Grad-CAM Overlay" className="img-frame" />
            ) : sslGradcam?.available && sslGradcam.overlay_url ? (
              <img src={sslGradcam.overlay_url} alt="Similarity Grad-CAM Overlay" className="img-frame" />
            ) : (
              <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", padding: "1rem 0" }}>
                Pending generation
              </div>
            )}
          </div>
          <div className="metric-box" style={{ background: "#ffffff" }}>
            <div className="metric-label" style={{ marginBottom: 6 }}>Manual Valve-Region ROI</div>
            {sslRoi?.roi_overlay_url || roi?.roi_overlay_url || sslRoi?.boundary_url || roi?.boundary_url ? (
              <img
                src={sslRoi?.roi_overlay_url || roi?.roi_overlay_url || sslRoi?.boundary_url || roi?.boundary_url}
                alt="Valve ROI"
                className="img-frame"
              />
            ) : (
              <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", padding: "1rem 0" }}>Not configured</div>
            )}
          </div>
        </div>

        {sslRetrieval?.available && (
          <div className="metric-box" style={{ marginBottom: "1rem", background: "#ffffff" }}>
            <div className="metric-label" style={{ marginBottom: "0.5rem" }}>
              Self-Supervised SimCLR Retrieval Summary (Top 5 Distinct Videos — Non-Diagnostic)
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Rank</th>
                    <th>Reference Frame</th>
                    <th>Video ID</th>
                    <th>Cosine Similarity</th>
                  </tr>
                </thead>
                <tbody>
                  {(sslRetrieval.matches || []).map((m) => (
                    <tr key={m.reference_filename}>
                      <td>#{m.rank}</td>
                      <td className="mono">{m.reference_filename}</td>
                      <td className="mono">{m.video_id}</td>
                      <td><strong>{Number(m.cosine_similarity).toFixed(4)}</strong></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        <div className="banner banner-danger" style={{ marginBottom: 0 }}>
          <ShieldAlert size={19} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Disclaimer:</strong>{" "}
            {report?.disclaimer ||
              "This report is generated by an experimental AI research prototype for academic purposes. It is not a confirmed medical diagnosis and must not replace professional clinical evaluation."}
          </div>
        </div>
      </div>
      )}
    </div>
  );
}

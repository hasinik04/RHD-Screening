import React, { useEffect, useState } from "react";
import { AlertTriangle, Eye, Loader2, RotateCcw, ShieldAlert, Target } from "lucide-react";
import { api } from "../api/client";

const DEFAULT_SSL_ROI = {
  center_x: 0.5,
  center_y: 0.65,
  width: 0.36,
  height: 0.28,
  mask_strength: 0.85,
};

const DEFAULT_RHD_ROI = {
  center_x: 0.5,
  center_y: 0.5,
  width: 0.36,
  height: 0.28,
  mask_strength: 0.85,
};

export default function GradCAMRoiPage({
  session,
  extraction,
  preprocessing,
  gradcam,
  roi,
  sslRetrieval,
  sslGradcam,
  sslRoi,
  rhdCohortInfo,
  selectedRhdSubject,
  onSelectRhdSubject,
  selectedFrameIdx,
  onSelectFrame,
  onGradcamDone,
  onRoiDone,
  onSslRetrievalDone,
  onSslGradcamDone,
  onSslRoiDone,
  onNavigate,
}) {
  const [mode, setMode] = useState(
    selectedRhdSubject && !session ? "rhd_cohort" : gradcam?.model_available ? "rhd" : "ssl"
  );
  const [opacity, setOpacity] = useState(0.45);
  const [targetClass, setTargetClass] = useState("auto");
  const [roiParams, setRoiParams] = useState(
    (mode === "ssl" ? sslRoi?.roi_config : roi?.roi_config) ||
      (mode === "ssl" ? DEFAULT_SSL_ROI : DEFAULT_RHD_ROI)
  );
  const [selectedRef, setSelectedRef] = useState(sslGradcam?.reference_filename || "");
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [cacheBust, setCacheBust] = useState(Date.now());

  useEffect(() => {
    if (sslGradcam?.reference_filename) {
      setSelectedRef(sslGradcam.reference_filename);
    }
  }, [sslGradcam?.reference_filename]);

  if (!session && mode !== "rhd_cohort") {
    return (
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Eye size={20} color="#0D9488" /> Grad-CAM Explainability & Mitral Valve ROI
          </h2>
          {rhdCohortInfo?.available && (
            <button
              className="btn btn-dark"
              onClick={async () => {
                setMode("rhd_cohort");
                if (!selectedRhdSubject && rhdCohortInfo.subjects?.length) {
                  const detail = await api.getRhdSubjectDetail(rhdCohortInfo.subjects[0].subject_id);
                  onSelectRhdSubject(detail);
                }
              }}
            >
              Inspect 11-Subject RHD Cohort Grad-CAM
            </button>
          )}
        </div>
        <p style={{ color: "var(--text-muted)" }}>
          Upload an echocardiogram or select an EchoNet-Dynamic sample for SimCLR similarity Grad-CAM, or inspect
          the 11-subject RHD Research Cohort Grad-CAM and fixed-prior ROI results.
        </p>
        <button className="btn btn-primary" onClick={() => onNavigate("analysis")}>
          Go to Echocardiogram Analysis
        </button>
      </div>
    );
  }

  const frames = extraction?.frames || [];
  const preFrames = preprocessing?.frames || [];
  const activeFrame = frames[selectedFrameIdx] || frames[0];
  const activePre = preFrames[selectedFrameIdx] || preFrames[0];
  const matches = sslRetrieval?.matches || [];

  const runSslExplainability = async (
    frameIdx = selectedFrameIdx,
    refFilename = selectedRef || null,
    customRoi = roiParams,
    customOpacity = opacity,
    refreshRetrieval = false
  ) => {
    setBusy(true);
    setErrorMsg("");
    try {
      let chosenRef = refFilename;
      if (refreshRetrieval || !sslRetrieval || sslRetrieval.frame_position !== frameIdx) {
        const ret = await api.sslRetrieve(session.analysis_id, frameIdx, 5);
        onSslRetrievalDone(ret);
        if (!chosenRef || refreshRetrieval) {
          chosenRef = ret?.matches?.[0]?.reference_filename || null;
          setSelectedRef(chosenRef || "");
        }
      }
      const cam = await api.sslGradcam(session.analysis_id, frameIdx, chosenRef, customOpacity);
      onSslGradcamDone(cam);
      const roiRes = await api.sslRoi(session.analysis_id, {
        frame_position: frameIdx,
        ...customRoi,
        opacity: customOpacity,
      });
      onSslRoiDone(roiRes);
      setCacheBust(Date.now());
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const runRhdExplainability = async (
    frameIdx = selectedFrameIdx,
    customRoi = roiParams,
    customOpacity = opacity
  ) => {
    setBusy(true);
    setErrorMsg("");
    try {
      const cls = targetClass === "auto" ? null : Number(targetClass);
      const camRes = await api.generateGradcam(session.analysis_id, frameIdx, customOpacity, cls);
      onGradcamDone(camRes);
      const roiRes = await api.applyRoi(session.analysis_id, {
        frame_position: frameIdx,
        ...customRoi,
        opacity: customOpacity,
      });
      onRoiDone(roiRes);
      setCacheBust(Date.now());
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleUpdateRoiOnly = async (customRoi = roiParams, customOpacity = opacity) => {
    setBusy(true);
    setErrorMsg("");
    try {
      if (mode === "ssl") {
        const roiRes = await api.sslRoi(session.analysis_id, {
          frame_position: selectedFrameIdx,
          ...customRoi,
          opacity: customOpacity,
        });
        onSslRoiDone(roiRes);
      } else {
        const roiRes = await api.applyRoi(session.analysis_id, {
          frame_position: selectedFrameIdx,
          ...customRoi,
          opacity: customOpacity,
        });
        onRoiDone(roiRes);
      }
      setCacheBust(Date.now());
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleFrameClickToPosition = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const cx = Number(Math.min(0.95, Math.max(0.05, (e.clientX - rect.left) / rect.width)).toFixed(2));
    const cy = Number(Math.min(0.95, Math.max(0.05, (e.clientY - rect.top) / rect.height)).toFixed(2));
    const next = { ...roiParams, center_x: cx, center_y: cy };
    setRoiParams(next);
    handleUpdateRoiOnly(next, opacity);
  };

  const handleResetRoi = () => {
    const def = mode === "ssl" ? DEFAULT_SSL_ROI : DEFAULT_RHD_ROI;
    setRoiParams(def);
    setOpacity(0.45);
    handleUpdateRoiOnly(def, 0.45);
  };

  return (
    <div>
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Eye size={20} color="#0D9488" /> Grad-CAM Explainability & Valve-Focused ROI
          </h2>
          <div style={{ display: "flex", gap: "0.65rem", flexWrap: "wrap", alignItems: "center" }}>
            <div className="tabs">
              <button
                className={`tab-btn ${mode === "ssl" ? "active" : ""}`}
                onClick={() => {
                  setMode("ssl");
                  setRoiParams(sslRoi?.roi_config || DEFAULT_SSL_ROI);
                }}
              >
                Self-Supervised Similarity Grad-CAM
              </button>
              <button
                className={`tab-btn ${mode === "rhd_cohort" ? "active" : ""}`}
                onClick={async () => {
                  setMode("rhd_cohort");
                  if (!selectedRhdSubject && rhdCohortInfo?.subjects?.length) {
                    setBusy(true);
                    try {
                      const detail = await api.getRhdSubjectDetail(rhdCohortInfo.subjects[0].subject_id);
                      onSelectRhdSubject(detail);
                    } finally {
                      setBusy(false);
                    }
                  }
                }}
              >
                RHD Research Cohort (Grayscale & Doppler)
              </button>
              <button
                className={`tab-btn ${mode === "rhd" ? "active" : ""}`}
                onClick={() => {
                  setMode("rhd");
                  setRoiParams(roi?.roi_config || DEFAULT_RHD_ROI);
                }}
              >
                RHD Classifier Grad-CAM
              </button>
            </div>

            {mode === "rhd_cohort" ? (
              <select
                value={selectedRhdSubject?.subject_id || ""}
                disabled={busy}
                onChange={async (e) => {
                  const sid = e.target.value;
                  if (!sid) return;
                  setBusy(true);
                  setErrorMsg("");
                  try {
                    const detail = await api.getRhdSubjectDetail(sid);
                    onSelectRhdSubject(detail);
                  } catch (err) {
                    setErrorMsg(err.message);
                  } finally {
                    setBusy(false);
                  }
                }}
              >
                {(rhdCohortInfo?.subjects || []).map((s) => (
                  <option key={s.subject_id} value={s.subject_id}>
                    Subject {s.subject_id} (Fold {s.fold} • {s.assigned_screening_status})
                  </option>
                ))}
              </select>
            ) : (
              <>
                {frames.length > 0 && (
                  <select
                    value={selectedFrameIdx}
                    onChange={(e) => {
                      const idx = Number(e.target.value);
                      onSelectFrame(idx);
                      if (mode === "ssl") {
                        runSslExplainability(idx, null, roiParams, opacity, true);
                      } else {
                        runRhdExplainability(idx, roiParams, opacity);
                      }
                    }}
                  >
                    {frames.map((f, idx) => (
                      <option key={f.frame_position} value={idx}>
                        Frame #{f.frame_position} ({f.timestamp_sec}s)
                      </option>
                    ))}
                  </select>
                )}

                <button
                  className="btn btn-primary"
                  disabled={busy || !session}
                  onClick={() =>
                    mode === "ssl"
                      ? runSslExplainability(selectedFrameIdx, selectedRef || null, roiParams, opacity, false)
                      : runRhdExplainability(selectedFrameIdx, roiParams, opacity)
                  }
                >
                  {busy ? <Loader2 size={16} className="spin" /> : <Target size={16} />}
                  {mode === "ssl" ? "Compute Similarity Grad-CAM" : "Update RHD Grad-CAM & ROI"}
                </button>
              </>
            )}
          </div>
        </div>

        {errorMsg && <div className="banner banner-danger">{errorMsg}</div>}

        {mode === "rhd_cohort" && selectedRhdSubject ? (
          <div>
            <div className="banner banner-warning">
              <ShieldAlert size={19} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <strong>Experimental Cohort Grad-CAM (11 Subjects, 3-Fold CV):</strong>{" "}
                {selectedRhdSubject.clinical_verification_status}{" "}
                {selectedRhdSubject.label_verification_note} {selectedRhdSubject.roi_explanation} {selectedRhdSubject.score_disclaimer}
              </div>
            </div>

            <div className="grid-4" style={{ marginBottom: "1rem" }}>
              <div className="metric-box">
                <div className="metric-label">Subject / CV Fold</div>
                <div className="metric-value mono">{selectedRhdSubject.subject_id}</div>
                <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>Held-out Fold {selectedRhdSubject.fold}</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Assigned Screening Label</div>
                <div className="metric-value">{selectedRhdSubject.assigned_screening_status}</div>
                <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                  {selectedRhdSubject.label_source} • 11/11 matched (screening only)
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Held-Out Prediction</div>
                <div className="metric-value" style={{ fontSize: "1.02rem" }}>
                  {selectedRhdSubject.experimental_prediction_label}
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Experimental Score</div>
                <div className="metric-value mono">{Number(selectedRhdSubject.experimental_screening_score).toFixed(4)}</div>
              </div>
            </div>

            {[
              { title: "Grayscale Echocardiogram", mod: selectedRhdSubject.grayscale },
              { title: "Color Doppler Echocardiogram", mod: selectedRhdSubject.color_doppler },
            ].map(({ title, mod }) => (
              <div key={title} className="metric-box" style={{ background: "#ffffff", marginBottom: "1rem" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.7rem" }}>
                  <strong style={{ color: "var(--primary)", fontSize: "1rem" }}>{title}</strong>
                  <span className={`pill ${mod?.is_constant_heatmap ? "pill-warning" : "pill-success"}`}>
                    {mod?.is_constant_heatmap
                      ? "Constant / Zero Grad-CAM Heatmap (cam_range = 0.0)"
                      : `Nonconstant Grad-CAM (range: ${mod?.cam_range})`}
                  </span>
                </div>
                <div style={{ fontSize: "0.82rem", color: "var(--text-muted)", marginBottom: "0.75rem" }}>
                  {mod?.heatmap_note}
                </div>
                <div className="grid-4">
                  <div>
                    <img src={mod?.original_url} alt={`${title} original`} className="img-frame" />
                    <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginTop: 4 }}>Original {title}</div>
                  </div>
                  <div>
                    <img src={mod?.heatmap_url} alt={`${title} heatmap`} className="img-frame" />
                    <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginTop: 4 }}>
                      {mod?.is_constant_heatmap ? "Blank (Constant Heatmap)" : "Screening Grad-CAM Heatmap"}
                    </div>
                  </div>
                  <div>
                    <img src={mod?.overlay_url} alt={`${title} overlay`} className="img-frame" />
                    <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginTop: 4 }}>
                      Original Grad-CAM Overlay
                    </div>
                  </div>
                  <div>
                    <img src={mod?.roi_overlay_url} alt={`${title} ROI overlay`} className="img-frame" />
                    <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginTop: 4 }}>
                      Fixed Spatial Prior ROI-Guided Grad-CAM
                    </div>
                  </div>
                </div>
                {mod?.roi_metrics && (
                  <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", marginTop: "0.6rem" }}>
                    ROI Concentration Before: <strong>{Number(mod.roi_metrics["ROI Concentration Before"]).toFixed(2)}%</strong>{" "}
                    → After: <strong>{Number(mod.roi_metrics["ROI Concentration After"]).toFixed(2)}%</strong> |{" "}
                    Activation Retained: <strong>{Number(mod.roi_metrics["Activation Retained"]).toFixed(2)}%</strong>
                  </div>
                )}
              </div>
            ))}
          </div>
        ) : (
          <>
            {mode === "ssl" ? (
          <div className="banner banner-info">
            <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              <strong>Self-Supervised Similarity Explainability (Non-Diagnostic):</strong> Computes dynamic Grad-CAM
              from the Experiment 1 SimCLR EfficientNet-B0 encoder targeting cosine similarity with the selected retrieved
              EchoNet-Dynamic reference frame. This explains feature similarity, not RHD disease classification.
            </div>
          </div>
        ) : (
          gradcam &&
          !gradcam.model_available && (
            <div className="banner banner-warning">
              <ShieldAlert size={20} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <strong>SimCLR Encoder Active • Open-Upload RHD Grad-CAM Disabled:</strong>{" "}
                {gradcam.message || "RHD-trained model required."} Disease-specific RHD Grad-CAM for arbitrary user
                uploads remains disabled without a standalone open-upload checkpoint. Use{" "}
                <strong>RHD Cohort (11 Subjects)</strong> for 3-fold CV Grad-CAM or{" "}
                <strong>Self-Supervised Similarity Grad-CAM</strong> above for SimCLR attribution.
              </div>
            </div>
          )
        )}

        <div className="grid-2" style={{ marginBottom: "1rem" }}>
          <div className="metric-box">
            <div style={{ fontWeight: 700, marginBottom: "0.65rem", color: "var(--primary)" }}>
              {mode === "ssl" ? "Similarity Grad-CAM & Reference Selection" : "RHD Grad-CAM Controls & Legend"}
            </div>

            <div className="field-group">
              <label>
                Heatmap Overlay Opacity <span>{opacity.toFixed(2)}</span>
              </label>
              <input
                type="range"
                min="0.05"
                max="0.95"
                step="0.05"
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
              />
            </div>

            {mode === "ssl" ? (
              <div className="field-group">
                <label>Retrieved Reference Image (Distinct Videos)</label>
                <select
                  value={selectedRef}
                  disabled={busy || matches.length === 0}
                  onChange={(e) => {
                    const nextRef = e.target.value;
                    setSelectedRef(nextRef);
                    runSslExplainability(selectedFrameIdx, nextRef, roiParams, opacity, false);
                  }}
                >
                  {matches.length === 0 ? (
                    <option value="">Click "Compute Similarity Grad-CAM" to retrieve references</option>
                  ) : (
                    matches.map((m) => (
                      <option key={m.reference_filename} value={m.reference_filename}>
                        Rank #{m.rank} — {m.video_id} (Cosine: {m.cosine_similarity.toFixed(4)})
                      </option>
                    ))
                  )}
                </select>
              </div>
            ) : (
              <div className="field-group">
                <label>Target Class</label>
                <select value={targetClass} onChange={(e) => setTargetClass(e.target.value)}>
                  <option value="auto">Predicted Output Class (Auto)</option>
                  <option value="1">Class 1 — Possible RHD</option>
                  <option value="0">Class 0 — No RHD Indication</option>
                </select>
              </div>
            )}

            <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", fontSize: "0.8rem", marginTop: "0.5rem" }}>
              <span className="pill" style={{ background: "#fee2e2", color: "#991b1b" }}>
                Red: Higher relative contribution
              </span>
              <span className="pill" style={{ background: "#fef3c7", color: "#92400e" }}>
                Yellow: Moderate contribution
              </span>
              <span className="pill" style={{ background: "#dbeafe", color: "#1e40af" }}>
                Blue: Lower contribution
              </span>
            </div>

            {mode === "ssl" && sslGradcam?.available && (
              <div style={{ marginTop: "0.75rem", fontSize: "0.85rem" }}>
                <strong>Cosine Similarity:</strong>{" "}
                <span style={{ color: "var(--secondary)", fontWeight: 700 }}>
                  {Number(sslGradcam.cosine_similarity).toFixed(4)}
                </span>{" "}
                | <strong>Reference:</strong> <span className="mono">{sslGradcam.reference_video_id}</span>
                <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginTop: 3 }}>
                  {sslGradcam.message}
                </div>
              </div>
            )}

            {mode === "rhd" && gradcam?.model_available && (
              <div style={{ marginTop: "0.75rem", fontSize: "0.86rem" }}>
                <strong>Predicted:</strong> {gradcam.screening_label} ({gradcam.predicted_class}) —{" "}
                {(gradcam.confidence_score * 100).toFixed(2)}% | <strong>Explained Target:</strong>{" "}
                {gradcam.target_class}
              </div>
            )}
          </div>

          <div className="metric-box">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.65rem" }}>
              <strong style={{ color: "var(--primary)" }}>
                Adjustable Gaussian ROI Controls (Mitral Valve Plane)
              </strong>
              <button
                className="btn btn-outline"
                style={{ padding: "0.3rem 0.65rem", fontSize: "0.78rem" }}
                onClick={handleResetRoi}
                disabled={busy}
              >
                <RotateCcw size={13} /> Reset ROI
              </button>
            </div>

            <div className="grid-2" style={{ gap: "0.65rem" }}>
              <div className="field-group" style={{ marginBottom: 0 }}>
                <label>
                  Center X <span>{roiParams.center_x.toFixed(2)}</span>
                </label>
                <input
                  type="range"
                  min="0.05"
                  max="0.95"
                  step="0.01"
                  value={roiParams.center_x}
                  onChange={(e) => setRoiParams({ ...roiParams, center_x: Number(e.target.value) })}
                />
              </div>
              <div className="field-group" style={{ marginBottom: 0 }}>
                <label>
                  Center Y <span>{roiParams.center_y.toFixed(2)}</span>
                </label>
                <input
                  type="range"
                  min="0.05"
                  max="0.95"
                  step="0.01"
                  value={roiParams.center_y}
                  onChange={(e) => setRoiParams({ ...roiParams, center_y: Number(e.target.value) })}
                />
              </div>
              <div className="field-group" style={{ marginBottom: 0 }}>
                <label>
                  ROI Width <span>{roiParams.width.toFixed(2)}</span>
                </label>
                <input
                  type="range"
                  min="0.10"
                  max="0.90"
                  step="0.02"
                  value={roiParams.width}
                  onChange={(e) => setRoiParams({ ...roiParams, width: Number(e.target.value) })}
                />
              </div>
              <div className="field-group" style={{ marginBottom: 0 }}>
                <label>
                  ROI Height <span>{roiParams.height.toFixed(2)}</span>
                </label>
                <input
                  type="range"
                  min="0.10"
                  max="0.90"
                  step="0.02"
                  value={roiParams.height}
                  onChange={(e) => setRoiParams({ ...roiParams, height: Number(e.target.value) })}
                />
              </div>
            </div>

            <div className="field-group" style={{ marginTop: "0.65rem", marginBottom: "0.6rem" }}>
              <label>
                Gaussian Mask Strength <span>{roiParams.mask_strength.toFixed(2)}</span>
              </label>
              <input
                type="range"
                min="0.0"
                max="1.0"
                step="0.05"
                value={roiParams.mask_strength}
                onChange={(e) => setRoiParams({ ...roiParams, mask_strength: Number(e.target.value) })}
              />
            </div>

            <button
              className="btn btn-dark"
              disabled={busy}
              onClick={() => handleUpdateRoiOnly(roiParams, opacity)}
            >
              Apply Manual ROI & Opacity
            </button>
          </div>
        </div>

        <div className="banner banner-info">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>ROI Scientific Boundary:</strong> Click anywhere on the ROI Boundary frame to reposition the mitral
            valve plane manually. Unrestricted Grad-CAM is preserved separately, ROI adjustments do{" "}
            <strong>not</strong> change cosine similarity scores or classification probabilities, and ROI masking does
            not claim automatic anatomical valve localization.
          </div>
        </div>

        {mode === "ssl" ? (
          <div>
            <div className="grid-4" style={{ marginBottom: "1rem" }}>
              <div className="metric-box" style={{ background: "#ffffff" }}>
                <div className="metric-label" style={{ marginBottom: "0.45rem" }}>
                  1. Original Echocardiogram (224×224)
                </div>
                {sslGradcam?.query_224_url || activeFrame ? (
                  <img
                    src={sslGradcam?.query_224_url ? `${sslGradcam.query_224_url}?t=${cacheBust}` : activeFrame.url}
                    alt="Original echocardiogram"
                    className="img-frame"
                  />
                ) : null}
              </div>

              <div className="metric-box" style={{ background: "#ffffff" }}>
                <div className="metric-label" style={{ marginBottom: "0.45rem" }}>
                  2. Retrieved Reference Image
                </div>
                {sslGradcam?.reference_image_url ? (
                  <div>
                    <img src={sslGradcam.reference_image_url} alt="Retrieved reference" className="img-frame" />
                    <div className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: 4 }}>
                      {sslGradcam.reference_filename} (sim {Number(sslGradcam.cosine_similarity).toFixed(4)})
                    </div>
                  </div>
                ) : (
                  <div style={{ padding: "2rem 0.5rem", textAlign: "center", color: "var(--text-muted)", fontSize: "0.84rem" }}>
                    Click "Compute Similarity Grad-CAM" above
                  </div>
                )}
              </div>

              <div className="metric-box" style={{ background: "#ffffff" }}>
                <div className="metric-label" style={{ marginBottom: "0.45rem" }}>
                  3. Unrestricted Similarity Grad-CAM Heatmap
                </div>
                {sslGradcam?.heatmap_url ? (
                  <img src={`${sslGradcam.heatmap_url}?t=${cacheBust}`} alt="Similarity Grad-CAM heatmap" className="img-frame" />
                ) : (
                  <div style={{ padding: "2rem 0.5rem", textAlign: "center", color: "var(--text-muted)", fontSize: "0.84rem" }}>
                    Pending generation
                  </div>
                )}
              </div>

              <div className="metric-box" style={{ background: "#ffffff" }}>
                <div className="metric-label" style={{ marginBottom: "0.45rem" }}>
                  4. Similarity Grad-CAM Overlay (Preserved)
                </div>
                {sslGradcam?.overlay_url ? (
                  <img src={`${sslGradcam.overlay_url}?t=${cacheBust}`} alt="Similarity Grad-CAM overlay" className="img-frame" />
                ) : (
                  <div style={{ padding: "2rem 0.5rem", textAlign: "center", color: "var(--text-muted)", fontSize: "0.84rem" }}>
                    Pending generation
                  </div>
                )}
              </div>
            </div>

            <div className="grid-3">
              <div className="metric-box" style={{ background: "#ffffff" }}>
                <div className="metric-label" style={{ marginBottom: "0.45rem" }}>
                  Manual ROI Boundary (Click to Center)
                </div>
                {sslRoi?.boundary_url ? (
                  <img
                    src={`${sslRoi.boundary_url}?t=${cacheBust}`}
                    alt="Manual ROI boundary"
                    className="img-frame"
                    style={{ cursor: "crosshair" }}
                    onClick={handleFrameClickToPosition}
                  />
                ) : (
                  activeFrame && (
                    <img
                      src={activeFrame.url}
                      alt="Click to position ROI"
                      className="img-frame"
                      style={{ cursor: "crosshair" }}
                      onClick={handleFrameClickToPosition}
                    />
                  )
                )}
              </div>

              <div className="metric-box" style={{ background: "#ffffff" }}>
                <div className="metric-label" style={{ marginBottom: "0.45rem" }}>
                  Gaussian ROI Soft Mask
                </div>
                {sslRoi?.mask_url ? (
                  <img src={`${sslRoi.mask_url}?t=${cacheBust}`} alt="Gaussian ROI mask" className="img-frame" />
                ) : (
                  <div style={{ padding: "2rem 0.5rem", textAlign: "center", color: "var(--text-muted)", fontSize: "0.84rem" }}>
                    Click "Apply Manual ROI & Opacity"
                  </div>
                )}
              </div>

              <div className="metric-box" style={{ background: "#ffffff" }}>
                <div className="metric-label" style={{ marginBottom: "0.45rem" }}>
                  ROI-Guided Similarity Grad-CAM
                </div>
                {sslRoi?.roi_overlay_url ? (
                  <img src={`${sslRoi.roi_overlay_url}?t=${cacheBust}`} alt="ROI-guided Grad-CAM" className="img-frame" />
                ) : (
                  <div style={{ padding: "2rem 0.5rem", textAlign: "center", color: "var(--text-muted)", fontSize: "0.84rem" }}>
                    Click "Compute Similarity Grad-CAM"
                  </div>
                )}
              </div>
            </div>
          </div>
        ) : (
          <div className="grid-3">
            <div className="metric-box" style={{ background: "#ffffff" }}>
              <div className="metric-label" style={{ marginBottom: "0.45rem" }}>
                Original & Preprocessed Frame
              </div>
              <div className="grid-2" style={{ gap: "0.5rem" }}>
                {activeFrame && <img src={activeFrame.url} alt="Original frame" className="img-frame" />}
                {activePre && <img src={activePre.final_url} alt="Preprocessed frame" className="img-frame" />}
              </div>
            </div>

            <div className="metric-box" style={{ background: "#ffffff" }}>
              <div className="metric-label" style={{ marginBottom: "0.45rem" }}>
                Selected ROI Boundary (Click to Center)
              </div>
              {roi?.boundary_url ? (
                <img
                  src={`${roi.boundary_url}?t=${cacheBust}`}
                  alt="Selected ROI boundary"
                  className="img-frame"
                  style={{ cursor: "crosshair" }}
                  onClick={handleFrameClickToPosition}
                />
              ) : activeFrame ? (
                <img
                  src={activeFrame.url}
                  alt="Click to position ROI"
                  className="img-frame"
                  style={{ cursor: "crosshair" }}
                  onClick={handleFrameClickToPosition}
                />
              ) : null}
            </div>

            <div className="metric-box" style={{ background: "#ffffff" }}>
              <div className="metric-label" style={{ marginBottom: "0.45rem" }}>
                Unrestricted vs ROI-Focused RHD Grad-CAM
              </div>
              {gradcam?.model_available ? (
                <div className="grid-2" style={{ gap: "0.5rem" }}>
                  <div>
                    <img src={`${gradcam.overlay_url}?t=${cacheBust}`} alt="Unrestricted Grad-CAM" className="img-frame" />
                    <div style={{ fontSize: "0.74rem", color: "var(--text-muted)", marginTop: 4 }}>
                      Unrestricted Grad-CAM
                    </div>
                  </div>
                  <div>
                    <img
                      src={`${roi?.roi_overlay_url || gradcam.overlay_url}?t=${cacheBust}`}
                      alt="ROI-focused Grad-CAM"
                      className="img-frame"
                    />
                    <div style={{ fontSize: "0.74rem", color: "var(--text-muted)", marginTop: 4 }}>
                      ROI-Focused Display
                    </div>
                  </div>
                </div>
              ) : (
                <div style={{ padding: "1.5rem 0.75rem", textAlign: "center", color: "var(--text-muted)", fontSize: "0.85rem" }}>
                  Unrestricted and ROI-focused RHD Grad-CAM heatmaps require a trained RHD EfficientNet-B0 checkpoint.
                </div>
              )}
            </div>
          </div>
        )}
          </>
        )}
      </div>
    </div>
  );
}

import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  BarChart3,
  CheckCircle2,
  Database,
  Download,
  FileImage,
  FileText,
  Film,
  FlaskConical,
  Loader2,
  Play,
  RefreshCw,
  Search,
  ShieldAlert,
  UploadCloud,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";

export default function AnalysisPage({
  session,
  extraction,
  preprocessing,
  analysis,
  gradcam,
  roi,
  sslRetrieval,
  sslGradcam,
  sslRoi,
  modelStatus,
  rhdCohortInfo,
  selectedRhdSubject,
  onSelectRhdSubject,
  rhdSubjectReport,
  onRhdSubjectReportGenerated,
  threshold,
  setThreshold,
  onSessionCreated,
  onPipelineComplete,
  onSslRetrievalUpdated,
  onSslGradcamUpdated,
  onSslRoiUpdated,
  onNavigate,
}) {
  const [inputMode, setInputMode] = useState("upload_image");
  const [dragOver, setDragOver] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [busy, setBusy] = useState(false);
  const [analysisProgress, setAnalysisProgress] = useState(0);
  const [analysisStage, setAnalysisStage] = useState("");
  const [errorMsg, setErrorMsg] = useState("");

  const [datasetData, setDatasetData] = useState(null);
  const [datasetLoading, setDatasetLoading] = useState(false);
  const [datasetSearch, setDatasetSearch] = useState("");
  const [datasetOffset, setDatasetOffset] = useState(0);
  const [selectedDatasetVideo, setSelectedDatasetVideo] = useState("");

  const [confirmedImageId, setConfirmedImageId] = useState(null);

  const requiresImageConfirmation =
    session?.source_type === "upload" &&
    session?.input_type === "image";

  const imageQuality = session?.image_quality;

  const imageConfirmed =
    confirmedImageId === session?.analysis_id;

  const fileInputRef = useRef(null);

  const loadDatasetVideos = async (offset = 0, search = datasetSearch) => {
    setDatasetLoading(true);
    setErrorMsg("");
    try {
      const res = await api.listDatasetVideos(5, offset, search);
      setDatasetData(res);
      setDatasetOffset(offset);
      if (res.videos?.length && !selectedDatasetVideo) {
        setSelectedDatasetVideo(res.videos[0].video_name);
      }
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setDatasetLoading(false);
    }
  };

  useEffect(() => {
    if (inputMode === "dataset" && !datasetData) {
      loadDatasetVideos(0, "");
    }
  }, [inputMode]);

  const validateAndUpload = async (file) => {
    if (!file) return;
    setErrorMsg("");
    const ext = file.name.split(".").pop()?.toLowerCase() || "";
    const allowed = inputMode === "upload_image" ? ["jpg", "jpeg", "png"] : ["mp4", "avi"];
    if (!allowed.includes(ext)) {
      setErrorMsg(
        `Invalid file format '.${ext}' for ${
          inputMode === "upload_image" ? "Upload Image (jpg, jpeg, png)" : "Upload Video (mp4, avi)"
        }.`
      );
      return;
    }
    const maxBytes = 100 * 1024 * 1024;
    if (file.size > maxBytes) {
      setErrorMsg("File exceeds the configured 100 MB maximum file size limit.");
      return;
    }

    setBusy(true);
    setUploadProgress(0);
    try {
      const created = await api.uploadFile(file, (pct) => setUploadProgress(pct));
      setConfirmedImageId(null);
      onSessionCreated(created);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleSelectDatasetVideo = async (videoName) => {
    if (!videoName) return;
    setErrorMsg("");
    setBusy(true);
    try {
      const created = await api.selectDatasetVideo(videoName);
      setSelectedDatasetVideo(videoName);
      setConfirmedImageId(null);
      onSessionCreated(created);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleRunFullAnalysis = async () => {
    if (!session?.analysis_id) return;

    if (requiresImageConfirmation && !imageConfirmed) {
      setErrorMsg("Please confirm image suitability before analysis.");
      return;
    }

    setBusy(true);
    setErrorMsg("");
    setAnalysisProgress(10);
    setAnalysisStage("Extracting frames...");

    let poller = setInterval(async () => {
      try {
        const st = await api.getAnalysisStatus(session.analysis_id);
        setAnalysisProgress(st.progress || 20);
        setAnalysisStage(st.current_stage || "Processing...");
      } catch {
        // Ignore transient status poll errors
      }
    }, 450);

    try {
      const extRes = await api.extractFrames(session.analysis_id, 20);
      setAnalysisProgress(40);
      setAnalysisStage("Applying Median Filtering + CLAHE + 224x224 preprocessing...");
      const preRes = await api.preprocessFrames(session.analysis_id, {});
      setAnalysisProgress(70);
      setAnalysisStage("Running EfficientNet-B0 screening check...");
      const anaRes = await api.analyseSession(session.analysis_id, threshold);
      setAnalysisProgress(80);
      setAnalysisStage("Generating Grad-CAM, SimCLR retrieval & Mitral Valve ROI...");
      const camRes = await api.generateGradcam(session.analysis_id, 0, 0.45, null);
      const roiRes = await api.applyRoi(session.analysis_id, {
        frame_position: 0,
        center_x: 0.5,
        center_y: 0.5,
        width: 0.36,
        height: 0.28,
        mask_strength: 0.85,
        opacity: 0.45,
      });

      let sslRetRes = null;
      let sslCamRes = null;
      let sslRoiRes = null;
      try {
        sslRetRes = await api.sslRetrieve(session.analysis_id, 0, 5);
        const topRef = sslRetRes?.matches?.[0]?.reference_filename || null;
        sslCamRes = await api.sslGradcam(session.analysis_id, 0, topRef, 0.45);
        sslRoiRes = await api.sslRoi(session.analysis_id, {
          frame_position: 0,
          center_x: 0.5,
          center_y: 0.65,
          width: 0.36,
          height: 0.28,
          mask_strength: 0.85,
          opacity: 0.45,
        });
      } catch {
        // Keep core analysis operational if SSL files are unavailable
      }

      setAnalysisProgress(100);
      setAnalysisStage("Pipeline complete");
      onPipelineComplete({
        extraction: extRes,
        preprocessing: preRes,
        analysis: anaRes,
        gradcam: camRes,
        roi: roiRes,
        sslRetrieval: sslRetRes,
        sslGradcam: sslCamRes,
        sslRoi: sslRoiRes,
      });
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      clearInterval(poller);
      setBusy(false);
    }
  };

  const chartFrameData = (analysis?.frame_predictions || []).map((f) => ({
    frame: `F${f.frame_position}`,
    prob_rhd: Number((f.prob_rhd * 100).toFixed(2)),
    prob_non_rhd: Number((f.prob_non_rhd * 100).toFixed(2)),
  }));

  return (
    <div>
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <UploadCloud size={20} color="#0D9488" /> Echocardiogram Input & Dataset Selection
          </h2>
          <div className="tabs">
            <button
              className={`tab-btn ${inputMode === "upload_image" ? "active" : ""}`}
              onClick={() => setInputMode("upload_image")}
            >
              <FileImage size={14} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
              Upload Image
            </button>
            <button
              className={`tab-btn ${inputMode === "upload_video" ? "active" : ""}`}
              onClick={() => setInputMode("upload_video")}
            >
              <Film size={14} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
              Upload Video
            </button>
            <button
              className={`tab-btn ${inputMode === "dataset" ? "active" : ""}`}
              onClick={() => setInputMode("dataset")}
            >
              <Database size={14} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
              Select from EchoNet-Dynamic
            </button>
            <button
              className={`tab-btn ${inputMode === "rhd_cohort" ? "active" : ""}`}
              onClick={() => setInputMode("rhd_cohort")}
            >
              <FlaskConical size={14} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
              RHD Research Cohort (11 Subjects)
            </button>
          </div>
        </div>

        {errorMsg && (
          <div className="banner banner-danger">
            <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>{errorMsg}</div>
          </div>
        )}

        {inputMode === "rhd_cohort" ? (
          <div>
            <div className="banner banner-warning">
              <ShieldAlert size={19} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <strong>Experimental Research Cohort Only (11 Subjects, 3-Fold Patient-Level CV):</strong>{" "}
                Uses the SimCLR pretrained EfficientNet-B0 encoder and held-out fold logistic regression classifiers
                across the 11 study subjects (440 preprocessed RHD images).{" "}
                <strong>Source screening labels verified: 11/11 matched</strong> (8 Positive, 3 Negative, 0 mismatches
                across <code className="mono">Final</code> and <code className="mono">WHF23-scr</code>). However,{" "}
                <code className="mono">WHF23-scr</code> screening classifications are <strong>not</strong> diagnostic
                classifications, source agreement does <strong>not</strong> establish clinical diagnostic accuracy or
                clinical validation, scores are <strong>not</strong> clinically calibrated disease probabilities, and
                arbitrary uploaded images/videos cannot use these held-out fold classifiers.
              </div>
            </div>

            {!rhdCohortInfo?.available ? (
              <div style={{ color: "var(--text-muted)", padding: "1rem 0" }}>
                RHD research cohort dataset/results are not available.
              </div>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Subject ID</th>
                      <th>CV Fold</th>
                      <th>Assigned Status</th>
                      <th>Held-Out Prediction</th>
                      <th>Experimental Score</th>
                      <th>Grad-CAM Maps</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(rhdCohortInfo.subjects || []).map((subj) => {
                      const isSel = selectedRhdSubject?.subject_id === subj.subject_id;
                      return (
                        <tr key={subj.subject_id}>
                          <td className="mono"><strong>{subj.subject_id}</strong></td>
                          <td>Fold {subj.fold}</td>
                          <td>
                            {subj.assigned_screening_status}{" "}
                            <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                              ({subj.label_source})
                            </span>
                          </td>
                          <td>{subj.predicted_screening_status}</td>
                          <td className="mono">{Number(subj.saved_oof_score).toFixed(4)}</td>
                          <td style={{ fontSize: "0.78rem" }}>
                            Gray: {subj.grayscale_nonconstant_gradcam ? "Nonconstant" : "Constant (0.0)"} | Doppler:{" "}
                            {subj.doppler_nonconstant_gradcam ? "Nonconstant" : "Constant (0.0)"}
                          </td>
                          <td>
                            <button
                              className={`btn ${isSel ? "btn-dark" : "btn-primary"}`}
                              style={{ padding: "0.35rem 0.75rem", fontSize: "0.8rem" }}
                              disabled={busy}
                              onClick={async () => {
                                setBusy(true);
                                setErrorMsg("");
                                try {
                                  const detail = await api.getRhdSubjectDetail(subj.subject_id);
                                  onSelectRhdSubject(detail);
                                } catch (err) {
                                  setErrorMsg(err.message);
                                } finally {
                                  setBusy(false);
                                }
                              }}
                            >
                              {isSel ? "Selected" : "Inspect Subject"}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        ) : inputMode !== "dataset" ? (
          <div>
            <div
              className={`dropzone ${dragOver ? "drag-over" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                validateAndUpload(e.dataTransfer.files?.[0]);
              }}
              onClick={() => fileInputRef.current?.click()}
            >
              <UploadCloud size={36} color="#0D9488" style={{ marginBottom: "0.5rem" }} />
              <div style={{ fontWeight: 700, color: "var(--primary)" }}>
                Drag & drop {inputMode === "upload_image" ? "an echocardiogram image" : "an echocardiogram video"} here, or click to browse
              </div>
              <div style={{ fontSize: "0.84rem", color: "var(--text-muted)", marginTop: "0.35rem" }}>
                {inputMode === "upload_image"
                  ? "Supported image formats: JPG, JPEG, PNG (max 100 MB)"
                  : "Supported video formats: MP4, AVI with browser-compatible preview (max 100 MB)"}
              </div>
              <input
                ref={fileInputRef}
                type="file"
                hidden
                accept={inputMode === "upload_image" ? ".jpg,.jpeg,.png" : ".mp4,.avi"}
                onChange={(e) => {
                  validateAndUpload(e.target.files?.[0]);
                  e.target.value = "";
                }}
              />
            </div>

            {busy && uploadProgress > 0 && uploadProgress < 100 && (
              <div style={{ marginTop: "0.9rem" }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.82rem", marginBottom: "0.3rem" }}>
                  <span>Uploading file...</span>
                  <span>{uploadProgress}%</span>
                </div>
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${uploadProgress}%` }} />
                </div>
              </div>
            )}
          </div>
        ) : (
          <div>
            <div className="banner banner-info">
              <Database size={18} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <strong>EchoNet-Dynamic (Local Read-Only Testing Dataset):</strong>{" "}
                {datasetData?.limitation ||
                  "EchoNet-Dynamic does not provide confirmed RHD-specific diagnosis labels. Use it strictly for technical testing, frame extraction, and preprocessing experiments."}
              </div>
            </div>

            <div style={{ display: "flex", gap: "0.6rem", marginBottom: "0.9rem", flexWrap: "wrap" }}>
              <input
                className="input-control"
                style={{ flex: 1, minWidth: 220 }}
                placeholder="Search AVI filename (e.g. 0X1000)..."
                value={datasetSearch}
                onChange={(e) => setDatasetSearch(e.target.value)}
              />
              <button
                className="btn btn-outline"
                disabled={datasetLoading}
                onClick={() => loadDatasetVideos(0, datasetSearch)}
              >
                <Search size={15} /> Search
              </button>
              <button
                className="btn btn-outline"
                disabled={datasetLoading}
                onClick={() => {
                  setDatasetSearch("");
                  loadDatasetVideos(0, "");
                }}
              >
                <RefreshCw size={15} /> Initial 5 Videos
              </button>
            </div>

            {datasetLoading ? (
              <div style={{ padding: "1.5rem", textAlign: "center", color: "var(--text-muted)" }}>
                <Loader2 size={22} className="spin" /> Loading EchoNet-Dynamic entries...
              </div>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Video File</th>
                      <th>Size</th>
                      <th>FPS / Frames</th>
                      <th>Duration</th>
                      <th>Resolution</th>
                      <th>Dataset Split</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(datasetData?.videos || []).map((v) => (
                      <tr key={v.video_name}>
                        <td className="mono">{v.video_name}</td>
                        <td>{v.file_size_kb} KB</td>
                        <td>
                          {v.fps ?? "?"} fps / {v.number_of_frames ?? "?"}
                        </td>
                        <td>{v.duration_sec != null ? `${v.duration_sec} s` : "N/A"}</td>
                        <td>
                          {v.frame_width ?? "?"} × {v.frame_height ?? "?"}
                        </td>
                        <td>{v.split}</td>
                        <td>
                          <button
                            className={`btn ${
                              session?.file_name === v.video_name ? "btn-dark" : "btn-primary"
                            }`}
                            style={{ padding: "0.35rem 0.75rem", fontSize: "0.8rem" }}
                            disabled={busy}
                            onClick={() => handleSelectDatasetVideo(v.video_name)}
                          >
                            {session?.file_name === v.video_name ? "Selected" : "Select Video"}
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: "0.75rem", fontSize: "0.82rem", color: "var(--text-muted)" }}>
                  <span>
                    Showing {datasetData?.returned ?? 0} of {datasetData?.total_available ?? 0} AVI videos
                  </span>
                  <div style={{ display: "flex", gap: "0.5rem" }}>
                    <button
                      className="btn btn-outline"
                      style={{ padding: "0.35rem 0.75rem", fontSize: "0.8rem" }}
                      disabled={datasetOffset === 0 || datasetLoading}
                      onClick={() => loadDatasetVideos(Math.max(0, datasetOffset - 5), datasetSearch)}
                    >
                      Previous 5
                    </button>
                    <button
                      className="btn btn-outline"
                      style={{ padding: "0.35rem 0.75rem", fontSize: "0.8rem" }}
                      disabled={datasetOffset + 5 >= (datasetData?.total_available ?? 0) || datasetLoading}
                      onClick={() => loadDatasetVideos(datasetOffset + 5, datasetSearch)}
                    >
                      Next 5
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {inputMode === "rhd_cohort" && selectedRhdSubject && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              <FlaskConical size={20} color="#0D9488" /> Experimental Screening Result — Subject{" "}
              <span className="mono">{selectedRhdSubject.subject_id}</span>
            </h2>
            <div style={{ display: "flex", gap: "0.55rem", flexWrap: "wrap" }}>
              <button className="btn btn-outline" onClick={() => onNavigate("gradcam")}>
                Grad-CAM & Fixed ROI
              </button>
              <button className="btn btn-outline" onClick={() => onNavigate("research")}>
                Research Results
              </button>
              <button
                className="btn btn-primary"
                disabled={busy}
                onClick={async () => {
                  setBusy(true);
                  setErrorMsg("");
                  try {
                    const rep = await api.generateRhdSubjectReport(selectedRhdSubject.subject_id);
                    onRhdSubjectReportGenerated(rep);
                  } catch (err) {
                    setErrorMsg(err.message);
                  } finally {
                    setBusy(false);
                  }
                }}
              >
                {busy ? <Loader2 size={15} className="spin" /> : <FileText size={15} />}
                Generate Research PDF
              </button>
              {rhdSubjectReport?.download_url && (
                <a
                  className="btn btn-dark"
                  href={rhdSubjectReport.download_url}
                  download={rhdSubjectReport.file_name}
                  style={{ textDecoration: "none" }}
                >
                  <Download size={15} /> Download PDF
                </a>
              )}
            </div>
          </div>

          <div className="banner banner-info">
            <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              <strong>{selectedRhdSubject.clinical_verification_status}</strong>{" "}
              (8 Positive, 3 Negative across Final &amp; WHF23-scr sheets). WHF23-scr entries are screening labels
              rather than diagnostic classifications, and source label agreement does not establish clinical diagnostic
              accuracy. {selectedRhdSubject.score_disclaimer}
            </div>
          </div>

          <div className="grid-4" style={{ marginBottom: "1rem" }}>
            <div className="metric-box">
              <div className="metric-label">Held-Out CV Fold</div>
              <div className="metric-value">Fold {selectedRhdSubject.fold}</div>
              <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>Patient-level out-of-fold</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Assigned Screening Label</div>
              <div className="metric-value">{selectedRhdSubject.assigned_screening_status}</div>
              <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                {selectedRhdSubject.label_source} • Source screening labels verified: 11/11 matched (not a diagnostic classification)
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Held-Out Fold Prediction</div>
              <div
                className="metric-value"
                style={{
                  fontSize: "1.05rem",
                  color: selectedRhdSubject.experimental_prediction === 1 ? "var(--danger)" : "var(--success)",
                }}
              >
                {selectedRhdSubject.experimental_prediction_label}
              </div>
              <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                {selectedRhdSubject.encoder}
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Experimental Screening Score</div>
              <div className="metric-value mono">{Number(selectedRhdSubject.experimental_screening_score).toFixed(4)}</div>
              <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>Not a calibrated disease probability</div>
            </div>
          </div>

          <div className="grid-2">
            {[
              { title: "Grayscale Modality", mod: selectedRhdSubject.grayscale },
              { title: "Color Doppler Modality", mod: selectedRhdSubject.color_doppler },
            ].map(({ title, mod }) => (
              <div key={title} className="metric-box" style={{ background: "#ffffff" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.6rem" }}>
                  <strong style={{ color: "var(--primary)" }}>{title}</strong>
                  <span className={`pill ${mod?.is_constant_heatmap ? "pill-warning" : "pill-success"}`}>
                    {mod?.is_constant_heatmap ? "Constant/Zero Heatmap" : "Nonconstant Grad-CAM"}
                  </span>
                </div>
                <div className="grid-3" style={{ gap: "0.5rem" }}>
                  <div>
                    <img src={mod?.original_url} alt={`${title} original`} className="img-frame" />
                    <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: 4 }}>Original</div>
                  </div>
                  <div>
                    <img src={mod?.overlay_url} alt={`${title} Grad-CAM`} className="img-frame" />
                    <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: 4 }}>Grad-CAM Overlay</div>
                  </div>
                  <div>
                    <img src={mod?.roi_overlay_url} alt={`${title} ROI`} className="img-frame" />
                    <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: 4 }}>Fixed Spatial Prior ROI</div>
                  </div>
                </div>
              </div>
            ))}
          </div>

          <div style={{ fontSize: "0.82rem", color: "var(--text-muted)", marginTop: "0.8rem" }}>
            {selectedRhdSubject.roi_explanation}
          </div>
        </div>
      )}

      {inputMode !== "rhd_cohort" && session && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              <CheckCircle2 size={20} color="#0D9488" /> Active Input Preview & Metadata
            </h2>
            <div style={{ display: "flex", alignItems: "center", gap: "0.8rem", flexWrap: "wrap" }}>
              <label style={{ fontSize: "0.82rem", fontWeight: 600 }}>
                Experimental Threshold:{" "}
                <input
                  type="number"
                  step="0.05"
                  min="0.05"
                  max="0.95"
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  className="input-control"
                  style={{ width: 78, marginLeft: 6, padding: "0.3rem 0.45rem" }}
                />
              </label>
              <button
                className="btn btn-primary"
                disabled={busy || (requiresImageConfirmation && !imageConfirmed)}
                onClick={handleRunFullAnalysis}
              >
                {busy ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
                Analyse Echocardiogram
              </button>
            </div>
          </div>

          <div className="grid-2">
            <div>
              {session.input_type === "image" ? (
                <img src={session.preview_url} alt={session.file_name} className="img-frame" />
              ) : session.file_name?.toLowerCase().endsWith(".mp4") ? (
                <video src={session.preview_url} controls loop className="img-frame" />
              ) : (
                <div>
                  <img
                    src={session.mjpeg_preview_url || session.preview_url}
                    alt={`AVI Preview: ${session.file_name}`}
                    className="img-frame"
                  />
                  <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginTop: "0.35rem" }}>
                    Browser-compatible MJPEG stream preview generated for AVI video.
                  </div>
                </div>
              )}
            </div>

            <div>
              <div className="grid-2" style={{ gap: "0.75rem" }}>
                <div className="metric-box">
                  <div className="metric-label">File Name</div>
                  <div style={{ fontWeight: 700, wordBreak: "break-all", marginTop: 4 }} className="mono">
                    {session.file_name}
                  </div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Input Type</div>
                  <div className="metric-value">{session.input_type?.toUpperCase()}</div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">File Size</div>
                  <div className="metric-value">
                    {session.file_size_mb < 1
                      ? `${(session.file_size_bytes / 1024).toFixed(1)} KB`
                      : `${session.file_size_mb.toFixed(2)} MB`}
                  </div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Video Duration</div>
                  <div className="metric-value">
                    {session.input_type === "video" ? `${session.duration_sec} s` : "N/A (Image)"}
                  </div>
                </div>
              </div>

              {session.input_type === "video" && (
                <div style={{ fontSize: "0.83rem", color: "var(--text-muted)", marginTop: "0.75rem" }}>
                  Resolution: {session.width} × {session.height} | FPS: {session.fps} | Total Frames:{" "}
                  {session.total_video_frames}
                </div>
              )}

              {(busy || analysisStage) && (
                <div style={{ marginTop: "1rem" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.82rem", marginBottom: "0.3rem" }}>
                    <span>{analysisStage}</span>
                    <span>{analysisProgress}%</span>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${analysisProgress}%` }} />
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {inputMode !== "rhd_cohort" && requiresImageConfirmation && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              <ShieldAlert size={20} color="#0D9488" />
              Input Image Quality Assessment
            </h2>

            <span className={`pill ${
              imageQuality?.status === "basic_checks_passed"
                ? "pill-success"
                : "pill-warning"
            }`}>
              {imageQuality?.status === "basic_checks_passed"
                ? "Basic Checks Passed"
                : "Review Required"}
            </span>
          </div>

          <div className="grid-4" style={{ marginBottom: "1rem" }}>
            {[
              {
                label: "Image Resolution",
                value: `${imageQuality?.width ?? session.width ?? "N/A"} x ${imageQuality?.height ?? session.height ?? "N/A"}`,
                note: "Pixels"
              },
              {
                label: "Sharpness Score",
                value: imageQuality?.blur_score ?? "N/A",
                note: "Laplacian variance"
              },
              {
                label: "Brightness",
                value: imageQuality?.brightness ?? "N/A",
                note: "Mean grayscale intensity"
              },
              {
                label: "Contrast",
                value: imageQuality?.contrast ?? "N/A",
                note: "Intensity standard deviation"
              }
            ].map((item) => (
              <div className="metric-box" key={item.label}>
                <div className="metric-label">{item.label}</div>
                <div className="metric-value">{item.value}</div>
                <div style={{
                  fontSize: "0.75rem",
                  color: "var(--text-muted)"
                }}>
                  {item.note}
                </div>
              </div>
            ))}
          </div>

          <div className="banner banner-info">
            <AlertCircle size={18} style={{ flexShrink: 0 }} />
            <div>
              <strong>Technical Quality Only:</strong>{" "}
              These provisional checks measure image properties.
              They do not verify echocardiogram authenticity,
              anatomical accuracy or clinical suitability.
            </div>
          </div>

          {imageQuality?.warnings?.length > 0 && (
            <div className="banner banner-warning">
              <AlertCircle size={18} style={{ flexShrink: 0 }} />
              <div>
                <strong>Quality Warnings</strong>
                <ul style={{ margin: "0.4rem 0", paddingLeft: "1.2rem" }}>
                  {imageQuality.warnings.map((warning, index) => (
                    <li key={index}>{warning}</li>
                  ))}
                </ul>
              </div>
            </div>
          )}

          <div className="banner banner-warning">
            <ShieldAlert size={20} style={{ flexShrink: 0 }} />
            <div>
              <strong>Manual Image Verification Required</strong>
              <div style={{ marginTop: "0.4rem" }}>
                Confirm that the uploaded image is a genuine
                echocardiogram frame. Avoid photographs of monitors,
                hands, pointing instruments and unrelated objects.
                Grayscale and color Doppler images are supported.
              </div>
            </div>
          </div>

          <label style={{
            display: "flex",
            alignItems: "flex-start",
            gap: "0.7rem",
            padding: "0.9rem",
            border: "1px solid var(--border)",
            borderRadius: "8px",
            cursor: busy ? "default" : "pointer",
            fontSize: "0.86rem",
            color: "var(--text)"
          }}>
            <input
              type="checkbox"
              checked={imageConfirmed}
              disabled={busy}
              onChange={(e) => {
                setConfirmedImageId(
                  e.target.checked ? session.analysis_id : null
                );
                setErrorMsg("");
              }}
              style={{
                accentColor: "#0D9488",
                width: 18,
                height: 18,
                flexShrink: 0
              }}
            />
            <span>
              I confirm that this is an echocardiogram image
              suitable for technical research processing.
              I understand that this confirmation does not
              establish clinical validity.
            </span>
          </label>

          {imageConfirmed && (
            <div style={{
              display: "flex",
              alignItems: "center",
              gap: "0.4rem",
              marginTop: "0.8rem",
              color: "var(--success)",
              fontSize: "0.85rem",
              fontWeight: 600
            }}>
              <CheckCircle2 size={17} />
              User confirmation recorded for this session.
            </div>
          )}
        </div>
      )}

      {inputMode !== "rhd_cohort" && analysis && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              <BarChart3 size={20} color="#0D9488" /> Explainable AI Screening Dashboard
            </h2>
            <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
              <button className="btn btn-outline" onClick={() => onNavigate("frames")}>
                View Frames
              </button>
              <button className="btn btn-outline" onClick={() => onNavigate("preprocessing")}>
                Preprocessing Comparison
              </button>
              <button className="btn btn-outline" onClick={() => onNavigate("gradcam")}>
                Grad-CAM & ROI
              </button>
              <button className="btn btn-primary" onClick={() => onNavigate("report")}>
                Screening Report
              </button>
            </div>
          </div>

          {!analysis.model_available ? (
            <div className="banner banner-warning">
              <ShieldAlert size={20} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <strong>SimCLR Encoder Active • Open-Upload RHD Classification Disabled:</strong>{" "}
                {analysis.message || "RHD-trained model required."} For arbitrary uploads, frame extraction,
                preprocessing comparison, SimCLR 1280-D retrieval &amp; similarity Grad-CAM, manual ROI visualization,
                and technical PDF reports are active. To inspect held-out 3-fold CV screening classifications, select the{" "}
                <strong>RHD Research Cohort (11 Subjects)</strong> tab above.
              </div>
            </div>
          ) : (
            <div>
              <div className="grid-4" style={{ marginBottom: "1rem" }}>
                <div className="metric-box">
                  <div className="metric-label">Predicted Screening Category</div>
                  <div className="metric-value" style={{ color: analysis.predicted_class_index === 1 ? "var(--danger)" : "var(--success)" }}>
                    {analysis.screening_label}
                  </div>
                  <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>Class: {analysis.predicted_class}</div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Model Confidence Score</div>
                  <div className="metric-value">{(analysis.confidence_score * 100).toFixed(2)}%</div>
                  <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>Softmax score (not clinical accuracy)</div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Extracted / Analysed Frames</div>
                  <div className="metric-value">
                    {extraction?.extracted_count ?? 0} / {analysis.analysed_frames}
                  </div>
                  <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>Input: {analysis.input_type}</div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Selected Valve ROI</div>
                  <div style={{ fontWeight: 700, marginTop: 4 }}>
                    ({roi?.roi_config?.center_x?.toFixed(2) ?? "0.50"}, {roi?.roi_config?.center_y?.toFixed(2) ?? "0.50"})
                  </div>
                  <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                    Mitral valve plane (user-adjustable)
                  </div>
                </div>
              </div>

              {analysis.experimental_video_summary && (
                <div className="banner banner-info">
                  <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong>Experimental Video-Level Summary:</strong> Mean predicted RHD probability ={" "}
                    {(analysis.experimental_video_summary.mean_rhd_probability * 100).toFixed(2)}% (Threshold:{" "}
                    {analysis.experimental_video_summary.threshold}).{" "}
                    <em>Status: {analysis.experimental_video_summary.aggregation_status}.</em>
                  </div>
                </div>
              )}

              <div className="grid-2">
                <div className="metric-box" style={{ background: "#ffffff" }}>
                  <div className="metric-label" style={{ marginBottom: "0.6rem" }}>
                    Frame-Level RHD Probability (%)
                  </div>
                  <div style={{ width: "100%", height: 240 }}>
                    <ResponsiveContainer>
                      <LineChart data={chartFrameData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="frame" tick={{ fontSize: 11 }} />
                        <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Line type="monotone" dataKey="prob_rhd" name="Possible RHD (%)" stroke="#0D9488" strokeWidth={2.5} dot={{ r: 3 }} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="metric-box" style={{ background: "#ffffff" }}>
                  <div className="metric-label" style={{ marginBottom: "0.6rem" }}>
                    Frame Prediction Distribution
                  </div>
                  <div style={{ width: "100%", height: 240 }}>
                    <ResponsiveContainer>
                      <BarChart data={analysis.prediction_distribution || []}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="screening_label" tick={{ fontSize: 11 }} />
                        <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Bar dataKey="count" name="Frames" fill="#0F172A" radius={[6, 6, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            </div>
          )}

          <div className="grid-3" style={{ marginTop: "1rem" }}>
            <div className="metric-box">
              <div className="metric-label">Input & Frame Coverage</div>
              <div style={{ fontSize: "0.86rem", marginTop: 4 }}>
                Input: <strong>{analysis.input_type?.toUpperCase()}</strong> | Extracted:{" "}
                <strong>{extraction?.extracted_count ?? 0}</strong> | Analysed:{" "}
                <strong>{analysis.analysed_frames}</strong>
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Self-Supervised vs RHD Status</div>
              <div style={{ fontSize: "0.86rem", marginTop: 4 }}>
                SimCLR Retrieval: <strong>{sslRetrieval?.available ? "Active (1280-D)" : "Unavailable"}</strong> |
                RHD Classifier: <strong>{analysis.model_available ? "Active" : "Disabled"}</strong>
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Research Limitations</div>
              <div style={{ fontSize: "0.82rem", color: "var(--text-muted)", marginTop: 4 }}>
                {extraction?.limitation_note || "Grad-CAM is not confirmed disease localization."}
              </div>
            </div>
          </div>

          {sslRetrieval?.available && (
            <div style={{ marginTop: "1.25rem", paddingTop: "1.1rem", borderTop: "1px solid var(--border)" }}>
              <div className="card-header" style={{ marginBottom: "0.75rem" }}>
                <h3 className="card-title" style={{ fontSize: "1rem" }}>
                  <Database size={18} color="#0D9488" /> Top 5 Similar Echocardiograms (SimCLR 1280-D Cosine Retrieval)
                </h3>
                <span className="pill pill-info">
                  Distinct Videos Only {sslRetrieval.excluded_video_id ? `• Excluded ${sslRetrieval.excluded_video_id}` : ""}
                </span>
              </div>

              <div className="banner banner-info" style={{ marginBottom: "0.9rem" }}>
                <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <strong>Self-Supervised Feature Similarity Only:</strong> {sslRetrieval.note} Click any retrieved
                  reference frame below to target Similarity Grad-CAM toward that match.
                </div>
              </div>

              <div className="frame-grid" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(185px, 1fr))" }}>
                {(sslRetrieval.matches || []).map((match) => {
                  const isSelected = sslGradcam?.reference_filename === match.reference_filename;
                  return (
                    <button
                      key={match.reference_filename}
                      type="button"
                      className={`frame-thumb ${isSelected ? "selected" : ""}`}
                      disabled={busy}
                      onClick={async () => {
                        setBusy(true);
                        setErrorMsg("");
                        try {
                          const cam = await api.sslGradcam(
                            session.analysis_id,
                            sslRetrieval.frame_position ?? 0,
                            match.reference_filename,
                            sslGradcam?.opacity ?? 0.45
                          );
                          onSslGradcamUpdated(cam);
                          const roiRes = await api.sslRoi(session.analysis_id, {
                            frame_position: sslRetrieval.frame_position ?? 0,
                            ...(sslRoi?.roi_config || {
                              center_x: 0.5,
                              center_y: 0.65,
                              width: 0.36,
                              height: 0.28,
                              mask_strength: 0.85,
                            }),
                            opacity: sslGradcam?.opacity ?? 0.45,
                          });
                          onSslRoiUpdated(roiRes);
                        } catch (err) {
                          setErrorMsg(err.message);
                        } finally {
                          setBusy(false);
                        }
                      }}
                    >
                      <img src={match.image_url} alt={`Rank ${match.rank}: ${match.reference_filename}`} />
                      <div className="frame-meta">
                        <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 700 }}>
                          <span>Rank #{match.rank}</span>
                          <span style={{ color: "var(--secondary)" }}>{match.cosine_similarity.toFixed(4)}</span>
                        </div>
                        <div className="mono" style={{ fontSize: "0.7rem", color: "var(--text-muted)", wordBreak: "break-all" }}>
                          {match.video_id}
                        </div>
                        <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>
                          {isSelected ? "Selected for Grad-CAM" : "Click to explain similarity"}
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

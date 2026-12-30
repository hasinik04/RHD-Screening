import React, { useState } from "react";
import { AlertTriangle, Film, Layers, Loader2, Play } from "lucide-react";
import { api } from "../api/client";

export default function FrameExtractionPage({
  session,
  extraction,
  selectedFrameIdx,
  onSelectFrame,
  onExtractionDone,
  onNavigate,
}) {
  const [maxFrames, setMaxFrames] = useState(20);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  if (!session) {
    return (
      <div className="card">
        <h2 className="card-title">
          <Layers size={20} color="#0D9488" /> Frame Extraction
        </h2>
        <p style={{ color: "var(--text-muted)" }}>
          No active echocardiogram session. Upload an image/video or select an EchoNet-Dynamic AVI sample first.
        </p>
        <button className="btn btn-primary" onClick={() => onNavigate("analysis")}>
          Go to Echocardiogram Analysis
        </button>
      </div>
    );
  }

  const handleExtract = async () => {
    setBusy(true);
    setErrorMsg("");
    try {
      const res = await api.extractFrames(session.analysis_id, maxFrames);
      onExtractionDone(res);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const frames = extraction?.frames || [];
  const activeFrame = frames[selectedFrameIdx] || frames[0];

  return (
    <div>
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Film size={20} color="#0D9488" /> Uniform Temporal Frame Extraction (OpenCV)
          </h2>
          <div style={{ display: "flex", gap: "0.75rem", alignItems: "center", flexWrap: "wrap" }}>
            {session.input_type === "video" && (
              <label style={{ fontSize: "0.84rem", fontWeight: 600 }}>
                Max Frames (≤ 20):{" "}
                <input
                  type="number"
                  min="1"
                  max="20"
                  value={maxFrames}
                  onChange={(e) => setMaxFrames(Math.min(20, Math.max(1, Number(e.target.value))))}
                  className="input-control"
                  style={{ width: 70, marginLeft: 6, padding: "0.35rem 0.5rem" }}
                />
              </label>
            )}
            <button className="btn btn-primary" disabled={busy} onClick={handleExtract}>
              {busy ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
              {extraction ? "Re-extract Frames" : "Extract Frames"}
            </button>
          </div>
        </div>

        {errorMsg && <div className="banner banner-danger">{errorMsg}</div>}

        <div className="banner banner-warning">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Sampling Limitation:</strong>{" "}
            {extraction?.limitation_note ||
              "Uniform temporal sampling does not guarantee coverage of all clinically relevant cardiac phases. Short videos with fewer than 20 frames extract all available frames; single images bypass video extraction."}
          </div>
        </div>

        {extraction && (
          <div className="grid-4" style={{ marginBottom: "1rem" }}>
            <div className="metric-box">
              <div className="metric-label">Input Type</div>
              <div className="metric-value">{extraction.input_type.toUpperCase()}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Total Frames Extracted</div>
              <div className="metric-value">{extraction.extracted_count}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Original Video Frames</div>
              <div className="metric-value">{extraction.total_video_frames}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Short Video Mode</div>
              <div className="metric-value">{extraction.short_video_handled ? "All Frames Extracted" : "Standard"}</div>
            </div>
          </div>
        )}

        {activeFrame && (
          <div className="grid-2" style={{ marginBottom: "1.1rem", alignItems: "center" }}>
            <img src={activeFrame.url} alt={`Frame ${activeFrame.frame_position}`} className="img-frame" />
            <div className="metric-box">
              <h3 style={{ marginTop: 0, color: "var(--primary)" }}>Selected Frame Details</h3>
              <p>
                <strong>Frame Number:</strong> #{activeFrame.frame_position} (Source Index: {activeFrame.source_frame_index})
              </p>
              <p>
                <strong>Timestamp:</strong> {activeFrame.timestamp_sec} s
              </p>
              <p>
                <strong>Dimensions:</strong> {activeFrame.width} × {activeFrame.height} px
              </p>
              <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap", marginTop: "0.8rem" }}>
                <button className="btn btn-primary" onClick={() => onNavigate("preprocessing")}>
                  Inspect Preprocessing Comparison
                </button>
                <button className="btn btn-outline" onClick={() => onNavigate("gradcam")}>
                  Inspect Grad-CAM & ROI
                </button>
              </div>
            </div>
          </div>
        )}

        {frames.length > 0 && (
          <div>
            <h3 style={{ margin: "0 0 0.65rem", fontSize: "0.95rem", color: "var(--primary)" }}>
              Extracted Frame Thumbnails ({frames.length})
            </h3>
            <div className="frame-grid">
              {frames.map((frame, idx) => (
                <button
                  key={frame.frame_position}
                  type="button"
                  className={`frame-thumb ${idx === selectedFrameIdx ? "selected" : ""}`}
                  onClick={() => onSelectFrame(idx)}
                >
                  <img src={frame.url} alt={`Frame ${frame.frame_position}`} />
                  <div className="frame-meta">
                    <div>
                      <strong>Frame {frame.frame_position}</strong> (idx {frame.source_frame_index})
                    </div>
                    <div style={{ color: "var(--text-muted)" }}>{frame.timestamp_sec} s</div>
                  </div>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

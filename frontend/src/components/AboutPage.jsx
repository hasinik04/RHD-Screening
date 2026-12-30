import React from "react";
import { BookOpen, Cpu, Database, ShieldCheck, Wrench, HeartPulse, Activity, Eye, Layers, Target, AlertTriangle } from "lucide-react";

const INTRO_TOPICS = [
  {
    title: "Rheumatic Heart Disease",
    icon: HeartPulse,
    body: "Rheumatic Heart Disease (RHD) is chronic valvular damage following acute rheumatic fever, most commonly affecting the mitral valve through leaflet thickening, commissural fusion, and regurgitation or stenosis.",
  },
  {
    title: "Echocardiography",
    icon: Activity,
    body: "Transthoracic echocardiography (including Apical Four-Chamber views) is the primary non-invasive imaging modality for inspecting mitral valve morphology and cardiac chamber function.",
  },
  {
    title: "EfficientNet-B0",
    icon: Cpu,
    body: "A compact convolutional neural network architecture using compound scaling and ImageNet transfer learning initialization for 224x224x3 echocardiogram frame classification.",
  },
  {
    title: "Explainable Artificial Intelligence",
    icon: Eye,
    body: "Provides transparent inspection of preprocessing transformations, model availability, frame-level probabilities, and gradient-based visual attributions rather than opaque black-box outputs.",
  },
  {
    title: "Grad-CAM",
    icon: Layers,
    body: "Gradient-weighted Class Activation Mapping uses actual backpropagated gradients at EfficientNet-B0's final convolutional layer to highlight spatial regions influencing the selected class score.",
  },
  {
    title: "Valve-Focused Screening",
    icon: Target,
    body: "A lightweight, user-adjustable Gaussian Region of Interest (ROI) filter lets researchers inspect Grad-CAM sensitivity around the mitral valve plane without altering model probabilities.",
  },
];

export default function AboutPage({ modelStatus, sslStatus, rhdCohortInfo }) {
  return (
    <div>
      <div className="card">
        <h2 className="card-title" style={{ marginBottom: "0.75rem" }}>
          <BookOpen size={20} color="#0D9488" /> About This Research Prototype
        </h2>
        <p style={{ marginTop: 0 }}>
          <strong>Grad-CAM Based Explainable Deep Learning for Valve-Focused Rheumatic Heart Disease Screening</strong>{" "}
          is a transparent, locally hosted medical imaging research platform built with React.js, FastAPI, PyTorch,
          Torchvision, OpenCV, Scikit-learn, and ReportLab.
        </p>

        <div className="grid-2" style={{ marginTop: "1rem" }}>
          <div className="metric-box">
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontWeight: 700, color: "var(--primary)" }}>
              <Database size={18} color="#0D9488" /> Research Datasets & Workbook Verification
            </div>
            <p style={{ fontSize: "0.86rem", color: "var(--text-muted)", marginBottom: 0 }}>
              <strong>EchoNet-Dynamic</strong> is accessed read-only for SimCLR pretraining and technical 20-frame/preprocessing
              testing (no RHD labels). For RHD experiments, <strong>440 preprocessed RHD images</strong> across{" "}
              <strong>11 subjects</strong> (grayscale &amp; Color Doppler) were extracted into 2560-D SimCLR features.{" "}
              <strong>{rhdCohortInfo?.clinical_verification_status || "Source screening labels verified: 11/11 matched."}</strong>{" "}
              (8 Positive, 3 Negative; 0 mismatches across <code className="mono">Final</code> and{" "}
              <code className="mono">WHF23-scr</code> sheets in <code className="mono">clinical_data_and_classifications.xlsx</code>).
              Note: <code className="mono">WHF23-scr</code> screening classifications are distinct from diagnostic
              classifications, and source agreement does not establish clinical diagnostic accuracy or clinical validation.
            </p>
          </div>

          <div className="metric-box">
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontWeight: 700, color: "var(--primary)" }}>
              <Cpu size={18} color="#0D9488" /> SimCLR Pretraining, Held-Out Classifiers & Explainability
            </div>
            <p style={{ fontSize: "0.86rem", color: "var(--text-muted)", marginBottom: 0 }}>
              <strong>Completed SimCLR Pretraining:</strong> Experiment 1 pretrained EfficientNet-B0 unsupervised on
              EchoNet-Dynamic frames to produce 1280-D embeddings for cosine-similarity retrieval and similarity Grad-CAM.{" "}
              <strong>Held-Out RHD Classifiers:</strong> Three patient-level held-out logistic regression classifiers
              evaluated via 3-fold cross-validation on the 11 research subjects (never run on arbitrary user uploads).{" "}
              Open-upload end-to-end screening remains disabled without a separate large RHD checkpoint at{" "}
              <code className="mono">model/weights/rhd_efficientnet_b0.pth</code>. Grad-CAM computes real gradients, while the
              Gaussian ROI mask is strictly a fixed spatial visual overlay that never alters predictions.
            </p>
          </div>

          <div className="metric-box">
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontWeight: 700, color: "var(--primary)" }}>
              <Wrench size={18} color="#0D9488" /> Preprocessing Pipeline
            </div>
            <p style={{ fontSize: "0.86rem", color: "var(--text-muted)", marginBottom: 0 }}>
              1) Median Filtering (3×3) → 2) CLAHE (clip 2.0, 8×8 grid) → 3) 224×224 resizing → 4) RGB conversion →
              5) [0, 1] pixel normalization → 6) single-pass ImageNet tensor standardization shared identically across
              SimCLR encoding, RHD cohort feature extraction (440 frames), and inference.
            </p>
          </div>

          <div className="metric-box">
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontWeight: 700, color: "var(--primary)" }}>
              <ShieldCheck size={18} color="#0D9488" /> Privacy, Clinical Scope & Current Model Status
            </div>
            <p style={{ fontSize: "0.86rem", color: "var(--text-muted)", marginBottom: 0 }}>
              All processing remains local with path-traversal protection; original DICOM files are never exposed publicly.{" "}
              SimCLR Encoder &amp; 1280-D Retrieval:{" "}
              <strong>{sslStatus?.available ? `Active (${sslStatus.reference_count} reference frames)` : "Unavailable"}</strong>.{" "}
              RHD Cohort Held-Out Classifiers (11 Subjects, 440 Images, 3-Fold CV):{" "}
              <strong>
                {rhdCohortInfo?.available
                  ? "Active for cohort subjects only (Source screening labels verified: 11/11 matched; not clinically validated)"
                  : "Unavailable"}
              </strong>.{" "}
              Standalone Open-Upload RHD Classification:{" "}
              <strong>{modelStatus?.available ? "Weights Loaded" : "Disabled (SimCLR retrieval/Grad-CAM remains active)"}</strong>.
            </p>
          </div>
        </div>
      </div>
<details className="card">
        <summary style={{ cursor: "pointer", fontWeight: 700, color: "var(--primary)", marginBottom: "1rem" }}>Core Research Foundations</summary>
        <div className="grid-3">
          {INTRO_TOPICS.map((topic) => {
            const Icon = topic.icon;
            return (
              <div key={topic.title} className="metric-box" style={{ background: "var(--surface)" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontWeight: 700, color: "var(--primary)", marginBottom: "0.45rem" }}>
                  <Icon size={18} color="#0D9488" />
                  <span>{topic.title}</span>
                </div>
                <p style={{ margin: 0, fontSize: "0.85rem", color: "var(--text-muted)" }}>{topic.body}</p>
              </div>
            );
          })}
        </div>
      </details>
      <div className="banner banner-warning">
        <ShieldCheck size={20} style={{ flexShrink: 0 }} />
        <div>
          <strong>Academic Research Disclaimer:</strong>{" "}
          This application is an experimental AI research
          prototype for academic purposes. It is not intended
          for clinical diagnosis and must not replace
          professional clinical evaluation.
        </div>
      </div>
    </div>
  );
}



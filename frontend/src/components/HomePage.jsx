import React, { useState } from "react";
import {
  Activity,

  ArrowRight,
  Cpu,

  FileText,
  Film,
  HeartPulse,
  Layers,
  ShieldAlert,
  Sliders,
  Target,
} from "lucide-react";

const WORKFLOW_STEPS = [
  {
    id: 1,
    title: "Input & Validation",
    nav: "analysis",
    icon: Film,
    detail:
      "Upload a de-identified echocardiogram image (JPG/PNG) or video (MP4/AVI), or select an EchoNet-Dynamic AVI sample for technical testing.",
  },
  {
    id: 2,
    title: "Frame Extraction",
    nav: "frames",
    icon: Layers,
    detail:
      "For video inputs, OpenCV extracts up to 20 unique frames using uniform temporal sampling. Single images bypass video frame extraction.",
  },
  {
    id: 3,
    title: "Preprocessing",
    nav: "preprocessing",
    icon: Sliders,
    detail:
      "Applies Median Filtering (3x3), CLAHE contrast enhancement, 224x224 resizing, RGB conversion, and model-compatible normalization.",
  },
  {
    id: 4,
    title: "SimCLR & Cohort Models",
    nav: "analysis",
    icon: Cpu,
    detail:
      "SimCLR EfficientNet-B0 encoder is active for 1280-D similarity retrieval; open-upload RHD classification is disabled, while 11 verified RHD cohort subjects (3-fold CV) use held-out logistic regression.",
  },
  {
    id: 5,
    title: "Grad-CAM & ROI",
    nav: "gradcam",
    icon: Target,
    detail:
      "Computes genuine Grad-CAM gradients from the final convolutional layer and applies an adjustable mitral-valve Gaussian ROI soft mask.",
  },
  {
    id: 6,
    title: "PDF Report",
    nav: "report",
    icon: FileText,
    detail:
      "Exports a structured ReportLab PDF screening or technical processing report with visualizations, limitations, and research disclaimer.",
  },
];



export default function HomePage({ health, modelStatus, sslStatus, rhdCohortInfo, onNavigate }) {
  const [activeStep, setActiveStep] = useState(WORKFLOW_STEPS[0]);

  return (
    <div>
      <div className="card hero-card">
        <div className="pill pill-info" style={{ background: "rgba(255,255,255,0.12)", color: "#e2e8f0", borderColor: "rgba(255,255,255,0.2)" }}>
          <HeartPulse size={14} /> Medical Imaging Research Prototype
        </div>
        <h1 className="hero-title">
          Grad-CAM Based Explainable Deep Learning for Valve-Focused Rheumatic Heart Disease Screening
        </h1>
        <p className="hero-subtitle">
          A full-stack research platform combining OpenCV temporal frame sampling, transparent image preprocessing
          comparison, EfficientNet-B0 screening, gradient-based Grad-CAM explainability, adjustable mitral-valve ROI
          visualization, and downloadable ReportLab PDF reports.
        </p>
        <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", alignItems: "center" }}>
          <button className="btn btn-primary" onClick={() => onNavigate("analysis")}>
            Start Analysis <ArrowRight size={17} />
          </button>
        </div>
      </div>

      

      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Activity size={19} color="#0D9488" /> Interactive System Workflow
          </h2>
          <span style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
            Select any stage to explore its functionality.
          </span>
        </div>

        <div className="workflow-strip" style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: "0.75rem" }}>
          {WORKFLOW_STEPS.map((step) => {
            const Icon = step.icon;
            const isActive = activeStep.id === step.id;
            return (
              <button
                key={step.id}
                type="button"
                className={`workflow-node ${isActive ? "active" : ""}`}
                onClick={() => setActiveStep(step)}
              >
                <div style={{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: "0.75rem", fontWeight: 600, fontSize: "0.9rem", color: "var(--primary)", textAlign: "center", minHeight: "80px" }}>
                  <Icon size={28} color="#0D9488" />
                  <span>{step.title}</span>
                </div>
                
              </button>
            );
          })}
        </div>

        <div
          style={{
            marginTop: "1rem",
            padding: "0.95rem 1.1rem",
            background: "var(--surface-muted)",
            borderRadius: "10px",
            border: "1px solid var(--border-subtle)",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: "1rem",
            flexWrap: "wrap",
          }}
        >
          <div>
            <strong style={{ color: "var(--primary)" }}>{activeStep.title}:</strong>{" "}
            <span style={{ fontSize: "0.9rem" }}>{activeStep.detail}</span>
          </div>
          <button className="btn btn-outline" onClick={() => onNavigate(activeStep.nav)}>
            Open Module <ArrowRight size={15} />
          </button>
        </div>
      </div>

      
    </div>
  );
}









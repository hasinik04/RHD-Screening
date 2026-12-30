import React, { useEffect, useState } from "react";
import {
  Activity,
  BookOpen,
  Eye,
  FileText,
  Film,
  FlaskConical,
  HeartPulse,
  Home,
  Menu,
  Sliders,
  X,
} from "lucide-react";
import { api } from "./api/client";
import HomePage from "./components/HomePage";
import AnalysisPage from "./components/AnalysisPage";
import FrameExtractionPage from "./components/FrameExtractionPage";
import PreprocessingComparisonPage from "./components/PreprocessingComparisonPage";
import GradCAMRoiPage from "./components/GradCAMRoiPage";
import ScreeningReportPage from "./components/ScreeningReportPage";
import ResearchResultsPage from "./components/ResearchResultsPage";
import AboutPage from "./components/AboutPage";
import ProfileMenu from "./components/ProfileMenu";

const NAV_ITEMS = [
  { id: "home", label: "Home", icon: Home },
  { id: "analysis", label: "Echocardiogram Analysis", icon: Activity },
  { id: "frames", label: "Frame Extraction", icon: Film },
  { id: "preprocessing", label: "Preprocessing Comparison", icon: Sliders },
  { id: "gradcam", label: "Grad-CAM Explainability", icon: Eye },
  { id: "research", label: "Research Results", icon: FlaskConical },
  { id: "report", label: "Screening Report", icon: FileText },
  { id: "about", label: "About Project", icon: BookOpen },
];

const RESTORE_KEY = "rhd_workspace";

function readWorkspace(user) {
  try {
    const saved = JSON.parse(
      sessionStorage.getItem(RESTORE_KEY) || "null"
    );

    if (
      saved?.ownerId === user.id &&
      saved?.ownerEmail === user.email &&
      saved?.token === sessionStorage.getItem("rhd_token")
    ) {
      return saved;
    }
  } catch {
    // Ignore invalid saved navigation data.
  }

  return {};
}

export default function App({ user, onLogout }) {
  const [savedWorkspace] = useState(() => readWorkspace(user));
  const [restoring, setRestoring] = useState(true);
  const [restoreError, setRestoreError] = useState("");
  const [restoreAttempt, setRestoreAttempt] = useState(0);
  const [activeNav, setActiveNav] = useState(
    () => NAV_ITEMS.some(item => item.id === savedWorkspace.activeNav)
      ? savedWorkspace.activeNav
      : "home"
  );
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [health, setHealth] = useState(null);
  const [modelStatus, setModelStatus] = useState(null);
  const [sslStatus, setSslStatus] = useState(null);
  const [rhdCohortInfo, setRhdCohortInfo] = useState(null);
  const [selectedRhdSubject, setSelectedRhdSubject] = useState(null);
  const [rhdSubjectReport, setRhdSubjectReport] = useState(null);
  const [threshold, setThreshold] = useState(0.5);

  const [session, setSession] = useState(null);
  const [extraction, setExtraction] = useState(null);
  const [preprocessing, setPreprocessing] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [gradcam, setGradcam] = useState(null);
  const [roi, setRoi] = useState(null);
  const [sslRetrieval, setSslRetrieval] = useState(null);
  const [sslGradcam, setSslGradcam] = useState(null);
  const [sslRoi, setSslRoi] = useState(null);
  const [report, setReport] = useState(null);
  const [selectedFrameIdx, setSelectedFrameIdx] = useState(
    () => Math.max(0, Number(savedWorkspace.selectedFrameIdx) || 0)
  );

  useEffect(() => {
    let active = true;

    async function restoreWorkspace() {
      setRestoring(true);
      setRestoreError("");

      try {
        if (savedWorkspace.analysisId) {
          try {
            const data = await api.restoreAnalysis(
              savedWorkspace.analysisId
            );

            if (!active) return;

            setSession(data.session);
            setExtraction(data.extraction);
            setPreprocessing(data.preprocessing);
            setAnalysis(data.analysis);
            setGradcam(data.gradcam);
            setRoi(data.roi);
            setSslRetrieval(data.sslRetrieval);
            setSslGradcam(data.sslGradcam);
            setSslRoi(data.sslRoi);
            setReport(data.report);

            const count = data.extraction?.frames?.length || 1;

            setSelectedFrameIdx(
              Math.min(
                Math.max(0, Number(savedWorkspace.selectedFrameIdx) || 0),
                count - 1
              )
            );
          } catch (err) {
            if (err.status !== 404) throw err;

            if (active) {
              setSession(null);
              setRestoreError(
                "The previous analysis is no longer available. Please start a new analysis."
              );
            }
          }
        }

        if (savedWorkspace.subjectId) {
          try {
            const subject = await api.getRhdSubjectDetail(
              savedWorkspace.subjectId
            );

            if (!active) return;

            setSelectedRhdSubject(subject);

            try {
              const savedReport = await api.restoreRhdSubjectReport(
                savedWorkspace.subjectId
              );

              if (active) setRhdSubjectReport(savedReport);
            } catch (err) {
              if (err.status !== 404) throw err;
              if (active) setRhdSubjectReport(null);
            }
          } catch (err) {
            if (err.status !== 404) throw err;
          }
        }

        if (active) setRestoring(false);
      } catch {
        if (active) {
          setRestoreError(
            "Unable to restore your workspace. Check the server connection and retry."
          );
        }
      }
    }

    restoreWorkspace();

    return () => {
      active = false;
    };
  }, [savedWorkspace, restoreAttempt]);

  useEffect(() => {
    if (restoring) return;

    try {
      sessionStorage.setItem(
        RESTORE_KEY,
        JSON.stringify({
          ownerId: user.id,
          ownerEmail: user.email,
          token: sessionStorage.getItem("rhd_token"),
          activeNav,
          analysisId: session?.analysis_id || null,
          subjectId: selectedRhdSubject?.subject_id || null,
          selectedFrameIdx
        })
      );
    } catch {
      // Storage unavailable: keep the current workspace active.
    }
  }, [
    restoring,
    user.id,
    user.email,
    activeNav,
    session,
    selectedRhdSubject,
    selectedFrameIdx
  ]);

  const refreshSystemStatus = async () => {
    try {
      const [h, m, s, r] = await Promise.all([
        api.getHealth(),
        api.getModelStatus(),
        api.getSslStatus().catch(() => null),
        api.getRhdResearchSubjects().catch(() => null),
      ]);
      setHealth(h);
      setModelStatus(m);
      setSslStatus(s);
      setRhdCohortInfo(r);
    } catch {
      setHealth({ status: "offline" });
    }
  };

  useEffect(() => {
    refreshSystemStatus();
  }, []);

  const handleSessionCreated = async (newSession) => {
    if (session?.analysis_id && session.analysis_id !== newSession.analysis_id) {
      api.deleteAnalysis(session.analysis_id).catch(() => {});
    }
    setSession(newSession);
    setExtraction(null);
    setPreprocessing(null);
    setAnalysis(null);
    setGradcam(null);
    setRoi(null);
    setSslRetrieval(null);
    setSslGradcam(null);
    setSslRoi(null);
    setReport(null);
    setSelectedFrameIdx(0);
  };

  const handlePipelineComplete = (bundle) => {
    setExtraction(bundle.extraction);
    setPreprocessing(bundle.preprocessing);
    setAnalysis(bundle.analysis);
    setGradcam(bundle.gradcam);
    setRoi(bundle.roi);
    setSslRetrieval(bundle.sslRetrieval || null);
    setSslGradcam(bundle.sslGradcam || null);
    setSslRoi(bundle.sslRoi || null);
    setReport(null);
    setSelectedFrameIdx(0);
  };

  const handleResetAll = async () => {
    if (session?.analysis_id) {
      await api.deleteAnalysis(session.analysis_id).catch(() => {});
    }
    setSession(null);
    setSelectedRhdSubject(null);
    setRhdSubjectReport(null);
    setRestoreError("");
    setExtraction(null);
    setPreprocessing(null);
    setAnalysis(null);
    setGradcam(null);
    setRoi(null);
    setSslRetrieval(null);
    setSslGradcam(null);
    setSslRoi(null);
    setReport(null);
    setSelectedFrameIdx(0);
    setActiveNav("analysis");
  };

  const navigate = (navId) => {
    setActiveNav(navId);
    setMobileMenuOpen(false);
  };

  if (restoring) {
    return (
      <div style={{
        minHeight: "100vh",
        display: "grid",
        placeItems: "center",
        padding: "24px"
      }}>
        <div className="card" style={{ textAlign: "center" }}>
          <p>{restoreError || "Restoring your analysis workspace..."}</p>
          {restoreError && (
            <button
              className="btn btn-primary"
              onClick={() => setRestoreAttempt(value => value + 1)}
            >
              Retry restoration
            </button>
          )}
          <button className="btn btn-outline" onClick={onLogout}>
            Logout
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileMenuOpen ? "open" : ""}`}>
        <div className="brand-box">
          <div className="brand-icon">
            <HeartPulse size={22} />
          </div>
          <div>
            <div className="brand-title">RHD Screening AI</div>
            <div className="brand-sub">Research Prototype • SimCLR + Grad-CAM</div>
          </div>
          <button
            className="mobile-menu-btn"
            style={{ marginLeft: "auto", background: "transparent", color: "#fff", borderColor: "rgba(255,255,255,0.2)" }}
            onClick={() => setMobileMenuOpen(false)}
          >
            <X size={18} />
          </button>
        </div>

        <nav className="nav-list">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                type="button"
                className={`nav-item ${activeNav === item.id ? "active" : ""}`}
                onClick={() => navigate(item.id)}
              >
                <Icon size={18} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div>
            Active Input:{" "}
            <strong style={{ color: "#e2e8f0" }}>
              {session ? session.file_name : selectedRhdSubject ? `Subject ${selectedRhdSubject.subject_id}` : "None"}
            </strong>
          </div>
          <div style={{ marginTop: 4 }}>For Research Use Only • Not for Clinical Diagnosis</div>
        </div>
        <ProfileMenu user={user} onLogout={onLogout} />
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button className="mobile-menu-btn" onClick={() => setMobileMenuOpen(true)}>
              <Menu size={20} />
            </button>
            <span style={{ fontWeight: 700, color: "var(--primary)", fontSize: "0.96rem" }}>
              {NAV_ITEMS.find((n) => n.id === activeNav)?.label}
            </span>
          </div>

          <div className="status-pills">
            <span className={`pill ${health?.status === "ok" ? "pill-success" : "pill-warning"}`}>
              API: {health?.status === "ok" ? "Connected" : "Checking"}
            </span>
            <span className={`pill ${sslStatus?.available ? "pill-info" : "pill-warning"}`}>
              SimCLR Encoder: {sslStatus?.available ? `Active (${sslStatus.reference_count} Refs)` : "Unavailable"}
            </span>
            <span className={`pill ${rhdCohortInfo?.available ? "pill-info" : "pill-warning"}`}>
              RHD Cohort: {rhdCohortInfo?.available ? `${rhdCohortInfo.cohort_size} Subjects (11/11 Verified)` : "Unavailable"}
            </span>
            <span className={`pill ${modelStatus?.available ? "pill-success" : rhdCohortInfo?.available ? "pill-info" : "pill-warning"}`}>
              RHD Screening: {modelStatus?.available ? "Weights Loaded" : rhdCohortInfo?.available ? "Research Cohort Only" : "Unavailable"}
            </span>
          </div>
        </header>

        <main className="content-wrap">
          {restoreError && (
            <div className="banner banner-warning">
              {restoreError}
              <button
                className="btn btn-outline"
                onClick={() => setRestoreError("")}
              >
                Dismiss
              </button>
            </div>
          )}
          {activeNav === "home" && (
            <HomePage
              health={health}
              modelStatus={modelStatus}
              sslStatus={sslStatus}
              rhdCohortInfo={rhdCohortInfo}
              onNavigate={navigate}
            />
          )}
          {activeNav === "analysis" && (
            <AnalysisPage
              session={session}
              extraction={extraction}
              preprocessing={preprocessing}
              analysis={analysis}
              gradcam={gradcam}
              roi={roi}
              sslRetrieval={sslRetrieval}
              sslGradcam={sslGradcam}
              sslRoi={sslRoi}
              modelStatus={modelStatus}
              rhdCohortInfo={rhdCohortInfo}
              selectedRhdSubject={selectedRhdSubject}
              onSelectRhdSubject={(subj) => {
                setSelectedRhdSubject(subj);
                setRhdSubjectReport(null);
              }}
              rhdSubjectReport={rhdSubjectReport}
              onRhdSubjectReportGenerated={setRhdSubjectReport}
              threshold={threshold}
              setThreshold={setThreshold}
              onSessionCreated={handleSessionCreated}
              onPipelineComplete={handlePipelineComplete}
              onSslRetrievalUpdated={setSslRetrieval}
              onSslGradcamUpdated={setSslGradcam}
              onSslRoiUpdated={setSslRoi}
              onNavigate={navigate}
            />
          )}
          {activeNav === "frames" && (
            <FrameExtractionPage
              session={session}
              extraction={extraction}
              selectedFrameIdx={selectedFrameIdx}
              onSelectFrame={setSelectedFrameIdx}
              onExtractionDone={(res) => {
                setExtraction(res);
                setSelectedFrameIdx(0);
              }}
              onNavigate={navigate}
            />
          )}
          {activeNav === "preprocessing" && (
            <PreprocessingComparisonPage
              session={session}
              preprocessing={preprocessing}
              selectedFrameIdx={selectedFrameIdx}
              onSelectFrame={setSelectedFrameIdx}
              onPreprocessingDone={setPreprocessing}
              onNavigate={navigate}
            />
          )}
          {activeNav === "gradcam" && (
            <GradCAMRoiPage
              session={session}
              extraction={extraction}
              preprocessing={preprocessing}
              gradcam={gradcam}
              roi={roi}
              sslRetrieval={sslRetrieval}
              sslGradcam={sslGradcam}
              sslRoi={sslRoi}
              rhdCohortInfo={rhdCohortInfo}
              selectedRhdSubject={selectedRhdSubject}
              onSelectRhdSubject={(subj) => {
                setSelectedRhdSubject(subj);
                setRhdSubjectReport(null);
              }}
              selectedFrameIdx={selectedFrameIdx}
              onSelectFrame={setSelectedFrameIdx}
              onGradcamDone={setGradcam}
              onRoiDone={setRoi}
              onSslRetrievalDone={setSslRetrieval}
              onSslGradcamDone={setSslGradcam}
              onSslRoiDone={setSslRoi}
              onNavigate={navigate}
            />
          )}
          {activeNav === "research" && <ResearchResultsPage />}
          {activeNav === "report" && (
            <ScreeningReportPage
              session={session}
              extraction={extraction}
              preprocessing={preprocessing}
              analysis={analysis}
              gradcam={gradcam}
              roi={roi}
              sslRetrieval={sslRetrieval}
              sslGradcam={sslGradcam}
              sslRoi={sslRoi}
              selectedRhdSubject={selectedRhdSubject}
              rhdSubjectReport={rhdSubjectReport}
              onRhdSubjectReportGenerated={setRhdSubjectReport}
              report={report}
              selectedFrameIdx={selectedFrameIdx}
              onReportGenerated={setReport}
              onResetAll={handleResetAll}
              onNavigate={navigate}
            />
          )}
          {activeNav === "about" && (
            <AboutPage modelStatus={modelStatus} sslStatus={sslStatus} rhdCohortInfo={rhdCohortInfo} />
          )}
        </main>
      </div>
    </div>
  );
}




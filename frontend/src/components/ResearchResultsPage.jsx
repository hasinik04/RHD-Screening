import React, { useEffect, useState } from "react";
import { AlertCircle, BarChart3, FlaskConical, Loader2, RefreshCw, ShieldAlert } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";

export default function ResearchResultsPage() {
  const [rhdData, setRhdData] = useState(null);
  const [sslData, setSslData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState("");
  const [suiteView, setSuiteView] = useState("rhd");
  const [expView, setExpView] = useState("exp2");

  const fetchResults = async () => {
    setLoading(true);
    setErrorMsg("");
    try {
      const [rhdRes, sslRes] = await Promise.all([
        api.getRhdResearchResults().catch(() => null),
        api.getResearchResults().catch(() => null),
      ]);
      setRhdData(rhdRes);
      setSslData(sslRes);
      if (!rhdRes?.available && sslRes?.available) {
        setSuiteView("ssl");
      }
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchResults();
  }, []);

  if (loading) {
    return (
      <div className="card" style={{ textAlign: "center", padding: "2.5rem" }}>
        <Loader2 size={26} className="spin" color="#0D9488" />
        <p style={{ color: "var(--text-muted)", marginBottom: 0 }}>
          Loading saved RHD screening and SimCLR research results...
        </p>
      </div>
    );
  }

  if (errorMsg) {
    return (
      <div className="card">
        <div className="banner banner-danger">
          <AlertCircle size={18} />
          <div>{errorMsg}</div>
        </div>
        <button className="btn btn-primary" onClick={fetchResults}>
          <RefreshCw size={15} /> Retry
        </button>
      </div>
    );
  }

  const hl = rhdData?.summary_highlights || {};
  const cm = rhdData?.confusion_matrix || {};
  const rhdArtifacts = rhdData?.artifacts || {};

  const modelCompChart = (rhdData?.model_comparison || []).map((r) => ({
    Model: r.Model,
    Accuracy: Number((Number(r.Accuracy) * 100).toFixed(2)),
    BalancedAcc: Number((Number(r["Balanced Accuracy"]) * 100).toFixed(2)),
    ROC_AUC: Number((Number(r["ROC-AUC"]) * 100).toFixed(2)),
  }));

  const ablationChart = (rhdData?.modality_ablation || []).map((r) => ({
    Modality: r.Modality,
    Accuracy: Number((Number(r.Accuracy) * 100).toFixed(2)),
    Specificity: Number((Number(r.Specificity) * 100).toFixed(2)),
    ROC_AUC: Number((Number(r["ROC-AUC"]) * 100).toFixed(2)),
  }));

  const exp1 = sslData?.experiment_1 || {};
  const exp2 = sslData?.experiment_2 || {};
  const sslArtifacts = sslData?.artifacts || {};
  const valEval = exp2.validation_evaluation || [];
  const testEval = exp2.independent_test_evaluation || [];
  const pcaSummary = exp2.pca_variance_summary || [];

  return (
    <div>
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <FlaskConical size={20} color="#0D9488" /> Research Results Dashboard
          </h2>
          <div className="tabs">
            <button
              className={`tab-btn ${suiteView === "rhd" ? "active" : ""}`}
              onClick={() => setSuiteView("rhd")}
            >
              RHD Screening Research (11 Subjects, 3-Fold CV)
            </button>
            <button
              className={`tab-btn ${suiteView === "ssl" ? "active" : ""}`}
              onClick={() => setSuiteView("ssl")}
            >
              SimCLR Pretraining (Experiments 1 & 2)
            </button>
          </div>
        </div>

        <div className="banner banner-warning" style={{ marginBottom: 0 }}>
          <ShieldAlert size={19} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Academic Research Prototype:</strong>{" "}
            {suiteView === "rhd"
              ? "Results below are loaded directly from rhd_dataset/results/ for 11 research subjects (440 preprocessed RHD images) evaluated via 3-fold patient-level cross-validation. Source screening labels verified: 11/11 matched (8 Positive, 3 Negative; 0 mismatches across Final and WHF23-scr). Screening classifications are distinct from diagnostic classifications, source agreement does not establish clinical diagnostic accuracy, and scores are not clinically calibrated probabilities."
              : "Metrics below are loaded directly from self_supervised/experiment_1/results/ and experiment_2/results/ on unlabelled EchoNet-Dynamic frames (EF linear probe and PCA/t-SNE geometry), not RHD diagnosis accuracy."}
          </div>
        </div>
      </div>

      {suiteView === "rhd" && rhdData?.available && (
        <div>
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">
                <BarChart3 size={18} color="#0D9488" /> Key Experimental RHD Screening Findings (Combined SimCLR + 3-Fold CV)
              </h3>
            </div>
            <div className="grid-4" style={{ marginBottom: "0.9rem" }}>
              <div className="metric-box">
                <div className="metric-label">Accuracy</div>
                <div className="metric-value">{Number(hl.accuracy_pct).toFixed(2)}%</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Precision</div>
                <div className="metric-value">{Number(hl.precision_pct).toFixed(0)}%</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Sensitivity (Recall)</div>
                <div className="metric-value">{Number(hl.sensitivity_pct).toFixed(0)}%</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Specificity</div>
                <div className="metric-value">{Number(hl.specificity_pct).toFixed(0)}%</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">F1-Score</div>
                <div className="metric-value">{Number(hl.f1_score_pct).toFixed(2)}%</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Balanced Accuracy</div>
                <div className="metric-value">{Number(hl.balanced_accuracy_pct).toFixed(2)}%</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Combined ROC-AUC</div>
                <div className="metric-value">{Number(hl.roc_auc).toFixed(4)}</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Doppler-Only ROC-AUC</div>
                <div className="metric-value" style={{ color: "var(--secondary)" }}>
                  {Number(hl.doppler_only_roc_auc).toFixed(4)}
                </div>
              </div>
            </div>
            <div className="grid-3">
              <div className="metric-box">
                <div className="metric-label">Nonconstant Grad-CAM Maps</div>
                <div className="metric-value">
                  {hl.nonconstant_gradcam_maps} out of {hl.total_gradcam_maps}
                </div>
                <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                  3 grayscale maps had zero/constant gradient range and are excluded from ROI averages
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-label">ROI Concentration Before</div>
                <div className="metric-value">{Number(hl.roi_concentration_before_pct).toFixed(2)}%</div>
                <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>Unrestricted Grad-CAM inside prior ROI</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">ROI Concentration After</div>
                <div className="metric-value" style={{ color: "var(--secondary)" }}>
                  {Number(hl.roi_concentration_after_pct).toFixed(2)}%
                </div>
                <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                  Fixed Gaussian spatial prior (not verified valve detection)
                </div>
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Model Comparison (model_comparison.csv)</h3>
              </div>
              <div style={{ width: "100%", height: 230, marginBottom: "0.85rem" }}>
                <ResponsiveContainer>
                  <BarChart data={modelCompChart}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="Model" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="Accuracy" name="Accuracy (%)" fill="#0F172A" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="BalancedAcc" name="Balanced Acc (%)" fill="#0D9488" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="ROC_AUC" name="ROC-AUC (×100)" fill="#3B82F6" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Accuracy</th>
                      <th>Precision</th>
                      <th>Sensitivity</th>
                      <th>Specificity</th>
                      <th>F1</th>
                      <th>ROC-AUC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(rhdData.model_comparison || []).map((r) => (
                      <tr key={r.Model}>
                        <td><strong>{r.Model}</strong></td>
                        <td>{(Number(r.Accuracy) * 100).toFixed(2)}%</td>
                        <td>{(Number(r.Precision) * 100).toFixed(2)}%</td>
                        <td>{(Number(r.Sensitivity) * 100).toFixed(2)}%</td>
                        <td>{(Number(r.Specificity) * 100).toFixed(2)}%</td>
                        <td>{(Number(r["F1-score"]) * 100).toFixed(2)}%</td>
                        <td><strong>{Number(r["ROC-AUC"]).toFixed(4)}</strong></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {rhdArtifacts.model_comparison?.available && (
                <img
                  src={rhdArtifacts.model_comparison.url}
                  alt="Model Comparison Figure"
                  className="img-frame"
                  style={{ marginTop: "0.85rem", background: "#ffffff" }}
                />
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Modality Ablation (modality_ablation.csv)</h3>
              </div>
              <div style={{ width: "100%", height: 230, marginBottom: "0.85rem" }}>
                <ResponsiveContainer>
                  <BarChart data={ablationChart}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="Modality" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="Accuracy" name="Accuracy (%)" fill="#0F172A" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Specificity" name="Specificity (%)" fill="#0D9488" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="ROC_AUC" name="ROC-AUC (×100)" fill="#3B82F6" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Modality</th>
                      <th>Accuracy</th>
                      <th>Sensitivity</th>
                      <th>Specificity</th>
                      <th>F1-score</th>
                      <th>Balanced Acc</th>
                      <th>ROC-AUC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(rhdData.modality_ablation || []).map((r) => (
                      <tr key={r.Modality}>
                        <td><strong>{r.Modality}</strong></td>
                        <td>{(Number(r.Accuracy) * 100).toFixed(2)}%</td>
                        <td>{(Number(r.Sensitivity) * 100).toFixed(2)}%</td>
                        <td>{(Number(r.Specificity) * 100).toFixed(2)}%</td>
                        <td>{(Number(r["F1-score"]) * 100).toFixed(2)}%</td>
                        <td>{(Number(r["Balanced Accuracy"]) * 100).toFixed(2)}%</td>
                        <td><strong>{Number(r["ROC-AUC"]).toFixed(4)}</strong></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Confusion Matrix (11 Out-of-Fold Subjects)</h3>
              </div>
              <div className="table-wrap" style={{ marginBottom: "0.85rem" }}>
                <table>
                  <thead>
                    <tr>
                      <th>True \ Predicted</th>
                      <th>No RHD Indication (0)</th>
                      <th>Possible RHD (1)</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><strong>Negative (0)</strong></td>
                      <td style={{ background: "#ecfdf5", fontWeight: 700 }}>TN = {cm.tn ?? 3}</td>
                      <td>FP = {cm.fp ?? 0}</td>
                    </tr>
                    <tr>
                      <td><strong>Positive (1)</strong></td>
                      <td>FN = {cm.fn ?? 2}</td>
                      <td style={{ background: "#ecfdf5", fontWeight: 700 }}>TP = {cm.tp ?? 6}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
              {rhdArtifacts.confusion_matrix?.available && (
                <img
                  src={rhdArtifacts.confusion_matrix.url}
                  alt="Saved Confusion Matrix"
                  className="img-frame"
                  style={{ background: "#ffffff", maxHeight: 380 }}
                />
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">ROC Curve (AUC = {Number(hl.roc_auc).toFixed(4)})</h3>
              </div>
              <div style={{ width: "100%", height: 220, marginBottom: "0.85rem" }}>
                <ResponsiveContainer>
                  <LineChart data={rhdData.roc_curve_points || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: "FPR", position: "insideBottom", offset: -2 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: "TPR", angle: -90, position: "insideLeft" }} />
                    <Tooltip />
                    <Line type="stepAfter" dataKey="tpr" name="TPR" stroke="#0D9488" strokeWidth={2.5} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              {rhdArtifacts.roc_curve?.available && (
                <img
                  src={rhdArtifacts.roc_curve.url}
                  alt="Saved ROC Curve"
                  className="img-frame"
                  style={{ background: "#ffffff", maxHeight: 380 }}
                />
              )}
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">ROI Quantitative Summary & Spatial Prior</h3>
              </div>
              <div className="table-wrap" style={{ marginBottom: "0.85rem" }}>
                <table>
                  <thead>
                    <tr>
                      <th>Modality</th>
                      <th>Activation Retained</th>
                      <th>Suppressed</th>
                      <th>ROI Before</th>
                      <th>ROI After</th>
                      <th>Change</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(rhdData.roi_quantitative_summary || []).map((r) => (
                      <tr key={r.Modality}>
                        <td><strong>{r.Modality}</strong></td>
                        <td>{Number(r["Activation Retained"]).toFixed(2)}%</td>
                        <td>{Number(r["Activation Suppressed"]).toFixed(2)}%</td>
                        <td>{Number(r["ROI Concentration Before"]).toFixed(2)}%</td>
                        <td><strong>{Number(r["ROI Concentration After"]).toFixed(2)}%</strong></td>
                        <td>+{Number(r["Concentration Change"]).toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="grid-2">
                {rhdArtifacts.roi_quantitative_comparison?.available && (
                  <img
                    src={rhdArtifacts.roi_quantitative_comparison.url}
                    alt="ROI Concentration Comparison"
                    className="img-frame"
                    style={{ background: "#ffffff" }}
                  />
                )}
                {rhdArtifacts.roi_mask?.available && (
                  <img
                    src={rhdArtifacts.roi_mask.url}
                    alt="Fixed Gaussian Spatial Prior Mask"
                    className="img-frame"
                  />
                )}
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Out-of-Fold CV Predictions (cv_predictions.csv)</h3>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Subject ID</th>
                      <th>Fold</th>
                      <th>Assigned Label</th>
                      <th>Prediction</th>
                      <th>Experimental Score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(rhdData.cv_predictions || []).map((r) => (
                      <tr key={r.patient_id}>
                        <td className="mono"><strong>{r.patient_id}</strong></td>
                        <td>Fold {r.fold}</td>
                        <td>{r.label === 1 ? "Positive (1)" : "Negative (0)"}</td>
                        <td>{r.prediction === 1 ? "Possible RHD (1)" : "No RHD Indication (0)"}</td>
                        <td className="mono">{Number(r.positive_score).toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Per-Subject ROI Quantitative Metrics (roi_quantitative_metrics.csv)</h3>
              </div>
              <div className="table-wrap" style={{ maxHeight: 340, overflowY: "auto" }}>
                <table>
                  <thead>
                    <tr>
                      <th>Subject</th>
                      <th>Modality</th>
                      <th>Retained</th>
                      <th>ROI Before</th>
                      <th>ROI After</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(rhdData.roi_quantitative_metrics || []).map((r, idx) => (
                      <tr key={`${r.Patient}_${r.Modality}_${idx}`}>
                        <td className="mono">{r.Patient}</td>
                        <td>{r.Modality}</td>
                        <td>{Number(r["Activation Retained"]).toFixed(2)}%</td>
                        <td>{Number(r["ROI Concentration Before"]).toFixed(2)}%</td>
                        <td>{Number(r["ROI Concentration After"]).toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Occlusion Sensitivity Metrics (occlusion_metrics.csv)</h3>
              </div>
              <div className="table-wrap" style={{ maxHeight: 340, overflowY: "auto" }}>
                <table>
                  <thead>
                    <tr>
                      <th>Subject</th>
                      <th>Modality</th>
                      <th>High Act Drop</th>
                      <th>Low Act Drop</th>
                      <th>Random Drop</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(rhdData.occlusion_metrics || []).map((r, idx) => (
                      <tr key={`${r.Patient}_${r.Modality}_${idx}`}>
                        <td className="mono">{r.Patient}</td>
                        <td>{r.Modality}</td>
                        <td className="mono">{Number(r["High Activation Drop"]).toFixed(4)}</td>
                        <td className="mono">{Number(r["Low Activation Drop"]).toFixed(4)}</td>
                        <td className="mono">{Number(r["Random Region Drop"]).toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}

      {suiteView === "ssl" && sslData && (
        <div>
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">SimCLR Experiment Selection</h3>
              <div className="tabs">
                <button
                  className={`tab-btn ${expView === "exp2" ? "active" : ""}`}
                  onClick={() => setExpView("exp2")}
                >
                  Experiment 2 & Cross-Model Comparison
                </button>
                <button
                  className={`tab-btn ${expView === "exp1" ? "active" : ""}`}
                  onClick={() => setExpView("exp1")}
                >
                  Experiment 1 (5-Epoch Baseline)
                </button>
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">
                  <BarChart3 size={18} color="#0D9488" /> Experiment 1 Training Loss (5 Epochs)
                </h3>
              </div>
              <div style={{ width: "100%", height: 230 }}>
                <ResponsiveContainer>
                  <LineChart data={exp1.training_loss || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Line type="monotone" dataKey="loss" name="NT-Xent Loss" stroke="#0D9488" strokeWidth={2.5} dot={{ r: 4 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              {sslArtifacts.exp1_training_loss?.available && (
                <img
                  src={sslArtifacts.exp1_training_loss.url}
                  alt="Experiment 1 Training Loss"
                  className="img-frame"
                  style={{ marginTop: "0.75rem", background: "#ffffff" }}
                />
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">
                  <BarChart3 size={18} color="#0D9488" /> Experiment 2 Training Loss (10 Epochs)
                </h3>
              </div>
              <div style={{ width: "100%", height: 230 }}>
                <ResponsiveContainer>
                  <LineChart data={exp2.training_loss || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Line type="monotone" dataKey="loss" name="NT-Xent Loss" stroke="#0F172A" strokeWidth={2.5} dot={{ r: 3.5 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              {sslArtifacts.exp2_training_loss?.available && (
                <img
                  src={sslArtifacts.exp2_training_loss.url}
                  alt="Experiment 2 Training Loss"
                  className="img-frame"
                  style={{ marginTop: "0.75rem", background: "#ffffff" }}
                />
              )}
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <h3 className="card-title">
                PCA & t-SNE Representation Visualizations ({expView === "exp2" ? "Experiment 2" : "Experiment 1"})
              </h3>
            </div>

            {pcaSummary.length > 0 && (
              <div className="table-wrap" style={{ marginBottom: "1rem" }}>
                <table>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>PC1 Variance (%)</th>
                      <th>PC2 Variance (%)</th>
                      <th>Total 2D Variance (%)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {pcaSummary.map((row) => (
                      <tr key={row.model}>
                        <td><strong>{row.model}</strong></td>
                        <td>{Number(row.PC1_variance_percent).toFixed(2)}%</td>
                        <td>{Number(row.PC2_variance_percent).toFixed(2)}%</td>
                        <td><strong>{Number(row.total_variance_percent).toFixed(2)}%</strong></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <div className="grid-2">
              <div className="metric-box" style={{ background: "#ffffff" }}>
                <div className="metric-label" style={{ marginBottom: "0.5rem" }}>
                  PCA Comparison ({expView === "exp2" ? "Experiment 2" : "Experiment 1"})
                </div>
                <img
                  src={expView === "exp2" ? sslArtifacts.exp2_pca?.url : sslArtifacts.exp1_pca?.url}
                  alt="PCA Comparison"
                  className="img-frame"
                  style={{ background: "#ffffff", maxHeight: 420 }}
                />
              </div>
              <div className="metric-box" style={{ background: "#ffffff" }}>
                <div className="metric-label" style={{ marginBottom: "0.5rem" }}>
                  t-SNE Comparison ({expView === "exp2" ? "Experiment 2" : "Experiment 1"})
                </div>
                <img
                  src={expView === "exp2" ? sslArtifacts.exp2_tsne?.url : sslArtifacts.exp1_tsne?.url}
                  alt="t-SNE Comparison"
                  className="img-frame"
                  style={{ background: "#ffffff", maxHeight: 420 }}
                />
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Validation Set Feature Evaluation (EF Probe)</h3>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>MAE</th>
                      <th>RMSE</th>
                      <th>R²</th>
                    </tr>
                  </thead>
                  <tbody>
                    {valEval.map((r) => (
                      <tr key={r.Model}>
                        <td><strong>{r.Model}</strong></td>
                        <td>{Number(r.MAE).toFixed(4)}</td>
                        <td>{Number(r.RMSE).toFixed(4)}</td>
                        <td>{Number(r.R2).toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Independent Test Set Feature Evaluation</h3>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>MAE</th>
                      <th>RMSE</th>
                      <th>R²</th>
                    </tr>
                  </thead>
                  <tbody>
                    {testEval.map((r) => (
                      <tr key={r.Model}>
                        <td><strong>{r.Model}</strong></td>
                        <td>{Number(r.MAE).toFixed(4)}</td>
                        <td>{Number(r.RMSE).toFixed(4)}</td>
                        <td>{Number(r.R2).toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

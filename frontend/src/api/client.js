const API_BASE = "";

function notifySessionExpired(token) {
  if (!token) return;

  window.dispatchEvent(
    new CustomEvent("rhd:session-expired", {
      detail: { token }
    })
  );
}

async function requestJson(url, options = {}) {
  const requestToken = sessionStorage.getItem("rhd_token");
  const response = await fetch(`${API_BASE}${url}`, options);

  if (response.status === 401) {
    notifySessionExpired(requestToken);
  }
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await response.json() : null;
  if (!response.ok) {
    const message = data?.detail || data?.message || `Request failed with status ${response.status}`;
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return data;
}

export const api = {
  restoreRhdSubjectReport: (subjectId) =>
    requestJson(`/api/rhd-research/report/${encodeURIComponent(subjectId)}/restore`),
  restoreAnalysis: (analysisId) =>
    requestJson(`/api/analysis/${encodeURIComponent(analysisId)}/restore`),
  getHealth: () => requestJson("/api/health"),
  getModelStatus: () => requestJson("/api/model/status"),
  listDatasetVideos: (limit = 5, offset = 0, search = "") =>
    requestJson(
      `/api/dataset/videos?limit=${encodeURIComponent(limit)}&offset=${encodeURIComponent(
        offset
      )}&search=${encodeURIComponent(search)}`
    ),
  selectDatasetVideo: (videoName) =>
    requestJson("/api/dataset/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_name: videoName }),
    }),
  uploadFile: (file, onProgress) =>
    new Promise((resolve, reject) => {
      const requestToken = sessionStorage.getItem("rhd_token");
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/upload");
      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && typeof onProgress === "function") {
          onProgress(Math.round((event.loaded / event.total) * 100));
        }
      };
      xhr.onload = () => {
        if (xhr.status === 401) {
          notifySessionExpired(requestToken);
        }

        try {
          const parsed = JSON.parse(xhr.responseText || "{}");
          if (xhr.status >= 200 && xhr.status < 300) {
            resolve(parsed);
          } else {
            reject(new Error(parsed.detail || `Upload failed with status ${xhr.status}`));
          }
        } catch {
          reject(new Error(`Upload failed with status ${xhr.status}`));
        }
      };
      xhr.onerror = () => reject(new Error("Network error during file upload."));
      const formData = new FormData();
      formData.append("file", file);
      xhr.send(formData);
    }),
  extractFrames: (analysisId, maxFrames = 20) =>
    requestJson("/api/extract-frames", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ analysis_id: analysisId, max_frames: maxFrames }),
    }),
  preprocessFrames: (analysisId, params) =>
    requestJson("/api/preprocess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ analysis_id: analysisId, ...params }),
    }),
  analyseSession: (analysisId, threshold = 0.5) =>
    requestJson("/api/analyse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ analysis_id: analysisId, threshold }),
    }),
  generateGradcam: (analysisId, framePosition = 0, opacity = 0.45, targetClass = null) =>
    requestJson("/api/gradcam", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        analysis_id: analysisId,
        frame_position: framePosition,
        opacity,
        target_class: targetClass,
      }),
    }),
  applyRoi: (analysisId, params) =>
    requestJson("/api/roi", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ analysis_id: analysisId, ...params }),
    }),
  generateReport: (analysisId, framePosition = 0) =>
    requestJson("/api/report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ analysis_id: analysisId, frame_position: framePosition }),
    }),
  getAnalysisStatus: (analysisId) => requestJson(`/api/analysis/${encodeURIComponent(analysisId)}/status`),
  deleteAnalysis: (analysisId) =>
    requestJson(`/api/analysis/${encodeURIComponent(analysisId)}`, { method: "DELETE" }),
  getSslStatus: () => requestJson("/api/ssl/status"),
  sslRetrieve: (analysisId, framePosition = 0, topK = 5) =>
    requestJson("/api/ssl/retrieve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        analysis_id: analysisId,
        frame_position: framePosition,
        top_k: topK,
      }),
    }),
  sslGradcam: (analysisId, framePosition = 0, referenceFilename = null, opacity = 0.45) =>
    requestJson("/api/ssl/gradcam", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        analysis_id: analysisId,
        frame_position: framePosition,
        reference_filename: referenceFilename,
        opacity,
      }),
    }),
  sslRoi: (analysisId, params) =>
    requestJson("/api/ssl/roi", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ analysis_id: analysisId, ...params }),
    }),
  getResearchResults: () => requestJson("/api/ssl/research-results"),
  getRhdResearchSubjects: () => requestJson("/api/rhd-research/subjects"),
  getRhdSubjectDetail: (subjectId) =>
    requestJson(`/api/rhd-research/subject/${encodeURIComponent(subjectId)}`),
  getRhdResearchResults: () => requestJson("/api/rhd-research/results"),
  generateRhdSubjectReport: (subjectId) =>
    requestJson(`/api/rhd-research/report/${encodeURIComponent(subjectId)}`, {
      method: "POST",
    }),
};

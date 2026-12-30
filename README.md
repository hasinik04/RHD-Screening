# Grad-CAM Based Explainable Deep Learning for Valve-Focused Rheumatic Heart Disease Screening (`RHD_Screening_AI`)

A full-stack explainable deep learning research prototype for echocardiogram image and video analysis using **FastAPI**, **React.js + Vite**, **PyTorch / Torchvision (EfficientNet-B0)**, **Grad-CAM**, **OpenCV**, **Scikit-learn**, and **ReportLab**.

> **Academic Research Disclaimer:** This application is an experimental AI research prototype for academic purposes. It is not a confirmed medical diagnosis and must not replace professional clinical evaluation.

---

## Project Overview

This system provides a transparent end-to-end research pipeline for echocardiographic preprocessing, frame sampling, model availability verification, explainable gradient visualization, mitral-valve ROI inspection, and PDF reporting:

- **Multi-Source Echocardiogram Input**: Upload images (`jpg`, `jpeg`, `png`), upload videos (`mp4`, `avi` with browser-compatible MJPEG preview), or select videos directly (read-only) from the local **EchoNet-Dynamic** dataset.
- **Uniform Temporal Frame Extraction**: Uses OpenCV to sample up to `20` unique frames from videos (extracting all frames for short videos `< 20` frames, and skipping video extraction for single-image inputs).
- **Transparent Preprocessing Comparison**: Applies Median Filtering (`3x3`), CLAHE (`clip_limit=2.0`, `8x8` tile grid), `224x224` resizing, RGB conversion, `[0, 1]` pixel normalization, and single-pass ImageNet tensor normalization—with side-by-side, toggle, and interactive slider views using actual processed frames.
- **Completed SimCLR Self-Supervised Research Pipeline (`self_supervised/`)**: Uses the Experiment 1 SimCLR pretrained `EfficientNet-B0` encoder for 1280-D cosine-similarity retrieval (top 5 distinct EchoNet-Dynamic reference videos) and dynamic similarity-targeted Grad-CAM on arbitrary uploaded frames or EchoNet-Dynamic videos.
- **11-Subject RHD Research Cohort (`rhd_dataset/`)**: Evaluates **440 preprocessed RHD images** (grayscale + Color Doppler, 2560-D combined SimCLR embeddings) across **11 research subjects** using **held-out logistic regression classifiers** under **3-fold patient-level cross-validation** (`81.82%` accuracy, `100%` precision, `75%` sensitivity, `100%` specificity, `85.71%` F1, `87.50%` balanced accuracy, `0.8333` ROC-AUC, `0.9167` Doppler-only ROC-AUC). **Source screening labels verified: 11/11 matched.** across `Final` and `WHF23-scr` worksheets in `clinical_data_and_classifications.xlsx` (`8` Positive, `3` Negative, `0` mismatches). *Screening classifications (`WHF23-scr`) are distinct from diagnostic classifications, and source label agreement does not establish clinical diagnostic accuracy.*
- **Open-Upload EfficientNet-B0 Screening Integrity**: Arbitrary user uploads never use held-out cohort fold classifiers and require a separate validated standalone checkpoint (`model/weights/rhd_efficientnet_b0.pth`). When absent, SimCLR encoder retrieval and similarity Grad-CAM remain active while open-upload RHD disease classification is disabled (`"RHD-trained model required."`).
- **Grad-CAM & Valve-Focused ROI**: Computes real backpropagated gradients from `EfficientNet-B0.features[-1]`, explicitly flags constant/zero heatmaps (`19/22` nonconstant in the RHD cohort study), and applies a fixed or user-adjustable Gaussian spatial soft mask around the mitral valve plane (`Apical Four-Chamber` view) for visual inspection only—never altering predictions and not claiming verified automatic valve localization.
- **Downloadable PDF Reports (`backend/report_generator.py`)**: Generates paginated 1-to-2 page ReportLab technical/SimCLR retrieval PDFs for arbitrary inputs (indicating SimCLR encoder active while open-upload RHD classification is disabled) and 2-page research screening PDFs for the 11 cohort subjects including occlusion faithfulness results, Grad-CAM/ROI visuals, label verification notes, calibration caveats, and disclaimers.

---

## Folder Structure

The following tree lists the files tracked in Git.

```text
RHD-Screening/
|-- .env.example
|-- .gitignore
|-- README.md
|-- backend/
|   |-- __init__.py
|   |-- auth.py
|   |-- config.py
|   |-- dataset_service.py
|   |-- frame_extraction.py
|   |-- gradcam.py
|   |-- image_quality.py
|   |-- inference.py
|   |-- main.py
|   |-- preprocessing.py
|   |-- report_generator.py
|   |-- requirements.txt
|   |-- rhd_research_service.py
|   |-- roi.py
|   `-- ssl_service.py
|-- frontend/
|   |-- index.html
|   |-- package-lock.json
|   |-- package.json
|   |-- src/
|   |   |-- App.jsx
|   |   |-- api/
|   |   |   `-- client.js
|   |   |-- assets/
|   |   |   `-- rhd-login-background.png
|   |   |-- components/
|   |   |   |-- AboutPage.jsx
|   |   |   |-- AnalysisPage.jsx
|   |   |   |-- AuthGateway.jsx
|   |   |   |-- FrameExtractionPage.jsx
|   |   |   |-- GradCAMRoiPage.jsx
|   |   |   |-- HomePage.jsx
|   |   |   |-- Login.css
|   |   |   |-- Login.jsx
|   |   |   |-- PreprocessingComparisonPage.jsx
|   |   |   |-- ProfileMenu.jsx
|   |   |   |-- ResearchResultsPage.jsx
|   |   |   `-- ScreeningReportPage.jsx
|   |   |-- index.css
|   |   `-- main.jsx
|   `-- vite.config.js
|-- model/
|   |-- __init__.py
|   |-- dataset_loader.py
|   |-- evaluate.py
|   |-- train.py
|   `-- weights/
|       `-- .gitkeep
|-- self_supervised/
|   |-- build_retrieval_database.py
|   |-- evaluate_features.py
|   |-- experiment_1/
|   |   |-- evaluate_features.py
|   |   |-- extract_features.py
|   |   |-- extract_frames.py
|   |   |-- extract_validation_frames.py
|   |   |-- simclr_model.py
|   |   |-- ssl_dataset.py
|   |   |-- train_ssl.py
|   |   |-- visualize_pca.py
|   |   `-- visualize_tsne.py
|   |-- experiment_2/
|   |   |-- evaluate_features.py
|   |   |-- evaluate_final.py
|   |   |-- evaluate_independent_test.py
|   |   |-- extract_features.py
|   |   |-- extract_frames.py
|   |   |-- extract_imagenet_features.py
|   |   |-- extract_test_features.py
|   |   |-- extract_test_frames.py
|   |   |-- simclr_model.py
|   |   |-- ssl_dataset.py
|   |   |-- train_ssl.py
|   |   |-- video_sampler.py
|   |   |-- visualize_pca.py
|   |   `-- visualize_tsne.py
|   |-- explainability/
|   |   |-- roi_visualization.py
|   |   `-- similarity_gradcam.py
|   |-- extract_features.py
|   |-- extract_frames.py
|   |-- extract_validation_frames.py
|   |-- requirements.txt
|   |-- simclr_model.py
|   |-- ssl_dataset.py
|   |-- test_retrieval.py
|   |-- train_ssl.py
|   |-- visualize_pca.py
|   `-- visualize_tsne.py
|-- start_backend.ps1
|-- start_frontend.ps1
`-- tests/
    |-- conftest.py
    |-- test_auth_security.py
    |-- test_pipeline.py
    |-- test_rhd_research.py
    |-- test_ssl_integration.py
    |-- test_training_gpu.py
    `-- test_user_isolation.py
```

Datasets, extracted medical frames, trained model weights, generated reports, account databases, credentials and local backups are excluded. These must be configured separately where required.

## System Architecture

1. **Frontend (`frontend/`)**: React + Vite single-page healthcare AI dashboard with Recharts visualizations, interactive comparison slider, manual ROI controls, and Vite `/api` proxy to FastAPI.
2. **Backend (`backend/`)**: FastAPI + Uvicorn REST API managing isolated temporary analysis sessions, input validation, OpenCV frame extraction, preprocessing, PyTorch inference, Grad-CAM generation, Gaussian ROI overlay, MJPEG AVI preview streaming, and ReportLab PDF export.
3. **Training & Evaluation (`model/`, `dataset/`)**: Patient-level split loader (`GroupShuffleSplit` 70/15/15), EfficientNet-B0 transfer learning trainer (`AdamW`, `CrossEntropyLoss`, early stopping), and Scikit-learn evaluation suite.

---

## Technology Stack

- **Frontend**: React.js, Vite, HTML, CSS, JavaScript, Recharts, Lucide Icons
- **Backend**: Python 3.12, FastAPI, Uvicorn, Pydantic
- **Deep Learning & Explainability**: PyTorch, Torchvision (`EfficientNet-B0`), Grad-CAM
- **Image & Video Processing**: OpenCV, NumPy, Pillow
- **Evaluation & Reporting**: Scikit-learn, Matplotlib, ReportLab, Pytest

---

## Windows Installation Instructions

Prerequisites: Python 3.12, Node.js, npm and Git.

### Backend setup

Run from the project root:

    py -3.12 -m venv .venv
    .venv/Scripts/python.exe -m pip install -r backend/requirements.txt
    Copy-Item .env.example .env

Configure local dataset and model paths in the .env file.
Do not overwrite an existing configured .env file.

### Frontend setup

    cd frontend
    npm ci
    cd ..

### Start the backend

From the project root:

    .venv/Scripts/python.exe -m uvicorn backend.main:app --port 8001

### Start the frontend

In a separate terminal:

    cd frontend
    npm run dev -- --port 5173 --strictPort

Open http://localhost:5173 in your browser.

Backend API documentation: http://127.0.0.1:8001/docs

The provided startup scripts can also be used.
The backend startup script requires SMTP configuration.

### Research setup

Use a separate Python environment for research training.
Install dependencies from self_supervised/requirements.txt.
For GPU training, install compatible CUDA-enabled PyTorch
and Torchvision packages.

---

## Dataset Configuration

### EchoNet-Dynamic (Technical Testing Only)
- Local path configured in `.env.example` and `dataset/config.json`:
  `dataset/EchoNet-Dynamic` (automatically resolves nested `EchoNet-Dynamic\EchoNet-Dynamic\Videos\*.avi`, `FileList.csv`, and `VolumeTracings.csv`).
- Accessed strictly **read-only**—videos are never copied, moved, modified, or re-downloaded.
- **Limitation**: EchoNet-Dynamic provides ejection fraction and volume tracings, **not** confirmed RHD-specific diagnosis labels. It must never be assigned fabricated RHD/Non-RHD labels.

Dataset preparation utilities are not bundled in the repository.

### Separate RHD-Labelled Dataset (Required for Training)
Training requires a separate de-identified RHD-labelled CSV containing columns:
- `file_path` (path to echocardiogram image/frame)
- `patient_id` (unique patient identifier for leakage-free splitting)
- `label` (`0` = Non-RHD, `1` = RHD)

Validate authorized CSV files before standalone model training.

---

## Model Training, Evaluation & Checkpoint Loading

### Training (`model/train.py`)
Uses ImageNet-initialized `EfficientNet-B0`, patient-level 70/15/15 splits (`seed=42`), `AdamW` (`lr=0.0001`), `CrossEntropyLoss`, `batch_size=16`, `epochs=30`, early stopping, and identical preprocessing to inference:
```powershell
.venv\Scripts\python.exe -m model.train --csv path\to\rhd_labels.csv --out model/weights/rhd_efficientnet_b0.pth
```

### Evaluation (`model/evaluate.py`)
Computes Accuracy, Precision, Recall, F1-score, Sensitivity, Specificity, and Confusion Matrix:
```powershell
.venv\Scripts\python.exe -m model.evaluate --csv path\to\rhd_labels.csv --weights model/weights/rhd_efficientnet_b0.pth
```

### Checkpoint Loading
`backend/inference.py` loads `model/weights/rhd_efficientnet_b0.pth` with `weights_only=True` and requires `"rhd_trained": True`, `class_mapping`, `preprocessing_config`, `training_metadata`, `evaluation_results`, and `model_state_dict`.

---

## API Documentation

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service health, limits, dataset & model availability |
| `GET` | `/api/model/status` | Trained RHD checkpoint availability and metadata |
| `GET` | `/api/dataset/videos` | Paginated/searchable list of local EchoNet-Dynamic AVI files |
| `POST` | `/api/dataset/select` | Start an isolated session from an EchoNet-Dynamic video |
| `POST` | `/api/upload` | Upload & validate image (`jpg/jpeg/png`) or video (`mp4/avi`) |
| `POST` | `/api/extract-frames` | Uniform temporal sampling (up to 20 unique frames) |
| `POST` | `/api/preprocess` | Median filter, CLAHE, 224×224 resize, normalization |
| `POST` | `/api/analyse` | Frame-level EfficientNet-B0 inference & experimental video summary |
| `POST` | `/api/gradcam` | Real gradient-based Grad-CAM heatmap & overlay |
| `POST` | `/api/roi` | Adjustable Gaussian Mitral Valve ROI boundary & focused heatmap |
| `POST` | `/api/report` | Generate ReportLab PDF screening/technical report |
| `POST` | `/api/ssl/retrieve` | 1280-D SimCLR cosine-similarity retrieval (top 5 distinct videos) |
| `POST` | `/api/ssl/gradcam` | Dynamic similarity-targeted Grad-CAM against selected reference |
| `POST` | `/api/ssl/roi` | Manual Gaussian ROI visualization over similarity Grad-CAM |
| `GET` | `/api/ssl/research-results` | Experiment 1 & 2 training losses, PCA/t-SNE & EF evaluation results |
| `GET` | `/api/rhd-research/subjects` | List 11 de-identified RHD cohort subjects with verified screening labels |
| `GET` | `/api/rhd-research/subject/{subject_id}` | Held-out fold score, Grad-CAM, occlusion & fixed ROI details |
| `GET` | `/api/rhd-research/results` | Saved cohort CSV metrics, ablation, confusion matrix & ROC curve |
| `POST` | `/api/rhd-research/report/{subject_id}` | Generate 2-page PDF research screening report for a cohort subject |
| `GET` | `/api/analysis/{analysis_id}/status` | Real processing progress and completed stage flags |
| `DELETE` | `/api/analysis/{analysis_id}` | Clean up temporary session directory and artifacts |

---

## Testing Instructions

Run the automated test suite:
```powershell
.venv\Scripts\python.exe -m pytest -v tests/
```

To run the EchoNet-Dynamic 5-video integration test when `dataset/EchoNet-Dynamic` is outside a restricted sandbox, run pytest in a normal local terminal session.

---

## Known Limitations

- **Open-Upload RHD Classifier vs. Research Cohort Scope**: Standalone end-to-end open-upload disease classification remains disabled (`model/weights/rhd_efficientnet_b0.pth` not bundled) while the SimCLR encoder is active for 1280-D similarity retrieval and Grad-CAM. Held-out logistic regression classifiers apply exclusively to the 11-subject RHD cohort (440 preprocessed images, 3-fold patient-level CV).
- **Screening Labels vs. Diagnostic Classifications**: **Source screening labels verified: 11/11 matched.** (`8` Positive, `3` Negative, `0` mismatches against `Final` and `WHF23-scr` in `clinical_data_and_classifications.xlsx`). `WHF23-scr` screening labels are distinct from clinical diagnostic classifications; source label agreement does not establish clinical diagnostic accuracy or clinical validation. Experimental screening scores are uncalibrated linear outputs rather than clinical probabilities.
- **Uniform Temporal Sampling**: Selecting up to 20 uniform frames does not guarantee capture of exact end-diastolic or end-systolic mitral valve frames.
- **Experimental Video Aggregation**: Mean predicted RHD probability across sampled frames is experimental and requires video-level clinical validation.
- **ROI & Grad-CAM Interpretation**: Grad-CAM reflects model gradient sensitivity rather than confirmed anatomical pathology localization (`3/22` cohort maps were constant zero-gradient grayscale maps), and the mitral-valve Gaussian ROI is a fixed spatial prior or manual visual filter—never automatic valve detection.
- **Research Disclaimer**: For academic research and demonstration only; not intended for clinical diagnosis or patient care.


---

## Authentication and Security

The application includes:

- User registration and login.
- Argon2 password hashing.
- JWT authentication and session expiry.
- Logout token revocation.
- HTTP-only session cookies.
- Email-based password recovery.
- Expiring single-use password reset tokens.
- Password reset request rate limiting.
- CSRF protection.
- User-specific analysis and report ownership.
- Protected image access and PDF downloads.
- Private, no-store API response headers.

Authentication records are stored locally using SQLite.

### Password recovery configuration

Required environment variables:

- RHD_SMTP_EMAIL
- RHD_SMTP_PASSWORD
- RHD_SMTP_HOST
- RHD_SMTP_PORT
- RHD_RESET_BASE_URL

Configure these securely outside version control.
Never publish passwords, JWT secrets or password reset links.

## Security Testing

### Verified security test results

| Test category | Passed |
|---|---:|
| Basic authentication | 10/10 |
| Advanced password recovery | 6/6 |
| CSRF protection | 4/4 |
| Security response headers | 2/2 |
| Cross-user analysis isolation | 8/8 |
| Image access protection | 3/3 |
| PDF report protection | 3/3 |
| Total | 36/36 |

Tests use isolated databases, synthetic images and temporary reports.
These results do not constitute a comprehensive security audit.

### Research and GPU environment

| Technology | Verified version |
|---|---|
| Python | 3.12.10 |
| Node.js | 24.11.1 |
| npm | 11.6.2 |
| PyTorch GPU | 2.11.0+cu128 |
| Torchvision GPU | 0.26.0+cu128 |
| CUDA | 12.8 |
| pandas | 3.1.2 |
| tqdm | 4.70.1 |

CUDA availability was verified in the local GPU environment.

Backend dependencies are listed in backend/requirements.txt.
Additional research dependencies are listed in
self_supervised/requirements.txt.

### Repository exclusions

The repository intentionally excludes:

- Raw medical datasets and extracted frames.
- Trained model weights and derived research artifacts.
- User databases and authentication secrets.
- Generated PDF reports.
- Temporary analysis sessions.
- Virtual environments and local backups.

Authorized datasets and compatible model artifacts must be
configured separately after cloning.

## GitHub Collaboration

Keep the repository private during academic project development.
Collaborators must configure their own local environment.

Never commit private credentials, patient data or unauthorized
research artifacts.

Fresh-clone reproducibility has not yet been independently verified.


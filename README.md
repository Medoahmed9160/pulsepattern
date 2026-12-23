# PulsePattern HAR — Human Activity Recognition System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pulsepattern-har.streamlit.app/)

**Live Demo:** [pulsepattern-har.streamlit.app](https://pulsepattern-har.streamlit.app/)

An end-to-end Human Activity Recognition (HAR) machine learning system and interactive dashboard built for **Pattern Recognition (PR-2026)** by **Team PulsePattern**, trained on the [UCI HAR Using Smartphones](https://doi.org/10.24432/C54S4K) dataset (`10,299` samples, `561` smartphone accelerometer/gyroscope features, `6` daily activities across `30` subjects).

---

## Live Phone Demo

[`live/`](live/) detects your activity from your phone's sensors in the browser. See [`live/README.md`](live/README.md).

---

## Highlights

- **Zero Participant Leakage:** Preserves the original `21`-train (`7,352` rows) / `9`-test (`2,947` rows) subject split, fits `StandardScaler` and `PCA` strictly on training data, and tunes classifiers with subject-aware `GroupKFold` cross-validation.
- **Supervised Classification (`KNN` & `SVM`):** Modular classifier registry with full evaluation metrics (Accuracy, Precision, Recall, Macro F1, Confusion Matrices, and CV fold scores), directly aligned with the PR-2026 lectures.
- **Unsupervised Clustering (`K-means`):** Quantitative `k` selection via Elbow Method (WCSS) and Silhouette Score (`best_k = 2`, Silhouette `0.3965`), mapping clusters to **Static Postures** vs. **Dynamic Activities**.
- **Original Team Features:**
  - **Distance-to-Centroid Anomaly Detection:** Measures Euclidean distance to the nearest K-means cluster center and flags readings beyond the 98th-percentile training threshold.
  - **What-If Simulator:** ANOVA F-test (`f_classif`) selects the top 8 physical features for real-time interactive slider predictions.
  - **Batch Session Analyzer:** Upload multi-row CSV sessions (or load the committed `data/sample_session.csv`), inspect activity timelines with anomaly markers, and export JSON/CSV reports.
- **Instant, Version-Proof Cloud Boot (`< 1s`):** All fitted model arrays (`model_bundle.npz`), metrics (`metrics.json`), and a lightweight stratified explorer sample (`explorer_sample.csv`) are persisted as plain NumPy/JSON/CSV in `artifacts/` — no brittle pickle dependencies.

---

## Model Performance (Unseen Test Subjects)

| Model | Best Hyperparameters (`GroupKFold`, Macro F1) | Test Accuracy | Macro F1 | CV Mean (Macro F1) |
| :--- | :--- | :---: | :---: | :---: |
| **SVM** | `kernel="linear"`, `C=0.1` (`probability=True`) | **96.17%** | **96.15%** | 93.27% |
| **KNN** | `n_neighbors=7`, `metric="manhattan"`, `weights="distance"` | 90.70% | 90.32% | 88.46% |
| **What-If (8 features)** | Top-8 ANOVA features + `KNN` | 69.80% | — | — |

- **PCA (95% variance):** `102` components retain `95.08%` of total variance.
- **K-means Clustering:** `k = 2` (Silhouette `0.3965`) cleanly separates Static Postures (`LAYING`, `SITTING`, `STANDING`) from Dynamic Activities (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`).

---

## Project Structure

```text
pulsepattern-har/
├── app.py                     # 3-tab Streamlit dashboard (Cloud & Local entrypoint)
├── requirements.txt           # Lean Python dependencies
├── artifacts/                 # Version-proof model_bundle.npz, explorer_sample.csv, metrics.json
├── data/
│   └── sample_session.csv     # Committed 30-row unseen sample session for instant demos
├── src/
│   ├── data_prep.py           # Raw UCI HAR .txt -> clean subject-disjoint CSVs
│   ├── preprocessing.py       # Train-only StandardScaler + PCA (variance, 2D, 3D)
│   ├── classifiers.py         # KNN & SVM model registry + GroupKFold tuning
│   ├── evaluation.py          # Accuracy, Precision, Recall, F1, Confusion Matrix
│   ├── clustering.py          # K-means + Elbow/Silhouette + movement labels
│   ├── anomaly.py             # Pure-NumPy distance-to-centroid anomaly detector
│   ├── what_if.py             # ANOVA feature selection + 8-slider simulator
│   ├── artifacts.py           # Version-independent NumPy/JSON bundle save & load
│   ├── train.py               # Offline training & artifact serialization pipeline
│   ├── inference.py           # Unified single-sample, What-If, and batch session API
│   └── dashboard_charts.py    # Plotly figure builders for Streamlit
└── tests/                     # pytest unit & Streamlit AppTest integration tests
```

---

## Local Setup & Usage

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Launch the Streamlit dashboard (uses precomputed artifacts/)
python -m streamlit run app.py
```

### Running Tests

```powershell
python -m pytest -v
```

### Re-running Offline Training (Optional)

If you download and extract the raw UCI HAR dataset to `data/raw/UCI HAR Dataset`:

```powershell
python -m src.data_prep --raw-dir "data/raw/UCI HAR Dataset" --output-dir "data/processed"
python -m src.train --data-dir "data/processed" --artifacts-dir "artifacts"
```

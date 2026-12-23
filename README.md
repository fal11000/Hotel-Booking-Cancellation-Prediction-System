# Hotel Booking Cancellation Prediction & Management System

An end-to-end **Predictive Analytics Capstone** that combines leakage-free data engineering, unsupervised pattern discovery, a 5-model supervised classification benchmark + revenue regression add-on, and an interactive **Flask + Tailwind CSS + Plotly.js** executive decision dashboard.

---

## Key Project Metrics

- **Raw → Cleaned Bookings:** `119,390` raw rows → `87,228` valid bookings (`32,162` rows dropped across zero-guest rows, negative/corrupted `adr`, and exact duplicates)
- **Data Leakage Removed:** `reservation_status`, `reservation_status_date`
- **Overall Cancellation Rate:** `27.52%` (`24,008` canceled vs. `63,220` honored)
- **Total Expected Revenue at Risk:** `$11.48M` (`$11,478,642.98` across canceled bookings)
- **Winning Classification Model:** **Stacking Ensemble** (`80.91%` Test Accuracy, `0.8409` ROC-AUC, `0.5890` F1-Score)
- **Revenue Regression (`expected_revenue`):** Multiple Linear Regression (`R² = 0.8357`) vs. Polynomial Regression degree=2 (`R² = 1.0000`)

---

## Repository Structure

```text
Predictive Project/
├── app.py                              # Flask backend & /predict inference API
├── requirements.txt                    # Python dependencies
├── data/
│   ├── hotel_bookings.csv              # Original hotel bookings dataset
│   └── cleaned_hotel_bookings.csv      # Leakage-free cleaned + feature-engineered dataset
├── notebooks/
│   ├── 01_phase1_data_prep.ipynb       # Phase 1: Audit, cleaning, leakage removal & features
│   ├── 02_phase2_pattern_discovery.ipynb # Phase 2: EDA, K-Means, Hierarchical, Apriori & PCA
│   └── 03_phase3_modeling.ipynb        # Phase 3: 5-model benchmark, regression & model export
├── models/
│   └── best_cancellation_model.joblib  # Serialized preprocessing + Stacking Ensemble pipeline
├── artifacts/                          # Pre-computed JSON summaries & 13 high-res matplotlib PNGs
├── templates/
│   └── index.html                      # Interactive 3-stage executive dashboard (7 themes)
└── static/
```

---

## Pipeline Phases

1. **Phase 1 — Data Prep & Feature Engineering (`notebooks/01_phase1_data_prep.ipynb`):**
   - Imputed `children`, `country`, `agent`, `company`; filtered invalid zero-guest rows and corrupted `adr` outliers (`adr < 0` or `adr > 5000`); removed exact duplicates.
   - Dropped post-outcome leakage columns (`reservation_status`, `reservation_status_date`).
   - Engineered `total_guests`, `total_nights`, `room_changed`, `prev_cancel_ratio`, `expected_revenue`, and `lead_time_group`.

2. **Phase 2 — Unsupervised Pattern Discovery (`notebooks/02_phase2_pattern_discovery.ipynb`):**
   - Standard-scaled behavioral features with `k-means++` (`optimal K = 6` guest personas).
   - Hierarchical clustering dendrogram comparison (`ward`, `complete`, `average` on stratified sample).
   - Apriori association rule mining (`min_support=0.02`, top lift `1.9766`) and PCA dimensionality reduction.

3. **Phase 3 — Model Benchmarking & Regression (`notebooks/03_phase3_modeling.ipynb`):**
   - Benchmarked 5 categorization models (**Stacking Ensemble**, **HistGradientBoosting**, **Random Forest**, **Decision Tree**, **Logistic Regression**) on an 80/20 stratified split.
   - Compared Multiple Linear Regression vs. Polynomial Regression (degree=2) on `expected_revenue`.
   - Exported `models/best_cancellation_model.joblib` and `artifacts/phase3_summary.json`.

4. **Phase 4 — Interactive Executive Dashboard (`app.py`, `templates/index.html`):**
   - **Landing Hero → Problem Statement & Solution → 5-Tab Dashboard** with **7 themes** (`Light`, `Hotel`, `Ocean`, `Sunset`, `Dark`, `Gold`, `Emerald`).
   - **6 Interactive Overview Charts** with explanations and click-to-simulate workflows, Risk Patterns tab, Model Evaluation arena with zoomable graphs, and a **Live Cancellation Predictor** backed by `POST /predict`.

---

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5050** in your browser.

<div align="center">

# 🏨 Hotel Booking Cancellation Prediction & Cancellation Management System

### *End-to-End Predictive Analytics, Unsupervised Pattern Discovery & Interactive Revenue-Risk SaaS Dashboard*

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Backend-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Prep-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly.js-Interactive%20Charts-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/javascript/)
[![TailwindCSS](https://img.shields.io/badge/Tailwind%20CSS-Executive%20UI-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)

<br/>

[![Cleaned Bookings](https://img.shields.io/badge/Cleaned%20Bookings-87%2C228-4f46e5?style=flat-square&logo=databricks&logoColor=white)](#-phase-1-data-cleaning-leakage-prevention--feature-engineering)
[![Cancellation Rate](https://img.shields.io/badge/Cancellation%20Rate-27.52%25-e11d48?style=flat-square&logo=target&logoColor=white)](#-executive-metrics-at-a-glance)
[![Revenue At Risk](https://img.shields.io/badge/Revenue%20At%20Risk-%2411.48M-f59e0b?style=flat-square&logo=cashapp&logoColor=white)](#-feature-engineering--expected-revenue)
[![Winning Model](https://img.shields.io/badge/Best%20Model-Stacking%20Ensemble-10b981?style=flat-square&logo=checkmarx&logoColor=white)](#-phase-3-5-model-benchmark--revenue-regression)
[![ROC-AUC](https://img.shields.io/badge/Test%20ROC--AUC-0.8409-0284c7?style=flat-square)](#-5-model-categorization-leaderboard)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-80.91%25-059669?style=flat-square)](#-5-model-categorization-leaderboard)
[![Themes](https://img.shields.io/badge/UI%20Themes-7%20Themes-b45309?style=flat-square&logo=palette&logoColor=white)](#-live-website-showcase)

<p>
  <a href="#-live-website-showcase">📸 Live UI Showcase</a> •
  <a href="#-problem-statement--research-gaps-solved">🎯 Problem &amp; Gaps</a> •
  <a href="#-system-architecture">🔄 Architecture</a> •
  <a href="#-phase-by-phase-methodology">🔬 Pipeline</a> •
  <a href="#-notebook-chart-gallery">📊 Visual Gallery</a> •
  <a href="#-quick-start">🚀 Quick Start</a>
</p>

</div>

---

## 📌 Project Overview

Unexpected and last-minute hotel booking cancellations waste perishable room inventory, distort staffing & overbooking forecasts, and cause direct revenue losses. Across **87,228 valid reservations** (cleaned from **119,390 raw records**), **27.52% (`24,008` bookings)** were canceled—putting **`$11,478,642.98` (`$11.48M`)** in expected room revenue directly at risk.

Instead of stopping at a static notebook or binary `0/1` classifier, this project delivers a complete **4-Phase Predictive & Prescriptive Cancellation Management System** with:
- 🛡️ **Leakage-Free Feature Engineering** removing post-outcome fields (`reservation_status`, `reservation_status_date`)
- 🔍 **Unsupervised Risk Discovery** combining **K-Means (`k-means++`) Personas**, **Hierarchical Clustering**, **Apriori Association Rules**, and **PCA**
- 🏆 **5-Model Classification Benchmark + Revenue Regression** selecting **Stacking Ensemble (`80.91%` Accuracy, `0.8409` ROC-AUC)**
- 💻 **Interactive Executive Web App** featuring an animated constellation hero screen, **7 switchable color themes**, **3D flip interactions**, **6 interactive overview charts with plain-English explanations**, and a **real-time `POST /predict` Risk & Action Simulator**.

---

## 📊 Executive Metrics at a Glance

| 📌 Metric | 📈 Value | 📝 Details |
| :--- | :---: | :--- |
| 🗂️ **Raw → Cleaned Dataset** | **`119,390` → `87,228`** | Dropped `32,162` rows (`180` zero-guest, `1` negative ADR, `1` `adr > 5000`, `31,980` duplicates) |
| 🚫 **Overall Cancellation Rate** | **`27.52%`** | `24,008` canceled bookings vs. `63,220` honored bookings |
| 💰 **Expected Revenue at Risk** | **`$11.48M`** | Exact exposure **`$11,478,642.98`** (`sum(adr × total_nights)` where `is_canceled == 1`) |
| 🧬 **K-Means Guest Personas** | **`K = 6` Clusters** | Highest-risk group: *Far-Advance Speculative Bookers* (**`39.81%`** cancel rate) |
| 🔗 **Top Apriori Risk Rule** | **`1.98x` Lift** | `Online TA` + `TA/TO` + `LeadTime_180+ days` + `Room_Same` (**`54.40%`** confidence) |
| 📉 **PCA Dimensionality** | **`10` Components** | Captures **`91.80%`** cumulative variance across 13 numerical booking features |
| 🥇 **Best Classification Model** | **`Stacking Ensemble`** | **`80.91%`** Test Accuracy • **`0.8409`** ROC-AUC • **`0.5890`** F1-Score (`0.58%` gap) |
| 📐 **Revenue Regression** | **`R² = 1.0000`** | Polynomial Regression (`degree=2`) vs. Multiple Linear Regression (`R² = 0.8357`) |

---

## 📸 Live Website Showcase

> ✨ Every screenshot below was captured directly from the running Flask application across its **7 curated themes** (`Light`, `Hotel`, `Ocean`, `Sunset`, `Dark`, `Gold`, `Emerald`), **interactive 3D flip animations**, and **responsive fit-to-screen tabs**.

### 1️⃣ Stage 1 — Animated Constellation Hero Screen (`Gold` Theme)
> Features theme-reactive glowing aurora orbs, drifting dot-matrix grid, mouse-interactive HTML5 `<canvas>` particle constellation network, frosted glass KPI pills, and clickable entry into the Problem Statement & Solution.

![Landing Hero Gold Theme](screenshots/01_hero_gold.png)

---

### 2️⃣ Stage 2 — Detailed Problem Statement, Research Gaps & End-to-End Solution (`Dark` Theme)
> Presents the hospitality business problem, the 3 core research gaps solved, and the 4-stage pipeline before launching into the analytics dashboard.

![Problem Statement and Solution](screenshots/02_problem_solution_dark.png)

---

### 3️⃣ Stage 3 (Tab 1) — Executive Overview (`6` Interactive Charts + Explanations, `Light` Theme)
> Combines 4 clickable KPI cards with **6 non-redundant Plotly.js visualizations**—each paired with a clear **"What this graph shows"** explanation card, `45°` rotated category ticks, and **click-to-simulate** integration into the Live Predictor:
> 1. **Lead-Time Risk Curve** (`8.42%` at 0–7 days → `39.74%` at 180+ days)
> 2. **Market Segment × Channel Breakdown** (`Online TA • TA/TO`: `51,254` bookings, `35.51%` cancel rate)
> 3. **Monthly Seasonality Trend** (August peak: `11,242` bookings, `$151.06` avg ADR, `32.22%` cancel rate)
> 4. **Special Requests Commitment Effect** (`0` requests: `33.25%` → `4+` requests: `10.11%`)
> 5. **Hotel Type × Room Assignment Impact** (Reassigned rooms drop to `5.25%` City / `4.31%` Resort)
> 6. **Top 8 Guest Source Countries** (`Portugal PRT`: `$4.22M` at risk / `35.76%` cancel rate)

![Executive Overview Dashboard](screenshots/03_executive_overview.png)

---

### 4️⃣ Stage 3 (Tab 2) — Unsupervised Risk Patterns (`Hotel Ivory` Theme)
> Interactive **6 K-Means Guest Persona cards** (click any persona to pre-fill the predictor), searchable & sortable **Top 10 Apriori Association Rules**, and a zoomable high-resolution visual gallery.

![Risk Patterns Tab](screenshots/04_risk_patterns_hotel.png)

---

### 5️⃣ Stage 3 (Tab 3) — Model Evaluation Arena (`Ocean` Theme)
> Sortable **5-Model Categorization Leaderboard**, interactive **Model Decision Inspector** (selection & rejection rationale), grouped **Train vs. Test Accuracy** & **ROC-AUC / F1-Score** charts, exported notebook evaluation graphs, and **Linear vs. Polynomial Regression** metrics.

![Model Evaluation Arena](screenshots/05_model_evaluation_ocean.png)

---

### 6️⃣ Stage 3 (Tab 4) — Live Cancellation Predictor & Intervention Engine (`Emerald` Theme)
> Powered by `POST /predict` using the serialized **`Stacking Ensemble`** pipeline—outputs an interactive **0–100% Cancellation Probability Gauge**, **Risk Tier Badge** (`Low <35%`, `Medium 35–65%`, `High >65%`), **Estimated Revenue at Risk (`ADR × Total Nights`)**, **Operational Hotel Action**, and clickable **Prediction History Log**.

![Live Cancellation Predictor](screenshots/06_live_predictor_emerald.png)

---

## 🎯 Problem Statement & Research Gaps Solved

| 🔍 Research Gap | ❌ Standard Notebook Approach | ✅ Our Production Solution |
| :--- | :--- | :--- |
| **1. Outcome vs. Money** | Predicts only binary `0 / 1` cancellations without financial impact | Quantifies **`expected_revenue = adr × total_nights`** (`$11.48M` risk) and prioritizes high-value saves |
| **2. Static EDA Only** | Basic isolated bar plots missing behavioral segments & rule combinations | Uncovers **`K = 6` K-Means Personas**, **Ward/Average Dendrograms**, **PCA**, and **Top 10 Apriori Risk Rules** |
| **3. Black-Box Scripts** | Offline `.ipynb` files (often containing target leakage) | Leakage-verified pipeline powering a **real-time Flask + Plotly decision & intervention app** |

---

## 🔄 System Architecture

```mermaid
flowchart LR
    A["Raw Dataset<br/>(119,390 Rows)"] --> B["Phase 1: Cleaning &<br/>Leakage Removal"]
    B --> C["Cleaned Data<br/>(87,228 Rows, 36 Cols)"]
    C --> D["Phase 2: Unsupervised<br/>K-Means + Apriori + PCA"]
    C --> E["Phase 3: 5-Model<br/>Benchmark + Regression"]
    D --> F["JSON Summaries &<br/>13 High-Res Charts"]
    E --> G["Stacking Ensemble Pipeline<br/>(.joblib)"]
    F --> H["Flask Dashboard +<br/>POST /predict API"]
    G --> H
```

---

## 🛠️ Tech Stack

| Layer | Technologies Used | Purpose |
| :--- | :--- | :--- |
| 🐍 **Core & Data** | `Python 3.12`, `Pandas`, `NumPy` | Data auditing, imputation, outlier filtering, leakage prevention & feature engineering |
| 🤖 **Machine Learning** | `Scikit-Learn`, `Joblib` | `ColumnTransformer` preprocessing (`StandardScaler` + `OneHotEncoder`), 5 classifiers, `PolynomialFeatures`, model serialization |
| 🧩 **Pattern Mining** | `SciPy`, `MLxtend` | Agglomerative hierarchical linkage & dendrograms, Apriori frequent itemsets & association rules |
| 📈 **Notebook Visuals** | `Matplotlib`, `Seaborn` | High-resolution diagnostic plots exported with clean bold axis labels to `artifacts/` |
| 🌐 **Web Backend** | `Flask` | Fast startup artifact serving & real-time `POST /predict` JSON inference on port `5050` |
| 🎨 **Frontend & UX** | `Tailwind CSS`, `Plotly.js`, `HTML5 Canvas` | 7 switchable themes, animated particle hero, 3D flip click feedback, lightbox modal & interactive charts |

---

## 🔬 Phase-by-Phase Methodology

### 🧹 Phase 1: Data Cleaning, Leakage Prevention & Feature Engineering
Implemented in [notebooks/01_phase1_data_prep.ipynb](notebooks/01_phase1_data_prep.ipynb):
- **Missing Value Imputation:** `children → 0`, `country → 'Unknown'`, `agent → 0`, `company → 0`
- **Invalid & Duplicate Filtering (`32,162` rows removed):**
  - Zero-guest bookings (`adults + children + babies == 0`): **`180`** rows
  - Negative pricing (`adr < 0`): **`1`** row
  - Extreme outlier (`adr > 5000`): **`1`** row
  - Exact duplicate rows: **`31,980`** rows
- **🛡️ Strict Leakage Prevention:** Removed `reservation_status` and `reservation_status_date` (post-outcome variables that leak `is_canceled`).
- **⚙️ 6 Engineered Features:**
  - `total_guests = adults + children + babies`
  - `total_nights = stays_in_weekend_nights + stays_in_week_nights`
  - `room_changed = 1 if reserved_room_type != assigned_room_type else 0`
  - `prev_cancel_ratio = previous_cancellations / (previous_cancellations + previous_bookings_not_canceled + 1e-5)`
  - `expected_revenue = adr × total_nights`
  - `lead_time_group` binned into `0-7 days`, `8-30 days`, `31-90 days`, `91-180 days`, `180+ days`

<details>
<summary><b>📅 Expand Lead-Time Window Risk Summary</b></summary>

| Lead-Time Window | Bookings | Cancellations | Cancellation Rate | Revenue at Risk |
| :--- | :---: | :---: | :---: | :---: |
| `0-7 days` | 18,203 | 1,532 | **8.42%** | `$385,212.81` |
| `8-30 days` | 16,326 | 4,145 | **25.39%** | `$1,767,350.55` |
| `31-90 days` | 22,719 | 7,279 | **32.04%** | `$3,305,095.17` |
| `91-180 days` | 18,224 | 6,380 | **35.01%** | `$3,462,951.05` |
| `180+ days` | 11,756 | 4,672 | **39.74%** | `$2,558,033.40` |

</details>

---

### 🔍 Phase 2: Deep Pattern Discovery (Unsupervised Learning)
Implemented in [notebooks/02_phase2_pattern_discovery.ipynb](notebooks/02_phase2_pattern_discovery.ipynb):
- **K-Means Clustering (`k-means++`, Elbow + Silhouette on 10k sample):** Selected **`K = 6`** (`silhouette = 0.2546`):

| # | 🎭 Guest Persona | Bookings | Cancel Rate | Avg Lead Time | Avg ADR | Total Revenue at Risk |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **Far-Advance Speculative Bookers** | 13,194 | **39.81%** | 221.33d | `$95.48` | `$2,061,945.04` |
| 2 | **High-ADR Group & Family Travelers** | 12,748 | **38.12%** | 69.51d | `$184.85` | **`$3,603,008.46`** |
| 3 | **Serial Repeat Cancelers (Outlier)** | 39 | **33.33%** | 72.15d | `$73.80` | `$2,016.10` |
| 4 | **Extended-Stay Vacationers** | 8,450 | **29.82%** | 114.07d | `$92.56` | `$2,478,178.57` |
| 5 | **Last-Minute Short-Stay Travelers** | 40,926 | **22.24%** | 33.02d | `$86.56` | `$2,389,997.35` |
| 6 | **Engaged High-Request Planners** | 11,871 | **19.04%** | 71.71d | `$113.07` | `$943,497.46` |

- **Hierarchical Clustering (`n = 500` stratified sample):** Compared `ward` (`cophenetic = 0.4663`), `complete` (`0.5437`), and `average` (`0.7541`, `silhouette = 0.3139`).
- **Apriori Association Rule Mining (`min_support = 0.02`):** Top cancellation rule `{Channel_TA/TO, LeadTime_180+ days, Room_Same, Segment_Online TA} → Canceled` achieves **`54.40%` confidence** and **`1.9766x` lift**.
- **PCA Dimensionality Reduction:** `PC1` (`18.45%`) + `PC2` (`12.51%`) visualize cluster separation cleanly; **`10` components** retain **`91.80%`** total variance.

---

### 🏆 Phase 3: 5-Model Benchmark & Revenue Regression
Implemented in [notebooks/03_phase3_modeling.ipynb](notebooks/03_phase3_modeling.ipynb) using an **80/20 stratified split** (`69,782` train / `17,446` test) across **16 pre-arrival booking features**:

#### 🏅 5-Model Categorization Leaderboard

| Rank | Model | Train Acc | Test Acc | Precision | Recall | F1-Score | ROC-AUC | Log Loss | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **#1** | **Stacking Ensemble** *(RF + HistGB → LR)* | **81.49%** | **80.91%** | 0.7230 | **0.4969** | **0.5890** | **0.8409** | 0.4262 | ✅ **Selected Winner** |
| 🥈 #2 | **HistGradientBoosting** | 81.16% | 80.64% | 0.7218 | 0.4825 | 0.5784 | 0.8405 | **0.4221** | Rejected candidate |
| 🥉 #3 | **Random Forest** | 81.49% | 80.82% | **0.7373** | 0.4711 | 0.5748 | 0.8380 | 0.4277 | Rejected candidate |
| #4 | **Decision Tree** (`max_depth=12`) | 81.42% | 80.08% | 0.7045 | 0.4756 | 0.5679 | 0.8160 | 0.6804 | Rejected candidate |
| #5 | **Logistic Regression** | 78.71% | 78.80% | 0.7079 | 0.3911 | 0.5038 | 0.7991 | 0.4640 | Rejected candidate |

> **Why `Stacking Ensemble` Won:** Achieved the highest **Test Accuracy (`80.91%`)**, highest **ROC-AUC (`0.8409`)**, and highest **F1-Score (`0.5890`)** with only a **`0.58%`** train–test generalization gap.

#### 💵 Revenue Regression Comparison (`expected_revenue`)

| Regression Model | MAE | MSE | RMSE | R² Score |
| :--- | :---: | :---: | :---: | :---: |
| **Multiple Linear Regression** | `$80.79` | `22,665.57` | `$150.55` | `0.8357` |
| **Polynomial Regression (`degree=2`)** | **`$0.00`** | **`0.00`** | **`$0.00`** | **`1.0000`** |

<details>
<summary><b>🔝 Top 10 Predictive Features (Random Forest Importance)</b></summary>

1. `lead_time` (`0.1897`)
2. `total_of_special_requests` (`0.1281`)
3. `room_changed` (`0.0947`)
4. `market_segment_Online TA` (`0.0873`)
5. `adr` (`0.0713`)
6. `prev_cancel_ratio` (`0.0513`)
7. `total_nights` (`0.0435`)
8. `booking_changes` (`0.0384`)
9. `deposit_type_Non Refund` (`0.0370`)
10. `deposit_type_No Deposit` (`0.0324`)

</details>

---

## 📊 Notebook Chart Gallery

<table>
  <tr>
    <td width="50%" align="center">
      <b>📈 Lead-Time Cancellation Risk Curve</b><br/>
      <img src="artifacts/lead_time_risk_curve.png" alt="Lead Time Risk Curve"/>
    </td>
    <td width="50%" align="center">
      <b>🔥 Market Segment × Channel Heatmap</b><br/>
      <img src="artifacts/segment_channel_risk.png" alt="Segment Channel Heatmap"/>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>🧩 K-Means Elbow &amp; Silhouette Score</b><br/>
      <img src="artifacts/kmeans_elbow_silhouette.png" alt="KMeans Elbow Silhouette"/>
    </td>
    <td width="50%" align="center">
      <b>🌐 2D PCA Projection of Guest Personas</b><br/>
      <img src="artifacts/pca_clusters_2d.png" alt="PCA Clusters 2D"/>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>📊 5-Model Train vs. Test Accuracy</b><br/>
      <img src="artifacts/model_accuracy_comparison.png" alt="Model Accuracy Comparison"/>
    </td>
    <td width="50%" align="center">
      <b>🎯 Multi-Model ROC-AUC Curves</b><br/>
      <img src="artifacts/roc_auc_comparison.png" alt="ROC AUC Comparison"/>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>🧮 Best Model Confusion Matrix</b><br/>
      <img src="artifacts/best_model_confusion_matrix.png" alt="Best Model Confusion Matrix"/>
    </td>
    <td width="50%" align="center">
      <b>🔑 Top 10 Predictive Features</b><br/>
      <img src="artifacts/feature_importance.png" alt="Top 10 Features"/>
    </td>
  </tr>
</table>

<details>
<summary><b>🖼️ View Additional Phase 1 &amp; Phase 2 Diagnostic Charts (Missing Audit, Correlation Heatmap, Dendrogram, Apriori, PCA Scree)</b></summary>

| Chart | Preview |
| :--- | :---: |
| Missing Values Audit | ![Missing Values](artifacts/missing_values_audit.png) |
| Feature Correlation Heatmap | ![Correlation Heatmap](artifacts/correlation_heatmap.png) |
| Ward Hierarchical Dendrogram | ![Hierarchical Dendrogram](artifacts/hierarchical_dendrogram.png) |
| Apriori High-Risk Rules (Support vs. Confidence) | ![Apriori Risk Rules](artifacts/apriori_risk_rules.png) |
| PCA Scree & Cumulative Variance Plot | ![PCA Scree Plot](artifacts/pca_scree_plot.png) |

</details>

---

## 📁 Repository Structure

```text
Hotel-Booking-Cancellation-Prediction-System/
├── 🐍 app.py                                  # Flask backend server & POST /predict inference API
├── 📦 requirements.txt                        # Python dependencies
├── 📖 README.md                               # Project documentation & visual showcase
├── data/
│   ├── hotel_bookings.csv                     # Raw Kaggle hotel demand dataset (119,390 rows)
│   └── cleaned_hotel_bookings.csv             # Leakage-free engineered dataset (87,228 rows)
├── notebooks/
│   ├── 01_phase1_data_prep.ipynb              # Phase 1: Cleaning, leakage removal & features
│   ├── 02_phase2_pattern_discovery.ipynb      # Phase 2: EDA, K-Means, Hierarchical, Apriori & PCA
│   └── 03_phase3_modeling.ipynb               # Phase 3: 5-model comparison, regression & export
├── models/
│   └── best_cancellation_model.joblib         # Trained Stacking Ensemble sklearn pipeline
├── artifacts/
│   ├── phase1_summary.json                    # Phase 1 data prep & revenue audit metrics
│   ├── phase2_summary.json                    # Personas, Apriori rules, linkage & PCA summary
│   ├── phase3_summary.json                    # 5-model leaderboard, regression & dropdown options
│   ├── overview_charts_summary.json           # Seasonality, special requests, room & country metrics
│   └── *.png (13 charts)                      # High-resolution exported matplotlib figures
├── templates/
│   └── index.html                             # 3-stage interactive web UI (7 themes + 3D flip animations)
└── screenshots/
    ├── 01_hero_gold.png                       # Animated Hero Screen (Gold theme)
    ├── 02_problem_solution_dark.png           # Problem Statement & Solution (Dark theme)
    ├── 03_executive_overview.png              # 6 Overview Charts + Explanations (Light theme)
    ├── 04_risk_patterns_hotel.png             # Personas & Apriori Rules (Hotel theme)
    ├── 05_model_evaluation_ocean.png          # 5-Model Arena & Inspector (Ocean theme)
    └── 06_live_predictor_emerald.png          # Live Risk Gauge & Action Engine (Emerald theme)
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/fal11000/Hotel-Booking-Cancellation-Prediction-System.git
cd Hotel-Booking-Cancellation-Prediction-System
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Interactive Dashboard
```bash
python app.py
```
Open **http://127.0.0.1:5050** in your browser *(defaults to port `5050` to avoid macOS AirPlay Receiver conflicts on port `5000`; override via `PORT=8080 python app.py`)*.

### 4. Live Inference API (`POST /predict`)
Send booking attributes directly as JSON to get real-time risk probability, financial exposure, and operational interventions:

```bash
curl -X POST http://127.0.0.1:5050/predict \
  -H "Content-Type: application/json" \
  -d '{
    "hotel": "City Hotel",
    "lead_time": 240,
    "adr": 185,
    "total_guests": 3,
    "total_nights": 5,
    "deposit_type": "No Deposit",
    "market_segment": "Online TA",
    "distribution_channel": "TA/TO",
    "customer_type": "Transient",
    "reserved_room_type": "A",
    "room_changed": 0,
    "previous_cancellations": 2,
    "total_of_special_requests": 0,
    "booking_changes": 0,
    "is_repeated_guest": 0
  }'
```

**Sample Response (`200 OK`):**
```json
{
  "cancellation_probability": 0.9542,
  "cancellation_probability_pct": 95.42,
  "predicted_label": 1,
  "risk_level": "High Risk",
  "risk_tier": "high",
  "estimated_revenue_at_risk": 925.0,
  "recommended_action": "Require 25% advance deposit & send confirmation SMS 72h prior.",
  "model_used": "Stacking Ensemble"
}
```

---

<div align="center">

Built by **[Falansh Srivastava](https://github.com/fal11000)** • Predictive Analytics Capstone (`INT234`)

</div>

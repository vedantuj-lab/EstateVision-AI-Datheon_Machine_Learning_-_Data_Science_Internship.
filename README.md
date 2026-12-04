# EstateVision AI

**EstateVision AI** is a real estate intelligence and housing valuation platform built on the **California Housing Dataset**. Designed for institutional investors, housing analysts, and financial underwriting teams, it combines exploratory census analytics, domain-specific feature engineering, regularized regression benchmarking (`OLS`, `Ridge`, `Lasso` with `GridSearchCV`), `SHAP` explainability, interactive geographic market intelligence, a live Prediction Studio, and downloadable PDF executive reports.

---

## Core Capabilities

1. **Hero Valuation Showcase**
   - Architectural twilight cityscape backdrop with animated model benchmarks and a live floating **AI Prediction Preview Card** synced to the active Prediction Studio state.
2. **Data Analytics Center**
   - Dataset audit covering **20,640 California census blocks** (including handling of 207 missing `total_bedrooms` records via median imputation, IQR outlier winsorization, and `StandardScaler` normalization).
   - Interactive **Pearson Correlation Matrix** (`8×8` core signals or `14×14` full matrix) and **Regional Price Distribution** interquartile range visualization.
3. **Feature Engineering Lab**
   - Generates and visualizes 6 domain-specific predictors with live distribution histograms and target correlations:
     - **Rooms Per Household** (`Total Rooms / Households`)
     - **Bedrooms Ratio** (`Total Bedrooms / Total Rooms`)
     - **Population Per Household** (`Population / Households`)
     - **Income Per Room** (`Median Income / Rooms Per Household`)
     - **Luxury Score** (composite affluence & architectural spaciousness index)
     - **Location Wealth Index** (spatial decay kernel anchored to San Francisco Bay, Silicon Valley, and Coastal Southern California)
   - Includes a live pipeline toggle (`All 14 Features` vs `Raw 8 Only`) that retrains the models and updates all downstream metrics immediately.
4. **AI Model Training Center**
   - Benchmarks **Ordinary Least Squares (OLS)**, **Ridge Regression (L2)**, and **Lasso Regression (L1)** using **5-fold Cross-Validation (`GridSearchCV`)** across 12 regularization $\alpha$ values.
   - Displays a ranked **Model Leaderboard** (`RMSE`, `MAE`, `R²`, `5-Fold CV RMSE`, `Optimal α`, `Active Signals`) alongside four interactive diagnostic charts:
     - Actual vs Predicted scatter plot
     - Residual Error Analysis
     - Alpha Optimization Curve (`GridSearchCV`)
     - Ridge vs Lasso Coefficient Shrinkage comparison
5. **Explainable AI (SHAP) Dashboard**
   - Exact additive Linear SHAP attributions:
     - **Global Feature Importance** (`Mean |SHAP|`)
     - **SHAP Summary Beeswarm Plot** across holdout test observations
     - **Local Prediction Contribution Waterfall** breaking down how each feature shifts the valuation from the California baseline $\mathbb{E}[f(x)]$ to the final predicted price $\hat{y}$
6. **Market Intelligence & California Geo Heatmap**
   - Interactive California spatial map plotting census clusters by **Median Value** or **Location Wealth Index**, filterable by region (`Silicon Valley`, `San Francisco Bay`, `Los Angeles Basin`, `San Diego & OC Coast`, `Sacramento & Central`, `Northern Coast & Sierra`).
   - Clicking any cluster or investment hotspot card loads its parameters directly into the Prediction Studio.
7. **Prediction Studio**
   - Interactive sliders and numeric inputs for all 8 census parameters (`Median Income`, `House Age`, `Total Rooms`, `Total Bedrooms`, `Population`, `Households`, `Latitude`, `Longitude`) plus regional presets.
   - Outputs **Predicted Price**, **Confidence Score**, **Investment Potential**, **Risk Score**, **Property Grade**, and cross-model consensus (`OLS` vs `Ridge` vs `Lasso`).
8. **Executive Report Generator**
   - Client-side PDF dossier export (via `jsPDF`) summarizing property inputs, engineered ratios, predicted valuation, top SHAP influencing factors, model confidence, and tailored investment recommendations.

---

## Project Structure

```text
├── index.html                           # HTML shell & typography imports
├── src/
│   ├── App.tsx                          # Main EstateVision AI application container
│   ├── index.css                        # Tailwind CSS v4 theme & glassmorphism styles
│   ├── ml/
│   │   ├── californiaData.ts            # Stratified California Housing dataset & engineered features
│   │   └── mlEngine.ts                  # OLS, Ridge, Lasso (Coordinate Descent), 5-fold GridSearchCV & SHAP
│   └── components/
│       ├── TopNav.tsx                   # Single-row 3-zone navigation header
│       ├── HeroSection.tsx              # Cityscape hero, KPIs & live preview card
│       ├── DataAnalyticsCenter.tsx      # Preprocessing audit, correlation heatmap & regional prices
│       ├── FeatureEngineeringLab.tsx    # 6 engineered features & pipeline toggle
│       ├── ModelTrainingCenter.tsx      # Leaderboard, GridSearchCV & 4 diagnostic charts
│       ├── ExplainableAIDashboard.tsx   # SHAP summary beeswarm & prediction waterfall
│       ├── MarketIntelligenceSection.tsx# Interactive California map & investment hotspots
│       └── PredictionStudioAndReport.tsx# Valuation inputs, scorecards & PDF generator
└── python/                              # Python / Scikit-Learn / Streamlit companion pipeline
    ├── app.py                           # Streamlit dashboard with Plotly, Seaborn & SHAP
    ├── ml_pipeline.py                   # Scikit-Learn GridSearchCV & LinearExplainer module
    └── requirements.txt                 # Python package dependencies
```

---

## Running the Application

### 1. Interactive Web Platform (React + TypeScript + Vite)

```bash
npm install
npm run dev
```

Open `http://localhost:3000` in your browser. To verify production builds:

```bash
npm run lint
npm run build
```

### 2. Python & Streamlit Companion Pipeline

```bash
cd python
pip install -r requirements.txt
streamlit run app.py
```

---

## Color Palette

| Role | Color | Hex |
| :--- | :--- | :--- |
| Primary Structural | Deep Midnight Navy | `#0F172A` |
| Primary Accent | Emerald Teal | `#14B8A6` |
| Secondary Highlight | Golden Amber | `#F59E0B` |
| Canvas Background | Warm Pearl White | `#FAFAF8` |
| Glass Surface | Soft Glass Gray | `#F1F5F9` |

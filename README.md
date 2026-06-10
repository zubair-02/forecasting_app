# 📈 Time-Series Forecasting Benchmarking App

An interactive, local Streamlit dashboard designed to compare statistical AutoETS and machine-learning XGBoost models across 8 fundamental time-series patterns. The app features robust, leak-free feature engineering with recursive multi-step forecasting, difference-based detrending support, and clean visualizations.

## 🌟 Core Features

- **Dynamic Data Ingestion & Scaling**: Reads baseline cost data from `poc_16_groups.parquet`, aggregates resource costs, and automatically normalizes and scales them for real-world representation.
- **8 Simulated Data Patterns**: Inject structural variations directly into the baseline to test model behavior on:
  1. *Stationary* - Flat trend and constant variance.
  2. *Muted Spikes* - Baseline with random outliers.
  3. *Trend Seasonality* - Growing trend with weekly seasonal cycles.
  4. *Level Shift* - Sudden step changes in cost.
  5. *Intermittent Demand* - Zeros with sparse cost spikes.
  6. *Multi-Seasonal* - Superimposed weekly and monthly periods.
  7. *Structural Trend Bends* - Changing trend directions (upward then downward).
  8. *Volatility Shifts* - Varying noise standard deviations.
- **AutoETS Model Selection**: Performs grid search optimization over trend and seasonal options using Akaike Information Criterion (AIC) to pick the best fit.
- **XGBoost Recursive Forecasting**: 
  - **Leakage Protection**: Targets are shifted by 1 time step *before* computing rolling indicators (7-day/30-day mean & std).
  - **Detrending Option**: First-difference detrending to handle non-stationary shifts.
  - **Recursive Prediction**: Performs step-by-step rolling forecasts.
- **Interactive UI**: Custom glassmorphism metric cards highlighting the winner in green, Plotly lines backtesting, and XGBoost feature importance bar charts.

---

## 🛠️ Installation & Setup

### 1. Prerequisites
Make sure you have Python 3.8+ installed.

### 2. Clone and Setup Environment
Navigate to the directory and install dependencies:

```bash
# Install required libraries
pip install -r requirements.txt
```

---

## 🚀 Running the App

To run the Streamlit server, execute:

```bash
python -m streamlit run app.py
```

Open your browser to:
- **Local URL**: `http://localhost:8501`

---

## 📂 Project Structure

```
├── .gitignore               # Standard exclusions (caches, venvs, IDE configs)
├── README.md                # Documentation and setup guide
├── requirements.txt         # Core project dependencies
├── data_utils.py            # Data loading & pattern generation pipelines
├── app.py                   # Streamlit dashboard and modeling engine
├── validate_app.py          # Pipeline verification script
└── poc_16_groups.parquet   # Baseline workspace data
```

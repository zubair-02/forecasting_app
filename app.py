import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
import xgboost as xgb
import data_utils

# Set page config for a wider, clean dashboard layout
st.set_page_config(
    page_title="Forecasting Benchmarking App",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Custom CSS styling with Google Fonts, custom metrics, and hover transitions
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
}

.metric-container {
    display: flex;
    gap: 20px;
    margin-bottom: 25px;
}

.metric-card {
    flex: 1;
    background: rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(10px);
    border-radius: 12px;
    padding: 24px;
    border: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.15);
    transition: transform 0.3s ease, border-color 0.3s ease, box-shadow 0.3s ease;
}

.metric-card:hover {
    transform: translateY(-4px);
    border-color: rgba(255, 255, 255, 0.2);
    box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.25);
}

.metric-card.winner {
    border: 2px solid #2ecc71;
    background: rgba(46, 204, 113, 0.05);
    box-shadow: 0 8px 32px 0 rgba(46, 204, 113, 0.15);
}

.metric-title {
    font-size: 14px;
    color: #888888;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-weight: 600;
}

.metric-value {
    font-size: 38px;
    font-weight: 700;
    margin: 8px 0;
    color: #f8fafc;
}

.winner-badge {
    background-color: #2ecc71;
    color: #ffffff;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    display: inline-block;
    box-shadow: 0 2px 10px rgba(46, 204, 113, 0.3);
}

.loser-badge {
    background-color: #e74c3c;
    color: #ffffff;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    display: inline-block;
    opacity: 0.7;
}
</style>
""", unsafe_allow_html=True)

# Helper function to grid-search AutoETS model
def fit_auto_ets(train_series, horizon):
    best_aic = float('inf')
    best_fit = None
    
    # Define combinations to test
    configs = [
        {'trend': None, 'seasonal': None},
        {'trend': 'add', 'seasonal': None},
    ]
    if len(train_series) >= 14:
        configs.append({'trend': None, 'seasonal': 'add', 'seasonal_periods': 7})
        configs.append({'trend': 'add', 'seasonal': 'add', 'seasonal_periods': 7})
        
    for config in configs:
        try:
            model = ETSModel(
                train_series,
                error='add',
                trend=config.get('trend'),
                seasonal=config.get('seasonal'),
                seasonal_periods=config.get('seasonal_periods')
            )
            fit_res = model.fit(disp=False)
            if fit_res.aic < best_aic:
                best_aic = fit_res.aic
                best_fit = fit_res
        except Exception:
            continue
            
    if best_fit is None:
        try:
            model = ETSModel(train_series, error='add', trend=None, seasonal=None)
            best_fit = model.fit(disp=False)
        except Exception:
            # Absolute fallback to mean of training series
            return np.full(horizon, train_series.mean())
            
    return best_fit.forecast(steps=horizon).values

# Helper function to perform feature engineering and train recursive XGBoost model
def forecast_xgboost(df, train_len, horizon, detrend=False):
    df_train = df.iloc[:train_len].copy()
    df_test = df.iloc[train_len:train_len+horizon].copy()
    
    # Feature engineering logic ensuring target shifting is done BEFORE rolling operations
    def add_features(data_df):
        df_feats = data_df.copy()
        # Shift target by 1 step to prevent leak
        df_feats['shifted_cost'] = df_feats['cost'].shift(1)
        
        # 7-day and 30-day windows rolling mean and std on shifted target
        df_feats['roll_mean_7'] = df_feats['shifted_cost'].rolling(7, min_periods=1).mean()
        df_feats['roll_std_7'] = df_feats['shifted_cost'].rolling(7, min_periods=1).std().fillna(0)
        df_feats['roll_mean_30'] = df_feats['shifted_cost'].rolling(30, min_periods=1).mean()
        df_feats['roll_std_30'] = df_feats['shifted_cost'].rolling(30, min_periods=1).std().fillna(0)
        
        # Date parts
        df_feats['day_of_week'] = df_feats['date'].dt.dayofweek
        df_feats['month'] = df_feats['date'].dt.month
        df_feats['is_weekend'] = df_feats['day_of_week'].isin([5, 6]).astype(int)
        
        return df_feats

    # Add features on the train set
    df_train_feats = add_features(df_train)
    
    # Support difference-based detrending
    if detrend:
        df_train_feats['target'] = df_train_feats['cost'].diff()
    else:
        df_train_feats['target'] = df_train_feats['cost']
        
    df_train_fit = df_train_feats.dropna().copy()
    
    feature_cols = ['roll_mean_7', 'roll_std_7', 'roll_mean_30', 'roll_std_30', 'day_of_week', 'month', 'is_weekend']
    X_train = df_train_fit[feature_cols]
    y_train = df_train_fit['target']
    
    # Train regressor
    model = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    
    # Store importances
    importance = dict(zip(feature_cols, model.feature_importances_))
    
    # Recursive Forecasting loop
    running_df = df_train.copy()
    forecasts = []
    
    for i in range(horizon):
        test_row = df_test.iloc[[i]].copy()
        test_row['cost'] = np.nan
        running_df = pd.concat([running_df, test_row], ignore_index=True)
        
        # Compute features dynamically on updated series
        running_feats = add_features(running_df)
        current_features = running_feats.iloc[[-1]][feature_cols]
        
        pred = model.predict(current_features)[0]
        
        if detrend:
            # Reconstruct prediction: y_t = y_{t-1} + diff_t
            last_cost = running_df.iloc[-2]['cost']
            pred_cost = last_cost + pred
        else:
            pred_cost = pred
            
        pred_cost = max(0.0, pred_cost) # cost is non-negative
        running_df.loc[running_df.index[-1], 'cost'] = pred_cost
        forecasts.append(pred_cost)
        
    return np.array(forecasts), importance

# Cached modeling execution pipeline
@st.cache_data
def run_models_cached(pattern_name, horizon, detrend):
    df = data_utils.get_pattern_data(pattern_name)
    train_len = len(df) - horizon
    
    # AutoETS
    train_series = pd.Series(df['cost'].values[:train_len], index=df['date'].values[:train_len])
    train_series.index.freq = 'D'
    auto_ets_pred = fit_auto_ets(train_series, horizon)
    
    # XGBoost
    xgb_pred, importance = forecast_xgboost(df, train_len, horizon, detrend=detrend)
    
    # Calculate errors on holdout/test split
    actuals = df['cost'].values[train_len:train_len+horizon]
    ets_rmse = np.sqrt(np.mean((actuals - auto_ets_pred) ** 2))
    xgb_rmse = np.sqrt(np.mean((actuals - xgb_pred) ** 2))
    
    return df, auto_ets_pred, xgb_pred, importance, ets_rmse, xgb_rmse


# --- FRONTEND UI / DASHBOARD ---

# Header Section
st.markdown("""
<div style="background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); padding: 32px; border-radius: 16px; margin-bottom: 28px; border: 1px solid rgba(255,255,255,0.1)">
    <h1 style="color: white; margin: 0; font-family: 'Outfit', sans-serif; font-weight: 700; font-size: 32px;">📈 Time-Series Benchmarking Dashboard</h1>
    <p style="color: #cbd5e1; margin: 8px 0 0 0; font-family: 'Outfit', sans-serif; font-size: 16px;">
        Explore statistical AutoETS and machine-learning XGBoost algorithms across 8 fundamental patterns. Custom feature engineering has been built with target shifting to ensure zero data leakage.
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar Layout
st.sidebar.markdown("<h2 style='font-family: Outfit; font-weight: 600;'>Controls</h2>", unsafe_allow_html=True)

pattern_name = st.sidebar.selectbox(
    "Select Data Pattern",
    options=[
        "Stationary", 
        "Muted Spikes", 
        "Trend Seasonality", 
        "Level Shift", 
        "Intermittent Demand", 
        "Multi-Seasonal", 
        "Structural Trend Bends", 
        "Volatility Shifts"
    ],
    index=0
)

horizon = st.sidebar.select_slider(
    "Forecast Horizon (Days)",
    options=[7, 14, 30],
    value=14
)

# Detrend checkbox: default to checked for Trend Bends and Trend Seasonality
default_detrend = (pattern_name in ["Structural Trend Bends", "Trend Seasonality"])
detrend = st.sidebar.checkbox(
    "Enable XGBoost Detrending (Differencing)",
    value=default_detrend,
    help="When enabled, XGBoost will fit on first-differenced target costs and recursively reconstruct predictions to handle non-stationary trends."
)

st.sidebar.markdown("---")
st.sidebar.info(
    "💡 **AutoETS** runs statistical selection via AIC minimisation.\n\n"
    "⚙️ **XGBoost** features are built on shifted target values to prevent leakage."
)

# Run cached pipeline
df, auto_ets_pred, xgb_pred, importance, ets_rmse, xgb_rmse = run_models_cached(pattern_name, horizon, detrend)
train_len = len(df) - horizon

# Main Layout
col_m1, col_m2 = st.columns(2)

with col_m1:
    is_ets_winner = ets_rmse <= xgb_rmse
    winner_class = "winner" if is_ets_winner else ""
    badge_html = "<div class='winner-badge'>🏆 Winner</div>" if is_ets_winner else "<div class='loser-badge'>RMSE</div>"
    st.markdown(f"""
    <div class="metric-card {winner_class}">
        <div class="metric-title">AutoETS RMSE</div>
        <div class="metric-value">{ets_rmse:.4f}</div>
        {badge_html}
    </div>
    """, unsafe_allow_html=True)

with col_m2:
    is_xgb_winner = xgb_rmse < ets_rmse
    winner_class = "winner" if is_xgb_winner else ""
    badge_html = "<div class='winner-badge'>🏆 Winner</div>" if is_xgb_winner else "<div class='loser-badge'>RMSE</div>"
    st.markdown(f"""
    <div class="metric-card {winner_class}">
        <div class="metric-title">XGBoost RMSE</div>
        <div class="metric-value">{xgb_rmse:.4f}</div>
        {badge_html}
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Graph section
fig = go.Figure()

# Historical Training Actuals
fig.add_trace(go.Scatter(
    x=df['date'].iloc[:train_len],
    y=df['cost'].iloc[:train_len],
    mode='lines',
    name='Historical Actuals (Train)',
    line=dict(color='#94a3b8', width=2.5)
))

# Historical Test Actuals
fig.add_trace(go.Scatter(
    x=df['date'].iloc[train_len:],
    y=df['cost'].iloc[train_len:],
    mode='lines',
    name='Historical Actuals (Test/Holdout)',
    line=dict(color='#475569', width=2.5)
))

# AutoETS Forecast
fig.add_trace(go.Scatter(
    x=df['date'].iloc[train_len:],
    y=auto_ets_pred,
    mode='lines',
    name='AutoETS Forecast',
    line=dict(color='#3498db', width=2.5, dash='dash')
))

# XGBoost Forecast
fig.add_trace(go.Scatter(
    x=df['date'].iloc[train_len:],
    y=xgb_pred,
    mode='lines',
    name='XGBoost Forecast',
    line=dict(color='#e74c3c', width=2.5, dash='dash')
))

fig.update_layout(
    title=dict(
        text=f"Model Backtest: {pattern_name} Pattern ({horizon} Days Horizon)",
        font=dict(size=18, family="Outfit", weight=600)
    ),
    xaxis_title="Date",
    yaxis_title="Cost",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    hovermode="x unified",
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font_family="Outfit",
    margin=dict(l=20, r=20, t=80, b=20),
    height=480
)
fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(255,255,255,0.07)')
fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(255,255,255,0.07)')

st.plotly_chart(fig, width='stretch')

# Feature Importance & Details Section
col_left, col_right = st.columns([1, 1])

with col_left:
    st.markdown("<h3 style='font-family: Outfit; font-weight: 600;'>XGBoost Feature Importance</h3>", unsafe_allow_html=True)
    
    # Sort and take top 5
    imp_df = pd.DataFrame(list(importance.items()), columns=['Feature', 'Importance'])
    imp_df = imp_df.sort_values(by='Importance', ascending=True).tail(5)
    
    fig_imp = px.bar(
        imp_df,
        x='Importance',
        y='Feature',
        orientation='h',
        color_discrete_sequence=['#f39c12'],
        labels={'Importance': 'Importance Weight', 'Feature': 'Features'}
    )
    
    fig_imp.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_family="Outfit",
        margin=dict(l=20, r=20, t=10, b=10),
        height=320,
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
    )
    
    st.plotly_chart(fig_imp, width='stretch')

with col_right:
    st.markdown("<h3 style='font-family: Outfit; font-weight: 600;'>Comparative Summary</h3>", unsafe_allow_html=True)
    st.markdown(f"""
    For the **{pattern_name}** pattern over a **{horizon}-day** testing window:
    
    * **AutoETS RMSE:** `{ets_rmse:.4f}`
    * **XGBoost RMSE:** `{xgb_rmse:.4f}`
    * **Winner:** **{'AutoETS' if is_ets_winner else 'XGBoost'}**
    
    #### Structural Behavior Check:
    
    * **Autoregressive Features:** Notice that XGBoost relies heavily on rolling windows (`roll_mean_7` & `roll_mean_30`).
    * **Detrending Influence:** With detrending **{'enabled' if detrend else 'disabled'}**, XGBoost is fitted on **{'first-differenced target costs' if detrend else 'raw target costs'}**. For highly trended or structural bending patterns, detrending avoids major out-of-sample drift.
    * **ETS Adaptability:** AutoETS adapts dynamically by selecting trends and seasonal components via AIC, which is highly robust for seasonal patterns but can struggle with sudden spikes or structural shifts.
    """)

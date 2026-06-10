import pandas as pd
import numpy as np
import os

def load_baseline_stats(file_path="poc_16_groups.parquet"):
    """
    Read the baseline parquet data and extract mean and standard deviation of cost.
    If the file does not exist, fall back to default baseline values.
    """
    try:
        if os.path.exists(file_path):
            df = pd.read_parquet(file_path)
            # Standardize date column
            df['date'] = pd.to_datetime(df['date'])
            
            # Determine active cost column
            cost_col = 'perdaycost'
            if 'incurredcost' in df.columns and df['incurredcost'].sum() > 0:
                cost_col = 'incurredcost'
                
            # Group by date and calculate total cost
            df_daily = df.groupby('date')[cost_col].sum().reset_index()
            mean_cost = df_daily[cost_col].mean()
            std_cost = df_daily[cost_col].std()
            
            # If the mean is very small, scale it up to around 100.0 for user display realism
            if mean_cost < 10.0 and mean_cost > 0:
                scale_factor = 100.0 / mean_cost
                mean_cost *= scale_factor
                std_cost *= scale_factor
            
            # Prevent zero or nan standard deviation
            if pd.isna(std_cost) or std_cost == 0:
                std_cost = mean_cost * 0.15
            return mean_cost, std_cost
        else:
            return 120.0, 18.0
    except Exception as e:
        # Silently fall back to reasonable defaults if reading fails
        return 120.0, 18.0

def generate_base_dataframe(periods=180):
    """
    Generate a baseline date index starting from 2026-01-01.
    """
    start_date = pd.to_datetime('2026-01-01')
    dates = pd.date_range(start=start_date, periods=periods, freq='D')
    return pd.DataFrame({'date': dates})

def pattern_stationary(df, mean_val, std_val):
    np.random.seed(42)
    df_out = df.copy()
    noise = np.random.normal(0, std_val * 0.2, len(df))
    df_out['cost'] = mean_val + noise
    df_out['cost'] = df_out['cost'].clip(lower=1.0)
    return df_out

def pattern_muted_spikes(df, mean_val, std_val):
    np.random.seed(42)
    df_out = pattern_stationary(df, mean_val, std_val)
    n = len(df_out)
    # Inject positive outliers in 2% of the sequence
    spike_indices = np.random.choice(n, size=max(1, int(n * 0.02)), replace=False)
    for idx in spike_indices:
        df_out.loc[idx, 'cost'] += np.random.uniform(4.0, 7.0) * std_val
    return df_out

def pattern_trend_seasonality(df, mean_val, std_val):
    np.random.seed(42)
    df_out = df.copy()
    n = len(df_out)
    
    # Linear upward trend
    trend = np.linspace(mean_val * 0.6, mean_val * 1.6, n)
    
    # Weekly seasonality: weekly period of 7 days
    day_of_week = df_out['date'].dt.dayofweek.values
    # Weekend cost drop by 35%, weekday normal/slight elevation
    seasonal = np.where(day_of_week >= 5, -0.3 * mean_val, 0.1 * mean_val)
    
    noise = np.random.normal(0, std_val * 0.15, n)
    df_out['cost'] = trend + seasonal + noise
    df_out['cost'] = df_out['cost'].clip(lower=1.0)
    return df_out

def pattern_level_shift(df, mean_val, std_val):
    np.random.seed(42)
    df_out = df.copy()
    n = len(df_out)
    midpoint = int(n * 0.5)
    
    levels = np.zeros(n)
    levels[:midpoint] = mean_val
    levels[midpoint:] = mean_val * 1.65  # Sudden 65% increase
    
    noise = np.random.normal(0, std_val * 0.2, n)
    df_out['cost'] = levels + noise
    df_out['cost'] = df_out['cost'].clip(lower=1.0)
    return df_out

def pattern_intermittent_demand(df, mean_val, std_val):
    np.random.seed(42)
    df_out = df.copy()
    n = len(df_out)
    
    # Demand occurrences (85% zeros, 15% sparse events)
    demand_occurs = np.random.binomial(1, 0.15, n)
    # Exponentially distributed positive costs
    demand_size = np.random.exponential(mean_val, n) + mean_val * 0.5
    
    df_out['cost'] = demand_occurs * demand_size
    return df_out

def pattern_multi_seasonal(df, mean_val, std_val):
    np.random.seed(42)
    df_out = df.copy()
    n = len(df_out)
    
    # Multi-seasonality terms (weekly + monthly)
    t = np.arange(n)
    weekly_season = 0.2 * mean_val * np.sin(2 * np.pi * t / 7.0)
    monthly_season = 0.15 * mean_val * np.sin(2 * np.pi * t / 30.0)
    
    noise = np.random.normal(0, std_val * 0.15, n)
    df_out['cost'] = mean_val + weekly_season + monthly_season + noise
    df_out['cost'] = df_out['cost'].clip(lower=1.0)
    return df_out

def pattern_structural_trend_bends(df, mean_val, std_val):
    np.random.seed(42)
    df_out = df.copy()
    n = len(df_out)
    bend_point = int(n * 0.45)
    
    trend = np.zeros(n)
    # Phase 1: Upward trend
    trend[:bend_point] = np.linspace(mean_val * 0.8, mean_val * 1.8, bend_point)
    # Phase 2: Downward trend
    trend[bend_point:] = np.linspace(mean_val * 1.8, mean_val * 0.5, n - bend_point)
    
    # Add weekly seasonality to complicate XGBoost's work
    day_of_week = df_out['date'].dt.dayofweek.values
    seasonal = np.where(day_of_week >= 5, -0.2 * mean_val, 0.05 * mean_val)
    
    noise = np.random.normal(0, std_val * 0.12, n)
    df_out['cost'] = trend + seasonal + noise
    df_out['cost'] = df_out['cost'].clip(lower=1.0)
    return df_out

def pattern_volatility_shifts(df, mean_val, std_val):
    np.random.seed(42)
    df_out = df.copy()
    n = len(df_out)
    midpoint = int(n * 0.5)
    
    noise = np.zeros(n)
    # First half: low noise
    noise[:midpoint] = np.random.normal(0, std_val * 0.05, midpoint)
    # Second half: high noise
    noise[midpoint:] = np.random.normal(0, std_val * 0.7, n - midpoint)
    
    df_out['cost'] = mean_val + noise
    df_out['cost'] = df_out['cost'].clip(lower=1.0)
    return df_out

def get_pattern_data(pattern_name, file_path="poc_16_groups.parquet", periods=180):
    """
    Generate dataset corresponding to the specified pattern.
    """
    mean_val, std_val = load_baseline_stats(file_path)
    df = generate_base_dataframe(periods)
    
    patterns = {
        "Stationary": pattern_stationary,
        "Muted Spikes": pattern_muted_spikes,
        "Trend Seasonality": pattern_trend_seasonality,
        "Level Shift": pattern_level_shift,
        "Intermittent Demand": pattern_intermittent_demand,
        "Multi-Seasonal": pattern_multi_seasonal,
        "Structural Trend Bends": pattern_structural_trend_bends,
        "Volatility Shifts": pattern_volatility_shifts
    }
    
    if pattern_name in patterns:
        return patterns[pattern_name](df, mean_val, std_val)
    else:
        raise ValueError(f"Pattern {pattern_name} not recognized.")

import pandas as pd
import numpy as np
import data_utils
from app import fit_auto_ets, forecast_xgboost

def validate_pipeline():
    patterns = [
        "Stationary", "Muted Spikes", "Trend Seasonality", "Level Shift",
        "Intermittent Demand", "Multi-Seasonal", "Structural Trend Bends", "Volatility Shifts"
    ]
    
    print("Starting validation of forecasting pipelines...")
    for pattern in patterns:
        print(f"\n--- Testing Pattern: {pattern} ---")
        try:
            # Generate dataset
            df = data_utils.get_pattern_data(pattern)
            assert df.shape == (180, 2), f"Expected shape (180, 2), got {df.shape}"
            assert list(df.columns) == ['date', 'cost'], f"Expected columns ['date', 'cost'], got {list(df.columns)}"
            print(f"  [OK] Data generation success. Mean cost: {df['cost'].mean():.2f}")
            
            # Split into train/test
            horizon = 14
            train_len = len(df) - horizon
            df_train = df.iloc[:train_len]
            
            # Test AutoETS
            train_series = pd.Series(df_train['cost'].values, index=df_train['date'])
            train_series.index.freq = 'D'
            ets_pred = fit_auto_ets(train_series, horizon)
            assert len(ets_pred) == horizon, f"Expected AutoETS forecast length {horizon}, got {len(ets_pred)}"
            assert not np.isnan(ets_pred).any(), "AutoETS forecast contains NaNs"
            print("  [OK] AutoETS forecast success.")
            
            # Test XGBoost (with and without detrending)
            for detrend in [False, True]:
                xgb_pred, importance = forecast_xgboost(df, train_len, horizon, detrend=detrend)
                assert len(xgb_pred) == horizon, f"Expected XGBoost forecast length {horizon}, got {len(xgb_pred)}"
                assert not np.isnan(xgb_pred).any(), f"XGBoost forecast contains NaNs (detrend={detrend})"
                assert len(importance) > 0, "XGBoost feature importances are empty"
                print(f"  [OK] XGBoost forecast success (detrend={detrend}). Importance cols: {list(importance.keys())}")
                
        except Exception as e:
            print(f"  [ERROR] Failed for pattern {pattern}: {e}")
            raise e
            
    print("\nAll pipelines successfully validated!")

if __name__ == '__main__':
    validate_pipeline()

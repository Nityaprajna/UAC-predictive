import pandas as pd
import numpy as np

def engineer_features(df):
    """
    Create lag features, rolling statistics, net placement pressure, and calendar features.
    """
    df = df.copy()
    
    # Identify key columns
    date_col = next((col for col in df.columns if 'date' in col.lower()), None)
    hhs_col = next((col for col in df.columns if 'hhs' in col.lower() and 'care' in col.lower()), None)
    discharge_col = next((col for col in df.columns if 'discharge' in col.lower()), None)
    transfer_col = next((col for col in df.columns if 'transfer' in col.lower() or 'cbp' in col.lower()), None)
    
    if date_col:
        # Sort by date just to be sure
        df.sort_values(by=date_col, inplace=True)
        
        # Calendar features
        df['day_of_week'] = df[date_col].dt.dayofweek
        df['month'] = df[date_col].dt.month
        df['day_of_month'] = df[date_col].dt.day
        df['week_of_year'] = df[date_col].dt.isocalendar().week.astype(int)
        
    if hhs_col:
        # Lag features for HHS
        for lag in [1, 7, 14, 28]:
            df[f'HHS_lag_{lag}'] = df[hhs_col].shift(lag)
            
        # Rolling statistics for HHS
        for window in [7, 14]:
            df[f'HHS_rolling_mean_{window}'] = df[hhs_col].rolling(window=window).mean()
            df[f'HHS_rolling_std_{window}'] = df[hhs_col].rolling(window=window).std()
            
    if discharge_col:
        # Lag features for Discharges
        for lag in [1, 7, 14]:
            df[f'Discharge_lag_{lag}'] = df[discharge_col].shift(lag)
            
        # Rolling statistics for Discharges
        for window in [7, 14]:
            df[f'Discharge_rolling_mean_{window}'] = df[discharge_col].rolling(window=window).mean()
            
    if transfer_col and discharge_col:
        # Flow features
        df['net_pressure'] = df[transfer_col] - df[discharge_col]
        # Avoid division by zero
        df['transfer_discharge_ratio'] = df[transfer_col] / df[discharge_col].replace(0, np.nan)
        
    if transfer_col:
        df['transfer_rolling_mean_7'] = df[transfer_col].rolling(window=7).mean()
        
    return df

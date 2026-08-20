import numpy as np

def calculate_mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def calculate_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred)**2))

def calculate_mape(y_true, y_pred):
    # Avoid division by zero
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def calculate_wape(y_true, y_pred):
    sum_abs_error = np.sum(np.abs(y_true - y_pred))
    sum_actuals = np.sum(np.abs(y_true))
    if sum_actuals == 0:
        return np.nan
    return (sum_abs_error / sum_actuals) * 100

def evaluate_forecast(y_true, y_pred):
    """
    Returns a dictionary of evaluation metrics.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Remove nans if any
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return {}
        
    return {
        'MAE': calculate_mae(y_true, y_pred),
        'RMSE': calculate_rmse(y_true, y_pred),
        'MAPE': calculate_mape(y_true, y_pred),
        'WAPE': calculate_wape(y_true, y_pred)
    }

def walk_forward_validation(df, date_col, train_years, val_year, model_func):
    """
    Example walk-forward structure using train/val years as defined:
    Training: 2023
    Validation: 2024
    """
    train_df = df[df[date_col].dt.year.isin(train_years)]
    val_df = df[df[date_col].dt.year == val_year]
    
    # Logic to train and evaluate would go here.
    pass

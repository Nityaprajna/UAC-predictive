import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
# from sklearn.ensemble import HistGradientBoostingRegressor # Optional
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

class ForecastingModels:
    def __init__(self, target_col, features=None):
        self.target_col = target_col
        self.features = features if features else []
        self.models = {}
        
    def fit_naive(self, train_df):
        # Naive forecast = last observed value
        # Doesn't need fitting, but we store it for consistency
        self.models['Naive'] = {'type': 'naive'}
        
    def predict_naive(self, last_value, steps):
        return np.repeat(last_value, steps)
        
    def fit_moving_average(self, train_df, window=7):
        self.models['MovingAverage'] = {'type': 'ma', 'window': window}
        
    def predict_moving_average(self, recent_values, steps, window=7):
        # A simple moving average forecast over steps
        preds = []
        history = list(recent_values[-window:])
        for _ in range(steps):
            pred = np.mean(history[-window:])
            preds.append(pred)
            history.append(pred)
        return np.array(preds)
        
    def fit_arima(self, train_df, order=(5,1,0)):
        model = ARIMA(train_df[self.target_col].dropna(), order=order)
        self.models['ARIMA'] = model.fit()
        
    def predict_arima(self, steps):
        if 'ARIMA' in self.models:
            return self.models['ARIMA'].forecast(steps=steps)
        return None
        
    def fit_random_forest(self, train_df):
        df_clean = train_df.dropna(subset=[self.target_col] + self.features)
        X = df_clean[self.features]
        y = df_clean[self.target_col]
        
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X, y)
        self.models['RandomForest'] = rf
        
    def predict_random_forest(self, test_features):
        if 'RandomForest' in self.models:
            return self.models['RandomForest'].predict(test_features)
        return None
        
    def fit_gradient_boosting(self, train_df):
        df_clean = train_df.dropna(subset=[self.target_col] + self.features)
        X = df_clean[self.features]
        y = df_clean[self.target_col]
        
        gb = GradientBoostingRegressor(n_estimators=100, random_state=42)
        gb.fit(X, y)
        self.models['GradientBoosting'] = gb
        
    def predict_gradient_boosting(self, test_features):
        if 'GradientBoosting' in self.models:
            return self.models['GradientBoosting'].predict(test_features)
        return None

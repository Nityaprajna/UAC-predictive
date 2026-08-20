# Research Paper: UAC Predictive Forecasting

## 1. Abstract
Briefly explain the problem, dataset, methodology, models, results, and operational significance.

## 2. Introduction
Explain why reactive planning is insufficient in managing HHS care loads.

## 3. Problem Statement
Define the specific operational problem: forecasting future HHS care loads and discharge demand to provide advance warning for capacity stress.

## 4. Dataset Description
Detail the source dataset (1,170 rows, cleaned to 720 observations) spanning 2023–2025. Explain all six columns including HHS Care, Discharges, and CBP transfers.

## 5. Data Preprocessing
Describe how completely empty rows were removed, date parsing, chronological sorting, and how missing reporting dates were differentiated from true missing values without blind interpolation.

## 6. Exploratory Data Analysis
Highlight trends in HHS care load, intake, transfers, and discharges. Note correlations, seasonality, and volatility.

## 7. Feature Engineering
Detail the creation of lag features, rolling averages, net placement pressure, and calendar features. Explain why Net Pressure is the most important derived variable.

## 8. Forecasting Methodology
Discuss the models compared: Naïve, Moving Average, ARIMA, SARIMA, Random Forest, and Gradient Boosting.

## 9. Model Evaluation
Present the walk-forward validation methodology. Detail the evaluation metrics used: MAE, RMSE, MAPE, and WAPE.

## 10. Results
Identify the best-performing model based on out-of-sample performance.

## 11. Streamlit Decision-Support System
Explain how the forecast is deployed to users via the interactive dashboard, enabling scenario analysis and capacity risk evaluation.

## 12. Recommendations
Convert model results into operational recommendations for staffing and placement processing.

## 13. Limitations
Discuss constraints, such as data gaps or assumptions around exogenous variables.

## 14. Conclusion
Summarize the transition from descriptive analytics to proactive predictive analytics.

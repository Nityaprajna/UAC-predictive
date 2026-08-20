import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="UAC Predictive Forecasting", layout="wide")

# --- HEADER ---
st.title("UAC Predictive Forecasting")
st.subheader("Care Load & Placement Demand Intelligence")

# --- SIDEBAR ---
st.sidebar.header("Configuration")
horizon_options = {
    "7 Days": 7,
    "14 Days": 14,
    "30 Days": 30
}
selected_horizon_label = st.sidebar.selectbox("Forecast Horizon", options=list(horizon_options.keys()))
horizon_days = horizon_options[selected_horizon_label]

model_options = ["Gradient Boosting", "Random Forest", "SARIMA", "ARIMA", "Moving Average", "Naïve"]
selected_model = st.sidebar.selectbox("Model Selection", options=model_options)

capacity_threshold = st.sidebar.number_input("Capacity Threshold", min_value=1000, max_value=10000, value=2700, step=100)

st.sidebar.markdown("### Scenarios")
scenario = st.sidebar.selectbox("Scenario", ["Baseline", "+10% Transfers", "+20% Transfers", "-10% Discharges"])

# Mock Data Generation (Since real data is not loaded yet)
@st.cache_data
def get_mock_data():
    dates = pd.date_range(start='2023-01-01', end=datetime.date.today(), freq='D')
    care_load = np.random.normal(loc=2500, scale=50, size=len(dates)).astype(int)
    return pd.DataFrame({'Date': dates, 'HHS Care Load': care_load})

df = get_mock_data()
current_care_load = df['HHS Care Load'].iloc[-1]
forecast_care_load = int(current_care_load + np.random.normal(loc=100, scale=30))
forecast_discharge = int(np.random.normal(loc=80, scale=10))

# --- KPI CARDS ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(label="Current Care Load", value=f"{current_care_load:,}")
with col2:
    st.metric(label=f"{selected_horizon_label} Forecast", value=f"{forecast_care_load:,}", delta=f"{forecast_care_load - current_care_load}")
with col3:
    st.metric(label=f"Expected Discharges ({selected_horizon_label})", value=f"{forecast_discharge:,}")
with col4:
    # Capacity risk
    if forecast_care_load > capacity_threshold:
        risk_level = "🚨 High Risk"
    elif forecast_care_load > capacity_threshold * 0.9:
        risk_level = "⚠️ Elevated Risk"
    else:
        risk_level = "✅ Low Risk"
    st.metric(label="Capacity Status", value=risk_level)

st.divider()

# --- HISTORICAL CHART ---
st.markdown("### Historical HHS Care Load")
st.line_chart(df.set_index('Date')['HHS Care Load'])

# --- FORECAST & UNCERTAINTY ---
st.markdown(f"### Future Care Load Forecast ({selected_model})")
# Mock forecast generation
future_dates = pd.date_range(start=df['Date'].iloc[-1] + pd.Timedelta(days=1), periods=horizon_days, freq='D')
future_means = np.linspace(current_care_load, forecast_care_load, horizon_days)
lower_bound = future_means - 90
upper_bound = future_means + 125

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df['Date'].iloc[-30:], df['HHS Care Load'].iloc[-30:], label='Historical')
ax.plot(future_dates, future_means, label='Forecast', color='orange')
ax.fill_between(future_dates, lower_bound, upper_bound, color='orange', alpha=0.3, label='95% Confidence Interval')
ax.axhline(capacity_threshold, color='red', linestyle='--', label='Capacity Threshold')
ax.legend()
st.pyplot(fig)

# --- CAPACITY RISK SECTION ---
st.markdown("### Capacity Risk Analysis")
prob_breach = 0
if forecast_care_load > capacity_threshold:
    prob_breach = 85
elif upper_bound[-1] > capacity_threshold:
    prob_breach = 35
else:
    prob_breach = 5

st.progress(prob_breach / 100)
st.write(f"Capacity Breach Probability: **{prob_breach}%**")

if prob_breach > 50:
    st.error(f"⚠ Capacity pressure expected within {horizon_days} days. Surge Lead Time: {max(1, horizon_days - 3)} days.")
else:
    st.success("Sufficient capacity expected for the forecast horizon.")

# --- DISCHARGE DEMAND ---
st.markdown("### Discharge Demand Forecast")
st.bar_chart(pd.Series(np.random.normal(loc=85, scale=10, size=horizon_days).astype(int), index=future_dates))

# --- SCENARIO COMPARISON ---
st.markdown("### Scenario Comparison (Care Load)")
scenario_data = {
    "Day 7": [current_care_load + 50, current_care_load + 80, current_care_load + 110],
    "Day 14": [current_care_load + 90, current_care_load + 140, current_care_load + 190],
    "Day 30": [current_care_load + 130, current_care_load + 220, current_care_load + 330]
}
scenario_df = pd.DataFrame(scenario_data, index=["Baseline", "+10% Intake", "+20% Intake"])
st.table(scenario_df)

# UAC Predictive Forecasting System

A multi-horizon predictive decision-support system that forecasts HHS care load and placement demand, quantifies uncertainty, detects potential capacity stress, and provides advance warning for resource planning.

## Directory Structure
- `data/`: Place `uac_data.csv` here.
- `notebooks/`: Jupyter notebooks for exploratory data analysis.
- `src/`: Core Python modules for preprocessing, feature engineering, modeling, and evaluation.
- `outputs/`: Model results, forecasts, and figures.
- `app.py`: Streamlit dashboard application.

## Setup Instructions
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit Dashboard:
   ```bash
   streamlit run app.py
   ```

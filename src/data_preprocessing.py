import pandas as pd
import numpy as np

def load_and_preprocess_data(file_path):
    """
    Load data, remove blank rows, parse dates, sort chronologically,
    remove duplicate dates, convert numeric columns, and handle missing observations.
    """
    print(f"Loading data from {file_path}")
    df = pd.read_csv(file_path)
    
    # Remove completely empty rows
    df.dropna(how='all', inplace=True)
    
    # Let's clean column names
    df.columns = df.columns.str.strip()
    
    # Parse Date
    date_col = next((col for col in df.columns if 'date' in col.lower()), None)
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col])
        # Sort chronologically
        df.sort_values(by=date_col, inplace=True)
        # Remove duplicate dates
        df.drop_duplicates(subset=[date_col], inplace=True)
    else:
        print("Warning: Could not find Date column.")
        
    # Convert numeric columns (e.g., 'HHS Care', etc.)
    for col in df.columns:
        if col != date_col and df[col].dtype == 'object':
            # Remove commas and convert to numeric
            try:
                df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', ''), errors='coerce')
            except Exception as e:
                pass
                
    # Check missing observations and create missing_observation indicator
    if date_col:
        # Create a complete date range
        full_date_range = pd.date_range(start=df[date_col].min(), end=df[date_col].max(), freq='D')
        
        # Set Date as index for merging
        df.set_index(date_col, inplace=True)
        
        # Reindex with the complete date range
        df_full = df.reindex(full_date_range)
        
        # Determine which rows were missing (if HHS Care or similar is NaN but in range, it's missing)
        # We add 'Observed' column
        # Let's identify the 'HHS Care' column
        hhs_col = next((col for col in df.columns if 'hhs' in col.lower() and 'care' in col.lower()), None)
        
        if hhs_col:
            df_full['Observed'] = df_full[hhs_col].notna().astype(int)
        else:
            df_full['Observed'] = df_full.notna().any(axis=1).astype(int)
            
        df_full.index.name = date_col
        df = df_full.reset_index()
        
    return df
    
if __name__ == "__main__":
    # Test the function if run directly
    # df = load_and_preprocess_data("../data/uac_data.csv")
    pass

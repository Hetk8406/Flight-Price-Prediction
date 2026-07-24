"""
Utility module for loading saved models, preprocessing inputs, running predictions, and fetching dataset metadata.
"""

import pickle
import pandas as pd
import numpy as np

def load_artifacts():
    """Loads saved pickle artifacts."""
    with open('models/xgboost_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    with open('models/feature_columns.pkl', 'rb') as f:
        feature_columns = pickle.load(f)
        
    with open('models/model_metrics.pkl', 'rb') as f:
        metrics = pickle.load(f)
        
    with open('models/categories.pkl', 'rb') as f:
        categories = pickle.load(f)
        
    return model, feature_columns, metrics, categories

def preprocess_input(input_dict, feature_columns):
    """
    Transforms user input into the exact feature matrix format expected by the model.
    """
    # 1. Feature Engineering
    journey_date = pd.to_datetime(input_dict['date_of_journey'], format='%Y-%m-%d')
    journey_day = journey_date.day
    journey_month = journey_date.month
    journey_weekday = journey_date.weekday()
    
    dep_time = pd.to_datetime(input_dict['dep_time'], format='%H:%M')
    dep_hour = dep_time.hour
    dep_minute = dep_time.minute
    
    arr_time = pd.to_datetime(input_dict['arrival_time'], format='%H:%M')
    arr_hour = arr_time.hour
    arr_minute = arr_time.minute
    
    duration_mins = int(input_dict['duration_hours']) * 60 + int(input_dict['duration_mins'])
    
    stop_map = {'non-stop': 0, '1 stop': 1, '2 stops': 2, '3 stops': 3, '4 stops': 4}
    total_stops = stop_map.get(input_dict['total_stops'], 0)
    
    # Base dictionary
    base_data = {
        'Total_Stops': total_stops,
        'Journey_Day': journey_day,
        'Journey_Month': journey_month,
        'Journey_Weekday': journey_weekday,
        'Arrival_Hour': arr_hour,
        'Arrival_Minute': arr_minute,
        'Dep_Hour': dep_hour,
        'Dep_Minute': dep_minute,
        'Duration_mins': duration_mins
    }
    
    # 2. One-Hot Encoding matching drop_first=True format
    # Cat columns: Airline, Source, Destination, Additional_Info
    raw_cat_inputs = {
        'Airline': input_dict['airline'],
        'Source': input_dict['source'],
        'Destination': input_dict['destination'],
        'Additional_Info': input_dict['additional_info']
    }
    
    # Create empty dataframe with expected feature columns
    input_df = pd.DataFrame(0, index=[0], columns=feature_columns)
    
    # Populate numeric base columns
    for col, val in base_data.items():
        if col in input_df.columns:
            input_df.at[0, col] = val
            
    # Populate matching dummy encoded columns
    for cat_name, cat_val in raw_cat_inputs.items():
        dummy_col = f"{cat_name}_{cat_val}"
        if dummy_col in input_df.columns:
            input_df.at[0, dummy_col] = 1
            
    return input_df

def predict_price(model, input_df):
    """Generates price prediction and confidence score."""
    pred = float(model.predict(input_df)[0])
    pred_rounded = round(pred)
    
    # Confidence heuristic based on tree prediction variance bounds
    if pred < 4000:
        confidence = "High"
    elif pred < 15000:
        confidence = "High"
    elif pred < 25000:
        confidence = "Medium"
    else:
        confidence = "Low"
        
    return pred_rounded, confidence

def get_dataset_overview():
    """Returns overview statistics of the raw dataset."""
    df = pd.read_excel('Flight_Fare.xlsx')
    overview = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'num_airlines': df['Airline'].nunique(),
        'num_sources': df['Source'].nunique(),
        'num_destinations': df['Destination'].nunique(),
        'missing_values': int(df.isnull().sum().sum())
    }
    return overview

import pandas as pd
import numpy as np
import os

def load_and_preprocess_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    athlete_path = os.path.join(base_dir, 'data', 'athlete_events.csv')
    regions_path = os.path.join(base_dir, 'data', 'noc_regions.csv')
    
    try:
        athlete_events = pd.read_csv(athlete_path)
        noc_regions = pd.read_csv(regions_path)
    except FileNotFoundError:
        # Create empty dataframes with expected columns to prevent total failure if data missing
        return pd.DataFrame(), pd.DataFrame()
        
    # Merge
    df = athlete_events.merge(noc_regions, on='NOC', how='left')
    
    # Drop duplicates
    df.drop_duplicates(inplace=True)
    
    # Filter out missing medals to create medals-only dataframe
    medals = df[df['Medal'].notna()].copy()
    
    # Dummy variables for medals
    medals = pd.concat([medals, pd.get_dummies(medals['Medal'])], axis=1)
    
    # Clean up region notes (some might be missing)
    medals['region'].fillna(medals['NOC'], inplace=True)
    df['region'].fillna(df['NOC'], inplace=True)
    
    return df, medals

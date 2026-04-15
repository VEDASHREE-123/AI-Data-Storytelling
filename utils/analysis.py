import pandas as pd

def get_summary_statistics(df):
    return df.describe()

def get_missing_values(df):
    missing = df.isnull().sum()
    return missing[missing > 0].to_dict()

def get_data_types(df):
    return df.dtypes.astype(str).to_dict()

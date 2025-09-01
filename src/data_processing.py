import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import yaml
import os
from datetime import datetime

def load_config():
    with open('config.yaml', 'r') as file:
        return yaml.safe_load(file)

def load_data(file_path):
    """Load data from CSV file"""
    return pd.read_csv(file_path)

def preprocess_data(df):
    """Preprocess the lung cancer data"""
    df = df.dropna()
    
    df['diagnosis_date'] = pd.to_datetime(df['diagnosis_date'], format='%d-%m-%Y')
    df['end_treatment_date'] = pd.to_datetime(df['end_treatment_date'], format='%d-%m-%Y')
    
    df['treatment_duration'] = (df['end_treatment_date'] - df['diagnosis_date']).dt.days
    
    df = df.drop(['id', 'diagnosis_date', 'end_treatment_date', 'country'], axis=1)
    
    categorical_cols = ['gender', 'cancer_stage', 'family_history', 'smoking_status', 
                       'hypertension', 'asthma', 'cirrhosis', 'other_cancer', 'treatment_type']
    
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(label_encoders, 'models/label_encoders.pkl')
    
    X = df.drop('survived', axis=1)
    y = df['survived']
    
    return X, y

def split_and_scale_data(X, y, test_size=0.2, random_state=42):
    """Split data into train/test sets and scale features"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    smote = SMOTE(random_state=random_state)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

if __name__ == "__main__":
    config = load_config()
  
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    
    df = load_data(config['data']['raw_path'])
    X, y = preprocess_data(df)
    X_train, X_test, y_train, y_test, scaler = split_and_scale_data(
        X, y, 
        test_size=config['model']['test_size'], 
        random_state=config['model']['random_state']
    )
    
    processed_df = pd.concat([pd.DataFrame(X, columns=X.columns), y], axis=1)
    processed_df.to_csv(config['data']['processed_path'], index=False)
    
    print("Data processing completed successfully!")
    print(f"Original data shape: {df.shape}")
    print(f"Processed data shape: {processed_df.shape}")
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

def load_data(csv_path):
    df = pd.read_csv(csv_path, parse_dates=['DATE'])
    # Select features for model
    df = df[['DATE','temp','humidity','windspeed','sealevelpressure']]
    df = df.sort_values('DATE').reset_index(drop=True)
    return df

def create_sequences(values, window):
    X, y = [], []
    for i in range(len(values) - window):
        X.append(values[i:i+window])
        y.append(values[i+window, 0])  # first column is target (temp)
    return np.array(X), np.array(y)

def preprocess(csv_path='data/delhi_weather.csv',
               window=14,
               scaler_path='models/scaler.save',
               output_dir='models'):
    os.makedirs(output_dir, exist_ok=True)
    df = load_data(csv_path)

    # Convert dataframe to numpy array
    series = df[['temp','humidity','windspeed','sealevelpressure']].values

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series)

    X, y = create_sequences(scaled, window)
    X = X.reshape((X.shape[0], window, X.shape[2]))

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    joblib.dump(scaler, scaler_path)
    print(f"Preprocessing done. scaler saved to {scaler_path}")
    return X_train, X_test, y_train, y_test, scaler

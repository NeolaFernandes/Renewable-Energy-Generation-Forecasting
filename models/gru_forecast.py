# gru_forecast.py

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

def prepare_gru_data(series, look_back=12):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.values.reshape(-1, 1))

    X, y = [], []
    for i in range(look_back, len(scaled)):
        X.append(scaled[i - look_back:i])
        y.append(scaled[i])

    X, y = np.array(X), np.array(y)
    return X, y, scaler

def train_gru_model(X_train, y_train, X_val, y_val):
    model = Sequential()
    model.add(Input(shape=(X_train.shape[1], X_train.shape[2])))
    model.add(GRU(64, return_sequences=True))
    model.add(Dropout(0.2))
    model.add(GRU(32))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mse')

    model.fit(
        X_train, y_train,
        epochs=150,
        batch_size=8,
        validation_data=(X_val, y_val),
        verbose=1,
        callbacks=[EarlyStopping(patience=10, restore_best_weights=True)]
    )
    return model

def generate_gru_forecast(model, scaler, full_series, look_back=12, backcast_len=6, forecast_len=12):
    full_scaled = scaler.transform(full_series.values.reshape(-1, 1))
    last_input = full_scaled[-(look_back + backcast_len):-backcast_len].reshape(1, look_back, 1)

    forecast_scaled = []
    for _ in range(backcast_len + forecast_len):
        pred = model.predict(last_input, verbose=0)[0]
        forecast_scaled.append(pred)
        pred = np.array(pred).reshape(1, 1, 1)  # Make sure it's 3D
        last_input = np.append(last_input[:, 1:, :], pred, axis=1)

    forecast_scaled = np.array(forecast_scaled)
    forecast = scaler.inverse_transform(forecast_scaled)
    return forecast.squeeze()

def get_forecast_dates(last_date, backcast_len, forecast_len):
    backcast_dates = pd.date_range(end=last_date, periods=backcast_len, freq='MS')
    forecast_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=forecast_len, freq='MS')
    return backcast_dates.append(forecast_dates)

def run_gru_forecast(filtered_df, look_back=12, backcast_len=6, forecast_len=12):
    series = filtered_df['Value']
    series = series.asfreq('MS')
    series = series.interpolate(method='linear')

    X, y, scaler = prepare_gru_data(series, look_back)

    split = -12
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = train_gru_model(X_train, y_train, X_val, y_val)
    forecast = generate_gru_forecast(model, scaler, series, look_back, backcast_len, forecast_len)

    forecast_index = get_forecast_dates(series.index[-1], backcast_len, forecast_len)
    return pd.Series(forecast, index=forecast_index)
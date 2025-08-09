# Lstm Model
# lstm_model.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import joblib

DATA_DIR = "../data/"

def series_to_supervised(data, n_in=60):
    X, y = [], []
    for i in range(n_in, len(data)):
        X.append(data[i-n_in:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

def train_lstm(series, train_end_date, lookback=60, epochs=50, batch=32):
    series = series.dropna().values.reshape(-1,1)
    scaler = MinMaxScaler()
    series_s = scaler.fit_transform(series)
    # split
    split_idx = series.index.get_loc(train_end_date) if train_end_date in series.index else int(len(series_s)*0.8)
    train_s = series_s[:split_idx+1]
    test_s = series_s[split_idx+1:]
    X_train, y_train = series_to_supervised(train_s, n_in=lookback)
    X_test, y_test = series_to_supervised(np.vstack([train_s[-lookback:], test_s]) if len(test_s)>0 else train_s, n_in=lookback)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    model = Sequential([
        LSTM(64, input_shape=(lookback,1), return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    es = EarlyStopping(patience=8, restore_best_weights=True)
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch, validation_split=0.1, callbacks=[es], verbose=2)
    # predictions
    preds = model.predict(X_test).flatten()
    preds_inv = scaler.inverse_transform(preds.reshape(-1,1)).flatten()
    return model, scaler, preds_inv, y_test, X_test

if __name__ == "__main__":
    tsla = pd.read_csv(DATA_DIR + "TSLA_clean.csv", parse_dates=["Date"], index_col="Date")
    model, scaler, preds, y_test, X_test = train_lstm(tsla["Adj_Close"], "2023-12-31", lookback=60, epochs=30)
    print("Done")

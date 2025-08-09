# Arima Model
# arima_model.py
import pandas as pd
from pmdarima import auto_arima
import joblib
from statsmodels.tsa.statespace.sarimax import SARIMAX
import numpy as np

DATA_DIR = "../data/"

def train_arima(series, train_end_date):
    train = series[:train_end_date].dropna()
    test = series[train_end_date:].dropna()
    print(f"Train size {len(train)}, Test size {len(test)}")
    stepwise = auto_arima(train, seasonal=False, trace=True, error_action='ignore', suppress_warnings=True, max_p=5, max_q=5)
    print("Auto-arima order:", stepwise.order)
    order = stepwise.order
    model = SARIMAX(train, order=order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    forecast = res.get_forecast(steps=len(test))
    fc = forecast.predicted_mean
    conf = forecast.conf_int()
    return res, fc, conf, test

if __name__ == "__main__":
    tsla = pd.read_csv(DATA_DIR + "TSLA_clean.csv", parse_dates=["Date"], index_col="Date")
    res, fc, conf, test = train_arima(tsla["Adj_Close"], "2023-12-31")
    # metrics
    import numpy as np
    mae = np.mean(np.abs(fc - test))
    print("MAE:", mae)

# Eda
# eda.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
import numpy as np

DATA_DIR = "../data/"

def plot_price(df, ticker):
    plt.figure(figsize=(12,5))
    plt.plot(df.index, df["Adj_Close"])
    plt.title(f"{ticker} Adjusted Close Price")
    plt.xlabel("Date"); plt.ylabel("Price")
    plt.grid(True)

def adf_test(series, name="series"):
    result = adfuller(series.dropna())
    print(f"ADF {name}: statistic={result[0]:.4f}, pvalue={result[1]:.4e}")
    for k,v in (("n_lags", result[2]), ("n_obs", result[3])):
        print(k, v)
    return result

if __name__ == "__main__":
    tsla = pd.read_csv(DATA_DIR + "TSLA_clean.csv", parse_dates=["Date"], index_col="Date")
    plot_price(tsla, "TSLA")
    plt.show()
    print("ADF test on price (likely nonstationary):")
    adf_test(tsla["Adj_Close"], "TSLA Price")
    print("ADF test on returns (should be stationary):")
    adf_test(tsla["return"], "TSLA Returns")

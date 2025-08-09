# Backtest
# backtest.py
import pandas as pd
import numpy as np

DATA_DIR = "../data/"

def backtest_weights(weights, prices, start, end, rebalance_freq='M'):
    # weights: dict ticker->weight (static)
    # prices: DataFrame of Adj_Close columns
    prices = prices.loc[start:end]
    returns = prices.pct_change().dropna()
    # compute portfolio returns
    w = np.array([weights[t] for t in prices.columns])
    # if static hold: portfolio daily returns = returns.dot(w)
    port_daily = returns.dot(w)
    cum = (1+port_daily).cumprod()
    return cum, port_daily

if __name__ == "__main__":
    prices = pd.DataFrame()
    for t in ["TSLA","BND","SPY"]:
        df = pd.read_csv(DATA_DIR + f"{t}_clean.csv", parse_dates=["Date"], index_col="Date")
        prices[t] = df["Adj_Close"]
    start = "2024-08-01"; end = "2025-07-31"
    # example weights: from portfolio_opt output
    weights = {"TSLA":0.2, "BND":0.4, "SPY":0.4}
    cum, daily = backtest_weights(weights, prices, start, end)
    print("Final return:", cum.iloc[-1])

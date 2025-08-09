# Preprocess
# preprocess.py
import pandas as pd
import numpy as np
from pathlib import Path

# Define TICKERS
TICKERS = ["TSLA", "BND", "SPY"]

DATA_DIR = Path("D:/10Academy1/time_series_portfolio/data")
OUT_DIR = DATA_DIR

def load_clean(ticker):
    path = DATA_DIR / f"{ticker}.csv"

    # Read two header rows
    df = pd.read_csv(path, header=[0, 1])

    # Flatten multi-level columns (e.g., ('Close','BND') -> 'Close')
    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

    # Rename 'Price' to 'Date' if needed and set index
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)

    # Ensure Adj Close exists
    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]

    # Keep only the expected columns
    cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    df = df[cols]

    # Resample to business days & forward-fill Adj Close
    df = df.asfreq("B")
    df["Adj Close"] = df["Adj Close"].ffill()

    # Add returns & volatility
    df["return"] = df["Adj Close"].pct_change()
    df["vol_20"] = df["return"].rolling(window=20).std() * np.sqrt(252)

    return df



def prepare_all(tickers=["TSLA", "BND", "SPY"]):
    dfs = {}
    for t in tickers:
        df = load_clean(t)  # Use the correct function call
        # Explicitly avoid the FutureWarning by setting fill_method=None
        df["return"] = df["Adj Close"].pct_change(fill_method=None)
        dfs[t] = df
        df.to_csv(OUT_DIR / f"{t}_clean.csv")
    
    # Join returns into one DataFrame
    returns = pd.DataFrame({t: dfs[t]["return"] for t in tickers})
    returns.to_csv(OUT_DIR / "returns.csv")
    
    print("Saved cleaned files and returns.csv")
    return dfs, returns



if __name__ == "__main__":
    prepare_all()
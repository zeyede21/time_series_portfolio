import yfinance as yf
from pathlib import Path
import pandas as pd

# Constants
TICKERS = ["TSLA", "SPY", "BND"]
START = "2015-07-01"
END = "2025-07-31"

# Define the data directory
DATA_DIR = Path(r'D:\10Academy1\time_series_portfolio\data')
DATA_DIR.mkdir(exist_ok=True)

# Function to fetch and save data
def fetch_and_save(ticker, start=START, end=END, out_dir=DATA_DIR):
    df = yf.download(ticker, start=start, end=end, progress=False)
    df.index.name = "Date"
    out_path = out_dir / f"{ticker}.csv"
    df.to_csv(out_path)
    print(f"Saved {ticker} -> {out_path}")
    return df

# Function to load data from CSV (fetches if missing)
def load(ticker, data_dir=DATA_DIR):
    filepath = data_dir / f"{ticker}.csv"
    if not filepath.exists():
        print(f"Fetching data for {ticker}...")
        fetch_and_save(ticker, out_dir=data_dir)
    df = pd.read_csv(filepath, parse_dates=["Date"], index_col="Date")
    return df

# Function to clean and process data
def load_clean(ticker, data_dir=DATA_DIR):
    df = pd.read_csv(data_dir / f"{ticker}.csv")
    print(f"Columns for {ticker}: {df.columns.tolist()}")
    if "Adj Close" in df.columns:
        df["Adj Close"] = df["Adj Close"].ffill()
    elif "Close" in df.columns:
        df["Close"] = df["Close"].ffill()
    else:
        print(f"Warning: Neither 'Adj Close' nor 'Close' found for {ticker}.")
    return df

# New: Function to process multiple tickers and return cleaned prices dict
def process_tickers(tickers=TICKERS, data_dir=DATA_DIR):
    prices = {}
    for t in tickers:
        df = load_clean(t, data_dir)
        clean_path = data_dir / f"{t}_clean.csv"
        df.to_csv(clean_path, index=False)
        print(f"Cleaned and saved {t} -> {clean_path}")
        prices[t] = df
    return prices

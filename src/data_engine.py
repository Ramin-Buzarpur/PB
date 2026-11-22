import os
import numpy as np
import pandas as pd
import yfinance as yf

CACHE_PATH = os.path.join("data", "brent_cache.parquet")


def fetch_market_data(period: str = "2y", interval: str = "1d", use_cache_fallback: bool = True) -> pd.DataFrame:
    """
    Fetch real-time market data for Brent crude oil alongside DXY and Gold
    for cross-asset feature engineering, with automatic local cache fallback.
    """
    os.makedirs("data", exist_ok=True)
    tickers = {
        "Brent": "BZ=F",
        "DXY": "DX-Y.NYB",
        "Gold": "GC=F",
    }

    try:
        raw = yf.download(list(tickers.values()), period=period, interval=interval, progress=False)
        if raw.empty:
            raise ValueError("Empty dataframe returned from yfinance")

        df = pd.DataFrame(index=raw.index)
        close_df = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw

        df["Close"] = close_df["BZ=F"]
        df["High"] = raw["High"]["BZ=F"] if isinstance(raw.columns, pd.MultiIndex) else raw["High"]
        df["Low"] = raw["Low"]["BZ=F"] if isinstance(raw.columns, pd.MultiIndex) else raw["Low"]
        df["Volume"] = raw["Volume"]["BZ=F"] if isinstance(raw.columns, pd.MultiIndex) else raw["Volume"]
        df["DXY"] = close_df["DX-Y.NYB"].ffill()
        df["Gold"] = close_df["GC=F"].ffill()

        df = df.dropna(subset=["Close"]).ffill().bfill()
        df.to_parquet(CACHE_PATH)
    except Exception as e:
        if use_cache_fallback and os.path.exists(CACHE_PATH):
            df = pd.read_parquet(CACHE_PATH)
        else:
            raise RuntimeError(f"Failed to fetch live market data and no cache found: {e}")

    return add_quant_features(df)


def add_quant_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute stationary returns, realized volatility, and technical momentum indicators
    to preserve market dynamics and prevent flat-line multi-step forecasts.
    """
    data = df.copy()
    data["Log_Return"] = np.log(data["Close"] / data["Close"].shift(1))
    data["DXY_Return"] = np.log(data["DXY"] / data["DXY"].shift(1))
    data["Gold_Return"] = np.log(data["Gold"] / data["Gold"].shift(1))

    # Rolling realized volatility
    data["Volatility_10d"] = data["Log_Return"].rolling(10).std()
    data["Volatility_20d"] = data["Log_Return"].rolling(20).std()

    # Trend momentum and moving average divergence
    data["EMA_12"] = data["Close"].ewm(span=12, adjust=False).mean()
    data["EMA_26"] = data["Close"].ewm(span=26, adjust=False).mean()
    data["MACD_Diff"] = (data["EMA_12"] - data["EMA_26"]) / data["Close"]

    # Normalized 14-day RSI
    delta = data["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    data["RSI"] = (100 - (100 / (1 + rs))) / 100.0

    # Relative position within 20-day Bollinger Bands
    ma20 = data["Close"].rolling(20).mean()
    std20 = data["Close"].rolling(20).std()
    data["BB_Position"] = (data["Close"] - ma20) / (2 * std20 + 1e-8)

    return data.dropna()
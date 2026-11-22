import os
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.mixture import GaussianMixture

MULTI_ASSET_CACHE = os.path.join("data", "multi_asset_cache.parquet")


def fetch_multi_asset_data(period: str = "2y") -> pd.DataFrame:
    """
    Fetch multi-asset universe (Brent Crude, Gold, S&P 500, US 10Y Treasury Yield, USD Index)
    for cross-asset portfolio optimization and macro stress-testing.
    """
    os.makedirs("data", exist_ok=True)
    tickers = {
        "Brent_Oil": "BZ=F",
        "Gold": "GC=F",
        "SP500": "^GSPC",
        "USD_Index": "DX-Y.NYB",
        "Treasury_10Y": "^TNX",
    }

    try:
        raw = yf.download(list(tickers.values()), period=period, interval="1d", progress=False)
        if raw.empty:
            raise ValueError("Empty multi-asset response from yfinance")

        close_df = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
        df = pd.DataFrame(index=close_df.index)
        for name, ticker in tickers.items():
            df[name] = close_df[ticker].ffill()

        df = df.dropna().ffill().bfill()
        df.to_parquet(MULTI_ASSET_CACHE)
    except Exception as e:
        if os.path.exists(MULTI_ASSET_CACHE):
            df = pd.read_parquet(MULTI_ASSET_CACHE)
        else:
            raise RuntimeError(f"Unable to fetch multi-asset data and no cache exists: {e}")

    return df


def detect_market_regimes(df: pd.DataFrame, n_regimes: int = 3) -> pd.DataFrame:
    """
    Classify historical market states into Low-Volatility Bull, Transitional, and High-Volatility Stress
    regimes using a Gaussian Mixture Model on returns and rolling volatility.
    """
    data = df.copy()
    data["Brent_Ret"] = np.log(data["Brent_Oil"] / data["Brent_Oil"].shift(1))
    data["Rolling_Vol"] = data["Brent_Ret"].rolling(15).std() * np.sqrt(252)
    data = data.dropna()

    features = data[["Brent_Ret", "Rolling_Vol"]].values
    gmm = GaussianMixture(n_components=n_regimes, covariance_type="full", random_state=42)
    raw_labels = gmm.fit_predict(features)

    # Order regimes by mean annualized volatility (0 = Calm, 1 = Moderate, 2 = High Stress)
    vol_means = [data["Rolling_Vol"].values[raw_labels == i].mean() for i in range(n_regimes)]
    order_map = {old_idx: new_idx for new_idx, old_idx in enumerate(np.argsort(vol_means))}
    regime_names = {
        0: "Low-Vol / Stable Regime",
        1: "Transitional / Trend Regime",
        2: "High-Vol / Macro Shock Regime",
    }

    data["Regime_ID"] = [order_map[lbl] for lbl in raw_labels]
    data["Regime_Label"] = data["Regime_ID"].map(regime_names)
    return data


def simulate_efficient_frontier(df: pd.DataFrame, n_portfolios: int = 2500, risk_free_rate: float = 0.042) -> dict:
    """
    Generate random institutional portfolios across core macro assets to construct
    the Markowitz Efficient Frontier and identify Maximum Sharpe and Minimum Variance allocations.
    """
    assets = ["Brent_Oil", "Gold", "SP500", "USD_Index"]
    returns = np.log(df[assets] / df[assets].shift(1)).dropna()

    mean_returns = returns.mean() * 252
    cov_matrix = returns.cov() * 252

    np.random.seed(42)
    weights_record = np.zeros((n_portfolios, len(assets)))
    results = np.zeros((3, n_portfolios))  # [Return, Volatility, Sharpe]

    for i in range(n_portfolios):
        weights = np.random.dirichlet(np.ones(len(assets)))
        weights_record[i, :] = weights

        port_return = float(np.sum(mean_returns * weights))
        port_vol = float(np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))))
        sharpe = (port_return - risk_free_rate) / (port_vol + 1e-8)

        results[0, i] = port_return
        results[1, i] = port_vol
        results[2, i] = sharpe

    max_sharpe_idx = int(np.argmax(results[2]))
    min_vol_idx = int(np.argmin(results[1]))

    frontier_df = pd.DataFrame(
        {
            "Expected_Return": results[0] * 100,
            "Volatility": results[1] * 100,
            "Sharpe_Ratio": results[2],
        }
    )

    return {
        "assets": assets,
        "frontier_df": frontier_df,
        "corr_matrix": returns.corr(),
        "max_sharpe": {
            "weights": dict(zip(assets, weights_record[max_sharpe_idx] * 100)),
            "return": results[0, max_sharpe_idx] * 100,
            "volatility": results[1, max_sharpe_idx] * 100,
            "sharpe": results[2, max_sharpe_idx],
        },
        "min_vol": {
            "weights": dict(zip(assets, weights_record[min_vol_idx] * 100)),
            "return": results[0, min_vol_idx] * 100,
            "volatility": results[1, min_vol_idx] * 100,
            "sharpe": results[2, min_vol_idx],
        },
    }
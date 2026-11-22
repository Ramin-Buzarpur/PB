import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler


class ResidualQuantLSTM(nn.Module):
    """
    Multi-layer LSTM architecture with LayerNorm and GELU projection head
    designed for noisy financial return series.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = self.norm(out[:, -1, :])
        return self.head(self.dropout(last_hidden))


def train_and_forecast(
    df: pd.DataFrame,
    lookback: int = 20,
    horizon: int = 14,
    epochs: int = 45,
    n_simulations: int = 60,
    seed: int = 42,
) -> dict:
    """
    Train the model on stationary log-returns and generate multi-step price trajectories
    using Monte Carlo Dropout coupled with empirical volatility dynamics.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    feature_cols = [
        "Log_Return",
        "DXY_Return",
        "Gold_Return",
        "Volatility_10d",
        "MACD_Diff",
        "RSI",
        "BB_Position",
    ]

    features = df[feature_cols].values
    target = df["Log_Return"].values.reshape(-1, 1)

    scaler_x = RobustScaler()
    scaler_y = RobustScaler()

    x_scaled = scaler_x.fit_transform(features)
    y_scaled = scaler_y.fit_transform(target)

    X, y = [], []
    for i in range(lookback, len(x_scaled)):
        X.append(x_scaled[i - lookback : i])
        y.append(y_scaled[i])

    X_tensor = torch.tensor(np.array(X), dtype=torch.float32)
    y_tensor = torch.tensor(np.array(y), dtype=torch.float32)

    # Chronological train/validation split for out-of-sample backtesting
    split_idx = int(len(X_tensor) * 0.85)
    X_train, y_train = X_tensor[:split_idx], y_tensor[:split_idx]
    X_val = X_tensor[split_idx:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResidualQuantLSTM(input_dim=len(feature_cols), hidden_dim=64, num_layers=2, dropout=0.22).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    criterion = nn.HuberLoss()

    X_train, y_train = X_train.to(device), y_train.to(device)
    X_val = X_val.to(device)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(X_train)
        loss = criterion(pred, y_train)
        loss.backward()
        optimizer.step()

    # Out-of-sample evaluation metrics
    model.eval()
    with torch.no_grad():
        val_pred_scaled = model(X_val).cpu().numpy()
        val_pred_ret = scaler_y.inverse_transform(val_pred_scaled).flatten()
        val_true_ret = df["Log_Return"].values[lookback + split_idx :]

    val_dates = df.index[lookback + split_idx :]
    val_prev_prices = df["Close"].values[lookback + split_idx - 1 : -1]
    val_pred_prices = val_prev_prices * np.exp(val_pred_ret)
    val_true_prices = df["Close"].values[lookback + split_idx :]

    mae = float(np.mean(np.abs(val_true_prices - val_pred_prices)))
    mape = float(np.mean(np.abs((val_true_prices - val_pred_prices) / val_true_prices)) * 100)
    dir_acc = float(np.mean(np.sign(val_pred_ret) == np.sign(val_true_ret)) * 100)

    # Enable MC Dropout during inference to sample epistemic uncertainty
    model.train()
    last_price = float(df["Close"].iloc[-1])
    recent_vol = float(df["Volatility_10d"].iloc[-1])
    last_window = x_scaled[-lookback:].copy()

    simulated_paths = np.zeros((n_simulations, horizon))

    for sim in range(n_simulations):
        curr_window = last_window.copy()
        curr_price = last_price
        for step in range(horizon):
            inp = torch.tensor(curr_window[np.newaxis, :, :], dtype=torch.float32, device=device)
            with torch.no_grad():
                pred_ret_scaled = model(inp).cpu().numpy()[0, 0]

            pred_ret = float(scaler_y.inverse_transform([[pred_ret_scaled]])[0, 0])
            # Inject regime-consistent volatility shock to preserve realistic price oscillations
            market_shock = np.random.normal(0, recent_vol * 0.55)
            step_return = np.clip(pred_ret + market_shock, -0.06, 0.06)

            curr_price = curr_price * np.exp(step_return)
            simulated_paths[sim, step] = curr_price

            # Roll forward the feature window for recursive multi-step forecasting
            next_row = curr_window[-1].copy()
            next_row[0] = scaler_y.transform([[step_return]])[0, 0]
            next_row[4] = np.clip(next_row[4] + step_return * 2.0, -3.0, 3.0)
            next_row[5] = np.clip(next_row[5] + step_return * 3.5, -3.0, 3.0)
            curr_window = np.vstack([curr_window[1:], next_row])

    # Select the realized path closest to the median trajectory to avoid artificial smoothing
    median_curve = np.median(simulated_paths, axis=0)
    best_path_idx = int(np.argmin(np.sum((simulated_paths - median_curve) ** 2, axis=1)))
    representative_path = simulated_paths[best_path_idx]

    future_dates = pd.bdate_range(start=df.index[-1] + pd.Timedelta(days=1), periods=horizon)

    forecast_df = pd.DataFrame(
        {
            "Date": future_dates,
            "Expected_Price": representative_path,
            "Median_Trend": median_curve,
            "Upper_90": np.percentile(simulated_paths, 90, axis=0),
            "Lower_10": np.percentile(simulated_paths, 10, axis=0),
            "Upper_75": np.percentile(simulated_paths, 75, axis=0),
            "Lower_25": np.percentile(simulated_paths, 25, axis=0),
        }
    )

    backtest_df = pd.DataFrame(
        {
            "Date": val_dates,
            "Actual": val_true_prices,
            "Predicted": val_pred_prices,
        }
    )

    return {
        "forecast": forecast_df,
        "backtest": backtest_df,
        "paths": simulated_paths,
        "metrics": {
            "MAE": mae,
            "MAPE": mape,
            "Directional_Accuracy": dir_acc,
            "Last_Price": last_price,
            "Expected_End_Price": float(representative_path[-1]),
            "Expected_Change_Pct": float((representative_path[-1] / last_price - 1) * 100),
            "VaR_95_Price": float(np.percentile(simulated_paths[:, -1], 5)),
        },
    }
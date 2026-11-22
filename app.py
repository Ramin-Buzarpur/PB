import io
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.data_engine import fetch_market_data
from src.quant_model import train_and_forecast

st.set_page_config(
    page_title="Brent Crude Quantitative Intelligence",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom dark financial terminal styling
st.markdown(
    """
    <style>
    .main { background-color: #0E1117; }
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #161B22 0%, #1C2331 100%);
        border: 1px solid #2D3748;
        padding: 14px 18px;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #161B22;
        border-radius: 6px;
        padding: 8px 16px;
        color: #E2E8F0;
    }
    .stTabs [aria-selected="true"] {
        background-color: #00B4D8 !important;
        color: #000000 !important;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Dashboard header
st.title("🛢️ Brent Crude Oil — Quantitative Forecasting & Risk Engine")
st.caption("Real-Time Multi-Factor Residual-LSTM | Monte Carlo Scenario Simulation & Inter-Market Analytics")

# Sidebar model & simulation controls
with st.sidebar:
    st.header("⚙️ Model & Risk Parameters")
    horizon = st.slider("افق پیش‌بینی (روز معاملاتی)", min_value=5, max_value=30, value=14, step=1)
    lookback = st.slider("پنجره حافظه مدل (روز)", min_value=10, max_value=45, value=20, step=5)
    n_sims = st.select_slider("تعداد سناریوهای مونت‌کارلو", options=[30, 60, 100], value=60)
    epochs = st.slider("دقت آموزش (Epochs)", min_value=25, max_value=80, value=45, step=5)
    run_btn = st.button("🚀 به‌روزرسانی لحظه‌ای و اجرای مدل", use_container_width=True, type="primary")


@st.cache_data(ttl=900)
def load_cached_market():
    return fetch_market_data(period="2y", interval="1d")


with st.spinner("در حال دریافت دیتای لحظه‌ای بازار انرژی و شاخص‌های کلان..."):
    df = load_cached_market()

if "results" not in st.session_state or run_btn:
    with st.spinner("در حال آموزش شبکه Residual-LSTM و شبیه‌سازی سناریوهای ریسک..."):
        st.session_state["results"] = train_and_forecast(
            df=df,
            lookback=lookback,
            horizon=horizon,
            epochs=epochs,
            n_simulations=n_sims,
        )

res = st.session_state["results"]
metrics = res["metrics"]
forecast_df = res["forecast"]
backtest_df = res["backtest"]
paths = res["paths"]

# Top KPI summary cards
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric(
    "قیمت لحظه‌ای برنت (USD)",
    f"${metrics['Last_Price']:.2f}",
    f"{df['Log_Return'].iloc[-1]*100:+.2f}% (1D)",
)
col2.metric(
    f"هدف قیمتی ({horizon} روز آینده)",
    f"${metrics['Expected_End_Price']:.2f}",
    f"{metrics['Expected_Change_Pct']:+.2f}%",
)
col3.metric(
    "حد ریسک نزولی (VaR 95%)",
    f"${metrics['VaR_95_Price']:.2f}",
    f"{(metrics['VaR_95_Price']/metrics['Last_Price'] - 1)*100:+.2f}%",
    delta_color="inverse",
)
col4.metric(
    "دقت تشخیص جهت بازار",
    f"{metrics['Directional_Accuracy']:.1f}%",
    "Out-of-Sample",
)
col5.metric(
    "خطای میانگین (MAPE)",
    f"{metrics['MAPE']:.2f}%",
    f"MAE: ${metrics['MAE']:.2f}",
)

st.markdown("---")

tab1, tab2, tab3 = st.tabs(
    ["📈 سناریوهای پیش‌بینی و مخروط ریسک", "🔍 اعتبارسنجی مدل (Backtest)", "🌐 تحلیل همبستگی بین‌بازاری & خروجی اکسل"]
)

with tab1:
    hist_slice = df.iloc[-90:]
    fig = go.Figure()

    # Plot individual Monte Carlo sample trajectories
    for i in range(min(25, paths.shape[0])):
        fig.add_trace(
            go.Scatter(
                x=forecast_df["Date"],
                y=paths[i],
                mode="lines",
                line=dict(color="rgba(0, 180, 216, 0.10)", width=1),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # 80% confidence interval fan (P10 - P90)
    fig.add_trace(
        go.Scatter(
            x=pd.concat([forecast_df["Date"], forecast_df["Date"][::-1]]),
            y=pd.concat([forecast_df["Upper_90"], forecast_df["Lower_10"][::-1]]),
            fill="toself",
            fillcolor="rgba(0, 180, 216, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="بازه اطمینان 80% (P10 - P90)",
        )
    )

    # 50% interquartile probability fan (P25 - P75)
    fig.add_trace(
        go.Scatter(
            x=pd.concat([forecast_df["Date"], forecast_df["Date"][::-1]]),
            y=pd.concat([forecast_df["Upper_75"], forecast_df["Lower_25"][::-1]]),
            fill="toself",
            fillcolor="rgba(0, 180, 216, 0.25)",
            line=dict(color="rgba(255,255,255,0)"),
            name="بازه محتمل 50% (P25 - P75)",
        )
    )

    # Historical candlestick price action
    fig.add_trace(
        go.Candlestick(
            x=hist_slice.index,
            open=hist_slice["Close"].shift(1).fillna(hist_slice["Close"]),
            high=hist_slice["High"],
            low=hist_slice["Low"],
            close=hist_slice["Close"],
            name="قیمت واقعی برنت (USD)",
            increasing_line_color="#2ECC71",
            decreasing_line_color="#E74C3C",
        )
    )

    # Connect last observed close to the representative forecast trajectory
    bridge_dates = [hist_slice.index[-1]] + list(forecast_df["Date"])
    bridge_prices = [hist_slice["Close"].iloc[-1]] + list(forecast_df["Expected_Price"])

    fig.add_trace(
        go.Scatter(
            x=bridge_dates,
            y=bridge_prices,
            mode="lines+markers",
            name="مسیر محتمل مدل (Dynamic Trajectory)",
            line=dict(color="#FFB703", width=3),
            marker=dict(size=6, color="#FFB703"),
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=540,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        title="پیش‌بینی پویای قیمت نفت برنت همراه با سناریوهای مونت‌کارلو",
        yaxis_title="قیمت هر بشکه (دلار آمریکا)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig_bt = go.Figure()
    fig_bt.add_trace(
        go.Scatter(
            x=backtest_df["Date"],
            y=backtest_df["Actual"],
            mode="lines",
            name="قیمت واقعی بازار",
            line=dict(color="#00F5D4", width=2.5),
        )
    )
    fig_bt.add_trace(
        go.Scatter(
            x=backtest_df["Date"],
            y=backtest_df["Predicted"],
            mode="lines",
            name="پیش‌بینی یک‌گامه مدل (Out-of-Sample)",
            line=dict(color="#FF9F1C", width=2, dash="dot"),
        )
    )
    fig_bt.update_layout(
        template="plotly_dark",
        height=450,
        hovermode="x unified",
        title="مقایسه دقت مدل روی داده‌های تست (Out-of-Sample Backtest)",
        yaxis_title="قیمت (USD)",
    )
    st.plotly_chart(fig_bt, use_container_width=True)

with tab3:
    c1, c2 = st.columns([2, 1])
    with c1:
        # Dual-axis inter-market comparison: Brent Crude vs. US Dollar Index (DXY)
        sub_fig = make_subplots(specs=[[{"secondary_y": True}]])
        recent_90 = df.iloc[-90:]
        sub_fig.add_trace(
            go.Scatter(x=recent_90.index, y=recent_90["Close"], name="نفت برنت (USD)", line=dict(color="#FFB703", width=2.5)),
            secondary_y=False,
        )
        sub_fig.add_trace(
            go.Scatter(x=recent_90.index, y=recent_90["DXY"], name="شاخص دلار (DXY)", line=dict(color="#9B5DE5", width=2)),
            secondary_y=True,
        )
        sub_fig.update_layout(
            template="plotly_dark",
            height=400,
            title="رابطه بین‌بازاری: نفت برنت در مقابل شاخص دلار آمریکا",
            hovermode="x unified",
        )
        st.plotly_chart(sub_fig, use_container_width=True)

    with c2:
        st.subheader("📊 خروجی آماده Power BI / Excel")
        st.write("جدول سناریوهای پیش‌بینی برای استفاده مستقیم در مدل‌های ارزش‌گذاری و گزارش‌های سرمایه‌گذاری:")
        display_df = forecast_df[["Date", "Expected_Price", "Lower_10", "Upper_90"]].copy()
        display_df["Date"] = display_df["Date"].dt.strftime("%Y-%m-%d")
        display_df.columns = ["تاریخ", "سناریو محتمل ($)", "حد پایین 10% ($)", "حد بالای 90% ($)"]
        st.dataframe(display_df, height=260, use_container_width=True)

        # Generate in-memory Excel workbook for direct export
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            forecast_df.to_excel(writer, sheet_name="Forecast_Scenarios", index=False)
            backtest_df.to_excel(writer, sheet_name="Model_Backtest", index=False)
        st.download_button(
            label="📥 دانلود گزارش اکسل (آماده Power BI)",
            data=buffer.getvalue(),
            file_name="Brent_Quant_Forecast.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
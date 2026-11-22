import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.portfolio_engine import (
    detect_market_regimes,
    fetch_multi_asset_data,
    simulate_efficient_frontier,
)

st.set_page_config(
    page_title="Phase II: Institutional Portfolio & Macro Stress-Test",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main { background-color: #0E1117; }
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #161B22 0%, #1E293B 100%);
        border: 1px solid #334155;
        padding: 14px 18px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🏦 Phase II — Dynamic Asset Allocation & Macro Stress-Testing Engine")
st.caption("Cross-Asset Portfolio Optimization (Markowitz Efficient Frontier) | Hidden Regime Detection & Sensitivity Analysis")

@st.cache_data(ttl=900)
def load_phase2_data():
    raw_df = fetch_multi_asset_data(period="2y")
    regime_df = detect_market_regimes(raw_df)
    opt_results = simulate_efficient_frontier(raw_df)
    return raw_df, regime_df, opt_results

with st.spinner("در حال پردازش ماتریس همبستگی بین‌بازاری و رژیم‌های نوسان..."):
    raw_df, regime_df, opt = load_phase2_data()

# Sidebar interactive macro stress-test controls
with st.sidebar:
    st.header("🎛️ شبیه‌ساز شوک اقتصادی (Stress Test)")
    st.caption("تأثیر شوک‌های کلان بر پرتفوی سرمایه‌گذاری را لحظه‌ای بررسی کنید:")
    capital_m = st.number_input("حجم سرمایه پرتفوی (میلیون دلار)", min_value=1.0, max_value=500.0, value=25.0, step=5.0)
    oil_shock = st.slider("شوک قیمت نفت برنت (%)", min_value=-35, max_value=50, value=15, step=5)
    gold_shock = st.slider("شوک قیمت طلا (%)", min_value=-25, max_value=35, value=8, step=2)
    sp_shock = st.slider("شوک بازار سهام جهانی (%)", min_value=-30, max_value=25, value=-10, step=5)
    usd_shock = st.slider("شوک شاخص دلار DXY (%)", min_value=-15, max_value=20, value=4, step=1)

current_regime = regime_df["Regime_Label"].iloc[-1]
max_sh = opt["max_sharpe"]
min_vl = opt["min_vol"]

# Top KPI row
c1, c2, c3, c4 = st.columns(4)
c1.metric("رژیم فعلی بازار انرژی", current_regime.split("/")[0].strip(), f"Vol: {regime_df['Rolling_Vol'].iloc[-1]*100:.1f}%")
c2.metric("بازده سالانه پرتفوی بهینه (Max Sharpe)", f"{max_sh['return']:.1f}%", f"Sharpe: {max_sh['sharpe']:.2f}")
c3.metric("ریسک پرتفوی کم‌نوسان (Min Variance)", f"{min_vl['volatility']:.1f}%", f"Return: {min_vl['return']:.1f}%")
c4.metric("همبستگی نفت برنت و طلا", f"{opt['corr_matrix'].loc['Brent_Oil', 'Gold']:+.2f}", "پوشش ریسک تورمی")

st.markdown("---")

tab1, tab2, tab3 = st.tabs(
    [
        "⚖️ بهینه‌سازی پرتفوی (Efficient Frontier)",
        "💥 تست استرس و تحلیل حساسیت (Stress Test)",
        "🧭 تشخیص هوشمند رژیم‌های بازار (Regime Detection)",
    ]
)

with tab1:
    col_left, col_right = st.columns([1.6, 1])
    with col_left:
        f_df = opt["frontier_df"]
        fig_ef = go.Figure()
        fig_ef.add_trace(
            go.Scatter(
                x=f_df["Volatility"],
                y=f_df["Expected_Return"],
                mode="markers",
                marker=dict(
                    size=5,
                    color=f_df["Sharpe_Ratio"],
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title="Sharpe Ratio"),
                    opacity=0.75,
                ),
                name="سبدهای شبیه‌سازی‌شده",
            )
        )
        # Highlight Max Sharpe portfolio
        fig_ef.add_trace(
            go.Scatter(
                x=[max_sh["volatility"]],
                y=[max_sh["return"]],
                mode="markers+text",
                marker=dict(size=16, color="#FFB703", symbol="star"),
                text=["پرتفوی بهینه (Max Sharpe)"],
                textposition="top center",
                name="Max Sharpe Portfolio",
            )
        )
        # Highlight Min Variance portfolio
        fig_ef.add_trace(
            go.Scatter(
                x=[min_vl["volatility"]],
                y=[min_vl["return"]],
                mode="markers+text",
                marker=dict(size=14, color="#00F5D4", symbol="diamond"),
                text=["حداقل ریسک (Min Vol)"],
                textposition="bottom right",
                name="Min Variance Portfolio",
            )
        )
        fig_ef.update_layout(
            template="plotly_dark",
            height=480,
            title="مرز کارای سرمایه‌گذاری (Markowitz Efficient Frontier)",
            xaxis_title="ریسک سالانه پرتفوی / نوسان‌پذیری (%)",
            yaxis_title="بازده مورد انتظار سالانه (%)",
        )
        st.plotly_chart(fig_ef, use_container_width=True)

    with col_right:
        st.subheader("🎯 وزن پیشنهادی دارایی‌ها (Max Sharpe)")
        weights_df = pd.DataFrame(
            {
                "Asset": list(max_sh["weights"].keys()),
                "Weight (%)": list(max_sh["weights"].values()),
            }
        )
        fig_pie = px.pie(
            weights_df,
            names="Asset",
            values="Weight (%)",
            hole=0.48,
            color_discrete_sequence=["#FFB703", "#00F5D4", "#3B82F6", "#A855F7"],
        )
        fig_pie.update_layout(template="plotly_dark", height=260, margin=dict(t=20, b=20, l=10, r=10))
        st.plotly_chart(fig_pie, use_container_width=True)

        # Correlation heatmap
        fig_corr = px.imshow(
            opt["corr_matrix"].round(2),
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="ماتریس همبستگی دارایی‌ها",
        )
        fig_corr.update_layout(template="plotly_dark", height=240, margin=dict(t=35, b=10, l=10, r=10))
        st.plotly_chart(fig_corr, use_container_width=True)

with tab2:
    st.subheader("شبیه‌سازی سود و زیان (PnL) پرتفوی در سناریوهای شوک کلان")
    shocks = {
        "Brent_Oil": oil_shock / 100.0,
        "Gold": gold_shock / 100.0,
        "SP500": sp_shock / 100.0,
        "USD_Index": usd_shock / 100.0,
    }

    impact_rows = []
    total_pnl_m = 0.0
    for asset, w_pct in max_sh["weights"].items():
        allocated_m = capital_m * (w_pct / 100.0)
        asset_pnl_m = allocated_m * shocks[asset]
        total_pnl_m += asset_pnl_m
        impact_rows.append(
            {
                "دارایی": asset,
                "وزن در سبد (%)": round(w_pct, 1),
                "سرمایه تخصیص‌یافته ($M)": round(allocated_m, 2),
                "شوک اعمالی (%)": f"{shocks[asset]*100:+.1f}%",
                "تغییر ارزش ($M)": round(asset_pnl_m, 3),
            }
        )

    impact_df = pd.DataFrame(impact_rows)
    s_col1, s_col2 = st.columns([1.3, 1])

    with s_col1:
        fig_bar = go.Figure(
            go.Bar(
                x=impact_df["دارایی"],
                y=impact_df["تغییر ارزش ($M)"],
                marker_color=["#2ECC71" if val >= 0 else "#E74C3C" for val in impact_df["تغییر ارزش ($M)"]],
                text=[f"{val:+.2f}M$" for val in impact_df["تغییر ارزش ($M)"]],
                textposition="auto",
            )
        )
        fig_bar.update_layout(
            template="plotly_dark",
            height=380,
            title=f"برآیند تغییر ارزش پرتفوی تحت سناریوی شوک: {total_pnl_m:+.2f} میلیون دلار ({(total_pnl_m/capital_m)*100:+.2f}%)",
            yaxis_title="سود / زیان ($ Million)",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with s_col2:
        st.dataframe(impact_df, use_container_width=True, height=220)
        st.info(
            f"💡 **تحلیل مدیریتی:** با وجود شوک هم‌زمان، تنوع‌بخشی بین نفت، طلا و شاخص دلار باعث می‌شود ریسک سبد کنترل شود. ارزش نهایی پرتفوی: **{capital_m + total_pnl_m:.2f} میلیون دلار**."
        )

with tab3:
    fig_reg = go.Figure()
    colors = {0: "#2ECC71", 1: "#FFB703", 2: "#E74C3C"}
    for reg_id, reg_name in [
        (0, "Low-Vol / Stable Regime"),
        (1, "Transitional / Trend Regime"),
        (2, "High-Vol / Macro Shock Regime"),
    ]:
        sub = regime_df[regime_df["Regime_ID"] == reg_id]
        fig_reg.add_trace(
            go.Scatter(
                x=sub.index,
                y=sub["Brent_Oil"],
                mode="markers",
                marker=dict(size=6, color=colors[reg_id]),
                name=reg_name,
            )
        )
    fig_reg.add_trace(
        go.Scatter(
            x=regime_df.index,
            y=regime_df["Brent_Oil"],
            mode="lines",
            line=dict(color="rgba(255,255,255,0.2)", width=1),
            showlegend=False,
        )
    )
    fig_reg.update_layout(
        template="plotly_dark",
        height=460,
        title="دسته‌بندی هوشمند وضعیت‌های تاریخی بازار نفت (Gaussian Mixture Regime Detection)",
        yaxis_title="قیمت نفت برنت (USD)",
        hovermode="x unified",
    )
    st.plotly_chart(fig_reg, use_container_width=True)
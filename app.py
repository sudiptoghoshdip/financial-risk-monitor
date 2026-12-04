import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Financial Risk & Volatility Monitor",
    page_icon="📊",
    layout="wide"
)

DATA_PATH = Path(__file__).resolve().parent / "data"


# ==================================================
# 2. LOAD DATA
# ==================================================

@st.cache_data
def load_data():

    files = {
        "prices": "stock_prices.csv",
        "returns": "stock_returns.csv",
        "volatility": "garch_volatility.csv",
        "risk_summary": "garch_risk_summary.csv",
        "forecast": "garch_volatility_forecast.csv",
        "outlook": "garch_volatility_outlook.csv",
        "downside_risk": "garch_downside_risk.csv",
        "simulation_parameters": "garch_simulation_parameters.csv",
        "residuals": "garch_standardized_residuals.csv",
        "validation": "garch_validation_results.csv",
        "validation_summary": "garch_validation_summary.csv"
    }

    date_files = [
        "prices",
        "returns",
        "volatility",
        "residuals"
    ]

    data = {}

    for key, filename in files.items():

        if key == "validation":

            data[key] = pd.read_csv(
                DATA_PATH / filename
            )

        else:

            data[key] = pd.read_csv(
                DATA_PATH / filename,
                index_col=0,
                parse_dates=key in date_files
            )

    return data


try:

    data = load_data()

except Exception as e:

    st.error(f"Unable to load data: {e}")
    st.stop()


# ==================================================
# 3. MONTE CARLO SIMULATION FUNCTION
# ==================================================

def simulate_investment(
    ticker,
    initial_investment,
    horizon,
    n_simulations,
    seed=42
):

    params = data["simulation_parameters"].loc[ticker]

    mu = params["mu"]
    omega = params["omega"]
    alpha = params["alpha"]
    beta = params["beta"]

    next_variance = params["Next_Variance"]

    z = (
        data["residuals"][ticker]
        .dropna()
        .to_numpy()
    )

    rng = np.random.default_rng(seed)

    variance = np.full(
        n_simulations,
        next_variance,
        dtype=float
    )

    paths = np.zeros(
        (horizon + 1, n_simulations)
    )

    paths[0, :] = initial_investment

    for day in range(1, horizon + 1):

        shocks = rng.choice(
            z,
            size=n_simulations,
            replace=True
        )

        epsilon = np.sqrt(variance) * shocks

        simulated_returns = mu + epsilon

        paths[day, :] = (
            paths[day - 1, :]
            * np.exp(simulated_returns / 100)
        )

        variance = (
            omega
            + alpha * epsilon**2
            + beta * variance
        )

    return paths


# ==================================================
# 4. DASHBOARD HEADER
# ==================================================

st.title("Financial Risk & Volatility Monitor")

st.caption(
    "Explore market risk, forecast volatility, "
    "and simulate potential investment outcomes."
)

st.caption(
    f"Market data through: "
    f"{data['returns'].index.max():%B %d, %Y}"
)


# ==================================================
# 5. SIDEBAR
# ==================================================

st.sidebar.header("Asset Selection")

tickers = sorted(
    set(data["risk_summary"].index)
    & set(data["simulation_parameters"].index)
    & set(data["downside_risk"].index)
    & set(data["outlook"].index)
    & set(data["prices"].columns)
    & set(data["returns"].columns)
    & set(data["volatility"].columns)
    & set(data["forecast"].columns)
    & set(data["residuals"].columns)
)

if not tickers:

    st.error("No common assets found in the data files.")
    st.stop()

ticker = st.sidebar.selectbox(
    "Select an asset",
    tickers,
    index=tickers.index("MSFT") if "MSFT" in tickers else 0
)

st.sidebar.divider()

st.sidebar.markdown("### Model Information")

st.sidebar.write("**Volatility:** GARCH(1,1)")
st.sidebar.write("**Estimation:** Gaussian QMLE")
st.sidebar.write("**Risk method:** FHS")
st.sidebar.write("**Simulation:** Monte Carlo")
st.sidebar.write(f"**Assets covered:** {len(tickers)}")

st.sidebar.divider()

st.sidebar.caption(
    "An educational financial econometrics project."
)


# ==================================================
# 6. DASHBOARD TABS
# ==================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([

    "Risk Overview",
    "Historical Risk",
    "Volatility Outlook",
    "Investment Simulator",
    "Model Validation"

])


# ==================================================
# TAB 1: RISK OVERVIEW
# ==================================================

with tab1:

    st.subheader(f"{ticker} | Current Risk Overview")

    risk = data["risk_summary"].loc[ticker]

    current_vol = risk["Current_Volatility"]
    historical_vol = risk["Historical_Average"]
    percentile = risk["Risk_Percentile"]
    market_ratio = risk["Market_Risk_Ratio"]
    risk_level = risk["Risk_Level"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Current Volatility",
        f"{current_vol:.2f}%",
        f"{current_vol - historical_vol:+.2f} pp vs average",
        delta_color="inverse"
    )

    col2.metric(
        "Historical Average",
        f"{historical_vol:.2f}%"
    )

    col3.metric(
        "Risk Percentile",
        f"{percentile:.0f}%"
    )

    col4.metric(
        "Risk vs S&P 500",
        f"{market_ratio:.2f}x"
    )

    st.caption(
        "Volatility figures are annualized."
    )

    st.markdown("### Current Risk Assessment")

    st.write(f"**Risk level: {risk_level}**")

    st.write(
        f"Current volatility is higher than or equal to "
        f"{percentile:.1f}% of historical observations. "
        f"The asset's estimated volatility is "
        f"{market_ratio:.2f} times that of the S&P 500."
    )

    st.divider()

    # ----------------------------------------------
    # DAILY DOWNSIDE RISK
    # ----------------------------------------------

    st.subheader("Daily Downside Risk")

    col1, col2 = st.columns(2)

    investment = col1.number_input(
        "Investment amount ($)",
        min_value=100.0,
        value=10000.0,
        step=1000.0,
        key="daily_investment"
    )

    confidence = col2.radio(
        "Confidence level",
        [95, 99],
        horizontal=True,
        key="daily_confidence"
    )

    downside = data["downside_risk"].loc[ticker]

    var_pct = downside[f"VaR_{confidence}"]
    es_pct = downside[f"ES_{confidence}"]

    var_dollar = investment * var_pct / 100
    es_dollar = investment * es_pct / 100

    col1, col2 = st.columns(2)

    col1.metric(
        "Potential Daily Loss (VaR)",
        f"${var_dollar:,.2f}",
        f"{var_pct:.2f}% of investment",
        delta_color="off"
    )

    col2.metric(
        "Average Extreme Loss (ES)",
        f"${es_dollar:,.2f}",
        f"{es_pct:.2f}% of investment",
        delta_color="off"
    )

    st.info(
        f"The model estimates approximately a "
        f"{100-confidence}% chance of a daily loss "
        f"exceeding the VaR threshold of "
        f"\\${var_dollar:,.2f}. "
        f"The average loss in the worst "
        f"{100-confidence}% of scenarios is "
        f"\\${es_dollar:,.2f}."
    )

    # ----------------------------------------------
    # BACKTESTING WARNING
    # ----------------------------------------------

    validation = data["validation"]

    selected_validation = validation[
        (validation["Ticker"] == ticker)
        & (validation["Confidence"] == confidence)
    ]

    if not selected_validation.empty:

        result = selected_validation.iloc[0]

        if (
            result["Kupiec_P_Value"] < 0.05
            or result["Conditional_Coverage_P_Value"] < 0.05
        ):

            st.warning(
                "Historical backtesting indicates potential "
                "VaR calibration problems for this asset. "
                "Interpret the estimated losses with caution."
            )

    st.divider()

    # ----------------------------------------------
    # CROSS-ASSET RISK COMPARISON
    # ----------------------------------------------

    st.subheader("Volatility Across Assets")

    comparison = (
        data["risk_summary"]
        .sort_values("Current_Volatility")
        .reset_index()
    )

    comparison = comparison.rename(
        columns={comparison.columns[0]: "Ticker"}
    )

    comparison["Selected"] = np.where(
        comparison["Ticker"] == ticker,
        "Selected Asset",
        "Other Assets"
    )

    fig = px.bar(
        comparison,
        x="Current_Volatility",
        y="Ticker",
        orientation="h",
        color="Selected",
        color_discrete_map={
            "Selected Asset": "#E67E22",
            "Other Assets": "#4682B4"
        },
        labels={
            "Current_Volatility": "Annualized Volatility (%)",
            "Ticker": ""
        }
    )

    if "SP500" in data["risk_summary"].index:

        fig.add_vline(
            x=data["risk_summary"].loc[
                "SP500", "Current_Volatility"
            ],
            line_dash="dash",
            line_color="red",
            annotation_text="S&P 500"
        )

    fig.update_layout(
        height=750,
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==================================================
# TAB 2: HISTORICAL RISK
# ==================================================

with tab2:

    st.subheader(f"{ticker} | Historical Risk")

    period = st.radio(
        "Historical period",
        ["1 Year", "3 Years", "5 Years", "All"],
        horizontal=True,
        index=0
    )

    prices = data["prices"][ticker].dropna()

    historical_returns = (
        data["returns"][ticker].dropna()
    )

    garch_vol = (
        data["volatility"][ticker].dropna()
    )

    rolling_vol = (
        historical_returns
        .rolling(22)
        .std()
        * np.sqrt(252)
    )

    period_map = {
        "1 Year": 1,
        "3 Years": 3,
        "5 Years": 5
    }

    if period != "All":

        cutoff = (
            prices.index.max()
            - pd.DateOffset(years=period_map[period])
        )

        prices = prices.loc[cutoff:]
        historical_returns = historical_returns.loc[cutoff:]
        garch_vol = garch_vol.loc[cutoff:]
        rolling_vol = rolling_vol.loc[cutoff:]

    # ----------------------------------------------
    # HISTORICAL PRICE
    # ----------------------------------------------

    st.markdown("### Historical Price")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=prices.index,
            y=prices.values,
            mode="lines",
            name=ticker,
            line=dict(color="#4682B4", width=2)
        )
    )

    fig.update_layout(
        height=400,
        xaxis_title="Date",
        yaxis_title="Price / Index Level"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ----------------------------------------------
    # HISTORICAL RETURNS
    # ----------------------------------------------

    st.markdown("### Daily Returns")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=historical_returns.index,
            y=historical_returns.values,
            mode="lines",
            name="Daily Log Return",
            line=dict(color="#4682B4", width=1)
        )
    )

    fig.update_layout(
        height=350,
        xaxis_title="Date",
        yaxis_title="Daily Log Return (%)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ----------------------------------------------
    # HISTORICAL VOLATILITY
    # ----------------------------------------------

    st.markdown("### Historical Volatility")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=garch_vol.index,
            y=garch_vol.values,
            name="GARCH Volatility",
            line=dict(color="#4682B4", width=2)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=rolling_vol.index,
            y=rolling_vol.values,
            name="22-Day Rolling Volatility",
            line=dict(
                color="#E67E22",
                width=1.5
            )
        )
    )

    fig.add_hline(
        y=data["risk_summary"].loc[
            ticker, "Historical_Average"
        ],
        line_dash="dash",
        line_color="gray",
        annotation_text="Full-Sample Average"
    )

    fig.update_layout(
        height=450,
        xaxis_title="Date",
        yaxis_title="Annualized Volatility (%)",
        legend=dict(orientation="h")
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Historical GARCH volatility is calculated using "
        "full-sample estimated parameters."
    )


# ==================================================
# TAB 3: VOLATILITY OUTLOOK
# ==================================================

with tab3:

    st.subheader(f"{ticker} | 30-Day Volatility Outlook")

    outlook = data["outlook"].loc[ticker]

    forecast = data["forecast"][ticker]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Next Trading Day",
        f"{outlook['Day_1']:.2f}%"
    )

    col2.metric(
        "Day 30 Volatility",
        f"{outlook['Day_30']:.2f}%"
    )

    col3.metric(
        "Expected Change",
        f"{outlook['Change_Pct']:+.2f}%"
    )

    col4.metric(
        "Risk Outlook",
        outlook["Outlook"]
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=forecast.index.astype(int),
            y=forecast.values,
            mode="lines",
            name="Forecast Volatility",
            line=dict(
                color="#4682B4",
                width=3
            )
        )
    )

    if pd.notna(outlook["Long_Run"]):

        fig.add_hline(
            y=outlook["Long_Run"],
            line_dash="dash",
            line_color="gray",
            annotation_text="Long-Run Volatility"
        )

    fig.update_layout(
        height=450,
        xaxis_title="Trading Days Ahead",
        yaxis_title="Annualized Volatility (%)",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        f"The model indicates a "
        f"{outlook['Outlook'].lower()} volatility outlook "
        f"over the next 30 trading days."
    )

    st.caption(
        "The forecast represents annualized daily volatility "
        "at each future trading day, not cumulative "
        "investment volatility over the holding period. "
        "Outlook classifications use a relative change "
        "threshold of plus or minus 5%."
    )


# ==================================================
# TAB 4: INVESTMENT SIMULATOR
# ==================================================

with tab4:

    st.subheader(f"{ticker} | Investment Simulator")

    st.write(
        "Explore potential investment outcomes using "
        "GARCH-based Monte Carlo simulation."
    )

    # ----------------------------------------------
    # SIMULATION INPUTS
    # ----------------------------------------------

    with st.form("simulation_form"):

        col1, col2 = st.columns(2)

        initial_investment = col1.number_input(
            "Initial investment ($)",
            min_value=100.0,
            max_value=10000000.0,
            value=10000.0,
            step=1000.0
        )

        horizon = col2.selectbox(
            "Holding period (trading days)",
            [5, 10, 22, 30, 60, 90, 180, 252],
            index=3
        )

        col3, col4 = st.columns(2)

        n_simulations = col3.selectbox(
            "Number of simulations",
            [1000, 5000, 10000, 20000],
            index=2
        )

        sim_confidence = col4.selectbox(
            "Confidence level",
            [95, 99]
        )

        run_simulation = st.form_submit_button(
            "Run Simulation",
            type="primary"
        )

    # ----------------------------------------------
    # RUN SIMULATION
    # ----------------------------------------------

    if run_simulation:

        with st.spinner("Simulating investment outcomes..."):

            paths = simulate_investment(
                ticker=ticker,
                initial_investment=initial_investment,
                horizon=horizon,
                n_simulations=n_simulations
            )

        if np.isfinite(paths).all():

            st.session_state["simulation_result"] = {
                "ticker": ticker,
                "investment": initial_investment,
                "horizon": horizon,
                "confidence": sim_confidence,
                "n_simulations": n_simulations,
                "paths": paths
            }

        else:

            st.session_state.pop(
                "simulation_result", None
            )

            st.error(
                "The simulation produced non-finite values."
            )

    # ----------------------------------------------
    # DISPLAY SIMULATION RESULTS
    # ----------------------------------------------

    result = st.session_state.get(
        "simulation_result"
    )

    if result is not None and result["ticker"] == ticker:

        paths = result["paths"]

        sim_investment = result["investment"]
        sim_horizon = result["horizon"]
        conf = result["confidence"]
        sim_n = result["n_simulations"]

        final_values = paths[-1, :]

        losses = sim_investment - final_values

        median_value = np.median(final_values)

        probability_loss = (
            np.mean(final_values < sim_investment) * 100
        )

        var = np.quantile(
            losses,
            conf / 100
        )

        sorted_losses = np.sort(losses)[::-1]

        tail_count = int(
            round(sim_n * (100 - conf) / 100)
        )

        es = sorted_losses[:tail_count].mean()

        p5, p25, p50, p75, p95 = np.percentile(
            paths,
            [5, 25, 50, 75, 95],
            axis=1
        )

        st.divider()

        st.caption(
            f"Results: {ticker} | "
            f"${sim_investment:,.0f} investment | "
            f"{sim_horizon} trading days | "
            f"{sim_n:,} simulations"
        )

        # ------------------------------------------
        # SUMMARY METRICS
        # ------------------------------------------

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Median Final Value",
            f"${median_value:,.2f}",
            f"{(median_value / sim_investment - 1) * 100:+.2f}%"
        )

        col2.metric(
            "Probability of Loss",
            f"{probability_loss:.2f}%"
        )

        col3.metric(
            "90% Simulation Range",
            f"${p5[-1]:,.0f} – ${p95[-1]:,.0f}"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            f"Potential Loss ({conf}% VaR)",
            f"${var:,.2f}"
        )

        col2.metric(
            f"Average Extreme Loss ({conf}% ES)",
            f"${es:,.2f}"
        )

        # ------------------------------------------
        # INVESTMENT FAN CHART
        # ------------------------------------------

        st.markdown("### Potential Investment Outcomes")

        days = np.arange(sim_horizon + 1)

        fig = go.Figure()

        # Outer simulation range

        fig.add_trace(
            go.Scatter(
                x=days,
                y=p95,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=days,
                y=p5,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(70,130,180,0.15)",
                name="90% Simulation Range"
            )
        )

        # Inner simulation range

        fig.add_trace(
            go.Scatter(
                x=days,
                y=p75,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=days,
                y=p25,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(70,130,180,0.30)",
                name="50% Simulation Range"
            )
        )

        # Median path

        fig.add_trace(
            go.Scatter(
                x=days,
                y=p50,
                mode="lines",
                name="Median Outcome",
                line=dict(
                    color="#4682B4",
                    width=3
                )
            )
        )

        fig.add_hline(
            y=sim_investment,
            line_dash="dash",
            line_color="gray",
            annotation_text="Initial Investment"
        )

        fig.update_layout(
            height=500,
            xaxis_title="Trading Days Ahead",
            yaxis_title="Investment Value ($)",
            hovermode="x unified",
            legend=dict(orientation="h")
        )

        fig.update_yaxes(
            tickprefix="$",
            tickformat=",.0f"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Shaded areas represent pointwise ranges "
            "of simulated investment outcomes."
        )

        # ------------------------------------------
        # FINAL VALUE DISTRIBUTION
        # ------------------------------------------

        st.markdown("### Distribution of Final Investment Values")

        fig = go.Figure()

        fig.add_trace(
            go.Histogram(
                x=final_values,
                nbinsx=60,
                marker_color="#4682B4",
                opacity=0.8,
                name="Simulated Outcomes"
            )
        )

        fig.add_vline(
            x=sim_investment,
            line_dash="dash",
            line_color="gray",
            annotation_text="Initial Investment"
        )

        fig.add_vline(
            x=median_value,
            line_dash="dash",
            line_color="green",
            annotation_text="Median"
        )

        fig.add_vline(
            x=sim_investment - var,
            line_dash="dash",
            line_color="red",
            annotation_text="VaR Threshold"
        )

        fig.update_layout(
            height=400,
            xaxis_title="Final Investment Value ($)",
            yaxis_title="Number of Simulations"
        )

        fig.update_xaxes(
            tickprefix="$",
            tickformat=",.0f"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.info(
            f"Under the model assumptions, approximately "
            f"{probability_loss:.1f}% of simulated investments "
            f"finish below the initial investment value "
            f"after {sim_horizon} trading days."
        )

        st.caption(
            "Simulations use estimated historical mean returns "
            "and independently sampled standardized residuals. "
            "Results do not incorporate parameter uncertainty "
            "and are not guaranteed investment outcomes."
        )

    else:

        st.info(
            "Select your investment settings and click "
            "'Run Simulation' to explore potential outcomes."
        )


# ==================================================
# TAB 5: MODEL VALIDATION
# ==================================================

with tab5:

    st.subheader(f"{ticker} | Model Validation")

    st.write(
        "Historical out-of-sample evaluation of "
        "one-day Value at Risk forecasts."
    )

    validation_confidence = st.radio(
        "VaR confidence level",
        [95, 99],
        horizontal=True,
        key="validation_confidence"
    )

    validation = data["validation"]

    selected = validation[
        (validation["Ticker"] == ticker)
        & (
            validation["Confidence"]
            == validation_confidence
        )
    ]

    if not selected.empty:

        row = selected.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Expected Violation Rate",
            f"{row['Expected_Violation_Rate']:.2f}%"
        )

        col2.metric(
            "Actual Violation Rate",
            f"{row['Actual_Violation_Rate']:.2f}%"
        )

        col3.metric(
            "Test Observations",
            f"{int(row['Observations'])}"
        )

        st.markdown("### Statistical Backtesting Results")

        test_results = pd.DataFrame({

            "Test": [
                "Kupiec Unconditional Coverage",
                "Christoffersen Independence",
                "Conditional Coverage"
            ],

            "P-Value": [
                row["Kupiec_P_Value"],
                row["Independence_P_Value"],
                row["Conditional_Coverage_P_Value"]
            ]

        })

        test_results["Result"] = np.select(
            [
                test_results["P-Value"].isna(),
                test_results["P-Value"] < 0.05
            ],
            [
                "Unavailable",
                "Rejected"
            ],
            default="Not Rejected"
        )

        st.dataframe(
            test_results.style.format({
                "P-Value": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        if (test_results["Result"] == "Rejected").any():

            st.warning(
                "At least one statistical test rejects "
                "the model's VaR specification at the "
                "5% significance level."
            )

        elif (test_results["Result"] == "Unavailable").any():

            st.info(
                "Some statistical test results are unavailable."
            )

        else:

            st.success(
                "None of the three statistical tests "
                "reject at the 5% significance level. "
                "This does not establish model validity."
            )

    else:

        st.info(
            "No backtesting results available for this asset."
        )

    st.divider()

    # ----------------------------------------------
    # CROSS-ASSET VALIDATION
    # ----------------------------------------------

    st.markdown("### VaR Calibration Across Assets")

    plot_data = validation[
        validation["Confidence"] == validation_confidence
    ].sort_values("Actual_Violation_Rate")

    plot_data = plot_data.copy()

    plot_data["Selected"] = np.where(
        plot_data["Ticker"] == ticker,
        "Selected Asset",
        "Other Assets"
    )

    fig = px.bar(
        plot_data,
        x="Actual_Violation_Rate",
        y="Ticker",
        orientation="h",
        color="Selected",
        color_discrete_map={
            "Selected Asset": "#E67E22",
            "Other Assets": "#4682B4"
        },
        labels={
            "Actual_Violation_Rate": "Violation Rate (%)",
            "Ticker": ""
        }
    )

    fig.add_vline(
        x=100 - validation_confidence,
        line_dash="dash",
        line_color="red",
        annotation_text="Expected Rate"
    )

    fig.update_layout(
        height=750,
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ----------------------------------------------
    # OVERALL VALIDATION SUMMARY
    # ----------------------------------------------

    with st.expander("Overall Model Performance"):

        st.dataframe(
            data["validation_summary"].round(4),
            use_container_width=True
        )

    with st.expander("Model Methodology and Limitations"):

        st.markdown(
            """
            **Volatility model:** GARCH(1,1)

            **Estimation:** Gaussian quasi-maximum likelihood

            **Risk distribution:** Filtered Historical Simulation

            **Forecasting:** Fixed parameters with dynamic
            conditional variance.

            **Backtesting:** 503 out-of-sample trading days.
            Parameters are estimated using the training sample
            and remain fixed throughout the testing period.

            **Statistical tests:** Kupiec unconditional coverage,
            Christoffersen independence, and conditional coverage.

            **Limitations:**

            - Historical VaR violations exceed their expected
              frequency on average.
            - Some assets exhibit significant calibration problems.
            - The 99% VaR tests have limited statistical power.
            - Expected Shortfall and multi-period simulations
              have not been independently backtested.
            - Historical return distributions may not represent
              future market conditions.
            """
        )

        st.latex(
            r"h_{t+1}=\omega+\alpha\epsilon_t^2+\beta h_t"
        )

        st.latex(
            r"r_{t+1}=\mu+\sqrt{h_{t+1}}z_{t+1}"
        )


# ==================================================
# 7. FOOTER
# ==================================================

st.divider()

st.caption(
    "Financial Risk & Volatility Monitor | "
    "For educational and research purposes only. "
    "Model-based estimates are subject to uncertainty "
    "and do not guarantee future investment outcomes."
)
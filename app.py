# streamlit_app.py

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from models.lstm_forecast import run_lstm_forecast
from models.gru_forecast import run_gru_forecast
from models.nbeats_forecast import run_nbeats_forecast

# Set page config
st.set_page_config(
    page_title="Global Renewable Energy Dashboard",
    layout="wide",
    page_icon="🌍"
)

# Set background via custom CSS
page_bg_img = '''
<style>
[data-testid="stAppViewContainer"] {
    background-image: linear-gradient(135deg, #f0f4f8 10%, #d9e2ec 100%);
    background-size: cover;
    color: black;
}
[data-testid="stHeader"] {
    background-color: rgba(255, 255, 255, 0.0);
}
</style>
'''

st.markdown(page_bg_img, unsafe_allow_html=True)

# Title
st.title("🌍 Global Renewable Energy Dashboard")

# Load data
df = pd.read_excel(r"D:\Renewable-Energy-Generation-Forecasting\renewable_energy_dataset.xlsx", sheet_name="monthly_full_release_long_forma")
df.dropna(subset=['Value'], inplace=True)
df['Date'] = pd.to_datetime(df['Date'])
df.sort_values('Date', inplace=True)

# Tabs
eda_tab, forecast_tab = st.tabs(["📊 Analysis Tab", "🔮 Forecasting Tab"])

with eda_tab:
    st.subheader("Explore Renewable Energy Trends")

    col1, col2, col3 = st.columns(3)

    with col1:
        country = st.selectbox(
        "Select Country (Area):",
        sorted(df['Area'].dropna().unique()),
        index=sorted(df['Area'].dropna().unique()).index("India"),
        key="eda_country"
    )

    with col2:
        variable = st.selectbox(
        "Select Energy Type (Variable):",
        sorted(df['Variable'].dropna().unique()),
        index=sorted(df['Variable'].dropna().unique()).index("Solar"),
        key="eda_variable"
    )

    with col3:
        unit = st.selectbox(
        "Select Unit:",
        sorted(df['Unit'].dropna().unique()),
        index=sorted(df['Unit'].dropna().unique()).index("TWh"),
        key="eda_unit"
    )

    # Filter data
    df_filtered = df[
        (df['Area'] == country) &
        (df['Variable'] == variable) &
        (df['Category'] == 'Electricity generation') &
        (df['Unit'] == unit)
    ].copy()

    if df_filtered.empty:
        st.warning("No data available for the selected filters.")
    else:
        fig1 = px.line(
            df_filtered,
            x='Date', y='Value',
            title=f"{variable} Electricity Generation in {country} ({unit})",
            labels={"Value": f"Generation ({unit})"},
            template="plotly_white"
        )
        st.plotly_chart(fig1, use_container_width=True)

        # Moving average (3-month)
        df_filtered['MA_3'] = df_filtered['Value'].rolling(window=3).mean()

        fig2 = px.line(
            df_filtered,
            x='Date', y='Value',
            title=f"{variable} Electricity Generation in {country} ({unit})",
            labels={"Value": f"Generation ({unit})"},
            template="plotly_white"
        )

        fig2.add_scatter(
            x=df_filtered['Date'],
            y=df_filtered['MA_3'],
            mode='lines',
            name='3-Month Moving Average',
            line=dict(dash='dash', color='orange')
        )

        st.plotly_chart(fig2, use_container_width=True)

        # Bar chart: Yearly totals
        df_filtered['Year'] = df_filtered['Date'].dt.year
        annual_totals = df_filtered.groupby('Year')['Value'].sum().reset_index()

        bar_fig = px.bar(
            annual_totals,
            x='Year', y='Value',
            title=f"Total Annual {variable} Generation in {country} ({unit})",
            labels={"Value": f"Total Generation ({unit})"},
            template="plotly_white",
            color_discrete_sequence=['#1f77b4']
        )
        st.plotly_chart(bar_fig, use_container_width=True)

        # Outlier detection (simple IQR method)
        q1 = df_filtered['Value'].quantile(0.25)
        q3 = df_filtered['Value'].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        df_filtered['Outlier'] = (df_filtered['Value'] < lower_bound) | (df_filtered['Value'] > upper_bound)

        outlier_fig = px.line(
            df_filtered, x='Date', y='Value',
            title=f"Outlier Detection: {variable} in {country} ({unit})",
            labels={"Value": f"Generation ({unit})"},
            template="plotly_white"
        )
        outliers = df_filtered[df_filtered['Outlier'] == True]
        outlier_fig.add_scatter(
            x=outliers['Date'],
            y=outliers['Value'],
            mode='markers',
            name='Outliers',
            marker=dict(color='red', size=8, symbol='x')
        )
        st.plotly_chart(outlier_fig, use_container_width=True)

        # Seasonality boxplot
        box_df = df_filtered.copy()
        box_df['Month'] = box_df['Date'].dt.strftime('%b')
        box_df['Month_Num'] = box_df['Date'].dt.month
        box_df['Month'] = pd.Categorical(box_df['Month'], categories=[
            'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
            'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], ordered=True)

        box_fig = px.box(
            box_df,
            x='Month', y='Value',
            title=f"Monthly Seasonality: {variable} in {country} ({unit})",
            labels={"Value": f"Generation ({unit})"},
            template="plotly_white",
            color_discrete_sequence=["#fca311"]
        )
        st.plotly_chart(box_fig, use_container_width=True)

        # Heatmap: Month vs Year
        heat_df = df_filtered.copy()
        heat_df['Year'] = heat_df['Date'].dt.year
        heat_df['Month'] = heat_df['Date'].dt.month

        pivot_table = heat_df.pivot_table(index='Year', columns='Month', values='Value', aggfunc='sum')
        heatmap_fig = px.imshow(
            pivot_table,
            labels=dict(x="Month", y="Year", color=f"{variable} ({unit})"),
            x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
            y=pivot_table.index,
            title=f"Monthly vs Yearly Heatmap: {variable} in {country} ({unit})",
            aspect="auto",
            color_continuous_scale="YlGnBu",
            text_auto=True
        )
        st.plotly_chart(heatmap_fig, use_container_width=True)

with forecast_tab:
    st.subheader("Forecasting Models")

    # Step 1: User inputs
    col1, col2, col3 = st.columns(3)
    with col1:
        country = st.selectbox(
        "Select Country (Area):",
        sorted(df['Area'].dropna().unique()),
        index=sorted(df['Area'].dropna().unique()).index("India"),
        key="forecast_country"
    )

    with col2:
        variable = st.selectbox(
        "Select Energy Type (Variable):",
        sorted(df['Variable'].dropna().unique()),
        index=sorted(df['Variable'].dropna().unique()).index("Solar"),
        key="forecast_variable"
    )

    with col3:
        unit = st.selectbox(
        "Select Unit:",
        sorted(df['Unit'].dropna().unique()),
        index=sorted(df['Unit'].dropna().unique()).index("TWh"),
        key="forecast_unit"
    )

    # Step 2: Filter data
    df_filtered = df[
        (df['Area'] == country) &
        (df['Variable'] == variable) &
        (df['Unit'] == unit) &
        (df['Category'] == "Electricity generation")
    ].copy()

    df_filtered['Date'] = pd.to_datetime(df_filtered['Date'])
    df_filtered.set_index('Date', inplace=True)
    df_filtered = df_filtered.infer_objects(copy=False).asfreq('MS').interpolate()

    # Step 3: Select forecast model
    st.markdown("Select model output to overlay with actuals")
    model_choice = st.radio(
        "Choose Forecast View",
        ["Actual", "LSTM", "GRU", "N-BEATS", "All Models"],
        index=0,
        horizontal=True
    )

    # Step 4: Run models
    forecast_lstm = forecast_gru = forecast_nbeats_df = None
    with st.spinner("Running forecast..."):
        if model_choice in ["LSTM", "All Models"]:
            forecast_lstm = run_lstm_forecast(df_filtered)
        if model_choice in ["GRU", "All Models"]:
            forecast_gru = run_gru_forecast(df_filtered)
        if model_choice in ["N-BEATS", "All Models"]:
            forecast_nbeats_df = run_nbeats_forecast(df_filtered)

    # Step 5: Plot
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_filtered.index, y=df_filtered['Value'], name="Actual", mode='lines+markers', line=dict(color='black')))

    if model_choice == "LSTM" or model_choice == "All Models":
        fig.add_trace(go.Scatter(x=forecast_lstm.index, y=forecast_lstm, name="LSTM Forecast", line=dict(dash='dot', color='blue')))
    if model_choice == "GRU" or model_choice == "All Models":
        fig.add_trace(go.Scatter(x=forecast_gru.index, y=forecast_gru, name="GRU Forecast", line=dict(dash='dash', color='green')))
    if model_choice == "N-BEATS" or model_choice == "All Models":
        fig.add_trace(go.Scatter(x=forecast_nbeats_df.index, y=forecast_nbeats_df.values, name="N-BEATS Forecast", line=dict(dash='dot', color='orange')))

    fig.update_layout(
        title=f"Forecast Overlay with Actuals ({country} - {variable} - {unit})",
        xaxis_title='Date',
        yaxis_title=f'Generation ({unit})',
        template='plotly_white',
        legend=dict(x=0.01, y=0.99)
    )
    st.plotly_chart(fig, use_container_width=True)
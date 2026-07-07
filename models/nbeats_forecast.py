# nbeats_forecast.py

import pandas as pd
from darts import TimeSeries
from darts.models import NBEATSModel
from darts.utils.likelihood_models import GaussianLikelihood
from darts.dataprocessing.transformers import Scaler
from darts.dataprocessing.transformers import MissingValuesFiller

def prepare_nbeats_series(df):
    """
    Prepares a Darts TimeSeries from a DataFrame with a Date and Value column.
    """
    if 'Date' not in df.columns:
        df = df.reset_index()
    df = df[['Date', 'Value']].dropna()
    df['Date'] = pd.to_datetime(df['Date'])
    ts = TimeSeries.from_dataframe(df, time_col="Date", value_cols="Value", freq="MS")
    ts = MissingValuesFiller().transform(ts)
    return ts


def run_nbeats_forecast(filtered_df, look_back=12, backcast_len=6, forecast_len=12):
    """
    Returns a forecast Series with backcast and forecast periods, similar to LSTM.
    """
    ts = prepare_nbeats_series(filtered_df)

    # Normalize the series
    scaler = Scaler()
    ts_scaled = scaler.fit_transform(ts)

    # Train on past (excluding forecast_len)
    train = ts_scaled[:-forecast_len]

    model = NBEATSModel(
        input_chunk_length=look_back,
        output_chunk_length=1,
        n_epochs=300,
        batch_size=16,
        random_state=42,
        likelihood=GaussianLikelihood(),
        pl_trainer_kwargs={"accelerator": "cpu"},
        show_warnings=False,
        force_reset=True
    )

    model.fit(train, verbose=False)

    # Backcast + forecast
    hybrid_len = backcast_len + forecast_len
    prediction_scaled = model.predict(n=hybrid_len, series=train)
    prediction = scaler.inverse_transform(prediction_scaled)

    # Dates
    last_date = ts.end_time()
    backcast_dates = pd.date_range(end=last_date, periods=backcast_len, freq='MS')
    forecast_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=forecast_len, freq='MS')
    forecast_index = backcast_dates.append(forecast_dates)

    return pd.Series(prediction.values().flatten(), index=forecast_index)
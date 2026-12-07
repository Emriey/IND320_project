from datetime import date
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from river import compose, linear_model, optim, preprocessing, time_series
import streamlit as st

st.set_page_config(page_title="Reservoir Forecasting", layout="wide")
st.header("Forecasting of Water Magazine Filling (SNARIMAX)")


# Setting up the area types and numbers.
# This is done in such way because not every area type have up to 5 regions.
# This prevents errors because of mismatched types and numbers.
AREA_TYPE_ORDER = ["EL", "NO", "VASS"]
ALLOWED_AREA_NUMBERS: dict[str, list[int]] = {
    "EL": [1, 2, 3, 4, 5],
    "NO": [0],
    "VASS": [1, 2, 3],
}


def make_synthetic_sources() -> tuple[pd.DataFrame, pd.DataFrame]:
  """Fallback monthly UTC datasets matching your Part-4 notebook test data."""
  dates = pd.date_range("2020-01-01", "2026-10-01", freq="MS", tz="UTC")
  magasin = pd.DataFrame({
      "date": dates,
      "filling": [
          65.0 + 15.0 * ((m.month - 4) / 6.0) - 0.1 * i
          for i, m in enumerate(dates)
      ],
  })
  weather = pd.DataFrame({
      "date": dates,
      "temperature_2m": [
          2.0 + 10.0 * (1 - abs(m.month - 7) / 6) for m in dates
      ],
      "precipitation": [80.0 for _ in dates],
  })
  return magasin, weather


def get_area_number_options(
    df: pd.DataFrame, selected_type: str, type_col: str, nr_col: str
) -> list[int]:
  """Returns allowed area numbers for `selected_type`, constrained to valid NVE IDs."""
  allowed = ALLOWED_AREA_NUMBERS.get(selected_type)
  present_nrs = set(
      pd.to_numeric(
          df.loc[df[type_col] == selected_type, nr_col], errors="coerce"
      )
      .dropna()
      .astype(int)
      .tolist()
  )

  if allowed is not None:
    matched = [n for n in allowed if n in present_nrs]
    return matched if matched else allowed

  return sorted(present_nrs)


def extract_magasin_from_session() -> tuple[pd.DataFrame | None, str]:
  """Extracts a 'date' + 'filling' DataFrame from st.session_state['processed_data'] if available."""
  raw = st.session_state.get("processed_data")
  if not isinstance(raw, pd.DataFrame) or raw.empty:
    return None, "synthetic"

  df = raw.copy()
  date_col = (
      "date"
      if "date" in df.columns
      else (
          "date_Id"
          if "date_Id" in df.columns
          else ("dato_Id" if "dato_Id" in df.columns else None)
      )
  )
  fill_col = (
      "filling"
      if "filling" in df.columns
      else (
          "fill level"
          if "fill level" in df.columns
          else ("fyllingsgrad" if "fyllingsgrad" in df.columns else None)
      )
  )
  type_col = (
      "areaType"
      if "areaType" in df.columns
      else ("omrType" if "omrType" in df.columns else None)
  )
  nr_col = (
      "areaNr"
      if "areaNr" in df.columns
      else ("omrnr" if "omrnr" in df.columns else None)
  )

  if not date_col or not fill_col:
    return None, "synthetic"

  if type_col and nr_col:
    present_types = [
        str(t).strip().upper() for t in df[type_col].dropna().unique().tolist()
    ]
    ordered_types = [t for t in AREA_TYPE_ORDER if t in present_types]
    extra_types = sorted(set(present_types) - set(AREA_TYPE_ORDER))
    type_options = ordered_types + extra_types

    if "VASS" not in type_options:
      type_options.append("VASS")

    c1, c2 = st.columns(2)
    with c1:
      sel_t = st.selectbox("Area Type", options=type_options, key="fc_area_type")

    nr_options = get_area_number_options(df, sel_t, type_col, nr_col)
    with c2:
      sel_n = st.selectbox("Area Number", options=nr_options, key="fc_area_nr")

    df["_norm_type"] = df[type_col].astype(str).str.strip().str.upper()
    df["_norm_nr"] = pd.to_numeric(df[nr_col], errors="coerce")
    df = df[(df["_norm_type"] == sel_t) & (df["_norm_nr"] == sel_n)]

  out = pd.DataFrame({
      "date": pd.to_datetime(df[date_col], utc=True),
      "filling": pd.to_numeric(df[fill_col], errors="coerce"),
  }).dropna(subset=["date", "filling"])

  if out.empty:
    return None, "synthetic"

  if out["filling"].max() <= 1.0:
    out["filling"] = out["filling"] * 100.0

  return out, "session"


def build_monthly_dataset(
    magasin_df: pd.DataFrame,
    weather_df: pd.DataFrame | None = None,
    use_weather: bool = False,
) -> pd.DataFrame:
  """Aligns sources to UTC and resamples to monthly (MS) for reservoir filling."""
  df = magasin_df.copy()
  # Normalize timestamps to UTC first so mixed or naive datetimes align cleanly.
  df["date"] = pd.to_datetime(df["date"], utc=True)
  # Converting sub monthly and irregular daya to monthly data.
  target_m = (
      df.set_index("date")["filling"].resample("MS").mean().to_frame("filling")
  )
  parts = [target_m]

  if use_weather and weather_df is not None and not weather_df.empty:
    w = weather_df.copy()
    w["date"] = pd.to_datetime(w["date"], utc=True)
    # Temperature is averaged across the month here while precipitation is accumulated.
    agg_map = {}
    if "temperature_2m" in w.columns:
      agg_map["temperature_2m"] = "mean"
    if "precipitation" in w.columns:
      agg_map["precipitation"] = "sum"
    if agg_map:
      parts.append(
          w.set_index("date")[list(agg_map.keys())].resample("MS").agg(agg_map)
      )

  monthly = pd.concat(parts, axis=1).sort_index()
  # Interpolating only brief gaps, dropping the rows still missing targets.
  monthly["filling"] = monthly["filling"].interpolate(limit=2)
  monthly = monthly.dropna(subset=["filling"])

  # Carry forward or backward features so missing the edge months do not drop rows.
  exog_cols = [c for c in monthly.columns if c != "filling"]
  if exog_cols:
    monthly[exog_cols] = monthly[exog_cols].ffill().bfill()

  return monthly


def forecast_region_filling_river(
    monthly_df: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    horizon: int = 6,
    active_exog_cols: list[str] | None = None,
    p: int = 3,
    d: int = 1,
    q: int = 1,
    m: int = 12,
    lr: float = 0.01,
    l2: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Trains River SNARIMAX on [start_ts, end_ts] and dynamically forecasts `horizon` months."""
  if active_exog_cols is None:
    active_exog_cols = []

  train_df = monthly_df.loc[
      (monthly_df.index >= start_ts) & (monthly_df.index <= end_ts)
  ].copy()
  if train_df.empty:
    raise ValueError("Selected training timeframe has no monthly observations.")

  feature_cols = [
      c for c in active_exog_cols if c in train_df.columns and c != "filling"
  ]

  # Standardizing features on the fly before linear regression with SGD so scales stay balanced.
  regressor = compose.Pipeline(
      preprocessing.StandardScaler(),
      linear_model.LinearRegression(optimizer=optim.SGD(lr), l2=l2),
  )

  # Enabling seasonal differences (sd=1) only when training length that goes beyond seasonal period m.
  model = time_series.SNARIMAX(
      p=p,
      d=d,
      q=q,
      m=m,
      sd=1 if len(train_df) > m else 0,
      regressor=regressor,
  )

  # Feeding observations sequentially in chronological order for online learning.
  last_x: dict[str, float] = {}
  for ts, row in train_df.iterrows():
    y = float(row["filling"])
    # Include calendar month as a recurring seasonal cue alongside selected weather features.
    x = {"month": float(ts.month)}
    for col in feature_cols:
      if pd.notna(row[col]):
        x[col] = float(row[col])
    # Saving the last observed values to reuse across future forecast steps.
    last_x = {k: v for k, v in x.items() if k != "month"}
    model.learn_one(y=y, x=x if feature_cols else None)

  # Building monthly timestamps starting immediately after the selected training end date.
  last_date = train_df.index[-1]
  future_dates = pd.date_range(
      start=last_date + pd.DateOffset(months=1),
      periods=horizon,
      freq="MS",
      tz="UTC",
  )

  # Construct future feature dicts using each target month and persisted exogenous values.
  future_xs = []
  for f_date in future_dates:
    fx = {"month": float(f_date.month)}
    for col in feature_cols:
      if col in last_x:
        fx[col] = last_x[col]
    future_xs.append(fx)

  preds = model.forecast(
      horizon=horizon, xs=future_xs if feature_cols else None
  )

  forecast_df = pd.DataFrame(
      {
          "date": future_dates,
          "predicted_filling": [float(v) for v in preds],
      }
  ).set_index("date")
  return train_df, forecast_df


def build_animated_forecast_figure(
    hist_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    title: str,
) -> go.Figure:
  """Builds an animated Plotly chart stepping dynamically across the forecast horizon."""
  hist_x = hist_df.index
  hist_y = hist_df["filling"].astype(float).values
  fc_x = forecast_df.index
  fc_y = forecast_df["predicted_filling"].astype(float).values

  # Computing y-axis bounds across history and forecast so animation frames do not jump.
  all_y = np.concatenate([hist_y, fc_y]) if len(fc_y) > 0 else hist_y
  y_min = float(np.nanmin(all_y))
  y_max = float(np.nanmax(all_y))
  pad = max(2.0, 0.08 * (y_max - y_min if y_max > y_min else 10.0))

  fig = go.Figure(
      data=[
          go.Scatter(
              x=hist_x,
              y=hist_y,
              mode="lines+markers",
              name="Historical Filling",
              line={"color": "#38bdf8", "width": 2.2},
              marker={"size": 5},
          ),
          go.Scatter(
              x=fc_x[:1],
              y=fc_y[:1],
              mode="lines+markers",
              name="Dynamic Forecast",
              line={"color": "#f59e0b", "width": 2.6, "dash": "dash"},
              marker={"color": "#f97316", "size": 7},
          ),
      ]
  )

  # Each frame reveals one additional forecast step, anchored at the last historical point.
  frames = []
  for step in range(1, len(fc_x) + 1):
    conn_x = pd.Index([hist_x[-1]]).append(fc_x[:step])
    conn_y = np.concatenate([[hist_y[-1]], fc_y[:step]])
    target_date_str = pd.Timestamp(fc_x[step - 1]).strftime("%Y-%m")
    frames.append(
        go.Frame(
            name=target_date_str,
            data=[
                go.Scatter(x=hist_x, y=hist_y),
                go.Scatter(x=conn_x, y=conn_y),
            ],
            # Updating the topleft readout to show the active forecast step and predicted value.
            layout=go.Layout(
                annotations=[
                    {
                        "x": 0.01,
                        "y": 0.98,
                        "xref": "paper",
                        "yref": "paper",
                        "showarrow": False,
                        "text": (
                            f"Forecast Step {step}/{len(fc_x)} "
                            f"({target_date_str}): {fc_y[step - 1]:.2f}%"
                        ),
                        "font": {"size": 13, "color": "#fbbf24"},
                    }
                ]
            ),
        )
    )

  fig.frames = frames

  sliders = [
      {
          "active": len(frames) - 1 if frames else 0,
          "x": 0.15,
          "y": -0.22,
          "len": 0.85,
          "xanchor": "left",
          "yanchor": "top",
          "currentvalue": {
              "prefix": "Forecast Month: ",
              "visible": True,
              "xanchor": "left",
              "offset": 6,
          },
          "pad": {"t": 12, "b": 4},
          "steps": [
              {
                  "args": [
                      [fr.name],
                      {
                          "frame": {"duration": 450, "redraw": True},
                          "mode": "immediate",
                          "transition": {"duration": 250},
                      },
                  ],
                  "label": fr.name,
                  "method": "animate",
              }
              for fr in frames
          ],
      }
  ]

  fig.update_layout(
      title=title,
      xaxis_title="Month (UTC)",
      yaxis_title="Reservoir Filling (%)",
      yaxis={"range": [y_min - pad, y_max + pad]},
      height=580,
      hovermode="x unified",
      paper_bgcolor="rgba(0,0,0,0)",
      plot_bgcolor="rgba(0,0,0,0)",
      margin={"t": 50, "b": 120, "l": 60, "r": 25},
      annotations=[
          {
              "x": 0.01,
              "y": 0.98,
              "xref": "paper",
              "yref": "paper",
              "showarrow": False,
              "text": (
                  f"Forecast Horizon: {len(fc_x)} months "
                  f"(up to {pd.Timestamp(fc_x[-1]).strftime('%Y-%m')})"
                  if len(fc_x) > 0
                  else ""
              ),
              "font": {"size": 13, "color": "#fbbf24"},
          }
      ],
      updatemenus=[
          {
              "type": "buttons",
              "direction": "left",
              "showactive": False,
              "x": 0.0,
              "y": -0.22,
              "xanchor": "left",
              "yanchor": "top",
              "pad": {"r": 8, "t": 18},
              "buttons": [
                  {
                      "label": "Play",
                      "method": "animate",
                      "args": [
                          None,
                          {
                              "frame": {"duration": 500, "redraw": True},
                              "fromcurrent": True,
                              "transition": {"duration": 250},
                          },
                      ],
                  },
                  {
                      "label": "Pause",
                      "method": "animate",
                      "args": [
                          [None],
                          {
                              "frame": {"duration": 0, "redraw": False},
                              "mode": "immediate",
                              "transition": {"duration": 0},
                          },
                      ],
                  },
              ],
          }
      ],
      sliders=sliders,
  )
  return fig


# Load target and weather exogenous data.
syn_magasin, syn_weather = make_synthetic_sources()
magasin_df, _ = extract_magasin_from_session()
if magasin_df is None:
  magasin_df = syn_magasin
  st.info(
      "Using built-in synthetic monthly data because `st.session_state['processed_data']` "
      "is not loaded yet."
  )

weather_df = st.session_state.get("weather_df", syn_weather)

# Selectable exogenous variables and model parameters.
with st.expander("Model Parameters & Exogenous Variables", expanded=True):
  ex_col1, ex_col2 = st.columns([1.4, 2.6])
  with ex_col1:
    use_weather = st.checkbox("Weather (Open-Meteo)", value=True)
  with ex_col2:
    weather_vars = st.multiselect(
        "Weather Variables",
        options=["temperature_2m", "precipitation"],
        default=["temperature_2m", "precipitation"] if use_weather else [],
        disabled=not use_weather,
    )

  p_col, d_col, q_col, m_col, lr_col, l2_col = st.columns(6)
  with p_col:
    p = st.number_input("AR (p)", min_value=0, max_value=12, value=3, step=1)
  with d_col:
    d = st.number_input("Diff (d)", min_value=0, max_value=3, value=1, step=1)
  with q_col:
    q = st.number_input("MA (q)", min_value=0, max_value=12, value=1, step=1)
  with m_col:
    m = st.number_input("Season (m)", min_value=1, max_value=24, value=12, step=1)
  with lr_col:
    lr = st.number_input(
        "SGD lr",
        min_value=0.0001,
        max_value=0.5,
        value=0.01,
        step=0.005,
        format="%.4f",
    )
  with l2_col:
    l2 = st.number_input(
        "L2 Penalty",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.01,
        format="%.2f",
    )

active_exog_cols: list[str] = list(weather_vars) if use_weather else []

monthly_df = build_monthly_dataset(
    magasin_df=magasin_df,
    weather_df=weather_df,
    use_weather=bool(use_weather and active_exog_cols),
)

if monthly_df.empty:
  st.warning("No monthly observations available after resampling.")
  st.stop()

# Training timeframe & forecast horizon synced with session_state.
min_d: date = monthly_df.index.min().date()
max_d: date = monthly_df.index.max().date()
default_start_d: date = max(
    min_d, (monthly_df.index.max() - pd.DateOffset(months=60)).date()
)

t_col1, t_col2, t_col3 = st.columns([1.4, 1.4, 1.2])
with t_col1:
  train_start = st.date_input(
      "Training Start Date",
      value=st.session_state.get("train_start_date", default_start_d),
      min_value=min_d,
      max_value=max_d,
  )
with t_col2:
  train_end = st.date_input(
      "Training End Date",
      value=st.session_state.get("train_end_date", max_d),
      min_value=train_start,
      max_value=max_d,
  )
with t_col3:
  horizon = st.slider(
      "Forecast Horizon (Months)",
      min_value=1,
      max_value=24,
      value=int(st.session_state.get("forecast_horizon_months", 6)),
      step=1,
  )

# Persist user date and horizon selections in session_state across Streamlit reruns.
st.session_state["train_start_date"] = train_start
st.session_state["train_end_date"] = train_end
st.session_state["forecast_horizon_months"] = horizon
st.session_state["forecast_timeframe"] = {
    "start": str(train_start),
    "end": str(train_end),
    "horizon_months": int(horizon),
}

start_ts = pd.Timestamp(train_start, tz="UTC")
end_ts = pd.Timestamp(train_end, tz="UTC")

# Run dynamic forecast and render animated Plotly chart.
try:
  hist_sub, forecast_df = forecast_region_filling_river(
      monthly_df=monthly_df,
      start_ts=start_ts,
      end_ts=end_ts,
      horizon=int(horizon),
      active_exog_cols=active_exog_cols,
      p=int(p),
      d=int(d),
      q=int(q),
      m=int(m),
      lr=float(lr),
      l2=float(l2),
  )
except ValueError as exc:
  st.warning(str(exc))
  st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Training Months", len(hist_sub))
m2.metric("Last Observed Filling", f"{hist_sub['filling'].iloc[-1]:.2f}%")
m3.metric(
    f"+{horizon}M Dynamic Forecast",
    f"{forecast_df['predicted_filling'].iloc[-1]:.2f}%",
)

anim_fig = build_animated_forecast_figure(
    hist_df=hist_sub,
    forecast_df=forecast_df,
    title=f"Dynamic SNARIMAX Reservoir Filling Forecast ({horizon} Months)",
)
st.plotly_chart(anim_fig, use_container_width=True)

with st.expander("Forecast Table & Active Exogenous Features"):
  st.write(
      "**Active Exogenous Columns:**", active_exog_cols or ["None (month only)"]
  )
  display_fc = forecast_df.copy()
  display_fc.index = display_fc.index.strftime("%Y-%m-%d")
  st.dataframe(display_fc, use_container_width=True)
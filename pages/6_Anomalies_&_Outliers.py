import pickle
import numpy as np
import openmeteo_requests
import pandas as pd
import plotly.graph_objects as go
import requests_cache
from retry_requests import retry
from scipy.fft import dct, idct
from sklearn.neighbors import LocalOutlierFactor
import streamlit as st

st.header("Meteorological Outliers & Anomalies Analysis")

# Getting the reservoir data from cache. No need to download it again.
if "processed_data" in st.session_state:
  df_res = st.session_state["processed_data"]

  # col1, col2 = st.columns(2)
  # with col1:
  #     selected_type = st.selectbox(
  #         "Area Type:", options=sorted(df_res["areaType"].unique()), key="met_type"
  #     )
  selected_type = "NO"
  st.write("Selected type is NO.")
  # with col2:
  selected_nr = st.selectbox(
      "Area Number:",
      options=sorted(df_res[df_res["areaNr"] != 0]["areaNr"].unique()),
      key="met_nr",
  )

  # Mapping area number to electricity zone name (for example, EL 3 to NO 3)
  zone_name = f"NO {selected_nr}"
  st.info(f"Analyzing meteorological data for zone: **{zone_name}**")

  # Load pre-generated points from pickle file. No need to generate everytime.
  @st.cache_resource
  def load_zone_points():
    try:
      with open("zone_weather_points.pkl", "rb") as f:
        return pickle.load(f)
    except FileNotFoundError:
      return None

  zone_points_dict = load_zone_points()

  if zone_points_dict and zone_name in zone_points_dict:
    lats = zone_points_dict[zone_name]["lats"]
    lons = zone_points_dict[zone_name]["lons"]

    # Cached function to download/fetch ERA5 weather data for the selected zone.
    # This is an important one to bypass API limitations.
    # It is also noticeable in the app. After fetching once, it won't need to fetch again.
    @st.cache_data
    def fetch_zone_weather(z_name, z_lats, z_lons, year=2024):
      cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
      retry_session = retry(cache_session, retries=5, backoff_factor=0.5)
      openmeteo = openmeteo_requests.Client(session=retry_session)

      url = "https://archive-api.open-meteo.com/v1/archive"
      batch_size = 50
      all_data = []

      for i in range(0, len(z_lats), batch_size):
        params = {
            "latitude": z_lats[i : i + batch_size],
            "longitude": z_lons[i : i + batch_size],
            "start_date": f"{year}-01-01",
            "end_date": f"{year}-12-31",
            "hourly": ["temperature_2m", "precipitation"],
            "models": "era5",
        }

        responses = openmeteo.weather_api(url, params=params)
        for j, response in enumerate(responses):
          hourly = response.Hourly()
          if hourly is None:
            continue
          hourly_data = {
              "location_id": i + j,
              "date": pd.date_range(
                  start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
                  end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
                  freq=pd.Timedelta(seconds=hourly.Interval()),
                  inclusive="left",
              ),
              "temperature_2m": hourly.Variables(0).ValuesAsNumpy(),
              "precipitation": hourly.Variables(1).ValuesAsNumpy(),
          }
          all_data.append(pd.DataFrame(data=hourly_data))
      return pd.concat(all_data, ignore_index=True)

    with st.spinner(f"Loading weather data for {zone_name} (2024)..."):
      weather_df = fetch_zone_weather(zone_name, lats, lons)

    tab_spc, tab_lof = st.tabs(
        ["Precipitation SPC (DCT)", "Temperature Anomalies (LOF)"]
    )

    with tab_spc:
      st.subheader("Statistical Process Control (SPC) for Precipitation")

      with st.expander("SPC Parameters"):
        cutoff_freq = st.slider(
            "DCT High-Pass Cutoff Frequency", 1, 20, 10, key="spc_cut"
        )
        num_stds = st.slider(
            "Robust Standard Deviations (SPC Limit)",
            1.0,
            5.0,
            3.5,
            0.5,
            key="spc_std",
        )

      weather_df = weather_df.copy()
      weather_df["date"] = pd.to_datetime(weather_df["date"])
      time_series = (
          weather_df.groupby("date")["precipitation"]
          .mean()
          .reset_index()
          .sort_values("date")
          .set_index("date")
      )
      signal = time_series["precipitation"].values

      # Zeroing out the lowest cutoff frequency DCT components to remove slow seasonal/background
      # variation so satv isolates abrupt precipitation bursts.
      coeffs = dct(signal, type=2, norm="ortho")
      coeffs_filtered = coeffs.copy()
      coeffs_filtered[:cutoff_freq] = 0
      satv = idct(coeffs_filtered, type=2, norm="ortho")

      # Estimate spread via Median Absolute Deviation (scaled by 1.4826 to match normal SD)
      # so extreme storm spikes do not skew the control thresholds.
      median_satv = np.median(satv)
      mad = np.median(np.abs(satv - median_satv))
      robust_std = 1.4826 * mad
      upper_limit = median_satv + (num_stds * robust_std)
      lower_limit = median_satv - (num_stds * robust_std)

      outlier_mask = (satv > upper_limit) | (satv < lower_limit)
      time_series["SATV"] = satv
      time_series["Outlier"] = outlier_mask
      # Project the satv control limits back onto the original precipitation scale.
      time_series["Upper_SPC"] = time_series["precipitation"] + (
          upper_limit - satv
      )
      time_series["Lower_SPC"] = time_series["precipitation"] + (
          lower_limit - satv
      )

      outliers = time_series[time_series["Outlier"]]

      # Setting up the figures.
      fig_spc = go.Figure()
      fig_spc.add_trace(
          go.Scatter(
              x=time_series.index,
              y=time_series["precipitation"],
              mode="lines",
              name="Mean Precipitation",
              line={"color": "#22d3ee", "width": 1.6},
              opacity=0.8,
          )
      )
      fig_spc.add_trace(
          go.Scatter(
              x=time_series.index,
              y=time_series["Upper_SPC"],
              mode="lines",
              name=f"+{num_stds} Robust SD",
              line={"color": "#fb923c", "width": 1.4, "dash": "dash"},
          )
      )
      fig_spc.add_trace(
          go.Scatter(
              x=time_series.index,
              y=time_series["Lower_SPC"],
              mode="lines",
              name=f"-{num_stds} Robust SD",
              line={"color": "#fb923c", "width": 1.4, "dash": "dash"},
          )
      )
      fig_spc.add_trace(
          go.Scatter(
              x=outliers.index,
              y=outliers["precipitation"],
              mode="markers",
              name="Outliers",
              marker={"color": "#ef4444", "size": 7},
          )
      )

      fig_spc.update_layout(
          title=f"Precipitation SPC Outlier Detection - {zone_name} (2024)",
          xaxis_title="Date",
          yaxis_title="Precipitation",
          height=520,
          hovermode="x unified",
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(0,0,0,0)",
          margin={"t": 50, "b": 45, "l": 60, "r": 20},
      )
      st.plotly_chart(fig_spc, use_container_width=True)

      st.metric("Total Precipitation Outliers Flagged", int(outlier_mask.sum()))

    with tab_lof:
      st.subheader("Local Outlier Factor (LOF) for Temperature")

      with st.expander("LOF Parameters"):
        contamination = st.slider(
            "Contamination Proportion",
            0.001,
            0.05,
            0.01,
            0.001,
            format="%.3f",
            key="lof_cont",
        )

      temp_series = (
          weather_df.groupby("date")["temperature_2m"]
          .mean()
          .reset_index()
          .sort_values("date")
          .set_index("date")
      )

      # Reshape to 2D (-1, 1) as required by scikit-learn estimators (did this in DAT300), LOF needs more
      # samples than n_neighbors to compute local density neighborhoods.
      X = temp_series["temperature_2m"].values.reshape(-1, 1)

      if len(X) > 20:
        lof = LocalOutlierFactor(n_neighbors=20, contamination=contamination)
        preds = lof.fit_predict(X)
        # scikitlearn encodes inliers as 1 and outliers as -1.
        temp_series["is_outlier"] = preds == -1
        temp_outliers = temp_series[temp_series["is_outlier"]]

        fig_lof = go.Figure()
        fig_lof.add_trace(
            go.Scatter(
                x=temp_series.index,
                y=temp_series["temperature_2m"],
                mode="lines",
                name="Mean Temperature",
                line={"color": "#3b82f6", "width": 1.8},
            )
        )
        fig_lof.add_trace(
            go.Scatter(
                x=temp_outliers.index,
                y=temp_outliers["temperature_2m"],
                mode="markers",
                name="LOF Anomalies",
                marker={"color": "#ef4444", "size": 7},
            )
        )

        fig_lof.update_layout(
            title=f"Temperature LOF Anomalies - {zone_name} (2024)",
            xaxis_title="Date",
            yaxis_title="Temperature (°C)",
            height=520,
            hovermode="x unified",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin={"t": 50, "b": 45, "l": 60, "r": 20},
        )
        st.plotly_chart(fig_lof, use_container_width=True)

        st.metric(
            "Total Temperature Anomalies Flagged",
            int(temp_series["is_outlier"].sum()),
        )
      else:
        st.warning(
            "Not enough data points for LOF anomaly detection (requires more than"
            " 20 observations)."
        )
  else:
    st.error(
        f"Point coordinate pickle file not found or missing zone '{zone_name}'."
        " Please generate and save your `zone_weather_points.pkl` file first."
    )
else:
  st.warning("Please load your reservoir data first from the home/setup page.")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import spectrogram
from statsmodels.tsa.seasonal import STL
import streamlit as st

st.header("Hydrological Decomposition & Spectral Analysis")

# Setting up the area types and numbers.
# This is done in such way because not every area type have up to 5 regions.
# This prevents errors because of mismatched types and numbers.
AREA_TYPE_ORDER = ["EL", "NO", "VASS"]
ALLOWED_AREA_NUMBERS: dict[str, list[int]] = {
    "EL": [1, 2, 3, 4, 5],
    "NO": [0],
    "VASS": [1, 2, 3],
}


def get_area_number_options(
    df: pd.DataFrame, selected_type: str, type_col: str, nr_col: str
) -> list[int]:
  """Returns allowed area numbers for `selected_type`, constrained to valid NVE IDs."""
  allowed = ALLOWED_AREA_NUMBERS.get(selected_type)

  # Converting to numeric type first so string or mixed values do not break sorting or matching.
  present_nrs = set(
      pd.to_numeric(
          df.loc[df["_norm_type"] == selected_type, nr_col], errors="coerce"
      )
      .dropna()
      .astype(int)
      .tolist()
  )

  # Using the backup list if an area has no rows in the dataframe.
  if allowed is not None:
    matched = [n for n in allowed if n in present_nrs]
    return matched if matched else allowed

  return sorted(present_nrs)


# Checking if reservoir data exists in session state.
if "processed_data" in st.session_state:
  df = st.session_state["processed_data"].copy()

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

  if type_col and nr_col:
    df["_norm_type"] = df[type_col].astype(str).str.strip().str.upper()
    df["_norm_nr"] = pd.to_numeric(df[nr_col], errors="coerce")

    present_types = df["_norm_type"].dropna().unique().tolist()
    ordered_types = [t for t in AREA_TYPE_ORDER if t in present_types]
    extra_types = sorted(set(present_types) - set(AREA_TYPE_ORDER))
    type_options = ordered_types + extra_types

    if "VASS" not in type_options:
      type_options.append("VASS")

    col1, col2 = st.columns(2)
    with col1:
      selected_type = st.selectbox(
          "Area Type:", options=type_options, key="stl_type"
      )

    nr_options = get_area_number_options(df, selected_type, type_col, nr_col)
    with col2:
      selected_nr = st.selectbox(
          "Area Number:", options=nr_options, key="stl_nr"
      )

    df_filtered = (
        df[(df["_norm_type"] == selected_type) & (df["_norm_nr"] == selected_nr)]
        .sort_values("date_Id")
        .set_index("date_Id")
    )
  else:
    col1, col2 = st.columns(2)
    with col1:
      selected_type = st.selectbox(
          "Area Type:", options=sorted(df["areaType"].unique()), key="stl_type"
      )
    with col2:
      selected_nr = st.selectbox(
          "Area Number:", options=sorted(df["areaNr"].unique()), key="stl_nr"
      )
    df["areaNr_str"] = df["areaNr"].astype(str)
    df_filtered = (
        df[
            (df["areaType"] == selected_type)
            & (df["areaNr_str"] == str(selected_nr))
        ]
        .sort_values("date_Id")
        .set_index("date_Id")
    )

  fill_series = df_filtered["fill level"].dropna()

  st.info(
      "Area number '0' only has data for 'NO' type areas, 'EL' uses 1–5, and"
      " 'VASS' uses 1–3."
  )

  # This turned out to be important because if there is minimal data, seasonal part
  # becomes very messy or straight up crashes.
  if len(fill_series) > 0:

    tab_stl, tab_spec = st.tabs(["STL Decomposition", "Spectrogram"])

    with tab_stl:
      st.subheader("Seasonal-Trend Decomposition using LOESS")

      with st.expander("STL Parameters"):
        seasonal_window = st.slider(
            "Seasonal Smoother",
            min_value=3,
            max_value=51,
            value=13,
            step=2,
        )
        robust_flag = st.checkbox("Robust Fit", value=True)

      # Weekly reservoir data have around 52 observations per year and STL needs at least 1 full cycle
      # to separate seasonal variation from longterm trend without overfitting.
      if len(fill_series) > 52:
        stl = STL(
            fill_series,
            period=52,
            seasonal=seasonal_window,
            robust=robust_flag,
        )
        res = stl.fit()
        x_vals = fill_series.index

        fig_stl = make_subplots(
            rows=4,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=("Observed", "Trend", "Seasonal", "Residual"),
        )

        panels = [
            ("Observed", res.observed, "#38bdf8", "lines"),
            ("Trend", res.trend, "#f59e0b", "lines"),
            ("Seasonal", res.seasonal, "#34d399", "lines"),
            ("Residual", res.resid, "#f472b6", "markers"),
        ]

        for idx, (name, series_data, color, mode) in enumerate(
            panels, start=1
        ):
          trace_kwargs = {
              "x": x_vals,
              "y": series_data,
              "name": name,
              "mode": mode,
          }
          if mode == "lines":
            trace_kwargs["line"] = {"color": color, "width": 1.8}
          else:
            trace_kwargs["marker"] = {"color": color, "size": 5, "opacity": 0.75}

          fig_stl.add_trace(go.Scatter(**trace_kwargs), row=idx, col=1)
          fig_stl.update_yaxes(title_text="Fill (%)", row=idx, col=1)

        fig_stl.update_xaxes(title_text="Date", row=4, col=1)
        fig_stl.update_layout(
            height=780,
            hovermode="x unified",
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin={"t": 40, "b": 40, "l": 60, "r": 20},
        )
        st.plotly_chart(fig_stl, use_container_width=True)
      else:
        st.warning(
            "Not enough data points for STL decomposition (requires more than 52"
            " weeks)."
        )

    with tab_spec:
      st.subheader("Spectrogram Analysis")

      with st.expander("Spectrogram Parameters"):
        nperseg = st.slider(
            "Window Length (nperseg)",
            min_value=26,
            max_value=208,
            value=104,
            step=10,
        )
        max_overlap = max(0, nperseg - 1)
        noverlap = st.slider(
            "Window Overlap",
            min_value=0,
            max_value=min(100, max_overlap),
            value=min(52, max_overlap),
            step=5,
        )

      if len(fill_series) < nperseg:
        st.warning(
            f"Series length ({len(fill_series)}) is shorter than Window Length"
            f" (nperseg={nperseg}). Lower the window length or select a longer"
            " series."
        )
      else:
        # Remove linear trend before the estimation so slow drift does not
        # leak power into low-frequency bins.
        y_vals = fill_series.values.astype(float)
        t_idx = np.arange(len(y_vals), dtype=float)
        slope, intercept = np.polyfit(t_idx, y_vals, 1)
        signal = y_vals - (slope * t_idx + intercept)

        # fs=52 sets frequencies in cycles to year and t comes out in years relative to segment start.
        f, t, Sxx = spectrogram(
            signal, fs=52, nperseg=nperseg, noverlap=noverlap
        )
        start_date = pd.Timestamp(fill_series.index[0])
        dates = start_date + pd.to_timedelta(t * 365.25, unit="D")

        # Add a tiny floor (1e-10) to avoid log10(0) when power is zero.
        Sxx_db = 10 * np.log10(Sxx + 1e-10)

        fig_spec = go.Figure(
            data=go.Heatmap(
                x=dates,
                y=f,
                z=Sxx_db,
                colorscale="Viridis",
                colorbar={"title": "Power Spectrum<br>(dB/Hz)"},
                hovertemplate=(
                    "<b>Time:</b> %{x|%Y-%m-%d}<br>"
                    "<b>Frequency:</b> %{y:.2f} cycles/yr<br>"
                    "<b>Power:</b> %{z:.1f} dB/Hz"
                    "<extra></extra>"
                ),
            )
        )
        fig_spec.update_layout(
            height=540,
            xaxis_title="Time",
            yaxis_title="Frequency (Cycles / Year)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin={"t": 30, "b": 50, "l": 60, "r": 20},
        )
        st.plotly_chart(fig_spec, use_container_width=True)
  else:
    st.warning(
        f"No reservoir data found for Area Type: **{selected_type}** and Area"
        f" Number: **{selected_nr}**. Please check your selections."
    )
else:
  st.warning(
      "Please load your reservoir data first from the home/setup page."
  )
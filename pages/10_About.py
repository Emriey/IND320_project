import streamlit as st

st.header("About This Application")
st.caption(
    "General review of the IND320 reservoir filling analysis, anomaly"
    " detection, spatial visualization, and dynamic forecasting platform."
)

# --- 1. High-Level Overview ---
st.subheader("Overview")
st.write(
    "This multipage Streamlit application explores Norwegian hydropower"
    " reservoir filling dynamics alongside meteorological patterns and"
    " multi-step time-series forecasting[cite: 1]. Rather than re-downloading"
    " and re-cleaning datasets on every page switch, the app caches shared"
    " datasets and user-selected timeframes in `st.session_state` so"
    " exploratory tables, interactive Plotly charts, spatial views, and"
    " forecasting models stay aligned[cite: 1]."
)

# --- 2. Navigation & Module Review ---
st.subheader("App Structure & Modules")

col_left, col_right = st.columns(2)

with col_left:
  st.markdown("#### Home & Data Visualization")
  st.markdown(
      """
        * **Home page:** Fetches and preprocesses NVE reservoir statistics
          (`Magasinstatistikk`), normalizes column names (`date_Id`, `areaType`,
          `areaNr`, `"fill level"`, and energy/change fields), sorts by date,
          and caches the resulting DataFrame in `st.session_state["processed_data"]`.
        * **Tables:** Lets you inspect and filter the processed reservoir
          records across areas and dates.
        * **Plots:** Provides interactive overview line plots across selected
          month windows, columns, and constrained area types/numbers (`EL`
          1–5, `NO` 0, `VASS` 1–3).
        * **Reservoir Map:** Visualizes spatial area boundaries and reservoir
          metrics using PyDeck and geographic boundary data.
        """
  )

with col_right:
  st.markdown("#### Analysis, Forecasting & Miscellaneous")
  st.markdown(
      """
        * **Power Flow:** Connects to external data sources (including MongoDB
          via Streamlit secrets) for energy/flow inspection[cite: 1].
        * **STL:** Runs Seasonal-Trend Decomposition using LOESS (STL) and
          frequency-time spectrogram analysis on reservoir filling series[cite: 1].
        * **Anomalies & Outliers:** Evaluates ERA5 meteorological series from
          Open-Meteo using Discrete Cosine Transform (DCT) high-pass Statistical
          Process Control (SPC) for precipitation and Local Outlier Factor
          (LOF) for temperature[cite: 1].
        * **SARIMAX Forecasting:** Trains an incremental River `SNARIMAX`
          model with selectable parameters (`p`, `d`, `q`, `m`, learning rate,
          and L2 penalty), weather exogenous features, synced training/forecast
          horizons, and an animated Plotly forecast view[cite: 1].
        * **Data Status & About:** Monitors data availability and connection
          health across Reservoir Data, Open-Meteo, and MongoDB, and documents
          the app design[cite: 1].
        """
  )

st.divider()

# --- 3. Data Sources & Technical Stack ---
st.subheader("Data Sources & Stack")
st.markdown(
    """
    * **NVE Magasinstatistikk:** Public Norwegian reservoir filling, capacity,
      and weekly change statistics (`areaType`, `areaNr`, `"fill level"`,
      `date_Id`)[cite: 1].
    * **Open-Meteo Archive (ERA5):** Hourly historical weather variables
      (`temperature_2m`, `precipitation`) aggregated for regional analysis and
      monthly forecasting[cite: 1].
    * **MongoDB:** External database connection configured via Streamlit
      secrets (`st.secrets["mongo"]["uri"]`)[cite: 1].
    * **Core Libraries:** Streamlit (`st.navigation` / `st.Page`), Pandas,
      NumPy, Plotly, PyDeck, `statsmodels`, `scipy`, `scikit-learn`, and
      `river`[cite: 1].
    """
)

# --- 4. Project Info & Notes ---
st.subheader("Project Information")
st.info(
    "**Course:** IND320  •  **Author:** Emre Can Emer  •  "
    "**GitHub:** https://github.com/Emriey/IND320_project  •  "
    "**Streamlit Share:** https://emriey-ind320-project.streamlit.app/[cite: 1]"
)
st.caption(
    "Note: When live or session datasets are not yet loaded, individual"
    " modules fall back gracefully to cached/synthetic test series or clear"
    " status prompts so UI controls remain testable[cite: 1]."
)
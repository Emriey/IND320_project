from pathlib import Path
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Reservoir Data & Forecasting Explorer",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
PAGES_DIR = BASE_DIR / "pages"

NVE_MAGASIN_URL = (
    "https://biapi.nve.no/magasinstatistikk/api/Magasinstatistikk/HentOffentligData"
)


@st.cache_data(ttl=3600)
def load_reservoir_data(url: str = NVE_MAGASIN_URL) -> pd.DataFrame:
  """Fetches, normalizes, and sorts public NVE reservoir filling data."""
  response = requests.get(url, timeout=30)
  response.raise_for_status()
  df = pd.DataFrame(response.json())

  df = df.rename(
      columns={
          "dato_Id": "date_Id",
          "omrType": "areaType",
          "omrnr": "areaNr",
          "iso_aar": "iso_year",
          "iso_uke": "iso_week",
          "fyllingsgrad": "fill level",
          "kapasitet_TWh": "capacity_TWh",
          "fylling_TWh": "fill_TWh",
          "neste_Publiseringsdato": "next_publishdate",
          "fyllingsgrad_forrige_uke": "fill_level_lastweek",
          "endring_fyllingsgrad": "fill_level_change",
      }
  )

  if "date_Id" in df.columns:
    df["date_Id"] = pd.to_datetime(df["date_Id"], errors="coerce")
    df = df.sort_values(by="date_Id").reset_index(drop=True)

  return df


def ensure_reservoir_data_loaded(force_reload: bool = False) -> pd.DataFrame | None:
  """Loads NVE reservoir data into session_state once unless forced to reload."""
  if force_reload:
    load_reservoir_data.clear()
    st.session_state.pop("processed_data", None)

  if "processed_data" not in st.session_state or not isinstance(
      st.session_state["processed_data"], pd.DataFrame
  ):
    try:
      with st.spinner("Loading and preprocessing NVE Magasinstatistikk data..."):
        st.session_state["processed_data"] = load_reservoir_data()
    except requests.RequestException as exc:
      st.error(f"Could not fetch NVE reservoir data right now: {exc}")
      return None

  return st.session_state["processed_data"]


def home_page_content() -> None:
  """Renders the Home page overview and ensures shared reservoir data is cached."""
  st.header("Reservoir Data & Forecasting Explorer")
  st.caption(
      "Explore Norwegian hydropower reservoir filling dynamics, spatial"
      " regions, seasonal/spectral signals, anomalies, and dynamic"
      " SNARIMAX forecasts."
  )

  reload_clicked = st.button("Reload NVE Data")
  reservoir_df = ensure_reservoir_data_loaded(force_reload=reload_clicked)

  if isinstance(reservoir_df, pd.DataFrame) and not reservoir_df.empty:
    st.success(
        "Reservoir dataset ready in session state "
        f"({len(reservoir_df):,} rows)."
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Records", f"{len(reservoir_df):,}")
    if "date_Id" in reservoir_df.columns:
      valid_dates = reservoir_df["date_Id"].dropna()
      date_span = (
          f"{valid_dates.min().strftime('%Y-%m-%d')} → "
          f"{valid_dates.max().strftime('%Y-%m-%d')}"
          if not valid_dates.empty
          else "—"
      )
      m2.metric("Date Coverage", date_span)
    else:
      m2.metric("Date Coverage", "—")

    area_count = (
        reservoir_df["areaType"].nunique()
        if "areaType" in reservoir_df.columns
        else 0
    )
    m3.metric("Area Types", area_count)

  st.divider()

  st.subheader("What You Can Explore")

  col1, col2 = st.columns(2)

  with col1:
    st.markdown("### Data Visualization")
    st.markdown(
        """
        * **Tables:** Browse, inspect, and filter the processed reservoir
          records (`date_Id`, `areaType`, `areaNr`, `"fill level"`, capacity,
          and weekly changes).
        * **Plots:** Plot time-series overview charts across selected month
          ranges, numeric columns, and constrained area IDs (`EL` 1–5, `NO` 0,
          `VASS` 1–3).
        * **Reservoir Map:** View spatial reservoir/area boundaries on an
          interactive PyDeck map synced with your selected timeframe.
        """
    )

    st.markdown("### Miscellaneous")
    st.markdown(
        """
        * **Data Status:** Check availability and health across Reservoir Data,
          Open-Meteo, and MongoDB.
        * **About:** Read a high-level summary of the app architecture, data
          sources, and project details.
        """
    )

  with col2:
    st.markdown("### Analysis & Forecasting")
    st.markdown(
        """
        * **Power Flow:** Inspect external power/flow records and database
          connections configured via Streamlit secrets.
        * **STL:** Decompose reservoir filling series into Observed, Trend,
          Seasonal, and Residual components with LOESS, and inspect frequency
          content with a Spectrogram.
        * **Anomalies & Outliers:** Explore weather anomalies using DCT +
          Statistical Process Control (SPC) for precipitation and Local Outlier
          Factor (LOF) for temperature.
        * **SARIMAX Forecasting:** Configure River `SNARIMAX` parameters
          (`p`, `d`, `q`, `m`, learning rate, L2 penalty), select weather
          exogenous variables, sync the training window and forecast horizon,
          and animate multi-step forecasts in Plotly.
        """
    )

  st.info(
      "Tip: Use the sidebar to jump into any module—your loaded reservoir "
      "dataset is cached in `st.session_state['processed_data']`."
  )


def build_page(rel_path: str, title: str) -> st.Page:
  """Creates an st.Page if the target script exists, or shows a clear fallback."""
  target = PAGES_DIR / rel_path
  if target.exists():
    return st.Page(target, title=title)

  def _missing_page() -> None:
    st.warning(f"Page file not found: `{target}`")

  return st.Page(_missing_page, title=title)


nav_pages = {
    "": [
        st.Page(home_page_content, title="Home page", default=True),
    ],
    "Data Visualization": [
        build_page("2_Tables.py", "Tables"),
        build_page("3_Plots.py", "Plots"),
        build_page("7_Interactive_Map.py", "Reservoir and Weather Map"),
    ],
    "Analysis & Forecasting": [
        build_page("4_Power_Flow.py", "Power Flow"),
        build_page("5_STL.py", "STL"),
        build_page("6_Anomalies_&_Outliers.py", "Anomalies & Outliers"),
        build_page("8_SARIMAX_Forecasting.py", "SARIMAX Forecasting"),
    ],
    "Miscellaneous": [
        build_page("9_Data_Status.py", "Data Status"),
        build_page("10_About.py", "About"),
    ],
}

pg = st.navigation(nav_pages, position="sidebar")
pg.run()
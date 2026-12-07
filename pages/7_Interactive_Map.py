from pathlib import Path
import pickle
import geopandas as gpd
import numpy as np
import openmeteo_requests
import pandas as pd
import pydeck as pdk
import requests_cache
from retry_requests import retry
import streamlit as st

st.title("Interactive Map of Norway Reservoir and Weather Data")
st.write("Select map metric and zones to show respective data on the map. When the data loads for the first time" \
" it will take time before it is cached.")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent if BASE_DIR.name == "pages" else BASE_DIR


def resolve_project_path(rel_path: str) -> Path:
  """Resolves a relative file path under `<project>` (with fallbacks)."""
  candidates = [
      PROJECT_ROOT / rel_path,
      BASE_DIR / rel_path,
      Path(rel_path),
      Path("") / rel_path,
  ]
  for candidate in candidates:
    if candidate.exists():
      return candidate
  return candidates[0]


def resolve_geojson_path(filename: str) -> Path:
  """Resolves a GeoJSON file under `<project>/Files/geojson` (with fallback)."""
  return resolve_project_path(f"Files/geojson/{filename}")


VASS_LAYER_NAME = "Vassdragsområder (3 Zones)"

LAYERS = {
    "Electricity Bidding Areas": resolve_geojson_path("budomrade.geojson"),
    # "Catchment / Region Areas": resolve_geojson_path("nedborfelt_regine.geojson"),
    VASS_LAYER_NAME: resolve_geojson_path("Nedborfelt_Vassdragsomr.geojson"),
}


def map_vassdragsomrade_to_zone(nr_val: object) -> str:
  """Maps individual NVE watershed numbers (vassdragsomradeNr) to VASS zones 1-3."""
  digits = "".join(ch for ch in str(nr_val) if ch.isdigit())
  if not digits:
    return "Other"
  num = int(digits)
  if num <= 30:
    return "1"
  if num <= 83:
    return "2"
  return "3"


@st.cache_data(show_spinner=False)
def load_layer(
    path_str: str, simplify_deg: float = 0.005, dissolve_vass: bool = False
) -> gpd.GeoDataFrame:
  gdf = gpd.read_file(path_str)
  if gdf.empty:
    return gdf
  if gdf.crs is None:
    gdf = gdf.set_crs("EPSG:4326")
  elif gdf.crs.to_epsg() != 4326:
    gdf = gdf.to_crs("EPSG:4326")

  gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
  if simplify_deg > 0:
    gdf["geometry"] = gdf["geometry"].simplify(
        simplify_deg, preserve_topology=True
    )
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()

  if dissolve_vass and "vassdragsomradeNr" in gdf.columns:
    gdf["vass_zone"] = gdf["vassdragsomradeNr"].apply(
        map_vassdragsomrade_to_zone
    )
    gdf = gdf[gdf["vass_zone"] != "Other"].dissolve(
        by="vass_zone", as_index=False
    )

  return gdf


def pick_label_col(gdf: gpd.GeoDataFrame) -> str:
  for col in [
      "vass_zone",
      "omrnr",
      "budomr",
      "navn",
      "name",
      "omraadenavn",
      "id",
      "OBJECTID",
  ]:
    if col in gdf.columns:
      return col
  non_geom = [c for c in gdf.columns if c != "geometry"]
  return non_geom[0] if non_geom else "geometry"


def normalize_zone_key(val: object) -> str:
  if pd.isna(val):
    return ""
  if isinstance(val, (int, np.integer)):
    return str(int(val))
  if isinstance(val, (float, np.floating)) and float(val).is_integer():
    return str(int(val))
  s = (
      str(val)
      .strip()
      .upper()
      .replace(" ", "")
      .replace("_", "")
      .replace("-", "")
  )
  if s.startswith("NO") and len(s) > 2:
    s = s[2:]
  return s


def extract_available_months(processed_obj: object) -> list[str]:
  """Extracts sorted YYYY-MM month strings from reservoir data."""
  if not isinstance(processed_obj, pd.DataFrame) or processed_obj.empty:
    return []
  date_col = (
      "date_Id"
      if "date_Id" in processed_obj.columns
      else ("dato_Id" if "dato_Id" in processed_obj.columns else None)
  )
  if not date_col:
    return []
  dt = pd.to_datetime(processed_obj[date_col], errors="coerce").dropna()
  if dt.empty:
    return []
  return sorted(dt.dt.strftime("%Y-%m").unique().tolist())


def summarize_reservoir_levels(
    processed_obj: object,
    area_type_filter: str | None = None,
    month_range: tuple[str, str] | None = None,
) -> dict[str, dict[str, object]]:
  """Summarizes latest reservoir fill level per zone for the selected filters."""
  if not isinstance(processed_obj, pd.DataFrame) or processed_obj.empty:
    return {}

  region_col = (
      "areaNr"
      if "areaNr" in processed_obj.columns
      else ("omrnr" if "omrnr" in processed_obj.columns else None)
  )
  fill_col = (
      "fill level"
      if "fill level" in processed_obj.columns
      else ("fyllingsgrad" if "fyllingsgrad" in processed_obj.columns else None)
  )

  if not region_col or not fill_col:
    return {}

  type_col = (
      "areaType"
      if "areaType" in processed_obj.columns
      else ("omrType" if "omrType" in processed_obj.columns else None)
  )

  extra_cols = [
      c
      for c in [
          "date_Id",
          "fill_TWh",
          "capacity_TWh",
          "fill_level_change",
          "iso_year",
          "iso_week",
      ]
      if c in processed_obj.columns
  ]
  keep_cols = [region_col, fill_col] + (
      [type_col] if type_col else []
  ) + extra_cols
  df = processed_obj[keep_cols].copy()

  if "date_Id" in df.columns:
    df["date_Id"] = pd.to_datetime(df["date_Id"], errors="coerce")
    if month_range is not None:
      start_month, end_month = month_range
      month_str = df["date_Id"].dt.strftime("%Y-%m")
      df = df[(month_str >= start_month) & (month_str <= end_month)]

  if area_type_filter and type_col:
    norm_types = df[type_col].astype(str).str.strip().str.upper()
    df = df[norm_types == area_type_filter.upper()]

  df[fill_col] = pd.to_numeric(df[fill_col], errors="coerce")
  df = df.dropna(subset=[region_col, fill_col])
  if df.empty:
    return {}

  max_val = float(df[fill_col].max())
  if 0.0 <= max_val <= 1.0:
    df[fill_col] = df[fill_col] * 100.0

  df["_zone_key"] = df[region_col].apply(normalize_zone_key)
  df = df[df["_zone_key"] != ""]

  if "date_Id" in df.columns:
    df = df.sort_values("date_Id")

  summary: dict[str, dict[str, object]] = {}
  for key, grp in df.groupby("_zone_key", sort=True):
    non_null_fill = grp[fill_col].dropna()
    if non_null_fill.empty:
      continue
    val = float(non_null_fill.iloc[-1])
    latest_row = grp.iloc[-1]
    info: dict[str, object] = {"fill_pct": val}
    if "date_Id" in grp.columns and pd.notna(latest_row["date_Id"]):
      info["date"] = pd.Timestamp(latest_row["date_Id"]).strftime("%Y-%m-%d")
    if "fill_TWh" in grp.columns and pd.notna(latest_row["fill_TWh"]):
      info["fill_TWh"] = float(latest_row["fill_TWh"])
    if "capacity_TWh" in grp.columns and pd.notna(latest_row["capacity_TWh"]):
      info["capacity_TWh"] = float(latest_row["capacity_TWh"])
    if "fill_level_change" in grp.columns and pd.notna(
        latest_row["fill_level_change"]
    ):
      info["change"] = float(latest_row["fill_level_change"])
    summary[str(key)] = info

  return summary


@st.cache_resource(show_spinner=False)
def load_zone_points_bytes(pickle_path_str: str) -> bytes | None:
  """Reads raw pickle bytes so cached functions can hash them deterministically."""
  p = Path(pickle_path_str)
  if not p.exists():
    return None
  return p.read_bytes()


@st.cache_data(show_spinner=False)
def fetch_zone_temperature(
    z_name: str,
    z_lats: tuple[float, ...],
    z_lons: tuple[float, ...],
    year: int = 2024,
) -> pd.DataFrame:
  """Fetches hourly ERA5 2m temperature for a zone's deduplicated coordinates."""
  cache_dir = resolve_project_path(".cache")
  cache_dir.mkdir(parents=True, exist_ok=True)
  cache_session = requests_cache.CachedSession(
      str(cache_dir / "openmeteo_http_cache"), expire_after=-1
  )
  retry_session = retry(cache_session, retries=5, backoff_factor=0.5)
  openmeteo = openmeteo_requests.Client(session=retry_session)

  unique_pairs = list(dict.fromkeys(zip(z_lats, z_lons)))
  if not unique_pairs:
    return pd.DataFrame(columns=["date", "temperature_2m"])

  lat_list = [p[0] for p in unique_pairs]
  lon_list = [p[1] for p in unique_pairs]

  url = "https://archive-api.open-meteo.com/v1/archive"
  batch_size = 50
  all_data: list[pd.DataFrame] = []

  for i in range(0, len(lat_list), batch_size):
    params = {
        "latitude": lat_list[i : i + batch_size],
        "longitude": lon_list[i : i + batch_size],
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "hourly": ["temperature_2m"],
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
      }
      all_data.append(pd.DataFrame(data=hourly_data))

  if not all_data:
    return pd.DataFrame(columns=["date", "temperature_2m"])
  combined_df = pd.concat(all_data, ignore_index=True)
  st.session_state["map_weather_df"] = combined_df
  return combined_df
  # return pd.concat(all_data, ignore_index=True)


@st.cache_data(show_spinner=False)
def summarize_temperatures(
    zone_keys_tuple: tuple[str, ...],
    points_pickle_bytes: bytes | None,
    month_range: tuple[str, str] | None = None,
    year: int = 2024,
) -> dict[str, dict[str, object]]:
  """Computes and caches mean temperature (°C) per matching zone key."""
  if not points_pickle_bytes or not zone_keys_tuple:
    return {}

  zone_points_dict = pickle.loads(points_pickle_bytes)
  if not isinstance(zone_points_dict, dict):
    return {}

  disk_cache_dir = resolve_project_path(".cache/era5_temp_summaries")
  disk_cache_dir.mkdir(parents=True, exist_ok=True)
  cache_key_parts = [
      str(year),
      month_range[0] if month_range else "ALL_START",
      month_range[1] if month_range else "ALL_END",
      "_".join(sorted(set(k for k in zone_keys_tuple if k))),
  ]
  safe_name = "__".join(
      ch if ch.isalnum() or ch in ("-", "_") else "_"
      for ch in "_".join(cache_key_parts)
  )[:180]
  disk_cache_file = disk_cache_dir / f"{safe_name}.pkl"

  if disk_cache_file.exists():
    with open(disk_cache_file, "rb") as f:
      cached_summary = pickle.load(f)
      if isinstance(cached_summary, dict):
        return cached_summary

  lookup: dict[str, tuple[str, dict[str, object]]] = {}
  for raw_zone_name, pts in zone_points_dict.items():
    norm_k = normalize_zone_key(raw_zone_name)
    if norm_k and isinstance(pts, dict) and "lats" in pts and "lons" in pts:
      lookup[norm_k] = (str(raw_zone_name), pts)

  start_mm = (
      month_range[0][5:] if (month_range and len(month_range[0]) >= 7) else "01"
  )
  end_mm = (
      month_range[1][5:] if (month_range and len(month_range[1]) >= 7) else "12"
  )

  summary: dict[str, dict[str, object]] = {}
  for z_key in sorted(set(zone_keys_tuple)):
    if not z_key or z_key not in lookup:
      continue
    raw_name, pts = lookup[z_key]
    lats = tuple(float(x) for x in pts["lats"])
    lons = tuple(float(x) for x in pts["lons"])
    if not lats or not lons:
      continue

    w_df = fetch_zone_temperature(raw_name, lats, lons, year=year)
    if w_df.empty:
      continue

    df = w_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["temperature_2m"] = pd.to_numeric(df["temperature_2m"], errors="coerce")
    df = df.dropna(subset=["date", "temperature_2m"])

    if month_range is not None:
      mm_str = df["date"].dt.strftime("%m")
      df = df[(mm_str >= start_mm) & (mm_str <= end_mm)]

    if df.empty:
      continue

    mean_temp = float(df["temperature_2m"].mean())
    summary[z_key] = {
        "temp_c": mean_temp,
        "zone_name": raw_name,
        "samples": int(len(df)),
    }

  if summary:
    with open(disk_cache_file, "wb") as f:
      pickle.dump(summary, f)

  return summary


def fill_to_rgba(fill_val: float | None, alpha: int = 175) -> list[int]:
  """Maps reservoir fill percentage (0-100%) to shades of blue (light ice to deep navy)."""
  if fill_val is None or np.isnan(fill_val):
    return [148, 163, 184, 55]

  t = float(np.clip(fill_val / 100.0, 0.0, 1.0))
  r = int(round(219 * (1.0 - t) + 30 * t))
  g = int(round(234 * (1.0 - t) + 58 * t))
  b = int(round(254 * (1.0 - t) + 138 * t))
  return [r, g, b, alpha]


def temp_to_rgba(temp_val: float | None, alpha: int = 175) -> list[int]:
  """Maps temperature (-15°C to +25°C) from cool blue through neutral light to warm red."""
  if temp_val is None or np.isnan(temp_val):
    return [148, 163, 184, 55]

  t = float(np.clip((temp_val + 15.0) / 40.0, 0.0, 1.0))
  if t < 0.5:
    u = t / 0.5
    r = int(round(37 * (1.0 - u) + 241 * u))
    g = int(round(99 * (1.0 - u) + 245 * u))
    b = int(round(235 * (1.0 - u) + 249 * u))
  else:
    u = (t - 0.5) / 0.5
    r = int(round(241 * (1.0 - u) + 220 * u))
    g = int(round(245 * (1.0 - u) + 38 * u))
    b = int(round(249 * (1.0 - u) + 38 * u))
  return [r, g, b, alpha]


col1, col2, col3 = st.columns([2, 2, 1.5])

with col1:
  layer_choice = st.selectbox("Select Area Layer", list(LAYERS.keys()))

with col3:
  map_metric = st.selectbox(
      "Map Metric",
      options=["Reservoir Fill Level", "Temperature (°C)"],
  )

path = LAYERS[layer_choice]
if not path.exists():
  st.warning(f"File not found: {path}")
  st.stop()

is_vass_layer = layer_choice == VASS_LAYER_NAME
gdf = load_layer(str(path), dissolve_vass=is_vass_layer)
if gdf.empty:
  st.warning("No valid geometries found in this layer.")
  st.stop()

label_col = pick_label_col(gdf)
gdf["label"] = gdf[label_col].astype(str)
gdf["_zone_key"] = gdf["label"].apply(normalize_zone_key)

with col2:
  options = ["None (Show all)"] + sorted(gdf["label"].unique().tolist())
  highlighted_area = st.selectbox("Highlight One Area", options=options)

processed_data = st.session_state.get("processed_data")
available_months = extract_available_months(processed_data)

selected_months: tuple[str, str] | None = None
if available_months:
  desired_start = "2023-11"
  desired_end = "2026-11"

  default_start = (
      desired_start
      if desired_start in available_months
      else available_months[0]
  )
  default_end = (
      desired_end if desired_end in available_months else available_months[-1]
  )

  saved_months = st.session_state.get("map_selected_months")
  if (
      isinstance(saved_months, (tuple, list))
      and len(saved_months) == 2
      and saved_months[0] in available_months
      and saved_months[1] in available_months
  ):
    default_start, default_end = saved_months[0], saved_months[1]

  selected_months = st.select_slider(
      "Select a subset of months:",
      options=available_months,
      value=(default_start, default_end),
      key="map_month_slider",
  )
  st.session_state["map_selected_months"] = selected_months

is_temp_metric = map_metric == "Temperature (°C)"
area_type_filter = "VASS" if is_vass_layer else None

if is_temp_metric:
  points_path = resolve_project_path("zone_weather_points.pkl")
  points_bytes = load_zone_points_bytes(str(points_path))
  zone_keys_tuple = tuple(
      sorted(set(k for k in gdf["_zone_key"].tolist() if k))
  )
  with st.spinner("Loading cached or ERA5 temperature data..."):
    summary_map = summarize_temperatures(
        zone_keys_tuple=zone_keys_tuple,
        points_pickle_bytes=points_bytes,
        month_range=selected_months,
        year=2024,
    )
  has_metric_data = bool(summary_map)
  if summary_map:
    st.session_state["map_openmeteo_loaded"] = True
  if not has_metric_data:
    st.info(
        "No matching ERA5 temperature points found for this layer/month range."
        " Showing outlines—check `zone_weather_points.pkl`."
    )
else:
  summary_map = summarize_reservoir_levels(
      processed_data,
      area_type_filter=area_type_filter,
      month_range=selected_months,
  )
  has_metric_data = bool(summary_map)
  if not has_metric_data:
    st.info(
        "No reservoir fill data found for the selected filters/months yet."
        " Showing region outlines—check your data or month range."
    )

has_highlight = highlighted_area != "None (Show all)"
plot_gdf = gdf.copy()
plot_gdf["is_selected"] = (
    plot_gdf["label"] == highlighted_area if has_highlight else False
)

if is_temp_metric:
  plot_gdf["metric_val"] = plot_gdf["_zone_key"].map(
      lambda k: summary_map[k]["temp_c"] if k in summary_map else np.nan
  )
  plot_gdf["metric_label"] = plot_gdf["metric_val"].apply(
      lambda v: f"{v:.1f} °C" if v is not None and not np.isnan(v) else "N/A"
  )
  plot_gdf["fill_rgba"] = plot_gdf.apply(
      lambda row: (
          temp_to_rgba(
              row["metric_val"], alpha=225 if row["is_selected"] else 165
          )
          if has_metric_data
          else ([37, 99, 235, 90] if row["is_selected"] else [0, 0, 0, 0])
      ),
      axis=1,
  )
  tooltip_metric_title = "Mean Temp (ERA5)"
else:
  plot_gdf["metric_val"] = plot_gdf["_zone_key"].map(
      lambda k: summary_map[k]["fill_pct"] if k in summary_map else np.nan
  )
  plot_gdf["metric_label"] = plot_gdf["metric_val"].apply(
      lambda v: f"{v:.1f}%" if v is not None and not np.isnan(v) else "N/A"
  )
  plot_gdf["fill_rgba"] = plot_gdf.apply(
      lambda row: (
          fill_to_rgba(
              row["metric_val"], alpha=225 if row["is_selected"] else 165
          )
          if has_metric_data
          else ([37, 99, 235, 90] if row["is_selected"] else [0, 0, 0, 0])
      ),
      axis=1,
  )
  tooltip_metric_title = "Reservoir Fill (Latest)"

plot_gdf["line_rgba"] = plot_gdf["is_selected"].apply(
    lambda sel: [239, 68, 68, 245] if sel else [30, 64, 175, 210]
)

plot_gdf["line_w"] = plot_gdf["is_selected"].apply(
    lambda sel: float(0.1) if sel else float(0.1)
)

bounds = plot_gdf.total_bounds
view = pdk.ViewState(
    longitude=float((bounds[0] + bounds[2]) / 2),
    latitude=float((bounds[1] + bounds[3]) / 2),
    zoom=4.8,
    pitch=0,
)

layer = pdk.Layer(
    "GeoJsonLayer",
    data=plot_gdf.__geo_interface__,
    pickable=True,
    stroked=True,
    filled=True,
    get_line_color="properties.line_rgba",
    get_fill_color="properties.fill_rgba",
    get_line_width="properties.line_w",
    line_width_units="pixels",
    line_width_min_pixels=0,
    line_width_max_pixels=8,
)

deck = pdk.Deck(
    layers=[layer],
    initial_view_state=view,
    tooltip={
        "html": (
            "<b>Area:</b> {label}<br/>"
            f"<b>{tooltip_metric_title}:</b> "
            "{metric_label}"
        ),
        "style": {"backgroundColor": "#111827", "color": "white"},
    },
)

map_col, info_col = st.columns([2.4, 1.2], gap="large")

with map_col:
  st.pydeck_chart(deck, use_container_width=True, height=540)
  if is_temp_metric:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:10px;margin-top:4px;font-size:0.85rem;">
          <span><b>Temperature:</b> -15 °C</span>
          <div style="flex:1;height:12px;border-radius:6px;background:linear-gradient(90deg, rgb(37,99,235) 0%, rgb(241,245,249) 50%, rgb(220,38,38) 100%);"></div>
          <span>+25 °C</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
  else:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:10px;margin-top:4px;font-size:0.85rem;">
          <span><b>Fill Level (Latest):</b> 0%</span>
          <div style="flex:1;height:12px;border-radius:6px;background:linear-gradient(90deg, rgb(219,234,254) 0%, rgb(147,197,253) 35%, rgb(59,130,246) 70%, rgb(30,58,138) 100%);"></div>
          <span>100%</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with info_col:
  st.subheader("Zone Details")
  if selected_months:
    st.caption(f"Period: {selected_months[0]} → {selected_months[1]}")
  if has_highlight:
    sel_row = plot_gdf[plot_gdf["label"] == highlighted_area].iloc[0]
    zone_key = sel_row["_zone_key"]
    zone_info = summary_map.get(zone_key, {})
    metric_val = zone_info.get("temp_c" if is_temp_metric else "fill_pct")

    st.markdown(f"**Selected Zone:** `{highlighted_area}`")
    if is_temp_metric:
      st.metric(
          label="Mean Temperature (ERA5)",
          value=(
              f"{metric_val:.1f} °C"
              if metric_val is not None and not np.isnan(metric_val)
              else "N/A"
          ),
      )
      if "zone_name" in zone_info:
        st.caption(f"Matched weather zone: {zone_info['zone_name']}")
    else:
      st.metric(
          label="Fill Level (Latest)",
          value=(
              f"{metric_val:.1f}%"
              if metric_val is not None and not np.isnan(metric_val)
              else "N/A"
          ),
          delta=(
              f"{zone_info['change']:+.1f}%"
              if "change" in zone_info
              else None
          ),
      )
      if "date" in zone_info:
        st.caption(f"Latest record in range: {zone_info['date']}")
      if "fill_TWh" in zone_info and "capacity_TWh" in zone_info:
        st.write(
            f"**Stored / Capacity:** {zone_info['fill_TWh']:.2f} / "
            f"{zone_info['capacity_TWh']:.2f} TWh"
        )
      elif "fill_TWh" in zone_info:
        st.write(f"**Stored Volume:** {zone_info['fill_TWh']:.2f} TWh")
  else:
    st.caption(
        "Select a zone in **Highlight One Area** to inspect its details."
    )
    overview_df = plot_gdf[["label", "metric_label"]].rename(
        columns={
            "label": "Zone",
            "metric_label": "Mean Temp" if is_temp_metric else "Latest Fill",
        }
    )
    st.dataframe(overview_df, hide_index=True, use_container_width=True)

table_gdf = (
    plot_gdf[plot_gdf["label"] == highlighted_area]
    if has_highlight
    else plot_gdf
)
with st.expander("Region Summary & Attributes"):
  hide_cols = {
      "geometry",
      "_zone_key",
      "is_selected",
      "fill_rgba",
      "line_rgba",
      "line_w",
  }
  cols = [c for c in table_gdf.columns if c not in hide_cols]
  st.dataframe(table_gdf[cols], hide_index=True, use_container_width=True)
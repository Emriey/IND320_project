from pathlib import Path
from typing import Any
import pandas as pd
import plotly.graph_objects as go
from pymongo import MongoClient
from pymongo.errors import PyMongoError
import requests
import streamlit as st

st.header("Data Status & Pipeline Health")
st.caption(
    "Live overview of session data, Open-Meteo weather cache/reachability, and"
    " MongoDB connectivity."
)


@st.cache_resource
def init_connection() -> MongoClient | None:
  """Initializes and caches a MongoDB client using Streamlit secrets."""
  try:
    mongo_cfg = st.secrets.get("mongo", {})
    mongo_uri = mongo_cfg.get("uri")
    if not mongo_uri:
      return None
    return MongoClient(mongo_uri, serverSelectionTimeoutMS=4000)
  except Exception:
    return None


def check_mongo_status() -> dict[str, Any]:
  """Checks MongoDB ping and optional database/collection stats."""
  info: dict[str, Any] = {
      "name": "MongoDB",
      "status": "Disconnected",
      "badge": "error",
      "detail": "Missing `st.secrets['mongo']['uri']` or client error.",
      "records": 0,
      "date_range": "—",
      "databases": [],
  }
  client = init_connection()
  if client is None:
    return info

  try:
    client.admin.command("ping")
    info["status"] = "Connected"
    info["badge"] = "success"
    info["detail"] = "Ping succeeded (`serverSelectionTimeoutMS=4000`)."

    mongo_cfg = st.secrets.get("mongo", {})
    db_name = mongo_cfg.get("database") or mongo_cfg.get("db")
    coll_name = mongo_cfg.get("collection")

    try:
      db_names = client.list_database_names()
      info["databases"] = db_names
    except PyMongoError:
      db_names = []

    target_db = db_name or (db_names[0] if db_names else None)
    if target_db:
      db = client[target_db]
      colls = db.list_collection_names()
      if coll_name and coll_name in colls:
        count = db[coll_name].estimated_document_count()
        info["records"] = int(count)
        info["detail"] = f"Connected to `{target_db}.{coll_name}`."
      elif colls:
        total_docs = sum(
            db[c].estimated_document_count() for c in colls[:10]
        )
        info["records"] = int(total_docs)
        info["detail"] = (
            f"Connected to `{target_db}` ({len(colls)} collection(s))."
        )
  except PyMongoError as exc:
    info["status"] = "Error"
    info["badge"] = "error"
    info["detail"] = f"MongoDB error: {exc}"
  except Exception as exc:
    info["status"] = "Error"
    info["badge"] = "error"
    info["detail"] = f"Unexpected error: {exc}"

  return info


def check_reservoir_status() -> dict[str, Any]:
  """Inspects processed NVE reservoir data in st.session_state."""
  info: dict[str, Any] = {
      "name": "Reservoir Data (NVE)",
      "status": "Not Loaded",
      "badge": "warning",
      "detail": "`st.session_state['processed_data']` is empty or not loaded yet.",
      "records": 0,
      "date_range": "—",
      "df": None,
  }
  raw = st.session_state.get("processed_data")
  if isinstance(raw, pd.DataFrame) and not raw.empty:
    df = raw.copy()
    date_col = (
        "date_Id"
        if "date_Id" in df.columns
        else ("dato_Id" if "dato_Id" in df.columns else ("date" if "date" in df.columns else None))
    )
    records = len(df)
    date_str = "—"
    if date_col:
      dt = pd.to_datetime(df[date_col], errors="coerce").dropna()
      if not dt.empty:
        date_str = f"{dt.min().strftime('%Y-%m-%d')} → {dt.max().strftime('%Y-%m-%d')}"

    info.update(
        {
            "status": "Loaded",
            "badge": "success",
            "detail": f"Available in session state ({len(df.columns)} columns).",
            "records": records,
            "date_range": date_str,
            "df": df,
            "date_col": date_col,
        }
    )
  return info


def check_openmeteo_status() -> dict[str, Any]:
  """Checks Open-Meteo session/cache artifacts and archive endpoint reachability."""
  weather_session = st.session_state.get("weather_df")
  has_session_weather = (
      isinstance(weather_session, pd.DataFrame) and not weather_session.empty
  )
  cache_dir_exists = Path(".cache").exists()
  points_pkl_exists = Path("zone_weather_points.pkl").exists()

  api_reachable = False
  api_latency_ms: float | None = None
  api_msg = "Not checked"
  try:
    resp = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": 59.91,
            "longitude": 10.75,
            "start_date": "2024-01-01",
            "end_date": "2024-01-02",
            "hourly": "temperature_2m",
        },
        timeout=5,
    )
    api_latency_ms = round(resp.elapsed.total_seconds() * 1000, 1)
    if resp.status_code == 200:
      api_reachable = True
      api_msg = f"Archive API reachable (HTTP 200, {api_latency_ms} ms)"
    else:
      api_msg = f"Archive API returned HTTP {resp.status_code}"
  except requests.RequestException as exc:
    api_msg = f"Archive API unreachable ({type(exc).__name__})"

  records = len(weather_session) if has_session_weather else 0
  date_str = "—"
  if has_session_weather and "date" in weather_session.columns:
    w_dt = pd.to_datetime(weather_session["date"], errors="coerce").dropna()
    if not w_dt.empty:
      date_str = f"{w_dt.min().strftime('%Y-%m-%d')} → {w_dt.max().strftime('%Y-%m-%d')}"

  if has_session_weather or api_reachable:
    status = "Ready" if (has_session_weather or api_reachable) else "Cached"
    badge = "success" if api_reachable else "warning"
  else:
    status = "Offline / Uncached"
    badge = "error"

  detail_parts = [api_msg]
  detail_parts.append(
      f"Session rows: {records:,}" if has_session_weather else "Session rows: 0"
  )
  detail_parts.append(f"Points pickle: {'Yes' if points_pkl_exists else 'No'}")
  detail_parts.append(f"HTTP cache: {'Yes' if cache_dir_exists else 'No'}")

  return {
      "name": "Open-Meteo",
      "status": status,
      "badge": badge,
      "detail": " • ".join(detail_parts),
      "records": records,
      "date_range": date_str,
      "api_reachable": api_reachable,
      "latency_ms": api_latency_ms,
      "has_session_weather": has_session_weather,
      "points_pkl_exists": points_pkl_exists,
      "cache_dir_exists": cache_dir_exists,
  }


if st.button("Refresh Status Checks"):
  st.cache_data.clear()
  st.rerun()

res_info = check_reservoir_status()
om_info = check_openmeteo_status()
mongo_info = check_mongo_status()

# --- Top KPI Cards ---
c1, c2, c3 = st.columns(3)
with c1:
  st.subheader("Reservoir Data")
  if res_info["badge"] == "success":
    st.success(f"Status: {res_info['status']}")
  else:
    st.warning(f"Status: {res_info['status']}")
  st.metric("Rows in Session", f"{res_info['records']:,}")
  st.caption(f"Date Range: {res_info['date_range']}")
  st.caption(res_info["detail"])

with c2:
  st.subheader("Open-Meteo")
  if om_info["badge"] == "success":
    st.success(f"Status: {om_info['status']}")
  elif om_info["badge"] == "warning":
    st.warning(f"Status: {om_info['status']}")
  else:
    st.error(f"Status: {om_info['status']}")
  st.metric("Weather Rows in Session", f"{om_info['records']:,}")
  st.caption(f"Date Range: {om_info['date_range']}")
  st.caption(om_info["detail"])

with c3:
  st.subheader("MongoDB")
  if mongo_info["badge"] == "success":
    st.success(f"Status: {mongo_info['status']}")
  else:
    st.error(f"Status: {mongo_info['status']}")
  st.metric("Estimated Documents", f"{mongo_info['records']:,}")
  st.caption(
      "Databases:"
      f" {', '.join(mongo_info['databases'][:5]) if mongo_info['databases'] else '—'}"
  )
  st.caption(mongo_info["detail"])

st.divider()

# --- Summary Table & Visual Chart ---
summary_df = pd.DataFrame(
    [
        {
            "Source": res_info["name"],
            "Status": res_info["status"],
            "Records / Docs": res_info["records"],
            "Date Range": res_info["date_range"],
            "Details": res_info["detail"],
        },
        {
            "Source": om_info["name"],
            "Status": om_info["status"],
            "Records / Docs": om_info["records"],
            "Date Range": om_info["date_range"],
            "Details": om_info["detail"],
        },
        {
            "Source": mongo_info["name"],
            "Status": mongo_info["status"],
            "Records / Docs": mongo_info["records"],
            "Date Range": mongo_info["date_range"],
            "Details": mongo_info["detail"],
        },
    ]
)

st.subheader("Status Summary Table")
st.dataframe(summary_df, use_container_width=True, hide_index=True)

fig_counts = go.Figure(
    data=[
        go.Bar(
            x=summary_df["Source"],
            y=summary_df["Records / Docs"],
            text=summary_df["Status"],
            textposition="auto",
            marker_color=["#38bdf8", "#34d399", "#f59e0b"],
        )
    ]
)
fig_counts.update_layout(
    title="Available Records / Documents by Source",
    xaxis_title="Data Source",
    yaxis_title="Count",
    height=360,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin={"t": 45, "b": 40, "l": 60, "r": 20},
)
st.plotly_chart(fig_counts, use_container_width=True)

# --- Detailed Reservoir Breakdown ---
with st.expander("Reservoir Dataset Details", expanded=res_info["df"] is not None):
  if res_info["df"] is not None:
    df_res = res_info["df"]
    if "areaType" in df_res.columns:
      area_counts = (
          df_res["areaType"]
          .value_counts(dropna=False)
          .rename_axis("areaType")
          .reset_index(name="rows")
      )
      st.write("**Rows by `areaType`:**")
      st.dataframe(area_counts, use_container_width=True, hide_index=True)
    if "fill level" in df_res.columns:
      null_fill = int(df_res["fill level"].isna().sum())
      st.write(f"**Missing `fill level` values:** {null_fill:,}")
    st.dataframe(df_res.head(10), use_container_width=True)
  else:
    st.info(
        "Visit **Home page** first to fetch and cache reservoir data into"
        " `st.session_state['processed_data']`."
    )
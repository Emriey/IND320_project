import numpy as np
import pandas as pd
import streamlit as st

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
  present_nrs = set(
      pd.to_numeric(
          df.loc[df["_norm_type"] == selected_type, nr_col], errors="coerce"
      )
      .dropna()
      .astype(int)
      .tolist()
  )

  if allowed is not None:
    matched = [n for n in allowed if n in present_nrs]
    return matched if matched else allowed

  return sorted(present_nrs)


# Title of the page.
st.header("Data Visualization Dashboard")

# The code below checks the session_state for cached dataframe. Just like the tables page.
# This way I only process the data once, cache it in the home page and use it on the other pages.
if "processed_data" in st.session_state:
  df = st.session_state["processed_data"].copy()
  st.success("Data successfully loaded.")
else:
  st.warning(
      "No data could not be found, please return to home page and check the API"
      " connection."
  )

st.subheader("Plot Overview of the data")

# We double check that the dataframe is loaded.
if "df" in locals() and df is not None:
  # Creating a month column (YYYY-MM).
  df["date_Id"] = pd.to_datetime(df["date_Id"])
  df["Month"] = df["date_Id"].dt.strftime("%Y-%m")

  # Got multiple months before, we only need one of each for the slider.
  months = sorted(df["Month"].unique())
  default_end_idx = min(1, len(months) - 1) if len(months) > 0 else 0

  # https://docs.streamlit.io/develop/api-reference/widgets/st.select_slider
  selected_months = st.select_slider(
      "Select a subset of months:",
      options=months,
      value=(months[0], months[default_end_idx]) if months else None,
  )

  # Setting the drop-down menu.
  numeric_columns = (
      df.select_dtypes(include=["number"])
      .columns.drop(["areaNr", "iso_year", "iso_week"], errors="ignore")
      .tolist()
  )
  column_options = ["All Columns"] + numeric_columns
  selected_column = st.selectbox(
      "Choose a column to plot:", options=column_options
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

  if type_col and nr_col:
    df["_norm_type"] = df[type_col].astype(str).str.strip().str.upper()
    df["_norm_nr"] = pd.to_numeric(df[nr_col], errors="coerce")

    present_types = df["_norm_type"].dropna().unique().tolist()
    ordered_types = [t for t in AREA_TYPE_ORDER if t in present_types]
    extra_types = sorted(set(present_types) - set(AREA_TYPE_ORDER))
    area_options = ordered_types + extra_types
    if "VASS" not in area_options:
      area_options.append("VASS")

    selected_area = st.radio("Choose an area:", options=area_options)
    st.info(
        "Area number '0' only has data for 'NO' type areas, 'EL' uses 1–5, and"
        " 'VASS' uses 1–3."
    )

    area_numbers = get_area_number_options(df, selected_area, type_col, nr_col)
    selected_areaNr = st.selectbox(
        "Choose an area number:", options=area_numbers
    )

    month_mask = (
        (df["Month"] >= selected_months[0])
        & (df["Month"] <= selected_months[1])
        if selected_months
        else True
    )
    filtered_df = df[
        month_mask
        & (df["_norm_type"] == selected_area)
        & (df["_norm_nr"] == selected_areaNr)
    ]
  else:
    areas = sorted(df["areaType"].unique())
    selected_area = st.radio("Choose an area:", options=areas)
    st.info(
        "Area number 0 only has data for NO type areas. Please choose another"
        " area number for other types."
    )

    area_numbers = sorted(df["areaNr"].unique())
    selected_areaNr = st.selectbox(
        "Choose an area number:", options=area_numbers
    )

    month_mask = (
        (df["Month"] >= selected_months[0])
        & (df["Month"] <= selected_months[1])
        if selected_months
        else True
    )
    filtered_df = df[
        month_mask
        & (df["areaType"] == selected_area)
        & (df["areaNr"] == selected_areaNr)
    ]

  # Plotting the data (using date_id for a proper time-series x-axis & the data filtered according to month slider).
  st.subheader(f"Plot for: {selected_column}")

  if filtered_df.empty:
    st.warning(
        f"No rows found for Area Type **{selected_area}**, Area Number"
        f" **{selected_areaNr}** in the selected month range."
    )
  elif selected_column == "All Columns":
    st.line_chart(filtered_df.set_index("date_Id")[numeric_columns])
  else:
    st.line_chart(filtered_df.set_index("date_Id")[selected_column])
else:
  st.warning("CSV file could not be found, please return to home page.")
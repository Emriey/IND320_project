from pathlib import Path
import geopandas as gpd
import pandas as pd
from shapely import force_2d

# Anchor to project root regardless of where the script/notebook is run from
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SHAPE_DIR = PROJECT_ROOT / "notebooks" / "shape_files"
OUT_GEOJSON = PROJECT_ROOT / "files" / "geojson" / "magasinstatistikk_areas.geojson"
OUT_GEOJSON.parent.mkdir(parents=True, exist_ok=True)

EL_SHP = SHAPE_DIR / "ElspotOmraader.shp"
VASS_SHP = SHAPE_DIR / "Vassdragsomraader.shp"
REGINE_SHP = SHAPE_DIR / "Nedborfelt_RegineEnhet.shp"


def prepare_gdf(gdf: gpd.GeoDataFrame, tolerance: float = 0.004) -> gpd.GeoDataFrame:
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf["geometry"].apply(force_2d)
    gdf = gdf.set_geometry("geometry")
    if gdf.crs is not None:
        gdf = gdf.to_crs(epsg=4326)
    gdf["geometry"] = gdf["geometry"].simplify(tolerance=tolerance, preserve_topology=True)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    return gdf


def extract_area_number(row, candidates: list[str]) -> int | None:
    for col in candidates:
        if col in row and pd.notna(row[col]):
            text = str(row[col]).strip()
            digits = "".join(ch for ch in text.split(".")[0] if ch.isdigit())
            if digits:
                return int(digits)
    return None


layers: list[gpd.GeoDataFrame] = []

# 1. EL areas (1 to 5) — optional if you don't have the bidding-zone shapefile yet
if EL_SHP.exists():
    el_raw = prepare_gdf(gpd.read_file(EL_SHP, encoding="latin1"), tolerance=0.004)
    el_rows = []
    for _, row in el_raw.iterrows():
        nr = extract_area_number(row, ["areaNr", "omrnr", "ElSpotOmr", "spotOmr", "nr", "id"])
        if nr in {1, 2, 3, 4, 5}:
            el_rows.append(
                {
                    "areaType": "EL",
                    "areaNr": nr,
                    "name": f"EL {nr}",
                    "geometry": row.geometry,
                }
            )
    if el_rows:
        el_gdf = gpd.GeoDataFrame(el_rows, crs="EPSG:4326").dissolve(
            by=["areaType", "areaNr", "name"], as_index=False
        )
        layers.append(el_gdf)
else:
    print(f"Note: {EL_SHP} not found (skipping EL layer).")

# 2. VASS areas (1 to 3) — optional dedicated shapefile, or fallback from REGINE
if VASS_SHP.exists():
    vass_raw = prepare_gdf(gpd.read_file(VASS_SHP, encoding="latin1"), tolerance=0.004)
    vass_rows = []
    for _, row in vass_raw.iterrows():
        nr = extract_area_number(row, ["areaNr", "omrnr", "vassOmr", "vassdragNr", "nr", "id"])
        if nr in {1, 2, 3}:
            vass_rows.append(
                {
                    "areaType": "VASS",
                    "areaNr": nr,
                    "name": f"VASS {nr}",
                    "geometry": row.geometry,
                }
            )
    if vass_rows:
        vass_gdf = gpd.GeoDataFrame(vass_rows, crs="EPSG:4326").dissolve(
            by=["areaType", "areaNr", "name"], as_index=False
        )
        layers.append(vass_gdf)

# 3. NO (entirety of Norway) from REGINE_SHP or dissolved layers
if REGINE_SHP.exists():
    reg_raw = prepare_gdf(gpd.read_file(REGINE_SHP, encoding="latin1"), tolerance=0.005)
    no_geom = reg_raw.geometry.union_all()
    no_gdf = gpd.GeoDataFrame(
        [{"areaType": "NO", "areaNr": 0, "name": "NO", "geometry": no_geom}],
        crs="EPSG:4326",
    )
    layers.append(no_gdf)
elif layers:
    no_geom = pd.concat(layers, ignore_index=True).geometry.union_all()
    no_gdf = gpd.GeoDataFrame(
        [{"areaType": "NO", "areaNr": 0, "name": "NO", "geometry": no_geom}],
        crs="EPSG:4326",
    )
    layers.append(no_gdf)

if not layers:
    raise FileNotFoundError(
        f"No shapefiles found in {SHAPE_DIR}. Check that Nedborfelt_RegineEnhet.shp exists there."
    )

final_gdf = gpd.GeoDataFrame(pd.concat(layers, ignore_index=True), crs="EPSG:4326")
final_gdf.to_file(OUT_GEOJSON, driver="GeoJSON")

print("Saved:", OUT_GEOJSON)
print("Size (KB):", round(OUT_GEOJSON.stat().st_size / 1024, 1))
print(final_gdf[["areaType", "areaNr", "name"]])
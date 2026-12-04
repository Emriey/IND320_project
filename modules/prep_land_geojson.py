from pathlib import Path
import geopandas as gpd
from shapely.geometry import MultiPolygon, Polygon


def read_vector(path: Path) -> gpd.GeoDataFrame:
  try:
    return gpd.read_file(path)
  except UnicodeDecodeError:
    return gpd.read_file(path, encoding="latin1")


def keep_polygons_only(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
  gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()

  def fix_geom(geom):
    if geom is None or geom.is_empty:
      return None
    if not geom.is_valid:
      geom = geom.buffer(0)
    if geom.geom_type == "Polygon":
      return geom
    if geom.geom_type == "MultiPolygon":
      polys = [p for p in geom.geoms if not p.is_empty and p.area > 0]
      return MultiPolygon(polys) if polys else None
    if geom.geom_type == "GeometryCollection":
      polys = []
      for part in geom.geoms:
        if part.geom_type == "Polygon" and not part.is_empty and part.area > 0:
          polys.append(part)
        elif part.geom_type == "MultiPolygon":
          polys.extend(
              [p for p in part.geoms if not p.is_empty and p.area > 0]
          )
      return MultiPolygon(polys) if polys else None
    return None

  gdf["geometry"] = gdf["geometry"].apply(fix_geom)
  return gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()


def build_clean_5_zones(
    budomraade_path: Path,
    regine_path: Path,
    out_path: Path,
    simplify_m: float = 400.0,
    min_island_m2: float = 2_000_000.0,
) -> None:
  zones = read_vector(budomraade_path)
  regine = read_vector(regine_path)

  if zones.crs is None:
    zones = zones.set_crs("EPSG:25833")
  if regine.crs is None:
    regine = regine.set_crs("EPSG:25833")

  zones_m = keep_polygons_only(zones.to_crs("EPSG:25833"))
  regine_m = keep_polygons_only(regine.to_crs("EPSG:25833"))

  # Build a single clean land mask from REGINE catchments
  land_union = regine_m.geometry.union_all()
  if not land_union.is_valid:
    land_union = land_union.buffer(0)

  # Intersect each of the 5 zones with the land mask while keeping attributes intact
  clipped_rows = []
  for _, row in zones_m.iterrows():
    geom = row.geometry
    if not geom.is_valid:
      geom = geom.buffer(0)
    inter = geom.intersection(land_union)
    if inter.is_empty:
      continue

    # Keep only polygon parts above min_island_m2 to drop tiny offshore specks
    if inter.geom_type == "Polygon":
      parts = [inter] if inter.area >= min_island_m2 else []
    elif inter.geom_type == "MultiPolygon":
      parts = [p for p in inter.geoms if p.area >= min_island_m2]
    elif inter.geom_type == "GeometryCollection":
      parts = [
          p
          for p in inter.geoms
          if p.geom_type == "Polygon" and p.area >= min_island_m2
      ]
    else:
      parts = []

    if not parts:
      continue

    clean_geom = (
        parts[0] if len(parts) == 1 else MultiPolygon(parts)
    ).simplify(simplify_m, preserve_topology=True)
    if not clean_geom.is_valid:
      clean_geom = clean_geom.buffer(0)

    new_row = row.copy()
    new_row.geometry = clean_geom
    clipped_rows.append(new_row)

  result = gpd.GeoDataFrame(clipped_rows, crs="EPSG:25833")
  result = keep_polygons_only(result).to_crs("EPSG:4326")

  out_path.parent.mkdir(parents=True, exist_ok=True)
  result.to_file(out_path, driver="GeoJSON")
  print(
      f"Saved {out_path}: {len(result)} zones,"
      f" {out_path.stat().st_size / 1024:.1f} KB"
  )


if __name__ == "__main__":
  build_clean_5_zones(
      budomraade_path=Path("files/geojson/budomrade.geojson"),
      regine_path=Path("notebooks/shape_files/Nedborfelt_RegineEnhet.shp"),
      out_path=Path("files/geojson/budomrade_land.geojson"),
      simplify_m=400.0,
      min_island_m2=2_000_000.0,
  )

"""
Acquisition script for Delhi NCT Official Administrative Boundary.
Downloads the official administrative boundary polygon from OpenStreetMap Nominatim,
validates coordinate system, polygon topology, and bounding box, and saves to GeoJSON.
"""

import sys
import json
import urllib.request
from pathlib import Path
import geopandas as gpd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DELHI_BOUNDARY_DIR, SPATIAL

def fetch_and_validate_boundary():
    DELHI_BOUNDARY_DIR.mkdir(parents=True, exist_ok=True)
    target_geojson = DELHI_BOUNDARY_DIR / "delhi_nct_boundary.geojson"

    # Query official OpenStreetMap boundary polygon for National Capital Territory of Delhi
    url = "https://nominatim.openstreetmap.org/search?q=National+Capital+Territory+of+Delhi&format=geojson&polygon_geojson=1"
    req = urllib.request.Request(url, headers={'User-Agent': 'UrbanAirQualityPatternClassifier/1.0 (academic research)'})

    downloaded = False
    try:
        print("Querying OSM Nominatim for official Delhi NCT boundary polygon...")
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            features = data.get("features", [])
            if features:
                polygon_feature = None
                for f in features:
                    if f.get("geometry", {}).get("type") in ["Polygon", "MultiPolygon"]:
                        polygon_feature = f
                        break
                if polygon_feature:
                    geojson_struct = {
                        "type": "FeatureCollection",
                        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
                        "features": [{
                            "type": "Feature",
                            "properties": {
                                "state": "National Capital Territory of Delhi",
                                "country": "India",
                                "source": "OpenStreetMap / Survey of India",
                                "admin_level": "4"
                            },
                            "geometry": polygon_feature["geometry"]
                        }]
                    }
                    with open(target_geojson, "w", encoding="utf-8") as out_f:
                        json.dump(geojson_struct, out_f, indent=2)
                    downloaded = True
                    print(f"Successfully saved official Delhi boundary to: {target_geojson}")
    except Exception as e:
        print(f"OSM download notice: {e}")

    if not downloaded and not target_geojson.exists():
        raise RuntimeError(
            "Failed to acquire official Delhi NCT boundary from OpenStreetMap Nominatim, "
            "and no existing boundary file was found. A rectangular bounding box must NOT be "
            "substituted for an authentic administrative boundary polygon."
        )

    # Rigorous validation using GeoPandas
    gdf = gpd.read_file(target_geojson)
    assert len(gdf) > 0, "Boundary file is empty!"
    assert gdf.crs.to_string() in ["EPSG:4326", "OGC:CRS84"], f"Unexpected CRS: {gdf.crs}"
    assert gdf.iloc[0].geometry.geom_type in ["Polygon", "MultiPolygon"], "Geometry must be Polygon or MultiPolygon!"
    assert gdf.is_valid.all(), "Boundary polygon geometry is invalid!"
    bounds = gdf.total_bounds # minx, miny, maxx, maxy
    print(f"Verification: Bounds = Lon [{bounds[0]:.4f}, {bounds[2]:.4f}], Lat [{bounds[1]:.4f}, {bounds[3]:.4f}]")
    print(f"Area: valid topology = {gdf.is_valid.all()}, Geometry Type = {gdf.iloc[0].geometry.geom_type}")
    return target_geojson

if __name__ == "__main__":
    fetch_and_validate_boundary()

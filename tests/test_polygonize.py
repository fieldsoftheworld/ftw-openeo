"""Tests for optional ftw-fbp BoundaryVote polygonization."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin

from ftw_openeo.polygonize import PolygonizeOptions, fill_holes_indexed, polygonize_raster


def test_fill_holes_indexed_rules() -> None:
    inst = np.ones((32, 32), dtype=np.int32)
    inst[5, 5:20] = 0  # 15 px hole -> filled at max_area=16
    inst[10, 5:21] = 0  # 16 px hole -> strictly excluded at max_area=16
    inst[0:2, 25] = 0  # border-connected -> kept
    inst[20:, 16:] = 2
    inst[24:26, 15:17] = 0  # shared by owners 1 and 2 -> kept

    out = fill_holes_indexed(inst, max_area=16)
    assert np.all(out[5, 5:20] == 1)
    assert np.all(out[10, 5:21] == 0)
    assert np.all(out[0:2, 25] == 0)
    assert np.all(out[24:26, 15:17] == 0)


def test_polygonize_raster_with_boundary_vote(tmp_path: Path) -> None:
    # Build a synthetic 2.5 m (128x128 = 320m x 320m) raster with two large distinct fields
    # separated by a strong boundary strip so BoundaryVote yields exactly 2 parcels.
    scores = np.zeros((2, 128, 128), dtype=np.uint8)
    # Field 1: 40x40 px = 1600 px * 6.25 m2 = 10,000 m2 (> 900 m2 min area)
    scores[0, 10:50, 10:50] = 230
    scores[1, 10:50, 50:52] = 230
    # Field 2: adjacent to Field 1 across boundary strip
    scores[0, 10:50, 52:92] = 220

    tif_path = tmp_path / "scores.tif"
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=2,
        dtype="uint8",
        crs="EPSG:32632",
        transform=from_origin(600000.0, 5400000.0, 2.5, 2.5),
    ) as ds:
        ds.write(scores)

    out_pq = tmp_path / "parcels.parquet"
    res = polygonize_raster(
        tif_path,
        out_pq,
        options=PolygonizeOptions(
            recipe="prob10-holes100-v1",
            simplify_tolerance_m=5.0,
            fast=False,
        ),
    )
    assert res.parcel_count == 2
    assert res.recipe == "prob10-holes100-v1"
    assert res.simplified is True
    assert out_pq.is_file()

    gdf = gpd.read_parquet(out_pq)
    assert len(gdf) == 2
    assert set(gdf.columns) >= {"parcel_id", "area_m2", "pf_mean", "pb_mean", "geometry"}
    assert (gdf["pf_mean"] > 0.7).all()
    assert gdf.crs.to_epsg() == 4326

    # Also verify legacy ftw-2e recipe + GeoJSON output.
    out_gj = tmp_path / "parcels.geojson"
    res2 = polygonize_raster(
        tif_path,
        out_gj,
        options=PolygonizeOptions(
            recipe="ftw-2e",
            simplify_tolerance_m=None,
            output_crs=None,
            fast=False,
        ),
    )
    assert res2.parcel_count == 2
    assert res2.crs == "EPSG:32632"
    assert out_gj.is_file()

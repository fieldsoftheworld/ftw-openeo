"""Tests for numerical parity metrics and raster comparison."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from ftw_openeo.parity import compare_arrays, compare_rasters, published_ftw_cog_url


def test_published_ftw_cog_url_layout() -> None:
    url = published_ftw_cog_url("32UPU_0_0", 2024)
    assert url == (
        "https://data.source.coop/ftw/global-data-2e/raster/2024/"
        "zone=32/gzd=32U/32UPU_0_0/32UPU_0_0.tif"
    )


def test_compare_arrays_exact_and_one_u8_diff() -> None:
    rng = np.random.default_rng(11)
    ref = rng.integers(0, 256, size=(2, 64, 64), dtype=np.uint8)
    pred = ref.copy()
    pred[0, 10, 10] = np.uint8(min(int(pred[0, 10, 10]) + 1, 255))
    metrics = compare_arrays(pred, ref)
    assert len(metrics) == 2
    assert metrics[0].band == "field"
    assert metrics[0].max_abs_diff_u8 <= 1
    assert metrics[0].within_1_frac == 1.0
    assert metrics[1].band == "boundary"
    assert metrics[1].exact_match_frac == 1.0


def test_compare_arrays_float32_normalizes_to_uint8() -> None:
    ref = np.array([[[0, 128, 255]], [[255, 0, 128]]], dtype=np.uint8)
    pred_f32 = ref.astype(np.float32) / np.float32(255.0)
    metrics = compare_arrays(pred_f32, ref)
    assert all(m.exact_match_frac == 1.0 for m in metrics)


def test_compare_rasters_overlap_and_crop(tmp_path: Path) -> None:
    arr = np.zeros((2, 64, 64), dtype=np.uint8)
    arr[0, 10:50, 10:50] = 200
    arr[1, 10:50, 10] = 180

    p1 = tmp_path / "pred.tif"
    p2 = tmp_path / "ref.tif"
    profile = {
        "driver": "GTiff",
        "height": 64,
        "width": 64,
        "count": 2,
        "dtype": "uint8",
        "crs": "EPSG:32632",
        "transform": from_origin(600000.0, 5400000.0, 2.5, 2.5),
    }
    with rasterio.open(p1, "w", **profile) as ds:
        ds.write(arr)
    with rasterio.open(p2, "w", **profile) as ds:
        ds.write(arr)

    metrics = compare_rasters(p1, p2, crop_margin_px=4)
    assert metrics[0].n_pixels == 56 * 56
    assert metrics[0].max_abs_diff_u8 == 0
    assert metrics[0].pearson_r == pytest.approx(1.0)

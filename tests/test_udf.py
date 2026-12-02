"""Tests for rendered PEP 723 openEO Python 3.11 UDF execution."""

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from openeo.metadata import CollectionMetadata
from openeo.udf import UdfData, XarrayDataCube
from openeo.udf.run_code import extract_udf_dependencies, load_module_from_string, run_udf_code

from ftw_openeo.inference import predict_stack
from ftw_openeo.registry import FTW_Q_UNET_EFB3, InferenceConfig, OpenEOExecutionConfig
from ftw_openeo.udf_templates import build_inference_udf, build_udf_context


class _DeterministicSession:
    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        x = input_feed["input"]
        b, _, h, w = x.shape
        # Weight channels distinctly so channel reordering bugs fail immediately.
        weights = np.arange(1, 17, dtype=np.float32)[None, :, None, None] / 16.0
        weighted = (x * weights).mean(axis=1)
        bg = np.zeros((b, h, w), dtype=np.float32)
        field = np.clip(weighted, -3.0, 3.0).astype(np.float32)
        boundary = np.clip(-weighted * 0.5, -3.0, 3.0).astype(np.float32)
        return [np.stack([bg, field, boundary], axis=1)]


def _small_spec() -> Any:
    return replace(
        FTW_Q_UNET_EFB3,
        inference=InferenceConfig(patch_size_px=64, overlap_fraction=0.5),
        execution=OpenEOExecutionConfig(neighborhood_size_px=32, neighborhood_overlap_px=32),
    )


def test_udf_pep723_dependency_extraction() -> None:
    code = build_inference_udf(FTW_Q_UNET_EFB3)
    assert extract_udf_dependencies(code) == [
        f"onnxruntime=={FTW_Q_UNET_EFB3.inference.onnxruntime_version}"
    ]


def test_udf_apply_metadata_renames_bands() -> None:
    code = build_inference_udf(FTW_Q_UNET_EFB3)
    mod = load_module_from_string(code)
    meta = CollectionMetadata(
        {
            "cube:dimensions": {
                "x": {"type": "spatial", "axis": "x"},
                "y": {"type": "spatial", "axis": "y"},
                "t": {"type": "temporal"},
                "bands": {"type": "bands", "values": ["B04", "B03", "B02", "B08"]},
            },
            "summaries": {
                "eo:bands": [
                    {"name": "B04"},
                    {"name": "B03"},
                    {"name": "B02"},
                    {"name": "B08"},
                ]
            },
        }
    )
    assert [b.name for b in meta.bands] == ["B04", "B03", "B02", "B08"]
    updated = mod["apply_metadata"](meta, {})
    assert updated.band_names == ["field", "boundary"]
    assert updated.has_temporal_dimension()


def test_udf_reorders_quarters_and_bands_and_matches_predict_stack() -> None:
    spec = _small_spec()
    code = build_inference_udf(spec)
    ctx = build_udf_context(spec)
    sess = _DeterministicSession()

    # Create a 24x24 10m stack with distinct values per (quarter, band).
    rng = np.random.default_rng(99)
    stack_10m = rng.integers(100, 3000, size=(16, 24, 24), dtype=np.int16)
    expected_u8, _ = predict_stack(sess, stack_10m, spec, quantize_uint8=True)

    # Shuffle quarter order and band order in xarray input, replicated 4x to 2.5 m (96x96).
    rep = np.repeat(np.repeat(stack_10m.astype(np.float32), 4, axis=1), 4, axis=2)
    q_arr = rep.reshape(4, 4, 96, 96)  # (Q1..Q4, B04/B03/B02/B08, y, x)
    q_perm = [3, 0, 2, 1]
    b_perm = [2, 1, 0, 3]  # B02, B03, B04, B08
    shuffled = q_arr[q_perm][:, b_perm]

    times = pd.to_datetime(["2024-10-01", "2024-01-01", "2024-07-01", "2024-04-01"])
    da = xr.DataArray(
        shuffled,
        dims=("t", "bands", "y", "x"),
        coords={
            "t": times,
            "bands": ["B02", "B03", "B04", "B08"],
            "y": np.arange(96, dtype=np.float64),
            "x": np.arange(96, dtype=np.float64),
        },
    )

    mod = load_module_from_string(code)
    mod["_SESSION_CACHE"][(ctx["onnx_sha256"], ctx["intra_op_threads"])] = sess
    result_cube = mod["apply_datacube"](XarrayDataCube(da), ctx)
    out = result_cube.get_array()

    assert out.dims == ("bands", "y", "x")
    assert list(out.coords["bands"].values) == ["field", "boundary"]
    assert out.shape == (2, 96, 96)
    np.testing.assert_array_equal(out.values.astype(np.uint8), expected_u8)


def test_udf_missing_quarter_raises() -> None:
    spec = _small_spec()
    code = build_inference_udf(spec)
    da = xr.DataArray(
        np.ones((3, 4, 32, 32), dtype=np.float32),
        dims=("t", "bands", "y", "x"),
        coords={
            "t": pd.to_datetime(["2024-01-01", "2024-04-01", "2024-07-01"]),
            "bands": ["B04", "B03", "B02", "B08"],
            "y": np.arange(32),
            "x": np.arange(32),
        },
    )
    udf_data = UdfData(datacube_list=[XarrayDataCube(da)], user_context=build_udf_context(spec))
    with pytest.raises(ValueError, match="Missing quarterly mosaics"):
        run_udf_code(code, udf_data)


def test_udf_all_nan_tile_short_circuits_without_onnx() -> None:
    spec = _small_spec()
    code = build_inference_udf(spec)
    da = xr.DataArray(
        np.full((4, 4, 32, 32), np.nan, dtype=np.float32),
        dims=("t", "bands", "y", "x"),
        coords={
            "t": pd.to_datetime(["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01"]),
            "bands": ["B04", "B03", "B02", "B08"],
            "y": np.arange(32),
            "x": np.arange(32),
        },
    )
    udf_data = UdfData(datacube_list=[XarrayDataCube(da)], user_context=build_udf_context(spec))
    out_data = run_udf_code(code, udf_data)
    cubes = out_data.get_datacube_list()
    assert cubes is not None
    out = cubes[0].get_array()
    assert out.shape == (2, 32, 32)
    assert np.all(out.values == 0.0)

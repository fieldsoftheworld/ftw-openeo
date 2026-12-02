"""Tests for openEO UDP and batch process graph construction and safety guards."""

import json
from pathlib import Path

import pytest

from ftw_openeo.cdse import PublishOptions, publish_udp
from ftw_openeo.process_graph import (
    BatchGraphOptions,
    bbox_to_epsg4326,
    buffer_bbox_meters,
    build_batch_graph,
    build_job_options,
    build_udp_spec,
    write_udp_json,
)
from ftw_openeo.registry import CDSE_MOSAICS_STAC_URL, FTW_Q_UNET_EFB3


def test_udp_spec_structure_and_contracts() -> None:
    udp = build_udp_spec(FTW_Q_UNET_EFB3)
    assert udp["id"] == "ftw_2e"
    assert [p["name"] for p in udp["parameters"]] == ["spatial_extent", "year"]
    assert udp["default_job_options"]["python-memory"] == "disable"
    assert udp["default_job_options"]["executor-memoryOverhead"] == "6G"
    assert udp["default_job_options"]["task-cpus"] == 1

    pg = udp["process_graph"]
    assert pg["load_mosaics"]["process_id"] == "load_stac"
    assert pg["load_mosaics"]["arguments"]["url"] == CDSE_MOSAICS_STAC_URL
    assert pg["load_mosaics"]["arguments"]["bands"] == ["B04", "B03", "B02", "B08"]

    assert pg["upsample_grid"]["process_id"] == "resample_spatial"
    assert pg["upsample_grid"]["arguments"]["resolution"] == 2.5
    assert pg["upsample_grid"]["arguments"]["method"] == "near"

    assert pg["run_inference"]["process_id"] == "apply_neighborhood"
    size_map = {e["dimension"]: e["value"] for e in pg["run_inference"]["arguments"]["size"]}
    overlap_map = {e["dimension"]: e["value"] for e in pg["run_inference"]["arguments"]["overlap"]}
    assert size_map == {"x": 1536, "y": 1536, "t": None}
    assert overlap_map == {"x": 768, "y": 768}

    assert pg["drop_time"]["process_id"] == "reduce_dimension"
    assert pg["drop_time"]["arguments"]["dimension"] == "t"

    # Must use uint8raw (UByteCellType, no nodata) rather than uint8 (0=NoData).
    assert pg["cast_uint8"]["process_id"] == "convert_data_type"
    assert pg["cast_uint8"]["arguments"]["data_type"] == "uint8raw"
    assert pg["cast_uint8"]["result"] is True
    assert "save_result" not in pg


def test_udp_float32_mode_skips_uint8_cast() -> None:
    udp = build_udp_spec(FTW_Q_UNET_EFB3, quantize_uint8=False)
    pg = udp["process_graph"]
    assert "cast_uint8" not in pg
    assert pg["drop_time"]["result"] is True


def test_batch_graph_buffers_halo_and_crops_back() -> None:
    aoi = {"west": 650000.0, "south": 5320000.0, "east": 652000.0, "north": 5322000.0, "crs": 32632}
    batch = build_batch_graph(
        aoi, 2024, FTW_Q_UNET_EFB3, options=BatchGraphOptions(buffer_halo=True)
    )
    pg = batch["process_graph"]
    load_ext = pg["load_mosaics"]["arguments"]["spatial_extent"]
    # Overlap 768 * 2.5 m = 1920 m + window31 radius 15 * 10 m = 150 m -> 2070 m halo.
    assert load_ext["west"] == pytest.approx(650000.0 - 2070.0)
    assert load_ext["east"] == pytest.approx(652000.0 + 2070.0)
    assert pg["crop_aoi"]["process_id"] == "filter_bbox"
    assert pg["crop_aoi"]["arguments"]["extent"] == aoi
    assert pg["save_result"]["arguments"]["format"] == "GTiff"
    assert pg["save_result"]["arguments"]["options"]["compression"] == "zstd"


def test_buffer_bbox_epsg4326_and_reprojection() -> None:
    utm_bbox = {
        "west": 650000.0,
        "south": 5320000.0,
        "east": 652000.0,
        "north": 5322000.0,
        "crs": 32632,
    }
    wgs = bbox_to_epsg4326(utm_bbox)
    assert wgs["crs"] == 4326
    assert 10.0 < wgs["west"] < wgs["east"] < 12.0
    assert 47.0 < wgs["south"] < wgs["north"] < 49.0

    expanded = buffer_bbox_meters(wgs, 1920.0)
    assert expanded["west"] < wgs["west"]
    assert expanded["east"] > wgs["east"]
    assert expanded["south"] < wgs["south"]
    assert expanded["north"] > wgs["north"]


def test_build_job_options_stages_model_file() -> None:
    opts = build_job_options(FTW_Q_UNET_EFB3, stage_model_file=True)
    assert opts["udf-dependency-files"] == [FTW_Q_UNET_EFB3.checkpoint_url]


def test_write_udp_json_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "ftw_2e.json"
    write_udp_json(out, FTW_Q_UNET_EFB3)
    parsed = json.loads(out.read_text(encoding="utf-8"))
    assert parsed["id"] == "ftw_2e"
    assert "process_graph" in parsed


def test_publish_udp_refuses_public_without_explicit_confirmation() -> None:
    with pytest.raises(PermissionError, match="confirm_public=True"):
        publish_udp(FTW_Q_UNET_EFB3, options=PublishOptions(public=True, confirm_public=False))

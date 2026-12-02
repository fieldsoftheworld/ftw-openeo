"""Tests for the ftw-openeo CLI commands."""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from ftw_openeo.cli import main


def test_cli_models_and_build_udp(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["models"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["model_id"] == "ftw-q-unet-efb3"

    out = tmp_path / "ftw_2e.json"
    assert main(["build-udp", "-o", str(out)]) == 0
    assert out.is_file()
    udp = json.loads(out.read_text(encoding="utf-8"))
    assert udp["id"] == "ftw_2e"


def test_cli_compare_and_polygonize(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    scores = np.zeros((2, 96, 96), dtype=np.uint8)
    scores[0, 16:56, 16:56] = 235
    p1 = tmp_path / "pred.tif"
    p2 = tmp_path / "ref.tif"
    profile = {
        "driver": "GTiff",
        "height": 96,
        "width": 96,
        "count": 2,
        "dtype": "uint8",
        "crs": "EPSG:32632",
        "transform": from_origin(600000.0, 5400000.0, 2.5, 2.5),
    }
    for path in (p1, p2):
        with rasterio.open(path, "w", **profile) as ds:
            ds.write(scores)

    assert main(["compare", "--pred", str(p1), "--ref", str(p2)]) == 0
    metrics = json.loads(capsys.readouterr().out)
    assert metrics[0]["max_abs_diff_u8"] == 0

    out_gj = tmp_path / "out.geojson"
    assert main(["polygonize", "-i", str(p1), "-o", str(out_gj), "--no-fast"]) == 0
    poly_res = json.loads(capsys.readouterr().out)
    assert poly_res["parcel_count"] == 1


def test_cli_publish_udp_blocks_unconfirmed_public() -> None:
    with pytest.raises(PermissionError, match="confirm_public=True"):
        main(["publish-udp", "--public"])

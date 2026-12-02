"""Numerical parity verification against the production pipeline and published FTW COGs."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, from_bounds

from ftw_openeo.registry import DEFAULT_MODEL_ID, ModelSpec, get_model

SOURCE_COOP_MOSAICS_BASE = (
    "https://data.source.coop/tge-labs/sentinel-2-quarterly-cloudless-mosaics"
)
SOURCE_COOP_FTW_RASTER_BASE = "https://data.source.coop/ftw/global-data-2e/raster"


@dataclass(frozen=True)
class ParityMetrics:
    """Per-band numerical agreement metrics on uint8 probability rasters (0..255)."""

    band: str
    n_pixels: int
    max_abs_diff_u8: int
    mean_abs_diff_u8: float
    p99_abs_diff_u8: float
    rmse_prob: float
    exact_match_frac: float
    within_1_frac: float
    within_2_frac: float
    pred_mean_prob: float
    ref_mean_prob: float
    pearson_r: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize parity metrics to a JSON-compatible dictionary."""
        return asdict(self)


def published_ftw_cog_url(tile_key: str, year: int) -> str:
    """Return public Source Cooperative URL of a published FTW probability COG."""
    zone = tile_key[:2]
    gzd = tile_key[:3]
    return f"{SOURCE_COOP_FTW_RASTER_BASE}/{year}/zone={zone}/gzd={gzd}/{tile_key}/{tile_key}.tif"


def fetch_source_coop_stack(
    tile_key: str,
    year: int,
    window_10m: Window,
    spec: ModelSpec | None = None,
) -> tuple[np.ndarray, Affine, Any]:
    """Read a ``(16, H, W)`` int16 10 m mosaic window from the public Source Coop mirror."""
    model_spec = spec or get_model(DEFAULT_MODEL_ID)
    channels: list[np.ndarray] = []
    transform: Affine | None = None
    crs: Any = None

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for quarter in model_spec.source.quarters:
            for band in model_spec.source.bands:
                url = f"{SOURCE_COOP_MOSAICS_BASE}/{year}/{quarter}/{tile_key}/{band}.tif"
                with rasterio.open(url) as ds:
                    if transform is None:
                        transform = ds.window_transform(window_10m)
                        crs = ds.crs
                    channels.append(ds.read(1, window=window_10m))

    assert transform is not None
    assert crs is not None
    return np.stack(channels, axis=0), transform, crs


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """Normalize a uint8 (0..255) or float32 (0..1 or 0..255) probability array to uint8."""
    if arr.dtype == np.uint8:
        return arr
    arr_f = arr.astype(np.float32, copy=False)
    finite = arr_f[np.isfinite(arr_f)]
    if finite.size > 0 and float(finite.max()) <= 1.0 + 1e-4:
        arr_f = arr_f * np.float32(255.0)
    return np.rint(np.clip(arr_f, 0.0, 255.0)).astype(np.uint8)


def compare_arrays(
    pred: np.ndarray,
    ref: np.ndarray,
    *,
    band_names: tuple[str, ...] = ("field", "boundary"),
    crop_margin_px: int = 0,
) -> list[ParityMetrics]:
    """Compare predicted and reference ``(B, H, W)`` probability rasters."""
    if pred.shape != ref.shape:
        raise ValueError(f"Shape mismatch: pred={pred.shape} vs ref={ref.shape}")
    if pred.ndim != 3 or pred.shape[0] != len(band_names):
        raise ValueError(f"Expected ({len(band_names)}, H, W), got {pred.shape}")

    if crop_margin_px > 0:
        m = crop_margin_px
        pred = pred[:, m:-m, m:-m]
        ref = ref[:, m:-m, m:-m]
        if pred.size == 0:
            raise ValueError(f"crop_margin_px={m} removed all pixels")

    pred_u8 = _to_uint8(pred)
    ref_u8 = _to_uint8(ref)

    results: list[ParityMetrics] = []
    for idx, name in enumerate(band_names):
        p = pred_u8[idx].astype(np.int16)
        r = ref_u8[idx].astype(np.int16)
        diff = np.abs(p - r)
        p_prob = p.astype(np.float64) / 255.0
        r_prob = r.astype(np.float64) / 255.0
        rmse = float(np.sqrt(np.mean((p_prob - r_prob) ** 2)))

        p_std = float(np.std(p_prob))
        r_std = float(np.std(r_prob))
        if p_std > 0.0 and r_std > 0.0:
            pearson_r = float(np.corrcoef(p_prob.ravel(), r_prob.ravel())[0, 1])
        else:
            pearson_r = 1.0 if np.array_equal(p, r) else 0.0

        results.append(
            ParityMetrics(
                band=name,
                n_pixels=int(diff.size),
                max_abs_diff_u8=int(diff.max()),
                mean_abs_diff_u8=float(diff.mean()),
                p99_abs_diff_u8=float(np.percentile(diff, 99)),
                rmse_prob=rmse,
                exact_match_frac=float((diff == 0).mean()),
                within_1_frac=float((diff <= 1).mean()),
                within_2_frac=float((diff <= 2).mean()),
                pred_mean_prob=float(p_prob.mean()),
                ref_mean_prob=float(r_prob.mean()),
                pearson_r=pearson_r,
            )
        )
    return results


def compare_rasters(
    pred_path: Path | str,
    ref_path_or_url: Path | str,
    *,
    band_names: tuple[str, ...] = ("field", "boundary"),
    crop_margin_px: int = 0,
) -> list[ParityMetrics]:
    """Compare a predicted GeoTIFF against a reference GeoTIFF/COG over their overlap."""
    with (
        rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"),
        rasterio.open(pred_path) as pds,
        rasterio.open(ref_path_or_url) as rds,
    ):
        if pds.crs is None or rds.crs is None:
            raise ValueError("Both rasters must define a CRS")

        def _read_overlap(
            ref_ds: rasterio.DatasetReader | WarpedVRT,
        ) -> tuple[np.ndarray, np.ndarray]:
            left = max(pds.bounds.left, ref_ds.bounds.left)
            bottom = max(pds.bounds.bottom, ref_ds.bounds.bottom)
            right = min(pds.bounds.right, ref_ds.bounds.right)
            top = min(pds.bounds.top, ref_ds.bounds.top)
            if left >= right or bottom >= top:
                raise ValueError("Predicted and reference rasters do not overlap")

            pw = (
                from_bounds(left, bottom, right, top, pds.transform).round_offsets().round_lengths()
            )
            rw = (
                from_bounds(left, bottom, right, top, ref_ds.transform)
                .round_offsets()
                .round_lengths()
            )
            h = int(min(pw.height, rw.height))
            w = int(min(pw.width, rw.width))
            pw = Window.from_slices((pw.row_off, pw.row_off + h), (pw.col_off, pw.col_off + w))
            rw = Window.from_slices((rw.row_off, rw.row_off + h), (rw.col_off, rw.col_off + w))
            return pds.read([1, 2], window=pw), ref_ds.read([1, 2], window=rw)

        if pds.crs == rds.crs and np.allclose(pds.res, rds.res, atol=1e-4):
            pred_arr, ref_arr = _read_overlap(rds)
        else:
            with WarpedVRT(
                rds,
                crs=pds.crs,
                transform=pds.transform,
                width=pds.width,
                height=pds.height,
                resampling=Resampling.nearest,
            ) as vrt:
                pred_arr = pds.read([1, 2])
                ref_arr = vrt.read([1, 2])

    return compare_arrays(
        pred_arr,
        ref_arr,
        band_names=band_names,
        crop_margin_px=crop_margin_px,
    )

"""Optional BoundaryVote polygonization via ``ftw-fbp``, ``contourrs``, and ``coarsen``.

Matches ``ftw-global-data-catalog/pipeline/postprocessing/outlines.py``, ``polygons.py``,
and ``production_recipe.py`` (both ``prob10-holes100-v1`` and legacy ``ftw-2e``).
Runs post-raster on 2.5 m field/boundary probability COGs to avoid cross-tile parcel
splitting across Spark workers. Uses ``contourrs`` when available (Python >= 3.12) and
falls back to ``rasterio.features.shapes`` (identical 4-connected rings) on Python 3.11.
"""

import importlib.util
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import rasterio
import shapely
from rasterio.features import shapes as rasterio_shapes
from rasterio.transform import Affine
from scipy import ndimage as ndi
from shapely.geometry import shape

RecipeName = Literal["prob10-holes100-v1", "ftw-2e"]


@dataclass(frozen=True)
class PolygonizeOptions:
    """Configuration for ``BoundaryVote`` extraction and coverage simplification."""

    recipe: RecipeName = "prob10-holes100-v1"
    simplify_tolerance_m: float | None = 5.0
    output_crs: str | None = "EPSG:4326"
    core_px: int = 8192
    halo_px: int = 512
    fast: bool | None = None


@dataclass(frozen=True)
class PolygonizeResult:
    """Summary metadata produced by ``polygonize_raster``."""

    output_path: Path
    recipe: str
    backend: str
    vectorizer: str
    parcel_count: int
    simplified: bool
    simplify_tolerance_m: float | None
    crs: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize polygonization metadata to a JSON-compatible dictionary."""
        data = asdict(self)
        data["output_path"] = str(self.output_path)
        return data


def fill_holes_indexed(inst: np.ndarray, max_area: int) -> np.ndarray:
    """Bounded-work 4-connected single-owner hole filler matching ``production_recipe.py``."""
    if max_area == 0:
        return inst
    bg, n = ndi.label(inst == 0)
    if n == 0:
        return inst
    counts = np.bincount(bg.ravel())
    out = inst.copy()
    for ident, sl in enumerate(ndi.find_objects(bg), 1):
        if sl is None or (max_area > 0 and counts[ident] >= max_area):
            continue
        y, x = sl
        if y.start == 0 or x.start == 0 or y.stop == inst.shape[0] or x.stop == inst.shape[1]:
            continue
        box = (slice(y.start - 1, y.stop + 1), slice(x.start - 1, x.stop + 1))
        hole = bg[box] == ident
        adjacent = inst[box][ndi.binary_dilation(hole) & ~hole]
        owners = np.unique(adjacent[adjacent > 0])
        if len(owners) == 1:
            out[box][hole] = owners[0]
    return out


def _has_fast_backend() -> bool:
    return (
        importlib.util.find_spec("numba") is not None
        and importlib.util.find_spec("SimpleITK") is not None
    )


def _load_fbp_method(recipe: RecipeName, *, fast: bool | None = None) -> tuple[Any, str]:
    try:
        import fbp
        import fbp.core.postprocess as fbp_post
    except ImportError as exc:  # allow-except: polygonize extra is optional
        raise ImportError(
            "Polygonization requires optional dependencies: install with "
            "`uv sync --extra polygonize`"
        ) from exc

    use_fast = _has_fast_backend() if fast is None else fast
    if recipe == "prob10-holes100-v1":
        method = replace(
            fbp.FTW_2E,
            min_mean_field_probability=0.10,
            fill_holes_px=16,
            fast=use_fast,
        )
        fbp_post.fill_holes = fill_holes_indexed  # ty: ignore[invalid-assignment]
    elif recipe == "ftw-2e":
        method = replace(fbp.FTW_2E, fast=use_fast)
    else:
        raise ValueError(f"Unknown recipe {recipe!r}; expected 'prob10-holes100-v1' or 'ftw-2e'")

    backend_name = "fast" if use_fast else "reference"
    return method, backend_name


def class_and_probs_from_scores(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build argmax class map ``(H, W)`` uint8 and 3-class probabilities ``(3, H, W)`` float32.

    Accepts ``(2, H, W)`` uint8 (0..255, probability = value / 255) or float32 in [0, 1].
    """
    if scores.ndim != 3 or scores.shape[0] != 2:
        raise ValueError(f"Expected (2, H, W) field/boundary scores, got {scores.shape}")

    if scores.dtype == np.uint8:
        pf = scores[0].astype(np.float32) / np.float32(255.0)
        pb = scores[1].astype(np.float32) / np.float32(255.0)
    else:
        arr = scores.astype(np.float32, copy=False)
        if float(np.nanmax(arr)) > 1.0 + 1e-4:
            arr = arr / np.float32(255.0)
        pf = np.clip(arr[0], 0.0, 1.0)
        pb = np.clip(arr[1], 0.0, 1.0)

    bg = np.clip(np.float32(1.0) - pf - pb, np.float32(0.0), np.float32(1.0))
    prob = np.stack([bg, pf, pb], axis=0)
    seg = prob.argmax(axis=0).astype(np.uint8)
    return seg, prob


def extract_instance_labels(
    scores: np.ndarray,
    *,
    pixel_area_m2: float = 6.25,
    options: PolygonizeOptions | None = None,
) -> tuple[np.ndarray, str]:
    """Run ``ftw-fbp`` ``BoundaryVote`` instance segmentation on ``(2, H, W)`` scores."""
    import fbp

    cfg = options or PolygonizeOptions()
    method, backend_name = _load_fbp_method(cfg.recipe, fast=cfg.fast)
    seg, prob = class_and_probs_from_scores(scores)
    h, w = seg.shape
    if h <= cfg.core_px and w <= cfg.core_px:
        labels = method(seg, prob, pixel_area_m2=pixel_area_m2)
    else:
        labels = fbp.run_windowed(
            method,
            seg,
            prob,
            pixel_area_m2=pixel_area_m2,
            core=cfg.core_px,
            halo=cfg.halo_px,
        )
    return np.asarray(labels, dtype=np.int32), backend_name


def _polygonal(geoms: np.ndarray) -> np.ndarray:
    """Keep only polygonal parts of ``make_valid`` output (matching ``polygons.py``)."""
    out = np.empty(len(geoms), dtype=object)
    for i, g in enumerate(geoms):
        if g.geom_type in ("Polygon", "MultiPolygon"):
            out[i] = g
            continue
        parts = [p for p in getattr(g, "geoms", []) if p.geom_type in ("Polygon", "MultiPolygon")]
        out[i] = shapely.union_all(parts) if parts else shapely.Polygon()
    return out


def _shapes_4conn(
    labels: np.ndarray,
    mask: np.ndarray,
    transform: Affine,
) -> tuple[list[tuple[dict[str, Any], float]], str]:
    """Polygonize 4-connected labels via ``contourrs`` if installed, else ``rasterio``."""
    try:
        import contourrs

        return (
            list(contourrs.shapes(labels, mask=mask, connectivity=4, transform=transform)),
            "contourrs",
        )
    except ImportError:  # allow-except: contourrs requires Python >= 3.12; fall back to rasterio
        return (
            list(rasterio_shapes(labels, mask=mask, transform=transform, connectivity=4)),
            "rasterio",
        )


def _simplify_coverage_geoms(
    geoms: list[Any],
    tolerance_m: float,
    raster_pixel_size_m: float,
) -> list[Any]:
    """Apply coverage-preserving simplification via ``coarsen`` with ``make_valid`` repair."""
    try:
        import coarsen

        arr = np.asarray(geoms, dtype=object)
        inv = ~shapely.is_valid(arr)
        if inv.any():
            arr[inv] = _polygonal(shapely.make_valid(arr[inv]))
        arr = np.asarray(
            coarsen.coverage_simplify(
                arr,
                tolerance_m,
                threads=1,
                raster_pixel_size=raster_pixel_size_m,
            ),
            dtype=object,
        )
        inv = ~shapely.is_valid(arr)
        if inv.any():
            arr[inv] = _polygonal(shapely.make_valid(arr[inv]))
        return list(arr)
    except ImportError:  # allow-except: coarsen is optional; fall back to topology-preserving DP
        return [g.simplify(tolerance_m, preserve_topology=True) for g in geoms]


def _parcel_score_means(
    labels: np.ndarray,
    scores: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-parcel pixel counts and summed field/boundary probabilities."""
    max_id = int(labels.max()) + 1
    counts = np.bincount(labels[mask], minlength=max_id)
    if scores.dtype == np.uint8:
        scale = 255.0
    else:
        scale = 255.0 if float(np.nanmax(scores)) > 1.0 + 1e-4 else 1.0
    pf = scores[0][mask].astype(np.float64) / scale
    pb = scores[1][mask].astype(np.float64) / scale
    pf_sum = np.bincount(labels[mask], weights=pf, minlength=max_id)
    pb_sum = np.bincount(labels[mask], weights=pb, minlength=max_id)
    return counts, pf_sum, pb_sum


def vectorize_instances(
    labels: np.ndarray,
    scores: np.ndarray,
    transform: Affine,
    *,
    simplify_tolerance_m: float | None = 5.0,
    raster_pixel_size_m: float = 2.5,
) -> tuple[list[dict[str, Any]], str]:
    """Polygonize 4-connected instance labels and compute per-parcel probability attributes."""
    if labels.ndim != 2:
        raise ValueError(f"Expected 2D instance label array, got {labels.shape}")

    mask = labels > 0
    if not bool(mask.any()):
        vectorizer = "contourrs" if importlib.util.find_spec("contourrs") else "rasterio"
        return [], vectorizer

    shape_pairs, vectorizer = _shapes_4conn(labels, mask, transform)
    by_id: dict[int, list[Any]] = {}
    for geom_dict, val in shape_pairs:
        pid = int(val)
        if pid > 0:
            by_id.setdefault(pid, []).append(shape(geom_dict))
    if not by_id:
        return [], vectorizer

    parcel_ids = sorted(by_id)
    geoms = [
        by_id[pid][0] if len(by_id[pid]) == 1 else shapely.unary_union(by_id[pid])
        for pid in parcel_ids
    ]
    if simplify_tolerance_m is not None and simplify_tolerance_m > 0:
        geoms = _simplify_coverage_geoms(geoms, simplify_tolerance_m, raster_pixel_size_m)

    counts, pf_sum, pb_sum = _parcel_score_means(labels, scores, mask)
    records: list[dict[str, Any]] = []
    for pid, geom in zip(parcel_ids, geoms, strict=True):
        if geom is None or geom.is_empty:
            continue
        cnt = int(counts[pid])
        records.append(
            {
                "parcel_id": pid,
                "area_m2": float(geom.area),
                "pf_mean": float(pf_sum[pid] / cnt) if cnt > 0 else 0.0,
                "pb_mean": float(pb_sum[pid] / cnt) if cnt > 0 else 0.0,
                "geometry": geom,
            }
        )
    return records, vectorizer


def polygonize_raster(
    raster_path: Path,
    output_path: Path,
    *,
    options: PolygonizeOptions | None = None,
) -> PolygonizeResult:
    """Convert a 2.5 m field/boundary probability GeoTIFF into field polygons.

    Supports ``.parquet`` (GeoParquet), ``.geojson``/``.json``, and ``.fgb`` (FlatGeobuf).
    """
    try:
        import geopandas as gpd
    except ImportError as exc:  # allow-except: polygonize extra is optional
        raise ImportError(
            "Polygonization requires optional dependencies: install with "
            "`uv sync --extra polygonize`"
        ) from exc

    cfg = options or PolygonizeOptions()
    with rasterio.open(raster_path) as ds:
        if ds.count < 2:
            raise ValueError(f"{raster_path}: expected at least 2 bands (field, boundary)")
        if ds.crs is None:
            raise ValueError(f"{raster_path}: raster has no CRS")
        scores = ds.read([1, 2])
        transform = ds.transform
        src_crs = ds.crs
        px_w = abs(float(transform.a))
        pixel_area_m2 = px_w * abs(float(transform.e))

    labels, backend_name = extract_instance_labels(
        scores,
        pixel_area_m2=pixel_area_m2,
        options=cfg,
    )
    records, vectorizer = vectorize_instances(
        labels,
        scores,
        transform,
        simplify_tolerance_m=cfg.simplify_tolerance_m,
        raster_pixel_size_m=px_w,
    )

    if records:
        gdf = gpd.GeoDataFrame(records, crs=src_crs)
    else:
        gdf = gpd.GeoDataFrame(
            {
                "parcel_id": np.array([], dtype=np.int64),
                "area_m2": np.array([], dtype=np.float64),
                "pf_mean": np.array([], dtype=np.float64),
                "pb_mean": np.array([], dtype=np.float64),
            },
            geometry=gpd.GeoSeries([], crs=src_crs),
            crs=src_crs,
        )

    final_crs = str(src_crs)
    if cfg.output_crs is not None and cfg.output_crs and str(src_crs) != cfg.output_crs:
        gdf = gdf.to_crs(cfg.output_crs)
        final_crs = cfg.output_crs

    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".parquet":
        gdf.to_parquet(output_path, index=False)
    elif suffix in (".geojson", ".json"):
        gdf.to_file(output_path, driver="GeoJSON")
    elif suffix == ".fgb":
        gdf.to_file(output_path, driver="FlatGeobuf")
    else:
        raise ValueError(
            f"Unsupported output extension {suffix!r}; use .parquet, .geojson, or .fgb"
        )

    return PolygonizeResult(
        output_path=output_path,
        recipe=cfg.recipe,
        backend=backend_name,
        vectorizer=vectorizer,
        parcel_count=len(gdf),
        simplified=cfg.simplify_tolerance_m is not None and cfg.simplify_tolerance_m > 0,
        simplify_tolerance_m=cfg.simplify_tolerance_m,
        crs=final_crs,
    )

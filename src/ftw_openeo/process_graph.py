"""Parameterized openEO process graph and UDP builders for FTW models on CDSE."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pyproj import CRS, Transformer

from ftw_openeo.registry import DEFAULT_MODEL_ID, ModelSpec, get_model
from ftw_openeo.udf_templates import build_inference_udf, build_udf_context


@dataclass(frozen=True)
class BatchGraphOptions:
    """Output and halo options for concrete openEO batch process graphs."""

    quantize_uint8: bool | None = None
    buffer_halo: bool = True
    output_format: str = "GTiff"
    output_options: dict[str, Any] | None = None


@dataclass(frozen=True)
class _CoreGraphInputs:
    spatial_extent_arg: Any
    temporal_extent_nodes: dict[str, Any]
    temporal_extent_ref: Any
    quantize_uint8: bool
    crop_bbox: dict[str, Any] | None = None


def _spatial_extent_parameter_schema() -> list[dict[str, Any]]:
    return [
        {
            "title": "Bounding Box",
            "type": "object",
            "subtype": "bounding-box",
            "required": ["west", "south", "east", "north"],
            "properties": {
                "west": {"type": "number", "description": "West coordinate."},
                "south": {"type": "number", "description": "South coordinate."},
                "east": {"type": "number", "description": "East coordinate."},
                "north": {"type": "number", "description": "North coordinate."},
                "crs": {
                    "description": "EPSG code or WKT2 string (defaults to EPSG:4326).",
                    "default": 4326,
                    "anyOf": [
                        {"type": "integer", "subtype": "epsg-code", "minimum": 1000},
                        {"type": "string", "subtype": "wkt2-definition"},
                    ],
                },
            },
        },
        {
            "title": "GeoJSON",
            "type": "object",
            "subtype": "geojson",
            "description": "GeoJSON Polygon, MultiPolygon, Feature, or FeatureCollection.",
        },
    ]


def buffer_bbox_meters(bbox: dict[str, Any], buffer_m: float) -> dict[str, Any]:
    """Expand a bounding-box dict by ``buffer_m`` meters on all four sides.

    Used by batch test jobs to load real neighboring Sentinel-2 mosaic imagery inside
    the ``apply_neighborhood`` overlap halo before cropping back to the exact AOI.
    """
    if buffer_m <= 0:
        return dict(bbox)
    crs = CRS.from_user_input(bbox.get("crs", 4326))
    west = float(bbox["west"])
    south = float(bbox["south"])
    east = float(bbox["east"])
    north = float(bbox["north"])

    if crs.is_geographic:
        mid_lat = 0.5 * (south + north)
        deg_lat = buffer_m / 111_320.0
        cos_lat = max(math.cos(math.radians(mid_lat)), 0.1)
        deg_lon = buffer_m / (111_320.0 * cos_lat)
        return {
            "west": max(-180.0, west - deg_lon),
            "south": max(-90.0, south - deg_lat),
            "east": min(180.0, east + deg_lon),
            "north": min(90.0, north + deg_lat),
            "crs": bbox.get("crs", 4326),
        }

    # Projected CRS (e.g., UTM meters): convert meters if axis unit differs.
    unit_factor = crs.axis_info[0].unit_conversion_factor or 1.0
    delta = buffer_m / unit_factor
    return {
        "west": west - delta,
        "south": south - delta,
        "east": east + delta,
        "north": north + delta,
        "crs": bbox["crs"],
    }


def bbox_to_epsg4326(bbox: dict[str, Any]) -> dict[str, Any]:
    """Reproject a bounding-box dict into EPSG:4326 if needed."""
    crs = CRS.from_user_input(bbox.get("crs", 4326))
    if crs.to_epsg() == 4326:
        return {
            "west": float(bbox["west"]),
            "south": float(bbox["south"]),
            "east": float(bbox["east"]),
            "north": float(bbox["north"]),
            "crs": 4326,
        }
    transformer = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
    w, s, e, n = transformer.transform_bounds(
        float(bbox["west"]),
        float(bbox["south"]),
        float(bbox["east"]),
        float(bbox["north"]),
    )
    return {"west": w, "south": s, "east": e, "north": n, "crs": 4326}


def default_gtiff_options(spec: ModelSpec, *, year: int | None = None) -> dict[str, Any]:
    """Production-aligned GeoTIFF output options for CDSE ``save_result``."""
    file_metadata: dict[str, str] = {
        "model": spec.onnx_filename,
        "model_id": spec.model_id,
        "model_revision": spec.hf_revision,
        "model_sha256": spec.onnx_sha256,
        "input_bands": (f"{','.join(spec.source.quarters)} x {','.join(spec.source.bands)}"),
        "normalization": str(spec.inference.normalization_divisor),
        "nodata_fill": spec.inference.nodata_fill,
        "patch": str(spec.inference.patch_size_px),
        "overlap": str(spec.inference.overlap_fraction),
        "quantization": "uint8 = p*255" if spec.inference.quantize_uint8 else "float32 p in [0,1]",
        "provider": spec.provider,
    }
    if year is not None:
        file_metadata["year"] = str(year)

    return {
        "compression": "zstd",
        "ZLEVEL": 9,
        "predictor": 2,
        "add_bands_statistics": True,
        "overviews": "AUTO",
        "file_metadata": file_metadata,
    }


def _build_core_nodes(
    spec: ModelSpec,
    inputs: _CoreGraphInputs,
) -> tuple[dict[str, Any], str]:
    """Construct the openEO process graph nodes shared by UDPs and batch jobs."""
    udf_code = build_inference_udf(spec, quantize_uint8=inputs.quantize_uint8)
    udf_context = build_udf_context(spec, quantize_uint8=inputs.quantize_uint8)
    exe = spec.execution

    nodes: dict[str, Any] = dict(inputs.temporal_extent_nodes)
    nodes["load_mosaics"] = {
        "process_id": "load_stac",
        "arguments": {
            "url": spec.source.stac_collection_url,
            "spatial_extent": inputs.spatial_extent_arg,
            "temporal_extent": inputs.temporal_extent_ref,
            "bands": list(spec.source.bands),
        },
    }
    nodes["upsample_grid"] = {
        "process_id": "resample_spatial",
        "arguments": {
            "data": {"from_node": "load_mosaics"},
            "resolution": spec.output_resolution_m,
            "method": "near",
            "align": "upper-left",
        },
    }
    nodes["run_inference"] = {
        "process_id": "apply_neighborhood",
        "arguments": {
            "data": {"from_node": "upsample_grid"},
            "size": [
                {"dimension": "x", "value": exe.neighborhood_size_px, "unit": "px"},
                {"dimension": "y", "value": exe.neighborhood_size_px, "unit": "px"},
                {"dimension": "t", "value": None},
            ],
            "overlap": [
                {"dimension": "x", "value": exe.neighborhood_overlap_px, "unit": "px"},
                {"dimension": "y", "value": exe.neighborhood_overlap_px, "unit": "px"},
            ],
            "process": {
                "process_graph": {
                    "ftw_udf": {
                        "process_id": "run_udf",
                        "arguments": {
                            "data": {"from_parameter": "data"},
                            "runtime": exe.python_runtime,
                            "version": exe.python_version,
                            "udf": udf_code,
                            "context": udf_context,
                        },
                        "result": True,
                    }
                }
            },
        },
    }
    # apply_tiles_spatiotemporal emits a single dummy timestamp (2020-01-01) so
    # remove_overlap can run on SpaceTimeKey; reduce 't' to produce a 2D raster cube.
    nodes["drop_time"] = {
        "process_id": "reduce_dimension",
        "arguments": {
            "data": {"from_node": "run_inference"},
            "dimension": "t",
            "reducer": {
                "process_graph": {
                    "first_slice": {
                        "process_id": "first",
                        "arguments": {"data": {"from_parameter": "data"}},
                        "result": True,
                    }
                }
            },
        },
    }

    last_node = "drop_time"
    if inputs.crop_bbox is not None:
        nodes["crop_aoi"] = {
            "process_id": "filter_bbox",
            "arguments": {
                "data": {"from_node": last_node},
                "extent": inputs.crop_bbox,
            },
        }
        last_node = "crop_aoi"

    if inputs.quantize_uint8:
        # uint8raw -> GeoTrellis UByteCellType (no nodata value, preserving 0..255).
        # Standard "uint8" maps 0 to NoData and would mask zero-probability pixels.
        nodes["cast_uint8"] = {
            "process_id": "convert_data_type",
            "arguments": {
                "data": {"from_node": last_node},
                "data_type": "uint8raw",
            },
        }
        last_node = "cast_uint8"

    return nodes, last_node


def build_job_options(
    spec: ModelSpec | None = None,
    *,
    stage_model_file: bool = False,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build CDSE batch job options for ``spec``."""
    model_spec = spec or get_model(DEFAULT_MODEL_ID)
    opts = dict(model_spec.execution.default_job_options)
    if stage_model_file:
        files = list(opts.get("udf-dependency-files", []))
        if model_spec.checkpoint_url not in files:
            files.append(model_spec.checkpoint_url)
        opts["udf-dependency-files"] = files
    if overrides is not None:
        opts.update(overrides)
    return opts


def build_udp_spec(
    spec: ModelSpec | None = None,
    *,
    quantize_uint8: bool | None = None,
    stage_model_file: bool = False,
) -> dict[str, Any]:
    """Generate a complete openEO 1.2 User-Defined Process (UDP) JSON specification.

    The UDP accepts ``spatial_extent`` (bounding box or GeoJSON) and ``year`` (int),
    loads CDSE ``sentinel-2-global-mosaics`` via ``load_stac``, runs FTW ONNX inference,
    and returns a 2-band (``field``, ``boundary``) 2.5 m raster datacube.
    """
    model_spec = spec or get_model(DEFAULT_MODEL_ID)
    do_quantize = model_spec.inference.quantize_uint8 if quantize_uint8 is None else quantize_uint8

    temporal_nodes = {
        "year_start": {
            "process_id": "text_concat",
            "arguments": {
                "data": [{"from_parameter": "year"}, "-01-01"],
                "separator": "",
            },
        },
        "year_end": {
            "process_id": "date_shift",
            "arguments": {
                "date": {"from_node": "year_start"},
                "value": 1,
                "unit": "year",
            },
        },
        "temporal_extent": {
            "process_id": "array_create",
            "arguments": {
                "data": [
                    {"from_node": "year_start"},
                    {"from_node": "year_end"},
                ]
            },
        },
    }

    nodes, last_node = _build_core_nodes(
        model_spec,
        _CoreGraphInputs(
            spatial_extent_arg={"from_parameter": "spatial_extent"},
            temporal_extent_nodes=temporal_nodes,
            temporal_extent_ref={"from_node": "temporal_extent"},
            quantize_uint8=do_quantize,
        ),
    )
    nodes[last_node]["result"] = True

    dtype_desc = (
        "uint8 (probability = value / 255, no nodata)"
        if do_quantize
        else "float32 probability in [0.0, 1.0]"
    )
    return {
        "id": model_spec.udp_id,
        "summary": model_spec.summary,
        "description": model_spec.description,
        "categories": [
            "agriculture",
            "field-boundaries",
            "machine-learning",
            "sentinel-2",
        ],
        "parameters": [
            {
                "name": "spatial_extent",
                "description": (
                    "Area of interest as an openEO bounding-box object or GeoJSON geometry."
                ),
                "optional": False,
                "schema": _spatial_extent_parameter_schema(),
            },
            {
                "name": "year",
                "description": (
                    f"Calendar year of CDSE quarterly Sentinel-2 global mosaics "
                    f"({model_spec.source.min_year}-{model_spec.source.max_year})."
                ),
                "optional": True,
                "default": model_spec.source.default_year,
                "schema": {
                    "type": "integer",
                    "minimum": model_spec.source.min_year,
                    "maximum": model_spec.source.max_year,
                },
            },
        ],
        "returns": {
            "description": (
                f"2.5 m raster datacube with bands {list(model_spec.inference.output_band_names)}, "
                f"{dtype_desc}."
            ),
            "schema": {
                "type": "object",
                "subtype": "datacube",
                "dimensions": [
                    {"type": "spatial", "axis": ["x", "y"]},
                    {"type": "bands"},
                ],
            },
        },
        "default_job_options": build_job_options(model_spec, stage_model_file=stage_model_file),
        "process_graph": nodes,
    }


def build_batch_graph(
    spatial_extent: dict[str, Any],
    year: int,
    spec: ModelSpec | None = None,
    *,
    options: BatchGraphOptions | None = None,
) -> dict[str, Any]:
    """Build a concrete executable openEO process graph (with ``save_result``) for an AOI and year.

    When ``options.buffer_halo`` is True and ``spatial_extent`` is a bounding box, loads an extra
    halo around the AOI matching the neighborhood overlap plus ``window31`` radius so
    predictions near the AOI edges see real neighboring Sentinel-2 mosaic pixels before
    cropping back to ``spatial_extent``.
    """
    model_spec = spec or get_model(DEFAULT_MODEL_ID)
    if not (model_spec.source.min_year <= year <= model_spec.source.max_year):
        raise ValueError(
            f"Year {year} out of supported range "
            f"[{model_spec.source.min_year}, {model_spec.source.max_year}]"
        )

    cfg = options or BatchGraphOptions()
    do_quantize = (
        model_spec.inference.quantize_uint8 if cfg.quantize_uint8 is None else cfg.quantize_uint8
    )

    is_bbox = all(k in spatial_extent for k in ("west", "south", "east", "north"))
    if cfg.buffer_halo and is_bbox:
        halo_m = (
            model_spec.execution.neighborhood_overlap_px * model_spec.output_resolution_m
            + (model_spec.inference.nodata_fill_window // 2) * model_spec.source.native_resolution_m
        )
        load_extent = buffer_bbox_meters(spatial_extent, halo_m)
        crop_bbox = dict(spatial_extent)
    else:
        load_extent = dict(spatial_extent)
        crop_bbox = None

    nodes, last_node = _build_core_nodes(
        model_spec,
        _CoreGraphInputs(
            spatial_extent_arg=load_extent,
            temporal_extent_nodes={},
            temporal_extent_ref=[f"{year}-01-01", f"{year + 1}-01-01"],
            quantize_uint8=do_quantize,
            crop_bbox=crop_bbox,
        ),
    )

    opts = default_gtiff_options(model_spec, year=year) if cfg.output_format == "GTiff" else {}
    if cfg.output_options is not None:
        opts.update(cfg.output_options)

    nodes["save_result"] = {
        "process_id": "save_result",
        "arguments": {
            "data": {"from_node": last_node},
            "format": cfg.output_format,
            "options": opts,
        },
        "result": True,
    }
    return {"process_graph": nodes}


def write_udp_json(
    output_path: Path,
    spec: ModelSpec | None = None,
    *,
    quantize_uint8: bool | None = None,
    stage_model_file: bool = False,
) -> Path:
    """Serialize a deterministic UDP specification JSON to ``output_path``."""
    udp = build_udp_spec(
        spec,
        quantize_uint8=quantize_uint8,
        stage_model_file=stage_model_file,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(udp, indent=2) + "\n", encoding="utf-8")
    return output_path

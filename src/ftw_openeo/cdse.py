"""CDSE openEO validation, batch testing, and UDP publication helpers."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import openeo
import requests

from ftw_openeo.process_graph import (
    BatchGraphOptions,
    build_batch_graph,
    build_job_options,
    build_udp_spec,
    default_gtiff_options,
)
from ftw_openeo.registry import CDSE_OPENEO_URL, DEFAULT_MODEL_ID, ModelSpec, get_model

AuthMethod = Literal["auto", "oidc", "client_credentials"]


@dataclass(frozen=True)
class BatchRunOptions:
    """Execution options for CDSE openEO batch inference jobs."""

    backend_url: str = CDSE_OPENEO_URL
    auth_method: AuthMethod = "auto"
    buffer_halo: bool = True
    quantize_uint8: bool | None = None
    stage_model_file: bool = False
    job_options_override: dict[str, Any] | None = None
    title: str | None = None
    udp_id: str | None = None
    namespace: str | None = None


@dataclass(frozen=True)
class PublishOptions:
    """Options for storing or publishing a parameterized UDP on CDSE."""

    backend_url: str = CDSE_OPENEO_URL
    auth_method: AuthMethod = "auto"
    udp_id: str | None = None
    public: bool = False
    confirm_public: bool = False
    quantize_uint8: bool | None = None
    stage_model_file: bool = False


def validate_process_graph(
    process_graph_payload: dict[str, Any],
    *,
    backend_url: str = CDSE_OPENEO_URL,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """Validate a process graph payload against CDSE ``POST /openeo/1.2/validation``.

    The validation endpoint is public on CDSE and requires no authentication.
    Returns the list of validation error dicts (empty list means valid).
    """
    base = backend_url.rstrip("/")
    url = f"{base}/openeo/1.2/validation" if not base.endswith("/1.2") else f"{base}/validation"
    resp = requests.post(url, json=process_graph_payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return list(data.get("errors", []))


def _default_udp_year(udp_spec: dict[str, Any], sample_year: int | None) -> int:
    if sample_year is not None:
        return sample_year
    for param in udp_spec.get("parameters", []):
        if param.get("name") == "year" and "default" in param:
            return int(param["default"])
    return 2025


def _substitute_udp_params(obj: Any, bbox: dict[str, Any], year: int) -> Any:
    if isinstance(obj, dict):
        if set(obj.keys()) == {"from_parameter"}:
            pname = obj["from_parameter"]
            if pname == "spatial_extent":
                return bbox
            if pname == "year":
                return year
        return {k: _substitute_udp_params(v, bbox, year) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute_udp_params(v, bbox, year) for v in obj]
    return obj


def validate_udp_spec(
    udp_spec: dict[str, Any],
    *,
    sample_bbox: dict[str, Any] | None = None,
    sample_year: int | None = None,
    backend_url: str = CDSE_OPENEO_URL,
) -> list[dict[str, Any]]:
    """Validate a parameterized UDP by instantiating sample inputs against CDSE."""
    bbox = sample_bbox or {
        "west": 11.10,
        "south": 48.20,
        "east": 11.12,
        "north": 48.22,
        "crs": 4326,
    }
    year = _default_udp_year(udp_spec, sample_year)
    concrete_pg = _substitute_udp_params(udp_spec["process_graph"], bbox, year)
    return validate_process_graph({"process_graph": concrete_pg}, backend_url=backend_url)


def connect_cdse(
    backend_url: str = CDSE_OPENEO_URL,
    *,
    authenticate: bool = True,
    auth_method: AuthMethod = "auto",
) -> openeo.Connection:
    """Connect (and optionally authenticate via OIDC) to CDSE openEO."""
    conn = openeo.connect(backend_url)
    if not authenticate:
        return conn

    has_client_creds = bool(
        os.environ.get("OPENEO_AUTH_CLIENT_ID") and os.environ.get("OPENEO_AUTH_CLIENT_SECRET")
    )
    if auth_method == "client_credentials" or (auth_method == "auto" and has_client_creds):
        conn.authenticate_oidc_client_credentials()
    else:
        conn.authenticate_oidc()
    return conn


def run_batch_inference(
    spatial_extent: dict[str, Any],
    year: int,
    output_dir: Path,
    spec: ModelSpec | None = None,
    *,
    options: BatchRunOptions | None = None,
) -> Path:
    """Execute an end-to-end FTW inference batch job on CDSE and download the output COG.

    When ``options.udp_id`` is provided, executes the stored UDP via ``datacube_from_process``;
    otherwise executes the standalone concrete batch graph built by ``build_batch_graph``.
    """
    cfg = options or BatchRunOptions()
    model_spec = spec or get_model(DEFAULT_MODEL_ID)
    conn = connect_cdse(cfg.backend_url, authenticate=True, auth_method=cfg.auth_method)
    job_options = build_job_options(
        model_spec,
        stage_model_file=cfg.stage_model_file,
        overrides=cfg.job_options_override,
    )
    job_title = cfg.title or f"ftw-openeo {model_spec.model_id} {year}"

    if cfg.udp_id is not None:
        cube = conn.datacube_from_process(
            process_id=cfg.udp_id,
            namespace=cfg.namespace or "user",
            spatial_extent=spatial_extent,
            year=year,
        )
        cube = cube.save_result(
            format="GTiff",
            options=default_gtiff_options(model_spec, year=year),
        )
        job = cube.create_job(title=job_title, job_options=job_options)
    else:
        pg = build_batch_graph(
            spatial_extent=spatial_extent,
            year=year,
            spec=model_spec,
            options=BatchGraphOptions(
                quantize_uint8=cfg.quantize_uint8,
                buffer_halo=cfg.buffer_halo,
            ),
        )
        job = conn.create_job(
            process_graph=pg,
            title=job_title,
            job_options=job_options,
        )

    job.start_and_wait(print=print)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = job.get_results()
    results.download_files(target=output_dir)

    tifs = sorted(output_dir.glob("*.tif")) + sorted(output_dir.glob("*.tiff"))
    if not tifs:
        raise FileNotFoundError(f"Batch job {job.job_id} produced no GeoTIFF in {output_dir}")
    return tifs[0]


def publish_udp(
    spec: ModelSpec | None = None,
    *,
    options: PublishOptions | None = None,
) -> dict[str, Any]:
    """Store a parameterized FTW UDP on CDSE (private by default).

    Publishing with ``options.public=True`` requires explicit ``options.confirm_public=True`` to
    prevent accidental public service exposure before validation and authorization.
    """
    cfg = options or PublishOptions()
    if cfg.public and not cfg.confirm_public:
        raise PermissionError(
            "Refusing to publish a public UDP without explicit confirm_public=True authorization."
        )

    model_spec = spec or get_model(DEFAULT_MODEL_ID)
    target_id = cfg.udp_id or model_spec.udp_id
    payload = build_udp_spec(
        model_spec,
        quantize_uint8=cfg.quantize_uint8,
        stage_model_file=cfg.stage_model_file,
    )
    payload["id"] = target_id
    payload["public"] = cfg.public

    conn = connect_cdse(cfg.backend_url, authenticate=True, auth_method=cfg.auth_method)
    conn.assert_user_defined_process_support()
    # PUT /process_graphs/{id} directly so default_job_options is preserved on CDSE.
    conn.put(f"/process_graphs/{target_id}", json=payload, expected_status=200)
    stored: dict[str, Any] = conn.get(f"/process_graphs/{target_id}", expected_status=200).json()
    return stored


def whoami(
    *,
    backend_url: str = CDSE_OPENEO_URL,
    auth_method: AuthMethod = "auto",
) -> dict[str, Any]:
    """Return authenticated CDSE user_id and Algorithm Plaza UDP namespace (``u:<user_id>``)."""
    conn = connect_cdse(backend_url, authenticate=True, auth_method=auth_method)
    info: dict[str, Any] = conn.describe_account()
    user_id = str(info.get("user_id", ""))
    return {
        "user_id": user_id,
        "namespace": f"u:{user_id}" if user_id else None,
        "name": info.get("name"),
        "backend_url": backend_url,
    }


def inspect_udp_remote(
    udp_id: str,
    *,
    backend_url: str = CDSE_OPENEO_URL,
    auth_method: AuthMethod = "auto",
) -> dict[str, Any]:
    """Fetch metadata for an already stored UDP on CDSE."""
    conn = connect_cdse(backend_url, authenticate=True, auth_method=auth_method)
    return dict(conn.get(f"/process_graphs/{udp_id}", expected_status=200).json())


def format_validation_errors(errors: list[dict[str, Any]]) -> str:
    """Format openEO validation error payloads for CLI output."""
    if not errors:
        return "VALID (0 errors)"
    return json.dumps(errors, indent=2)

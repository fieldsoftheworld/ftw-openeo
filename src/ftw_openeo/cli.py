"""Command-line interface for building, validating, testing, and publishing FTW openEO UDPs."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import rasterio
from rasterio.windows import Window

from ftw_openeo.cdse import (
    BatchRunOptions,
    PublishOptions,
    format_validation_errors,
    publish_udp,
    run_batch_inference,
    validate_process_graph,
    validate_udp_spec,
    whoami,
)
from ftw_openeo.inference import (
    ensure_model_file,
    get_onnx_session,
    predict_stack,
    verify_onnx_contract,
)
from ftw_openeo.parity import (
    compare_arrays,
    compare_rasters,
    fetch_source_coop_stack,
    published_ftw_cog_url,
)
from ftw_openeo.polygonize import PolygonizeOptions, polygonize_raster
from ftw_openeo.process_graph import (
    BatchGraphOptions,
    build_batch_graph,
    build_udp_spec,
    write_udp_json,
)
from ftw_openeo.registry import CDSE_OPENEO_URL, DEFAULT_MODEL_ID, get_model, list_models


def _parse_bbox(raw: list[float], crs: int = 4326) -> dict[str, Any]:
    west, south, east, north = raw
    if west >= east or south >= north:
        raise ValueError(f"Invalid bbox (need west<east, south<north): {raw}")
    return {"west": west, "south": south, "east": east, "north": north, "crs": crs}


def _cmd_models(_args: argparse.Namespace) -> int:
    rows = [
        {
            "model_id": spec.model_id,
            "udp_id": spec.udp_id,
            "version": spec.version,
            "hf_repo": spec.hf_repo,
            "hf_revision": spec.hf_revision,
            "onnx_filename": spec.onnx_filename,
            "onnx_sha256": spec.onnx_sha256,
            "patch_size_px": spec.inference.patch_size_px,
            "overlap": spec.inference.overlap_fraction,
            "output_resolution_m": spec.output_resolution_m,
        }
        for spec in list_models()
    ]
    print(json.dumps(rows, indent=2))
    return 0


def _cmd_build_udp(args: argparse.Namespace) -> int:
    spec = get_model(args.model)
    out = Path(args.output)
    write_udp_json(
        out,
        spec,
        quantize_uint8=not args.float32,
        stage_model_file=args.stage_model_file,
    )
    print(f"Wrote UDP {spec.udp_id} ({spec.model_id}@{spec.hf_revision[:8]}) -> {out}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    spec = get_model(args.model)
    if args.udp_json:
        udp_spec = json.loads(Path(args.udp_json).read_text(encoding="utf-8"))
    else:
        udp_spec = build_udp_spec(spec, quantize_uint8=not args.float32)

    bbox = _parse_bbox(args.bbox, crs=args.crs) if args.bbox else None
    errors = validate_udp_spec(
        udp_spec,
        sample_bbox=bbox,
        sample_year=args.year,
        backend_url=args.backend_url,
    )
    print("UDP validation:", format_validation_errors(errors))
    if errors:
        return 1

    if args.check_batch:
        sample_bbox = bbox or {
            "west": 11.10,
            "south": 48.20,
            "east": 11.12,
            "north": 48.22,
            "crs": 4326,
        }
        batch_pg = build_batch_graph(
            spatial_extent=sample_bbox,
            year=args.year or spec.source.default_year,
            spec=spec,
            options=BatchGraphOptions(quantize_uint8=not args.float32),
        )
        batch_errors = validate_process_graph(batch_pg, backend_url=args.backend_url)
        print("Batch graph validation:", format_validation_errors(batch_errors))
        if batch_errors:
            return 1

    if args.verify_onnx:
        model_path = ensure_model_file(spec)
        session = get_onnx_session(model_path, intra_op_threads=2)
        verify_onnx_contract(session, spec)
        print(f"ONNX contract verified: {model_path} (sha256={spec.onnx_sha256})")
    return 0


def _cmd_test_cdse(args: argparse.Namespace) -> int:
    spec = get_model(args.model)
    bbox = _parse_bbox(args.bbox, crs=args.crs)
    overrides = json.loads(args.job_options) if args.job_options else None
    out_tif = run_batch_inference(
        spatial_extent=bbox,
        year=args.year,
        output_dir=Path(args.output_dir),
        spec=spec,
        options=BatchRunOptions(
            backend_url=args.backend_url,
            auth_method=args.auth,
            buffer_halo=not args.no_buffer_halo,
            quantize_uint8=not args.float32,
            stage_model_file=args.stage_model_file,
            job_options_override=overrides,
            udp_id=args.udp_id,
            namespace=args.namespace,
        ),
    )
    print(f"Downloaded CDSE inference raster: {out_tif}")

    if args.compare_tile:
        ref_url = published_ftw_cog_url(args.compare_tile, args.year)
        metrics = compare_rasters(out_tif, ref_url, crop_margin_px=args.crop_margin_px)
        print(json.dumps([m.to_dict() for m in metrics], indent=2))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    if args.local_parity_tile:
        spec = get_model(args.model)
        model_path = ensure_model_file(spec)
        sess = get_onnx_session(model_path, intra_op_threads=args.threads)
        verify_onnx_contract(sess, spec)

        stride_10 = spec.inference.native_stride_px
        win_10 = Window.from_slices(
            (args.row_off, args.row_off + stride_10 * 3),
            (args.col_off, args.col_off + stride_10 * 3),
        )
        stack_10, _, _ = fetch_source_coop_stack(args.local_parity_tile, args.year, win_10, spec)
        pred_full, n_patches = predict_stack(sess, stack_10, spec)
        s25 = spec.inference.stride_px
        pred_core = pred_full[:, s25 : 2 * s25, s25 : 2 * s25]

        ref_url = published_ftw_cog_url(args.local_parity_tile, args.year)
        up = spec.inference.upsample_factor
        r25 = args.row_off * up + s25
        c25 = args.col_off * up + s25
        win_25 = Window.from_slices((r25, r25 + s25), (c25, c25 + s25))
        with (
            rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"),
            rasterio.open(ref_url) as ds,
        ):
            ref_core = ds.read([1, 2], window=win_25)
        metrics = compare_arrays(pred_core, ref_core, crop_margin_px=args.crop_margin_px)
        payload = {
            "tile": args.local_parity_tile,
            "year": args.year,
            "n_patches": n_patches,
            "metrics": [m.to_dict() for m in metrics],
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not args.pred or (not args.ref and not args.published_tile):
        raise SystemExit(
            "Provide --pred and either --ref or --published-tile, or --local-parity-tile"
        )
    ref_target = args.ref or published_ftw_cog_url(args.published_tile, args.year)
    metrics = compare_rasters(args.pred, ref_target, crop_margin_px=args.crop_margin_px)
    print(json.dumps([m.to_dict() for m in metrics], indent=2))
    return 0


def _cmd_polygonize(args: argparse.Namespace) -> int:
    tol = None if args.no_simplify else args.simplify_m
    res = polygonize_raster(
        Path(args.input),
        Path(args.output),
        options=PolygonizeOptions(
            recipe=args.recipe,
            simplify_tolerance_m=tol,
            output_crs=None if args.keep_utm else args.crs,
            core_px=args.core_px,
            halo_px=args.halo_px,
            fast=args.fast,
        ),
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0


def _cmd_whoami(args: argparse.Namespace) -> int:
    info = whoami(backend_url=args.backend_url, auth_method=args.auth)
    print(json.dumps(info, indent=2))
    return 0


def _cmd_publish_udp(args: argparse.Namespace) -> int:
    spec = get_model(args.model)
    stored = publish_udp(
        spec,
        options=PublishOptions(
            backend_url=args.backend_url,
            auth_method=args.auth,
            udp_id=args.udp_id,
            public=args.public,
            confirm_public=args.confirm_public,
            quantize_uint8=not args.float32,
            stage_model_file=args.stage_model_file,
        ),
    )
    summary = {
        "id": stored.get("id"),
        "public": stored.get("public", False),
        "links": stored.get("links", []),
        "summary": stored.get("summary"),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _add_build_and_validate_subparsers(sub: Any) -> None:
    p_models = sub.add_parser("models", help="List registered immutable FTW models.")
    p_models.set_defaults(func=_cmd_models)

    p_build = sub.add_parser("build-udp", help="Generate a parameterized openEO UDP JSON spec.")
    p_build.add_argument("--model", default=DEFAULT_MODEL_ID)
    p_build.add_argument("--output", "-o", required=True)
    p_build.add_argument(
        "--float32", action="store_true", help="Emit float32 [0,1] instead of uint8"
    )
    p_build.add_argument("--stage-model-file", action="store_true")
    p_build.set_defaults(func=_cmd_build_udp)

    p_val = sub.add_parser("validate", help="Validate UDP/process graph against live CDSE.")
    p_val.add_argument("--model", default=DEFAULT_MODEL_ID)
    p_val.add_argument(
        "--udp-json", help="Validate an existing UDP JSON file instead of generating"
    )
    p_val.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"))
    p_val.add_argument("--crs", type=int, default=4326)
    p_val.add_argument("--year", type=int)
    p_val.add_argument("--backend-url", default=CDSE_OPENEO_URL)
    p_val.add_argument("--float32", action="store_true")
    p_val.add_argument("--check-batch", action="store_true")
    p_val.add_argument("--verify-onnx", action="store_true")
    p_val.set_defaults(func=_cmd_validate)


def _add_cdse_subparsers(sub: Any) -> None:
    p_test = sub.add_parser("test-cdse", help="Run a batch inference test job on CDSE.")
    p_test.add_argument("--model", default=DEFAULT_MODEL_ID)
    p_test.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("W", "S", "E", "N"))
    p_test.add_argument("--crs", type=int, default=4326)
    p_test.add_argument("--year", type=int, default=2025)
    p_test.add_argument("--output-dir", "-o", required=True)
    p_test.add_argument("--backend-url", default=CDSE_OPENEO_URL)
    p_test.add_argument("--auth", choices=("auto", "oidc", "client_credentials"), default="auto")
    p_test.add_argument("--no-buffer-halo", action="store_true")
    p_test.add_argument("--float32", action="store_true")
    p_test.add_argument("--stage-model-file", action="store_true")
    p_test.add_argument("--job-options", help="JSON dict of CDSE job_options overrides")
    p_test.add_argument(
        "--udp-id", help="Execute an existing stored UDP id instead of inline graph"
    )
    p_test.add_argument("--namespace", help="Namespace for --udp-id")
    p_test.add_argument("--compare-tile", help="Compare downloaded COG against published FTW tile")
    p_test.add_argument("--crop-margin-px", type=int, default=0)
    p_test.set_defaults(func=_cmd_test_cdse)

    p_who = sub.add_parser(
        "whoami",
        help="Authenticate with CDSE and print user_id + Algorithm Plaza namespace (u:<user_id>).",
    )
    p_who.add_argument("--backend-url", default=CDSE_OPENEO_URL)
    p_who.add_argument("--auth", choices=("auto", "oidc", "client_credentials"), default="auto")
    p_who.set_defaults(func=_cmd_whoami)

    p_pub = sub.add_parser(
        "publish-udp",
        help=(
            "Store a UDP on CDSE (private by default; "
            "requires --public --confirm-public to expose)."
        ),
    )
    p_pub.add_argument("--model", default=DEFAULT_MODEL_ID)
    p_pub.add_argument("--udp-id", help="Override default UDP id")
    p_pub.add_argument("--backend-url", default=CDSE_OPENEO_URL)
    p_pub.add_argument("--auth", choices=("auto", "oidc", "client_credentials"), default="auto")
    p_pub.add_argument("--public", action="store_true", help="Publish as a public UDP")
    p_pub.add_argument(
        "--confirm-public",
        action="store_true",
        help="Explicit authorization guard required alongside --public",
    )
    p_pub.add_argument("--float32", action="store_true")
    p_pub.add_argument("--stage-model-file", action="store_true")
    p_pub.set_defaults(func=_cmd_publish_udp)


def _add_eval_subparsers(sub: Any) -> None:
    p_cmp = sub.add_parser("compare", help="Compare predicted rasters vs production/published FTW.")
    p_cmp.add_argument("--model", default=DEFAULT_MODEL_ID)
    p_cmp.add_argument("--pred", help="Predicted 2.5 m GeoTIFF path")
    p_cmp.add_argument("--ref", help="Reference GeoTIFF/COG path or URL")
    p_cmp.add_argument("--published-tile", help="Published FTW tile key (e.g. 32UPU_0_0)")
    p_cmp.add_argument(
        "--local-parity-tile",
        help="Run local CPU inference on a Source Coop tile window and compare vs published COG",
    )
    p_cmp.add_argument("--year", type=int, default=2024)
    p_cmp.add_argument("--row-off", type=int, default=768, help="10 m row offset for local parity")
    p_cmp.add_argument("--col-off", type=int, default=5376, help="10 m col offset for local parity")
    p_cmp.add_argument("--crop-margin-px", type=int, default=0)
    p_cmp.add_argument("--threads", type=int, default=4)
    p_cmp.set_defaults(func=_cmd_compare)

    p_poly = sub.add_parser(
        "polygonize", help="Polygonize a 2.5 m probability raster with ftw-fbp."
    )
    p_poly.add_argument("--input", "-i", required=True)
    p_poly.add_argument("--output", "-o", required=True)
    p_poly.add_argument(
        "--recipe",
        choices=("prob10-holes100-v1", "ftw-2e"),
        default="prob10-holes100-v1",
    )
    p_poly.add_argument("--simplify-m", type=float, default=5.0)
    p_poly.add_argument("--no-simplify", action="store_true")
    p_poly.add_argument("--crs", default="EPSG:4326")
    p_poly.add_argument("--keep-utm", action="store_true")
    p_poly.add_argument("--core-px", type=int, default=8192)
    p_poly.add_argument("--halo-px", type=int, default=512)
    p_poly.add_argument("--fast", action=argparse.BooleanOptionalAction, default=None)
    p_poly.set_defaults(func=_cmd_polygonize)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``ftw-openeo`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="ftw-openeo",
        description="Deploy and verify Taylor Geospatial FTW models on CDSE openEO.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_build_and_validate_subparsers(sub)
    _add_cdse_subparsers(sub)
    _add_eval_subparsers(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the ``ftw-openeo`` CLI and return an exit status code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

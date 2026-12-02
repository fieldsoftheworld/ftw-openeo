"""Self-contained Python 3.11 PEP 723 UDF source builders for CDSE openEO."""

from typing import Any

from ftw_openeo.registry import DEFAULT_MODEL_ID, ModelSpec, get_model

_INFERENCE_UDF_BODY = '''# /// script
# dependencies = [
#     "onnxruntime==__ONNXRUNTIME_VERSION__",
# ]
# ///
"""FTW quarterly Sentinel-2 ONNX inference UDF for CDSE openEO (Python 3.11)."""

import hashlib
import os
from pathlib import Path
import sys
import urllib.request
import zipfile

import numpy as np
from openeo.metadata import CollectionMetadata
from openeo.udf import XarrayDataCube
import pandas as pd
from scipy import ndimage as ndi
import xarray as xr

_SESSION_CACHE = {}

# Pinned cp311 manylinux_2_28 wheels used ONLY if onnxruntime was not pre-installed
# via PEP 723 udf-py-deps.zip (e.g. when a UDP is called via namespace="u:<user_id>").
_ORT_FALLBACK_WHEELS = (
    (
        "onnxruntime",
        "https://files.pythonhosted.org/packages/4f/2e/4c96278a99140d0307ccda6fd51e6e9d1ca7c9f6fdd1fa96ff375acfc713/onnxruntime-1.30.0-cp311-cp311-manylinux_2_28_x86_64.whl",
        "fd54b314ea385bcecac69ab431f020ba503e3878dad4ebb645fec5a24b041242",
    ),
    (
        "flatbuffers",
        "https://files.pythonhosted.org/packages/e8/2d/d2a548598be01649e2d46231d151a6c56d10b964d94043a335ae56ea2d92/flatbuffers-25.12.19-py2.py3-none-any.whl",
        "7634f50c427838bb021c2d66a3d1168e9d199b0607e6329399f04846d42e20b4",
    ),
    (
        "packaging",
        "https://files.pythonhosted.org/packages/ba/7b/5504f91c9c2733f693d7759e50ede5d27119d4da7e5836c46d3b5ff81d56/packaging-26.4-py3-none-any.whl",
        "81383611a09c1bc0b08b76e0fd5829d7c6824c65b27a6aee339da133f4233ea2",
    ),
    (
        "google",
        "https://files.pythonhosted.org/packages/e4/04/d52c7016b04b6c5108f26691f9d33ec82a9b65d041f1a9c771137693d618/protobuf-7.36.2-py3-none-any.whl",
        "bdb3a345d48db958e6ce1f18e508beb0cc981d64f24088427549c866cd039f1e",
    ),
)

_DEFAULT_CONTEXT = {
    "checkpoint_url": __CHECKPOINT_URL__,
    "onnx_filename": __ONNX_FILENAME__,
    "onnx_sha256": __ONNX_SHA256__,
    "onnx_size_bytes": __ONNX_SIZE_BYTES__,
    "input_name": __INPUT_NAME__,
    "output_name": __OUTPUT_NAME__,
    "in_channels": __IN_CHANNELS__,
    "num_classes": __NUM_CLASSES__,
    "output_class_indices": __OUTPUT_CLASS_INDICES__,
    "output_band_names": __OUTPUT_BAND_NAMES__,
    "source_bands": __SOURCE_BANDS__,
    "upsample_factor": __UPSAMPLE_FACTOR__,
    "patch_size_px": __PATCH_SIZE_PX__,
    "overlap_fraction": __OVERLAP_FRACTION__,
    "normalization_divisor": __NORMALIZATION_DIVISOR__,
    "nodata_value": __NODATA_VALUE__,
    "nodata_fill": __NODATA_FILL__,
    "nodata_fill_window": __NODATA_FILL_WINDOW__,
    "nodata_fill_min_valid": __NODATA_FILL_MIN_VALID__,
    "source_dtype": __SOURCE_DTYPE__,
    "hann_min_weight": __HANN_MIN_WEIGHT__,
    "quantize_uint8": __QUANTIZE_UINT8__,
    "intra_op_threads": __INTRA_OP_THREADS__,
}


def _cfg(context: dict) -> dict:
    merged = dict(_DEFAULT_CONTEXT)
    if context:
        merged.update(context)
    return merged


def apply_metadata(metadata: CollectionMetadata, context: dict) -> CollectionMetadata:
    """Rename band labels to model probability outputs while keeping spatial/time dims."""
    cfg = _cfg(context)
    return metadata.rename_labels(
        dimension=metadata.band_dimension.name,
        target=list(cfg["output_band_names"]),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_staged_model(filename: str, expected_sha: str, expected_size: int):
    candidates = [Path(filename)]
    try:
        from pyspark import SparkFiles

        candidates.append(Path(SparkFiles.get(filename)))
    except Exception:  # allow-except: SparkFiles unavailable outside PySpark executors
        pass
    for path in candidates:
        if path.is_file() and path.stat().st_size == expected_size:
            if _sha256_file(path) == expected_sha:
                return path
    return None


def _ensure_model(cfg: dict) -> Path:
    expected_sha = cfg["onnx_sha256"]
    expected_size = int(cfg["onnx_size_bytes"])
    staged = _resolve_staged_model(cfg["onnx_filename"], expected_sha, expected_size)
    if staged is not None:
        return staged

    cache_root = Path(os.environ.get("FTW_OPENEO_MODEL_CACHE", "/tmp/ftw_openeo_models"))
    cache_root.mkdir(parents=True, exist_ok=True)
    dst = cache_root / f"{expected_sha}.onnx"
    if dst.is_file() and dst.stat().st_size == expected_size:
        if _sha256_file(dst) == expected_sha:
            return dst
        dst.unlink(missing_ok=True)

    tmp = cache_root / f".{expected_sha}.{os.getpid()}.tmp"
    try:
        req = urllib.request.Request(
            cfg["checkpoint_url"],
            headers={"User-Agent": "ftw-openeo-udf/0.1.0"},
        )
        digest = hashlib.sha256()
        size = 0
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        got_sha = digest.hexdigest()
        if got_sha != expected_sha:
            raise ValueError(f"ONNX SHA-256 mismatch: expected {expected_sha}, got {got_sha}")
        if size != expected_size:
            raise ValueError(f"ONNX size mismatch: expected {expected_size}, got {size}")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def _ensure_onnxruntime():
    try:
        import onnxruntime as ort

        return ort
    except ModuleNotFoundError:  # allow-except: fall back to SHA-256-pinned PyPI wheels
        pass

    cache_base = Path(os.environ.get("FTW_OPENEO_DEPS_CACHE", "/tmp/ftw_openeo_pydeps"))
    deps_root = cache_base / "ort_1_30_0_cp311"
    ready_flag = deps_root / ".ready"
    if not ready_flag.is_file():
        deps_root.parent.mkdir(parents=True, exist_ok=True)
        stage = deps_root.parent / f".stage_ort_{os.getpid()}"
        stage.mkdir(parents=True, exist_ok=True)
        try:
            for _mod, url, expected_sha in _ORT_FALLBACK_WHEELS:
                whl = stage / f"{expected_sha}.whl"
                req = urllib.request.Request(url, headers={"User-Agent": "ftw-openeo-udf/0.1.0"})
                digest = hashlib.sha256()
                with urllib.request.urlopen(req, timeout=180) as resp, whl.open("wb") as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        digest.update(chunk)
                got_sha = digest.hexdigest()
                if got_sha != expected_sha:
                    raise ValueError(
                        f"Wheel SHA-256 mismatch for {url}: {got_sha} != {expected_sha}"
                    )
                with zipfile.ZipFile(whl) as zf:
                    zf.extractall(stage)
                whl.unlink(missing_ok=True)
            (stage / ".ready").write_text("ok", encoding="utf-8")
            try:
                os.replace(stage, deps_root)
            except OSError:  # allow-except: another executor process won the atomic replace race
                pass
        finally:
            if stage.exists() and stage != deps_root:
                import shutil

                shutil.rmtree(stage, ignore_errors=True)

    deps_str = str(deps_root)
    if deps_str not in sys.path:
        sys.path.insert(0, deps_str)
    import onnxruntime as ort

    return ort


def _get_session(cfg: dict):
    ort = _ensure_onnxruntime()

    threads = int(cfg["intra_op_threads"])
    key = (cfg["onnx_sha256"], threads)
    sess = _SESSION_CACHE.get(key)
    if sess is not None:
        return sess

    model_path = _ensure_model(cfg)
    opts = ort.SessionOptions()
    if threads > 0:
        opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    _SESSION_CACHE[key] = sess
    return sess


def _lower_median(values: np.ndarray) -> np.float32:
    if values.size == 0:
        return np.float32(0.0)
    k = (values.size - 1) // 2
    return np.float32(np.partition(values, k)[k])


def _fill_nodata_window31(
    x: np.ndarray,
    *,
    window: int,
    min_valid: float,
    nodata: int,
    quantize_int16: bool,
) -> np.ndarray:
    bad = (x == nodata) | (~np.isfinite(x))
    has = [bool(bad[c].any()) for c in range(16)]
    if not any(has):
        return x
    y = x.copy()
    for band in range(4):
        chans = [q * 4 + band for q in range(4)]
        if not any(has[c] for c in chans):
            continue
        valid = ~bad[chans]
        xb = np.where(valid, x[chans].astype(np.float32), np.float32(0.0))
        total = xb.sum(axis=0, dtype=np.float32)
        count = valid.sum(axis=0, dtype=np.int32)
        for q, c in enumerate(chans):
            if not has[c]:
                continue
            v = valid[q].astype(np.float32)
            den = ndi.uniform_filter(v, size=window, mode="constant", cval=0.0)
            num = ndi.uniform_filter(xb[q], size=window, mode="constant", cval=0.0)
            others = count - valid[q].astype(np.int32)
            other_mean = (total - xb[q]) / np.maximum(others, 1)
            use_window = bad[c] & (den >= min_valid)
            use_median = bad[c] & (~use_window) & (others == 0)
            fill = np.where(use_window, num / np.maximum(den, np.float32(1e-6)), other_mean)
            if bool(use_median.any()):
                med = _lower_median(xb[q][valid[q]])
                fill = np.where(use_median, med, fill)
            if quantize_int16:
                fill = np.clip(np.rint(fill), -32767.0, 32767.0).astype(np.float32)
            y[c] = np.where(bad[c], fill, x[c])
    return y


def _bilinear_upsample(arr: np.ndarray, scale: int) -> np.ndarray:
    if scale == 1:
        return arr.astype(np.float32, copy=False)
    c, h, w = arr.shape
    out_h, out_w = h * scale, w * scale
    half = np.float32(0.5)
    fscale = np.float32(scale)
    sy = (np.arange(out_h, dtype=np.float32) + half) / fscale - half
    sx = (np.arange(out_w, dtype=np.float32) + half) / fscale - half
    y0 = np.clip(np.floor(sy).astype(np.intp), 0, h - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wy1 = np.clip(sy - y0.astype(np.float32), np.float32(0.0), np.float32(1.0))
    wy0 = np.float32(1.0) - wy1
    x0 = np.clip(np.floor(sx).astype(np.intp), 0, w - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wx1 = np.clip(sx - x0.astype(np.float32), np.float32(0.0), np.float32(1.0))
    wx0 = np.float32(1.0) - wx1
    arr_f = arr.astype(np.float32, copy=False)
    out = np.empty((c, out_h, out_w), dtype=np.float32)
    for ci in range(c):
        ch = arr_f[ci]
        tmp = ch[:, x0] * wx0[None, :] + ch[:, x1] * wx1[None, :]
        out[ci] = tmp[y0, :] * wy0[:, None] + tmp[y1, :] * wy1[:, None]
    return out


def _patch_starts(extent: int, patch: int, stride: int) -> list:
    starts = list(range(0, max(extent - patch, 0) + 1, stride))
    return sorted(set(starts + [max(extent - patch, 0)]))


def _assemble_16ch_10m(arr: xr.DataArray, cfg: dict) -> np.ndarray:
    if "t" not in arr.dims:
        raise ValueError(f"Expected temporal dimension 't' for quarterly stack, got {arr.dims}")
    arr = arr.transpose("t", "bands", "y", "x")

    req_bands = list(cfg["source_bands"])
    if "bands" in arr.coords:
        avail = [str(b) for b in arr.coords["bands"].values]
        missing = [b for b in req_bands if b not in avail]
        if missing:
            raise ValueError(f"Missing required bands {missing}; available={avail}")
        band_idx = [avail.index(b) for b in req_bands]
    else:
        if arr.sizes["bands"] != len(req_bands):
            raise ValueError(f"Expected {len(req_bands)} bands, got {arr.sizes['bands']}")
        band_idx = list(range(len(req_bands)))

    up = int(cfg["upsample_factor"])
    # Slice ::up before casting to float32 so we allocate only the 10 m array (~21 MB vs 340 MB).
    raw_10 = np.asarray(arr.values[:, :, ::up, ::up], dtype=np.float32)[:, band_idx, :, :]

    t_coords = arr.coords["t"].values
    q_buckets = {0: [], 1: [], 2: [], 3: []}
    for i, ts in enumerate(t_coords):
        month = int(pd.Timestamp(ts).month)
        q_idx = (month - 1) // 3
        q_buckets[q_idx].append(raw_10[i])

    missing_q = [f"Q{q + 1}" for q in range(4) if not q_buckets[q]]
    if missing_q:
        raise ValueError(
            f"Missing quarterly mosaics {missing_q}; timestamps={[str(t) for t in t_coords]}"
        )

    quarters = []
    for q in range(4):
        items = q_buckets[q]
        if len(items) == 1:
            quarters.append(items[0])
        else:
            stacked = np.stack(items, axis=0)
            valid_any = np.isfinite(stacked).any(axis=0)
            with np.errstate(invalid="ignore"):
                merged = np.nanmean(stacked, axis=0)
            quarters.append(np.where(valid_any, merged, np.nan).astype(np.float32))

    # Channel order: Q1..Q4 x (B04, B03, B02, B08), channel = 4 * q + b.
    return np.concatenate(quarters, axis=0).astype(np.float32, copy=False)


def apply_datacube(cube: XarrayDataCube, context: dict) -> XarrayDataCube:
    """Run FTW-Q Hann-blended ONNX inference over a 2.5 m neighborhood tile."""
    cfg = _cfg(context)
    arr = cube.get_array()
    h25 = int(arr.sizes["y"])
    w25 = int(arr.sizes["x"])
    out_bands = list(cfg["output_band_names"])
    n_out = len(out_bands)

    stack_10 = _assemble_16ch_10m(arr, cfg)
    _, h10, w10 = stack_10.shape

    any_finite = np.isfinite(stack_10).any(axis=0)
    if not bool(any_finite.any()):
        zeros = np.zeros((n_out, h25, w25), dtype=np.float32)
        return XarrayDataCube(
            xr.DataArray(
                zeros,
                dims=("bands", "y", "x"),
                coords={"bands": out_bands, "y": arr.coords["y"], "x": arr.coords["x"]},
            )
        )

    # Strip GeoTrellis bufferTiles outer all-NaN strips before window31 nodata fill.
    valid_rows = np.flatnonzero(any_finite.any(axis=1))
    valid_cols = np.flatnonzero(any_finite.any(axis=0))
    r0, r1 = int(valid_rows[0]), int(valid_rows[-1]) + 1
    c0, c1 = int(valid_cols[0]), int(valid_cols[-1]) + 1
    core = stack_10[:, r0:r1, c0:c1]

    if cfg["nodata_fill"] == "window31":
        core = _fill_nodata_window31(
            core,
            window=int(cfg["nodata_fill_window"]),
            min_valid=float(cfg["nodata_fill_min_valid"]),
            nodata=int(cfg["nodata_value"]),
            quantize_int16=(cfg["source_dtype"] == "int16"),
        )
    if r0 > 0 or r1 < h10 or c0 > 0 or c1 < w10:
        core = np.pad(core, ((0, 0), (r0, h10 - r1), (c0, w10 - c1)), mode="edge")

    tile = core.astype(np.float32, copy=True)
    tile /= np.float32(cfg["normalization_divisor"])

    up = int(cfg["upsample_factor"])
    patch = int(cfg["patch_size_px"])
    native_px = patch // up
    native_stride = max(1, round(native_px * (1.0 - float(cfg["overlap_fraction"]))))

    pad_h = max(0, native_px - tile.shape[1])
    pad_w = max(0, native_px - tile.shape[2])
    if pad_h or pad_w:
        tile = np.pad(tile, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")

    th, tw = tile.shape[1], tile.shape[2]
    acc = np.zeros((n_out, th * up, tw * up), dtype=np.float32)
    wsum = np.zeros((th * up, tw * up), dtype=np.float32)
    w1d = np.hanning(patch).astype(np.float32)
    win = np.maximum(np.outer(w1d, w1d), np.float32(cfg["hann_min_weight"]))

    sess = _get_session(cfg)
    input_name = cfg["input_name"]
    output_name = cfg["output_name"]
    class_idx = list(cfg["output_class_indices"])

    starts = [
        (r, c)
        for r in _patch_starts(th, native_px, native_stride)
        for c in _patch_starts(tw, native_px, native_stride)
    ]
    for r, c in starts:
        crop = tile[:, r : r + native_px, c : c + native_px]
        x_up = _bilinear_upsample(crop, up)[None, :, :, :]
        logits = sess.run([output_name], {input_name: x_up})[0]
        del x_up
        logits -= logits.max(axis=1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=1, keepdims=True)
        probs = logits[0, class_idx, :, :]
        oy, ox = r * up, c * up
        acc[:, oy : oy + patch, ox : ox + patch] += probs * win[None, :, :]
        wsum[oy : oy + patch, ox : ox + patch] += win
        del logits, probs

    out = np.clip(acc / wsum[None, :, :], np.float32(0.0), np.float32(1.0))[:, :h25, :w25]
    if bool(cfg["quantize_uint8"]):
        out = np.rint(out * np.float32(255.0)).astype(np.float32)

    return XarrayDataCube(
        xr.DataArray(
            np.ascontiguousarray(out, dtype=np.float32),
            dims=("bands", "y", "x"),
            coords={"bands": out_bands, "y": arr.coords["y"], "x": arr.coords["x"]},
        )
    )
'''


def build_udf_context(
    spec: ModelSpec | None = None,
    *,
    quantize_uint8: bool | None = None,
    intra_op_threads: int | None = None,
) -> dict[str, Any]:
    """Build explicit UDF context dict for ``run_udf`` from a pinned ``ModelSpec``."""
    model_spec = spec or get_model(DEFAULT_MODEL_ID)
    inf = model_spec.inference
    src = model_spec.source
    exe = model_spec.execution
    return {
        "checkpoint_url": model_spec.checkpoint_url,
        "onnx_filename": model_spec.onnx_filename,
        "onnx_sha256": model_spec.onnx_sha256,
        "onnx_size_bytes": model_spec.onnx_size_bytes,
        "input_name": inf.input_name,
        "output_name": inf.output_name,
        "in_channels": inf.in_channels,
        "num_classes": inf.num_classes,
        "output_class_indices": list(inf.output_class_indices),
        "output_band_names": list(inf.output_band_names),
        "source_bands": list(src.bands),
        "upsample_factor": inf.upsample_factor,
        "patch_size_px": inf.patch_size_px,
        "overlap_fraction": inf.overlap_fraction,
        "normalization_divisor": inf.normalization_divisor,
        "nodata_value": src.nodata_value,
        "nodata_fill": inf.nodata_fill,
        "nodata_fill_window": inf.nodata_fill_window,
        "nodata_fill_min_valid": inf.nodata_fill_min_valid,
        "source_dtype": src.source_dtype,
        "hann_min_weight": inf.hann_min_weight,
        "quantize_uint8": inf.quantize_uint8 if quantize_uint8 is None else quantize_uint8,
        "intra_op_threads": (
            exe.intra_op_threads if intra_op_threads is None else intra_op_threads
        ),
    }


def build_inference_udf(
    spec: ModelSpec | None = None,
    *,
    quantize_uint8: bool | None = None,
    intra_op_threads: int | None = None,
) -> str:
    """Render a self-contained PEP 723 Python 3.11 openEO UDF for ``spec``."""
    model_spec = spec or get_model(DEFAULT_MODEL_ID)
    ctx = build_udf_context(
        model_spec,
        quantize_uint8=quantize_uint8,
        intra_op_threads=intra_op_threads,
    )
    replacements = {
        "__ONNXRUNTIME_VERSION__": model_spec.inference.onnxruntime_version,
        "__CHECKPOINT_URL__": repr(ctx["checkpoint_url"]),
        "__ONNX_FILENAME__": repr(ctx["onnx_filename"]),
        "__ONNX_SHA256__": repr(ctx["onnx_sha256"]),
        "__ONNX_SIZE_BYTES__": repr(ctx["onnx_size_bytes"]),
        "__INPUT_NAME__": repr(ctx["input_name"]),
        "__OUTPUT_NAME__": repr(ctx["output_name"]),
        "__IN_CHANNELS__": repr(ctx["in_channels"]),
        "__NUM_CLASSES__": repr(ctx["num_classes"]),
        "__OUTPUT_CLASS_INDICES__": repr(ctx["output_class_indices"]),
        "__OUTPUT_BAND_NAMES__": repr(ctx["output_band_names"]),
        "__SOURCE_BANDS__": repr(ctx["source_bands"]),
        "__UPSAMPLE_FACTOR__": repr(ctx["upsample_factor"]),
        "__PATCH_SIZE_PX__": repr(ctx["patch_size_px"]),
        "__OVERLAP_FRACTION__": repr(ctx["overlap_fraction"]),
        "__NORMALIZATION_DIVISOR__": repr(ctx["normalization_divisor"]),
        "__NODATA_VALUE__": repr(ctx["nodata_value"]),
        "__NODATA_FILL__": repr(ctx["nodata_fill"]),
        "__NODATA_FILL_WINDOW__": repr(ctx["nodata_fill_window"]),
        "__NODATA_FILL_MIN_VALID__": repr(ctx["nodata_fill_min_valid"]),
        "__SOURCE_DTYPE__": repr(ctx["source_dtype"]),
        "__HANN_MIN_WEIGHT__": repr(ctx["hann_min_weight"]),
        "__QUANTIZE_UINT8__": repr(ctx["quantize_uint8"]),
        "__INTRA_OP_THREADS__": repr(ctx["intra_op_threads"]),
    }
    code = _INFERENCE_UDF_BODY
    for placeholder, value in replacements.items():
        code = code.replace(placeholder, value)
    compile(code, f"{model_spec.udp_id}_udf.py", "exec")
    return code

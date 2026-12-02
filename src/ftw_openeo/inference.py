"""Pure-NumPy ONNX Runtime inference engine matching FTW production numerics."""

import hashlib
import os
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import onnxruntime as ort

from ftw_openeo.nodata import fill_nodata
from ftw_openeo.registry import DEFAULT_MODEL_ID, ModelSpec, get_model


class OnnxRunner(Protocol):
    """Minimal protocol satisfied by ``onnxruntime.InferenceSession`` and test stubs."""

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, np.ndarray],
    ) -> Sequence[Any]:
        """Run forward inference for ``input_feed`` and return requested output tensors."""
        ...


_SESSION_CACHE: dict[tuple[str, int], ort.InferenceSession] = {}


def default_cache_dir() -> Path:
    """Return local disk cache directory for verified ONNX checkpoints."""
    env_dir = os.environ.get("FTW_OPENEO_MODEL_CACHE")
    if env_dir is not None and env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "ftw-openeo" / "models"


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model_file(spec: ModelSpec, cache_dir: Path | None = None) -> Path:
    """Download and verify a pinned ONNX checkpoint, caching it by SHA-256."""
    root = cache_dir or default_cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    dst = root / f"{spec.onnx_sha256}.onnx"
    if dst.is_file() and dst.stat().st_size == spec.onnx_size_bytes:
        if sha256_file(dst) == spec.onnx_sha256:
            return dst
        dst.unlink(missing_ok=True)

    tmp = root / f".{spec.onnx_sha256}.{os.getpid()}.tmp"
    try:
        req = urllib.request.Request(
            spec.checkpoint_url,
            headers={"User-Agent": "ftw-openeo/0.1.0"},
        )
        digest = hashlib.sha256()
        size = 0
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        got_sha = digest.hexdigest()
        if got_sha != spec.onnx_sha256:
            raise ValueError(
                f"Checksum mismatch for {spec.checkpoint_url}: "
                f"expected {spec.onnx_sha256}, got {got_sha}"
            )
        if size != spec.onnx_size_bytes:
            raise ValueError(
                f"Size mismatch for {spec.checkpoint_url}: "
                f"expected {spec.onnx_size_bytes}, got {size}"
            )
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def get_onnx_session(
    model_path: Path,
    *,
    intra_op_threads: int = 0,
    inter_op_threads: int = 1,
) -> ort.InferenceSession:
    """Return a cached deterministic CPU ONNX Runtime session for ``model_path``."""
    key = (str(model_path.resolve()), intra_op_threads)
    session = _SESSION_CACHE.get(key)
    if session is not None:
        return session

    opts = ort.SessionOptions()  # ty: ignore[possibly-missing-attribute]
    if intra_op_threads > 0:
        opts.intra_op_num_threads = intra_op_threads
    opts.inter_op_num_threads = inter_op_threads
    session = ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    _SESSION_CACHE[key] = session
    return session


def verify_onnx_contract(session: ort.InferenceSession, spec: ModelSpec) -> None:
    """Verify ONNX input/output names, dtypes, channel counts, and dynamic axes."""
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    inf = spec.inference

    if len(inputs) != 1 or inputs[0].name != inf.input_name or inputs[0].type != "tensor(float)":
        raise ValueError(f"Expected single float32 input {inf.input_name!r}, got {inputs!r}")
    if not outputs or outputs[0].name != inf.output_name or outputs[0].type != "tensor(float)":
        raise ValueError(f"Expected float32 output {inf.output_name!r}, got {outputs!r}")

    for io_arg, expected_ch in ((inputs[0], inf.in_channels), (outputs[0], inf.num_classes)):
        shape = io_arg.shape
        if len(shape) != 4 or shape[1] != expected_ch:
            raise ValueError(
                f"Expected {io_arg.name} shape [B, {expected_ch}, H, W], got {shape!r}"
            )
        if isinstance(shape[0], int):
            raise TypeError(f"{io_arg.name} has fixed batch size {shape[0]}; expected dynamic")
        for dim in shape[2:]:
            if isinstance(dim, int) and dim != inf.patch_size_px:
                raise ValueError(
                    f"{io_arg.name} fixed spatial dim {dim} != patch_size_px {inf.patch_size_px}"
                )


def bilinear_upsample_align_corners_false(arr: np.ndarray, scale: int = 4) -> np.ndarray:
    """Pure-NumPy ``F.interpolate(..., scale_factor=scale, mode='bilinear', align_corners=False)``.

    Operates on ``(C, H, W)`` float32 arrays and returns ``(C, H * scale, W * scale)`` float32.
    """
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, H, W) array, got {arr.shape}")
    if scale == 1:
        return arr.astype(np.float32, copy=False)

    _, h, w = arr.shape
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
    tmp = arr_f[:, :, x0] * wx0[None, None, :] + arr_f[:, :, x1] * wx1[None, None, :]
    out = tmp[:, y0, :] * wy0[None, :, None] + tmp[:, y1, :] * wy1[None, :, None]
    return np.ascontiguousarray(out, dtype=np.float32)


def hann_window_2d(size: int, min_weight: float = 1e-3) -> np.ndarray:
    """Positive symmetric 2D Hann window matching ``torch.hann_window(size, periodic=False)``."""
    w = np.hanning(size).astype(np.float32)
    return np.maximum(np.outer(w, w), np.float32(min_weight))


def patch_starts(extent: int, patch: int, stride: int) -> list[int]:
    """Patch origin coordinates matching ``pipeline/inference/predict.py:_patch_starts``."""
    starts = list(range(0, max(extent - patch, 0) + 1, stride))
    return sorted({*starts, max(extent - patch, 0)})


def softmax_probs(logits: np.ndarray, class_indices: tuple[int, ...] = (1, 2)) -> np.ndarray:
    """Numerically stable softmax over class axis 1, selecting ``class_indices``."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / exps.sum(axis=1, keepdims=True)
    return probs[:, list(class_indices), :, :]


def strip_border_nan_and_fill(
    stack_10m: np.ndarray,
    spec: ModelSpec | None = None,
) -> np.ndarray:
    """Fill mosaic nodata while isolating outer-border NaN padding from ``apply_neighborhood``.

    GeoTrellis ``bufferTiles`` pads missing overlap outside the AOI extent with all-NaN
    strips along window edges. Stripping pure-NaN outer rows/cols before ``window31``
    prevents out-of-extent padding from distorting valid edge fills, then replicate-pads
    back to the window shape (matching ``predict.py`` edge padding).
    """
    if stack_10m.ndim != 3:
        raise ValueError(f"Expected (C, H, W) array, got {stack_10m.shape}")

    model_spec = spec or get_model(DEFAULT_MODEL_ID)
    inf = model_spec.inference
    src = model_spec.source

    _, h, w = stack_10m.shape
    if np.issubdtype(stack_10m.dtype, np.floating):
        any_finite = np.isfinite(stack_10m).any(axis=0)
        if not bool(any_finite.any()):
            return np.zeros_like(stack_10m, dtype=np.float32)
        valid_rows = np.flatnonzero(any_finite.any(axis=1))
        valid_cols = np.flatnonzero(any_finite.any(axis=0))
        r0, r1 = int(valid_rows[0]), int(valid_rows[-1]) + 1
        c0, c1 = int(valid_cols[0]), int(valid_cols[-1]) + 1
    else:
        r0, r1, c0, c1 = 0, h, 0, w

    core = stack_10m[:, r0:r1, c0:c1]
    if inf.nodata_fill == "window31":
        core = fill_nodata(
            core,
            window=inf.nodata_fill_window,
            min_valid=inf.nodata_fill_min_valid,
            nodata=src.nodata_value,
            quantize_int16=(src.source_dtype == "int16"),
        )

    if r0 > 0 or r1 < h or c0 > 0 or c1 < w:
        pad_width = ((0, 0), (r0, h - r1), (c0, w - c1))
        return np.pad(core, pad_width, mode="edge")
    return core


def predict_stack(
    session: OnnxRunner,
    stack_10m: np.ndarray,
    spec: ModelSpec | None = None,
    *,
    quantize_uint8: bool | None = None,
    strip_outer_nan: bool = False,
) -> tuple[np.ndarray, int]:
    """Run production-parity sliding-window ONNX inference on a ``(16, H, W)`` 10 m stack.

    Returns ``(scores, n_patches)`` where ``scores`` has shape ``(2, 4*H, 4*W)`` with
    bands ``(field, boundary)``, either ``uint8`` in ``[0, 255]`` or ``float32`` in ``[0, 1]``.
    """
    model_spec = spec or get_model(DEFAULT_MODEL_ID)
    inf = model_spec.inference
    src = model_spec.source

    if stack_10m.ndim != 3 or stack_10m.shape[0] != inf.in_channels:
        raise ValueError(f"Expected ({inf.in_channels}, H, W) stack, got {stack_10m.shape}")

    orig_h, orig_w = stack_10m.shape[1], stack_10m.shape[2]
    quantize_int16 = src.source_dtype == "int16"

    if strip_outer_nan:
        filled = strip_border_nan_and_fill(stack_10m, model_spec)
    elif inf.nodata_fill == "window31":
        filled = fill_nodata(
            stack_10m,
            window=inf.nodata_fill_window,
            min_valid=inf.nodata_fill_min_valid,
            nodata=src.nodata_value,
            quantize_int16=quantize_int16,
        )
    else:
        filled = stack_10m

    if not np.isfinite(filled).all():
        raise ValueError("Input contains non-finite values after nodata handling")

    tile = filled.astype(np.float32, copy=True)
    tile /= np.float32(inf.normalization_divisor)

    native_px = inf.native_patch_px
    h, w = tile.shape[1], tile.shape[2]
    pad_h = max(0, native_px - h)
    pad_w = max(0, native_px - w)
    if pad_h > 0 or pad_w > 0:
        tile = np.pad(tile, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        h, w = tile.shape[1], tile.shape[2]

    up = inf.upsample_factor
    patch = inf.patch_size_px
    out_h, out_w = h * up, w * up
    n_out = len(inf.output_class_indices)

    acc = np.zeros((n_out, out_h, out_w), dtype=np.float32)
    wsum = np.zeros((out_h, out_w), dtype=np.float32)
    win = hann_window_2d(patch, min_weight=inf.hann_min_weight)

    starts = [
        (r, c)
        for r in patch_starts(h, native_px, inf.native_stride_px)
        for c in patch_starts(w, native_px, inf.native_stride_px)
    ]

    for r, c in starts:
        native_crop = tile[:, r : r + native_px, c : c + native_px]
        upsampled = bilinear_upsample_align_corners_false(native_crop, scale=up)
        x_in = upsampled[None, :, :, :]
        logits = np.asarray(
            session.run([inf.output_name], {inf.input_name: x_in})[0], dtype=np.float32
        )
        if not np.isfinite(logits).all():
            raise ValueError("ONNX model produced non-finite logits")
        fb = softmax_probs(logits, inf.output_class_indices)[0]
        oy, ox = r * up, c * up
        acc[:, oy : oy + patch, ox : ox + patch] += fb * win[None, :, :]
        wsum[oy : oy + patch, ox : ox + patch] += win

    probs = np.clip(acc / wsum[None, :, :], np.float32(0.0), np.float32(1.0))
    probs = probs[:, : orig_h * up, : orig_w * up]

    do_quantize = inf.quantize_uint8 if quantize_uint8 is None else quantize_uint8
    if do_quantize:
        return np.rint(probs * np.float32(255.0)).astype(np.uint8), len(starts)
    return probs.astype(np.float32, copy=False), len(starts)

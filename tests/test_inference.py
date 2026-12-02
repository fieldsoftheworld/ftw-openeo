"""Tests for pure-NumPy bilinear upsampling, Hann blending, and distributed tile parity."""

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ftw_openeo.inference import (
    bilinear_upsample_align_corners_false,
    ensure_model_file,
    hann_window_2d,
    patch_starts,
    predict_stack,
    strip_border_nan_and_fill,
)
from ftw_openeo.registry import FTW_Q_UNET_EFB3, InferenceConfig, OpenEOExecutionConfig


class _DummySession:
    """Deterministic position-dependent ONNX stub that depends on local spatial features."""

    def __init__(self) -> None:
        self.calls = 0

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        assert output_names == ["logits"]
        x = input_feed["input"]  # (B, 16, H, W)
        self.calls += 1
        # Mix channels + local horizontal gradient so overlapping patches genuinely blend.
        b, _, h, w = x.shape
        mean_ch = x.mean(axis=1)
        grad_x = np.gradient(mean_ch, axis=2)
        bg = np.zeros((b, h, w), dtype=np.float32)
        field = np.clip(mean_ch, -2.0, 2.0).astype(np.float32)
        boundary = np.clip(grad_x * 4.0, -2.0, 2.0).astype(np.float32)
        return [np.stack([bg, field, boundary], axis=1)]


def test_bilinear_upsample_align_corners_false_exact_weights() -> None:
    arr = np.array([[[0.0, 1.0], [2.0, 3.0]]], dtype=np.float32)
    up = bilinear_upsample_align_corners_false(arr, scale=4)
    assert up.shape == (1, 8, 8)
    assert up.dtype == np.float32
    # Top row clamps y to 0; x weights at scale=4 are [0, 0, 0.125, 0.375, 0.625, 0.875, 1, 1].
    expected_row0 = np.array([0.0, 0.0, 0.125, 0.375, 0.625, 0.875, 1.0, 1.0], dtype=np.float32)
    np.testing.assert_allclose(up[0, 0], expected_row0, atol=1e-6)
    np.testing.assert_allclose(up[0, 1], expected_row0, atol=1e-6)
    # Bottom-right corner clamps to 3.0.
    assert up[0, 7, 7] == pytest.approx(3.0)


def test_hann_window_2d_properties() -> None:
    win = hann_window_2d(64, min_weight=1e-3)
    assert win.shape == (64, 64)
    assert win.dtype == np.float32
    assert float(win.min()) == pytest.approx(1e-3)
    assert float(win.max()) == pytest.approx(1.0, abs=2e-3)
    np.testing.assert_allclose(win, win[::-1, :], atol=1e-6)
    np.testing.assert_allclose(win, win[:, ::-1], atol=1e-6)


def test_patch_starts_coverage() -> None:
    assert patch_starts(384, 384, 192) == [0]
    assert patch_starts(576, 384, 192) == [0, 192]
    assert patch_starts(200, 384, 192) == [0]
    assert patch_starts(600, 384, 192) == [0, 192, 216]


def test_distributed_neighborhood_hann_blending_is_seamless() -> None:
    """Prove Spark apply_neighborhood(size=S, overlap=S) matches whole-tile predict_stack."""
    small_spec = replace(
        FTW_Q_UNET_EFB3,
        inference=InferenceConfig(patch_size_px=64, overlap_fraction=0.5),
        execution=OpenEOExecutionConfig(neighborhood_size_px=32, neighborhood_overlap_px=32),
    )
    # Patch at 10 m = 16 px, stride at 10 m = 8 px.
    # Full tile = 40 x 40 at 10 m (= 160 x 160 at 2.5 m -> 4 x 4 patches).
    rng = np.random.default_rng(123)
    tile_10m = rng.integers(200, 3000, size=(16, 40, 40), dtype=np.int16)

    sess_full = _DummySession()
    full_scores, _ = predict_stack(sess_full, tile_10m, small_spec, quantize_uint8=True)

    # Interior region [32:128, 32:128] at 2.5 m consists of 3x3 cores of size 32x32,
    # each computed independently from its (32 + 2*32) = 96x96 (24x24 at 10m) neighborhood!
    stitched = np.zeros((2, 96, 96), dtype=np.uint8)
    for row_idx in range(3):
        for col_idx in range(3):
            r0_10 = row_idx * 8
            c0_10 = col_idx * 8
            nbhd_10 = tile_10m[:, r0_10 : r0_10 + 24, c0_10 : c0_10 + 24]
            sess_worker = _DummySession()
            nbhd_out, n_patches = predict_stack(
                sess_worker, nbhd_10, small_spec, quantize_uint8=True
            )
            assert n_patches == 4
            stitched[:, row_idx * 32 : (row_idx + 1) * 32, col_idx * 32 : (col_idx + 1) * 32] = (
                nbhd_out[:, 32:64, 32:64]
            )

    np.testing.assert_array_equal(stitched, full_scores[:, 32:128, 32:128])


def test_strip_border_nan_preserves_valid_edge_and_fills_interior() -> None:
    arr = np.full((16, 40, 40), 1500.0, dtype=np.float32)
    arr[:, :6, :] = np.nan  # Simulated GeoTrellis outer border padding
    arr[0, 20, 20] = np.nan  # Interior mosaic nodata pixel
    filled = strip_border_nan_and_fill(arr, FTW_Q_UNET_EFB3)
    assert np.isfinite(filled).all()
    assert float(filled[0, 20, 20]) == 1500.0
    assert float(filled[0, 0, 20]) == 1500.0


def test_ensure_model_file_uses_verified_cache(tmp_path: Path) -> None:
    payload = b"mock-onnx-bytes"
    sha = hashlib.sha256(payload).hexdigest()
    spec = replace(
        FTW_Q_UNET_EFB3,
        onnx_sha256=sha,
        onnx_size_bytes=len(payload),
    )
    cached = tmp_path / f"{sha}.onnx"
    cached.write_bytes(payload)
    resolved = ensure_model_file(spec, cache_dir=tmp_path)
    assert resolved == cached

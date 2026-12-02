"""Tests for pure-NumPy/SciPy window31 nodata filling parity."""

import numpy as np
import pytest

from ftw_openeo.nodata import NODATA, bad_mask, fill_nodata


def test_clean_input_untouched() -> None:
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 4000, size=(16, 40, 40), dtype=np.int16)
    out = fill_nodata(arr)
    assert out is arr


def test_window31_local_mean_rule() -> None:
    arr = np.full((16, 41, 41), 1200, dtype=np.int16)
    # Single nodata pixel in the center: >30% of 31x31 window is valid -> local mean = 1200.
    arr[0, 20, 20] = NODATA
    arr[4, 20, 20] = 5000  # Other quarter value must NOT be used when local window suffices.
    out = fill_nodata(arr)
    assert out[0, 20, 20] == 1200
    assert out[4, 20, 20] == 5000


def test_window31_cross_quarter_fallback_when_window_too_sparse() -> None:
    arr = np.full((16, 35, 35), 2000, dtype=np.int16)
    # Wipe entire Q1 B04 except 1 corner pixel so local 31x31 valid fraction < 0.30.
    arr[0, :, :] = NODATA
    arr[0, 0, 0] = 100
    arr[4, 17, 17] = 1000
    arr[8, 17, 17] = 2000
    arr[12, 17, 17] = 3000
    out = fill_nodata(arr)
    assert out[0, 17, 17] == 2000  # mean of (1000, 2000, 3000)
    assert out[0, 0, 0] == 100  # valid pixel preserved


def test_window31_median_fallback_when_all_quarters_nodata() -> None:
    arr = np.full((16, 35, 35), NODATA, dtype=np.int16)
    # Four valid values in Q1 B04: [100, 200, 900, 1000] -> torch lower median is 200.
    arr[0, 0, 0] = 100
    arr[0, 0, 1] = 200
    arr[0, 0, 2] = 900
    arr[0, 0, 3] = 1000
    out = fill_nodata(arr)
    assert out[0, 34, 34] == 200
    assert out[4, 34, 34] == 0  # all-nodata quarter falls back to 0


def test_float32_nan_with_int16_quantize_matches_int16_stack() -> None:
    rng = np.random.default_rng(7)
    arr_i16 = rng.integers(100, 3500, size=(16, 48, 48), dtype=np.int16)
    # Inject small hole (local window), large hole (other quarter), and all-quarter hole (median).
    arr_i16[0, 20:23, 20:23] = NODATA
    arr_i16[1, 5:35, 5:35] = NODATA
    for q in range(4):
        arr_i16[q * 4 + 2, 10:40, 10:40] = NODATA

    arr_f32 = arr_i16.astype(np.float32)
    arr_f32[arr_i16 == NODATA] = np.nan

    filled_i16 = fill_nodata(arr_i16)
    filled_f32 = fill_nodata(arr_f32, quantize_int16=True)
    assert np.array_equal(filled_i16.astype(np.float32), filled_f32)
    assert not bad_mask(filled_f32).any()


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError, match="Expected \\(16, H, W\\)"):
        fill_nodata(np.zeros((4, 16, 16), dtype=np.int16))
    with pytest.raises(ValueError, match="positive odd integer"):
        fill_nodata(np.zeros((16, 16, 16), dtype=np.int16), window=30)

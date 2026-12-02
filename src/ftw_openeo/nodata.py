"""Pure-NumPy/SciPy implementation of production ``window31`` mosaic nodata filling.

Matches ``ftw-global-data-catalog/pipeline/inference/nodata.py`` pixel-for-pixel
without requiring PyTorch, so the same logic runs inside CDSE Python 3.11 UDFs.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage as ndi

NODATA = -32768
FILL_WINDOW = 31
FILL_MIN_VALID = 0.30


def bad_mask(x: np.ndarray, nodata: int = NODATA) -> np.ndarray:
    """Return boolean mask of mosaic nodata pixels (``== nodata`` or non-finite)."""
    bad = x == nodata
    if np.issubdtype(x.dtype, np.floating):
        bad |= ~np.isfinite(x)
    return bad


def _lower_median(values: np.ndarray) -> np.float32:
    """Match ``torch.Tensor.median()`` which selects the lower middle element on even sizes."""
    if values.size == 0:
        return np.float32(0.0)
    k = (values.size - 1) // 2
    return np.float32(np.partition(values, k)[k])


def _cast_filled(
    fill: np.ndarray,
    dtype: np.dtype[Any],
    *,
    quantize_int16: bool,
) -> np.ndarray:
    """Cast filled float32 values back to target array dtype with int16 rounding when needed."""
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(fill), info.min + 1, info.max).astype(dtype)
    if quantize_int16:
        return np.clip(np.rint(fill), -32767.0, 32767.0).astype(dtype)
    return fill.astype(dtype)


@dataclass(frozen=True)
class _BandQuarterStats:
    """Precomputed valid-pixel sums and counts across all 4 quarters for one spectral band."""

    xb: np.ndarray
    valid: np.ndarray
    total: np.ndarray
    count: np.ndarray


def _fill_quarter_band(
    stats: _BandQuarterStats,
    quarter: int,
    bad_c: np.ndarray,
    *,
    window: int,
    min_valid: float,
) -> np.ndarray:
    """Compute window31 -> cross-quarter mean -> lower-median fill for one channel."""
    xb_q = stats.xb[quarter]
    valid_q = stats.valid[quarter]
    # uniform_filter with mode='constant', cval=0.0 matches torch F.avg_pool2d
    # with count_include_pad=True (borders count as invalid).
    den = ndi.uniform_filter(valid_q.astype(np.float32), size=window, mode="constant", cval=0.0)
    num = ndi.uniform_filter(xb_q, size=window, mode="constant", cval=0.0)
    others = stats.count - valid_q.astype(np.int32)
    other_mean = (stats.total - xb_q) / np.maximum(others, 1)

    use_window = bad_c & (den >= min_valid)
    use_median = bad_c & (~use_window) & (others == 0)
    fill = np.where(use_window, num / np.maximum(den, np.float32(1e-6)), other_mean)
    if bool(use_median.any()):
        med = _lower_median(xb_q[valid_q])
        fill = np.where(use_median, med, fill)
    return fill


def fill_nodata(
    x: np.ndarray,
    *,
    window: int = FILL_WINDOW,
    min_valid: float = FILL_MIN_VALID,
    nodata: int = NODATA,
    quantize_int16: bool = False,
) -> np.ndarray:
    """Fill nodata in a ``(16, H, W)`` stack where ``channel = quarter * 4 + band``.

    Rule (identical to ``pipeline/inference/nodata.py``):
    1. Mean of valid pixels of the same quarter & band in a ``window x window`` box
       when at least ``min_valid`` of the full box area is valid (borders count invalid).
    2. Else mean of the other quarters' valid values at that pixel.
    3. Else the tile-quarter-band lower median (or 0 if all pixels are nodata).

    Valid pixels are never modified. When ``x`` is an integer array, or when
    ``quantize_int16=True`` (to match int16 production stacks when inputs arrive as
    float32 from GeoPySpark), filled values are rounded and clamped to ``[-32767, 32767]``.
    """
    if x.ndim != 3 or x.shape[0] != 16:
        raise ValueError(f"Expected (16, H, W) stack, got {x.shape}")
    if window <= 0 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd integer, got {window}")

    bad = bad_mask(x, nodata=nodata)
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
        stats = _BandQuarterStats(
            xb=xb,
            valid=valid,
            total=xb.sum(axis=0, dtype=np.float32),
            count=valid.sum(axis=0, dtype=np.int32),
        )

        for q, c in enumerate(chans):
            if not has[c]:
                continue
            fill = _fill_quarter_band(stats, q, bad[c], window=window, min_valid=min_valid)
            casted = _cast_filled(fill, x.dtype, quantize_int16=quantize_int16)
            y[c] = np.where(bad[c], casted, x[c])

    return y

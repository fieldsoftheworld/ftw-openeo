"""Immutable model registry with pinned checkpoints, checksums, and inference configs."""

import re
from dataclasses import dataclass, field
from typing import Any, Literal

CDSE_OPENEO_URL = "https://openeo.dataspace.copernicus.eu"
CDSE_MOSAICS_STAC_URL = (
    "https://stac.dataspace.copernicus.eu/v1/collections/sentinel-2-global-mosaics"
)
DEFAULT_MODEL_ID = "ftw-q-unet-efb3"

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_UDP_ID_RE = re.compile(r"^\w+$")


@dataclass(frozen=True)
class SourceCollectionConfig:
    """Input STAC collection contract for quarterly Sentinel-2 global mosaics."""

    stac_collection_url: str = CDSE_MOSAICS_STAC_URL
    quarters: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4")
    bands: tuple[str, ...] = ("B04", "B03", "B02", "B08")
    native_resolution_m: float = 10.0
    nodata_value: int = -32768
    source_dtype: Literal["int16", "float32"] = "int16"
    min_year: int = 2017
    max_year: int = 2025
    default_year: int = 2025

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Expected quarter-major channel names (channel = 4 * q + b)."""
        return tuple(f"{q}_{b}" for q in self.quarters for b in self.bands)


@dataclass(frozen=True)
class InferenceConfig:
    """Model tensor contract and sliding-window inference settings."""

    input_name: str = "input"
    output_name: str = "logits"
    in_channels: int = 16
    num_classes: int = 3
    output_class_indices: tuple[int, ...] = (1, 2)
    output_band_names: tuple[str, ...] = ("field", "boundary")
    upsample_factor: int = 4
    upsample_mode: Literal["bilinear"] = "bilinear"
    align_corners: bool = False
    patch_size_px: int = 1536
    overlap_fraction: float = 0.5
    normalization_divisor: float = 3000.0
    nodata_fill: Literal["window31", "none"] = "window31"
    nodata_fill_window: int = 31
    nodata_fill_min_valid: float = 0.30
    hann_min_weight: float = 1e-3
    quantize_uint8: bool = True
    onnxruntime_version: str = "1.30.0"

    def __post_init__(self) -> None:
        if self.patch_size_px <= 0 or self.patch_size_px % 32 != 0:
            raise ValueError(
                f"patch_size_px must be a positive multiple of 32, got {self.patch_size_px}"
            )
        if self.upsample_factor <= 0 or self.patch_size_px % self.upsample_factor != 0:
            raise ValueError(
                f"patch_size_px ({self.patch_size_px}) must be divisible by "
                f"upsample_factor ({self.upsample_factor})"
            )
        if not 0.0 <= self.overlap_fraction < 1.0:
            raise ValueError(f"overlap_fraction must be in [0, 1), got {self.overlap_fraction}")
        if self.normalization_divisor <= 0:
            raise ValueError(
                f"normalization_divisor must be positive, got {self.normalization_divisor}"
            )
        if len(self.output_class_indices) != len(self.output_band_names):
            raise ValueError("output_class_indices and output_band_names must have equal length")

    @property
    def native_patch_px(self) -> int:
        """Return patch side length in native 10 m pixels."""
        return self.patch_size_px // self.upsample_factor

    @property
    def native_stride_px(self) -> int:
        """Return patch stride in native 10 m pixels."""
        return max(1, round(self.native_patch_px * (1.0 - self.overlap_fraction)))

    @property
    def stride_px(self) -> int:
        """Return patch stride in upsampled output pixels."""
        return self.native_stride_px * self.upsample_factor


@dataclass(frozen=True)
class OpenEOExecutionConfig:
    """CDSE openEO runtime, neighborhood tiling, and default batch job options."""

    python_runtime: str = "Python"
    python_version: str = "3.11"
    neighborhood_size_px: int = 1536
    neighborhood_overlap_px: int = 768
    intra_op_threads: int = 2
    default_job_options: dict[str, Any] = field(
        default_factory=lambda: {
            "driver-memory": "3G",
            "driver-memoryOverhead": "2G",
            "executor-memory": "2G",
            # Disable PySpark RLIMIT_AS (python-memory) because ONNX Runtime + glibc
            # virtual arenas exceed virtual-memory caps well below physical RSS (~2 GB);
            # allocate real physical RAM via executor-memoryOverhead instead.
            "executor-memoryOverhead": "6G",
            "python-memory": "disable",
            "executor-cores": 2,
            # CDSE's SparkApplication template maps executor-cores to K8s coreRequest
            # while leaving spark.executor.cores=1, so task-cpus > 1 fails SparkContext init.
            "task-cpus": 1,
            "max-executors": 20,
            "soft-errors": 0.0,
        }
    )


@dataclass(frozen=True)
class ModelSpec:
    """Immutable specification of a deployable FTW model checkpoint and UDP."""

    model_id: str
    udp_id: str
    title: str
    summary: str
    description: str
    version: str
    license: str
    provider: str
    hf_repo: str
    hf_revision: str
    onnx_filename: str
    onnx_sha256: str
    onnx_size_bytes: int
    aliases: tuple[str, ...] = ()
    source: SourceCollectionConfig = field(default_factory=SourceCollectionConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    execution: OpenEOExecutionConfig = field(default_factory=OpenEOExecutionConfig)

    def __post_init__(self) -> None:
        if not _UDP_ID_RE.match(self.udp_id):
            raise ValueError(f"udp_id {self.udp_id!r} must match ^\\w+$ for openEO backends")
        if not _HEX40_RE.match(self.hf_revision):
            raise ValueError(
                f"hf_revision must be an immutable 40-char git commit SHA, got {self.hf_revision!r}"
            )
        if not _HEX64_RE.match(self.onnx_sha256):
            raise ValueError(
                f"onnx_sha256 must be a lowercase 64-char SHA-256 hex digest, "
                f"got {self.onnx_sha256!r}"
            )
        if self.onnx_size_bytes <= 0:
            raise ValueError(f"onnx_size_bytes must be positive, got {self.onnx_size_bytes}")
        expected_channels = len(self.source.quarters) * len(self.source.bands)
        if self.inference.in_channels != expected_channels:
            raise ValueError(
                f"in_channels ({self.inference.in_channels}) != "
                f"quarters * bands ({expected_channels})"
            )
        if self.execution.neighborhood_size_px % self.inference.upsample_factor != 0:
            raise ValueError("neighborhood_size_px must be divisible by upsample_factor")
        if self.execution.neighborhood_overlap_px % self.inference.upsample_factor != 0:
            raise ValueError("neighborhood_overlap_px must be divisible by upsample_factor")
        min_overlap = self.inference.patch_size_px - self.inference.stride_px
        if self.execution.neighborhood_overlap_px < min_overlap:
            raise ValueError(
                f"neighborhood_overlap_px ({self.execution.neighborhood_overlap_px}) < "
                f"required blending overlap ({min_overlap})"
            )
        if self.execution.neighborhood_size_px % self.inference.stride_px != 0:
            raise ValueError(
                f"neighborhood_size_px ({self.execution.neighborhood_size_px}) must be a "
                f"multiple of stride_px ({self.inference.stride_px}) for seamless Hann blending"
            )

    @property
    def checkpoint_url(self) -> str:
        """Pinned HuggingFace resolve URL tied to an immutable commit revision."""
        return (
            f"https://huggingface.co/{self.hf_repo}/resolve/{self.hf_revision}/{self.onnx_filename}"
        )

    @property
    def output_resolution_m(self) -> float:
        """Return upsampled output pixel resolution in meters."""
        return self.source.native_resolution_m / self.inference.upsample_factor


FTW_Q_UNET_EFB3 = ModelSpec(
    model_id="ftw-q-unet-efb3",
    udp_id="ftw_2e",
    aliases=("ftw-2e", "ftw_q_v1"),
    title="Fields of the World (FTW-2E) Field Boundary Probabilities",
    summary=(
        "Agricultural field-interior and field-boundary probability rasters at 2.5 m "
        "from CDSE quarterly Sentinel-2 global mosaics."
    ),
    description=(
        "Runs Taylor Geospatial's FTW-Q U-Net (EfficientNet-B3 encoder, 2nd Edition) over one "
        "calendar year (Q1-Q4) of Copernicus Sentinel-2 Global Mosaics (B04, B03, B02, B08 at "
        "10 m). Applies window31 nodata filling, /3000 normalization, 4x bilinear upsampling "
        "(align_corners=False), 1536x1536 patch inference at 50% overlap, and Hann-weighted "
        "blending. Outputs two uint8 bands (`field`, `boundary`) at 2.5 m where "
        "probability = pixel_value / 255."
    ),
    version="1.0.0",
    license="CC-BY-4.0",
    provider="Taylor Geospatial",
    hf_repo="fieldsoftheworld/ftw-q",
    hf_revision="fc182b29879d5bcf20dc4e28cb758731817fbf3f",
    onnx_filename="ftw-q-unet-efb3.onnx",
    onnx_sha256="d14285f91870a79833aac3529650f385afec605ed415acdf2227a02a0a88d036",
    onnx_size_bytes=51_037_786,
)

_REGISTRY: dict[str, ModelSpec] = {
    FTW_Q_UNET_EFB3.model_id: FTW_Q_UNET_EFB3,
}


def register_model(spec: ModelSpec, *, overwrite: bool = False) -> None:
    """Register a model specification for future model releases."""
    if spec.model_id in _REGISTRY and not overwrite:
        raise ValueError(f"Model {spec.model_id!r} is already registered")
    _REGISTRY[spec.model_id] = spec


def get_model(model_id: str = DEFAULT_MODEL_ID) -> ModelSpec:
    """Look up a registered model specification by model_id, udp_id, or alias."""
    if model_id in _REGISTRY:
        return _REGISTRY[model_id]
    for spec in _REGISTRY.values():
        if spec.udp_id == model_id or model_id in spec.aliases:
            return spec
    available = ", ".join(sorted(_REGISTRY))
    raise KeyError(f"Unknown model {model_id!r}. Available models: {available}")


def list_models() -> list[ModelSpec]:
    """Return all registered model specifications sorted by model_id."""
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]

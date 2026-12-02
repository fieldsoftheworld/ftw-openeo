"""Fields of the World (FTW) openEO UDPs for CDSE."""

from ftw_openeo.inference import (
    bilinear_upsample_align_corners_false,
    ensure_model_file,
    get_onnx_session,
    hann_window_2d,
    predict_stack,
    verify_onnx_contract,
)
from ftw_openeo.nodata import fill_nodata
from ftw_openeo.process_graph import build_batch_graph, build_job_options, build_udp_spec
from ftw_openeo.registry import (
    CDSE_MOSAICS_STAC_URL,
    CDSE_OPENEO_URL,
    DEFAULT_MODEL_ID,
    FTW_Q_UNET_EFB3,
    InferenceConfig,
    ModelSpec,
    OpenEOExecutionConfig,
    SourceCollectionConfig,
    get_model,
    list_models,
    register_model,
)

__version__ = "0.1.0"

__all__ = [
    "CDSE_MOSAICS_STAC_URL",
    "CDSE_OPENEO_URL",
    "DEFAULT_MODEL_ID",
    "FTW_Q_UNET_EFB3",
    "InferenceConfig",
    "ModelSpec",
    "OpenEOExecutionConfig",
    "SourceCollectionConfig",
    "__version__",
    "bilinear_upsample_align_corners_false",
    "build_batch_graph",
    "build_job_options",
    "build_udp_spec",
    "ensure_model_file",
    "fill_nodata",
    "get_model",
    "get_onnx_session",
    "hann_window_2d",
    "list_models",
    "predict_stack",
    "register_model",
    "verify_onnx_contract",
]

"""Tests for the immutable FTW model registry."""

from dataclasses import replace

import pytest

from ftw_openeo.registry import (
    CDSE_MOSAICS_STAC_URL,
    FTW_Q_UNET_EFB3,
    InferenceConfig,
    OpenEOExecutionConfig,
    get_model,
    list_models,
    register_model,
)


def test_default_ftw_q_spec_contract() -> None:
    spec = get_model()
    assert spec == FTW_Q_UNET_EFB3
    assert spec.model_id == "ftw-q-unet-efb3"
    assert spec.udp_id == "ftw_2e"
    assert "ftw-2e" in spec.aliases
    assert len(spec.hf_revision) == 40
    assert len(spec.onnx_sha256) == 64
    assert spec.onnx_size_bytes == 51_037_786
    assert spec.source.stac_collection_url == CDSE_MOSAICS_STAC_URL
    assert spec.source.channel_names == (
        "Q1_B04",
        "Q1_B03",
        "Q1_B02",
        "Q1_B08",
        "Q2_B04",
        "Q2_B03",
        "Q2_B02",
        "Q2_B08",
        "Q3_B04",
        "Q3_B03",
        "Q3_B02",
        "Q3_B08",
        "Q4_B04",
        "Q4_B03",
        "Q4_B02",
        "Q4_B08",
    )
    assert spec.output_resolution_m == 2.5
    assert spec.inference.native_patch_px == 384
    assert spec.inference.native_stride_px == 192
    assert spec.inference.stride_px == 768
    assert spec.checkpoint_url == (
        "https://huggingface.co/fieldsoftheworld/ftw-q/resolve/"
        "fc182b29879d5bcf20dc4e28cb758731817fbf3f/ftw-q-unet-efb3.onnx"
    )


def test_lookup_by_udp_id_and_list_models() -> None:
    assert get_model("ftw_2e") == FTW_Q_UNET_EFB3
    assert get_model("ftw-2e") == FTW_Q_UNET_EFB3
    assert FTW_Q_UNET_EFB3 in list_models()
    with pytest.raises(KeyError, match="Unknown model"):
        get_model("nonexistent-model")


def test_register_future_model() -> None:
    future = replace(
        FTW_Q_UNET_EFB3,
        model_id="ftw-q-test-future",
        udp_id="ftw_q_v2_test",
        version="2.0.0",
    )
    register_model(future, overwrite=True)
    assert get_model("ftw-q-test-future") == future
    assert get_model("ftw_q_v2_test") == future
    with pytest.raises(ValueError, match="already registered"):
        register_model(future, overwrite=False)


def test_immutability_and_config_validation() -> None:
    with pytest.raises(ValueError, match="40-char git commit SHA"):
        replace(FTW_Q_UNET_EFB3, hf_revision="main")

    with pytest.raises(ValueError, match="64-char SHA-256"):
        replace(FTW_Q_UNET_EFB3, onnx_sha256="deadbeef")

    with pytest.raises(ValueError, match=r"must match \^\\w\+\$"):
        replace(FTW_Q_UNET_EFB3, udp_id="bad-udp-id")

    with pytest.raises(ValueError, match="multiple of 32"):
        InferenceConfig(patch_size_px=500)

    with pytest.raises(ValueError, match="required blending overlap"):
        replace(
            FTW_Q_UNET_EFB3,
            execution=OpenEOExecutionConfig(neighborhood_size_px=768, neighborhood_overlap_px=256),
        )

    with pytest.raises(ValueError, match="multiple of stride_px"):
        replace(
            FTW_Q_UNET_EFB3,
            execution=OpenEOExecutionConfig(neighborhood_size_px=512, neighborhood_overlap_px=768),
        )

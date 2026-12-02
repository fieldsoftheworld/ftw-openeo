# ftw-openeo

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue.svg)](pyproject.toml)
[![CDSE Algorithm Plaza](https://img.shields.io/badge/CDSE-Algorithm%20Plaza-2e7d32.svg)](https://marketplace-portal.dataspace.copernicus.eu/catalogue/app-details/943)

Run Taylor Geospatial's **Fields of the World (FTW)** agricultural field boundary models directly on the [Copernicus Data Space Ecosystem (CDSE)](https://dataspace.copernicus.eu/) via openEO User-Defined Processes (UDPs) and [openEO Algorithm Plaza](https://marketplace-portal.dataspace.copernicus.eu/catalogue/app-details/943).

| | |
|---|---|
| Algorithm Plaza service | <https://marketplace-portal.dataspace.copernicus.eu/catalogue/app-details/943> |
| Public UDP definition | <https://raw.githubusercontent.com/fieldsoftheworld/ftw-openeo/main/udps/ftw_2e.json> |
| Model weights (ONNX) | <https://huggingface.co/fieldsoftheworld/ftw-q> |
| Reference pipeline | <https://github.com/fieldsoftheworld/ftw-global-data-catalog> |
| Global Data 2nd Edition map | <https://research.taylorgeospatial.org/global-ftw-2e/web/> |
| Project | <https://fieldsofthe.world> |

## About

`ftw-openeo` deploys the **FTW-Q** model used to generate the [FTW Global Data 2nd Edition (2017–2025)](https://github.com/fieldsoftheworld/ftw-global-data-catalog) as a reproducible, self-contained openEO service on CDSE infrastructure. Given any area of interest and calendar year (`2017`–`2025`), the service:

1. Reads CDSE's native quarterly Sentinel-2 cloudless global mosaics (`sentinel-2-global-mosaics`, bands `B04`, `B03`, `B02`, `B08` across `Q1`–`Q4` at 10 m) via `load_stac`, without building new composites from raw scenes.
2. Reproduces the exact production inference stack in pure NumPy/SciPy and ONNX Runtime CPU (`window31` mosaic nodata filling, `/3000` normalization, 4× bilinear upsampling with `align_corners=False`, 1536 × 1536 sliding-window inference at 50% overlap, and Hann-weighted blending).
3. Returns a 2-band **2.5 m** raster datacube containing agricultural `field` interior and `boundary` probabilities (`uint8`, scale `1/255`, no nodata) that is bit-for-bit seamless across distributed Spark workers and matches Taylor Geospatial's published H100 probability COGs within `1/255`.

This repository also provides a version-pinned model registry for future FTW releases, CLI tooling for CDSE validation, live testing, parity benchmarking, UDP publication, and optional post-raster polygonization via [`ftw-fbp`](https://github.com/fieldsoftheworld/fbp) (`BoundaryVote`), [`contourrs`](https://github.com/taylor-geospatial/contourrs), and [`coarsen`](https://github.com/taylor-geospatial/coarsen).

## Quickstart (openEO Python Client)

You do not need to clone this repository to run inference on CDSE. With `pip install openeo` and a free CDSE account:

```python
import openeo

connection = openeo.connect("https://openeo.dataspace.copernicus.eu").authenticate_oidc()

cube = connection.datacube_from_process(
    "ftw_2e",
    namespace="https://raw.githubusercontent.com/fieldsoftheworld/ftw-openeo/main/udps/ftw_2e.json",
    spatial_extent={
        "west": 11.08,
        "south": 48.61,
        "east": 11.16,
        "north": 48.66,
    },
    year=2025,
)

job = cube.execute_batch(
    out_format="GTiff",
    title="FTW-2E 2025 field probabilities",
)
job.get_results().download_files("ftw_output")
```

Calling the GitHub raw `namespace` URL automatically applies the UDP's embedded `default_job_options` (`executor-memory: 2G`, `executor-memoryOverhead: 6G`, `python-memory: disable`, `executor-cores: 2`, `task-cpus: 1`) and PEP 723 `onnxruntime==1.30.0` dependency bundle, so no manual Spark configuration is required.

### Parameters

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `spatial_extent` | `bounding-box` or `geojson` | Yes | — | Area of interest in any valid CRS (defaults to `EPSG:4326`). |
| `year` | `integer` | No | `2025` | Calendar year (`2017`–`2025`) of CDSE quarterly Sentinel-2 global mosaics. |

### Output Format

| Band | Index | Dtype | Resolution | Encoding |
|---|---|---|---|---|
| `field` | 1 | `uint8` (no nodata) | 2.5 m (native UTM) | Field-interior probability = `value / 255` |
| `boundary` | 2 | `uint8` (no nodata) | 2.5 m (native UTM) | Field-boundary probability = `value / 255` |

## How It Works

```text
load_stac (CDSE sentinel-2-global-mosaics, Q1-Q4 x B04/B03/B02/B08 @ 10 m)
  -> resample_spatial (2.5 m, nearest-neighbor, align=upper-left)
  -> apply_neighborhood (size=1536 px, overlap=768 px)
       -> Python 3.11 UDF (onnxruntime==1.30.0, cached session & SHA-256-verified ONNX):
            slice ::4 -> window31 nodata fill -> /3000 -> 4x bilinear (align_corners=False)
            -> 3x3 grid of 1536x1536 ONNX patches -> 2D Hann blend -> uint8 scale
  -> reduce_dimension (t, first)
  -> convert_data_type (uint8raw, preserving 0..255 with no nodata)
```

Nearest-neighbor upsampling before `apply_neighborhood` establishes the exact 2.5 m GeoTrellis grid without interpolation blur or nodata bleeding; inside the UDF, `::4` recovers exact native 10 m DNs before production `window31` filling and 4× bilinear upsampling. Setting `size = 1536 px` (`2 × stride`) and `overlap = 768 px` (`1 × stride`) ensures adjacent Spark workers evaluate identical boundary patches with identical Hann weights, eliminating tile-seam artifacts while cutting Spark shuffle by 46% relative to `size = 768`.

See [docs/architecture.md](docs/architecture.md) for full platform and numerical findings.

## Verified Parity & Cost

Measured live on CDSE (`openeo.dataspace.copernicus.eu`) against Taylor Geospatial's published 2024 H100 FTW probability COG (`32UPU_0_0.tif`, dense Bavarian cropland, 589,824 core pixels at 2.5 m):

| Band | Max Abs Diff | Mean Abs Diff | Exact Match | Within 1/255 | Pearson r |
|---|---:|---:|---:|---:|---:|
| `field` | `1 / 255` | `0.00176 / 255` | `99.824%` | `100.0000%` | `0.99999992` |
| `boundary` | `1 / 255` | `0.00067 / 255` | `99.933%` | `100.0000%` | `0.99999996` |

| Live CDSE Benchmark | Area | Year | Credits | Credits / ha | Peak Executor RAM | Stage Failures |
|---|---:|---:|---:|---:|---:|---:|
| `32UPU_0_0` parity crop (5.76 × 5.76 km) | 3,318 ha | 2024 | 19–24 | 0.0057–0.0072 | 6.93 GB | 0 |
| `32UPU_0_0` regional run (20 × 20 km) | 40,000 ha | 2025 | 86 | 0.00215 | 6.59 GB | 0 |

## Model Registry

| Model ID | UDP ID | HuggingFace Revision | ONNX SHA-256 (prefix) | Output |
|---|---|---|---|---|
| `ftw-q-unet-efb3` (alias `ftw-2e`) | `ftw_2e` | `fc182b29879d5bcf20dc4e28cb758731817fbf3f` | `d14285f91870a798...` | 2.5 m `uint8` (`field`, `boundary`) |

All checkpoint revisions, SHA-256 digests, tensor contracts, and CDSE job options are frozen in [`src/ftw_openeo/registry.py`](src/ftw_openeo/registry.py). Register new FTW models via `ModelSpec` and `register_model` without changing the openEO pipeline.

## Local Installation & CLI

Requires Python 3.11–3.13 and [`uv`](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/fieldsoftheworld/ftw-openeo.git
cd ftw-openeo
uv sync --extra polygonize --extra dev
```

Core validation, inference, and CDSE commands work with `uv sync`; `--extra polygonize` adds `ftw-fbp==0.2.1` (`BoundaryVote`), `coarsen==0.5.0`, and `contourrs==0.8.6` (Python >= 3.12; falls back to identical 4-connected `rasterio.features.shapes` on Python 3.11).

### CLI Commands

```sh
# List registered models and regenerate the UDP JSON spec
uv run ftw-openeo models
uv run ftw-openeo build-udp -o udps/ftw_2e.json

# Validate UDP + batch graph against live CDSE /validation (no login required) and verify ONNX contract
uv run ftw-openeo validate --udp-json udps/ftw_2e.json --check-batch --verify-onnx

# Verify local CPU parity against a published FTW COG on Source Cooperative
uv run ftw-openeo compare --local-parity-tile 32UPU_0_0 --year 2024 --row-off 768 --col-off 5376

# Authenticate with CDSE OIDC and print your u:<user_id> namespace
uv run ftw-openeo whoami

# Store UDP privately on CDSE and run a live batch parity test
uv run ftw-openeo publish-udp
uv run ftw-openeo test-cdse \
  --udp-id ftw_2e \
  --bbox 653760 5386560 659520 5392320 --crs 32632 \
  --year 2024 -o out/cdse_test \
  --compare-tile 32UPU_0_0 --crop-margin-px 768

# Optional post-raster polygonization (BoundaryVote + contourrs + 5 m coverage-preserving coarsen)
uv run ftw-openeo polygonize -i out/cdse_test/openEO.tif -o out/cdse_test/fields.parquet

# Public UDP publication on CDSE (explicit authorization guard required)
uv run ftw-openeo publish-udp --public --confirm-public
```

## Repository Layout

- [`src/ftw_openeo/registry.py`](src/ftw_openeo/registry.py) — Immutable `ModelSpec` registry, pinned HF revisions, SHA-256 checksums, and CDSE Spark job options.
- [`src/ftw_openeo/nodata.py`](src/ftw_openeo/nodata.py) — Pure-NumPy/SciPy `window31` nodata fill matching production `pipeline/inference/nodata.py`.
- [`src/ftw_openeo/inference.py`](src/ftw_openeo/inference.py) — ONNX Runtime inference engine, 4× bilinear upsampling, Hann blending, and checkpoint verification.
- [`src/ftw_openeo/udf_templates.py`](src/ftw_openeo/udf_templates.py) — Self-contained PEP 723 Python 3.11 openEO UDF renderer with worker caching and wheel fallback.
- [`src/ftw_openeo/process_graph.py`](src/ftw_openeo/process_graph.py) — Parameterized UDP and concrete batch graph builders.
- [`src/ftw_openeo/cdse.py`](src/ftw_openeo/cdse.py) — CDSE validation, OIDC login, batch execution, and guarded UDP publication.
- [`src/ftw_openeo/parity.py`](src/ftw_openeo/parity.py) — Numerical comparison metrics against published Source Cooperative FTW COGs.
- [`src/ftw_openeo/polygonize.py`](src/ftw_openeo/polygonize.py) — Optional `ftw-fbp` (`BoundaryVote`) + `contourrs` + `coarsen` post-raster vectorization.
- [`udps/ftw_2e.json`](udps/ftw_2e.json) — Published openEO 1.2 UDP specification for `ftw_2e`.
- [`docs/architecture.md`](docs/architecture.md) — Verified CDSE platform capabilities, memory budgets, and distributed blending math.
- [`docs/algorithm-plaza.md`](docs/algorithm-plaza.md) — Independent publication guide for CDSE openEO Algorithm Plaza.

## Development

```sh
uv run pre-commit run --all-files
uv run pytest --cov=src/ftw_openeo tests/
```

Quality gates enforce `ruff`, `ty` (`>=1,<2`), `vulture`, `pyproject-fmt`, `explicit-except`, and `uv lock`.

## References

- Kerner et al. (2025). *Fields of The World: A Machine Learning Benchmark Dataset for Global Agricultural Field Boundary Segmentation*. AAAI. <https://doi.org/10.1609/aaai.v39i27.35034>
- Corley et al. (2026). *Fields of The World: A Field Guide for Extracting Agricultural Field Boundaries*. <https://arxiv.org/abs/2602.08131>
- Robinson et al. (2026). *The first global agricultural field boundary map at 10 m resolution*. <https://arxiv.org/abs/2605.11055>

## License

[MIT](LICENSE)

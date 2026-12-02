# ftw-openeo

Deploy Taylor Geospatial's **Fields of the World (FTW)** models as openEO User-Defined Processes (UDPs) on the Copernicus Data Space Ecosystem (CDSE) and publish them independently through openEO Algorithm Plaza.

Reference production pipeline: [`fieldsoftheworld/ftw-global-data-catalog`](https://github.com/fieldsoftheworld/ftw-global-data-catalog) (not `ftw-baselines`).

## Model Registry

| Model ID | UDP ID | HuggingFace Revision | ONNX SHA-256 (prefix) | Output |
|---|---|---|---|---|
| `ftw-q-unet-efb3` (alias `ftw-2e`) | `ftw_2e` | `fc182b29879d5bcf20dc4e28cb758731817fbf3f` | `d14285f91870a798...` | 2.5 m `uint8` (`field`, `boundary`, scale `1/255`) |

All model revisions, SHA-256 digests, and inference settings are immutable in [`src/ftw_openeo/registry.py`](src/ftw_openeo/registry.py). Add future models via `ModelSpec` and `register_model` without changing the openEO integration.

## Setup

```sh
uv sync --extra dev --extra polygonize
```

Core raster inference and CDSE CLI commands work with `uv sync`; `--extra polygonize` adds `ftw-fbp==0.2.1` (`BoundaryVote`), `coarsen==0.5.0`, and `contourrs==0.8.6` (Python >= 3.12; falls back to `rasterio.features.shapes` on Python 3.11) for optional post-raster polygonization.

## CLI Workflow

1. Inspect registered models and regenerate the UDP spec:
   ```sh
   uv run ftw-openeo models
   uv run ftw-openeo build-udp -o udps/ftw_2e.json
   ```

2. Validate UDP + batch graph against live CDSE (public `/validation`, no login needed) and verify the pinned ONNX tensor contract:
   ```sh
   uv run ftw-openeo validate --udp-json udps/ftw_2e.json --check-batch --verify-onnx
   ```

3. Verify local CPU parity against a published 2024 FTW probability COG on Source Cooperative:
   ```sh
   uv run ftw-openeo compare --local-parity-tile 32UPU_0_0 --year 2024 --row-off 768 --col-off 5376
   ```

4. Authenticate with CDSE OIDC and check your `u:<user_id>` namespace (for Algorithm Plaza):
   ```sh
   uv run ftw-openeo whoami
   ```

5. Store the UDP **privately** on CDSE (default `public=False`) and test end-to-end on a small Bavarian cropland AOI inside `32UPU_0_0`, comparing directly against the published 2024 FTW COG:
   ```sh
   uv run ftw-openeo publish-udp
   uv run ftw-openeo test-cdse \
     --bbox 653760 5384640 655680 5386560 --crs 32632 \
     --year 2024 -o out/cdse_test --compare-tile 32UPU_0_0
   ```

6. Optional polygonization of the 2.5 m probability GeoTIFF with `ftw-fbp` (`BoundaryVote` + `coarsen`):
   ```sh
   uv run ftw-openeo polygonize -i out/cdse_test/openEO.tif -o out/cdse_test/fields.parquet
   ```

7. Public UDP publication is gated behind explicit authorization flags:
   ```sh
   uv run ftw-openeo publish-udp --public --confirm-public
   ```

## Documentation

- [Architecture & CDSE Platform Findings](docs/architecture.md)
- [Independent Publication on CDSE Algorithm Plaza](docs/algorithm-plaza.md)
- Generated UDP definition: [`udps/ftw_2e.json`](udps/ftw_2e.json)

## Development

```sh
uv run pytest --cov=src/ftw_openeo tests/
uv run ruff check src tests
uv run ty check src tests
```

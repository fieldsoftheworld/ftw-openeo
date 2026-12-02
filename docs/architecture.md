# Architecture & CDSE Platform Findings

All platform conclusions below were verified directly against `https://openeo.dataspace.copernicus.eu/openeo/1.2/`, `https://stac.dataspace.copernicus.eu/v1/collections/sentinel-2-global-mosaics`, `Open-EO/openeo-geopyspark-driver`, `Open-EO/openeo-geotrellis-extensions`, `fieldsoftheworld/ftw-global-data-catalog`, and the live published 2024 FTW COG (`32UPU_0_0.tif`).

## 1. Accessing CDSE Quarterly Sentinel-2 Mosaics (`load_stac` Required)

CDSE's native `load_collection` catalog exposes `SENTINEL1_GLOBAL_MOSAICS`, `LANDSAT_BIMONTHLY_MOSAIC`, `SENTINEL2_L1C`, and `SENTINEL2_L2A`, **not** Sentinel-2 Global Mosaics.

Quarterly Sentinel-2 cloudless mosaics (`S2MSI_L3__MCQ`) are accessed natively via `load_stac`:
- **STAC collection URL**: `https://stac.dataspace.copernicus.eu/v1/collections/sentinel-2-global-mosaics`
- **Available full years**: `2017`–`2025` (Q1–Q4; `2026` currently has Q1–Q3).
- **Item timestamps**: `YYYY-01-01T00:00:00Z`, `YYYY-04-01T00:00:00Z`, `YYYY-07-01T00:00:00Z`, `YYYY-10-01T00:00:00Z`.
- **Bands & dtype**: `B04`, `B03`, `B02`, `B08` at 10 m UTM, `int16`, `nodata=-32768`, no `raster:scale` scaling (`NO_SCALING` mode in `openeogeotrellis/stac/asset_table.py`).
- **Year parameterization in the UDP**: `text_concat([year, "-01-01"])` + `date_shift(1, "year")` + `array_create` constructs the exact left-closed, right-open interval `[YYYY-01-01, (YYYY+1)-01-01)` cleanly in openEO.
- **16-channel contract**: Inside the UDF, `t` timestamps are mapped to quarters `Q1`–`Q4` by month (`(month - 1) // 3`) and bands are reordered to `B04, B03, B02, B08` (channel `4 * q + b`). Any missing quarter raises immediately rather than shifting channels silently.

## 2. Production Numerics Verified from Source & Published COGs

Verified against `ftw-global-data-catalog/pipeline/inference/{predict.py,nodata.py,run.py}` and the GDAL metadata of live published 2024 COG `32UPU_0_0.tif`:
- **Model**: `ftw-q-unet-efb3.onnx` (`fieldsoftheworld/ftw-q`, revision `fc182b29879d5bcf20dc4e28cb758731817fbf3f`, SHA-256 `d14285f91870a79833aac3529650f385afec605ed415acdf2227a02a0a88d036`, 51,037,786 bytes).
- **Tensor contract**: `input` float32 `[b, 16, 32*h32, 32*w32]` -> `logits` float32 `[b, 3, 32*h32, 32*w32]` (0=background, 1=field, 2=boundary).
- **Nodata fill**: `window31` (`window=31`, `min_valid=0.30`, borders invalid -> same-quarter local mean -> other-quarters mean -> tile-quarter-band lower median -> int16 round/clamp). Implemented in pure NumPy + `scipy.ndimage.uniform_filter` (matching PyTorch `F.avg_pool2d(..., count_include_pad=True)`).
- **Normalization**: divide by `3000.0` (float32).
- **Upsampling**: 4× bilinear with `align_corners=False` (`src = (dst + 0.5) / 4 - 0.5`, clamped to `[0, size - 1]`), implemented via separable pure-NumPy interpolation with zero PyTorch dependency.
- **Patch inference & blending**: `1536 × 1536` px at 2.5 m (`384 × 384` at 10 m), `50%` overlap (stride `768` px at 2.5 m = `192` px at 10 m), symmetric 2D Hann window (`periodic=False`, clamped at `1e-3`), softmax channels `[1, 2]` (`field`, `boundary`).
- **Quantization**: `uint8 = round(clamp(p, 0, 1) * 255)` (no nodata).
- **Measured parity & cost**:
  - Local CPU vs published 2024 H100 COG (`32UPU_0_0`, 768×768 = 589,824 pixels, `field_mean=0.530`): **100.0000% of pixels within 1/255** (99.82% field / 99.93% boundary exact bit match; mean abs diff 0.0018/255).
  - Live CDSE openEO batch execution (`j-2612020021164180bc041a93936bf4e6`, `ftw_2e` UDP with `size=1536, overlap=768`) vs published 2024 H100 COG (`32UPU_0_0`, 768×768 core): **100.0000% within 1/255** (field: `max=1/255`, `mean=0.00176/255`, `exact=99.824%`, `r=0.99999992`; boundary: `max=1/255`, `mean=0.00067/255`, `exact=99.933%`, `r=0.99999996`; peak pod RAM `6.93 GB`, Spark shuffle `1.81 GB` — 46% lower than `size=768`, 0 stage failures).
  - Cost scaling on CDSE: 3,318 ha (5.76 × 5.76 km) = `19–24 credits` (`0.0057–0.0072 credits/ha`); 40,000 ha (20 × 20 km, 2025, `j-261201220301416d9c3cd7e425471422`) = `86 credits` (`0.00215 credits/ha`, 0 stage failures).

## 3. Resolution Changes (10 m -> 2.5 m) & Seamless Distributed Hann Blending

Two backend implementation constraints in `openeo-geopyspark-driver` dictate the process graph design:

1. **Resolution changes inside `Python` (3.11) UDFs are not supported by GeoPySpark metadata**:
   - In `openeogeotrellis/geopysparkdatacube.py`, `apply_tiles_spatiotemporal` and `apply_tiles` for the `Python` 3.11 runtime preserve the input `tile_layout.tileCols`/`tileRows` verbatim. Only legacy `Python-Jep` (stuck on Python 3.8 / NumPy 1.22) updates tile resolution from `apply_metadata`.
   - Built-in `predict_onnx` (`org.openeo.geotrellis.onnx`) retiles with zero overlap and supports neither `window31`, 4× bilinear upsampling, temporal channel stacking, nor Hann blending.
   - **Solution**: Run `resample_spatial(resolution=2.5, method="near", align="upper-left")` before `apply_neighborhood`. Nearest-neighbor 4× replication preserves exact 10 m DNs with zero interpolation blur or nodata bleeding while setting the output GeoTrellis `LayoutDefinition` to exact 2.5 m. Inside the UDF, slice `::4` to recover the exact 10 m array, run `window31` + `/3000` + exact 4× bilinear `align_corners=False` + ONNX + Hann blending, and emit the exact 2.5 m `(2, H, W)` output.

2. **Seamless distributed Hann blending across Spark workers**:
   - `apply_neighborhood` crops and discards the `overlap` region (`OpenEOProcesses.remove_overlap`) rather than blending across adjacent Spark tiles.
   - At patch size $P = 1536$ px and 50% overlap (stride $S = 768$ px at 2.5 m), every pixel inside a core cell $[kS, (k+1)S)$ is covered by patches starting at $(k-1)S$ and $kS$, whose total spatial support is $[(k-1)S, (k+2)S)$ — i.e., **core `size = 1536 px` (`2 × S`, 4 core cells) and `overlap = 768 px` per side** (buffered window $3072 \times 3072$ px at 2.5 m = $768 \times 768$ px at 10 m, cutting Spark shuffle duplication from 9× to 4× and ONNX passes per core cell from 4 to 2.25 vs `size = 768`).
   - Every Spark worker evaluates the exact 3×3 grid of 1536×1536 patches covering its core and Hann-blends them identically; adjacent workers evaluate the exact same boundary patches on identical input pixels, producing **bit-for-bit seamless** outputs across tile edges (`test_distributed_neighborhood_hann_blending_is_seamless`).
   - Because `apply_tiles_spatiotemporal` tags 3D UDF outputs with a dummy `2020-01-01` `SpaceTimeKey` so `remove_overlap` succeeds, `reduce_dimension(dimension="t", reducer="first")` immediately converts the cube to a 2D spatial raster.
   - Finally, `convert_data_type(data_type="uint8raw")` maps to GeoTrellis `UByteCellType` (no nodata value, full `0..255` range). Standard `"uint8"` (`UByteConstantNoDataCellType`) treats `0` as NoData and would corrupt zero-probability pixels.

## 4. CPU vs GPU, Memory Limits, Dependencies & Caching

- **CPU-only execution on CDSE**: Live `GET /openeo/1.2/processing_parameters` and `openeogeotrellis/deploy/sparkapplication_template.yaml.j2` expose CPU/RAM Spark options only (no GPU allocation on `os_creodias_openeo_k8s:prod`). CPU FP32 ONNX Runtime matches H100 (`use_tf32=0`) within 1/255 (~0.75 s per 1536×1536 patch at 4 threads).
- **Worker memory budget**: Measured peak executor memory on CDSE (`j-2612012149224785b2f37dead960483c`) was `6.47 GB` total pod RAM (~1.8 GB ONNX batch-1 pass + JVM + Spark shuffle/tile buffers). PySpark's `python-memory` maps to Linux `RLIMIT_AS` (virtual address space), which causes false `_ArrayMemoryError` failures under ONNX Runtime + glibc virtual arenas even at `"5G"`. The UDP therefore sets `default_job_options` to `executor-memory: "2G"`, `executor-memoryOverhead: "6G"`, `python-memory: "disable"`, `executor-cores: 2`, `task-cpus: 1`, `max-executors: 20` (8 GB real Kubernetes cgroup RAM; CDSE maps `executor-cores` to pod `coreRequest` while keeping `spark.executor.cores=1`, so `task-cpus` must stay `1` while ONNX Runtime uses `intra_op_threads=2`).
- **Dependency installation**: CDSE Python 3.11 workers preinstall `numpy 2.3.3`, `scipy 1.16.2`, `xarray 2024.7.0`, `pandas 2.3.3`, `rasterio 1.3.11`, `shapely 2.1.2`. The UDF declares `"onnxruntime==1.30.0"` via PEP 723 inline script metadata (`# /// script`), which CDSE auto-installs into `udf-py-deps.zip` for inline graphs and **HTTPS URL UDP namespaces** (`https://raw.githubusercontent.com/...`), and falls back to SHA-256-verified PyPI wheels extracted once per pod to `/tmp/ftw_openeo_pydeps/` when invoked via `namespace="u:<user_id>"` (where CDSE's `collect_udfs` skips PEP 723 scanning).
- **Model caching**: Workers check `SparkFiles` / local CWD (when `--stage-model-file` / `udf-dependency-files` is used), otherwise download once per executor pod to `/tmp/ftw_openeo_models/<sha256>.onnx` with atomic rename and SHA-256 verification, and cache `ort.InferenceSession` in a module-level dict across tiles.

## 5. Optional Polygonization (`ftw-fbp` / `BoundaryVote`)

`ftw-openeo polygonize` runs post-raster over the 2.5 m probability GeoTIFFs returned by CDSE using `ftw-fbp==0.2.1` (`BoundaryVote` with `prob10-holes100-v1` or `ftw-2e` and bounded `fill_holes_indexed`, Python >= 3.11), 4-connected polygonization via `contourrs==0.8.6` (Python >= 3.12, falling back to identical 4-connected `rasterio.features.shapes` on Python 3.11), and coverage-preserving 5 m simplification via `coarsen==0.5.0` (`raster_pixel_size=2.5`, Python >= 3.10). Running polygonization post-raster avoids cross-tile parcel splitting across Spark workers (production `outlines.py` uses 20.5 km windows with 512 px halos and tile-ownership arbitration).

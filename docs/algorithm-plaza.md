# Publishing Independently on CDSE openEO Algorithm Plaza

Taylor Geospatial can publish FTW models independently on CDSE Algorithm Plaza using standard openEO User-Defined Processes (UDPs) — no VITO partnership or custom backend deployment is required.

> **Safety policy**: Keep both the CDSE UDP and the Algorithm Plaza listing **Private** until end-to-end CDSE execution and numerical parity against published FTW rasters are verified and public release is explicitly authorized.

## Prerequisites

1. A CDSE account linked to the **Taylor Geospatial** organization in your [CDSE Profile](https://dataspace.copernicus.eu/) (*Linked Organization*).
2. Local `ftw-openeo` environment (`uv sync`) and validated UDP definition (`udps/ftw_2e.json`).

## Step 1: Authenticate & Get Your OpenEO Namespace

```sh
uv run ftw-openeo whoami
```

On first run this completes the CDSE OIDC login (browser/device code) and caches a refresh token locally. It prints:

```json
{
  "user_id": "<your-cdse-user-id>",
  "namespace": "u:<your-cdse-user-id>"
}
```

Record the `namespace` value (`u:<your-cdse-user-id>`).

## Step 2: Store the UDP on CDSE (Private First)

Store the parameterized UDP under your CDSE account as **private** (`public=False` is the default):

```sh
uv run ftw-openeo publish-udp
```

This issues `PUT /openeo/1.2/process_graphs/ftw_2e` with the full UDP spec from `build_udp_spec()` (including `default_job_options` for worker memory and `task-cpus`).

> Note: openEO `process_graph_id` must match `^\w+$` (CDSE rejects hyphens such as `ftw-2e` with HTTP 400 `InvalidId`). Use `ftw_2e` for the openEO UDP ID / Step 7 *Service name*, and `ftw-2e` / `Fields of the World (FTW-2E)` for the Step 2 catalog display title.

Test the stored UDP end-to-end on a small AOI inside `32UPU_0_0` and verify parity against the published 2024 FTW COG:

```sh
uv run ftw-openeo test-cdse \
  --udp-id ftw_2e \
  --bbox 653760 5384640 655680 5386560 --crs 32632 \
  --year 2024 \
  -o out/udp_test \
  --compare-tile 32UPU_0_0
```

## Step 3: Link Your Algorithm Plaza Service to the UDP

In the CDSE **Algorithm Plaza Dashboard -> Services -> OpenEO Settings**, the portal takes a single **`UDP URL`** field (`meta_udp_url`).

**Recommended `UDP URL` (zero-config Web Editor & Python execution):**

```text
https://raw.githubusercontent.com/fieldsoftheworld/ftw-openeo/main/udps/ftw_2e.json
```

(or pinned to an immutable release tag / commit SHA on `fieldsoftheworld/ftw-openeo`).

Why the GitHub raw URL instead of `https://openeo.dataspace.copernicus.eu/openeo/1.2/processes/u:<user_id>/ftw_2e`:
- CDSE's `PUT /process_graphs/{id}` drops `default_job_options`, so callers using the CDSE-stored URL without custom `job_options` inherit CDSE's default `python-memory: 2048m` and OOM during 1536×1536 inference.
- CDSE's `_get_process_definition_from_url()` **preserves `default_job_options`** (`executor-memory: "2G"`, `executor-memoryOverhead: "6G"`, `python-memory: "disable"`, `executor-cores: 2`, `task-cpus: 1`) and expands PEP 723 `# /// script` (`onnxruntime==1.30.0`) automatically when `namespace` / `UDP URL` is an HTTPS JSON URL.
- The UDF also includes a SHA-256-verified PyPI wheel fallback so direct `namespace="u:<user_id>"` calls still work when memory job options are passed.

Fill in the catalog metadata sections on **General Settings**:

- **Service name**: `Fields of the World (FTW) – Agricultural Field Boundary Delineation`
- **Parameters**:
  - `spatial_extent` (required, `bounding-box | geojson`): Bounding box or GeoJSON geometry defining the area of interest (any valid CRS; defaults to `EPSG:4326`).
  - `year` (optional `integer`, `2017`–`2025`, default `2025`): Calendar year of the four stacked quarterly CDSE Sentinel-2 cloudless mosaics.
- **Results**: 2-band 2.5 m Cloud Optimized GeoTIFF (`uint8`, no nodata): `field` and `boundary` (divide by 255 for probabilities in `[0, 1]`).
- **Usage example (Python)**:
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
- **Visibility**: Keep **Private** while testing in the openEO Web Editor via the service's *Access Service* / *Execute in Web Editor* button.

## Step 4: Public Release (Only After Explicit Authorization)

1. Commit and push `udps/ftw_2e.json` to `fieldsoftheworld/ftw-openeo` so the raw GitHub `UDP URL` serves HTTP 200.
2. Optionally publish the CDSE-stored UDP publicly too:
   ```sh
   uv run ftw-openeo publish-udp --public --confirm-public
   ```
   Verify the returned `links` contains `"rel": "canonical"` pointing to `https://openeo.dataspace.copernicus.eu/openeo/1.2/processes/u:<user_id>/ftw_2e`.
3. In Algorithm Plaza **OpenEO Settings**, enter the `UDP URL` and click **UPDATE SERVICE**; then in **General Settings**, switch **Publish Status** from **Private** to **Public** and save.

## Updating or Releasing Future Models

- **In-place bugfix (same contract)**: Update code, regenerate `udps/ftw_2e.json`, re-run parity tests, and re-run `ftw-openeo publish-udp` (updating `ftw_2e` in place; no Algorithm Plaza relinking needed).
- **New model architecture or checkpoint**: Register a new immutable `ModelSpec` in `src/ftw_openeo/registry.py` with a new versioned `udp_id` (e.g., `ftw_3e`), validate, test parity, and publish alongside `ftw_2e` so existing user workflows remain reproducible.

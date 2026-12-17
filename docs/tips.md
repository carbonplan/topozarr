# Tips and caveats

This page collects input requirements, performance settings, and a few problems you may run into on large or remote writes.

## Input requirements

`create_pyramid` checks these when it builds the plan, so a bad input should fail
before anything is written:

- **`method`** must be one of `mean`, `max`, `min`, `sum`, `nearest`, `mode`.
  `as_datatree` does not support `mode`.
- **Spatial coordinates must be 1-D** and uniformly spaced. Curvilinear grids
  (a 2-D `lat(y, x)` / `lon(y, x)`) are rejected, because each level is described
  by [one affine transform](geozarr.md#spatial). Coordinates rounded to `float32`
  are fine; Gaussian latitudes are not.
- **No-data values** come from `_FillValue`, or `missing_value` if there is no
  `_FillValue`. Two different values are rejected: replace one in the data first.
- **Other dimensions** (`time`, `band`, ...) can be any number. Only Y and X
  are coarsened.
- **Scaled integers** (stored as integers with a `scale_factor` / `add_offset`)
  are written as integers, even if you opened them as floats.

If you need a different grid, reproject or regrid first, then pass the result to `create_pyramid` (see the [regridding example](examples/regrid.md)).

??? note "Scaled and masked integer details"

    CF calls these packed variables. Xarray decodes them to floats on open,
    which can make them 4x larger, so they are converted back to their stored
    integer dtype one tile at a time as they are written. Opening them with
    `mask_and_scale=False` keeps them as integers from the start, which also
    reads less memory per tile.

    Three cases are written as floats, with NaN as the missing value on every
    level: scaled integers without a `_FillValue`, `_Unsigned` variables, and
    integers that only have a `_FillValue` (for example, WorldCover `uint8`).
    Open these with `mask_and_scale=False` to keep the integer dtype, except
    `_Unsigned` variables: their raw values have the wrong sign, so every
    method but `nearest` rejects them.

## Progress and memory

Pass `progress=True` to show a [tqdm](https://tqdm.github.io/) progress bar as regions are written (requires `tqdm`):

```python
pyramid.write("pyramid.zarr", progress=True)
```

`write` sizes its thread pool from the CPU count and available memory. Pass `max_workers` to override it. To shrink the level `0` tiles, lower `max_region_bytes` (default 256 MB). Peak memory is roughly `max_workers * 5 * max_region_bytes`, plus up to `2 * max_region_bytes` for the [level held in memory](design.md#write-path).

See [How it works](design.md#write-path) for how tiles are chosen.

## Planning a large write

Call `summary` before a big write to see what `write` will do without reading any data. It takes the same `levels`, `max_region_bytes`, and `max_workers` arguments:

```python
plan = pyramid.summary()
plan["levels"]["0"]["arrays"]["elevation"]  # shape, chunks, shards, objects, nbytes
max(v["est_peak_bytes"] for v in plan["levels"].values() if "est_peak_bytes" in v)
```

`objects` counts the stored objects per level (shards, or chunks when unsharded), so it flags a level that would write millions of small objects. `est_peak_bytes` helps size a machine before you launch one.

## Compression

`write` uses zarr's default codecs. To change them for one variable, set `compressors`, `filters`, or `serializer` on its entry in `pyramid.encoding`, for each level you want to change:

```python
from zarr.codecs import ZstdCodec

for path in pyramid.encoding:
    pyramid.encoding[path]["elevation"]["compressors"] = [ZstdCodec(level=5)]
```

## Dask distributed

`Pyramid.write` uses a local thread pool, not Dask. To write with a Dask cluster, call `pyramid.as_datatree()` and pass `pyramid.encoding` to `to_zarr` (see the [Dask example](examples/dask.md)). If `to_zarr` raises a `safe_chunks` error, pass `align_chunks=True`.

## Faster local writes

With the `zarrs` extra installed, `write` automatically uses the Rust [zarrs](https://github.com/zarrs/zarrs-python) codec pipeline for local stores. Remote stores don't use it until [zarrs-python#139](https://github.com/zarrs/zarrs-python/issues/139) is resolved. For those, `write` encodes whole shards itself and uploads them in the background.

To use `zarrs` for remote stores anyway, set it yourself. `write` leaves an explicitly configured pipeline alone, but it then waits for each upload to finish:

```python
import zarr
import zarrs

zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})
```

## Obstore timeouts

The default `obstore` timeouts (5 s to connect, 30 s total) can expire under heavy concurrency. The error shows up as a `GenericError` containing `"Connect, TimedOut"`. Raise the timeouts with `client_options`:

```python
store = ObjectStore(
    from_url(
        "s3://carbonplan-scratch/topozarr/air.zarr",
        region="us-west-2",
        client_options={"connect_timeout": "30s", "timeout": "120s"},
    )
)
```

If timeouts continue, pass a smaller `max_workers`. Each worker has at most 4 shard uploads in flight, so this also limits the number of uploads.

zarr's `async.concurrency` setting does not limit these uploads. It sets how many chunks zarr fetches at once within a single read, so raising it can speed up reads from a remote Zarr source:

```python
zarr.config.set({"async.concurrency": 128})
```

## Coming from ndpyramid

We built [`ndpyramid`](https://github.com/carbonplan/ndpyramid) for [`@carbonplan/maps`](https://github.com/carbonplan/maps), which requires data in Web Mercator (EPSG:3857) with square chunks that match slippy map tiles. [`zarr-layer`](https://zarr-layer.demo.carbonplan.org/) drops these requirements, so `topozarr` only coarsens the data and writes metadata.

| ndpyramid | topozarr |
| --- | --- |
| `pyramid_coarsen` | `create_pyramid(ds, levels=...)` |
| `pyramid_reproject` | No equivalent. Reproject first, then call `create_pyramid` |
| `pyramid_regrid` | No equivalent. Regrid first, then call `create_pyramid` |

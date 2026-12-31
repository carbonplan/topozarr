# Release notes

## Unreleased

### Added

- `Pyramid.round_to` rounds chosen float variables to a fixed step on chosen
  levels as they are written, so overviews compress better without a second
  pass. Every level is computed from unrounded data and the nodata mask is
  unchanged. See [Rounding overviews](usage.md#rounding-overviews).

### Fixed

- `proj:code` held a whole WKT string when the CRS was given as WKT or has no
  registered code, which the proj convention does not allow. It is now the code
  when there is one (`EPSG:32610` for UTM zone 10N given as WKT), and is left out
  otherwise. `proj:wkt2` is always written. Appending to an older store corrects it.
- A source variable's own `spatial:` and `proj:` attributes (from an earlier
  GeoZarr store, for example) were copied to every level. They override the level
  group's, so coarser levels declared the wrong pixel size. `create_pyramid` and
  `attach_geozarr_metadata` now drop them. Appending does not clean the arrays of
  an older store; rewrite it with `mode="w"`.
- `scale` in the `multiscales` layout could be in the wrong axis order
  (`[2, 2, 1]` for a `(time, y, x)` array) when the dataset's coordinates were
  created before its data. It now follows the array.
- Groups kept the attributes of other Zarr conventions but lost their entries in
  `zarr_conventions`. The entries now stay.

### Changed

- Stores now declare v1.0 of the multiscales, spatial and proj conventions, with
  the new `zarr-conventions.github.io` URLs. Appending to an older store updates
  its groups.
- `spatial:bbox` has `xmin` greater than `xmax` when a longitude/latitude grid
  crosses the antimeridian, as v1.0 of the spatial convention requires. Code that
  reads it as a plain minimum and maximum must handle this. Global 0-360 grids
  are unchanged.
- The root of a pyramid no longer has `spatial:transform` and `spatial:shape`,
  which v1.0 of the spatial convention forbids there. Each level still has
  them, in its group and in the `multiscales` layout. Code that reads
  `pyramid.attrs["spatial:transform"]` should read
  `pyramid.attrs["multiscales"]["layout"][0]["spatial:transform"]`. Flat datasets
  from `attach_geozarr_metadata` are unchanged.

## 0.4.4

### Fixed

- A float variable with a `_FillValue` attribute (such as a DEM with `-9999.0`)
  wrote a store that `xr.open_zarr` could not open. The attribute is now stored
  the way xarray stores it; the array's own `fill_value` is unchanged. To repair
  a store you already have, rewrite the attribute on each level:

    ```python
    from xarray.backends.zarr import FillValueCoder

    for level in range(levels):
        arr = zarr.open_array(store, path=f"{level}/elevation")
        arr.attrs["_FillValue"] = FillValueCoder.encode(-9999.0, arr.dtype)
    ```

    Until then, `append_dim` and `region` refuse the store and name this repair.

- `missing_value` now counts as no data when `_FillValue` is absent. Before, a
  file opened with `mask_and_scale=False` had the sentinel averaged into its
  coarser levels. If both are declared and differ, `create_pyramid` raises.
  A store built from such a file by 0.4.3 or earlier now refuses appends, because
  its coarser levels may be wrong: rebuild it with `mode="w"`.
- `_Unsigned` integers opened with `mask_and_scale=False` were coarsened with the
  wrong sign: 200 counted as -56. `create_pyramid` now raises for every method
  but `nearest`; open them with `mask_and_scale=True`.
- A `missing_value` of NaN or infinity no longer makes `zarr.json` invalid JSON,
  which browsers cannot read. It is stored as `_FillValue` instead.
- Sentinels are rounded to the variable's dtype, so `1e20` on `float32` data is
  masked when the store is opened.
- Global grids with `float32` coordinates (ERA5-Land, IMERG, CHIRPS, GEBCO) are
  no longer rejected as "not uniformly spaced". The pixel size is now measured
  from end to end rather than from the first step, which could put the far edge
  of such a grid many pixels off.
- A `_FillValue` the dtype cannot hold, and a coordinate that never changes, now
  raise in `create_pyramid`. The first used to raise from `write`, after
  `mode="w"` had already emptied an existing store.
- `append_dim` and `region` accept variables that have only the time dimension
  and are scaled or have a fill value. Xarray used to refuse them. 64-bit
  integers are still refused, because decoding them to floats would round them.
- `create_pyramid` and `recommend_encoding` no longer fail with a `zip()` error
  on one step of a larger array, such as `ds.isel(time=0)` of a store opened
  with `chunks=None`. A transposed store is now read by whole chunks too.
- Appending zero new steps raises an error that names the empty variable, instead
  of a `ZeroDivisionError`.
- `mode="w"` with only some `levels` now refuses to empty an existing Zarr v2
  store too. Before, it only protected v3 stores.

### Changed

- Icechunk 2.4.2 or later is now installed with `topozarr`, which does not import
  it. The minimum is there because zarr 3.4.2 with an older Icechunk (seen with
  2.0.6 and 2.3.1) hangs without an error when several threads write, as `write`
  does.

## 0.4.3

### Fixed

- Appending twice to a store with consolidated metadata overwrote the first
  append. `write` now ignores consolidated metadata and drops it; run
  `zarr.consolidate_metadata` again afterwards if you use it.
- `append_dim` and `region` keep the attributes of each level group, such as
  `coordinates` (#66), and the store's spelling of the CRS.
- `append_dim` and `region` now raise, before writing anything, where they used
  to leave wrong or unreadable data: times that do not fit the store's units,
  numbers that do not fit its integer dtype, a different CRS or x/y grid, and
  variables along the dimension that are missing from the store or, for an
  append, from the source.

### Changed

- An append that fails partway is undone, so it can be retried. Before, the
  store had to be rebuilt.
- Faster writes to object storage, with byte-identical output: 3.3 to 4.6x
  faster than 0.4.2 on S3 in our benchmarks. Shards are
  encoded whole and uploaded without blocking the worker, each worker reads
  its next tile while the previous tile uploads, and level metadata is
  written for all levels at once, each group's attributes in one write
  rather than one per key. Each worker has at most 4 uploads in flight.
- The first level above the tile pass that fits twice `max_region_bytes` is
  built in memory, and every coarser level is reduced from it, so none of those
  levels is read back from the store. `Pyramid.summary()` reports it as `ram_level`.
- On a source that is not dask-backed, coarser levels reuse the level-0 chunk
  wherever they still span a level-0 shard. Rasters whose sides are not a
  power of 2 got a slightly different chunk per level before, so their shards
  did not nest and the tile pass covered level 0 only. Pixel values are
  unchanged; only the chunk and shard layout of those levels differs.
- On a chunked source that is not dask-backed (for example a zarr or icechunk
  store opened with `chunks=None`), `chunks_per_shard` is no longer flexed
  down to fit the source chunk. The shard is a divisor or a multiple of the
  source chunk instead. With 512-px source chunks, level 0 goes from
  one 512² chunk per shard to 4×4 chunks of 768² per shard, so a store has
  about 16x fewer objects. Dask-backed sources are unchanged.

## 0.4.2

### Added

- `Pyramid.write` takes `append_dim` and `region` to add or replace steps along
  a non-spatial dimension (for example time) without rebuilding the store.
  Only the new steps are computed, on the store's own chunks and shards, and
  every level matches a full build. Both need `mode="a"`, and the request is
  checked against the store (dims, dtype, fill, packing, coordinates) before
  anything is written. `levels` cannot be combined with either.

### Changed

- Requires `topozarr-core==0.4.2`.

## 0.4.1

### Added

- `mode` coarsening method for categorical data. Each window keeps its most
  frequent value, skipping fill values, with ties going to the lowest value.
  Levels are chained like the other methods, so levels past the first can
  differ from the majority of the source cells; build an exact level in one
  step with `factors=[1, N]`. `as_datatree` raises for `mode`.

### Changed

- Requires `topozarr-core==0.4.1`.

## 0.4.0

### Fixed

- `Pyramid.write` raises on a dtype the kernel cannot coarsen (for example
  `float16`) before it touches the store. It used to fail on the first
  coarsened level, leaving level `0` and the root metadata behind.
- A failed tile now stops the write. Queued tiles used to run to completion
  before the error was raised.
- A float variable whose `_FillValue` sits in its encoding (any source opened
  with the default `mask_and_scale=True`) now uses NaN as its fill value on
  every level. Level `0` used to hold NaN under a declared fill of the
  encoding value while coarser levels held that value, and all-NaN level `0`
  shards were written instead of skipped.
- `block_reduce` raises `ValueError` on an array with a zero-length axis
  instead of panicking.
- `block_reduce` reads `fill_value` in the array's own dtype. A NaN fill on an
  integer array used to become 0 and mask real zeros, and `int64` fills past
  2^53 lost precision. A fill the dtype cannot hold now raises `ValueError`.
- `create_pyramid(levels=True)` raises instead of building one level.

### Added

- `int8`, `uint32`, and `uint64` variables can be coarsened. This also covers
  scaled integer sources stored in those dtypes, which packed correctly and
  then failed in the kernel.
- `topozarr_core.DTYPES` lists the dtypes the kernel accepts.

### Changed

- Integer `sum` and `mean` accumulate in integers, so `int64` and `uint64`
  results are exact past 2^53. Other results are unchanged.
- Edge tiles that are trimmed before the next reduction take the kernel's
  fast path (about 7x faster on an 8192 x 8192 `float32` block), and `pack`
  runs in parallel (about 2x).
- Requires `topozarr-core==0.4.0`.

### Removed

- `Pyramid.write(keep_levels_in_memory=...)`, deprecated and ignored since
  0.1.10.
- `topozarr.engine.copy_array`, and the `skipna`, `skip_empty`, and
  `max_workers` arguments of `topozarr.engine.downsample_level`. None were
  part of the documented API or used by `write`; `downsample_level` now
  requires an `executor`.

## 0.3.1

### Fixed

- Scaled integer input (CF packed data) opened lazily with `chunks=None` no
  longer loads each variable whole as float64 in `create_pyramid`. `Pyramid.write`
  now converts each tile back to its stored integer dtype as it is read, so
  memory stays bounded by the tile size. The written store is unchanged.

### Changed

- For scaled integer variables over X or Y, `pyramid.source` now holds the
  decoded floats and `pyramid.level_templates[0]` holds a placeholder with
  the stored dtype. The new `Pyramid.packing` field holds the scale, offset,
  fill, and dtype for each of them. `Pyramid.summary()` and the default
  worker count size those tiles from the float read plus the integer copy.
- Requires `topozarr-core==0.3.1`, which adds the `pack` kernel used to
  convert each tile.

## 0.3.0

### Added

- `Pyramid.summary()` is a dry run of `write`. It reports per-level array
  shapes, chunks, shards, stored object counts, and uncompressed bytes, plus
  the tile pass level `tile_k`, worker counts, region shapes, and estimated
  peak memory. It reads no data, and `write` now plans from it.

### Fixed

- `create_pyramid` accepts spatial variables with more than four dimensions
  ([#58](https://github.com/carbonplan/topozarr/issues/58)).
- `Pyramid.write` now applies `compressors`, `filters`, and `serializer` set
  in `pyramid.encoding`. It used to silently drop them and use zarr's
  defaults; only the `as_datatree().to_zarr()` path honored them.

## 0.2.2


### Changed

- Each level group now carries its own `spatial:transform` and
  `spatial:shape` (matching its `multiscales` layout entry), along with
  `proj:code`, `proj:wkt2`, `spatial:dimensions` and `spatial:registration`.
  Readers can place any level without going back to the root.
- GeoZarr attrs already on the input (`proj:*`, `spatial:*`, `multiscales`,
  `zarr_conventions`, `zarr-layer`), e.g. from a prior GeoZarr ETL, are
  dropped and rebuilt, so they no longer leak stale values onto every level.
  The same goes for a level kept from the store with `write(mode="a")`.

## 0.2.1

### Changed

- `Pyramid.write` raises when there is nothing to write (`levels=[]`, or a
  `levels="auto"` plan that resolves to only level 0 and isn't asked to write
  it). It used to return quietly after rewriting the root metadata, dropping
  the store's existing overviews from `multiscales`.
- `write(mode="a")` raises if the store already lists a level the pyramid
  doesn't have, or one built with a different resampling method or shape.
  Use matching `create_pyramid` settings, or `mode="w"` to rebuild. Adding
  levels on top of an existing pyramid still works.

## 0.2.0

### Changed

- Integer `mean` rounds half to even (numpy's `rint`) instead of truncating,
  so a window averaging 5.75 gives 6, not 5. Existing integer stores differ by
  up to one unit; don't append new levels (`mode="a"`) to a store written by
  an older version.
- Scaled integer input (CF packed data: `scale_factor` / `add_offset` with a
  `_FillValue`) is written in its stored integer dtype, whether you opened it
  as floats or with `mask_and_scale=False`. `as_datatree` returns it as
  integers too.
- Shards along non-spatial dimensions (like `time`) line up with the source
  chunks on every level. Coarser levels used to divide those sizes by the
  level factor too, or skip the alignment.

### Added

- `create_pyramid(levels="auto", min_dim=256)` picks the level count from the
  raster size.

### Fixed

- The integer `_FillValue` of scaled data is no longer used as the missing
  marker on decoded floats, which dropped real values that decoded to it.
- Levels kept during a partial rewrite (`mode="a"`) now get the proj attrs
  too.

## 0.1.11

### Fixed

- Each level group now carries the proj attrs, so level arrays inherit the
  CRS (#46).

## 0.1.10

### Performance

- `write` produces the lower levels from shared level-0 tiles in memory
  instead of re-reading them from the store.
- `block_reduce` has a faster path for C-contiguous input.
- New `zarrs` extra: when installed, `Pyramid.write` uses the zarrs codec
  pipeline for local stores.

### Deprecated

- `write(keep_levels_in_memory=...)` is ignored and warns.

## 0.1.8

### Fixed

- `write` no longer drops variables over exactly one spatial dim. A variable
  like `profile(time, x)` is legal input and appears in every level template,
  but only variables carrying *both* spatial dims were computed. Above level 0
  the template placeholder was written verbatim: all-NaN data, float-promoted
  off the source dtype, with level 0 correct — silent wrong data, easy to miss.
  Such variables are now coarsened along whichever spatial dim they carry,
  matching `as_datatree()`, and get a chunk/shard recommendation at every level.

  `recommend_encoding` covers them on the flat path too, so a partly-spatial
  variable is now sized along its spatial dim instead of falling through to
  xarray's defaults. Non-numeric variables over a spatial dim (string labels,
  datetimes), which neither path can reduce, are rejected at plan time.

- `create_pyramid` now validates `method` when the plan is built instead of
  letting the Rust kernel reject it on the first *coarsened* level — by which
  point level 0 was already written to the store. `Pyramid.write` re-checks,
  so editing `pyramid.method` after planning is caught too, and a rejected
  write leaves the store untouched.

  The valid set comes from the installed kernel (`topozarr_core.METHODS`, new
  in core 0.1.7), not from a second list on the Python side. That is the check
  [#26](https://github.com/carbonplan/topozarr/issues/26) called for: a
  `topozarr` advertising a method its linked `topozarr-core` does not
  implement now fails at plan time.

- `as_datatree()` now matches `write()` value for value. `xarray.coarsen` knows
  nothing of `_FillValue`, so the Dask path averaged the sentinel in as data —
  silently wrong for masked rasters, with nothing in the output to hint at it.
  It also promoted integers to float, which left `pyramid.encoding` (sized from
  the source itemsize) mis-sized for the data being written through it. Levels
  are now coarsened on an `f8` promotion with the fill masked to NaN, then
  refilled, clipped and cast back to the source dtype. The clip matters for an
  integer `sum`: the kernel saturates an out-of-range accumulator where a bare
  numpy cast wraps.

  An `f8` source is the one remaining divergence — under 1 ULP on `mean`/`sum`,
  from window summation order. A method with no `xarray.coarsen` equivalent now
  raises `NotImplementedError` instead of `AttributeError`.

- `create_pyramid` rejects datasets whose spatial coordinates are 2-D
  (curvilinear grids, e.g. `lat(y, x)`). They were never coarsened: the level
  templates left them at native resolution, which surfaced as an opaque
  xarray `conflicting sizes for dimension` error, and `as_datatree` silently
  corner-strided them into a mis-registered grid. The error now names the
  coordinates and points at `ds.drop_vars`.

- Chunk/shard recommendations now line up with Dask writes.
  `ds.to_zarr(encoding=recommend_encoding(ds))` — the snippet in the README, the
  docs and the docstring — raised `safe_chunks` errors for most dask sources.
  xarray requires the zarr write unit (the shard, when sharding is on) to
  *divide* the dask block, and the candidate shards admitted multiples of the
  source chunk as well as divisors; every multiple fails, and restricting to
  divisors alone left nothing, since the 128-element chunk floor rejects them.

  `chunks_per_shard` is now an upper bound, flexed down per spatial dimension to
  the largest power of 2 whose shard divides the source chunk. A multiple is
  used only when no divisor works at any of them.

  This extends to pyramids: levels above 0 have no source chunking to sniff, so
  it is derived from the level-0 blocks and the cumulative factor. A
  `DataTree.to_zarr` of a dask source now writes unaided while the coarsened
  blocks stay above roughly half the ideal chunk size.

  `pyramid.encoding` therefore moves for chunked sources at every level.
  Unchunked sources are byte-identical, encoding and data alike.

## 0.1.6

### Added

- `recommend_encoding(ds, x_dim=..., y_dim=...)` returns the chunk/shard
  encoding for a single-resolution (flat) dataset — the same heuristic
  `create_pyramid` applies per level, previously reachable only as
  `pyramid.encoding`. Pair it with `attach_geozarr_metadata` and pass the
  result to `ds.to_zarr(..., encoding=...)`. No CRS required; it covers
  variables with both spatial dims and leaves the rest to xarray's defaults.
  `create_pyramid` now builds its per-level encoding through the same
  function, so pyramid output is unchanged.

  Dask-backed datasets write unaided as of the `safe_chunks` fix above.

## 0.1.5

- Chunking/sharding heuristics now take into account the non-spatial dimensions
  (`time`, `band`, ...). If there is available 'space', then shards can include
  more chunks-per-shard for non-spatial dims. You can still specify your own encoding by editing
  `pyramid.encoding` before writing.

- Removed the experimental `io="rust"` write path (`Pyramid.write(..., io="rust")`) and the
  `RustWriter` class in `topozarr-core`. It wrote regions through the `zarrs` crate
  instead of zarr-python for **roughly** a 25% gain on S3, which did not justify carrying a
  second write path, a store-URL translation layer, and four heavy Rust dependencies.
  All writes now go through zarr-python or Icechunk. `topozarr-core` continues to provide the
  `block_reduce` coarsening kernel, which is unaffected.

## 0.1.4

### Fixed

- `topozarr` now pins `topozarr-core` exactly instead of `>=0.1.0,<0.2`. The
  old range let a resolver pair topozarr 0.1.3 with core 0.1.0/0.1.1, which
  predate the `nearest` kernel: the Python layer accepted `method="nearest"`
  and the Rust kernel then raised `ValueError` mid-write, after a pyramid had
  started. Reported in [#26](https://github.com/carbonplan/topozarr/issues/26).

### Changed

- `topozarr` and `topozarr-core` are released in lockstep under the same
  version number from here on (core skips 0.1.3). A CI check keeps the pin and
  both core manifests in sync.

## 0.1.3

### Added

- `nearest` coarsening method, alongside `mean`/`max`/`min`/`sum`. Corner-picks
  the top-left cell of each window instead of aggregating, for categorical
  data (class codes, masks) where averaging invents values. Composable across
  levels like the other methods.

---

Versions prior to this point are not documented here — see the
[GitHub releases](https://github.com/carbonplan/topozarr/releases) and
[tags](https://github.com/carbonplan/topozarr/tags) for history.

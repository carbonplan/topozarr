# How it works

This page describes what `topozarr` does under the hood: how it plans a pyramid, how it writes one, and how each coarsening method combines cells.

## Plan, then write

[`create_pyramid`][topozarr.coarsen.create_pyramid] is lazy. It returns a
[`Pyramid`][topozarr.pyramid.Pyramid] plan and writes nothing.

<div class="tz-figure">
--8<-- "docs/assets/figures/plan-write.svg"
</div>

| Field | Holds |
|-------|-------|
| `source` | The level `0` dataset the data is read from |
| `level_templates` | One `xr.Dataset` per level |
| `factors` | Downsampling factor of each level, relative to level `0` |
| `encoding` | Chunk and shard sizes for each variable at each level |
| `fill_values` | Missing-value marker for each variable |
| `packing` | Scale, offset, fill, and stored dtype for scaled integer variables |
| `attrs` | Root metadata: [multiscales](https://github.com/zarr-conventions/multiscales), [proj](https://github.com/zarr-conventions/proj), [spatial](https://github.com/zarr-conventions/spatial) ([layout](geozarr.md)) |

There are two ways to turn the plan into data:

- **`Pyramid.write`** (default) uses a local thread pool and reads the source
  only once.
- **`Pyramid.as_datatree`** returns a lazy `xr.DataTree` built with
  `xarray.coarsen`, for use with Dask. You then call `to_zarr` with
  `pyramid.encoding`.

## Write path

`write` splits the source into level `0` tiles, each covering whole shards of
levels `0..k`. Each worker:

1. Writes its tile to level `0`. Scaled integer variables are converted back
   to their stored dtype (`topozarr_core.pack`) as the tile is read.
2. For each level `1..k`, reduces the previous level's block with the Rust
   kernel (`topozarr_core.block_reduce`), then writes the result.

This way, levels `0..k` are never read back from the store. Each tile is then
reduced further into its own part of a coarser level held in memory, and the
remaining levels are built from that one.

Each worker uploads its shards in the background, at most 4 at a time, so it
can read its next tile while the last one uploads. Unsharded arrays and custom
codec pipelines, such as `zarrs`, finish each upload before moving on.

<div class="tz-figure">
--8<-- "docs/assets/figures/write-path.svg"
</div>

??? note "How `k` is chosen"

    `k` is the deepest level whose tile still fits in `max_region_bytes` and
    leaves at least one tile per worker.

??? note "How levels above `k` are built"

    The first level above `k` that fits in twice `max_region_bytes` is held in
    memory and filled during the tile pass, then written to the store. Every
    coarser level is reduced from it. Any levels between `k` and the in-memory level are reduced from
    the level below, read back from the store.

    Some writes have no in-memory level: when no level is small enough, when
    tiles don't line up with its cells, or when `levels=[...]` leaves out
    level `0` or any level above `k`. Every level above `k` is then read back
    and reduced from the store. To see which level is used, check
    `pyramid.summary()["ram_level"]`.

## Coarsening methods

<div class="tz-figure">
--8<-- "docs/assets/figures/methods.svg"
</div>

| Method | Each output cell is | Use for |
|--------|---------------------|---------|
| `mean` (default) | Window mean. Integers round half to even | Continuous data |
| `max`, `min` | Window maximum or minimum | Peaks and extents |
| `sum` | Window sum | Counts and totals |
| `nearest` | Top-left cell of the window | Categorical data (class codes, masks) |
| `mode` | Most frequent value in the window | Categorical data, keeping the majority class |

- **Missing values:** NaN and `_FillValue` are skipped. A window with only
  missing values gives 0 for `sum` and the fill value (or NaN) for the other
  methods. `nearest` ignores both and copies the cell as is.
- **Ties:** when `mode` finds two or more values equally often, it keeps the
  lowest value, so the result does not depend on where cells sit.
- **Dtypes:** 8 to 64 bit signed and unsigned integers, `f32`, and `f64`
  (`topozarr_core.DTYPES`). `write` raises on anything else before it
  touches the store. Integers stay integers (unlike `xarray.coarsen`, which
  promotes them to float), and integer `sum` and `mean` are exact.
- **Shape:** matches `xarray.coarsen(boundary="trim")`, so partial windows at
  the trailing edges are dropped.

<div class="tz-figure">
--8<-- "docs/assets/figures/trim.svg"
</div>

!!! warning "Levels are built from the level before"

    Each level is coarsened from the previous level, not from the source. For
    `nearest` this is exact, and `max` and `min` give the same result as a
    single step. `mean` can drift where windows have missing values or
    integer results round. `mode` can pick a different class: it takes the
    mode of modes, which is not always the majority of the source cells.

    In this 4 x 4 example, `10` wins three of the four 2 x 2 windows, so the
    chained result is `10`. Over all 16 cells, `80` is the majority (7 cells
    against 6).

    ```
    10 10 10 10        10 10
    80 20 80 20   ->   10 80   ->   10   (single 4 x 4 step: 80)
    10 10 80 80
    80 20 80 80
    ```

    The first coarsened level is always exact. For an exact `mode` at a
    coarser level, build it in one step with `factors`, for example
    `factors=[1, 8]`. Levels from `mode` always hold real classes.

!!! warning "Classes grow into nodata"

    Missing cells are skipped, so a window keeps any valid value it has. One
    valid cell among 255 missing ones fills a whole cell at 16x. This affects
    coastlines and tile edges with `mode`, `mean`, `max`, and `min`. `nearest`
    copies the corner cell, missing or not, so it does not do this.

`mode` has no `xarray.coarsen` equivalent, so
[`as_datatree`](api.md#topozarr.pyramid.Pyramid.as_datatree) raises for it. Use
`write`.

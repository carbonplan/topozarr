# Usage

This page walks through the full workflow: build a pyramid from the Xarray `air_temperature` tutorial dataset, write it to a Zarr store, and open it back up.

```python exec="on" session="usage"
# hidden: render CarbonPlan-themed light and dark figures inline
import sys

import matplotlib

matplotlib.use("Agg")


sys.path.insert(0, "scripts")
from docs_plot import html_repr, render  # noqa: E402


# print here is markdown-exec's captured print, not the module's
def show(plot):
    print(render(plot))
```

## Load and assign a CRS

`create_pyramid` needs to know the dataset's coordinate reference system (CRS). [xproj](https://xproj.readthedocs.io) adds a `.proj` accessor for assigning one.

```python exec="on" source="above" session="usage" html="true"
import xarray as xr
import xproj  # noqa: F401

ds = xr.tutorial.open_dataset("air_temperature").drop_encoding()
ds = ds.proj.assign_crs(spatial_ref="EPSG:4326")
ds
print(html_repr(ds))  # markdown-exec: hide
```

## Plan and write

`create_pyramid` is lazy. It returns a plan and writes nothing until you call `write`. `levels` is the total number of levels. Level `0` is the original resolution, and each level after it is 2x coarser along each spatial dimension.

<div class="tz-figure">
--8<-- "docs/assets/figures/levels.svg"
</div>

```python exec="on" source="above" session="usage"
from topozarr import create_pyramid

pyramid = create_pyramid(
    ds,
    levels=3,
    x_dim="lon",
    y_dim="lat",
    method="mean",  # "mean" (default) | "max" | "min" | "sum" | "nearest" | "mode"
)
pyramid.write("pyramid.zarr")
```

For land cover, masks, or other class codes, use `method="nearest"` or `method="mode"` so that averaging doesn't invent new classes (see [Categorical data](examples/categorical.md)). `mode` builds each level from the one before, so coarse levels can differ from the source majority (see [Coarsening methods](design.md#coarsening-methods)).

## Rounding overviews

Overviews are for looking at, so they rarely need every bit of precision. Rounding a float variable to a fixed step before it is written makes it compress much better. `round_to` maps each variable to the levels to round and the step, in the variable's own units:

```python
pyramid = create_pyramid(ds, levels="auto")
pyramid.round_to["dem"] = {lvl: 0.5 for lvl in range(1, pyramid.levels)}  # level 0 stays lossless
pyramid.write("pyramid.zarr")
```

Each level is still computed from unrounded data, and nodata cells stay as they were. Power-of-two steps (`0.5`, `1/32`) compress better than decimal ones (`0.01`, `0.05`), because they leave trailing zero bits. On a large source, some levels may be built from the level above as it was stored, which would already be rounded. `write` raises before writing anything in that case; a larger `max_region_bytes` builds those levels in memory instead.

## Open as a DataTree

Each level is a child group that covers the same extent at half the resolution of the level before it:

```python exec="on" source="above" session="usage" html="true"
dt = xr.open_datatree("pyramid.zarr", engine="zarr", consolidated=False)
dt
print(html_repr(dt))  # markdown-exec: hide
```

```python exec="on" source="above" session="usage" html="true"
import matplotlib.pyplot as plt


def plot(mode):
    levels = ["0", str(len(dt.children) - 1)]  # finest and coarsest
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for ax, level in zip(axes, levels):
        im = dt[level].air.isel(time=0).plot(
            ax=ax, vmin=230, vmax=305, cmap=f"warm_{mode}", add_colorbar=False
        )
        ax.set_title(f"level {level}")
    fig.colorbar(im, ax=axes, label="air temperature [K]")
    return fig


show(plot)
```

Open the store in [zarr-layer](https://zarr-layer.demo.carbonplan.org/) to view it on a map.

## Choosing a store

`pyramid.write` accepts a local path, an Obstore store, or an Icechunk store. Obstore and Icechunk can write to either local disk or cloud object storage.

=== "Local path"

    ```python
    pyramid.write("pyramid.zarr")
    ```

=== "Icechunk"

    ```python
    import icechunk

    storage = icechunk.s3_storage(
        bucket="<your_bucket>", prefix="<your_prefix>", from_env=True
    )
    # local: storage = icechunk.local_filesystem_storage("pyramid.icechunk")
    repo = icechunk.Repository.create(storage)
    session = repo.writable_session("main")
    pyramid.write(session.store, mode="w")
    session.commit("write pyramid")
    ```

=== "Obstore"

    ```python
    from obstore.store import from_url
    from zarr.storage import ObjectStore

    store = ObjectStore(from_url("s3://<your_bucket>/air.zarr", region="us-west-2"))
    # local: store = ObjectStore(from_url("file:///absolute/path/to/air.zarr", mkdir=True))
    pyramid.write(store, mode="w")
    ```

## Appending and replacing time steps

A store that grows over time, such as a daily climate archive, doesn't need a full rebuild for each update. Plan a pyramid from only the new time steps and pass `append_dim`. Every level grows along that dimension, and only the new steps are computed. To overwrite steps already in the store, such as when final data replaces preliminary data, pass `region` instead.

<div class="tz-figure">
--8<-- "docs/assets/figures/append-region.svg"
</div>

Both need `mode="a"`:

```python exec="on" source="above" session="usage"
kw = dict(levels=3, x_dim="lon", y_dim="lat")
create_pyramid(ds.isel(time=slice(None, -8)), **kw).write("series.zarr")

# append the last 8 time steps
create_pyramid(ds.isel(time=slice(-8, None)), **kw).write(
    "series.zarr", mode="a", append_dim="time"
)

# rewrite the final time step in place
n = ds.sizes["time"]
create_pyramid(ds.isel(time=slice(-1, None)), **kw).write(
    "series.zarr", mode="a", region={"time": slice(n - 1, n)}
)
```

`write` checks the new data against the store and raises before writing anything if they don't match:

- **Levels and arrays:** the store must hold every level, and its arrays must match the new pyramid in everything except their length along the dimension. That includes the CRS and the x/y grid.
- **Variables:** an append must supply every variable that has the dimension. A `region` write can supply only some of them.
- **Coordinates:** appended values must all come after the stored ones. For `region`, the stored values must equal the source's.

The store keeps its own layout and attributes:

- **Shards:** coarse levels often have shards that span many time steps, so each write also rewrites the stored steps that share a shard with the new ones.
- **Steps per shard:** the first write sets this for good. A store started from a single time step gets one step per shard on every level, so it ends up with many small objects. Start with more steps, or set larger `shards` in `pyramid.encoding` before the first write (see [Custom chunks and shards](tuning.md#chunks-and-shards)).
- **Attributes:** level groups keep the attributes they have. New dataset attributes on the source are ignored there.
- **Consolidated metadata:** `write` drops it. If you use it, run `zarr.consolidate_metadata` again afterwards.

If a write fails:

- **Append:** `write` cuts the arrays back to their old length before raising, so you can retry it.
- **Region:** run it again. Until then, that range holds a mix of old and new values.
- **Killed process or unreachable store:** a plain Zarr store can be left with longer arrays and missing data. Rebuild it with `mode="w"`. With Icechunk, commit only after `write` returns.

!!! warning "Run one append or region write at a time"

    Two writes to the same plain Zarr store can rewrite the same shard, even
    for different time steps, and one of them loses its data.

The store also keeps the time units of its first write. A store started from a single midnight step is saved in whole days, so `write` refuses to append hourly steps to it. Set finer units on the source before the first write: `ds["time"].encoding["units"] = "hours since 1970-01-01"`. In the same way, non-spatial variables stored as integers only take values that fit that type.

## Single-resolution stores

Small datasets often don't need a pyramid. `zarr-layer` can render a single-resolution store as long as its chunks are sized for the web. `attach_geozarr_metadata` adds the GeoZarr attributes, and `recommend_encoding` returns the same chunking that `create_pyramid` uses for level `0`:

```python exec="on" source="above" session="usage"
from topozarr import attach_geozarr_metadata, recommend_encoding

flat = attach_geozarr_metadata(ds, x_dim="lon", y_dim="lat")
flat.to_zarr(
    "flat.zarr",
    zarr_format=3,
    consolidated=False,
    encoding=recommend_encoding(flat, x_dim="lon", y_dim="lat"),
)
```

## Visualization hints

`layer_hints` is optional. It embeds a default colormap and color range for [zarr-layer](https://zarr-layer.demo.carbonplan.org/) and has no effect on the data.

```python
from topozarr.metadata import ZarrLayerVarConfig

pyramid = create_pyramid(
    ds,
    levels=2,
    x_dim="lon",
    y_dim="lat",
    layer_hints={"air": ZarrLayerVarConfig(colormap="warm", clim=[230, 310])},
)
```

Next, see [Tuning](tuning.md) for level counts and chunk sizes, or the [examples](examples/categorical.md) for categorical data, regridding, hybrid Icechunk stores, and Dask.

```python exec="on" session="usage"
# hidden: remove the stores this page wrote
import shutil

for path in ["pyramid.zarr", "series.zarr", "flat.zarr"]:
    shutil.rmtree(path, ignore_errors=True)
```

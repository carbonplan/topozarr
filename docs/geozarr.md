# GeoZarr

[GeoZarr](https://github.com/zarr-developers/geozarr-spec) is built from three
[Zarr conventions](https://github.com/zarr-conventions). `topozarr` writes all
three as group attributes, and each one answers a single question about the
store. Together, they give a web map like `zarr-layer` what it needs to place
the data and pick a resolution without reading any coordinate arrays.

<div class="tz-figure">
--8<-- "docs/assets/figures/conventions.svg"
</div>

In the store, the root group describes the whole pyramid. Each level group
repeats `proj:code`, `proj:wkt2`, `spatial:dimensions`, `spatial:registration`,
and `zarr_conventions`, and carries its own `spatial:transform` and
`spatial:shape` from the layout. The figure shows only
the key attributes. The root also carries `proj:wkt2` and
`spatial:registration`. It has no `spatial:transform` or `spatial:shape`,
because those differ from level to level.

<div class="tz-figure">
--8<-- "docs/assets/figures/store-layout.svg"
</div>

## multiscales

Spec: [zarr-conventions/multiscales v1.0](https://zarr-conventions.github.io/multiscales/v1.0/)
{ .tz-spec }

The multiscales convention lists the levels in `layout`. Each entry after
`"0"` names the level it was `derived_from` (the previous one), the
`resampling_method`, and a `transform` whose `scale` is the ratio between
adjacent levels along each spatial dimension (`2` by default, or `4` for
`factors=[1, 4, 16]`). Each entry also carries its own `spatial:transform` and
`spatial:shape`, which give the absolute pixel size.

<div class="tz-figure">
--8<-- "docs/assets/figures/multiscales-layout.svg"
</div>

`scale` and `translation` cover every dimension of the array, in the array's
own order. For `[time, lat, lon]`, they are `[1, 2, 2]` and `[0, 0, 0]`. A layout
holds one `scale` per level, so if variables have different dimensions, it
follows the one with the most. `translation` is always zero because every level
shares the same corner origin in `spatial:transform`, as the spatial
convention recommends.

## proj

Spec: [zarr-conventions/proj v1.0](https://zarr-conventions.github.io/proj/v1.0/)
{ .tz-spec }

The proj convention sets the CRS with `proj:code` and `proj:wkt2`. A CRS with no
registered code, like HRRR's Lambert grid, gets `proj:wkt2` alone. It applies
only to a group's direct child arrays. Level arrays are grandchildren of the
root, so `topozarr` also tags each level group.

<div class="tz-figure">
--8<-- "docs/assets/figures/proj-inheritance.svg"
</div>

## spatial

Spec: [zarr-conventions/spatial v1.0](https://zarr-conventions.github.io/spatial/v1.0/)
{ .tz-spec }

The spatial convention maps array indices to coordinates. `spatial:transform`
is a six-number affine transform. Because each level gets only one transform,
this works only for 1-D, uniformly spaced coordinates.

<div class="tz-figure">
--8<-- "docs/assets/figures/spatial-transform.svg"
</div>

`spatial:dimensions` names the Y and X dimensions, in that order. Other
dimensions, like `time`, are left alone.

<div class="tz-figure">
--8<-- "docs/assets/figures/spatial-dimensions.svg"
</div>

`topozarr` always writes `spatial:registration: "pixel"`, which means cell
edges, not cell centers, line up with `spatial:bbox`.

`spatial:bbox` is `[xmin, ymin, xmax, ymax]`. When a longitude/latitude grid
crosses the antimeridian, `xmin` is greater than `xmax`, as in GeoJSON: a grid
from 170°E to 158°W gets `170` and `-158`. A global 0-360 grid keeps its own
longitudes.

from __future__ import annotations

import xarray as xr

from .metadata import (
    ZarrLayerVarConfig,
    create_geozarr_metadata,
    get_crs,
    replace_geozarr_attrs,
    strip_dataset_attrs,
)


def attach_geozarr_metadata(
    ds: xr.Dataset,
    *,
    x_dim: str = "x",
    y_dim: str = "y",
    crs: str | None = None,
    layer_hints: dict[str, ZarrLayerVarConfig] | None = None,
) -> xr.Dataset:
    """Return a copy of ``ds`` with geozarr convention attrs (proj + spatial).

    No multiscale pyramid is built; the dataset stays a flat group. Write it
    with ``ds.to_zarr(...)``. ``crs`` defaults to the dataset CRS (xproj).
    """
    if crs is None:
        crs = get_crs(ds)
    attrs = create_geozarr_metadata(ds, x_dim, y_dim, crs, layer_hints)
    out = strip_dataset_attrs(ds)
    out.attrs = replace_geozarr_attrs(ds.attrs, attrs, keep_hints=True)
    return out

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import xarray as xr

from .chunking import (
    DEFAULT_CHUNK_BYTES,
    DEFAULT_CHUNKS_PER_SHARD,
    ChunksPerShard,
    validate_chunks_per_shard,
)
from .metadata import (
    ZarrLayerVarConfig,
    _spatial_source_chunks,
    create_level_encoding,
    create_multiscale_metadata,
    get_crs,
    is_dask,
    recommend_encoding,
    strip_geozarr_attrs,
    validate_spatial_dims,
)
from .pyramid import CoarseningMethod, Packing, Pyramid, validate_method


def _level_source_chunks(
    src_chunks: dict[str, int] | None, factor: int, spatial: tuple[str, str]
) -> dict[str, int] | None:
    """Source chunk sizes as they appear at a level coarsened by ``factor``.

    ``xarray.coarsen`` divides each dask block by the factor, but only cleanly
    when the factor divides the block: 750 halves to 375 and then splits into
    (187, 94, 94, ...) rather than 187 across the board. An indivisible block
    therefore has no single coarsened size to snap to, and the level falls back
    to the plain heuristic. Non-spatial dims are not coarsened and pass through.
    """
    if src_chunks is None:
        return None
    if any(src_chunks[dim] % factor for dim in spatial):
        return {dim: c for dim, c in src_chunks.items() if dim not in spatial}
    return {
        dim: chunk // factor if dim in spatial else chunk
        for dim, chunk in src_chunks.items()
    }


def _l0_chunks(
    enc0: dict[str, Any], ds: xr.Dataset, spatial: tuple[str, str]
) -> dict[str, int]:
    """Level-0 chunk per spatial dim, where every data variable over it agrees."""
    sizes: dict[str, set[int]] = {dim: set() for dim in spatial}
    for name, e in enc0.items():
        if name not in ds.data_vars:
            continue
        for dim, c in zip(ds[name].dims, e["chunks"], strict=True):
            if dim in spatial:
                sizes[str(dim)].add(c)
    return {dim: s.pop() for dim, s in sizes.items() if len(s) == 1}


def _coarsen_coord(values: np.ndarray, factor: int) -> np.ndarray:
    """Mean of cell-center coordinates per window, trimming trailing partials."""
    n = len(values) // factor
    return values[: n * factor].reshape(n, factor).mean(axis=1)


def _coarsen_template(ds: xr.Dataset, x_dim: str, y_dim: str, step: int) -> xr.Dataset:
    """Coarsen the spatial dims of ``ds`` by ``step``: real coarsened coords,
    placeholder data.

    Any variable carrying at least one spatial dim becomes a zero-cost broadcast
    array of the right shape/dtype (filled in by ``Pyramid.write``), coarsened
    along whichever spatial dims it has; variables over neither spatial dim and
    non-spatial coords pass through unchanged.
    """
    spatial_dims = {x_dim, y_dim}

    coords = {}
    for name, coord in ds.coords.items():
        if coord.ndim == 1 and coord.dims[0] in spatial_dims:
            coords[name] = xr.DataArray(
                _coarsen_coord(coord.values, step), dims=coord.dims, attrs=coord.attrs
            )
        else:
            coords[name] = coord

    data_vars = {}
    for name, da in ds.data_vars.items():
        if spatial_dims & set(da.dims):
            shape = tuple(
                s // step if d in spatial_dims else s for d, s in zip(da.dims, da.shape)
            )
            placeholder = np.broadcast_to(np.zeros(1, dtype=da.dtype), shape)
            data_vars[name] = xr.DataArray(placeholder, dims=da.dims, attrs=da.attrs)
        else:
            data_vars[name] = da

    return xr.Dataset(data_vars, coords=coords, attrs=ds.attrs)


def build_level_templates(
    ds: xr.Dataset,
    factors: list[int],
    x_dim: str,
    y_dim: str,
) -> dict[int, xr.Dataset]:
    # Each level coarsens the prior one by the per-step ratio. Against reducing
    # from native: nearest composes exactly; max/min do with skipna; sum does
    # unless a signed integer saturates; mean can drift (missing data, integer
    # rounding); mode can pick a different class. Chaining keeps memory per
    # level bounded and the output independent of the tile pass depth.
    levels = [ds]
    for prev_factor, factor in zip(factors[:-1], factors[1:]):
        step = factor // prev_factor
        curr = levels[-1]
        if curr.sizes[x_dim] < step or curr.sizes[y_dim] < step:
            raise ValueError(
                f"cannot coarsen by step {step} (cumulative factor {factor}): "
                f"dimensions are {x_dim}={curr.sizes[x_dim]}, "
                f"{y_dim}={curr.sizes[y_dim]}; both must be >= {step} to coarsen further"
            )
        levels.append(_coarsen_template(curr, x_dim, y_dim, step))

    # zarr-multiscales: level 0 = highest resolution
    return dict(enumerate(levels))


def _resolve_factors(
    levels: int | Literal["auto"] | None,
    factors: list[int] | None,
    min_size: int,
    min_dim: int,
) -> list[int]:
    """Validate the levels/factors inputs and return cumulative downsample factors.

    Exactly one of ``levels`` / ``factors`` must be given. ``levels=N`` maps to
    powers of two ``[1, 2, 4, ..., 2**(N-1)]``. ``levels="auto"`` picks the
    largest N with ``min_size // 2**(N-1) >= min_dim`` (at least 1). An
    explicit ``factors`` list must start at 1, be strictly increasing, and have
    each entry integer-divide the next (whole per-step ratios).
    """
    if (levels is None) == (factors is None):
        raise ValueError("pass exactly one of 'levels' or 'factors'")

    if levels == "auto":
        if not isinstance(min_dim, int) or isinstance(min_dim, bool) or min_dim < 1:
            raise ValueError(f"min_dim must be a positive int, got {min_dim!r}")
        levels = 1
        while min_size // 2**levels >= min_dim:
            levels += 1

    if levels is not None:
        if not isinstance(levels, int) or isinstance(levels, bool) or levels < 1:
            raise ValueError(f"levels must be a positive int, got {levels!r}")
        return [2**i for i in range(levels)]

    assert factors is not None
    if not factors:
        raise ValueError("factors must be a non-empty list")
    if any(not isinstance(f, int) or isinstance(f, bool) or f < 1 for f in factors):
        raise ValueError(f"factors must be positive ints, got {factors!r}")
    if factors[0] != 1:
        raise ValueError(f"factors must start at 1, got {factors!r}")
    for prev, curr in zip(factors[:-1], factors[1:]):
        if curr <= prev:
            raise ValueError(f"factors must be strictly increasing, got {factors!r}")
        if curr % prev != 0:
            raise ValueError(
                f"each factor must be an integer multiple of the previous one, "
                f"got {factors!r} ({curr} not divisible by {prev})"
            )
    return list(factors)


def _packing(da: xr.DataArray) -> Packing | None:
    """CF packing to restore for a decoded variable, or None to pass it through.

    ``xr.open_*`` decodes ``scale_factor`` / ``add_offset`` packed integers to
    float (4x larger as f8). Packing restores the raw-input form so both ways
    of opening write the same store. Unpacked, trivially packed (scale 1,
    offset 0), or fill-less variables pass through, since NaN cannot be cast
    to an integer, as do ``_Unsigned`` variables (stored signed, decoded
    unsigned).
    """
    enc = da.encoding
    # native order: netCDF encodings can be big-endian (">i2")
    dtype = np.dtype(enc.get("dtype", da.dtype)).newbyteorder("=")
    fill = enc.get("_FillValue")
    scale = float(enc.get("scale_factor", 1.0))
    offset = float(enc.get("add_offset", 0.0))
    if (
        not np.issubdtype(da.dtype, np.floating)
        or not np.issubdtype(dtype, np.integer)
        or (scale == 1.0 and offset == 0.0)
        or fill is None
        or "_Unsigned" in enc
    ):
        return None
    # some files store a float _FillValue on an int var; the kernel needs an int
    return Packing(scale, offset, int(dtype.type(fill)), dtype)


def _repack(da: xr.DataArray) -> xr.DataArray:
    p = _packing(da)
    return da if p is None else p.repack(da)


def _fill(da: xr.DataArray) -> float | int | None:
    """The one value of ``da`` that means "no data".

    ``_FillValue``, else ``missing_value``, else NaN for floats (matches xarray's
    zarr default and lets the engine skip all-fill regions).

    An encoding ``_FillValue`` describes the stored form: xarray has already
    decoded it to NaN in a float variable, so using it would leave level 0
    holding NaN under a different declared fill. Next to scale_factor/add_offset
    it is also in packed space and may collide with a valid decoded value.
    """
    floating = da.dtype.kind == "f"
    declared = dict(da.attrs)
    if not floating and not {"scale_factor", "add_offset"} & da.encoding.keys():
        declared |= da.encoding

    fill = missing = np.nan if floating else None
    if (value := declared.get("_FillValue")) is not None:
        fill = _in_dtype(value, da.dtype)
        if fill is None:
            raise ValueError(
                f"variable {da.name!r}: fill value {value!r} does not fit its "
                f"dtype {da.dtype}. Fix or drop its _FillValue first."
            )
    if (value := declared.get("missing_value")) is not None:
        if np.size(value) > 1:
            raise ValueError(
                f"variable {da.name!r} has more than one missing_value ({value!r}); "
                "replace them with a single _FillValue first"
            )
        # a value the dtype cannot hold is never in the data
        missing = _in_dtype(value, da.dtype)
    if missing is None or missing != missing:
        return fill
    if fill is None or fill != fill:  # NaN is skipped whatever the fill
        return missing
    if da.dtype.type(fill) != da.dtype.type(missing):
        raise ValueError(
            f"variable {da.name!r} has _FillValue {fill!r} and missing_value "
            f"{missing!r}; replace one with the other in the data first"
        )
    return fill


def _in_dtype(value: Any, dtype: np.dtype[Any]) -> float | int | None:
    """A declared fill as ``dtype`` stores it, or None if it cannot."""
    array = np.asarray(value)
    if array.size != 1 or array.dtype.kind not in "iuf":
        return None
    number = array.item()
    if dtype.kind not in "iu":
        with np.errstate(over="ignore"):  # a float64 sentinel is inf in float32
            return dtype.type(number).item()
    info = np.iinfo(dtype)
    fits = number % 1 == 0 and info.min <= number <= info.max
    return int(number) if fits else None


def _round_sentinels(da: xr.DataArray) -> xr.DataArray:
    """Declared sentinels in the variable's own dtype: readers compare exactly,
    and 1e20 is not a float32."""
    rounded = {
        key: value
        for key in ("_FillValue", "missing_value")
        if (value := _in_dtype(da.attrs.get(key), da.dtype)) is not None
    }
    return da.assign_attrs(rounded)


def create_pyramid(
    ds: xr.Dataset,
    levels: int | Literal["auto"] | None = None,
    *,
    factors: list[int] | None = None,
    min_dim: int = 256,
    x_dim: str = "x",
    y_dim: str = "y",
    method: CoarseningMethod = "mean",
    target_chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    chunks_per_shard: ChunksPerShard | None = DEFAULT_CHUNKS_PER_SHARD,
    layer_hints: dict[str, ZarrLayerVarConfig] | None = None,
) -> Pyramid:
    """Build a multiscale Zarr pyramid plan from a georeferenced Dataset.

    Exactly one of ``levels`` / ``factors`` must be given.

    Args:
        ds: Source dataset. Must have a CRS assigned via ``ds.proj.assign_crs``.
        levels: Total number of resolution levels, including the original.
            Level ``0`` is the original resolution; each subsequent level
            coarsens by 2× per spatial dimension (cumulative factors
            ``[1, 2, 4, ...]``). ``"auto"`` adds levels until the next one
            would shrink the smaller spatial dim below ``min_dim``.
        factors: Explicit cumulative downsample factors per level, e.g.
            ``[1, 4, 16]`` for a sparse 4×-spaced pyramid. Must start at 1, be
            strictly increasing, and have each entry integer-divide the next.
            Mutually exclusive with ``levels``.
        min_dim: Smallest spatial size of the coarsest level when
            ``levels="auto"`` (default 256, about one tile). Ignored otherwise.
        x_dim: Name of the x (longitude / easting) dimension.
        y_dim: Name of the y (latitude / northing) dimension.
        method: Spatial aggregation method for coarsening. Applied along
            whichever spatial dims a variable carries, so a variable over one
            of them (e.g. a per-column ``profile(time, x)``) is coarsened along
            that dim alone. Integer variables
            keep their dtype: ``mean`` rounds half to even (unlike
            ``xarray.coarsen``, which promotes to float). ``nearest`` decimates
            (keeps the top-left cell of each window) — use it for categorical
            data such as class codes or masks, where averaging invents values.
            It ignores fill values, and a class present only away from window
            corners can vanish at coarse zoom. ``mode`` keeps the most frequent
            value of each window (ties go to the lowest value),
            skipping fill values. Each level takes the mode of the previous
            level, not of the source, so levels past the first can differ from
            the true majority; ``factors=[1, N]`` gives an exact single level.
            ``as_datatree`` does not support it.
        target_chunk_bytes: Target uncompressed size per chunk (default ~500 KB).
        chunks_per_shard: Number of chunks per shard along each spatial dimension
            (e.g. ``4`` → 4×4 = 16 chunks per shard, ~8 MB). Must be a power
            of 2 in the range 1–32. Pass ``None`` to disable sharding. An upper
            bound on a dask-backed source: it is lowered where that makes the
            shard divide the dask chunk.

            This also sets the shard byte budget. Spatial dims are sized
            first; when they cannot use the whole budget (a small raster, or a
            coarse pyramid level), the remainder widens non-spatial dims such
            as ``time`` or ``band`` instead of leaving them at a
            single element. Chunks along those dims stay at 1, so reads still
            fetch one element at a time. Edit ``pyramid.encoding`` before
            writing to override.
        layer_hints: Optional per-variable colormap / color-range hints written
            into the ``zarr-layer`` root metadata key.

    Returns:
        A [Pyramid][topozarr.pyramid.Pyramid] write plan; call
        ``pyramid.write(store)`` to compute and write all levels.

    Raises:
        ValueError: If ``ds`` has no CRS, ``method`` is not implemented by the
            installed ``topozarr-core``, ``chunks_per_shard`` is not a
            power of 2 in the range 1–32, ``x_dim`` or ``y_dim`` is not a
            dimension of ``ds``, no data variable has both spatial
            dimensions, a coordinate is 2-D over the spatial dims
            (curvilinear grids are not supported), or a variable over a
            spatial dim has a non-numeric dtype or an undecoded ``_Unsigned``
            flag.

    Examples:
        ```python
        import xarray as xr
        import xproj  # registers the .proj accessor
        from topozarr import create_pyramid

        ds = xr.tutorial.open_dataset("air_temperature").drop_encoding()
        ds = ds.proj.assign_crs(spatial_ref="EPSG:4326")

        pyramid = create_pyramid(ds, levels=2, x_dim="lon", y_dim="lat")
        pyramid.write("pyramid.zarr")

        # sparse pyramid: native, 4x, 16x (skips the costly 2x level)
        sparse = create_pyramid(ds, factors=[1, 4, 16], x_dim="lon", y_dim="lat")
        sparse.write("sparse.zarr")
        ```
    """
    validate_method(str(method))
    if chunks_per_shard is not None:
        validate_chunks_per_shard(chunks_per_shard)
    validate_spatial_dims(ds, x_dim, y_dim, action="pyramid")
    factors = _resolve_factors(
        levels, factors, min(ds.sizes[x_dim], ds.sizes[y_dim]), min_dim
    )
    curvilinear = [
        str(name)
        for name, coord in ds.coords.items()
        if coord.ndim > 1 and {x_dim, y_dim} & set(coord.dims)
    ]
    if curvilinear:
        raise ValueError(
            f"coordinates {curvilinear} are 2-D over the spatial dims; topozarr "
            "coarsens 1-D coordinates only, so these would be left at native "
            "resolution (or corner-strided by as_datatree) and mis-register the "
            f"coarsened levels. Drop them first: ds.drop_vars({curvilinear!r})"
        )
    for name, da in ds.data_vars.items():
        if not {x_dim, y_dim} & set(da.dims):
            continue
        if not np.issubdtype(da.dtype, np.number):
            raise ValueError(
                f"variable {name!r} has non-numeric dtype {da.dtype} and is over a "
                "spatial dim; neither coarsening path can reduce it. Drop it first: "
                f"ds.drop_vars([{str(name)!r}])"
            )
        # 200 stored as int8 is -56; only nearest neither compares nor adds it
        flag = {"i": "true", "u": "false"}.get(da.dtype.kind)
        if flag and da.attrs.get("_Unsigned") == flag and method != "nearest":
            raise ValueError(
                f"variable {name!r} has dtype {da.dtype} but _Unsigned={flag!r}, so "
                f"{method!r} would misread its values. Open it with "
                "mask_and_scale=True, or use method='nearest'"
            )
    # spatial packed vars stay decoded in the source and are packed per tile at
    # write; planning sees a placeholder with the packed dtype/attrs
    packing = {
        str(name): p
        for name, da in ds.data_vars.items()
        if {x_dim, y_dim} & set(da.dims) and (p := _packing(da)) is not None
    }
    source = ds.assign(
        {
            n: _round_sentinels(_repack(da))
            if {x_dim, y_dim} & set(da.dims)
            else _repack(da)
            for n, da in ds.data_vars.items()
            if str(n) not in packing
        }
    )
    # root-only geozarr attrs (e.g. from a prior ETL) would go stale on every level
    source.attrs = strip_geozarr_attrs(source.attrs)
    ds = source.assign({n: p.placeholder(source[n]) for n, p in packing.items()})
    crs_str = get_crs(ds)
    level_templates = build_level_templates(ds, factors, x_dim, y_dim)

    # Level 0 goes through recommend_encoding so the flat and pyramid paths stay
    # one code path (and one sniff). Coarser levels cannot sniff: their templates
    # are unchunked placeholders. Their source chunking is derived instead --
    # coarsening a dask array by `factor` divides its block sizes by `factor` --
    # so a dask write of as_datatree is shard-aligned at every level, not just 0.
    src_chunks = _spatial_source_chunks(ds, x_dim, y_dim)
    full_encoding = {
        "/0": recommend_encoding(
            level_templates[0],
            x_dim=x_dim,
            y_dim=y_dim,
            target_chunk_bytes=target_chunk_bytes,
            chunks_per_shard=chunks_per_shard,
        )
    }
    dask = is_dask(ds)
    # a non-dask source is read only at level 0; coarser levels reuse its
    # chunk so their shards nest and one tile pass can cover several levels
    l0_chunks = None if dask else _l0_chunks(full_encoding["/0"], ds, (x_dim, y_dim))
    for idx, template in level_templates.items():
        if idx == 0:
            continue
        full_encoding[f"/{idx}"] = create_level_encoding(
            template,
            x_dim,
            y_dim,
            target_chunk_bytes=target_chunk_bytes,
            chunks_per_shard=chunks_per_shard,
            source_chunk_sizes=_level_source_chunks(
                src_chunks, factors[idx], (x_dim, y_dim)
            ),
            flex_cps=dask,
            level_chunks=l0_chunks,
        )

    attrs = create_multiscale_metadata(
        ds=ds,
        x_dim=x_dim,
        y_dim=y_dim,
        level_datasets=level_templates,
        crs=crs_str,
        method=str(method),
        factors=factors,
        layer_hints=layer_hints,
    )

    fill_values = {
        str(name): _fill(da)
        for name, da in ds.data_vars.items()
        if {x_dim, y_dim} & set(da.dims)
    }

    return Pyramid(
        source=source,
        packing=packing,
        level_templates=level_templates,
        encoding=full_encoding,
        attrs=attrs,
        x_dim=x_dim,
        y_dim=y_dim,
        method=method,
        factors=factors,
        fill_values=fill_values,
    )

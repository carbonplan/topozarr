from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import xarray as xr
import xproj  # noqa: F401 - registers .proj accessor
from pyproj import CRS

from .chunking import (
    DEFAULT_CHUNK_BYTES,
    DEFAULT_CHUNKS_PER_SHARD,
    ChunksPerShard,
    _divisors,
    calculate_chunk_size,
    calculate_shard_size,
    fill_nonspatial_shards,
    get_ideal_1d,
    get_ideal_dim,
    snap_chunk_to_source,
    source_chunks,
    validate_chunks_per_shard,
)

ZARR_CONVENTIONS_URL = "https://zarr-conventions.github.io"


@dataclass(frozen=True)
class Convention:
    """A zarr convention pinned to one upstream repo + tag.

    URLs are derived, not typed, so ``schema_url`` and ``spec_url`` cannot
    drift apart or from ``tag``. ``uuid`` is the spec's primary identifier and
    is stable across repo renames.
    """

    repo: str
    tag: str
    uuid: str
    name: str
    description: str

    @property
    def schema_url(self) -> str:
        return f"{self.spec_url}schema.json"

    @property
    def spec_url(self) -> str:
        return f"{ZARR_CONVENTIONS_URL}/{self.repo}/{self.tag}/"

    @property
    def attrs(self) -> dict[str, str]:
        """The ``zarr_conventions`` entry for this convention."""
        return {
            "schema_url": self.schema_url,
            "spec_url": self.spec_url,
            "uuid": self.uuid,
            "name": self.name,
            "description": self.description,
        }


MULTISCALES_CONVENTION = Convention(
    repo="multiscales",
    tag="v1.0",
    uuid="d35379db-88df-4056-af3a-620245f8e347",
    name="multiscales",
    description="Multiscale layout of zarr datasets",
)

PROJ_CONVENTION = Convention(
    repo="proj",
    tag="v1.0",
    uuid="f17cb550-5864-4468-aeb7-f3180cfb622f",
    name="proj",
    description="Coordinate reference system information for geospatial data",
)

SPATIAL_CONVENTION = Convention(
    repo="spatial",
    tag="v1.0",
    uuid="689b58e2-cf7b-45e0-9fff-9cfc0883d6b4",
    name="spatial",
    description="Spatial coordinate information",
)

ALL_CONVENTIONS = (MULTISCALES_CONVENTION, PROJ_CONVENTION, SPATIAL_CONVENTION)


def get_crs(ds: xr.Dataset) -> str:
    crs = ds.proj.crs
    if not crs:
        raise ValueError(
            "dataset is missing a crs. Assign one with xproj, "
            'e.g. ds.proj.assign_crs(spatial_ref="EPSG:4326").'
        )
    return str(crs)


def crs_attrs(crs: str) -> dict[str, str]:
    """``proj:`` attrs for a CRS; no ``proj:code`` if it has no registered code."""
    parsed = CRS.from_user_input(crs)
    authority = parsed.to_authority(min_confidence=100)
    code = {"proj:code": ":".join(authority)} if authority else {}
    return {**code, "proj:wkt2": parsed.to_wkt()}


def validate_spatial_dims(
    ds: xr.Dataset,
    x_dim: str,
    y_dim: str,
    *,
    action: str,
) -> None:
    """Raise ValueError if x_dim/y_dim are absent or no variable spans both."""
    if x_dim not in ds.dims:
        raise ValueError(f"x_dim {x_dim!r} not found in dataset dims {tuple(ds.dims)}")
    if y_dim not in ds.dims:
        raise ValueError(f"y_dim {y_dim!r} not found in dataset dims {tuple(ds.dims)}")
    if not any(x_dim in da.dims and y_dim in da.dims for da in ds.data_vars.values()):
        raise ValueError(
            f"no variable has both x_dim {x_dim!r} and y_dim {y_dim!r}; "
            f"nothing to {action}"
        )


@dataclass
class ZarrLayerVarConfig:
    """Per-variable visualization hints for zarr-layer.

    Attributes:
        clim: Color range as ``[min, max]``.
        colormap: Colormap name (e.g. ``"blues"``).

    Examples:
        ```python
        create_pyramid(
            ds,
            levels=2,
            layer_hints={"air": ZarrLayerVarConfig(colormap="blues", clim=[230, 310])},
        )
        ```
    """

    clim: list[float] | None = None
    colormap: str | None = None


def create_level_encoding(
    ds: xr.Dataset,
    x_dim: str,
    y_dim: str,
    target_chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    chunks_per_shard: ChunksPerShard | None = DEFAULT_CHUNKS_PER_SHARD,
    *,
    source_chunk_sizes: dict[str, int] | None,
    flex_cps: bool,
    level_chunks: dict[str, int] | None = None,
) -> dict[str, Any]:
    spatial_vars = {
        str(var_name): da
        for var_name, da in ds.data_vars.items()
        if {x_dim, y_dim} & set(da.dims)
    }

    encoding = {
        var_name: _create_var_encoding(
            da,
            x_dim,
            y_dim,
            target_chunk_bytes,
            chunks_per_shard,
            source_chunk_sizes,
            flex_cps,
            level_chunks,
        )
        for var_name, da in spatial_vars.items()
    }
    encoding.update(_create_coord_encoding(ds, x_dim, y_dim, target_chunk_bytes))
    return encoding


def _create_coord_encoding(
    ds: xr.Dataset, x_dim: str, y_dim: str, target_chunk_bytes: int
) -> dict[str, Any]:
    """Chunks for 1-D coordinates along a spatial dim.

    Left to xarray, a coordinate is written as a single chunk covering the
    whole array -- a multi-MB blocking read at 10^7 elements. Sized as a 1-D
    array rather than a tile, and left unsharded: the arrays are small enough
    relative to the data that the extra index buys nothing.
    """
    encoding = {}
    for name, coord in ds.coords.items():
        if coord.ndim != 1 or coord.dims[0] not in (x_dim, y_dim):
            continue
        size = coord.shape[0]
        chunk = calculate_chunk_size(
            size, get_ideal_1d(coord.dtype.itemsize, target_chunk_bytes)
        )
        if chunk < size:
            encoding[str(name)] = {"chunks": (chunk,)}
    return encoding


def _create_var_encoding(
    da: xr.DataArray,
    x_dim: str,
    y_dim: str,
    target_chunk_bytes: int,
    chunks_per_shard: ChunksPerShard | None,
    source_chunk_sizes: dict[str, int] | None,
    flex_cps: bool,
    level_chunks: dict[str, int] | None,
) -> dict[str, Any]:
    itemsize = da.dtype.itemsize
    ideal_chunk = get_ideal_dim(itemsize, target_chunk_bytes)

    # a variable over only one spatial dim (e.g. a per-column profile) is sized
    # along the dim it has; the rest of this function works off axis indices
    spatial = [
        (int(da.get_axis_num(dim)), dim) for dim in (y_dim, x_dim) if dim in da.dims
    ]

    chunks = list(da.shape)
    shards = list(da.shape) if chunks_per_shard is not None else None

    # snapping may flex chunks_per_shard down per spatial dim (see
    # snap_chunk_to_source); the effective value drives that dim's shard
    effective_cps: list[int] = []
    for idx, dim_name in spatial:
        snapped = None
        fixed = (level_chunks or {}).get(dim_name)
        # a coarser level that still spans a whole level-0 shard reuses the
        # level-0 chunk, so the shard grids nest across levels
        if fixed is not None and da.shape[idx] >= fixed * (chunks_per_shard or 1):
            snapped = (fixed, chunks_per_shard)
        elif source_chunk_sizes is not None and dim_name in source_chunk_sizes:
            snapped = snap_chunk_to_source(
                da.shape[idx],
                ideal_chunk,
                source_chunk_sizes[dim_name],
                chunks_per_shard,
                flex=flex_cps,
            )
        if snapped is None:
            c, dim_cps = (
                calculate_chunk_size(da.shape[idx], ideal_chunk),
                chunks_per_shard,
            )
        else:
            c, dim_cps = snapped
        chunks[idx] = c
        if dim_cps is not None:
            effective_cps.append(dim_cps)

        if shards is not None and dim_cps is not None:
            shards[idx] = calculate_shard_size(da.shape[idx], c, dim_cps)

    nonspatial_idx = []
    for i, dim in enumerate(da.dims):
        if dim not in [x_dim, y_dim]:
            nonspatial_idx.append(i)
            chunks[i] = 1
            if shards is not None:
                shards[i] = 1

    if shards is not None and chunks_per_shard is not None:
        # the leftover byte budget is bounded by the smallest per-dim value, so
        # a flexed spatial dim never lets a non-spatial one widen past it
        shards = fill_nonspatial_shards(
            shards,
            chunks,
            da.shape,
            nonspatial_idx,
            itemsize,
            target_chunk_bytes,
            min(effective_cps),
        )
        # a shard must divide the source block for a dask write (safe_chunks)
        for i in nonspatial_idx:
            src = (source_chunk_sizes or {}).get(str(da.dims[i]))
            if src is not None and src < da.shape[i]:
                shards[i] = max(d for d in _divisors(src) if d <= shards[i])

    var_encoding = {"chunks": tuple(chunks)}
    if shards is not None:
        var_encoding["shards"] = tuple(shards)

    return var_encoding


def _spatial_source_chunks(
    ds: xr.Dataset, x_dim: str, y_dim: str
) -> dict[str, int] | None:
    """Source chunk size per dim of the spatial vars, if they agree on x and y.

    A non-spatial dim the vars disagree on is left out.
    """
    sizes: dict[str, set[int]] = {x_dim: set(), y_dim: set()}
    for da in ds.data_vars.values():
        if not {x_dim, y_dim} <= set(da.dims):
            continue
        chunks = source_chunks(da)
        if chunks is None:
            return None
        for dim, chunk in zip(da.dims, chunks, strict=True):
            sizes.setdefault(str(dim), set()).add(chunk)
    if any(len(sizes[dim]) != 1 for dim in (x_dim, y_dim)):
        return None
    return {dim: s.pop() for dim, s in sizes.items() if len(s) == 1}


def recommend_encoding(
    ds: xr.Dataset,
    *,
    x_dim: str = "x",
    y_dim: str = "y",
    target_chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    chunks_per_shard: ChunksPerShard | None = DEFAULT_CHUNKS_PER_SHARD,
) -> dict[str, dict[str, tuple[int, ...]]]:
    """Recommended ``chunks`` / ``shards`` for writing ``ds`` as a flat group.

    Same heuristic `create_pyramid` applies to level 0, exposed for
    single-resolution datasets. Pass the result straight to
    ``ds.to_zarr(..., encoding=...)``. No CRS is required — the encoding
    depends only on shape and dtype.

    Args:
        ds: Source dataset. Chunking of a chunked source (dask or a zarr
            backend) is sniffed and the recommendation snapped to nest with it.
        x_dim: Name of the x (longitude / easting) dimension.
        y_dim: Name of the y (latitude / northing) dimension.
        target_chunk_bytes: Target uncompressed size per chunk (default ~500 KB).
        chunks_per_shard: Number of chunks per shard along each spatial
            dimension (e.g. ``4`` → 4×4 = 16 chunks per shard, ~8 MB). Must be a
            power of 2 in the range 1–32. Pass ``None`` to disable sharding.

            This also sets the shard byte budget: whatever the spatial dims
            leave unused widens non-spatial dims such as ``time`` or ``band``.
            Chunks along those dims stay at 1.

            Treated as an upper bound on a dask-backed source: it is flexed
            down per spatial dim where that is what makes the shard divide the
            source chunk (see the note below). On any other chunked source it
            is kept, and the shard divides or is a multiple of the source chunk.

    Returns:
        ``{var_name: {"chunks": (...), "shards": (...)}}`` for variables over at
        least one spatial dim (a variable with only one is sized along that dim
        alone); ``"shards"`` is omitted when ``chunks_per_shard`` is ``None``.
        A 1-D coordinate along a spatial dim gets ``"chunks"`` only, sized as a
        1-D array and never sharded, and is absent when the whole coordinate
        already fits in one chunk. Variables over neither spatial dim are
        absent and fall through to xarray's defaults.

    Raises:
        ValueError: If ``chunks_per_shard`` is not a power of 2 in the range
            1–32, ``x_dim`` or ``y_dim`` is not a dimension of ``ds``, no
            data variable has both spatial dimensions, or one is empty.

    Examples:
        ```python
        from topozarr import attach_geozarr_metadata, recommend_encoding

        ds = attach_geozarr_metadata(ds, x_dim="lon", y_dim="lat")
        ds.to_zarr(
            "flat.zarr",
            zarr_format=3,
            consolidated=False,
            encoding=recommend_encoding(ds, x_dim="lon", y_dim="lat"),
        )
        ```

    Note:
        For a dask-backed ``ds``, xarray's ``safe_chunks`` check requires the
        zarr write unit -- the *shard*, when sharding is on -- to divide the
        dask block. The recommendation flexes ``chunks_per_shard`` down (never
        up) until a shard does, so the snippet above writes a dask source as
        is. A source chunk too small to divide into a chunk of usable size is
        the exception: the recommendation keeps a read-aligned shard there, and
        such a write still needs a rechunk or ``align_chunks=True``.
    """
    if chunks_per_shard is not None:
        validate_chunks_per_shard(chunks_per_shard)
    validate_spatial_dims(ds, x_dim, y_dim, action="encode")
    for name, da in ds.data_vars.items():
        if {x_dim, y_dim} & set(da.dims) and da.size == 0:
            raise ValueError(f"variable {name!r} is empty: {dict(da.sizes)}")

    return create_level_encoding(
        ds,
        x_dim,
        y_dim,
        target_chunk_bytes=target_chunk_bytes,
        chunks_per_shard=chunks_per_shard,
        source_chunk_sizes=_spatial_source_chunks(ds, x_dim, y_dim),
        flex_cps=is_dask(ds),
    )


def is_dask(ds: xr.Dataset) -> bool:
    """Whether any data variable is dask-backed (so ``safe_chunks`` applies)."""
    return any(da.chunks is not None for da in ds.data_vars.values())


def _coord_resolution(values: np.ndarray, dim: str) -> float:
    """Spacing of a 1-D coordinate array; raises on non-uniform spacing."""
    if len(values) < 2:
        raise ValueError(
            f"cannot infer resolution of coordinate {dim!r} from a single value; "
            "a size-1 dimension carries no spacing. Use recommend_encoding() for "
            "chunk/shard encoding, which needs no georeference."
        )
    v = values.astype("float64")
    # end to end: the rounding of one step would add up over the whole axis
    step = float((v[-1] - v[0]) / (len(v) - 1))
    diffs = np.diff(v)
    uniform = np.allclose(diffs, diffs[0])
    if not uniform and (v.astype("float32") == v).all():
        # float32 degrees: steps look uneven, positions are a rounding off the line
        off = np.abs(v - (v[0] + step * np.arange(len(v)))).max()
        rounding = 2 * np.finfo("float32").eps * np.abs(v).max()
        uniform = off <= min(rounding, 0.1 * abs(step))
    if not uniform or step == 0:
        raise ValueError(
            f"coordinate {dim!r} is not uniformly spaced; "
            "topozarr requires a regular grid"
        )
    return step


def _get_affine_transform(ds: xr.Dataset, x_dim: str, y_dim: str) -> list[float]:
    """Extract 6-element affine transform [a, b, c, d, e, f] from coordinate arrays.

    Follows Rasterio/spatial: convention: x = a*col + b*row + c, y = d*col + e*row + f,
    where (0, 0) is the top-left corner of the top-left pixel.

    Coordinates must be uniformly spaced.
    """
    x = ds[x_dim].values
    y = ds[y_dim].values
    x_res = _coord_resolution(x, x_dim)
    y_res = _coord_resolution(y, y_dim)
    c = float(x[0]) - 0.5 * x_res  # x-coordinate of top-left pixel corner
    f = float(y[0]) - 0.5 * y_res  # y-coordinate of top-left pixel corner
    return [x_res, 0.0, c, 0.0, y_res, f]


def _get_spatial_bbox(
    ds: xr.Dataset, x_dim: str, y_dim: str, crs: str, transform: list[float]
) -> list[float]:
    """Compute [xmin, ymin, xmax, ymax] bounding box from the dataset extent.

    As in GeoJSON, xmin > xmax when a lon/lat extent crosses the antimeridian.
    """
    x_res, _, c, _, y_res, f = transform
    nx, ny = ds.sizes[x_dim], ds.sizes[y_dim]
    xmin = min(c, c + x_res * nx)
    xmax = max(c, c + x_res * nx)
    ymin = min(f, f + y_res * ny)
    ymax = max(f, f + y_res * ny)
    tol = 0.1 * abs(x_res)  # float32 coordinates put an edge slightly off 180
    # a global grid has no western-most longitude: leave 0-360 as it is
    if xmax - xmin < 360 - tol and CRS.from_user_input(crs).is_geographic:
        if xmin < 180 - tol and xmax > 180 + tol:
            xmax -= 360
        elif xmin < -180 - tol and xmax > -180 + tol:
            xmin += 360
    return [xmin, ymin, xmax, ymax]


GEOZARR_ATTR_PREFIXES = (
    "spatial:",
    "proj:",
    "multiscales",
    "zarr_conventions",
    "zarr-layer",
)


def strip_geozarr_attrs(
    attrs: dict[str, Any], *, keep_hints: bool = False
) -> dict[str, Any]:
    """Drop GeoZarr attrs (e.g. from a prior ETL) so they can be rebuilt fresh.

    Other conventions stay declared.
    """
    kept = {
        k: v
        for k, v in attrs.items()
        if not k.startswith(GEOZARR_ATTR_PREFIXES) or (keep_hints and k == "zarr-layer")
    }
    ours = {c.uuid for c in ALL_CONVENTIONS}
    declared = attrs.get("zarr_conventions", [])
    if others := [c for c in declared if c.get("uuid") not in ours]:
        kept["zarr_conventions"] = others
    return kept


def replace_geozarr_attrs(
    old: dict[str, Any], new: dict[str, Any], *, keep_hints: bool = False
) -> dict[str, Any]:
    """``old`` with its GeoZarr attrs replaced by ``new``.

    Other conventions in ``old`` stay declared, after the ones in ``new``.
    """
    kept = strip_geozarr_attrs(old, keep_hints=keep_hints)
    declared = [*new["zarr_conventions"], *kept.get("zarr_conventions", [])]
    return {**kept, **new, "zarr_conventions": declared}


def strip_dataset_attrs(ds: xr.Dataset) -> xr.Dataset:
    """Copy of ``ds`` without GeoZarr attrs on it or its variables.

    An array's own attrs override its group's, so a source array's transform
    would misplace every coarser level.
    """
    out = ds.copy()
    out.attrs = strip_geozarr_attrs(ds.attrs)
    for var in out.variables.values():
        var.attrs = strip_geozarr_attrs(var.attrs, keep_hints=True)
    return out


def level_group_attrs(root_attrs: dict[str, Any], level: int) -> dict[str, Any]:
    """proj + spatial attrs for a level group, from its root layout entry."""
    entry = root_attrs["multiscales"]["layout"][level]
    shared = ("proj:code", "proj:wkt2", "spatial:dimensions", "spatial:registration")
    return {
        "zarr_conventions": [PROJ_CONVENTION.attrs, SPATIAL_CONVENTION.attrs],
        **{k: root_attrs[k] for k in shared if k in root_attrs},
        **{k: entry[k] for k in ("spatial:transform", "spatial:shape")},
    }


def _geozarr_attrs(
    ds: xr.Dataset,
    x_dim: str,
    y_dim: str,
    crs: str,
    transform: list[float],
    conventions: list[Convention],
    layer_hints: dict[str, ZarrLayerVarConfig] | None,
) -> dict[str, Any]:
    """proj + spatial attrs that the flat and multiscale roots have in common."""
    return {
        "zarr_conventions": [c.attrs for c in conventions],
        **crs_attrs(crs),
        "spatial:dimensions": [y_dim, x_dim],
        "spatial:registration": "pixel",
        "spatial:bbox": _get_spatial_bbox(ds, x_dim, y_dim, crs, transform),
        **(
            {"zarr-layer": {k: asdict(v) for k, v in layer_hints.items()}}
            if layer_hints is not None
            else {}
        ),
    }


def create_geozarr_metadata(
    ds: xr.Dataset,
    x_dim: str,
    y_dim: str,
    crs: str,
    layer_hints: dict[str, ZarrLayerVarConfig] | None = None,
) -> dict[str, Any]:
    """Geozarr convention attrs (proj + spatial) for a single-level dataset.

    No ``multiscales`` convention or layout; suitable for a flat zarr group.
    """
    validate_spatial_dims(ds, x_dim, y_dim, action="georeference")
    transform = _get_affine_transform(ds, x_dim, y_dim)
    conventions = [PROJ_CONVENTION, SPATIAL_CONVENTION]
    return {
        **_geozarr_attrs(ds, x_dim, y_dim, crs, transform, conventions, layer_hints),
        "spatial:transform": transform,
        "spatial:shape": [int(ds.sizes[y_dim]), int(ds.sizes[x_dim])],
    }


def create_multiscale_metadata(
    ds: xr.Dataset,
    x_dim: str,
    y_dim: str,
    level_datasets: dict[int, xr.Dataset],
    crs: str,
    method: str,
    factors: list[int],
    layer_hints: dict[str, ZarrLayerVarConfig] | None = None,
) -> dict[str, Any]:
    spatial_dims = {x_dim, y_dim}
    levels = len(level_datasets)
    root_transform = _get_affine_transform(ds, x_dim, y_dim)
    # an array's own axis order: ds.dims follows the order variables were added.
    # A layout holds one scale per level, so take the variable with the most dims
    dims = max(
        (da.dims for da in ds.data_vars.values() if spatial_dims <= set(da.dims)),
        key=len,
    )

    def get_multiscales_transform(level: int) -> dict[str, Any]:
        # scale is relative to derived_from: the per-step ratio, not cumulative.
        # translation is 0: levels share the spatial:transform corner origin
        # (spatial README, "Usage with multiscales").
        step = factors[level] // factors[level - 1]
        s = [float(step) if d in spatial_dims else 1.0 for d in dims]
        return {"scale": s, "translation": [0.0] * len(dims)}

    def get_level_spatial_attrs(level: int) -> dict[str, Any]:
        level_ds = level_datasets[level]
        # levels share the top-left corner; only the pixel grows
        x_res, _, c, _, y_res, f = root_transform
        factor = factors[level]
        level_transform = [x_res * factor, 0.0, c, 0.0, y_res * factor, f]
        level_shape = [int(level_ds.sizes[y_dim]), int(level_ds.sizes[x_dim])]
        return {"spatial:transform": level_transform, "spatial:shape": level_shape}

    layout = [
        {
            "asset": str(i),
            **(
                {
                    "derived_from": str(i - 1),
                    "transform": get_multiscales_transform(i),
                    "resampling_method": method,
                }
                if i > 0
                else {}
            ),
            **get_level_spatial_attrs(i),
        }
        for i in range(levels)
    ]

    # ref: https://github.com/zarr-conventions/multiscales/blob/main/examples/geospatial-pyramid.json
    # no root spatial:transform/shape: spatial v1.0 allows them only per level
    attrs = _geozarr_attrs(
        ds,
        x_dim,
        y_dim,
        crs,
        root_transform,
        [MULTISCALES_CONVENTION, PROJ_CONVENTION, SPATIAL_CONVENTION],
        layer_hints,
    )
    attrs["multiscales"] = {"layout": layout, "resampling_method": method}
    return attrs

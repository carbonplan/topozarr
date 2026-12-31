from __future__ import annotations

import importlib.util
import math
import numbers
import os
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any, Literal, cast

import numpy as np
import xarray as xr
import zarr
import zarr.errors
import zarr.storage
from pyproj import CRS
from topozarr_core import DTYPES, METHODS, pack
from xarray.backends.zarr import FillValueCoder

from .chunking import source_chunks
from .engine import (
    DEFAULT_MAX_REGION_BYTES,
    DEFAULT_PIPELINE,
    REGION_MEM_FACTOR,
    Region,
    RegionTimer,
    copy_region_shape,
    count_regions,
    default_max_workers,
    downsample_level,
    reduce_region,
    write_block,
    write_tiles,
)
from .metadata import crs_attrs, level_group_attrs, replace_geozarr_attrs

CoarseningMethod = Literal["mean", "max", "min", "sum", "nearest", "mode"]

# Methods `xarray.coarsen` can express, for the as_datatree path. `nearest` is
# absent because xarray has no such reduction -- _decimate covers it. `mode`
# has neither, so as_datatree refuses it rather than dispatching blindly.
XR_COARSEN_METHODS = frozenset({"mean", "max", "min", "sum"})


def validate_method(method: str) -> None:
    """Raise if ``method`` is not implemented by the installed kernel.

    Checked against ``topozarr_core.METHODS`` rather than
    [CoarseningMethod][topozarr.pyramid.CoarseningMethod]: the two are kept
    equal by a test, but only the kernel's own list catches a topozarr paired
    with a core that predates a method it advertises (issue #26). Without this
    the mismatch surfaces from ``block_reduce`` on the first *coarsened* level,
    by which point level 0 is already in the store.
    """
    if method not in METHODS:
        listed = ", ".join(repr(m) for m in METHODS)
        raise ValueError(f"method must be one of {listed}; got {method!r}")


ZARRS_PIPELINE = "zarrs.ZarrsCodecPipeline"


def _codec_pipeline(store: Any) -> AbstractContextManager[Any]:
    """Use the zarrs (Rust) codec pipeline for local stores when installed.

    Remote stores keep zarr-python's pipeline: zarrs-python rebuilds its own
    object_store client without pooling (zarrs-python #139). A pipeline the
    user already configured is left alone.
    """
    local = isinstance(store, zarr.storage.LocalStore) or (
        isinstance(store, (str, os.PathLike)) and "://" not in str(store)
    )
    if (
        local
        and zarr.config.get("codec_pipeline.path") == DEFAULT_PIPELINE
        and importlib.util.find_spec("zarrs") is not None
    ):
        import zarrs  # noqa: F401  # registers the pipeline

        return zarr.config.set({"codec_pipeline.path": ZARRS_PIPELINE})
    return nullcontext()


def _progress_bar(total: int) -> Any:
    try:
        from tqdm.auto import tqdm
    except ImportError as err:
        raise ImportError(
            "progress=True requires tqdm; install it with `pip install tqdm`"
        ) from err
    return tqdm(total=total, unit="region")


def _to_python(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_python(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


@dataclass(frozen=True)
class Packing:
    """CF scale/offset packing of a decoded float variable to its stored ints."""

    scale: float
    offset: float
    fill: int
    dtype: np.dtype

    @property
    def attrs(self) -> dict[str, Any]:
        return {
            "scale_factor": self.scale,
            "add_offset": self.offset,
            "_FillValue": self.fill,
        }

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Pack one float block in the Rust kernel: no float temporary."""
        return pack(x, self.scale, self.offset, self.fill, self.dtype.name)

    def repack(self, da: xr.DataArray) -> xr.DataArray:
        """Pack a whole variable (lazily under dask), keeping chunk encoding."""
        if da.chunks is not None:
            data = da.data.map_blocks(self, dtype=self.dtype)
        else:
            data = self(da.values)
        packed = da.copy(data=data)
        packed.attrs = {**da.attrs, **self.attrs}
        packed.encoding = {k: v for k, v in da.encoding.items() if k == "chunks"}
        return packed

    def placeholder(self, da: xr.DataArray) -> xr.DataArray:
        """Zero-cost stand-in with the packed dtype/attrs, for planning only."""
        out = da.copy(data=np.broadcast_to(np.zeros(1, self.dtype), da.shape))
        out.attrs = {**da.attrs, **self.attrs}
        out.encoding = {"chunks": source_chunks(da)}
        return out


def _stored_crs(root_attrs: dict[str, Any]) -> str | None:
    return root_attrs.get("proj:code") or root_attrs.get("proj:wkt2")


def _check_georeference(
    root_attrs: dict[str, Any], stored: xr.Dataset, plan: Pyramid
) -> None:
    """Raise if the CRS or the x/y grid of a store (its root attrs and level 0)
    differs from the plan's."""
    new_crs = plan.attrs.get("proj:code") or plan.attrs["proj:wkt2"]
    old_crs = _stored_crs(root_attrs) or new_crs
    # not a string compare: one CRS can be spelled as a code or as WKT
    if not CRS.from_user_input(old_crs).equals(
        CRS.from_user_input(new_crs), ignore_axis_order=True
    ):
        raise ValueError(f"CRS differs: store {old_crs!r}, source {new_crs!r}")
    new = plan.attrs["multiscales"]["layout"][0]["spatial:transform"]
    layout = root_attrs.get("multiscales", {}).get("layout") or [{}]
    old = layout[0].get("spatial:transform", new)
    atol = 0.01 * min(abs(new[0]), abs(new[4]))
    if not np.allclose(old, new, rtol=0, atol=atol):
        raise ValueError(f"x/y grid differs: transform store {old}, source {new}")
    # the far edge catches drift over many pixels. Not from spatial:bbox, which
    # multiplies the rounding of one pixel's width by the pixel count
    for d in (plan.x_dim, plan.y_dim):
        if d not in stored.coords:
            continue
        end, want = stored[d].values[-1], plan.source[d].values[-1]
        if abs(float(end) - float(want)) > atol:
            raise ValueError(f"x/y grid differs: last {d!r} store {end}, source {want}")


def _decoded(name: str, var: xr.Variable) -> xr.Variable:
    """``var`` without scaling or a fill value in its attrs. An append encodes
    it the way the store does, and xarray refuses attrs that say it twice."""
    keys = {"scale_factor", "add_offset", "_FillValue", "missing_value"}
    # floats would round 64-bit integers: left for xarray to refuse
    if not keys & var.attrs.keys() or var.dtype in ("i8", "u8"):
        return var
    return xr.conventions.decode_cf_variable(name, var, decode_times=False)


def _check_values_fit(
    name: str, new: xr.Variable, stored: xr.Variable, dtype: np.dtype[Any]
) -> None:
    """Raise if ``new`` changes when saved the way ``stored`` is, in an array of
    ``dtype``. xarray switches to finer time units with only a warning while the
    store keeps its own, and casts floats and wide ints to the stored integers."""
    encoding = stored.encoding
    units = encoding.get("units", stored.attrs.get("units"))
    is_time = new.dtype.kind in "mM" or (
        new.dtype.kind == "O" and " since " in str(units)  # cftime, not strings
    )
    is_int = (
        new.dtype.kind in "biuf"
        and dtype.kind in "biu"
        and not {"scale_factor", "add_offset"} & encoding.keys()  # lossy by design
    )
    if not is_int and not (is_time and units):
        return
    var = new.copy()
    var.encoding = dict(encoding)
    saved = xr.conventions.encode_cf_variable(var, name=name)
    if is_time:
        saved.attrs["units"] = units
    read = xr.conventions.decode_cf_variable(
        name,
        saved,
        # an integer source is undecoded: its fill values are stored as they are
        mask_and_scale=new.dtype.kind not in "biu",
        decode_times=is_time,
        decode_timedelta=is_time,
    ).values
    if is_int:
        if not np.array_equal(read, new.values, equal_nan=True):
            raise ValueError(f"{name!r} values do not fit the store's dtype {dtype}")
        return
    off = np.abs((read - new.values).astype("m8[us]"))
    if (off > np.timedelta64(1, "ms")).any():
        raise ValueError(
            f"{name!r} values do not fit the store's units {units!r}; "
            f"rebuild the store with finer ones, e.g. "
            f'source[{name!r}].encoding["units"] = "hours since 1970-01-01" '
            "before its first write"
        )


@dataclass(frozen=True)
class _Partial:
    """Where an append/region write lands along one non-spatial dim."""

    dim: str
    start: int
    append: bool


@dataclass
class Pyramid:
    """A write plan for a multiscale Zarr pyramid, returned by
    [create_pyramid][topozarr.coarsen.create_pyramid].

    Attributes:
        source: The original (level 0) dataset. Scaled integer (CF packed)
            variables over X or Y stay decoded here.
        packing: Per-variable packing applied to each tile of ``source`` as it
            is written.
        level_templates: Per-level datasets carrying real coordinates and
            attrs; spatial data variables are zero-cost placeholders with the
            correct shape/dtype (their data is computed during
            [write][topozarr.pyramid.Pyramid.write]).
        encoding: Nested dict ``{path: {var: {"chunks": ..., "shards": ...}}}``.
        attrs: Root group metadata (multiscales / proj: / spatial: / zarr-layer).
        round_to: ``{var: {level: step}}``. Each listed level of a float
            variable is stored rounded to multiples of ``step`` (in the
            variable's units); every level is still computed from unrounded
            data, and the nodata mask is unchanged. Empty by default.
    """

    source: xr.Dataset
    level_templates: dict[int, xr.Dataset]
    encoding: dict[str, Any]
    attrs: dict[str, Any]
    x_dim: str
    y_dim: str
    method: CoarseningMethod
    factors: list[int] = field(default_factory=list)
    fill_values: dict[str, float | int | None] = field(default_factory=dict)
    packing: dict[str, Packing] = field(default_factory=dict)
    round_to: dict[str, dict[int, float]] = field(default_factory=dict)
    # set only on the internal plan of an append/region write
    _partial: _Partial | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        # method is a plain field, so a plan can be edited after create_pyramid
        # validated it; re-check here so the invariant holds at write time
        validate_method(str(self.method))

    @property
    def levels(self) -> int:
        return len(self.level_templates)

    def _step(self, lvl: int) -> int:
        """Per-step downsample ratio coarsening level ``lvl-1`` into ``lvl``."""
        return self.factors[lvl] // self.factors[lvl - 1]

    def _coarsened_vars(self) -> list[str]:
        """Variables ``write`` computes: those over at least one spatial dim.

        Mirrors ``_is_coarsened`` on the datatree path -- a variable over one
        spatial dim (e.g. a per-column profile) is coarsened along that dim.
        Variables over neither pass through from the level template unchanged.
        An append/region write skips variables without its dim.
        """
        p = self._partial
        return [
            str(name)
            for name, da in self.source.data_vars.items()
            if {self.x_dim, self.y_dim} & set(da.dims)
            and (p is None or p.dim in da.dims)
        ]

    def _box(self, lvl: int, name: str) -> Region:
        """Part of a level array this plan writes: all of it, or the
        append/region range along the partial dim."""
        da = self.level_templates[lvl][name]
        start = {self._partial.dim: self._partial.start} if self._partial else {}
        return tuple(
            slice(start.get(d, 0), start.get(d, 0) + n)
            for d, n in zip(da.dims, da.shape)
        )

    def _region_shape(self, lvl: int, name: str) -> tuple[int, ...]:
        """Region shape used to stream one variable of one coarsened level."""
        enc = self.encoding[f"/{lvl}"][name]
        return tuple(enc.get("shards") or enc["chunks"])

    def _region_bytes(self, lvl: int, name: str) -> int:
        """Bytes one in-flight region of a coarsened level reads: the output
        region scaled by the stride of each axis."""
        itemsize = self.level_templates[lvl][name].dtype.itemsize
        shape = self._region_shape(lvl, name) + self._stride(lvl, name)
        return math.prod(shape) * itemsize

    def _read_itemsize(self, name: str) -> int:
        """Peak bytes per element of a level-0 tile: a packed variable is
        read decoded (float) and held alongside its packed copy."""
        p = self.packing.get(name)
        return self.source[name].dtype.itemsize + (p.dtype.itemsize if p else 0)

    def _tile_shape(self, name: str, k: int, max_region_bytes: int) -> tuple[int, ...]:
        """Level-0 tile covering whole shards of levels 0..k for one variable."""
        da0 = self.level_templates[0][name]
        tile, grid = [], []
        for d, (dim, n) in enumerate(zip(da0.dims, da0.shape)):
            t = 1
            for j in range(k + 1):
                enc = self.encoding[f"/{j}"][name]
                f = self.factors[j] if dim in (self.x_dim, self.y_dim) else 1
                t = math.lcm(t, (enc.get("shards") or enc["chunks"])[d] * f)
            tile.append(min(t, n))
            grid.append(t)
        out = copy_region_shape(
            tuple(tile),
            da0.shape,
            self._read_itemsize(name),
            source_chunks(self.source[name]),
            max_region_bytes,
        )
        if self._partial is None:
            return out
        # a partial write starts mid-array: clamping to the source length would
        # leave tiles off the shard grid, so two tiles could share a shard
        return tuple(math.ceil(o / g) * g for o, g in zip(out, grid))

    def _tile_bytes(self, name: str, tile: tuple[int, ...]) -> int:
        """Peak bytes of one level-0 tile, clipped to the written box."""
        return math.prod(
            min(t, b.stop - b.start) for t, b in zip(tile, self._box(0, name))
        ) * self._read_itemsize(name)

    def _tile_plan(
        self,
        write_levels: list[int],
        coarsened_vars: list[str],
        max_region_bytes: int,
        max_workers: int | None,
    ) -> tuple[int, dict[str, tuple[int, ...]]]:
        """Deepest level k written in the tile pass, and per-variable tiles.

        k is the largest level such that levels 0..k are all being written,
        each tile fits ``max_region_bytes``, and there are at least as many
        tiles as workers. Returns -1 when level 0 is not written.
        """
        if 0 not in write_levels:
            return -1, {}
        top = 0
        while top + 1 in write_levels:
            top += 1
        for k in range(top, 0, -1):
            tiles = {
                n: self._tile_shape(n, k, max_region_bytes) for n in coarsened_vars
            }
            nbytes = {n: self._tile_bytes(n, t) for n, t in tiles.items()}
            workers = max_workers or default_max_workers(max(nbytes.values()))
            count = sum(
                count_regions(tile, self._box(0, n)) for n, tile in tiles.items()
            )
            if max(nbytes.values()) <= max_region_bytes and count >= workers:
                return k, tiles
        return 0, {n: self._tile_shape(n, 0, max_region_bytes) for n in coarsened_vars}

    def _ram_bytes(self, lvl: int, names: Iterable[str]) -> int:
        """Bytes to hold the written part of one level in memory."""
        return sum(
            math.prod(b.stop - b.start for b in self._box(lvl, n))
            * self.level_templates[lvl][n].dtype.itemsize
            for n in names
        )

    def _ram_level(
        self,
        tile_k: int,
        tiles: dict[str, tuple[int, ...]],
        write_levels: list[int],
        max_region_bytes: int,
    ) -> int | None:
        """First level above ``tile_k`` whose arrays fit twice
        ``max_region_bytes`` and that every tile reduces into without its
        windows crossing a tile edge; None when no such level exists or some
        level is not being written."""
        if tile_k < 0 or len(write_levels) < self.levels:
            return None
        for m in range(tile_k + 1, self.levels):
            aligned = all(
                t % math.prod(f) == 0 or t >= b.stop - b.start
                for n, tile in tiles.items()
                for t, f, b in zip(
                    tile,
                    zip(*(self._stride(j, n) for j in range(1, m + 1))),
                    self._box(0, n),
                )
            )
            # one level held next to the workers' tiles, not per worker
            if self._ram_bytes(m, tiles) <= 2 * max_region_bytes and aligned:
                return m
        return None

    def _write_levels(self, levels: list[int] | None) -> list[int]:
        """Validated, sorted levels to write; all levels when ``None``."""
        if levels is not None:
            invalid = sorted(set(levels) - set(self.level_templates))
            if invalid:
                raise ValueError(
                    f"invalid levels {invalid}; pyramid has levels 0-{self.levels - 1}"
                )
        write_levels = (
            list(range(self.levels)) if levels is None else sorted(set(levels))
        )
        if not write_levels:
            raise ValueError(
                f"no levels to write (levels={levels!r}, pyramid has {self.levels}); "
                "with levels='auto', the raster may be smaller than 2 * min_dim"
            )
        return write_levels

    def summary(
        self,
        *,
        levels: list[int] | None = None,
        max_region_bytes: int = DEFAULT_MAX_REGION_BYTES,
        max_workers: int | None = None,
    ) -> dict[str, Any]:
        """Dry run of [write][topozarr.pyramid.Pyramid.write]: sizes and plan.

        Reads no data. Takes the same ``levels``, ``max_region_bytes`` and
        ``max_workers`` as ``write`` and reports what it would do with them.

        Returns:
            ``{"tile_k": k, "levels": {"0": {...}, ...}}``. Each level has
            ``arrays``: per variable ``shape``, ``chunks``, ``shards``,
            ``objects`` (stored objects: shards, or chunks when unsharded)
            and ``nbytes`` (uncompressed). Levels that run their own pass
            (the tile pass at ``k``, which also writes levels below it, and
            every level above ``k``) add ``workers``, ``region_shapes``,
            ``regions`` and ``est_peak_bytes``, roughly
            ``workers * 5 * region_bytes`` plus the in-memory level. ``k`` is
            -1 when level 0 is not written. ``ram_level`` is the first level above ``k`` built
            in memory (the tile pass reduces into it, and every coarser level
            is reduced from it, so none is read back from the store), or None.
        """
        if max_workers is not None and max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        write_levels = self._write_levels(levels)
        coarsened_vars = self._coarsened_vars()
        tile_k, tiles = self._tile_plan(
            write_levels, coarsened_vars, max_region_bytes, max_workers
        )
        ram_level = self._ram_level(tile_k, tiles, write_levels, max_region_bytes)
        ram_bytes = 0 if ram_level is None else self._ram_bytes(ram_level, tiles)
        out: dict[str, Any] = {}
        for lvl in write_levels:
            arrays = {}
            for name in coarsened_vars:
                da = self.level_templates[lvl][name]
                enc = self.encoding[f"/{lvl}"][name]
                stored = enc.get("shards") or enc["chunks"]
                arrays[name] = {
                    "shape": tuple(da.shape),
                    "chunks": tuple(enc["chunks"]),
                    "shards": tuple(enc["shards"]) if enc.get("shards") else None,
                    "objects": math.prod(
                        math.ceil(n / s) for n, s in zip(da.shape, stored)
                    ),
                    "nbytes": da.size * da.dtype.itemsize,
                }
            entry: dict[str, Any] = {"arrays": arrays}
            if lvl >= tile_k:
                if lvl == tile_k:
                    shapes = tiles
                    counts = [
                        count_regions(tile, self._box(0, name))
                        for name, tile in tiles.items()
                    ]
                    region_bytes = max(
                        self._tile_bytes(name, tile) for name, tile in tiles.items()
                    )
                else:
                    shapes = {n: self._region_shape(lvl, n) for n in coarsened_vars}
                    counts = [
                        count_regions(shape, self._box(lvl, n))
                        for n, shape in shapes.items()
                    ]
                    region_bytes = max(
                        self._region_bytes(lvl, n) for n in coarsened_vars
                    )
                workers = max_workers or default_max_workers(region_bytes)
                entry.update(
                    workers=workers,
                    region_shapes=shapes,
                    regions=sum(counts),
                    est_peak_bytes=workers * REGION_MEM_FACTOR * region_bytes
                    + ram_bytes,
                )
            out[str(lvl)] = entry
        return {"tile_k": tile_k, "ram_level": ram_level, "levels": out}

    def write(
        self,
        store: Any,
        *,
        mode: Literal["w", "w-", "a"] = "w",
        max_workers: int | None = None,
        levels: list[int] | None = None,
        max_region_bytes: int = DEFAULT_MAX_REGION_BYTES,
        progress: bool = False,
        stats: bool = False,
        append_dim: str | None = None,
        region: dict[str, slice] | None = None,
    ) -> dict[str, Any] | None:
        """Compute and write pyramid levels to a Zarr store.

        The source is read once, in level-0 tiles sized to cover whole shards
        of levels 0..k; each tile is written to level 0, then reduced and
        written to levels 1..k by the Rust kernel on a thread pool. Above k
        (where shards span more than one tile), the first level small enough
        to hold in memory (``ram_level`` in ``summary``) is filled during the
        same pass, and coarser levels are reduced from it. Levels in between,
        or all above k when there is no such level, are block-reduced from
        the previous level in the store. Variables are processed in parallel on
        a shared pool. For bounded memory on large stores, open the source
        lazily (e.g. ``xr.open_zarr(store, chunks=None)``). Levels listed in
        ``round_to`` are rounded as each shard is written; a level reduced from
        a rounded parent in the store raises before anything is written.

        Args:
            store: Anything zarr-python accepts — a local path,
                ``ObjectStore``, or icechunk session store.
            mode: Zarr open mode for the root group. Use ``"a"`` when
                writing a subset of levels so the root group and any
                pre-existing levels are preserved; ``"w"`` with a levels
                subset raises if the store already holds data (truncation
                would delete the levels not being rewritten). With ``"a"``,
                levels the store already lists must match this pyramid's
                layout (resampling method, shape); otherwise this raises.
            max_workers: Thread pool size for tile/region processing. ``None``
                derives a default from the CPU count and available memory
                (peak memory is roughly ``max_workers * 5 * region_bytes``,
                plus the level held in memory).
                The tile pass needs at least this many tiles; with fewer, k
                is lowered until there are enough.
            levels: Subset of levels to write (e.g. ``[1, 2]``).
                Defaults to all levels. Each coarsened level reads its
                predecessor, so level ``N > 0`` must have level ``N - 1``
                either in the subset or already present in the store. An
                empty subset raises.
            max_region_bytes: Memory budget per level-0 tile. Tiles are
                widened to cover whole source chunks when that fits the
                budget, so each source chunk is read once. Also caps the level
                held in memory, at twice this value.
            progress: Show a tqdm progress bar over written tiles/regions
                (requires ``tqdm``).
            stats: Collect and return per-level timing stats: region shapes,
                worker count, wall time, and cumulative per-region
                read/reduce/write seconds (summed across threads). The tile
                pass is reported as one entry under level k, its
                ``region_shapes`` being the level-0 tile shapes.
            append_dim: Append this pyramid's source to an existing store
                along a non-spatial dim (e.g. new time steps). Every level
                grows along the dim; only the new slices are computed. Needs
                ``mode="a"``, all levels in the store, and arrays matching
                this pyramid apart from their length along the dim. The
                store's chunks and shards are kept. A failed append is undone,
                so it can be retried.
            region: ``{dim: slice(a, b)}`` to overwrite slices ``a:b`` of a
                non-spatial dim on every level, with ``b - a`` equal to the
                source length. Same requirements as ``append_dim``, and the
                stored coordinate over ``a:b`` must equal the source's. A
                failed region write leaves ``a:b`` part old, part new until it
                is rerun. If the process may be killed during either kind of
                write, use an Icechunk session and commit only on success.

        Examples:
            Write all levels to a local store:

            ```python
            pyramid.write("pyramid.zarr")
            ```

            Rewrite the coarsened levels, preserving level 0:

            ```python
            pyramid.write("pyramid.zarr", mode="a", levels=[1, 2])
            ```

            Append new time steps, or replace the last one:

            ```python
            create_pyramid(new_days, levels=4).write(store, mode="a", append_dim="time")
            create_pyramid(last_day, levels=4).write(
                store, mode="a", region={"time": slice(99, 100)}
            )
            ```
        """
        # re-checked here, not just in __post_init__: method is a plain field,
        # so `pyramid.method = "median"` after planning would otherwise reach
        # the kernel only on the first coarsened level, with level 0 written
        validate_method(str(self.method))

        write_levels = self._write_levels(levels)
        coarsened_vars = self._coarsened_vars()
        # before the store is touched: an unsupported dtype would otherwise
        # surface from block_reduce with level 0 already written
        for name in coarsened_vars:
            dtype = self.level_templates[0][name].dtype
            if dtype.name not in DTYPES or not dtype.isnative:
                raise TypeError(
                    f"variable {name!r} has dtype {dtype!s}, which the kernel "
                    f"cannot coarsen (supported, native byte order: "
                    f"{', '.join(DTYPES)}). Cast it first, or use as_datatree."
                )
        self._check_round_to(coarsened_vars)
        if append_dim is not None or region is not None:
            plan = self._partial_plan(store, mode, levels, append_dim, region)
            try:
                return plan.write(
                    store,
                    mode="a",
                    max_workers=max_workers,
                    max_region_bytes=max_region_bytes,
                    progress=progress,
                    stats=stats,
                )
            except BaseException:
                if append_dim is not None:
                    plan._undo_append(store)
                raise

        if mode == "w" and set(write_levels) != set(self.level_templates):
            # mode="w" truncates the store, so a partial write over existing
            # data would silently delete the levels not being rewritten
            try:
                zarr.open_group(store, mode="r")  # of any zarr format
                has_root = True
            except (FileNotFoundError, zarr.errors.GroupNotFoundError):
                has_root = False
            if has_root:
                raise ValueError(
                    f"levels={write_levels} with mode='w' would truncate the "
                    "store, deleting the levels not being rewritten; pass "
                    "mode='a' to preserve them"
                )

        plan = self.summary(
            levels=write_levels,
            max_region_bytes=max_region_bytes,
            max_workers=max_workers,
        )
        tile_k, ram_level = plan["tile_k"], plan["ram_level"]
        bad = self._rounded_parents(write_levels, tile_k, ram_level)
        if bad:
            raise ValueError(
                "round_to would build levels from a rounded parent read back "
                f"from the store: {bad}. Raise max_region_bytes so those levels "
                "are reduced in memory (see summary()['ram_level']), or don't "
                "round their parent levels"
            )
        ram: dict[str, np.ndarray] = {}
        passes = {
            int(lvl): entry
            for lvl, entry in plan["levels"].items()
            if "workers" in entry
        }
        tiles = passes[tile_k]["region_shapes"] if tile_k >= 0 else {}
        tile_dsts: dict[str, list[zarr.Array]] = {n: [] for n in coarsened_vars}
        write_levels_set = set(write_levels)

        pbar = None
        on_region: Callable[[], None] | None = None
        if progress:
            pbar = _progress_bar(sum(p["regions"] for p in passes.values()))
            on_region = pbar.update

        # consolidated metadata may hold old array lengths; the attrs.put below
        # drops it, so readers don't see them either
        root = zarr.open_group(store, mode=mode, zarr_format=3, use_consolidated=False)
        for lvl in write_levels:
            if lvl == 0 or (lvl - 1) in write_levels_set:
                continue
            missing = [n for n in coarsened_vars if f"{lvl - 1}/{n}" not in root]
            if missing:
                raise ValueError(
                    f"level {lvl} is coarsened from level {lvl - 1}, which is "
                    f"neither in the write plan nor in the store (missing "
                    f"arrays: {missing}); include level {lvl - 1} in 'levels' "
                    "or write it first"
                )
        # root attrs are replaced by the plan's, so mode="a" must not drop or
        # contradict levels the store already advertises
        multiscales = cast(dict[str, Any], root.attrs.get("multiscales", {}))
        stored_layout: list[dict[str, Any]] = multiscales.get("layout", [])
        plan_layout = {e["asset"]: e for e in self.attrs["multiscales"]["layout"]}
        keys = ("derived_from", "resampling_method", "spatial:shape")
        for entry in stored_layout:
            planned = plan_layout.get(entry["asset"])
            if planned is None or any(entry.get(k) != planned.get(k) for k in keys):
                raise ValueError(
                    f"store level {entry['asset']} does not match this pyramid "
                    f"(store has {len(stored_layout)} levels, pyramid has "
                    f"{self.levels}); create the pyramid with matching settings, "
                    "or pass mode='w' to rebuild the store"
                )
        # attrs.update rewrites zarr.json once per key: one put instead
        old = root.attrs.asdict()
        root.attrs.put(replace_geozarr_attrs(old, self.attrs, keep_hints=True))
        # levels kept from the store (e.g. a virtual level 0) get the CRS too
        for lvl in set(self.level_templates) - write_levels_set:
            if str(lvl) in root:
                # drop root-only keys a prior GeoZarr ETL may have left on the level
                old = dict(root[str(lvl)].attrs)
                new = level_group_attrs(self.attrs, lvl)
                root[str(lvl)].attrs.put(replace_geozarr_attrs(old, new))

        all_stats: dict[str, Any] = {}
        t_level = perf_counter()
        timer = None
        # tqdm closes on exit
        with _codec_pipeline(store), nullcontext() if pbar is None else pbar:
            # level metadata is many small sequential round trips; on remote
            # stores it dominated small levels, so all levels set up at once
            with ThreadPoolExecutor(len(write_levels)) as ex:
                dsts = dict(
                    zip(
                        write_levels,
                        ex.map(
                            lambda lvl: self._setup_level(root, store, lvl),
                            write_levels,
                        ),
                    )
                )
            for lvl in write_levels:
                # the tile pass (levels 0..tile_k) is timed as one level
                if lvl == 0 or lvl > tile_k:
                    t_level = perf_counter()
                    timer = RegionTimer() if stats else None
                if lvl <= tile_k:
                    for name in coarsened_vars:
                        tile_dsts[name].append(dsts[lvl][name])
                    if lvl < tile_k:
                        continue

                workers = passes[lvl]["workers"]
                with ThreadPoolExecutor(workers) as ex:
                    futures = []
                    for name in coarsened_vars:
                        fill = _to_python(self.fill_values.get(name))
                        dst = dsts[lvl][name]
                        steps = self.round_to.get(name, {})
                        if lvl == tile_k:
                            if ram_level is not None:
                                m_dst = dsts[ram_level][name]
                                # filled, so a tile that never reaches ram
                                # leaves fill there, not stale memory
                                ram[name] = np.full(
                                    [
                                        b.stop - b.start
                                        for b in self._box(ram_level, name)
                                    ],
                                    m_dst.fill_value,
                                    dtype=m_dst.dtype,
                                )
                            futures += write_tiles(
                                self.source[name].variable,
                                tile_dsts[name],
                                [()]
                                + [self._stride(j, name) for j in range(1, lvl + 1)],
                                tile_shape=tiles[name],
                                method=self.method,
                                fill_value=fill,
                                executor=ex,
                                on_region=on_region,
                                timer=timer,
                                pack=self.packing.get(name),
                                box=self._box(0, name),
                                skip_fill=self._skip_fill,
                                ram=ram.get(name),
                                ram_steps=[
                                    (self._stride(j, name), dsts[j][name].shape)
                                    for j in range(tile_k + 1, (ram_level or 0) + 1)
                                ],
                                ram_box=self._box(ram_level or 0, name),
                                round_steps=[steps.get(j) for j in range(lvl + 1)],
                            )
                        elif ram_level is not None and lvl >= ram_level:
                            box = self._box(lvl, name)
                            if lvl > ram_level:
                                reduced = reduce_region(
                                    ram[name],
                                    self._box(lvl - 1, name),
                                    self._stride(lvl, name),
                                    dst.shape,
                                    self.method,
                                    fill,
                                )
                                assert reduced is not None
                                ram[name], box = reduced
                            futures += write_block(
                                ram[name],
                                dst,
                                ex,
                                box=box,
                                on_region=on_region,
                                timer=timer,
                                skip_fill=self._skip_fill,
                                round_step=steps.get(lvl),
                                round_fill=fill,
                            )
                        else:
                            futures += self._write_var(
                                dsts[lvl - 1][name]
                                if lvl - 1 in dsts
                                else cast(zarr.Array, root[f"{lvl - 1}/{name}"]),
                                dst,
                                lvl,
                                name,
                                executor=ex,
                                on_region=on_region,
                                timer=timer,
                            )
                    try:
                        for future in futures:
                            future.result()
                    except BaseException:
                        # fail fast: without this the pool exit runs every
                        # queued tile before the error surfaces
                        ex.shutdown(cancel_futures=True)
                        raise

                if timer is not None:
                    all_stats[str(lvl)] = {
                        "workers": workers,
                        "region_shapes": passes[lvl]["region_shapes"],
                        "wall_s": round(perf_counter() - t_level, 3),
                        **timer.as_dict(),
                    }
        return all_stats if stats else None

    def _setup_level(
        self, root: zarr.Group, store: Any, lvl: int
    ) -> dict[str, zarr.Array]:
        """Write level ``lvl``'s coords, non-spatial vars and attrs; return its
        coarsened arrays, created (or grown, for an append) and ready to fill."""
        coarsened_vars = self._coarsened_vars()
        template = self.level_templates[lvl]
        # coords + non-spatial vars + level attrs via xarray
        side = template.drop_vars(coarsened_vars)
        p = self._partial
        if p is None:
            level_enc = self.encoding[f"/{lvl}"]
            side.to_zarr(
                store,
                group=str(lvl),
                mode="a",
                zarr_format=3,
                consolidated=False,
                encoding={
                    name: enc
                    for name, enc in level_enc.items()
                    if name in side.variables
                },
            )
        else:
            # vars without the dim stay as stored; xarray keeps the
            # store's encoding (and refuses a new one) for the rest.
            # Runs before the level's arrays grow, so xarray sees
            # consistent dim lengths.
            side = side.drop_vars(
                [v for v in side.variables if p.dim not in side[v].dims]
            )
            stop = p.start + template.sizes[p.dim]
            if side.variables:
                # xarray replaces the group's attrs with those of `side`; put
                # them back even if it fails, or a retry would not find them
                stored_attrs = root[str(lvl)].attrs.asdict()
                try:
                    side.to_zarr(
                        store,
                        group=str(lvl),
                        mode="a",
                        zarr_format=3,
                        consolidated=False,
                        append_dim=p.dim if p.append else None,
                        region=None if p.append else {p.dim: slice(p.start, stop)},
                    )
                finally:
                    root[str(lvl)].attrs.put(stored_attrs)
        level_group = cast(zarr.Group, root[str(lvl)])
        old, new = level_group.attrs.asdict(), level_group_attrs(self.attrs, lvl)
        level_group.attrs.put(replace_geozarr_attrs(old, new))
        return {name: self._dst(level_group, lvl, name) for name in coarsened_vars}

    def _write_var(
        self,
        src: zarr.Array,
        dst: zarr.Array,
        lvl: int,
        name: str,
        *,
        executor: ThreadPoolExecutor,
        on_region: Callable[[], None] | None,
        timer: RegionTimer | None = None,
    ) -> list[Future[None]]:
        """Block-reduce level ``lvl - 1`` of ``name`` (``src``) into ``dst``."""
        return downsample_level(
            src,
            dst,
            stride=self._stride(lvl, name),
            method=self.method,
            fill_value=_to_python(self.fill_values.get(name)),
            executor=executor,
            on_region=on_region,
            timer=timer,
            box=self._box(lvl, name),
            skip_fill=self._skip_fill,
            round_step=self.round_to.get(name, {}).get(lvl),
        )

    def _check_round_to(self, coarsened_vars: list[str]) -> None:
        """Raise if ``round_to`` names an unknown variable or level, a bad
        step, or a variable that is not stored as floats."""
        for name, steps in self.round_to.items():
            if name not in coarsened_vars:
                raise ValueError(
                    f"round_to names {name!r}, which is not a coarsened "
                    f"variable (have: {coarsened_vars})"
                )
            dtype = self.level_templates[0][name].dtype
            if dtype.kind != "f" or name in self.packing:
                raise TypeError(
                    f"round_to needs a float variable; {name!r} is stored as "
                    f"{'CF-packed integers' if name in self.packing else dtype}"
                )
            for lvl, step in steps.items():
                if lvl not in self.level_templates:
                    raise ValueError(
                        f"round_to[{name!r}] names level {lvl}; the pyramid "
                        f"has levels 0..{self.levels - 1}"
                    )
                if not (math.isfinite(step) and step > 0):
                    raise ValueError(
                        f"round_to[{name!r}][{lvl}] = {step!r}; need a finite step > 0"
                    )

    def _rounded_parents(
        self, write_levels: list[int], tile_k: int, ram_level: int | None
    ) -> dict[str, list[int]]:
        """Per variable, the levels to be block-reduced from a parent that
        ``round_to`` rounds in the store."""
        out: dict[str, list[int]] = {}
        for name, steps in self.round_to.items():
            bad = [
                lvl
                for lvl in write_levels
                if lvl > max(tile_k, 0)
                and (ram_level is None or lvl < ram_level)
                and lvl - 1 in steps
            ]
            if bad:
                out[name] = bad
        return out

    @property
    def _skip_fill(self) -> bool:
        # a region rewrite must overwrite old values even with all-fill blocks
        return self._partial is None or self._partial.append

    def _dst(self, level_group: zarr.Group, lvl: int, name: str) -> zarr.Array:
        """The array to write: created fresh, or the stored one for an
        append/region write, grown along the dim when appending."""
        if self._partial is None:
            return self._create_dst(level_group, lvl, name)
        arr = cast(zarr.Array, level_group[name])
        if self._partial.append:
            box = self._box(lvl, name)
            arr.resize(tuple(max(n, b.stop) for n, b in zip(arr.shape, box)))
        return arr

    def _undo_append(self, store: Any) -> None:
        """Cut every array a failed append grew back to its old length. All
        levels grow before any data is written, so otherwise their lengths
        agree and a retry would append past a gap."""
        p = self._partial
        assert p is not None
        root = zarr.open_group(store, mode="r+", zarr_format=3, use_consolidated=False)
        for lvl, template in self.level_templates.items():
            for name, var in template.variables.items():
                path = f"{lvl}/{name}"
                if p.dim not in var.dims or path not in root:
                    continue
                arr = cast(zarr.Array, root[path])
                axis = var.dims.index(p.dim)
                n = arr.shape[axis]
                if n <= p.start:
                    continue
                # resize drops whole shards only: clear the one the old end
                # falls in, or a retry that skips all-fill blocks would expose it
                step = (arr.shards or arr.chunks)[axis]
                edge = min(n, math.ceil(p.start / step) * step)
                if edge > p.start:
                    arr[(slice(None),) * axis + (slice(p.start, edge),)] = (
                        arr.fill_value
                    )
                arr.resize((*arr.shape[:axis], p.start, *arr.shape[axis + 1 :]))

    def _partial_plan(
        self,
        store: Any,
        mode: str,
        levels: list[int] | None,
        append_dim: str | None,
        region: dict[str, slice] | None,
    ) -> Pyramid:
        """Check an append/region write against the store, before writing
        anything, and return the plan that does it: this one, on the store's
        chunks and shards, offset along the dim."""
        if append_dim is not None and region is not None:
            raise ValueError("pass append_dim or region, not both")
        if mode != "a":
            raise ValueError(f"append_dim/region need mode='a', got mode={mode!r}")
        if levels is not None:
            raise ValueError("append_dim/region write every level; drop 'levels'")
        sel: slice | None = None
        if region is not None:
            if len(region) != 1:
                raise ValueError(f"region must name one dim, got {list(region)}")
            ((dim, sel),) = region.items()
        else:
            dim = cast(str, append_dim)
        if dim in (self.x_dim, self.y_dim) or dim not in self.source.dims:
            raise ValueError(
                f"{dim!r} must be a non-spatial dim of the source "
                f"(dims {list(self.source.dims)})"
            )
        n = self.source.sizes[dim]
        if sel is not None and not (
            isinstance(sel, slice)
            and sel.step in (None, 1)
            and isinstance(sel.start, numbers.Integral)
            and isinstance(sel.stop, numbers.Integral)
            and 0 <= sel.start
            and sel.stop - sel.start == n
        ):
            raise ValueError(
                f"region[{dim!r}] must be slice(a, a + {n}), the source length; "
                f"got {sel!r}"
            )
        if sel is not None:
            sel = slice(int(sel.start), int(sel.stop))
        names = [v for v in self._coarsened_vars() if dim in self.source[v].dims]
        if not names:
            raise ValueError(f"no spatial variable has dim {dim!r}")

        root = zarr.open_group(store, mode="r", zarr_format=3, use_consolidated=False)
        encoding = {k: dict(v) for k, v in self.encoding.items()}
        lengths = set()
        keys = ("scale_factor", "add_offset")
        for lvl, template in self.level_templates.items():
            if str(lvl) not in root:
                raise ValueError(f"store has no level {lvl}")
            arrays = dict(cast(zarr.Group, root[str(lvl)]).arrays())
            for n, a in arrays.items():
                old_fill = a.attrs.get("_FillValue")
                if a.dtype.kind == "f" and isinstance(old_fill, (int, float)):
                    raise ValueError(
                        f"store array '{lvl}/{n}' has the plain number {old_fill!r} as "
                        "its _FillValue attribute, as topozarr 0.4.3 and earlier wrote "
                        "it, and xarray cannot open that. Repair it on every level: "
                        "arr.attrs['_FillValue'] = xarray.backends.zarr.FillValueCoder"
                        f".encode({old_fill!r}, arr.dtype)"
                    )
            in_store = {
                n
                for n, a in arrays.items()
                if dim in (getattr(a.metadata, "dimension_names", None) or ())
            }
            in_source = {str(n) for n, v in template.variables.items() if dim in v.dims}
            missing = sorted(in_source - in_store)
            # an append must grow them all; a region may rewrite only some
            extra = sorted(in_store - in_source) if sel is None else []
            if missing or extra:
                raise ValueError(
                    f"variables along {dim!r} differ at level {lvl}: "
                    f"only in the source {missing}, only in the store {extra}"
                )
            for name in names:
                path = f"{lvl}/{name}"
                arr = cast(zarr.Array, root[path])
                da = template[name]
                axis = da.dims.index(dim)
                got = {
                    # v3-only field; the group was opened with zarr_format=3
                    "dims": tuple(getattr(arr.metadata, "dimension_names", None) or ()),
                    "dtype": arr.dtype,
                    "shape": arr.shape[:axis] + arr.shape[axis + 1 :],
                    **{k: arr.attrs.get(k) for k in keys},
                }
                want = {
                    "dims": tuple(str(d) for d in da.dims),
                    "dtype": da.dtype,
                    "shape": da.shape[:axis] + da.shape[axis + 1 :],
                    **{k: _to_python(da.attrs.get(k)) for k in keys},
                }
                bad = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
                fill = _to_python(self.fill_values.get(name))
                if fill is not None and not np.array_equal(
                    arr.fill_value, fill, equal_nan=True
                ):
                    bad["fill_value"] = (arr.fill_value, fill)
                if bad:
                    detail = "; ".join(
                        f"{k}: store {g!r}, pyramid {w!r}" for k, (g, w) in bad.items()
                    )
                    hint = (
                        "; its coarser levels may have averaged no-data values: "
                        "rebuild the store with mode='w'"
                        if "fill_value" in bad
                        else ""
                    )
                    raise ValueError(
                        f"store array {path!r} does not match ({detail}){hint}"
                    )
                lengths.add(arr.shape[axis])
                encoding[f"/{lvl}"][name] = {
                    **encoding[f"/{lvl}"][name],
                    "chunks": arr.chunks,
                    "shards": arr.shards,
                }
        if len(lengths) != 1:
            raise ValueError(f"store levels disagree on the length of {dim!r}")
        (length,) = lengths
        if sel is not None and sel.stop > length:
            raise ValueError(f"region {dim}={sel} is past the stored length {length}")

        stored = xr.open_zarr(
            store, group="0", consolidated=False, zarr_format=3, chunks=None
        )
        root_attrs = root.attrs.asdict()
        _check_georeference(root_attrs, stored, self)
        if dim in self.source.coords:
            new = self.source[dim].values
            old = stored[dim].values
            if sel is not None and not np.array_equal(old[sel], new):
                raise ValueError(f"stored {dim!r} over {sel} differs from the source's")
            # an older step appended at the end leaves the index unsorted
            if sel is None and new.size and old.size and new.min() <= old.max():
                raise ValueError(
                    f"source {dim!r} values overlap or precede the store's; "
                    "append only later steps, use region= to rewrite stored ones"
                )

        side = {
            v: _decoded(str(v), var)
            for v, var in self.source.variables.items()
            if dim in var.dims and v not in names
        }
        for v, var in side.items():
            dtype = cast(zarr.Array, root[f"0/{v}"]).dtype
            _check_values_fit(str(v), var, stored[v].variable, dtype)
        templates = {}
        for lvl, template in self.level_templates.items():
            templates[lvl] = template.copy()
            for v, var in side.items():
                if var is not self.source.variables[v]:
                    templates[lvl][v] = var  # every level holds the same values

        # the same CRS, but maybe spelled differently: keep the store's spelling
        attrs = self.attrs
        if stored_crs := _stored_crs(root_attrs):
            # same key order as a first write: an undone append restores the bytes
            attrs = {
                "zarr_conventions": attrs["zarr_conventions"],
                **crs_attrs(stored_crs),
                **{k: v for k, v in attrs.items() if not k.startswith("proj:")},
            }
        plan = replace(
            self,
            encoding=encoding,
            attrs=attrs,
            level_templates=templates,
        )
        plan._partial = _Partial(dim, length if sel is None else sel.start, sel is None)
        return plan

    def _stride(self, lvl: int, name: str) -> tuple[int, ...]:
        """Per-axis stride coarsening ``lvl-1`` into ``lvl`` for one variable."""
        step = self._step(lvl)
        return tuple(
            step if d in (self.x_dim, self.y_dim) else 1
            for d in self.level_templates[lvl][name].dims
        )

    def _create_dst(self, level_group: zarr.Group, lvl: int, name: str) -> zarr.Array:
        template_da = self.level_templates[lvl][name]
        source_da = self.source[name]
        fill = _to_python(self.fill_values.get(name))

        attrs = _to_python(dict(template_da.attrs))
        missing = np.asarray(attrs.get("missing_value"))
        if missing.dtype.kind == "f" and not np.isfinite(missing).all():
            # not valid JSON, so browsers would refuse the store
            del attrs["missing_value"]
            if template_da.dtype.kind == "f":  # an integer never equals it
                attrs["_FillValue"] = fill
        if "_FillValue" in attrs and template_da.dtype.kind == "f":
            # xarray's own spelling; it cannot open a store with a plain number
            attrs["_FillValue"] = FillValueCoder.encode(
                attrs["_FillValue"], template_da.dtype
            )
        # never empty: the CRS is one
        extra_coords = [str(c) for c in source_da.coords if c not in source_da.dims]
        attrs["coordinates"] = " ".join(extra_coords)

        enc = self.encoding[f"/{lvl}"][name]
        # codecs set on pyramid.encoding; absent keys keep zarr's "auto" defaults
        codecs = {
            k: enc[k] for k in ("compressors", "filters", "serializer") if k in enc
        }
        return level_group.create_array(
            name=name,
            shape=template_da.shape,
            dtype=template_da.dtype,
            chunks=enc["chunks"],
            shards=enc.get("shards"),
            dimension_names=[str(d) for d in template_da.dims],
            attributes=attrs,
            fill_value=fill,
            overwrite=True,
            **codecs,
        )

    def _fill_of(self, name: str) -> float | int | None:
        """The variable's fill value, or None when there is nothing to mask.

        A NaN fill is reported as None: ``xarray.coarsen`` already skips NaN
        for float dtypes, so masking and restoring it would be a no-op.
        """
        fill = self.fill_values.get(name)
        if fill is None or (isinstance(fill, float) and math.isnan(fill)):
            return None
        return fill

    def _is_coarsened(self, da: xr.DataArray) -> bool:
        """True for variables a coarsen actually touches; ``create_pyramid`` only
        lets numeric ones through. The rest pass through unchanged."""
        return bool({self.x_dim, self.y_dim} & set(da.dims))

    def _prepare(self, ds: xr.Dataset) -> xr.Dataset:
        """Mask fill values to NaN and promote to f8 before coarsening.

        ``xarray.coarsen`` has no notion of ``_FillValue``; without the mask it
        averages the sentinel in as data, while the kernel skips it. The f8
        promotion matches the kernel's accumulator, so f4 input agrees to the
        bit instead of drifting by a ULP.
        """
        return ds.assign(
            {
                str(name): (
                    da if (f := self._fill_of(str(name))) is None else da.where(da != f)
                ).astype("f8")
                for name, da in ds.data_vars.items()
                if self._is_coarsened(da)
            }
        )

    def _restore(self, ds: xr.Dataset, dtypes: dict[str, Any]) -> xr.Dataset:
        """Undo the masking and the f8 promotion, matching the kernel's cast.

        Order matters: ``fillna`` must precede the cast, since NaN cannot
        survive into an integer dtype, and the clip must too -- the kernel
        saturates an out-of-range accumulator (an integer ``sum``) where a bare
        numpy cast would wrap. Casting back also keeps ``self.encoding`` (sized
        from the source itemsize) correct for this path.
        """
        restored = {}
        for name, da in ds.data_vars.items():
            if not self._is_coarsened(self.source[name]):
                continue
            dtype = dtypes[str(name)]
            fill = self._fill_of(str(name))
            if fill is not None:
                da = da.fillna(fill)
            if np.issubdtype(dtype, np.integer):
                info = np.iinfo(dtype)
                # 64-bit bounds are not f8-representable: iinfo.max rounds up
                # past the dtype, so clip to the nearest f8 inside the range
                hi = (
                    np.nextafter(float(info.max), 0.0)
                    if dtype.itemsize == 8
                    else info.max
                )
                da = da.round().clip(info.min, hi)
            restored[str(name)] = da.astype(dtype)
        return ds.assign(restored)

    def _coarsen_chain(self) -> list[xr.Dataset]:
        """Lazily-chained coarsened datasets, one per level (xarray.coarsen).

        Each level coarsens the previous one by the per-step ratio
        ``factors[i] // factors[i-1]`` along both spatial dims, then restores
        the source dtype and fill value so the values match ``write``.

        Every variable is promoted to ``f8`` for the duration of each coarsen
        (matching the kernel's accumulator; 8x memory on ``u1``) and cast
        straight back -- the promotion is never materialized on the source.
        """
        if self.method != "nearest" and self.method not in XR_COARSEN_METHODS:
            raise NotImplementedError(
                f"as_datatree cannot express method {self.method!r}: xarray.coarsen "
                "has no such reduction. Use Pyramid.write, which runs the kernel."
            )
        source = self.source.assign(
            {n: p.repack(self.source[n]) for n, p in self.packing.items()}
        )
        dtypes = {str(n): da.dtype for n, da in source.data_vars.items()}
        ds_chain: list[xr.Dataset] = [source]
        for lvl in range(1, self.levels):
            step = self._step(lvl)
            prev = ds_chain[-1]
            if self.method == "nearest":
                coarsened = self._decimate(prev, step)
            else:
                coarsened = getattr(
                    self._prepare(prev).coarsen(
                        {self.x_dim: step, self.y_dim: step}, boundary="trim"
                    ),
                    self.method,
                )()
                coarsened = self._restore(coarsened, dtypes)
            ds_chain.append(coarsened)
        return ds_chain

    def _decimate(self, ds: xr.Dataset, step: int) -> xr.Dataset:
        """Corner-pick every ``step``-th cell (xarray.coarsen has no nearest).

        Data is strided over floor(n/step) windows to match trim semantics.
        Spatial coords are replaced by their window means so they stay cell
        centers, matching the level templates written by ``write``.
        """
        sel = {
            dim: slice(0, (ds.sizes[dim] // step) * step, step)
            for dim in (self.x_dim, self.y_dim)
        }
        out = ds.isel(sel)
        coords = {}
        for name, coord in ds.coords.items():
            if coord.ndim == 1 and coord.dims[0] in (self.x_dim, self.y_dim):
                mean = coord.coarsen({coord.dims[0]: step}, boundary="trim").mean()
                coords[str(name)] = mean.assign_attrs(coord.attrs)
        return out.assign_coords(coords)

    def as_datatree(self) -> xr.DataTree:
        """Return a lazy DataTree with all pyramid levels coarsened via xarray.

        Each level is produced by chaining ``xarray.coarsen`` operations on the
        source dataset. If the source is Dask-backed, the returned tree is fully
        lazy — suitable for writing on a Dask distributed cluster or with
        icechunk. Use ``self.encoding`` (already shaped for ``DataTree.to_zarr``)
        to apply the recommended chunks and shards:

        ```python
        dt = pyramid.as_datatree()
        dt.to_zarr(store, zarr_format=3, consolidated=False,
                   encoding=pyramid.encoding)
        ```

        Deep levels of a Dask-backed source can outrun the chunk band that
        ``recommend_encoding`` flexes to (see its ``Note``); if ``to_zarr``
        raises on ``safe_chunks``, pass ``align_chunks=True``. Don't pass
        ``safe_chunks=False``: parallel writes to one shard can lose data.

        Values match [write][topozarr.pyramid.Pyramid.write] exactly, source
        dtype and ``_FillValue`` included, at the cost of an ``f8`` intermediate
        through each coarsen. The exception is an ``f8`` source, where `mean` and
        `sum` can differ in the last digits (window summation order).
        CF-packed sources come back packed (integer dtype, ``scale_factor`` /
        ``add_offset`` in attrs), matching ``write``; a packed source that is
        not Dask-backed is loaded whole.

        Raises:
            NotImplementedError: If ``method`` has no ``xarray.coarsen``
                equivalent, or ``round_to`` is set. Use `write` for those.
        """
        if self.round_to:
            raise NotImplementedError("round_to is applied only by write")
        ds_chain = self._coarsen_chain()

        root_ds = xr.Dataset(attrs=self.attrs)
        children = {}
        for lvl in range(self.levels):
            ds = ds_chain[lvl].copy()
            ds.attrs = replace_geozarr_attrs(
                ds.attrs, level_group_attrs(self.attrs, lvl)
            )
            children[str(lvl)] = xr.DataTree(ds)
        return xr.DataTree(root_ds, children=children)

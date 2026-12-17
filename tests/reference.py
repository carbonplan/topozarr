"""What a pyramid should contain, computed without topozarr or its kernel.

``reduce_ref`` and ``levels_ref`` are a plain numpy statement of the coarsening
rules. ``test_kernel.py`` checks them against ``xarray.coarsen`` and worked
examples; every other module may then use them as the expected answer.
"""

import os
from typing import Any

import numpy as np
import xarray as xr
import xproj  # noqa: F401 - registers .proj accessor
import zarr
from hypothesis import settings
from zarr.storage import MemoryStore

XR_METHODS = ("mean", "max", "min", "sum")


def examples(n: int) -> settings:
    """Search ``n`` examples, times ``HYPOTHESIS_SCALE`` for a deeper look."""
    return settings(max_examples=n * int(os.environ.get("HYPOTHESIS_SCALE", "1")))


def reduce_ref(
    a: np.ndarray,
    stride: tuple[int, ...],
    method: str,
    fill: float | int | None = None,
    skipna: bool = True,
) -> np.ndarray:
    """Reduce each ``stride`` window of ``a``, dropping trailing partial windows.

    Exact: integers accumulate as Python ints, floats in f8 in row-major order.
    """
    win = tuple(min(s, n) for s, n in zip(stride, a.shape))
    out = tuple(max(n // s, 1) for s, n in zip(stride, a.shape))
    trimmed = a[tuple(slice(0, o * w) for o, w in zip(out, win))]
    split = trimmed.reshape([n for pair in zip(out, win) for n in pair])
    nd = a.ndim
    cells = split.transpose([*range(0, 2 * nd, 2), *range(1, 2 * nd, 2)])
    rows = cells.reshape(int(np.prod(out)), -1)
    return np.array(
        [_reduce_one(r, method, fill, skipna) for r in rows], dtype=a.dtype
    ).reshape(out)


def _reduce_one(row: np.ndarray, method: str, fill: Any, skipna: bool) -> Any:
    if method == "nearest":
        return row[0]
    is_int = row.dtype.kind in "iu"
    keep = row
    if skipna:
        keep = keep[keep == keep]
        if fill is not None and fill == fill:
            keep = keep[keep != row.dtype.type(fill)]
    elif not is_int and np.isnan(row).any():
        return np.nan
    if method != "sum" and keep.size == 0:
        return np.nan if fill is None else fill
    if method == "max":
        return keep.max()
    if method == "min":
        return keep.min()
    if method == "mode":
        values, counts = np.unique(keep, return_counts=True)  # sorted: lowest wins
        return values[counts.argmax()]
    if not is_int:
        total = 0.0
        for v in keep.tolist():
            total += v
        with np.errstate(over="ignore"):
            return row.dtype.type(total if method == "sum" else total / keep.size)
    total = sum(int(v) for v in keep)
    if method == "sum":
        info = np.iinfo(row.dtype)
        return min(max(total, int(info.min)), int(info.max))
    floor, rest = divmod(total, keep.size)
    up = 2 * rest > keep.size or (2 * rest == keep.size and floor % 2)
    return floor + int(up)


def levels_ref(
    data: np.ndarray,
    dims: tuple[str, ...],
    factors: list[int],
    method: str,
    fill: float | int | None = None,
    spatial: tuple[str, str] = ("x", "y"),
) -> list[np.ndarray]:
    """Every level of one variable, each reduced from the one before."""
    out = [data]
    for prev, cur in zip(factors, factors[1:]):
        stride = tuple(cur // prev if d in spatial else 1 for d in dims)
        out.append(reduce_ref(out[-1], stride, method, fill))
    return out


def raster(
    data: np.ndarray,
    dims: tuple[str, ...] = ("y", "x"),
    *,
    name: str = "v",
    fill: float | int | None = None,
    crs: str | None = "EPSG:4326",
    north_up: bool = False,
) -> xr.Dataset:
    """Dataset of one variable on a 1-unit grid; every dim has a coordinate."""
    coords = {d: np.arange(float(n)) for d, n in zip(dims, data.shape)}
    if north_up:
        coords["y"] = coords["y"][::-1]
    attrs = {} if fill is None else {"_FillValue": fill}
    ds = xr.Dataset({name: (dims, data, attrs)}, coords=coords)
    return ds if crs is None else ds.proj.assign_crs(spatial_ref=crs)


def noise(shape: tuple[int, ...], dtype: str = "f4", seed: int = 0) -> np.ndarray:
    """Values in quarter steps, so f8 sums are exact in any order."""
    v = np.random.default_rng(seed).integers(0, 400, shape)
    return (v / 4 if np.dtype(dtype).kind == "f" else v % 100).astype(dtype)


def written(pyramid: Any, store: Any = None, **kw: Any) -> Any:
    """Write ``pyramid`` and return its store."""
    store = MemoryStore() if store is None else store
    pyramid.write(store, **kw)
    return store


def read(store: Any, level: int, name: str = "v") -> np.ndarray:
    """Stored values. Not through xarray, which would mask the fill value."""
    return zarr.open_array(store, path=f"{level}/{name}", mode="r")[...]


def stored_bytes(store: MemoryStore) -> dict[str, bytes]:
    return {k: v.to_bytes() for k, v in store._store_dict.items()}

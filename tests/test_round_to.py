"""Pyramid.round_to: per-level rounding as shards are written."""

import dask.array
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from reference import raster, read, written
from zarr.storage import MemoryStore

from topozarr.coarsen import create_pyramid
from topozarr.engine import round_block

LEVELS = 4
# tile pass over every level / tile pass + in-memory level 3
BUDGETS = {"tiles": (None, 3, None), "ram": (4096, 2, 3)}


def _values(shape: tuple[int, ...], dtype: str) -> np.ndarray:
    return (np.random.default_rng(0).normal(0, 100, shape)).astype(dtype)


def _pyramid(ds: xr.Dataset, **kw) -> object:
    pyramid = create_pyramid(ds, levels=LEVELS, **kw)
    for enc in pyramid.encoding.values():
        enc["v"] = {"chunks": (4, 4), "shards": (8, 8)}
    return pyramid


def _write(pyramid, budget: int | None, **kw) -> MemoryStore:
    wkw = (
        {"max_workers": 1}
        if budget is None
        else {"max_workers": 1, "max_region_bytes": budget}
    )
    return written(pyramid, **wkw, **kw)


def _assert_rounded(ds, steps, budget, fill=None):
    plain, rounded = _pyramid(ds), _pyramid(ds)
    rounded.round_to["v"] = steps
    a, b = _write(plain, budget), _write(rounded, budget)
    for lvl in range(LEVELS):
        want = read(a, lvl)
        if lvl in steps:
            want = round_block(want, steps[lvl], fill)
        got = read(b, lvl)
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)
    return a, b


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("path", list(BUDGETS))
def test_every_level_matches_rounded_unrounded(dtype, path):
    budget, tile_k, ram_level = BUDGETS[path]
    if budget is not None:
        budget *= np.dtype(dtype).itemsize // 4  # same plan for f4 and f8
    ds = raster(_values((64, 64), dtype))
    plan = _pyramid(ds).summary(
        max_workers=1, **({} if budget is None else {"max_region_bytes": budget})
    )
    assert (plan["tile_k"], plan["ram_level"]) == (tile_k, ram_level)
    _assert_rounded(ds, {lvl: 0.5 for lvl in range(1, LEVELS)}, budget)


def test_level_by_level_rounds_from_unrounded_parent():
    # budget 1: every level above 0 is reduced from the store; round only the top
    ds = raster(_values((64, 64), "f4"))
    plan = _pyramid(ds).summary(max_workers=1, max_region_bytes=1)
    assert (plan["tile_k"], plan["ram_level"]) == (0, None)
    _assert_rounded(ds, {LEVELS - 1: 2.0}, 1)


def test_rounded_parent_on_store_path_raises_before_writing():
    ds = raster(_values((64, 64), "f4"))
    pyramid = _pyramid(ds)
    pyramid.round_to["v"] = {1: 0.5}
    store = MemoryStore()
    with pytest.raises(ValueError, match=r"\{'v': \[2\]\}.*max_region_bytes"):
        pyramid.write(store, max_workers=1, max_region_bytes=1)
    assert not store._store_dict


def test_partial_levels_with_rounded_parent_raise():
    ds = raster(_values((64, 64), "f4"))
    pyramid = _pyramid(ds)
    store = _write(pyramid, None)
    pyramid.round_to["v"] = {1: 0.5}
    with pytest.raises(ValueError, match=r"\[2\]"):
        pyramid.write(store, mode="a", levels=[2], max_workers=1)


@pytest.mark.parametrize("fill", [np.nan, -9999.0, 0.0])
@pytest.mark.parametrize("path", list(BUDGETS))
def test_nodata_mask_unchanged(fill, path):
    v = _values((64, 64), "f4")
    v[:20, :20] = fill
    v[40:, 40:] = 0.2  # rounds onto 0 at step 0.5
    ds = raster(v, fill=fill)
    steps = {lvl: 0.5 for lvl in range(LEVELS)}
    a, b = _assert_rounded(ds, steps, BUDGETS[path][0], fill)
    for lvl in range(LEVELS):
        x, y = read(a, lvl), read(b, lvl)
        mask = np.isnan(x) if np.isnan(fill) else x == fill
        np.testing.assert_array_equal(
            mask, np.isnan(y) if np.isnan(fill) else y == fill
        )
    if fill == 0.0:
        assert (read(b, 0)[40:, 40:] == np.float32(0.2)).all()


def test_source_unchanged():
    v = _values((64, 64), "f4")
    ds = raster(v.copy())
    pyramid = _pyramid(ds)
    pyramid.round_to["v"] = {lvl: 0.5 for lvl in range(LEVELS)}
    _write(pyramid, None)
    np.testing.assert_array_equal(ds.v.values, v)


def test_append_rounds_new_steps():
    nt = 6
    v = _values((nt, 32, 32), "f4")
    ds = raster(v, ("t", "y", "x")).assign_coords(
        t=pd.date_range("2020-01-01", periods=nt)
    )
    steps = {lvl: 0.5 for lvl in range(1, 3)}

    def plan(part):
        p = create_pyramid(part, levels=3, target_chunk_bytes=2048, chunks_per_shard=2)
        p.round_to["v"] = steps
        return p

    store = MemoryStore()
    plan(ds.isel(t=slice(0, 4))).write(store, max_workers=2)
    plan(ds.isel(t=slice(4, nt))).write(store, mode="a", append_dim="t", max_workers=2)
    whole = plan(ds)
    whole.round_to = {}
    ref = written(whole, max_workers=2)
    for lvl in range(3):
        want = read(ref, lvl)
        if lvl in steps:
            want = round_block(want, steps[lvl])
        np.testing.assert_array_equal(read(store, lvl), want)


@pytest.mark.parametrize(
    ("round_to", "err", "match"),
    [
        ({"w": {1: 0.5}}, ValueError, "not a coarsened"),
        ({"v": {9: 0.5}}, ValueError, "level 9"),
        ({"v": {1: 0.0}}, ValueError, "finite step"),
        ({"v": {1: -1.0}}, ValueError, "finite step"),
        ({"v": {1: float("inf")}}, ValueError, "finite step"),
        ({"v": {1: float("nan")}}, ValueError, "finite step"),
    ],
)
def test_bad_round_to_raises_before_writing(round_to, err, match):
    pyramid = _pyramid(raster(_values((64, 64), "f4")))
    pyramid.round_to = round_to
    store = MemoryStore()
    with pytest.raises(err, match=match):
        pyramid.write(store, max_workers=1)
    assert not store._store_dict


def test_integer_and_packed_raise():
    ints = _pyramid(raster(np.arange(64 * 64, dtype="i4").reshape(64, 64)))
    ints.round_to["v"] = {1: 1.0}
    with pytest.raises(TypeError, match="int32"):
        ints.write(MemoryStore())

    ds = raster(_values((64, 64), "f4"))
    ds.v.encoding = {"dtype": "int16", "scale_factor": 0.1, "_FillValue": -32768}
    packed = create_pyramid(ds, levels=LEVELS)
    assert "v" in packed.packing
    packed.round_to["v"] = {1: 1.0}
    with pytest.raises(TypeError, match="CF-packed"):
        packed.write(MemoryStore())


def test_as_datatree_refuses_round_to():
    pyramid = _pyramid(raster(_values((64, 64), "f4")))
    pyramid.round_to["v"] = {1: 0.5}
    with pytest.raises(NotImplementedError, match="round_to"):
        pyramid.as_datatree()


def test_empty_round_to_matches_default():
    ds = raster(_values((64, 64), "f4"))
    a = _write(_pyramid(ds), 4096)
    p = _pyramid(ds)
    p.round_to = {"v": {}}
    b = _write(p, 4096)
    assert {k: v.to_bytes() for k, v in a._store_dict.items()} == {
        k: v.to_bytes() for k, v in b._store_dict.items()
    }


@pytest.mark.parametrize(("budget", "bad"), [(None, [3, 4, 5]), (2200 * 2**20, [])])
def test_conus_plan(budget, bad):
    """Plan only, no pixels: the CONUS DEM layout from the rounding handoff."""
    shape = (280800, 637200)
    data = dask.array.zeros(shape, dtype="f4", chunks=(360 * 40, 360 * 40))
    ds = raster(data)
    pyramid = create_pyramid(ds, levels="auto")
    assert pyramid.levels == 11
    for enc in pyramid.encoding.values():
        enc["v"] = {"chunks": (360, 360), "shards": (1440, 1440)}
    pyramid.round_to["v"] = {lvl: 0.5 for lvl in range(1, pyramid.levels)}
    kw = {"max_workers": 24} | ({} if budget is None else {"max_region_bytes": budget})
    plan = pyramid.summary(**kw)
    levels = list(range(pyramid.levels))
    got = pyramid._rounded_parents(levels, plan["tile_k"], plan["ram_level"])
    assert got == ({"v": bad} if bad else {})

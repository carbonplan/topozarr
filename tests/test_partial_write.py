"""Append / region writes along a non-spatial dim (issue #66)."""

import math
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from pyproj import CRS
from reference import levels_ref, noise, raster, read, stored_bytes, written
from xarray.backends.zarr import FillValueCoder
from zarr.storage import MemoryStore

from topozarr.coarsen import create_pyramid
from topozarr.engine import REGION_MEM_FACTOR, grid_regions

NT = 20
# small chunks: coarse levels get t shards > 1, so appends land mid-shard
KW = {"levels": 3, "target_chunk_bytes": 2048, "chunks_per_shard": 2}
# tile pass over every level, or (tiny budget) tile_k=0 + per-level passes
WRITE_KW = [{"max_workers": 4}, {"max_workers": 4, "max_region_bytes": 4096}]


def _source() -> xr.Dataset:
    v = noise((NT, 64, 64))
    v[:, :8, :8] = np.nan
    ds = raster(v, ("t", "y", "x")).assign_coords(
        t=pd.date_range("2020-01-01", periods=NT)
    )
    ds["elev"] = (("y", "x"), noise((64, 64)))  # spatial, but without t
    ds["count"] = ("t", np.arange(NT))  # t but not spatial: written by xarray
    return ds


@pytest.mark.parametrize(("start", "n"), [(7, 3), (7, 13), (5, 1)])
def test_partial_tiles_own_their_t_shards(start, n):
    # races are timing-dependent, so check the invariant: tiles at one spatial
    # position never share a t shard of any level they write
    ds = _source()
    store = MemoryStore()
    create_pyramid(ds.isel(t=slice(0, start)), **KW).write(store)
    plan = create_pyramid(ds.isel(t=slice(start, start + n)), **KW)._partial_plan(
        store, "a", None, "t", None
    )
    k, tiles = plan._tile_plan(list(range(plan.levels)), ["v"], 256 * 2**20, 1)
    assert k >= 1
    grid = [plan.encoding[f"/{lvl}"]["v"]["shards"][0] for lvl in range(k + 1)]
    # rounded up to whole shards, and no further
    assert tiles["v"][0] == math.ceil(n / math.lcm(*grid)) * math.lcm(*grid)
    seen: dict[tuple, set] = {}
    for region in grid_regions(tiles["v"], plan._box(0, "v")):
        t = region[0]
        for lvl in range(k + 1):
            s = plan.encoding[f"/{lvl}"]["v"]["shards"][0]
            ids = {(lvl, i) for i in range(t.start // s, (t.stop - 1) // s + 1)}
            owned = seen.setdefault(region[1:], set())
            assert not owned & ids, (region, lvl)
            owned |= ids


def _retyped(ds: xr.Dataset) -> xr.Dataset:
    return ds.assign(v=ds.v.fillna(0).astype("f8"))


@pytest.mark.parametrize(
    ("change", "kw", "match"),
    [
        (None, {"mode": "w", "append_dim": "t"}, "need mode='a', got mode='w'"),
        (None, {"append_dim": "x"}, "'x' must be a non-spatial dim"),
        (None, {"append_dim": "nope"}, "'nope' must be a non-spatial dim"),
        (None, {"append_dim": "t", "region": {"t": slice(0, 3)}}, "not both"),
        (None, {"append_dim": "t", "levels": [1, 2]}, "drop 'levels'"),
        (None, {"region": {"t": slice(0, 3), "z": slice(0, 1)}}, "must name one dim"),
        (
            None,
            {"region": {"t": slice(0, 5)}},
            r"slice\(a, a \+ 3\), the source length",
        ),
        (None, {"region": {"t": slice(-3, 0)}}, "source length"),
        (None, {"region": {"t": slice(None, 3)}}, "source length"),
        (None, {"region": {"t": slice(0, None)}}, "source length"),
        (None, {"region": {"t": slice(0, 3, 2)}}, "source length"),
        (None, {"region": {"t": 2}}, "source length"),
        (None, {"region": {"t": slice(15, 18)}}, "past the stored length 17"),
        (None, {"region": {"t": slice(0, 3)}}, "stored 't' over .* differs"),
        (
            lambda ds: ds.assign_coords(t=ds.t - np.timedelta64(1, "D")),
            {"append_dim": "t"},
            "overlap or precede",
        ),
        (
            lambda ds: ds.isel(x=slice(0, 60)),
            {"append_dim": "t"},
            "'0/v'.*shape: store",
        ),
        (_retyped, {"append_dim": "t"}, "dtype: store .*f4.*float64"),
        (lambda ds: ds.transpose("y", "t", "x"), {"append_dim": "t"}, "dims: store"),
        (
            lambda ds: ds.assign(v=ds.v.assign_attrs(_FillValue=-1.0)),
            {"append_dim": "t"},
            "fill_value: store .*nan.*, pyramid -1.0",
        ),
        (
            lambda ds: ds.assign(v=ds.v.assign_attrs(scale_factor=2)),
            {"append_dim": "t"},
            "scale_factor: store None, pyramid 2",
        ),
        (
            lambda ds: ds.assign(v=ds.v.assign_attrs(add_offset=2)),
            {"append_dim": "t"},
            "add_offset: store None, pyramid 2",
        ),
        (
            lambda ds: ds.isel(t=0).assign(count=ds["count"]),
            {"append_dim": "t"},
            "no spatial variable has dim 't'",
        ),
    ],
)
def test_partial_write_rejects_before_writing(change, kw, match):
    ds = _source()
    store = written(create_pyramid(ds.isel(t=slice(0, 17)), **KW))
    new = ds.isel(t=slice(17, NT))
    pyramid = create_pyramid(new if change is None else change(new), **KW)
    before = stored_bytes(store)
    with pytest.raises(ValueError, match=match):
        pyramid.write(store, **{"mode": "a", **kw})
    assert stored_bytes(store) == before


def test_partial_write_rejects_an_incomplete_store():
    ds = _source()
    pyramid = create_pyramid(ds.isel(t=slice(0, 17)), **KW)
    new = ds.isel(t=slice(17, NT))
    _rejects_append(written(pyramid, levels=[0, 1]), new, "store has no level 2")
    store = written(pyramid)
    arr = zarr.open_array(store, path="1/v")
    arr.resize((16, *arr.shape[1:]))
    _rejects_append(store, new, "disagree on the length of 't'")


def test_failed_region_write_can_be_repeated():
    """Nothing to undo: the lengths do not change."""

    class Flaky(MemoryStore):
        fail = False

        async def set(self, key, value):
            if self.fail and "/v/c/" in key:
                self.fail = False
                raise OSError("injected")
            return await super().set(key, value)

    ds = raster(noise((4, 16, 16)), ("t", "y", "x")).drop_vars("t")  # only v has t
    want = stored_bytes(written(create_pyramid(ds + 1, levels=3)))
    store = written(create_pyramid(ds, levels=3), Flaky())
    region = {"mode": "a", "region": {"t": slice(0, 4)}}
    store.fail = True
    with pytest.raises(OSError, match="injected"):
        written(create_pyramid(ds + 1, levels=3), store, **region)
    assert read(store, 0).shape[0] == 4
    written(create_pyramid(ds + 1, levels=3), store, **region)
    assert stored_bytes(store) == want


def test_failed_append_of_integers_leaves_the_fill_value():
    """The old end falls inside a shard, which has to be cleared by hand."""

    class Flaky(MemoryStore):
        fail = False

        async def set(self, key, value):
            if self.fail and key.startswith("2/v/c/"):
                self.fail = False
                raise OSError("injected")
            return await super().set(key, value)

    v = noise((4, 16, 16), "i2") + np.int16(1)
    ds = raster(v, ("t", "y", "x"), fill=-1)

    def plan(steps: slice):
        pyramid = create_pyramid(ds.isel(t=steps), levels=3)
        for enc in pyramid.encoding.values():
            enc["v"] = {"chunks": (4, 4, 4)}
        return pyramid

    store = written(plan(slice(0, 1)), Flaky())
    before = stored_bytes(store)
    store.fail = True
    with pytest.raises(OSError, match="injected"):
        written(plan(slice(1, 4)), store, mode="a", append_dim="t")
    assert stored_bytes(store) == before


@pytest.mark.parametrize("write_kw", WRITE_KW)
@pytest.mark.parametrize("coord", [True, False])
@pytest.mark.parametrize(
    ("part", "fail_at"),
    [("/v/c/", 1), ("/v/c/", 20), ("0/v/zarr.json", 1)],
    ids=["first-chunk", "later-chunk", "growing-the-array"],
)
def test_failed_append_is_undone(coord, write_kw, part, fail_at):
    class Flaky(MemoryStore):
        sets: int | None = None  # matching writes left before one fails

        async def set(self, key, value):
            if self.sets is not None and part in key:
                self.sets -= 1
                if self.sets == 0:
                    raise OSError("injected")
            return await super().set(key, value)

    ds = _source() if coord else _source().drop_vars("t")
    # t=7 is mid-shard on the coarse levels
    first, rest = ds.isel(t=slice(0, 7)), ds.isel(t=slice(7, NT))
    store = Flaky()
    create_pyramid(first, **KW).write(store)
    before = {k: v.to_bytes() for k, v in store._store_dict.items()}

    store.sets = fail_at
    with pytest.raises(OSError, match="injected"):
        create_pyramid(rest, **KW).write(store, mode="a", append_dim="t", **write_kw)
    assert {k: v.to_bytes() for k, v in store._store_dict.items()} == before

    # the retry holds no data where the failed one did
    rest["v"] = rest["v"].where(rest["x"] < 32)
    create_pyramid(rest, **KW).write(store, mode="a", append_dim="t", **write_kw)
    for lvl in ("0", "1", "2"):
        v = zarr.open_array(store, path=f"{lvl}/v")[:]
        assert v.shape[0] == NT
        assert np.isnan(v[7:, :, v.shape[2] // 2 :]).all()
        assert np.isfinite(v[7:, v.shape[1] // 2 :, : v.shape[2] // 2]).all()


def _no_count() -> xr.Dataset:
    # without a side data variable, spatial_ref is listed on the level group
    return _source().drop_vars("count")


@pytest.mark.regression("7fa806f")
@pytest.mark.parametrize(
    "kw",
    [{"append_dim": "t"}, {"region": {"t": slice(17, NT)}}],
    ids=["append", "region"],
)
def test_partial_write_keeps_group_attrs(kw):
    ds = _no_count().assign_attrs(title="first")
    store = MemoryStore()
    first = ds.isel(t=slice(0, 17)) if "append_dim" in kw else ds
    create_pyramid(first, **KW).write(store)
    before = [dict(zarr.open_group(store)[lvl].attrs) for lvl in "012"]
    assert all(a["coordinates"] == "spatial_ref" for a in before)
    new = ds.isel(t=slice(17, NT)).drop_attrs(deep=False)
    create_pyramid(new, **KW).write(store, mode="a", **kw)
    assert [dict(zarr.open_group(store)[lvl].attrs) for lvl in "012"] == before


@pytest.mark.regression("7fa806f")
@pytest.mark.filterwarnings("ignore:Consolidated metadata")
def test_append_to_consolidated_store():
    ds = _source()
    part = MemoryStore()
    create_pyramid(ds.isel(t=slice(0, 7)), **KW).write(part)
    zarr.consolidate_metadata(part)
    for sl in (slice(7, 10), slice(10, NT)):
        create_pyramid(ds.isel(t=sl), **KW).write(part, mode="a", append_dim="t")
        # a reader using the default must not see the old length
        assert zarr.open_group(part, mode="r")["0/v"].shape[0] == sl.stop
    want = levels_ref(ds.v.values, ds.v.dims, [1, 2, 4], "mean")
    for level in range(3):
        np.testing.assert_array_equal(read(part, level), want[level])


def _rejects_append(store: MemoryStore, new: xr.Dataset, match: str) -> None:
    before = dict(store._store_dict)
    with pytest.raises(ValueError, match=match):
        create_pyramid(new, **KW).write(store, mode="a", append_dim="t")
    assert store._store_dict == before


@pytest.mark.regression("7fa806f")
@pytest.mark.filterwarnings("ignore:Times can't be serialized")
@pytest.mark.parametrize("cftime", [False, True])
def test_append_times_must_fit_stored_units(cftime):
    if cftime:
        pytest.importorskip("cftime")
        hours = xr.date_range(
            "2020-01-01", periods=3, freq="h", calendar="noleap", use_cftime=True
        )
    else:
        hours = pd.date_range("2020-01-01", periods=3, freq="h")
    ds = _source().isel(t=slice(0, 3)).assign_coords(t=hours)
    first, rest = ds.isel(t=slice(0, 1)), ds.isel(t=slice(1, 3))

    # one midnight step is stored as "days since", which cannot hold 01:00
    store = MemoryStore()
    create_pyramid(first, **KW).write(store)
    _rejects_append(store, rest, "do not fit the store's units")

    for encoding in (
        {"units": "hours since 2020-01-01"},
        {"units": "days since 2020-01-01", "dtype": "float64"},
        {"units": "days since 2020-01-01", "dtype": "float32"},  # off by 0.1 ms
    ):
        first["t"].encoding = encoding
        store = MemoryStore()
        create_pyramid(first, **KW).write(store)
        create_pyramid(rest, **KW).write(store, mode="a", append_dim="t")
        got = xr.open_zarr(store, group="0", consolidated=False)["t"].values
        off = np.abs((got - ds["t"].values).astype("m8[us]"))
        assert (off <= np.timedelta64(1, "ms")).all()


@pytest.mark.filterwarnings("ignore:Times can't be serialized")
def test_append_time_error_is_at_most_a_millisecond():
    start = np.datetime64("2020-01-01", "us")
    ds = _source().isel(t=slice(0, 2))
    first = ds.isel(t=[0]).assign_coords(t=[start])
    first.t.encoding["units"] = "milliseconds since 2020-01-01"
    store = written(create_pyramid(first, **KW))
    # 2 us would be stored as 2 of the store's units, and read back as 2 ms
    late = ds.isel(t=[1]).assign_coords(t=[start + np.timedelta64(2, "us")])
    _rejects_append(store, late, "do not fit the store's units")


def test_append_accepts_a_time_one_millisecond_off():
    """float32 seconds are 4 ms apart here."""
    start, late = np.datetime64("2020-01-01", "ms"), np.timedelta64(32768001, "ms")
    ds = _source().isel(t=slice(0, 2)).assign_coords(t=[start, start + late])
    first = ds.isel(t=[0])
    first.t.encoding = {"units": "seconds since 2020-01-01", "dtype": "float32"}
    store = written(create_pyramid(first, **KW))
    written(create_pyramid(ds.isel(t=[1]), **KW), store, mode="a", append_dim="t")
    assert read(store, 0, "t").tolist() == [0, 32768]


@pytest.mark.parametrize(
    ("first", "new", "attrs", "match"),
    [
        # xarray masks both, and says so
        ([1.0, 2.0], [3.0, 4.0], {"_FillValue": -1.0, "missing_value": -2.0}, None),
        (np.array([1, 2], "i2"), [np.nan, 4.0], {}, "do not fit"),
    ],
    ids=["two-fill-values", "nan-in-integers"],
)
def test_append_warnings_name_the_variable(first, new, attrs, match):
    ds = _source().isel(t=slice(0, 4)).drop_vars("count")
    old = ds.isel(t=slice(0, 2)).assign(side=("t", first))
    rest = ds.isel(t=slice(2, 4)).assign(side=("t", new, attrs))
    store = written(create_pyramid(old, **KW))
    with pytest.warns(xr.SerializationWarning, match="variable '?side"):
        if match:
            _rejects_append(store, rest, match)
        else:
            written(create_pyramid(rest, **KW), store, mode="a", append_dim="t")


def test_append_to_a_zarr_v2_store_finds_no_v3_group():
    store = MemoryStore()
    zarr.open_group(store, mode="w", zarr_format=2).create_group("0")
    before = stored_bytes(store)
    with pytest.raises(FileNotFoundError):
        written(create_pyramid(_source(), **KW), store, mode="a", append_dim="t")
    assert stored_bytes(store) == before


@pytest.mark.regression("7fa806f")
@pytest.mark.parametrize("name", ["v2", "count", "t"])
def test_append_needs_the_same_variables(name):
    ds = _source()
    ds["v2"] = ds["v"]
    first, rest = ds.isel(t=slice(0, 17)), ds.isel(t=slice(17, NT))
    for a, b in ((first, rest.drop_vars(name)), (first.drop_vars(name), rest)):
        store = MemoryStore()
        create_pyramid(a, **KW).write(store)
        _rejects_append(store, b, "variables along 't' differ")


def test_region_may_rewrite_some_variables():
    ds = _source()
    ds["v2"] = ds["v"]
    store = MemoryStore()
    create_pyramid(ds, **KW).write(store)
    kw = {"mode": "a", "region": {"t": slice(np.int64(17), np.int64(NT))}}
    new = ds.isel(t=slice(17, NT))
    create_pyramid((new[["v"]] + 1), **KW).write(store, **kw)
    got = xr.open_zarr(store, group="0", consolidated=False)
    np.testing.assert_array_equal(got["v"][17:], new["v"] + 1)
    np.testing.assert_array_equal(got["v2"], ds["v2"])

    before = dict(store._store_dict)
    with pytest.raises(ValueError, match="variables along 't' differ"):
        create_pyramid(new.assign(extra=new["count"]), **KW).write(store, **kw)
    assert store._store_dict == before


@pytest.mark.regression("7fa806f")
def test_append_checks_crs_and_grid():
    ds = _source()
    store = MemoryStore()
    create_pyramid(ds.isel(t=slice(0, 17)), **KW).write(store)
    new = ds.isel(t=slice(17, NT))
    bare = new.drop_vars("spatial_ref")

    _rejects_append(store, bare.proj.assign_crs(spatial_ref="EPSG:3857"), "CRS differs")
    _rejects_append(store, new.assign_coords(x=new["x"] + 0.5), "grid differs: trans")
    _rejects_append(store, new.assign_coords(y=new["y"].values[::-1]), "grid differs")

    # a store without a layout: the coordinates are still checked
    root = zarr.open_group(store)
    attrs = root.attrs.asdict()
    root.attrs.put({k: v for k, v in attrs.items() if k != "multiscales"})
    _rejects_append(store, new.assign_coords(x=new["x"] + 0.5), "last 'x' store")
    root.attrs.put(attrs)

    # same CRS and grid, spelled differently: the store keeps its spelling
    wkt = CRS.from_epsg(4326).to_wkt()
    same = bare.assign_coords(x=bare["x"].astype("f4") + 1e-4)
    create_pyramid(same.proj.assign_crs(spatial_ref=wkt), **KW).write(
        store, mode="a", append_dim="t"
    )
    assert zarr.open_array(store, path="0/v").shape[0] == NT
    root = zarr.open_group(store)
    assert {g.attrs["proj:code"] for g in (root, root["1"])} == {"EPSG:4326"}


def _utm(x0=500_000.0, y0=4_000_000.0, dx=10.0, dy=10.0) -> xr.Dataset:
    """17 x 17 pixels, where coordinates dwarf the pixel size."""
    ds = raster(np.ones((1, 17, 17), "f4"), ("t", "y", "x"), crs="EPSG:32610")
    return ds.assign_coords(x=x0 + dx * np.arange(17), y=y0 + dy * np.arange(17))


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ({}, {"y0": 4_000_010.0}, "transform store"),
        ({"dx": 1000.0}, {"dx": 1000.0, "y0": 4_000_005.0}, "transform store"),
        ({"dx": 100.0, "dy": 100.0}, {"dx": 100.0625, "dy": 100.0}, None),
        ({"dx": 100.0, "dy": 100.0}, {"dx": 100.125, "dy": 100.0}, "last 'x' store"),
    ],
    ids=["one-pixel", "oblong-pixels", "drift-at-the-limit", "drift-past-it"],
)
def test_append_grid_tolerance_is_a_hundredth_of_a_pixel(old, new, match):
    store = written(create_pyramid(_utm(**old), **KW))
    rest = _utm(**new).assign_coords(t=[1.0])
    if match:
        _rejects_append(store, rest, match)
        return
    written(create_pyramid(rest, **KW), store, mode="a", append_dim="t")
    assert read(store, 0).shape[0] == 2


def test_append_to_a_store_another_tool_stripped():
    """No ``proj:code`` and no x coordinate: whatever is left is checked."""
    ds = _source()
    store = written(create_pyramid(ds.isel(t=slice(0, 17)), **KW))
    root = zarr.open_group(store)
    attrs = root.attrs.asdict()
    root.attrs.put({k: v for k, v in attrs.items() if k != "proj:code"})
    del root["0/x"]
    new = ds.isel(t=slice(17, NT))
    _rejects_append(store, new.assign_coords(y=new.y * 1.0005), "last 'y' store")
    written(create_pyramid(new, **KW), store, mode="a", append_dim="t")
    assert read(store, 0).shape[0] == NT


@pytest.mark.parametrize("epsg", [32610, None], ids=["has-a-code", "no-code"])
def test_append_cleans_up_a_store_of_an_older_version(epsg):
    """0.4.4 and earlier wrote WKT as ``proj:code`` and level 0's grid on the root."""
    hrrr = "+proj=lcc +lat_1=38.5 +lat_0=38.5 +lon_0=-97.5 +R=6371229 +units=m"
    crs = CRS.from_epsg(epsg) if epsg else CRS.from_proj4(hrrr)
    ds = _source().drop_vars("spatial_ref").proj.assign_crs(spatial_ref=crs.to_wkt())
    store = written(create_pyramid(ds.isel(t=slice(0, 17)), **KW))
    root = zarr.open_group(store)
    level0 = root.attrs["multiscales"]["layout"][0]
    grid = {k: level0[k] for k in ("spatial:transform", "spatial:shape")}
    root.attrs.update({**grid, "proj:code": crs.to_wkt(), "zarr-layer": {"v": {}}})
    for lvl in "012":
        root[lvl].attrs["proj:code"] = crs.to_wkt()
    # and declared v0.1; another tool may have added a convention of its own
    other = {"uuid": "0000", "name": "other"}
    groups = ("/", "0", "1", "2")
    current = {g: root[g].attrs["zarr_conventions"] for g in groups}
    for g, entries in current.items():
        old = [{**c, "schema_url": "v0.1", "spec_url": "v0.1"} for c in entries]
        root[g].attrs["zarr_conventions"] = [other, *old]

    new = ds.isel(t=slice(17, NT))
    written(create_pyramid(new, **KW), store, mode="a", append_dim="t")
    root = zarr.open_group(store)
    assert not grid.keys() & root.attrs.keys()
    assert root.attrs["zarr-layer"] == {"v": {}}
    for group in (root, *(root[lvl] for lvl in "012")):
        assert group.attrs.get("proj:code") == (f"EPSG:{epsg}" if epsg else None)
        assert group.attrs["proj:wkt2"] == crs.to_wkt()
    for g, entries in current.items():
        assert root[g].attrs["zarr_conventions"] == [*entries, other]


def test_append_accepts_the_same_crs_in_another_axis_order():
    """OGC:CRS84 is EPSG:4326 with longitude first."""
    ds = _source()
    store = written(create_pyramid(ds.isel(t=slice(0, 17)), **KW))
    new = ds.isel(t=slice(17, NT)).drop_vars("spatial_ref")
    new = new.proj.assign_crs(spatial_ref="OGC:CRS84")
    written(create_pyramid(new, **KW), store, mode="a", append_dim="t")
    root = zarr.open_group(store)
    assert root.attrs["proj:code"] == "EPSG:4326"  # the store's spelling, in both
    assert root.attrs["proj:wkt2"] == CRS.from_epsg(4326).to_wkt()


@pytest.mark.parametrize("key", ["scale_factor", "add_offset"])
def test_append_to_packed_side_values_may_round(key):
    """Packing is lossy by design, so 0.13 stored in steps of 0.1 is fine."""
    ds = _source().isel(t=slice(0, 4)).drop_vars("count")
    ds["side"] = ("t", np.array([1.0, 2.0, 3.13, 4.0]))
    ds.side.encoding = {"dtype": "i2", key: 1.0}
    store = written(create_pyramid(ds.isel(t=slice(0, 2)), **KW))
    rest = create_pyramid(ds.isel(t=slice(2, 4)), **KW)
    written(rest, store, mode="a", append_dim="t")
    packed = [1, 2, 3, 4] if key == "scale_factor" else [0, 1, 2, 3]
    np.testing.assert_array_equal(read(store, 0, "side"), packed)


def test_append_accepts_rounded_coords_on_a_wide_grid():
    nx = 43200  # 30 arc seconds: rounding is far below a pixel, but adds up
    x = -180 + (np.arange(nx) + 0.5) / 120
    ds = xr.Dataset(
        {"v": (("t", "y", "x"), np.ones((2, 8, nx), "f4"))},
        coords={"t": [0, 1], "y": np.arange(8) / 120, "x": x},
    ).proj.assign_crs(spatial_ref="EPSG:4326")
    store = MemoryStore()
    create_pyramid(ds.isel(t=[0]), levels=2).write(store)
    new = ds.isel(t=[1])
    drifted = new.assign_coords(x=-180 + (np.arange(nx) + 0.5) / 120 * (1 + 1e-6))
    with pytest.raises(ValueError, match="last 'x'"):
        create_pyramid(drifted, levels=2).write(store, mode="a", append_dim="t")
    create_pyramid(new.assign_coords(x=x.round(8)), levels=2).write(
        store, mode="a", append_dim="t"
    )
    assert zarr.open_array(store, path="0/v").shape[0] == 2


@pytest.mark.regression("7fa806f")
def test_failed_side_write_keeps_group_attrs():
    class Flaky(MemoryStore):
        fail = False

        async def set(self, key, value):
            if self.fail and key.startswith("1/t/c"):
                raise OSError("injected")
            return await super().set(key, value)

    ds = _no_count()
    store = Flaky()
    create_pyramid(ds.isel(t=slice(0, 17)), **KW).write(store)
    before = dict(zarr.open_group(store)["1"].attrs)
    store.fail = True
    with pytest.raises(OSError, match="injected"):
        create_pyramid(ds.isel(t=slice(17, NT)), **KW).write(
            store, mode="a", append_dim="t"
        )
    assert dict(zarr.open_group(store)["1"].attrs) == before


@pytest.mark.regression("7fa806f")
@pytest.mark.filterwarnings("ignore:saving variable")
@pytest.mark.parametrize(
    ("first", "new", "fits"),
    [
        (np.arange(2), [0.5, 1.5], False),
        (np.arange(2, dtype="i1"), [300, 301], False),
        (np.arange(2, dtype="i1"), [3.0, 4.0], True),
        (np.arange(2, dtype="f4"), [0.1, 0.2], True),
        (np.array(["a", "b"], dtype=object), np.array(["c", "d"], dtype=object), True),
    ],
)
def test_append_side_values_must_fit_stored_dtype(first, new, fits):
    ds = _source().isel(t=slice(0, 4)).drop_vars("count")
    attrs = {"units": "1"}  # strings with units are not times
    old = ds.isel(t=slice(0, 2)).assign(side=("t", first, attrs))
    rest = ds.isel(t=slice(2, 4)).assign(side=("t", np.asarray(new), attrs))
    store = MemoryStore()
    create_pyramid(old, **KW).write(store)
    if not fits:
        _rejects_append(store, rest, "'side' values do not fit the store's dtype")
        return
    create_pyramid(rest, **KW).write(store, mode="a", append_dim="t")
    got = xr.open_zarr(store, group="0", consolidated=False)["side"].values[2:]
    assert list(got) == list(np.asarray(new).astype(first.dtype))


@pytest.mark.parametrize(
    ("units", "new", "match"),
    [
        # undecoded times, e.g. opened with decode_times=False, are plain ints
        ("days since 2020-01-01", [2, 3], None),
        # lead times another tool stored as "hours", which cannot hold 30 min
        ("hours", np.array([30, 90], "m8[m]"), "'side' values do not fit .* units"),
        ("hours", np.array([2, 3], "m8[h]"), None),
    ],
)
def test_append_to_side_values_with_units(units, new, match):
    ds = _source().isel(t=slice(0, 4)).drop_vars("count")
    old = ds.isel(t=slice(0, 2)).assign(side=("t", [0, 1], {"units": units}))
    store = written(create_pyramid(old, **KW))
    attrs = {"units": units} if isinstance(new, list) else {}
    rest = ds.isel(t=slice(2, 4)).assign(side=("t", new, attrs))
    if match:
        _rejects_append(store, rest, match)
        return
    written(create_pyramid(rest, **KW), store, mode="a", append_dim="t")
    np.testing.assert_array_equal(read(store, 0, "side"), [0, 1, 2, 3])


@pytest.mark.parametrize("write_kw", WRITE_KW)
def test_region_rewrite_can_erase_values(write_kw):
    """All-fill shards are skipped in new arrays, not in stored ones."""
    ds = _source()
    store = written(create_pyramid(ds, **KW))
    gone = ds.isel(t=slice(4, 8)).assign(v=ds.v[4:8] * np.nan)
    kw = {"mode": "a", "region": {"t": slice(4, 8)}}
    written(create_pyramid(gone, **KW), store, **kw, **write_kw)
    for level in range(3):
        v = read(store, level)
        assert np.isnan(v[4:8]).all() and np.isfinite(v[[3, 8], -1]).all()


def test_partial_write_passes_on_its_options(monkeypatch):
    ds = _source()
    store = written(create_pyramid(ds.isel(t=slice(0, 17)), **KW))
    pyramid = create_pyramid(ds.isel(t=slice(17, NT)), **KW)
    kw = {"mode": "a", "append_dim": "t"}
    before = stored_bytes(store)
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "tqdm.auto", None)
        with pytest.raises(ImportError, match="tqdm"):
            pyramid.write(store, progress=True, **kw)
    assert stored_bytes(store) == before
    stats = pyramid.write(store, stats=True, max_workers=3, max_region_bytes=1, **kw)
    assert stats["0"]["workers"] == 3  # a tiny budget: level 0 has its own pass


def test_append_costs_what_the_new_steps_cost():
    """Plan and work depend on the steps added, not on those already stored."""
    ds = raster(noise((64, 64, 64)), ("t", "y", "x"))
    plans = []
    for start in (1, 63):
        pyramid = create_pyramid(ds.isel(t=slice(0, start)), levels=4)
        for enc in pyramid.encoding.values():
            enc["v"] = {"chunks": (1, 8, 8), "shards": (1, 8, 8)}
        store = written(pyramid)
        last = create_pyramid(ds.isel(t=slice(start, start + 1)), levels=4)
        plan = last._partial_plan(store, "a", None, "t", None)
        plans.append([plan.summary(max_workers=5, max_region_bytes=b)
                      for b in (1, 2048, 4096)])  # fmt: skip
        stats = last.write(
            store, mode="a", append_dim="t", stats=True, max_region_bytes=1
        )
        # 64, 16, 4 and 1 shards of 8 x 8
        assert [e["regions"] for e in stats.values()] == [64, 16, 4, 1]
    assert plans[0] == plans[1]
    assert [p["ram_level"] for p in plans[0]] == [None, 2, 2]


def test_append_budget_counts_only_the_new_steps():
    """One step of a shard that holds four."""
    ds = raster(noise((5, 16, 16)), ("t", "y", "x"))
    first = create_pyramid(ds.isel(t=slice(0, 4)), levels=1)
    first.encoding["/0"]["v"] = {"chunks": (1, 8, 8), "shards": (4, 8, 8)}
    last = create_pyramid(ds.isel(t=[4]), levels=1)
    plan = last._partial_plan(written(first), "a", None, "t", None)
    (level,) = plan.summary(max_workers=1, max_region_bytes=1)["levels"].values()
    assert level["est_peak_bytes"] == REGION_MEM_FACTOR * 8 * 8 * 4


def test_append_keeps_undecoded_values_exactly():
    """Opened with decode_times=False: numbers, not dates to round."""
    ds = _source().isel(t=slice(0, 4)).drop_vars("count")
    days = np.array([0.1, 0.2, 0.123456789012345, np.nan])
    ds["side"] = ("t", days, {"units": "days since 2020-01-01", "_FillValue": np.nan})
    store = written(create_pyramid(ds.isel(t=slice(0, 2)), **KW))
    rest = create_pyramid(ds.isel(t=slice(2, 4)), **KW)
    written(rest, store, mode="a", append_dim="t")
    np.testing.assert_array_equal(read(store, 0, "side"), days)


def test_append_keeps_single_letter_flags():
    """Not the characters of one string, as in a netCDF-3 char array."""
    ds = _source().isel(t=slice(0, 4)).drop_vars("count")
    ds["side"] = ("t", np.array([b"a", b"b", b"c", b"d"]))
    store = written(create_pyramid(ds.isel(t=slice(0, 2)), **KW))
    rest = create_pyramid(ds.isel(t=slice(2, 4)), **KW)
    written(rest, store, mode="a", append_dim="t")
    assert read(store, 0, "side").tolist() == [b"a", b"b", b"c", b"d"]


def test_mismatches_are_listed_one_by_one():
    ds = _source()
    store = written(create_pyramid(ds.isel(t=slice(0, 17)), **KW))
    new = ds.isel(t=slice(17, NT), x=slice(0, 60))
    attrs = {"scale_factor": 2, "_FillValue": -1.0}
    new = new.assign(v=new.v.assign_attrs(attrs))
    _rejects_append(store, new, r"\(shape: .*; scale_factor: .*; fill_value: .*\)")
    # only a changed fill value casts doubt on the stored levels
    _rejects_append(store, ds.isel(t=slice(17, NT), x=slice(0, 60)), r"\(shape: .*\)$")


def test_append_needs_an_existing_store():
    store = MemoryStore()
    with pytest.raises(FileNotFoundError):
        written(create_pyramid(_source(), **KW), store, mode="a", append_dim="t")
    assert not store._store_dict


@pytest.mark.regression("7fa806f")
def test_outdated_consolidated_metadata_is_ignored():
    """Left by a tool that grew the arrays without consolidating again."""
    ds = _source()
    store = written(create_pyramid(ds.isel(t=slice(0, 7)), **KW))
    zarr.consolidate_metadata(store, path="0")
    zarr.consolidate_metadata(store)
    stale = {k: store._store_dict[k] for k in ("zarr.json", "0/zarr.json")}
    for days, fails in ((slice(7, 10), False), (slice(10, NT), True)):
        new = create_pyramid(ds.isel(t=days), **KW)
        if fails:  # the undo must not trust it either
            before = stored_bytes(store)
            with pytest.MonkeyPatch.context() as m:
                m.setattr(type(new), "_write_var", _boom)
                m.setattr("topozarr.pyramid.write_tiles", _boom)
                with pytest.raises(OSError, match="injected"):
                    written(new, store, mode="a", append_dim="t")
            assert read(store, 0).shape[0] == 10
            assert before.keys() == stored_bytes(store).keys()
        written(new, store, mode="a", append_dim="t")
        store._store_dict.update(stale)
    want = levels_ref(ds.v.values, ds.v.dims, [1, 2, 4], "mean")
    for level in range(3):
        np.testing.assert_array_equal(read(store, level), want[level])
    # the outdated copy ends at step 7, so it would let these in twice
    _rejects_append(store, ds.isel(t=slice(7, 10)), "overlap")


def _boom(*args, **kwargs):
    raise OSError("injected")


@pytest.mark.regression("7fa806f")
@pytest.mark.parametrize("decoded", [True, False])
def test_append_side_fill_values_fit(decoded):
    ds = _source().isel(t=slice(0, 4)).drop_vars("count")
    raw = np.array([1, 255, 2, 255], dtype="u1")
    ds["side"] = ("t", np.where(raw == 255, np.nan, raw) if decoded else raw)
    ds["side"].encoding = {"_FillValue": np.uint8(255), "dtype": "u1"}
    store = MemoryStore()
    create_pyramid(ds.isel(t=slice(0, 2)), **KW).write(store)
    create_pyramid(ds.isel(t=slice(2, 4)), **KW).write(store, mode="a", append_dim="t")
    np.testing.assert_array_equal(zarr.open_array(store, path="0/side")[:], raw)


@pytest.mark.parametrize(("dtype", "old_fill"), [("i2", 0), ("f4", np.nan)])
def test_append_to_a_store_that_averaged_its_missing_value(dtype, old_fill):
    """0.4.3 took ``missing_value`` for data, so its coarse levels may be wrong:
    refused before writing, and the error says what to do."""
    ds = raster(noise((4, 16, 16), dtype), ("t", "y", "x"))
    old = written(create_pyramid(raster(ds.v.values[:2], ds.v.dims, fill=old_fill), 2))
    for level in range(2):
        arr = zarr.open_array(old, path=f"{level}/v")
        del arr.attrs["_FillValue"]
        arr.attrs["missing_value"] = -999
    before = stored_bytes(old)
    ds.v.attrs["missing_value"] = -999
    hint = (
        r"fill_value: store .*, pyramid -999(\.0)?\); its coarser levels may have "
        "averaged no-data values: rebuild the store with mode='w'$"
    )
    with pytest.raises(ValueError, match=hint):
        written(
            create_pyramid(ds.isel(t=slice(2, 4)), 2), old, mode="a", append_dim="t"
        )
    assert stored_bytes(old) == before


def test_append_after_repairing_a_plain_fill_value():
    """The repair in docs/releases.md makes a 0.4.3 store appendable."""
    ds = raster(noise((4, 16, 16)), ("t", "y", "x"), fill=-9999.0)
    old = written(create_pyramid(ds.isel(t=slice(0, 2)), levels=2))
    for level in range(2):
        zarr.open_array(old, path=f"{level}/v").attrs["_FillValue"] = -9999.0
    rest = create_pyramid(ds.isel(t=slice(2, 4)), levels=2)
    for level in range(2):  # refused until the last level is repaired
        before = stored_bytes(old)
        with pytest.raises(ValueError, match=rf"'{level}/v' .*encode\(-9999\.0, "):
            written(rest, old, mode="a", append_dim="t")
        assert stored_bytes(old) == before
        arr = zarr.open_array(old, path=f"{level}/v")
        arr.attrs["_FillValue"] = FillValueCoder.encode(-9999.0, arr.dtype)
    written(rest, old, mode="a", append_dim="t")
    for level, want in enumerate(levels_ref(ds.v.values, ds.v.dims, [1, 2], "mean")):
        np.testing.assert_array_equal(read(old, level), want)

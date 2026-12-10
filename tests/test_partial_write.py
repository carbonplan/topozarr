"""Append / region writes along a non-spatial dim (issue #66)."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import xproj  # noqa: F401 - registers .proj accessor
import zarr
from pyproj import CRS
from zarr.storage import MemoryStore

from topozarr.coarsen import create_pyramid
from topozarr.engine import grid_regions

NT = 20
# small chunks: coarse levels get t shards > 1, so appends land mid-shard
KW = {"levels": 3, "target_chunk_bytes": 2048, "chunks_per_shard": 2}
# tile pass over every level, or (tiny budget) tile_k=0 + per-level passes
WRITE_KW = [{"max_workers": 4}, {"max_workers": 4, "max_region_bytes": 4096}]


def _source(dtype: str = "f4", fill: float | int | None = None) -> xr.Dataset:
    rng = np.random.default_rng(0)
    if np.dtype(dtype).kind == "f":
        v = rng.random((NT, 64, 64)).astype(dtype)
        v[:, :8, :8] = np.nan
    else:
        v = rng.integers(0, 5, (NT, 64, 64)).astype(dtype)
        v[:, :8, :8] = fill
    ds = xr.Dataset(
        {
            "v": (("t", "y", "x"), v),
            # spatial but without t: an append must leave it alone
            "elev": (("y", "x"), rng.random((64, 64)).astype("f4")),
            # t but not spatial: written through xarray
            "count": (("t",), np.arange(NT)),
        },
        coords={
            "t": pd.date_range("2020-01-01", periods=NT),
            "x": np.arange(64.0),
            "y": np.arange(64.0),
        },
    )
    if fill is not None:
        ds["v"].encoding["_FillValue"] = fill
    return ds.proj.assign_crs(spatial_ref="EPSG:4326")


def _assert_same(a: MemoryStore, b: MemoryStore) -> None:
    for lvl in ("0", "1", "2"):
        for name in ("v", "elev"):
            x = zarr.open_array(a, path=f"{lvl}/{name}")[:]
            y = zarr.open_array(b, path=f"{lvl}/{name}")[:]
            assert x.shape == y.shape, (lvl, name)
            assert np.array_equal(x, y, equal_nan=True), (lvl, name)
        dx = xr.open_zarr(a, group=lvl, consolidated=False)
        dy = xr.open_zarr(b, group=lvl, consolidated=False)
        xr.testing.assert_identical(dx[["t", "count"]], dy[["t", "count"]])


@pytest.mark.parametrize("write_kw", WRITE_KW)
@pytest.mark.parametrize(
    ("method", "dtype", "fill"), [("mean", "f4", None), ("mode", "u1", 255)]
)
def test_append_matches_full_build(method, dtype, fill, write_kw):
    ds = _source(dtype, fill)
    full = MemoryStore()
    create_pyramid(ds, method=method, **KW).write(full)

    part = MemoryStore()
    create_pyramid(ds.isel(t=slice(0, 7)), method=method, **KW).write(part)
    for sl in (slice(7, 10), slice(10, NT)):
        create_pyramid(ds.isel(t=sl), method=method, **KW).write(
            part, mode="a", append_dim="t", **write_kw
        )

    # the store keeps its first-write encoding; an append starts off the t
    # shard grid of a coarse level (the shard-race case)
    t_shards = [zarr.open_array(part, path=f"{lvl}/v").shards[0] for lvl in "12"]
    assert any(o % s for s in t_shards for o in (7, 10))
    _assert_same(full, part)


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
    seen: dict[tuple, set] = {}
    for region in grid_regions(tiles["v"], plan._box(0, "v")):
        t = region[0]
        for lvl in range(k + 1):
            s = plan.encoding[f"/{lvl}"]["v"]["shards"][0]
            ids = {(lvl, i) for i in range(t.start // s, (t.stop - 1) // s + 1)}
            owned = seen.setdefault(region[1:], set())
            assert not owned & ids, (region, lvl)
            owned |= ids


@pytest.mark.parametrize("write_kw", WRITE_KW)
def test_region_rewrite_matches_full_build(write_kw):
    final = _source()
    final["v"][13] = np.nan  # all fill in final, data in the preliminary
    prelim = final.copy(deep=True)
    prelim["v"][11:14] = 0.5

    full = MemoryStore()
    create_pyramid(final, **KW).write(full)
    part = MemoryStore()
    create_pyramid(prelim, **KW).write(part)
    create_pyramid(final.isel(t=slice(11, 14)), **KW).write(
        part, mode="a", region={"t": slice(11, 14)}, **write_kw
    )
    _assert_same(full, part)


def test_append_cf_packed():
    raw = np.random.default_rng(0).integers(1, 5000, (6, 16, 16)).astype("uint16")
    raw[:, 0, 0] = 0  # _FillValue
    ds = xr.Dataset(
        {"refl": (("t", "y", "x"), raw * 1e-4 - 0.1)},
        coords={"t": np.arange(6), "x": np.arange(16.0), "y": np.arange(16.0)},
    )
    ds["refl"].encoding = {
        "scale_factor": 1e-4,
        "add_offset": -0.1,
        "_FillValue": 0,
        "dtype": "uint16",
    }
    src = MemoryStore()
    ds.to_zarr(src, zarr_format=3, consolidated=False)
    decoded = xr.open_zarr(src, consolidated=False, chunks=None).proj.assign_crs(
        spatial_ref="EPSG:4326"
    )

    full = MemoryStore()
    create_pyramid(decoded, levels=2).write(full)
    part = MemoryStore()
    create_pyramid(decoded.isel(t=slice(0, 4)), levels=2).write(part)
    create_pyramid(decoded.isel(t=slice(4, 6)), levels=2).write(
        part, mode="a", append_dim="t"
    )
    for lvl in ("0", "1"):
        a = zarr.open_array(full, path=f"{lvl}/refl")
        b = zarr.open_array(part, path=f"{lvl}/refl")
        assert b.dtype == np.dtype("uint16")
        np.testing.assert_array_equal(a[:], b[:])

    # a source packed with another scale would decode wrongly against the store
    other = decoded.isel(t=slice(0, 1)).assign_coords(t=[9])
    other["refl"].encoding["scale_factor"] = 2e-4
    with pytest.raises(ValueError, match="scale_factor"):
        create_pyramid(other, levels=2).write(part, mode="a", append_dim="t")


def test_append_icechunk():
    icechunk = pytest.importorskip("icechunk")
    ds = _source()
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    session = repo.writable_session("main")
    create_pyramid(ds.isel(t=slice(0, 7)), **KW).write(session.store)
    session.commit("first periods")

    session = repo.writable_session("main")
    create_pyramid(ds.isel(t=slice(7, NT)), **KW).write(
        session.store, mode="a", append_dim="t", max_workers=4
    )
    session.commit("append")

    full = MemoryStore()
    create_pyramid(ds, **KW).write(full)
    store = repo.readonly_session("main").store
    for lvl in ("0", "1", "2"):
        a = zarr.open_array(full, path=f"{lvl}/v")[:]
        b = zarr.open_array(store, path=f"{lvl}/v")[:]
        assert np.array_equal(a, b, equal_nan=True), lvl


@pytest.mark.parametrize(
    ("sel", "kw", "match"),
    [
        (slice(17, NT), {"mode": "w", "append_dim": "t"}, "mode='a'"),
        (slice(17, NT), {"append_dim": "x"}, "non-spatial"),
        (slice(17, NT), {"append_dim": "t", "region": {"t": slice(0, 3)}}, "not both"),
        (slice(17, NT), {"append_dim": "t", "levels": [1, 2]}, "drop 'levels'"),
        (slice(0, 3), {"region": {"t": slice(0, 5)}}, "source length"),
        (slice(0, 3), {"region": {"t": slice(18, 21)}}, "past the stored length"),
        (slice(5, 8), {"region": {"t": slice(0, 3)}}, "differs"),
        (slice(5, 8), {"append_dim": "t"}, "overlap"),
    ],
)
def test_partial_write_rejects_before_writing(sel, kw, match):
    ds = _source()
    store = MemoryStore()
    create_pyramid(ds.isel(t=slice(0, 17)), **KW).write(store)
    before = {k: v for k, v in store._store_dict.items()}

    kw = {"mode": "a", **kw}
    with pytest.raises(ValueError, match=match):
        create_pyramid(ds.isel(t=sel), **KW).write(store, **kw)
    assert store._store_dict == before


def test_partial_write_rejects_other_spatial_shape():
    ds = _source()
    store = MemoryStore()
    create_pyramid(ds.isel(t=slice(0, 17)), **KW).write(store)
    small = ds.isel(t=slice(17, NT), x=slice(0, 60))
    with pytest.raises(ValueError, match="does not match"):
        create_pyramid(small, **KW).write(store, mode="a", append_dim="t")


def test_append_rejects_earlier_steps():
    ds = _source()
    store = MemoryStore()
    create_pyramid(ds.isel(t=slice(5, 17)), **KW).write(store)
    before = dict(store._store_dict)
    # steps 0:3 are not stored, but would land after later ones
    with pytest.raises(ValueError, match="precede"):
        create_pyramid(ds.isel(t=slice(0, 3)), **KW).write(
            store, mode="a", append_dim="t"
        )
    assert store._store_dict == before


def test_region_accepts_numpy_ints():
    ds = _source()
    store = MemoryStore()
    create_pyramid(ds, **KW).write(store)
    i = np.int64(NT - 1)
    create_pyramid(ds.isel(t=slice(i, i + 1)), **KW).write(
        store, mode="a", region={"t": slice(i, i + 1)}
    )


@pytest.mark.parametrize("write_kw", WRITE_KW)
@pytest.mark.parametrize("coord", [True, False])
@pytest.mark.parametrize("fail_at", [1, 12, 20])
def test_failed_append_is_undone(coord, write_kw, fail_at):
    class Flaky(MemoryStore):
        sets: int | None = None  # chunk writes of v left before one fails

        async def set(self, key, value):
            if self.sets is not None and "/v/c/" in key:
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


@pytest.mark.filterwarnings("ignore:Consolidated metadata")
def test_append_to_consolidated_store():
    ds = _source()
    full, part = MemoryStore(), MemoryStore()
    create_pyramid(ds, **KW).write(full)
    create_pyramid(ds.isel(t=slice(0, 7)), **KW).write(part)
    zarr.consolidate_metadata(part)
    for sl in (slice(7, 10), slice(10, NT)):
        create_pyramid(ds.isel(t=sl), **KW).write(part, mode="a", append_dim="t")
        # a reader using the default must not see the old length
        assert zarr.open_group(part, mode="r")["0/v"].shape[0] == sl.stop
    _assert_same(full, part)


def _rejects_append(store: MemoryStore, new: xr.Dataset, match: str) -> None:
    before = dict(store._store_dict)
    with pytest.raises(ValueError, match=match):
        create_pyramid(new, **KW).write(store, mode="a", append_dim="t")
    assert store._store_dict == before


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
    ):
        first["t"].encoding = encoding
        store = MemoryStore()
        create_pyramid(first, **KW).write(store)
        create_pyramid(rest, **KW).write(store, mode="a", append_dim="t")
        got = xr.open_zarr(store, group="0", consolidated=False)["t"].values
        off = np.abs((got - ds["t"].values).astype("m8[us]"))
        assert (off <= np.timedelta64(1, "ms")).all()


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
    kw = {"mode": "a", "region": {"t": slice(17, NT)}}
    new = ds.isel(t=slice(17, NT))
    create_pyramid((new[["v"]] + 1), **KW).write(store, **kw)
    got = xr.open_zarr(store, group="0", consolidated=False)
    np.testing.assert_array_equal(got["v"][17:], new["v"] + 1)
    np.testing.assert_array_equal(got["v2"], ds["v2"])

    before = dict(store._store_dict)
    with pytest.raises(ValueError, match="variables along 't' differ"):
        create_pyramid(new.assign(extra=new["count"]), **KW).write(store, **kw)
    assert store._store_dict == before


def test_append_checks_crs_and_grid():
    ds = _source()
    store = MemoryStore()
    create_pyramid(ds.isel(t=slice(0, 17)), **KW).write(store)
    new = ds.isel(t=slice(17, NT))
    bare = new.drop_vars("spatial_ref")

    _rejects_append(store, bare.proj.assign_crs(spatial_ref="EPSG:3857"), "CRS differs")
    _rejects_append(store, new.assign_coords(x=new["x"] + 0.5), "grid differs")
    _rejects_append(store, new.assign_coords(y=new["y"].values[::-1]), "grid differs")

    # same CRS and grid, spelled differently: the store keeps its spelling
    wkt = CRS.from_epsg(4326).to_wkt()
    same = bare.assign_coords(x=bare["x"].astype("f4") + 1e-4)
    create_pyramid(same.proj.assign_crs(spatial_ref=wkt), **KW).write(
        store, mode="a", append_dim="t"
    )
    assert zarr.open_array(store, path="0/v").shape[0] == NT
    root = zarr.open_group(store)
    assert {g.attrs["proj:code"] for g in (root, root["1"])} == {"EPSG:4326"}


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
        _rejects_append(store, rest, "do not fit the store's dtype")
        return
    create_pyramid(rest, **KW).write(store, mode="a", append_dim="t")
    got = xr.open_zarr(store, group="0", consolidated=False)["side"].values[2:]
    assert list(got) == list(np.asarray(new).astype(first.dtype))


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

"""Kernel and driver parity tests against xarray.coarsen(boundary="trim")."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import xarray as xr
import zarr
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from topozarr_core import DTYPES, METHODS, block_reduce, pack

from topozarr.coarsen import create_pyramid
from topozarr.engine import copy_region_shape, downsample_level

# Methods with an xarray.coarsen equivalent, so a reference can be computed.
# `nearest` and `mode` are excluded because xarray has no such reduction --
# they are covered by _nearest_reference and _mode_reference below. Kept as a
# subset of the kernel's own list rather than a fourth hand-written copy.
NON_XR_METHODS = {"nearest", "mode"}
XR_METHODS = [m for m in METHODS if m not in NON_XR_METHODS]


def test_xr_methods_are_kernel_methods():
    """Guard the exclusion list: anything new in the kernel is either
    xarray-comparable (and belongs in XR_METHODS) or needs its own reference."""
    assert set(XR_METHODS) <= set(METHODS)
    assert set(METHODS) - set(XR_METHODS) == NON_XR_METHODS


def _xr_reference(a: np.ndarray, stride: tuple[int, ...], method: str) -> np.ndarray:
    dims = [f"d{i}" for i in range(a.ndim)]
    windows = dict(zip(dims, stride))
    da = xr.DataArray(a, dims=dims)
    return getattr(da.coarsen(windows, boundary="trim"), method)().values


@pytest.mark.parametrize("method", XR_METHODS)
@pytest.mark.parametrize(
    "shape",
    [
        (8, 8),
        (101, 100),
        (7, 5),
        (3,),
        (2, 16, 17),
        (2, 3, 8, 8),
        (2, 3, 2, 8, 8),
        (2, 1, 2, 5, 9, 10),
    ],
)
def test_block_reduce_matches_xarray_float(method, shape):
    rng = np.random.default_rng(42)
    a = rng.random(shape).astype("f8")
    stride = tuple(2 if i >= len(shape) - 2 else 1 for i in range(len(shape)))
    got = block_reduce(a, stride, method)
    want = _xr_reference(a, stride, method)
    np.testing.assert_allclose(got, want)
    assert got.dtype == a.dtype


@pytest.mark.parametrize("method", XR_METHODS)
@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_block_reduce_skipna_matches_xarray(method, dtype):
    rng = np.random.default_rng(0)
    a = rng.random((33, 34)).astype(dtype)
    a[2:6, 3:9] = np.nan  # interior hole
    a[10:12, 10:12] = np.nan  # full window hole
    a[:, -1] = np.nan  # coastline edge
    got = block_reduce(a, (2, 2), method)
    want = _xr_reference(a, (2, 2), method).astype(dtype)
    np.testing.assert_allclose(got, want, rtol=1e-6, equal_nan=True)


@pytest.mark.parametrize("method", ["max", "min"])
@pytest.mark.parametrize("dtype", ["u1", "u2", "i2", "i4", "i8"])
def test_block_reduce_int_exact(method, dtype):
    dtype = np.dtype(dtype)
    rng = np.random.default_rng(7)
    a = rng.integers(0, 100, (15, 22)).astype(dtype)
    got = block_reduce(a, (2, 2), method)
    want = _xr_reference(a, (2, 2), method)
    np.testing.assert_array_equal(got, want)
    assert got.dtype == dtype


@pytest.mark.parametrize("dtype", ["u1", "u2", "i2", "i4", "i8"])
def test_block_reduce_int_sum_exact(dtype):
    dtype = np.dtype(dtype)
    rng = np.random.default_rng(11)
    a = rng.integers(0, 10, (15, 22)).astype(dtype)
    got = block_reduce(a, (2, 2), "sum")
    want = _xr_reference(a, (2, 2), "sum")
    np.testing.assert_array_equal(got, want)
    assert got.dtype == dtype


@pytest.mark.parametrize("dtype", ["u1", "i2", "i4"])
def test_block_reduce_int_mean_rounds_half_to_even(dtype):
    dtype = np.dtype(dtype)
    # left window: 1,2,3,4 -> mean 2.5 -> ties to even 2
    # right window: 5,7,5,6 -> 5.75 -> 6 (truncation would give 5);
    # signed: -2,-2,-1,-2 -> -1.75 -> -2 (truncation would give -1)
    if dtype.kind == "u":
        a = np.array([[1, 2, 5, 7], [3, 4, 5, 6]], dtype=dtype)
        want = np.array([[2, 6]], dtype=dtype)
    else:
        a = np.array([[1, 2, -2, -2], [3, 4, -1, -2]], dtype=dtype)
        want = np.array([[2, -2]], dtype=dtype)
    got = block_reduce(a, (2, 2), "mean")
    np.testing.assert_array_equal(got, want)
    assert got.dtype == dtype


def test_block_reduce_fill_value_int():
    a = np.array([[1, 3, -9, -9], [5, 7, -9, -9]], dtype="i2")
    got = block_reduce(a, (2, 2), "mean", fill_value=-9)
    # valid window averages 1,3,5,7 = 4; all-missing window returns fill
    np.testing.assert_array_equal(got, np.array([[4, -9]], dtype="i2"))

    got_max = block_reduce(a, (2, 2), "max", fill_value=-9)
    np.testing.assert_array_equal(got_max, np.array([[7, -9]], dtype="i2"))


def test_block_reduce_skipna_false_propagates_nan():
    a = np.ones((4, 4), dtype="f8")
    a[0, 0] = np.nan
    got = block_reduce(a, (2, 2), "mean", skipna=False)
    assert np.isnan(got[0, 0])
    assert got[1, 1] == 1.0


def _nearest_reference(a: np.ndarray, stride: tuple[int, ...]) -> np.ndarray:
    # corner of each trimmed window; max(..., 1) keeps one window when an
    # axis is smaller than its stride, matching the kernel
    sel = tuple(slice(0, max((n // s) * s, 1), s) for n, s in zip(a.shape, stride))
    return a[sel]


@pytest.mark.parametrize(
    "shape",
    [
        (8, 8),
        (101, 100),
        (7, 5),
        (3,),
        (2, 16, 17),
        (2, 3, 8, 8),
        (2, 3, 2, 8, 8),
        (2, 1, 2, 5, 9, 10),
    ],
)
def test_block_reduce_nearest_matches_strided(shape):
    rng = np.random.default_rng(42)
    a = rng.random(shape).astype("f8")
    a.flat[::7] = np.nan  # corners pass through, including NaN
    stride = tuple(2 if i >= len(shape) - 2 else 1 for i in range(len(shape)))
    got = block_reduce(a, stride, "nearest")
    np.testing.assert_array_equal(got, _nearest_reference(a, stride))
    assert got.dtype == a.dtype


@pytest.mark.parametrize("dtype", ["u1", "u2", "i2", "i4", "i8"])
def test_block_reduce_nearest_int_categorical(dtype):
    # class codes survive unchanged: output values are a subset of the input
    dtype = np.dtype(dtype)
    rng = np.random.default_rng(7)
    a = rng.choice(np.array([10, 20, 30, 80], dtype=dtype), (15, 22))
    got = block_reduce(a, (2, 2), "nearest")
    np.testing.assert_array_equal(got, _nearest_reference(a, (2, 2)))
    assert got.dtype == dtype


def test_block_reduce_nearest_ignores_fill():
    # nearest is pure decimation: a fill corner is returned as-is
    a = np.array([[255, 2], [3, 4]], dtype="u1")
    got = block_reduce(a, (2, 2), "nearest", fill_value=255)
    np.testing.assert_array_equal(got, np.array([[255]], dtype="u1"))


def _mode_reference(
    a: np.ndarray, stride: tuple[int, ...], fill_value: float | int | None = None
) -> np.ndarray:
    # most frequent non-missing value per trimmed window, lowest on ties
    window = tuple(min(s, n) for n, s in zip(a.shape, stride))
    out_shape = tuple(max(n // s, 1) for n, s in zip(a.shape, stride))
    out = np.empty(out_shape, a.dtype)
    for idx in np.ndindex(out_shape):
        w = a[tuple(slice(i * s, i * s + s) for i, s in zip(idx, window))].ravel()
        valid = [
            v
            for v in w.tolist()
            if not (v != v or (fill_value is not None and v == fill_value))
        ]
        counts = Counter(valid)
        if not counts:
            out[idx] = np.nan if fill_value is None else fill_value
        else:
            out[idx] = min(counts, key=lambda v: (-counts[v], v))
    return out


@pytest.mark.parametrize("shape", [(8, 8), (101, 100), (7, 5), (3,), (2, 3, 8, 8)])
@pytest.mark.parametrize("dtype", ["u1", "i2", "i8", "f4", "f8"])
def test_block_reduce_mode_matches_reference(shape, dtype):
    rng = np.random.default_rng(3)
    a = rng.choice(np.array([10, 20, 30, 80, 255]), shape).astype(dtype)
    stride = tuple(2 if i >= len(shape) - 2 else 1 for i in range(len(shape)))
    got = block_reduce(a, stride, "mode", fill_value=255)
    np.testing.assert_array_equal(got, _mode_reference(a, stride, 255))
    np.testing.assert_array_equal(
        block_reduce(a, stride, "mode"), _mode_reference(a, stride)
    )
    assert got.dtype == a.dtype


def test_block_reduce_mode_skips_nan_and_ties_lowest():
    a = np.array([[np.nan, 2.0, 7.0, 3.0], [2.0, np.nan, 3.0, 7.0]])
    np.testing.assert_array_equal(block_reduce(a, (2, 2), "mode"), [[2.0, 3.0]])
    assert np.isnan(block_reduce(a, (2, 2), "mode", skipna=False)[0, 0])


def test_block_reduce_smaller_than_stride():
    # axis smaller than stride collapses to size 1, matching max(n // s, 1)
    a = np.arange(6, dtype="f8").reshape(1, 6)
    got = block_reduce(a, (2, 2), "mean")
    assert got.shape == (1, 3)
    np.testing.assert_allclose(got[0], [0.5, 2.5, 4.5])


def test_block_reduce_validation():
    a = np.zeros((4, 4), dtype="f4")
    with pytest.raises(ValueError, match="method"):
        block_reduce(a, (2, 2), "median")
    with pytest.raises(ValueError, match="stride"):
        block_reduce(a, (2,), "mean")
    with pytest.raises(TypeError, match="dtype"):
        block_reduce(a.astype("c8"), (2, 2), "mean")


@pytest.mark.parametrize("shards", [None, (8, 8)])
def test_downsample_level_zarr_roundtrip(shards):
    rng = np.random.default_rng(3)
    data = rng.random((33, 31)).astype("f4")
    data[5:9, 5:9] = np.nan

    group = zarr.open_group(zarr.storage.MemoryStore(), mode="w")
    src = group.create_array("src", shape=data.shape, dtype=data.dtype, chunks=(8, 8))
    src[:] = data
    dst = group.create_array(
        "dst", shape=(16, 15), dtype=data.dtype, chunks=(4, 4), shards=shards
    )

    with ThreadPoolExecutor(2) as ex:
        for future in downsample_level(
            src, dst, stride=(2, 2), method="mean", executor=ex, skip_fill=True
        ):
            future.result()
    want = _xr_reference(data, (2, 2), "mean").astype("f4")
    np.testing.assert_allclose(dst[:], want, rtol=1e-6, equal_nan=True)


def test_default_max_workers(monkeypatch):
    from topozarr import engine

    class FakeMem:
        available = 2 * 5 * 1024**2 * 3  # budget of 3 x 5MB-footprint regions

    monkeypatch.setattr(engine.psutil, "virtual_memory", lambda: FakeMem)
    monkeypatch.setattr(engine.os, "cpu_count", lambda: 4)

    # memory-bound: 3 regions fit the budget
    assert engine.default_max_workers(1024**2) == 3
    # cpu-bound: tiny regions cap at cpu_count * 2
    assert engine.default_max_workers(1) == 8
    # never below 1, even when a region exceeds the budget
    assert engine.default_max_workers(2**40) == 1


def test_copy_region_shape():
    shard, shape, itemsize = (8, 8), (64, 64), 4

    # no source chunk info → plain shard grid
    assert copy_region_shape(shard, shape, itemsize, None, 2**30) == (8, 8)
    # source chunks a multiple of the shard → region widens to source chunks
    assert copy_region_shape(shard, shape, itemsize, (16, 16), 2**30) == (16, 16)
    # misaligned grids → lcm, clipped at array bounds
    assert copy_region_shape(shard, shape, itemsize, (12, 12), 2**30) == (24, 24)
    assert copy_region_shape(shard, shape, itemsize, (48, 96), 2**30) == (48, 64)
    # lcm region over budget → fall back to shard grid
    assert copy_region_shape(shard, shape, itemsize, (16, 16), 4) == (8, 8)


class _CountingStore(zarr.storage.MemoryStore):
    """MemoryStore that records set/delete keys."""

    def __init__(self) -> None:
        super().__init__()
        self.set_keys: list[str] = []
        self.delete_keys: list[str] = []

    async def set(self, key, value):
        self.set_keys.append(key)
        await super().set(key, value)

    async def delete(self, key):
        self.delete_keys.append(key)
        await super().delete(key)


def test_write_skips_all_fill_shards():
    data = np.full((512, 512), np.nan, dtype="f4")
    data[:256, :256] = 1.0
    ds = xr.Dataset(
        {"v": (("y", "x"), data)},
        coords={"x": np.arange(512.0), "y": np.arange(512.0)},
    ).proj.assign_crs(spatial_ref="EPSG:4326")
    pyramid = create_pyramid(ds, levels=2, chunks_per_shard=1)
    for lvl, n in (("/0", 256), ("/1", 128)):
        pyramid.encoding[lvl]["v"] = {"chunks": (n, n), "shards": (n, n)}
    store = _CountingStore()
    pyramid.write(store)

    # only the non-fill shard of each level is written; no deletes for the rest
    written = sorted(k for k in store.set_keys if "/v/c/" in k)
    assert written == ["0/v/c/0/0", "1/v/c/0/0"]
    assert [k for k in store.delete_keys if "/v/c/" in k] == []
    np.testing.assert_array_equal(zarr.open_array(store, path="0/v")[:], data)


@pytest.mark.parametrize("method", XR_METHODS)
def test_pyramid_parity_with_xarray(create_dataset, method):
    """Full-pipeline parity: written levels match coarsen(boundary='trim')."""
    ds = create_dataset(nx=37, ny=41)
    ds["elevation"].values[3:7, 3:7] = np.nan
    ds["elevation"].values[:, 0] = np.nan

    pyramid = create_pyramid(ds, levels=3, method=method)
    store = zarr.storage.MemoryStore()
    pyramid.write(store)
    dt = xr.open_datatree(store, engine="zarr", consolidated=False)

    ref = ds
    for lvl in range(3):
        got = dt[str(lvl)].ds
        np.testing.assert_allclose(
            got.elevation.values,
            ref.elevation.values.astype("f4"),
            rtol=1e-5,
            equal_nan=True,
        )
        np.testing.assert_allclose(got.x.values, ref.x.values)
        np.testing.assert_allclose(got.y.values, ref.y.values)
        ref = getattr(ref.coarsen(x=2, y=2, boundary="trim"), method)()


def test_pyramid_extra_dim(create_dataset):
    ds = create_dataset(nx=16, ny=16).expand_dims(time=3).copy(deep=True)
    pyramid = create_pyramid(ds, levels=2)
    store = zarr.storage.MemoryStore()
    pyramid.write(store)
    dt = xr.open_datatree(store, engine="zarr", consolidated=False)

    assert dt["1"].ds.elevation.shape == (3, 8, 8)
    want = ds.coarsen(x=2, y=2, boundary="trim").mean()
    np.testing.assert_allclose(
        dt["1"].ds.elevation.values, want.elevation.values, rtol=1e-6
    )


def test_pyramid_write_local_store(create_dataset, tmp_path):
    ds = create_dataset(nx=16, ny=16)
    pyramid = create_pyramid(ds, levels=2)
    pyramid.write(tmp_path / "pyramid.zarr")

    dt = xr.open_datatree(tmp_path / "pyramid.zarr", engine="zarr", consolidated=False)
    assert set(dt.children) == {"0", "1"}
    np.testing.assert_array_equal(dt["0"].ds.elevation.values, ds.elevation.values)


def test_pyramid_write_s3_obstore(create_dataset, s3_zarr_store):
    pytest.importorskip("moto")
    ds = create_dataset(nx=16, ny=16)
    pyramid = create_pyramid(ds, levels=2)
    pyramid.write(s3_zarr_store)

    dt = xr.open_datatree(s3_zarr_store, engine="zarr", consolidated=False)
    assert set(dt.children) == {"0", "1"}
    np.testing.assert_array_equal(dt["0"].ds.elevation.values, ds.elevation.values)
    np.testing.assert_allclose(
        dt["1"].ds.elevation.values,
        ds.coarsen(x=2, y=2, boundary="trim").mean().elevation.values,
        rtol=1e-6,
    )


def test_pyramid_write_icechunk(create_dataset, tmp_path):
    icechunk = pytest.importorskip("icechunk")
    ds = create_dataset(nx=16, ny=16)
    pyramid = create_pyramid(ds, levels=2)

    repo = icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(tmp_path / "repo"))
    )
    session = repo.writable_session("main")
    pyramid.write(session.store)
    session.commit("write pyramid")

    dt = xr.open_datatree(
        repo.readonly_session("main").store, engine="zarr", consolidated=False
    )
    assert set(dt.children) == {"0", "1"}
    np.testing.assert_array_equal(dt["0"].ds.elevation.values, ds.elevation.values)
    np.testing.assert_allclose(
        dt["1"].ds.elevation.values,
        ds.coarsen(x=2, y=2, boundary="trim").mean().elevation.values,
        rtol=1e-6,
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_block_reduce_accepts_every_exported_dtype(dtype, method):
    a = np.arange(16, dtype=dtype).reshape(4, 4)
    out = block_reduce(a, (2, 2), method)
    assert out.dtype == a.dtype and out.shape == (2, 2)


@pytest.mark.parametrize("dtype", ["f2", "c8", "bool", ">i2"])
def test_block_reduce_rejects_dtypes_outside_export(dtype):
    assert np.dtype(dtype).name not in DTYPES or not np.dtype(dtype).isnative
    with pytest.raises(TypeError, match="unsupported dtype"):
        block_reduce(np.zeros((4, 4), dtype), (2, 2), "nearest")


@pytest.mark.parametrize("shape", [(0, 4), (4, 0), (2, 0, 4)])
def test_block_reduce_rejects_zero_length_axis(shape):
    with pytest.raises(ValueError, match="zero-length axis"):
        block_reduce(np.zeros(shape, "f4"), (1,) * (len(shape) - 2) + (2, 2), "mean")


def test_block_reduce_fill_is_exact_in_the_array_dtype():
    # NaN is not an integer: it used to become 0 and mask real zeros
    a = np.array([[0, 4], [4, 4]], "i2")
    with pytest.raises(ValueError, match="not representable"):
        block_reduce(a, (2, 2), "mean", float("nan"))
    with pytest.raises(ValueError, match="not representable"):
        block_reduce(a.astype("u1"), (2, 2), "mean", -9999)
    # an integral float fill is accepted (some files declare one on an int var)
    assert block_reduce(a, (2, 2), "mean", 0.0)[0, 0] == 4
    # an i64 fill past 2**53 is matched exactly, not after an f64 round trip
    big = 2**62 + 1
    b = np.array([[big, 4], [4, 4]], "i8")
    assert block_reduce(b, (2, 2), "mean", big)[0, 0] == 4


def test_block_reduce_int64_mean_exact_past_2_53():
    big = 2**53 + 1
    assert block_reduce(np.full((2, 2), big, "i8"), (2, 2), "mean")[0, 0] == big
    assert block_reduce(np.full((2, 2), 2**63, "u8"), (2, 2), "max")[0, 0] == 2**63


def test_block_reduce_rejects_0d():
    with pytest.raises(ValueError, match="at least 1 dimension"):
        block_reduce(np.array(1.0), [], "mean")


@st.composite
def nd_arrays_and_strides(draw):
    """1-D to 6-D float arrays with NaNs and a stride per axis (<= extent).

    Strides > 1 on leading axes push the kernel off its row fast path.
    """
    dtype = draw(st.sampled_from(["f4", "f8"]))
    shape = draw(hnp.array_shapes(min_dims=1, max_dims=6, min_side=1, max_side=9))
    elems = st.floats(-1e3, 1e3, width=32) | st.just(float("nan"))
    a = draw(hnp.arrays(dtype, shape, elements=elems))
    stride = tuple(draw(st.integers(1, min(n, 4))) for n in shape)
    return a, stride


@settings(deadline=None, max_examples=300)
@given(case=nd_arrays_and_strides(), method=st.sampled_from(XR_METHODS))
def test_block_reduce_matches_xarray_nd(case, method):
    a, stride = case
    got = block_reduce(a, stride, method)
    assert got.dtype == a.dtype
    rtol = 1e-5 if a.dtype == np.float32 else 1e-12
    np.testing.assert_allclose(
        got, _xr_reference(a, stride, method), rtol=rtol, atol=1e-3, equal_nan=True
    )
    np.testing.assert_array_equal(
        block_reduce(a, stride, "nearest"), _nearest_reference(a, stride)
    )
    # few distinct values, so windows hold real majorities and ties
    classes = np.where(np.isnan(a), a, np.round(a / 500) * 500).astype(a.dtype)
    np.testing.assert_array_equal(
        block_reduce(classes, stride, "mode"), _mode_reference(classes, stride)
    )


@st.composite
def nd_spatial_datasets(draw):
    """5-D/6-D spatial datasets with random values and NaNs."""
    names = draw(
        st.lists(
            st.sampled_from(["time", "band", "z", "scenario", "quantile"]),
            min_size=3,
            max_size=4,
            unique=True,
        )
    )
    extras = {n: draw(st.integers(1, 3)) for n in names}
    ny, nx = draw(st.integers(8, 20)), draw(st.integers(8, 20))
    shape = (*extras.values(), ny, nx)
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    values = rng.random(shape).astype("f4")
    values[rng.random(shape) < 0.1] = np.nan
    ds = xr.Dataset(
        {"v": ((*extras, "y", "x"), values)},
        coords={"x": np.arange(nx, dtype="f8"), "y": np.arange(ny, dtype="f8")},
    )
    return ds.proj.assign_crs(spatial_ref="EPSG:4326")


@settings(deadline=None, max_examples=30)
@given(
    ds=nd_spatial_datasets(),
    levels=st.integers(1, 3),
    method=st.sampled_from(XR_METHODS),
)
def test_pyramid_nd_parity(ds, levels, method):
    """Written >4-D levels match stepwise coarsen(boundary='trim')."""
    store = zarr.storage.MemoryStore()
    create_pyramid(ds, levels=levels, method=method).write(store)
    dt = xr.open_datatree(store, engine="zarr", consolidated=False)

    ref = ds
    for lvl in range(levels):
        got = dt[str(lvl)].ds.v
        assert got.dims == ds.v.dims
        np.testing.assert_allclose(got.values, ref.v.values, rtol=1e-5, equal_nan=True)
        ref = getattr(ref.coarsen(x=2, y=2, boundary="trim"), method)()


INT_DTYPES = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]


def pack_oracle(x: np.ndarray, scale: float, offset: float, fill: int, dtype: str):
    """numpy CF packing, saturating where a bare clip + cast would overflow."""
    info = np.iinfo(dtype)
    with np.errstate(all="ignore"):
        q = np.round((x - offset) / scale)
    out = np.full(x.shape, fill, dtype)
    ok = ~np.isnan(q)
    hi, lo = q >= float(info.max), q <= float(info.min)
    out[ok & hi], out[ok & lo] = info.max, info.min
    mid = ok & ~hi & ~lo
    out[mid] = q[mid].astype(dtype)
    return out


@pytest.mark.parametrize("out_dtype", INT_DTYPES)
@pytest.mark.parametrize("in_dtype", ["f4", "f8"])
def test_pack_matches_numpy(in_dtype, out_dtype):
    info = np.iinfo(out_dtype)
    rng = np.random.default_rng(0)
    scale, offset, fill = 0.01, 5.0, int(info.max)
    edges = [np.nan, np.inf, -np.inf, 1e30, -1e30, 0.0, -0.0, offset]
    ties = offset + scale * (np.arange(-4, 5) + 0.5)
    x = np.concatenate([edges, ties, rng.normal(0, 400, 4096)]).astype(in_dtype)
    out = pack(x, scale, offset, fill, out_dtype)
    assert out.dtype == np.dtype(out_dtype)
    np.testing.assert_array_equal(out, pack_oracle(x, scale, offset, fill, out_dtype))
    assert out[0] == fill and out[1] == info.max and out[2] == info.min


@settings(max_examples=200, deadline=None)
@given(
    x=hnp.arrays(
        st.sampled_from(["f4", "f8"]),
        hnp.array_shapes(max_dims=3, max_side=6),
        elements={"allow_nan": True, "allow_infinity": True},
    ),
    scale=st.floats(1e-6, 1e6) | st.floats(-1e6, -1e-6),
    offset=st.floats(-1e6, 1e6),
    out_dtype=st.sampled_from(INT_DTYPES),
)
def test_pack_property(x, scale, offset, out_dtype):
    fill = int(np.iinfo(out_dtype).min)
    np.testing.assert_array_equal(
        pack(x, scale, offset, fill, out_dtype),
        pack_oracle(x, scale, offset, fill, out_dtype),
    )


def test_pack_leaves_input_alone_and_makes_no_numpy_temporary():
    import tracemalloc

    from topozarr.pyramid import Packing

    base = np.random.default_rng(0).normal(0, 100, (512, 1024))
    x = base[:, ::2]  # non-contiguous view
    x.flags.writeable = False
    before = x.copy()
    p = Packing(scale=0.01, offset=0.0, fill=-32768, dtype=np.dtype("int16"))
    tracemalloc.start()
    out = p(x)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    np.testing.assert_array_equal(x, before)
    assert out.shape == x.shape and out.dtype == np.int16
    # the Rust buffer is not traced; any float temporary on the Python side is
    assert peak < x.nbytes // 4


def test_pack_rejects_unsupported_dtypes():
    with pytest.raises(TypeError):
        pack(np.zeros(2, "i4"), 1.0, 0.0, 0, "int16")
    with pytest.raises(TypeError):
        pack(np.zeros(2, "f8"), 1.0, 0.0, 0, "float32")
    with pytest.raises(OverflowError):
        pack(np.zeros(2, "f8"), 1.0, 0.0, 70000, "int16")

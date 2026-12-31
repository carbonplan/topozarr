"""``create_pyramid``: what it rejects, and the plan it returns."""

import importlib
import importlib.metadata

import numpy as np
import pytest
import xarray as xr
import zarr
from reference import noise, raster, read, written
from topozarr_core import METHODS
from zarr.storage import MemoryStore

import topozarr
from topozarr import Pyramid, ZarrLayerVarConfig, create_pyramid
from topozarr.coarsen import _packing


def _with(**kw) -> xr.Dataset:
    return raster(noise((16, 16))).assign_coords(**kw)


def _filled(dtype: str, **attrs) -> xr.Dataset:
    ds = raster(noise((16, 16), dtype))
    ds.v.attrs = attrs
    return ds


@pytest.mark.regression("334ceeb", "d65d6cc")
@pytest.mark.parametrize(
    ("ds", "kw", "match"),
    [
        (raster(noise((16, 16)), crs=None), {"levels": 2}, "missing a crs"),
        (_with(), {"levels": 2, "x_dim": "lon"}, "x_dim 'lon' not found"),
        (_with(), {"levels": 2, "y_dim": "lat"}, "y_dim 'lat' not found"),
        (_with(), {"levels": 2, "method": "median"}, "must be one of 'mean', .*median"),
        (_with(), {"levels": 2, "chunks_per_shard": 3}, "chunks_per_shard must be"),
        (
            _with().isel(y=0, drop=True).assign(y_only=("y", [1.0, 2.0])),
            {"levels": 2},
            "nothing to pyramid",
        ),
        # regular grids only: a wrong transform is worse than an error
        (_with(x=np.arange(16.0) ** 2), {"levels": 2}, "'x' is not uniformly spaced"),
        (_with(y=np.arange(16.0) ** 2), {"levels": 2}, "'y' is not uniformly spaced"),
        (_with(x=np.zeros(16)), {"levels": 2}, "'x' is not uniformly spaced"),
        (_with(x=np.full(16, np.nan)), {"levels": 2}, "'x' is not uniformly spaced"),
        (_with(x=np.delete(np.arange(17.0), 8)), {"levels": 2}, "'x' is not unif"),
        (  # 1 m pixels, where float32 resolves half a metre
            _with(x=(4e6 + np.delete(np.arange(17.0), 8)).astype("f4")),
            {"levels": 2},
            "'x' is not uniformly spaced",
        ),
        (
            raster(noise((0, 16, 16)), ("time", "y", "x")),
            {"levels": 2},
            "'v' is empty: {'time': 0",
        ),
        (  # whatever comes before it
            xr.Dataset({"n": ("t", [1])}).merge(
                _with().assign(zzz=("x", np.array(["a"] * 16, object)))
            ),
            {"levels": 2},
            "'zzz' has non-numeric dtype",
        ),
        (_filled("u1", _FillValue=-1), {"levels": 2}, "fill value -1 .* uint8"),
        (_filled("i2", _FillValue=np.nan), {"levels": 2}, "fill value nan .* int16"),
        (_filled("i2", _FillValue=0.5), {"levels": 2}, "fill value 0.5 .* int16"),
        (_filled("f4", _FillValue="nan"), {"levels": 2}, "fill value 'nan' .* float32"),
        (
            _filled("i2", _FillValue=-1, missing_value=-2),
            {"levels": 2},
            "_FillValue .*-1.* and missing_value .*-2",
        ),
        (
            _filled("i2", missing_value=[-1, -2]),
            {"levels": 2},
            "missing_value",
        ),
        (
            _with(lat=(("y", "x"), noise((16, 16)))),
            {"levels": 2},
            r"drop_vars\(\['lat'",
        ),
        (_with(drift=(("t", "x"), noise((3, 16)))), {"levels": 2}, "2-D over the"),
        (
            _with().assign(label=("x", np.array(["a"] * 16, object))),
            {"levels": 2},
            r"'label' has non-numeric dtype object.*drop_vars\(\['label'\]",
        ),
        (_with().isel(x=[0]), {"levels": 1}, "cannot infer resolution of .*'x'"),
        (_with().isel(y=[0]), {"levels": 1}, "cannot infer resolution of .*'y'"),
        (_with(), {"levels": 6}, r"step 2 \(cumulative factor 32\).*x=1, y=1"),
        (_with().isel(y=slice(3)), {"levels": 3}, "y=1; both must be >= 2"),
        (_with(), {"levels": 0}, "levels must be a positive int, got 0"),
        (_with(), {"levels": True}, "levels must be a positive int, got True"),
        (_with(), {"levels": "auto", "min_dim": 0}, "min_dim must be a positive int"),
        (_with(), {"levels": "auto", "min_dim": True}, "min_dim must be a positive"),
        (_with(), {"levels": "auto", "min_dim": 2.0}, "min_dim must be a positive"),
        (_with(), {}, "exactly one of"),
        (_with(), {"levels": 2, "factors": [1, 2]}, "exactly one of"),
        (_with(), {"factors": []}, "non-empty"),
        (_with(), {"factors": [2, 4]}, "start at 1"),
        (_with(), {"factors": [1, 4, 2]}, "strictly increasing"),
        (_with(), {"factors": [1, 2, 2]}, "strictly increasing"),
        (_with(), {"factors": [1, 3, 8]}, "8 not divisible by 3"),
        (_with(), {"factors": [1, 0]}, "positive ints"),
        (_with(), {"factors": [True, 2]}, "positive ints"),
        (_with(), {"factors": [1, 2.0]}, "positive ints"),
    ],
)
def test_create_pyramid_rejects(ds, kw, match):
    with pytest.raises(ValueError, match=match):
        create_pyramid(ds, **kw)


@pytest.mark.parametrize(
    ("x", "uniform"),
    [
        # steps within 1e-5 of each other are uniform, rounding or not
        ([0.0, 1.0, 2 + 2**-17], True),
        # 1.25 off the line, where float32 rounding explains one at most
        (2.0**22 + np.array([-40, -18.75, 0]), False),
        # 0.3 is no float32 at this size, so it is no rounding either
        (4e6 + np.array([0, 10.3, 20]), False),
    ],
)
def test_what_counts_as_float32_rounding(x, uniform):
    ds = raster(noise((4, 3))).assign_coords(x=x)
    if uniform:
        create_pyramid(ds, levels=1)
        return
    with pytest.raises(ValueError, match="'x' is not uniformly spaced"):
        create_pyramid(ds, levels=1)


@pytest.mark.filterwarnings("error")
def test_float64_sentinel_on_float32_data():
    """GDAL's float64 minimum, which a cast to float32 turns into -inf."""
    values = noise((8, 8))
    values[0, 0] = -np.inf
    ds = raster(values, fill=float(np.finfo("f8").min))
    assert read(written(create_pyramid(ds, levels=2)), 1).min() >= 0


def test_empty_table_next_to_a_raster():
    ds = raster(noise((8, 8))).assign(events=("event", np.empty(0)))
    assert read(written(create_pyramid(ds, levels=2)), 1, "events").shape == (0,)


def test_float32_rounding_allowance_is_inclusive():
    """2**22 resolves half a unit in float32: one unit off the line is allowed."""
    x = 2.0**22 + np.array([-20, -9, 0])
    ds = raster(noise((4, 3))).assign_coords(x=x)
    (level0,) = create_pyramid(ds, levels=1).attrs["multiscales"]["layout"]
    assert level0["spatial:transform"][0] == 10
    with pytest.raises(ValueError, match="'x' is not uniformly spaced"):
        create_pyramid(ds.assign_coords(x=x - [0, -1, 0]), levels=1)


def test_packing_of_float32_data_is_kept():
    """netCDF files with float32 attributes decode to float32, not float64."""
    ds = raster(noise((8, 8)))
    ds.v.encoding = {"dtype": "i2", "scale_factor": 0.25, "_FillValue": -1}
    pyramid = create_pyramid(ds, levels=2)
    assert pyramid.level_templates[0].v.dtype == "i2"
    np.testing.assert_array_equal(read(written(pyramid), 0), ds.v * 4)


@pytest.mark.parametrize("key", ["scale_factor", "add_offset"])
def test_fill_value_of_a_future_packing_is_not_used(key):
    """Integers with a scaled encoding: the fill there is in packed units."""
    ds = raster(noise((8, 8), "i2"))
    ds.v.encoding = {key: 2.0, "_FillValue": 7}
    assert create_pyramid(ds, levels=2).fill_values == {"v": None}


def test_version_without_an_installed_package(monkeypatch):
    """Run from a source checkout that was never installed."""
    assert topozarr.__version__ == importlib.metadata.version("topozarr")

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    with monkeypatch.context() as m:
        m.setattr(importlib.metadata, "version", missing)
        assert importlib.reload(topozarr).__version__ == "0.0.0+dev"
    importlib.reload(topozarr)


def test_auto_levels_use_the_smaller_side():
    ds = raster(noise((64, 200)))
    assert create_pyramid(ds, levels="auto", min_dim=16).factors == [1, 2, 4]
    assert create_pyramid(ds, levels="auto").factors == [1]  # min_dim 256


def test_planning_reads_no_data():
    class Unreadable(xr.backends.BackendArray):
        shape, dtype = (4096, 4096), np.dtype("f4")

        def __getitem__(self, key):
            raise AssertionError("read while planning")

    data = xr.core.indexing.LazilyIndexedArray(Unreadable())
    ds = raster(noise((4096, 4096))).assign(v=(("y", "x"), data))
    pyramid = create_pyramid(ds, levels="auto")
    assert pyramid.levels == 5
    pyramid.summary()


def test_source_dataset_is_not_modified():
    ds = raster(noise((16, 16)), fill=3.0)
    ds.attrs = {"title": "keep", "multiscales": {"layout": []}}
    before = ds.copy(deep=True)
    written(create_pyramid(ds, levels=2))
    xr.testing.assert_identical(ds, before)


def test_non_spatial_extras_pass_through_every_level():
    ds = raster(noise((2, 3, 16, 16)), ("time", "band", "y", "x")).assign_coords(
        quality=(("time", "band"), noise((2, 3)))
    )
    ds["label"] = ("time", np.array(["a", "b"], object))
    ds.label.attrs["missing_value"] = -1  # means nothing for text
    ds["scalar"] = 7
    ds["ns"] = ("time", np.array([2**60 + 1, 2**60 + 3]))  # not exact in f8
    ds.x.attrs["units"] = "degrees_east"
    pyramid = create_pyramid(ds, levels=3)
    store = written(pyramid)
    tree = pyramid.as_datatree()
    for level in range(3):
        got = xr.open_zarr(store, group=str(level), consolidated=False)
        for node in (got, tree[str(level)].ds):
            assert node.label.values.tolist() == ["a", "b"]
            assert node.scalar == 7
            assert (node.ns - 2**60).values.tolist() == [1, 3]
            assert node.x.attrs["units"] == "degrees_east"
            np.testing.assert_array_equal(node.quality, ds.quality)
        assert "quality" in got.coords  # named in the array's "coordinates"


@pytest.mark.regression("d65d6cc")
def test_method_is_checked_again_before_writing():
    """Plans are mutable; level 0 used to be written before the kernel raised."""
    pyramid = create_pyramid(raster(noise((16, 16))), levels=2)
    pyramid.method = "median"
    store = MemoryStore()
    with pytest.raises(ValueError, match="method must be one of"):
        pyramid.write(store)
    assert not store._store_dict
    with pytest.raises(ValueError, match="method must be one of"):
        Pyramid(pyramid.source, {}, {}, {}, "x", "y", "median")


def test_as_datatree_handles_or_refuses_every_method():
    for method in METHODS:
        pyramid = create_pyramid(raster(noise((8, 8))), levels=2, method=method)
        if method == "mode":
            with pytest.raises(NotImplementedError, match="express method 'mode'"):
                pyramid.as_datatree()
        else:
            assert pyramid.as_datatree()["1"].ds.v.shape == (4, 4)


@pytest.mark.regression("bf27b3f")
def test_as_datatree_takes_dtypes_the_kernel_cannot():
    pyramid = create_pyramid(raster(np.ones((8, 8), "f2")), levels=2)
    assert pyramid.as_datatree()["1"].ds.v.dtype == np.dtype("f2")
    store = MemoryStore()
    with pytest.raises(TypeError, match="float16, which the kernel cannot coarsen"):
        pyramid.write(store)
    assert not store._store_dict  # raised before level 0 was written


@pytest.mark.filterwarnings("error::RuntimeWarning")  # ARM saturates, x86 wraps
@pytest.mark.parametrize(
    ("dtype", "value", "bounds"),
    [
        ("u1", 200, (255, 255)),
        ("i1", -100, (-128, -128)),
        ("i8", 2**62, (2**63 - 1024, 2**63 - 1)),  # computed in f8
    ],
)
def test_as_datatree_sums_saturate(dtype, value, bounds):
    ds = raster(np.full((4, 4), value, dtype))
    total = create_pyramid(ds, levels=2, method="sum").as_datatree()["1"].ds.v.values
    assert total.dtype == dtype
    assert bounds[0] <= total.min() and total.max() <= bounds[1]


def test_layer_hints_reach_the_root():
    hints = {"v": ZarrLayerVarConfig(clim=[0.0, 1.0], colormap="viridis")}
    attrs = create_pyramid(raster(noise((8, 8))), levels=1, layer_hints=hints).attrs
    assert attrs["zarr-layer"] == {"v": {"clim": [0.0, 1.0], "colormap": "viridis"}}


# --- which fill value a plan declares, and what counts as packed ---


@pytest.mark.regression("bf27b3f")
@pytest.mark.parametrize(
    ("dtype", "attrs", "encoding", "want"),
    [
        ("f4", {}, {}, np.nan),
        ("f4", {"_FillValue": -1.0}, {}, -1.0),
        # decoded: missing cells are already NaN, so -1 would be a second marker
        ("f4", {}, {"_FillValue": -1.0}, np.nan),
        ("i2", {}, {}, None),
        ("i2", {"_FillValue": -1}, {}, -1),
        ("i2", {}, {"_FillValue": -1}, -1),
        # in packed units, so it may equal a valid decoded value
        ("i2", {}, {"_FillValue": -1, "add_offset": 2}, None),
    ],
)
def test_declared_fill_value(dtype, attrs, encoding, want):
    ds = raster(noise((8, 8), dtype))
    ds.v.attrs, ds.v.encoding = attrs, encoding
    got = create_pyramid(ds, levels=1).fill_values["v"]
    np.testing.assert_equal(got, want)


PACKED = {"dtype": "int16", "scale_factor": 0.5, "add_offset": 1.0, "_FillValue": -1}


@pytest.mark.regression("d72e7e5")
@pytest.mark.parametrize(
    ("change", "packs"),
    [
        ({}, True),
        ({"scale_factor": 1.0}, True),  # offset alone
        ({"add_offset": 0.0}, True),  # scale alone
        ({"scale_factor": 1.0, "add_offset": 0.0}, False),
        ({"_FillValue": None}, False),  # nothing to store NaN as
        ({"dtype": "float32"}, False),
        ({"_Unsigned": "true"}, False),  # decoded above the int16 maximum
        ({"dtype": np.dtype(">i2")}, True),  # netCDF; packed in native order
        ({"_FillValue": -1.0}, True),  # a float fill declared on an int
    ],
)
def test_which_variables_are_repacked(change, packs):
    da = xr.DataArray(np.array([2.0, np.nan]), dims="x")
    da.encoding = {k: v for k, v in (PACKED | change).items() if v is not None}
    packing = _packing(da)
    assert (packing is not None) == packs
    if packing is not None:
        assert packing.dtype == np.dtype("=i2")
        stored = round((2 - packing.offset) / packing.scale)
        np.testing.assert_array_equal(packing(da.values), np.array([stored, -1], "=i2"))


@pytest.mark.regression("d72e7e5")
@pytest.mark.parametrize("lazy", [False, True])
def test_non_spatial_packed_variables_are_repacked(lazy):
    ds = raster(noise((8, 8))).assign(series=("t", [2.0, np.nan]))
    ds = ds.chunk() if lazy else ds
    ds.series.encoding = PACKED | {"chunks": (1,)}
    pyramid = create_pyramid(ds, levels=1)
    # packed in the tree too, so both ways of writing store the same
    np.testing.assert_array_equal(pyramid.as_datatree()["0"].ds.series, [2, -1])
    arr = zarr.open_array(written(pyramid), path="0/series")
    assert (arr.dtype, arr.chunks) == (np.dtype("i2"), (1,))
    np.testing.assert_array_equal(arr[:], [2, -1])
    assert arr.attrs["scale_factor"] == 0.5


def test_integers_with_packing_attrs_are_stored_as_they_are():
    ds = raster(noise((8, 8), "i2"))
    ds.v.encoding = PACKED
    assert not create_pyramid(ds, levels=1).packing


def test_lazy_packed_source_is_read_tile_by_tile(monkeypatch):
    """Decoding the whole variable at once ran out of memory."""
    from xarray.backends.zarr import ZarrArrayWrapper

    ds = raster(noise((2, 96, 80), "i2"), ("time", "y", "x"), crs=None)
    ds.v.attrs = {"scale_factor": 1e-4, "add_offset": 0.25, "_FillValue": -1}
    src = MemoryStore()
    ds.to_zarr(
        src, zarr_format=3, consolidated=False, encoding={"v": {"chunks": (1, 16, 16)}}
    )
    lazy = xr.open_zarr(src, consolidated=False, chunks=None)
    reads: list[int] = []
    inner = ZarrArrayWrapper.__getitem__

    def recording(self, key):
        out = inner(self, key)
        reads.append(np.size(out))
        return out

    monkeypatch.setattr(ZarrArrayWrapper, "__getitem__", recording)
    pyramid = create_pyramid(lazy.proj.assign_crs(spatial_ref="EPSG:4326"), levels=3)
    assert reads == []
    for level in range(3):
        pyramid.encoding[f"/{level}"]["v"] = {
            "chunks": (1, 8, 8),
            "shards": (1, 16, 16),
        }
    # a decoded f8 tile is held next to its packed i2 copy: 10 bytes a cell
    for cell, tile_k in ((10, 1), (9, 0)):
        plan = pyramid.summary(max_workers=1, max_region_bytes=cell * 32 * 32)
        assert plan["tile_k"] == tile_k
    store = written(pyramid, max_workers=2, max_region_bytes=8 * 16 * 32)
    assert max(reads) == 16 * 16 and sum(reads) == ds.v.size
    np.testing.assert_array_equal(read(store, 0), ds.v)

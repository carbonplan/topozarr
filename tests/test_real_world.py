"""Datasets people actually build pyramids from, opened the way they open them."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from reference import levels_ref, noise, raster, read, written
from zarr.storage import MemoryStore

from topozarr import create_pyramid


def _levels_equal(store, ds: xr.Dataset, method: str, factors=(1, 2, 4), fill=None):
    want = levels_ref(ds.v.values, ds.v.dims, list(factors), method, fill)
    for level, values in enumerate(want):
        np.testing.assert_array_equal(read(store, level), values, strict=True)


def _small(pyramid, chunks, shards):
    for level in pyramid.encoding.values():
        level["v"] = {"chunks": chunks, "shards": shards}
    return pyramid


@pytest.mark.parametrize("method", ["nearest", "mode"])
def test_land_cover_keeps_real_classes(method):
    """ESA WorldCover: uint8 classes, 0 is no data, 1/12000 degree pixels."""
    classes = np.array([10, 20, 30, 40, 50, 80], "u1")
    codes = np.random.default_rng(0).choice(classes, (120, 144))
    codes[:40, :50] = 0
    ds = raster(codes, fill=0, north_up=True)
    ds = ds.assign_coords(x=6 + (ds.x + 0.5) / 12000, y=48 + (ds.y + 0.5) / 12000)
    store = written(create_pyramid(ds, levels=3, method=method))
    _levels_equal(store, ds, method, fill=0)
    coarse = read(store, 2)
    assert set(np.unique(coarse)) <= {0, *classes}
    assert (coarse[:10, :12] == 0).all() and (coarse[11:] != 0).any()


@pytest.mark.parametrize("nodata", [-9999.0, float(np.finfo("f4").min), np.nan])
def test_dem_nodata_never_bleeds_into_elevations(nodata):
    """GeoTIFF DEM read without masking: the sentinel is ordinary data."""
    dem = noise((64, 80)) + 100
    dem[:, :33] = nodata
    ds = raster(dem, fill=nodata, crs="EPSG:32610", north_up=True)
    store = written(create_pyramid(ds, levels=3))
    _levels_equal(store, ds, "mean", fill=nodata)
    for level in range(3):
        values = read(store, level)
        valid = values[~np.isnan(values) & (values != np.float32(nodata))]
        assert 100 <= valid.min() and valid.max() <= 200


@pytest.mark.parametrize("names_kept", [True, False])
def test_one_time_step_of_a_stored_cube(names_kept):
    """isel(t=0) on a lazily opened store: xarray keeps the chunks of all three
    dims on the 2-D variable."""
    cube = raster(noise((2, 600, 600)), ("t", "y", "x"), crs=None)
    cube.v.encoding["chunks"] = (1, 600, 200)
    src = MemoryStore()
    cube.to_zarr(src, zarr_format=3, consolidated=False)
    ds = xr.open_zarr(src, consolidated=False, chunks=None).isel(t=0)
    ds = ds.proj.assign_crs(spatial_ref="EPSG:4326")
    assert len(ds.v.encoding["chunks"]) == 3
    if not names_kept:
        del ds.v.encoding["preferred_chunks"]
    pyramid = create_pyramid(ds, levels=2, chunks_per_shard=2)
    # snapped to the source's 200 along x, where its chunks are known
    assert pyramid.encoding["/0"]["v"]["chunks"] == (300, 400 if names_kept else 300)
    _levels_equal(written(pyramid), ds, "mean", factors=(1, 2))


def test_dem_with_float_nodata_attr_reopens_in_xarray():
    dem = noise((8, 8))
    dem[:2, :2] = -9999
    store = written(create_pyramid(raster(dem, fill=-9999.0), levels=2))
    got = xr.open_zarr(store, group="1", consolidated=False).v.values
    assert np.isnan(got[0, 0]) and np.isfinite(got).sum() == 15


@pytest.mark.parametrize("dtype", ["i2", "f4"])
def test_missing_value_without_fill_value_is_no_data(dtype):
    """Older netCDF files declare only ``missing_value``."""
    values = np.full((8, 8), 10, dtype)
    values[0, 0] = -9999
    ds = raster(values)
    ds.v.attrs["missing_value"] = -9999
    store = written(create_pyramid(ds, levels=2))
    assert (read(store, 1) == 10).all()


@pytest.mark.parametrize("dims", [("band", "y", "x"), ("y", "x", "band")])
def test_rgb_nir_imagery(dims):
    """NAIP: 4-band uint8, band first (GDAL) or last (image libraries)."""
    sizes = {"band": 4, "y": 96, "x": 112}
    ds = raster(noise(tuple(sizes[d] for d in dims), "u1"), dims, crs="EPSG:26913")
    pyramid = create_pyramid(ds, levels=3)
    for level in pyramid.encoding.values():
        enc = dict(zip(dims, level["v"]["chunks"]))
        assert enc["band"] == 1  # a viewer fetches one band at a time
        assert dict(zip(dims, level["v"]["shards"]))["band"] == 4
    _levels_equal(written(pyramid), ds, "mean")


def test_geotiff_through_rioxarray(tmp_path):
    rioxarray = pytest.importorskip("rioxarray")
    source = raster(noise((1, 40, 48), "i2"), ("band", "y", "x"), north_up=True)
    source = source.drop_vars("spatial_ref").v.rio.write_crs("EPSG:32610")
    source.rio.write_nodata(0).rio.to_raster(tmp_path / "dem.tif")
    opened = rioxarray.open_rasterio(tmp_path / "dem.tif", chunks={"x": 16, "y": 16})
    ds = opened.to_dataset(name="v").proj.assign_crs(
        spatial_ref=opened.rio.crs.to_string(), allow_override=True
    )
    pyramid = create_pyramid(ds, levels=3)
    assert pyramid.attrs["proj:code"] == "EPSG:32610"
    transform = list(opened.rio.transform())[:6]
    level0 = pyramid.attrs["multiscales"]["layout"][0]
    np.testing.assert_allclose(level0["spatial:transform"], transform)
    store = written(pyramid)
    _levels_equal(store, ds, "mean", fill=0)
    assert zarr.open_array(store, path="2/v").fill_value == 0


def test_global_reanalysis_cube():
    """ERA5: float32, time x descending latitude x 0-360 longitude, dask."""
    ds = raster(noise((5, 73, 144)), ("time", "y", "x"))
    ds = ds.assign_coords(
        x=np.arange(144) * 2.5,
        y=90 - np.arange(73) * 2.5,
        time=pd.date_range("2024-01-01", periods=5, freq="6h"),
    )
    ds = ds.rename(x="longitude", y="latitude", v="t2m").chunk({"time": 1})
    pyramid = create_pyramid(ds, levels=3, x_dim="longitude", y_dim="latitude")
    # edge-to-edge, half a pixel past the poles
    assert pyramid.attrs["spatial:bbox"] == [-1.25, -91.25, 358.75, 91.25]
    store = written(pyramid)
    want = levels_ref(
        ds.t2m.values, ds.t2m.dims, [1, 2, 4], "mean", None, ("longitude", "latitude")
    )
    for level in range(3):
        got = xr.open_zarr(store, group=str(level), consolidated=False)
        np.testing.assert_array_equal(got.t2m, want[level])
        assert (got.latitude.diff("latitude") < 0).all()
        np.testing.assert_array_equal(got.time, ds.time)


@pytest.mark.parametrize("key", ["_FillValue", "missing_value"])
def test_cmip_sentinel_is_masked_when_reopened(key):
    """1e20 is not a float32: compared as declared, it matches no pixel."""
    values = noise((8, 8))
    values[:2, :2] = 1e20
    ds = raster(values)
    ds.v.attrs[key] = 1e20
    pyramid = create_pyramid(ds, levels=2)
    store, other = written(pyramid), MemoryStore()
    pyramid.as_datatree().to_zarr(other, zarr_format=3, consolidated=False)
    for s in (store, other):
        for level, holes in ((0, 4), (1, 1)):
            got = xr.open_zarr(s, group=str(level), consolidated=False).v
            assert np.isnan(got).sum() == holes and got.max() < 101


@pytest.mark.parametrize("stored", ["f4", "f8"])
@pytest.mark.parametrize(
    ("n", "start"), [(3600, 0), (7200, -180 + 0.025), (86400, -180 + 1 / 480)]
)
def test_float32_coordinates_of_a_fine_global_grid(n, start, stored):
    """ERA5-Land, CHIRPS and GEBCO longitudes rounded to float32. The first
    step alone would put GEBCO's east edge 21 pixels off."""
    lon = (start + np.arange(n) * (360 / n)).astype("f4").astype(stored)
    ds = raster(np.zeros((4, n), "u1")).assign_coords(x=lon)
    attrs = create_pyramid(ds, levels=3).attrs
    west, _, east, _ = attrs["spatial:bbox"]
    pixel = 360 / n
    assert west == pytest.approx(start - pixel / 2, abs=0.01 * pixel)
    assert east == pytest.approx(west + 360, abs=0.02 * pixel)


def test_scaled_satellite_reflectance_from_dask():
    """Sentinel-2 L2A: uint16 digital numbers, scale 1e-4, offset -0.1."""
    raw = noise((2, 64, 64), "u2") * 50 + 1
    raw[:, :20, :20] = 0
    ds = raster(raw, ("time", "y", "x"), crs=None)
    ds.v.attrs = {"scale_factor": 1e-4, "add_offset": -0.1, "_FillValue": 0}
    src = written_flat(ds)
    decoded = xr.open_zarr(src, consolidated=False).proj.assign_crs(
        spatial_ref="EPSG:32610"
    )
    store = written(create_pyramid(decoded, levels=3))
    _levels_equal(store, ds, "mean", fill=0)
    level1 = xr.open_zarr(store, group="1", consolidated=False).v
    want = decoded.v.coarsen(x=2, y=2).mean()
    np.testing.assert_allclose(level1, want, atol=0.51e-4, equal_nan=True)


def written_flat(ds: xr.Dataset) -> MemoryStore:
    store = MemoryStore()
    ds.to_zarr(store, zarr_format=3, consolidated=False)
    return store


def test_daily_updates_to_an_icechunk_repo():
    """Append new days, then replace preliminary ones, a commit each."""
    icechunk = pytest.importorskip("icechunk")
    final = raster(noise((6, 32, 32), "i2"), ("time", "y", "x"))
    final["time"] = pd.date_range("2024-01-01", periods=6)
    final.v.encoding = {}
    final.v.attrs = {"scale_factor": 0.1, "add_offset": 0.0, "_FillValue": -1}
    draft = final.copy(deep=True)
    draft.v[4:] = 7
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    steps = [
        (draft, slice(0, 3), {}),
        (draft, slice(3, 5), {"mode": "a", "append_dim": "time"}),
        (draft, slice(5, 6), {"mode": "a", "append_dim": "time"}),
        (final, slice(4, 6), {"mode": "a", "region": {"time": slice(4, 6)}}),
    ]
    for ds, days, kw in steps:
        pyramid = create_pyramid(ds.isel(time=days), levels=3)
        session = repo.writable_session("main")
        written(_small(pyramid, (1, 8, 8), (2, 16, 16)), session.store, **kw)
        session.commit("update")
    store = repo.readonly_session("main").store
    _levels_equal(store, final, "mean", fill=-1)
    got = xr.open_zarr(store, group="2", consolidated=False)
    np.testing.assert_array_equal(got.time, final.time)


def test_pyramid_on_s3(s3_store):
    ds = raster(noise((2, 64, 64)), ("time", "y", "x"))
    for days, kw in (
        (slice(0, 1), {}),
        (slice(1, 2), {"mode": "a", "append_dim": "time"}),
    ):
        pyramid = create_pyramid(ds.isel(time=days), levels=3)
        written(_small(pyramid, (1, 8, 8), (1, 32, 32)), s3_store, **kw)
    _levels_equal(s3_store, ds, "mean")


def test_long_thin_strip():
    """A coastal transect or swath: one side barely survives coarsening."""
    ds = raster(noise((5, 3000)))
    store = written(create_pyramid(ds, levels=3, target_chunk_bytes=4096))
    _levels_equal(store, ds, "mean")
    assert read(store, 2).shape == (1, 750)


def test_dask_source_with_uneven_blocks():
    """Blocks left over from a subset or concat, not on any grid."""
    ds = raster(noise((70, 90)))
    lazy = ds.chunk({"y": (13, 40, 17), "x": (50, 7, 33)})
    _levels_equal(written(create_pyramid(lazy, levels=3)), ds, "mean")


def test_distributed_style_write_through_datatree():
    ds = raster(noise((1024, 1024)))
    pyramid = create_pyramid(ds.chunk({"y": 512, "x": 512}), levels=2)
    store = MemoryStore()
    pyramid.as_datatree().to_zarr(
        store, zarr_format=3, consolidated=False, encoding=pyramid.encoding
    )
    want = written(create_pyramid(ds, levels=2))
    for level in range(2):
        np.testing.assert_array_equal(read(store, level), read(want, level))

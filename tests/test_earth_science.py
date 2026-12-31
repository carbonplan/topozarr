"""Grids, fill values, packings and calendars of real products, searched with
Hypothesis. Each strategy knows the exact answer before topozarr is called."""

import warnings

import numpy as np
import pytest
import xarray as xr
from hypothesis import assume, example, given
from hypothesis import strategies as st
from reference import (
    XR_METHODS,
    examples,
    levels_ref,
    noise,
    raster,
    read,
    stored_bytes,
    written,
)
from topozarr_core import METHODS
from zarr.storage import MemoryStore

from topozarr import attach_geozarr_metadata, create_pyramid, recommend_encoding

# (first pixel centre, step, pixels, crs) along x, as the products publish them
LONGITUDES = {
    "ERA5": (0, 1 / 4, 1440),
    "ERA5-Land": (0, 1 / 10, 3600),
    "IMERG": (-180 + 1 / 20, 1 / 10, 3600),
    "CHIRPS": (-180 + 1 / 40, 1 / 20, 7200),
    "GLORYS": (-180, 1 / 12, 4320),
    "WorldClim 30s": (-180 + 1 / 240, 1 / 120, 43200),
    "GEBCO": (-180 + 1 / 480, 1 / 240, 86400),
    "CESM": (0, 1.25, 288),
    "Pacific, across 180": (150, 1 / 4, 240),
}
LATITUDES = {
    "poles on pixel centres": (-90, 1 / 4, 721),
    "poles on pixel edges": (-90 + 1 / 40, 1 / 20, 3600),
    "CESM": (-90, 180 / 191, 192),
    "GEBCO": (-90 + 1 / 480, 1 / 240, 43200),
}
PROJECTED = {
    "Sentinel-2": ((399965.0, 10.0, 10980), (4900035.0, 10.0, 10980), "EPSG:32610"),
    "Landsat": ((367800.0, 30.0, 7601), (-3400000.0, 30.0, 7731), "EPSG:32719"),
    "NAIP": ((250000.15, 0.3, 9000), (4150000.15, 0.3, 9000), "EPSG:26913"),
    "BedMachine": ((-3333000.0, 500.0, 13333), (-3333000.0, 500.0, 13333), "EPSG:3031"),
    "NSIDC": ((-3837500.0, 25000.0, 304), (-5337500.0, 25000.0, 448), "EPSG:3411"),
}


@st.composite
def product_grids(draw):
    """``(x, y, ideal, crs)``: coordinates as stored, and the exact ``(start,
    step)`` of each axis they were rounded from."""
    if draw(st.booleans()):
        axes = [
            draw(st.sampled_from(list(LONGITUDES.values()))),
            draw(st.sampled_from(list(LATITUDES.values()))),
        ]
        crs, dtype = "EPSG:4326", draw(st.sampled_from(["f4", "f4 as f8", "f8"]))
    else:
        *axes, crs = draw(st.sampled_from(list(PROJECTED.values())))
        dtype = "f8"
    coords, ideal = [], []
    for start, step, n in axes:
        if draw(st.booleans()):  # a regional subset
            first = draw(st.integers(0, n - 16))
            start, n = start + first * step, draw(st.integers(16, n - first))
        if draw(st.booleans()):  # north-up latitudes, or west-facing longitudes
            start, step = start + (n - 1) * step, -step
        values = start + step * np.arange(n)
        coords.append(values if dtype == "f8" else values.astype("f4"))
        ideal.append((start, step))
    if dtype == "f4 as f8":
        coords = [c.astype("f8") for c in coords]
    return *coords, ideal, crs


def _lazy_zeros(x: np.ndarray, y: np.ndarray, crs: str) -> xr.Dataset:
    data = np.broadcast_to(np.zeros(1, "u1"), (y.size, x.size))
    ds = xr.Dataset({"v": (("y", "x"), data)}, {"x": x, "y": y})
    return ds.proj.assign_crs(spatial_ref=crs)


@examples(200)
@given(grid=product_grids(), factors=st.sampled_from([[1], [1, 2, 4], [1, 3, 12]]))
def test_product_grids_are_placed_within_a_hundredth_of_a_pixel(grid, factors):
    x, y, ideal, crs = grid
    attrs = create_pyramid(_lazy_zeros(x, y, crs), factors=factors).attrs
    (x0, dx), (y0, dy) = ideal
    tol = 0.01 * abs(dx), 0.01 * abs(dy)
    for f, level in zip(factors, attrs["multiscales"]["layout"], strict=True):
        a, _, c, _, e, g = level["spatial:transform"]
        ny, nx = level["spatial:shape"]
        assert (ny, nx) == (y.size // f, x.size // f)
        # both edges: an error in the pixel size shows at the far one
        assert c == pytest.approx(x0 - dx / 2, abs=tol[0])
        assert c + a * nx == pytest.approx(x0 - dx / 2 + dx * f * nx, abs=tol[0])
        assert g == pytest.approx(y0 - dy / 2, abs=tol[1])
        assert g + e * ny == pytest.approx(y0 - dy / 2 + dy * f * ny, abs=tol[1])
    edges = [x0 - dx / 2, y0 - dy / 2]
    far = [edges[0] + dx * x.size, edges[1] + dy * y.size]
    want = [*map(min, edges, far), *map(max, edges, far)]
    west, _, east, _ = want
    if crs == "EPSG:4326" and east - west < 360 - tol[0]:
        # crossing the antimeridian puts west above east, as in GeoJSON
        if west < 180 - tol[0] and east > 180 + tol[0]:
            want[2] -= 360
        elif west < -180 - tol[0]:
            want[0] += 360
    assert np.abs(np.subtract(attrs["spatial:bbox"], want)).max() <= max(tol)


def _gaussian(n: int) -> np.ndarray:
    return np.degrees(np.arcsin(np.polynomial.legendre.leggauss(n)[0]))


def _wrapped(n: int) -> np.ndarray:
    lon = np.arange(n) * (360 / n)
    return np.where(lon >= 180, lon - 360, lon)


@given(
    data=st.data(),
    kind=st.sampled_from(["gaussian", "wrapped", "gap", "repeat", "constant", "nan"]),
    dtype=st.sampled_from(["f4", "f8"]),
)
def test_irregular_grids_are_rejected(data, kind, dtype):
    """F-grid latitudes, unsorted longitudes, lost or repeated rows."""
    n = data.draw(st.sampled_from([32, 96, 160, 320, 640]))
    at = data.draw(st.integers(1, n - 2))
    line = -60 + np.arange(n) * 0.1
    x = {
        "gaussian": _gaussian(n),
        "wrapped": _wrapped(n),
        "gap": np.delete(line, at),
        "repeat": np.insert(line, at, line[at]),
        "constant": np.full(n, 12.5),
        "nan": np.where(np.arange(n) == at, np.nan, line),
    }[kind].astype(dtype)
    with pytest.raises(ValueError, match="'x' is not uniformly spaced"):
        create_pyramid(_lazy_zeros(x, np.arange(8.0), "EPSG:4326"), levels=2)


NETCDF_FILL = 9.969209968386869e36
FILLS = {
    "f4": [-9999.0, -32768.0, 0.0, 1e20, NETCDF_FILL, float(np.finfo("f4").min)],
    "f8": [-9999.0, 0.0, 1e20, NETCDF_FILL, -1.7976931348623157e308],
    "i2": [-9999, -32768, 0, 32767, -9999.0],
    "i4": [-2147483647, -9999],
    "u1": [0, 255, 254.0],
    "u2": [0, 65535],
}
SPELLINGS = ["_FillValue", "missing_value", "both", "nan and missing_value"]


@st.composite
def observations(draw, methods=METHODS):
    """``(ds, values, fill, method)``: one variable with holes and extremes."""
    dtype = np.dtype(draw(st.sampled_from(list(FILLS))))
    floating = dtype.kind == "f"
    fill = draw(st.sampled_from(([None] if floating else []) + FILLS[dtype.str[1:]]))
    missing = dtype.type(np.nan if fill is None else fill)
    shape = (2, draw(st.integers(8, 20)), draw(st.integers(8, 20)))
    values = noise(shape, dtype, seed=draw(st.integers(0, 999)))
    rng = np.random.default_rng(draw(st.integers(0, 999)))

    odd = [missing]
    if floating:
        info = np.finfo(dtype)
        odd += [np.nan, np.inf, -np.inf, -0.0, info.smallest_subnormal, info.max]
        odd += [np.nextafter(missing, dtype.type(0)), np.nextafter(missing, np.inf)]
    else:
        info = np.iinfo(dtype)
        odd += [info.min, info.max]
        odd += [v for v in (int(missing) - 1, int(missing) + 1)
                if info.min <= v <= info.max]  # fmt: skip
    for special in draw(st.lists(st.sampled_from(odd), max_size=3)):
        values[rng.random(shape) < 0.1] = special
    cover = draw(st.sampled_from(["none", "swath", "one pixel", "empty"]))
    if cover == "swath":
        values[:, :, shape[2] // 3 :] = missing
    elif cover != "none":
        pixel = values[0, 0, 0]
        values[:] = missing
        values[0, 0, 0] = pixel if cover == "one pixel" else missing

    ds = raster(values, ("time", "y", "x"))
    spelling = draw(st.sampled_from(SPELLINGS))
    if fill is not None:
        if spelling != "missing_value":
            ds.v.attrs["_FillValue"] = fill
        if spelling != "_FillValue":
            ds.v.attrs["missing_value"] = fill
        if spelling.startswith("nan") and floating:
            ds.v.attrs["_FillValue"] = np.nan
    return ds, values, fill, draw(st.sampled_from(methods))


def _masked(values: np.ndarray, fill) -> np.ndarray:
    out = values.astype("f8")
    return (
        out
        if fill is None
        else np.where(values == values.dtype.type(fill), np.nan, out)
    )


def _opened(store, level: int, **kw) -> xr.Dataset:
    return xr.open_zarr(store, group=str(level), consolidated=False, **kw)


@examples(60)
@given(case=observations())
def test_no_data_never_becomes_data(case):
    ds, values, fill, method = case
    store = written(create_pyramid(ds, levels=3, method=method))
    with np.errstate(all="ignore"):
        want = levels_ref(values, ds.v.dims, [1, 2, 4], method, fill)
    for level in range(3):
        np.testing.assert_array_equal(read(store, level), want[level], strict=True)
        # as a user sees it: the sentinel is NaN, everything else is intact
        got = _opened(store, level).v.values
        np.testing.assert_array_equal(got.astype("f8"), _masked(want[level], fill))


@examples(60)
@given(case=observations([*XR_METHODS, "nearest"]), lazy=st.booleans())
def test_datatree_store_reads_like_write(case, lazy):
    ds, values, fill, method = case
    if values.dtype == "f8" and method in ("mean", "sum"):
        # xarray adds a window in another order, which shows if the sum of up to
        # 16 cells overflows
        data = _masked(values, fill)
        assume((np.abs(data[np.isfinite(data)]) < np.finfo("f8").max / 16).all())
    pyramid = create_pyramid(ds.chunk({"time": 1}) if lazy else ds, 3, method=method)
    store, other = written(pyramid), MemoryStore()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # overflow, empty windows
        pyramid.as_datatree().to_zarr(
            other, zarr_format=3, consolidated=False, encoding=pyramid.encoding
        )
    for level in range(3):
        got, want = _opened(other, level).v, _opened(store, level).v
        np.testing.assert_allclose(got, want, rtol=1e-14)


@examples(40)
@given(case=observations())
def test_appending_equals_one_write(case):
    ds, _, _, method = case
    whole = written(create_pyramid(ds, levels=3, method=method))
    pieces = written(create_pyramid(ds.isel(time=[0]), levels=3, method=method))
    last = create_pyramid(ds.isel(time=[1]), levels=3, method=method)
    written(last, pieces, mode="a", append_dim="time")
    for level in range(3):
        np.testing.assert_array_equal(read(pieces, level), read(whole, level))
        xr.testing.assert_equal(_opened(pieces, level), _opened(whole, level))


@examples(60)
@given(
    attrs=st.fixed_dictionaries(
        {},
        optional={
            "scale_factor": st.sampled_from([0.1, 2.0]),
            "add_offset": st.sampled_from([5.0, 273.15]),
            "_FillValue": st.just(-1),
            "missing_value": st.just(-1),
        },
    ),
    dtype=st.sampled_from(["i2", "i4", "f4"]),
    decode=st.tuples(st.booleans(), st.booleans()),
    region=st.booleans(),
    stored_fill=st.sampled_from([-1, -99]),
)
def test_scaled_time_series_survive_appends(attrs, dtype, decode, region, stored_fill):
    """Orbit numbers, sun angles and quality flags: one value per time step,
    stored like the data but not coarsened."""
    # xarray itself cannot write floats back with only a missing_value
    assume(dtype != "f4" or "_FillValue" in attrs or "missing_value" not in attrs)
    raw = np.array([1, 2, -1, 4], dtype)

    def source(days: slice, fill: int, mask_and_scale: bool) -> xr.Dataset:
        ds = raster(noise((4, 8, 8)), ("time", "y", "x"), crs=None)
        own = {k: np.dtype(dtype).type(fill) if v == -1 else v
               for k, v in attrs.items()}  # fmt: skip
        values = np.where(raw == -1, fill, raw).astype(dtype) if own else raw
        ds["angle"] = ("time", values, own)
        flat = MemoryStore()
        ds.to_zarr(flat, zarr_format=3, consolidated=False)
        opened = xr.open_zarr(flat, consolidated=False, mask_and_scale=mask_and_scale)
        opened = opened.proj.assign_crs(spatial_ref="EPSG:4326")
        return opened.isel(time=days)

    masked = bool({"_FillValue", "missing_value"} & attrs.keys())
    stored_fill = stored_fill if masked else -1
    first = source(slice(0, 4 if region else 2), stored_fill, decode[0])
    store = written(create_pyramid(first, levels=2))
    where = {"region": {"time": slice(2, 4)}} if region else {"append_dim": "time"}
    rest = source(slice(2, 4), -1, decode[1])
    written(create_pyramid(rest, levels=2), store, mode="a", **where)
    want = np.where((raw == -1) & masked, np.nan, raw.astype("f8"))
    want = want * attrs.get("scale_factor", 1) + attrs.get("add_offset", 0)
    for level in range(2):
        np.testing.assert_allclose(_opened(store, level).angle, want, rtol=1e-6)


@pytest.mark.parametrize("dtype", ["i8", "u8"])
def test_wide_integer_series_are_never_rounded(dtype):
    """Decoding nanosecond counts to float would lose the last digits."""
    ds = raster(noise((2, 8, 8)), ("time", "y", "x"))
    counts = np.array([2**60 + 1, 2**60 + 3], dtype)
    ds["ns"] = ("time", counts, {"_FillValue": 0})
    store = written(create_pyramid(ds.isel(time=[0]), levels=2))
    before = stored_bytes(store)
    with pytest.raises(ValueError, match="_FillValue"):
        last = create_pyramid(ds.isel(time=[1]), levels=2)
        written(last, store, mode="a", append_dim="time")
    assert stored_bytes(store) == before


BAD = {
    "fill too big": lambda ds: ds.v.attrs.update(_FillValue=70000),
    "fill nan": lambda ds: ds.v.attrs.update(_FillValue=np.nan),
    "fill is text": lambda ds: ds.v.attrs.update(_FillValue="none"),
    "two sentinels": lambda ds: ds.v.attrs.update(_FillValue=-1, missing_value=-2),
    "missing_value list": lambda ds: ds.v.attrs.update(missing_value=[-1, -2]),
    "half floats": lambda ds: ds.update({"v": ds.v.astype("f2")}),
    "big-endian": lambda ds: ds.update({"v": ds.v.astype(">i2")}),
    "boolean mask": lambda ds: ds.update({"v": ds.v > 3}),
    "time deltas": lambda ds: ds.update({"v": ds.v.astype("m8[ns]")}),
    "complex": lambda ds: ds.update({"v": ds.v.astype("c8")}),
    "gap in x": lambda ds: ds.update({"x": np.delete(np.arange(17.0), 5)}),
}


@pytest.mark.parametrize("how", BAD)
def test_rejected_input_leaves_an_existing_store_alone(how):
    good = raster(noise((2, 16, 16), "i2"), ("time", "y", "x"))
    store = written(create_pyramid(good, levels=2))
    before = stored_bytes(store)
    bad = good.copy(deep=True)
    BAD[how](bad)
    with pytest.raises((ValueError, TypeError)):
        written(create_pyramid(bad, levels=2), store)
    assert stored_bytes(store) == before


PACKINGS = {
    "Sentinel-2": ("u2", 1e-4, -0.1, 0),
    "MODIS LST": ("u2", 0.02, 0.0, 0),
    "MODIS NDVI": ("i2", 1e-4, 0.0, -3000),
    "ERA5 t2m": ("i2", 0.0017283, 264.7, -32767),
    "OISST": ("i2", 0.01, 0.0, -999),
    "cloud fraction": ("u1", 0.01, 0.0, 255),
}


@examples(60)
@given(
    data=st.data(),
    product=st.sampled_from(list(PACKINGS)),
    also_missing_value=st.booleans(),
    unsigned=st.booleans(),
    decode=st.booleans(),
    attr_dtype=st.sampled_from([np.float32, np.float64]),
    method=st.sampled_from(["mean", "max", "min", "nearest"]),
)
def test_packed_products_decode_to_the_coarsened_physical_values(
    data, product, also_missing_value, unsigned, decode, attr_dtype, method
):
    dtype, scale, offset, fill = PACKINGS[product]
    raw = noise((2, 12, 16), dtype, seed=data.draw(st.integers(0, 999))) + 1
    raw = raw.astype(dtype)
    raw[:, :5, :7] = fill
    unsigned = unsigned and dtype[0] == "u"
    # the netCDF-3 way to store unsigned numbers: signed, with a flag
    stored = raw.astype(dtype.replace("u", "i")) if unsigned else raw
    assume(not unsigned or decode)  # raw ones are rejected, see below
    ds = raster(stored, ("time", "y", "x"), crs=None)
    ds.v.attrs = {
        "scale_factor": attr_dtype(scale),
        "add_offset": attr_dtype(offset),
        "_FillValue": stored[0, 0, 0],
    }
    if also_missing_value:
        ds.v.attrs["missing_value"] = ds.v.attrs["_FillValue"]
    if unsigned:
        ds.v.attrs["_Unsigned"] = "true"
    src = MemoryStore()
    ds.to_zarr(src, zarr_format=3, consolidated=False)
    opened = xr.open_zarr(src, consolidated=False, mask_and_scale=decode)
    opened = opened.proj.assign_crs(spatial_ref="EPSG:4326")
    store = written(create_pyramid(opened, levels=3, method=method))

    physical = np.where(raw == raw.dtype.type(fill), np.nan, raw * scale + offset)
    want = levels_ref(physical, ds.v.dims, [1, 2, 4], method)
    for level in range(3):
        assert unsigned or read(store, level).dtype == stored.dtype
        got = _opened(store, level).v.values
        # an integer mean rounds to the nearest stored step, once per level
        rounding = 0.5 * level * scale if method == "mean" else 0
        np.testing.assert_allclose(
            got, want[level], rtol=1e-6, atol=rounding + 1e-6 * abs(offset) + 1e-9
        )


def _flagged(raw: np.ndarray, flag: str, **attrs) -> xr.Dataset:
    """Opened as docs/tips.md shows for keeping the integer dtype."""
    ds = raster(raw, ("time", "y", "x"), crs=None)
    ds.v.attrs = {"_Unsigned": flag, **attrs}
    src = MemoryStore()
    ds.to_zarr(src, zarr_format=3, consolidated=False)
    opened = xr.open_zarr(src, consolidated=False, mask_and_scale=False)
    return opened.proj.assign_crs(spatial_ref="EPSG:4326")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("dtype", "flag"), [("i1", "true"), ("u1", "false")])
def test_raw_unsigned_flag_is_never_coarsened_by_the_wrong_sign(method, dtype, flag):
    """200 stored as int8 is -56: every method but nearest compares or adds it."""
    raw = np.full((1, 8, 8), 200, "u1")
    raw[:, ::2, ::2] = 100
    ds = _flagged(raw.view(dtype), flag, scale_factor=0.5, add_offset=1.0)
    if method != "nearest":
        with pytest.raises(ValueError, match="'v' .*_Unsigned.*mask_and_scale=True"):
            create_pyramid(ds, levels=2, method=method)
        return
    store = written(create_pyramid(ds, levels=2, method=method))
    np.testing.assert_array_equal(read(store, 1), ds.v[:, ::2, ::2], strict=True)
    assert (_opened(store, 1).v == 100 * 0.5 + 1).all()


@pytest.mark.parametrize(("dtype", "flag"), [("u1", "true"), ("i1", "false")])
def test_unsigned_flag_that_agrees_with_the_dtype_changes_nothing(dtype, flag):
    raw = noise((1, 8, 8), dtype)
    store = written(create_pyramid(_flagged(raw, flag), levels=2))
    want = levels_ref(raw, ("time", "y", "x"), [1, 2], "mean")
    np.testing.assert_array_equal(read(store, 1), want[1], strict=True)


@examples(30)
@given(
    calendar=st.sampled_from(["standard", "noleap", "all_leap", "360_day", "julian"]),
    start=st.sampled_from(["2000-02-27", "1999-12-29", "1850-01-01", "2100-02-26"]),
    freq=st.sampled_from(["D", "6h", "MS"]),
    cuts=st.sets(st.integers(1, 5), max_size=3),
)
@example(calendar="noleap", start="2000-02-27", freq="D", cuts={2})
def test_appends_keep_any_calendar(calendar, start, freq, cuts):
    """Model calendars, across leap days, month ends and year ends."""
    pytest.importorskip("cftime")
    time = xr.date_range(
        start,
        periods=6,
        freq=freq,
        calendar=calendar,
        use_cftime=calendar != "standard",
    )
    values = noise((6, 8, 8))
    ds = raster(values, ("time", "y", "x")).assign_coords(time=time)
    if freq == "6h":
        ds.time.encoding["units"] = "hours since 1850-01-01"
    edges = [0, *sorted(cuts), 6]
    store = None
    for a, b in zip(edges, edges[1:]):
        kw = {"mode": "a", "append_dim": "time"} if a else {}
        part = ds.isel(time=slice(a, b))
        store = written(create_pyramid(part, levels=3), store, **kw)
    want = levels_ref(values, ds.v.dims, [1, 2, 4], "mean")
    for level in range(3):
        got = _opened(store, level)
        np.testing.assert_array_equal(got.v, want[level])
        assert (got.time.values == ds.time.values).all()
        assert got.time.dt.calendar in (calendar, "proleptic_gregorian")


@given(grid=product_grids())
def test_flat_metadata_places_a_dataset_like_its_pyramid(grid):
    x, y, _, crs = grid
    ds = _lazy_zeros(x, y, crs).assign_attrs(title="keep")
    flat = attach_geozarr_metadata(ds)
    assert ds.attrs == {"title": "keep"}
    root = create_pyramid(ds, levels=2).attrs
    root = root | root["multiscales"]["layout"][0]
    same = [k for k in root if k.startswith(("spatial:", "proj:"))]
    assert len(same) == 7
    assert {k: flat.attrs[k] for k in same} == {k: root[k] for k in same}
    assert flat.attrs["title"] == "keep"
    assert attach_geozarr_metadata(flat).attrs == flat.attrs
    assert flat.v.variable._data is ds.v.variable._data  # attrs only, no copy


@examples(40)
@given(
    data=st.data(),
    dtype=st.sampled_from(["u1", "i2", "f4", "f8"]),
    sizes=st.tuples(st.integers(1, 3), st.integers(1, 700), st.integers(1, 700)),
    cps=st.sampled_from([None, 1, 2, 4]),
)
def test_recommended_encoding_is_writable(data, dtype, sizes, cps):
    """xarray and zarr accept it, dask source or not, and nothing is lost."""
    ds = raster(noise(sizes, dtype), ("time", "y", "x"), crs=None)
    if data.draw(st.booleans()):
        ds = ds.chunk({"y": 512, "x": 512})
    encoding = recommend_encoding(ds, target_chunk_bytes=65536, chunks_per_shard=cps)
    assert ("shards" in encoding["v"]) == (cps is not None)
    store = MemoryStore()
    ds.to_zarr(store, zarr_format=3, consolidated=False, encoding=encoding)
    np.testing.assert_array_equal(xr.open_zarr(store, consolidated=False).v, ds.v)

"""Whole-pyramid invariants, searched with Hypothesis.

1. ``write`` stores the reference values at every level, whatever the dtype,
   method, dim order, source kind, chunk layout, memory budget or worker count.
2. ``summary`` predicts what ``write`` does.
3. Appends and region rewrites, in any sequence, equal one full build.
4. ``as_datatree`` equals ``write``.
5. Level coordinates, transforms and shapes describe the same grid.
"""

import dask.array
import numpy as np
import pytest
import xarray as xr
import zarr
from hypothesis import given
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
from topozarr_core import DTYPES, METHODS
from zarr.storage import MemoryStore

from topozarr import Pyramid, create_pyramid
from topozarr.coarsen import _resolve_factors

FACTORS = [[1], [1, 2], [1, 2, 4], [1, 2, 4, 8], [1, 4], [1, 3, 6], [1, 5], [1, 2, 8]]
BUDGETS = st.sampled_from([1, 600, 5000, 1 << 28])


@st.composite
def variables(draw, dtypes=DTYPES):
    """``(data, dims, fill)`` with y and x anywhere among the dims."""
    extra = draw(
        st.dictionaries(
            st.sampled_from(["time", "band", "z"]),
            st.integers(1, 3),
        )
    )
    sizes = {**extra, "y": draw(st.integers(8, 25)), "x": draw(st.integers(8, 25))}
    dims = tuple(draw(st.permutations(list(sizes))))
    shape = tuple(sizes[d] for d in dims)
    dtype = np.dtype(draw(st.sampled_from(dtypes)))
    rng = np.random.default_rng(draw(st.integers(0, 2**16)))
    data = noise(shape, dtype, seed=int(rng.integers(2**16)))
    if draw(st.booleans()):
        data = (data // 25).astype(dtype)  # classes: ties and majorities
    fill = draw(st.sampled_from([None, 0, 120] + ([-9999.0] * (dtype.kind == "f"))))
    missing = np.nan if fill is None else fill
    if fill is not None or dtype.kind == "f":
        data[rng.random(shape) < draw(st.sampled_from([0, 0.3]))] = missing
        # a block big enough to leave whole windows, chunks and shards empty
        data[tuple(slice(0, n // 2 + 1) for n in shape)] = missing
    return data, dims, fill


def _sourced(ds: xr.Dataset, kind: str, block: int) -> xr.Dataset:
    """The same dataset as a numpy, dask or lazy zarr source."""
    if kind == "numpy":
        return ds
    if kind == "dask":
        return ds.chunk({"y": block, "x": block})
    store = MemoryStore()
    chunks = tuple(min(block, n) for n in ds.v.shape)
    ds.to_zarr(
        store, zarr_format=3, consolidated=False, encoding={"v": {"chunks": chunks}}
    )
    lazy = xr.open_zarr(store, consolidated=False, chunks=None, mask_and_scale=False)
    return lazy.set_coords("spatial_ref").proj.assign_crs(spatial_ref="EPSG:4326")


@st.composite
def layouts(draw, pyramid: Pyramid, name: str = "v"):
    """Replace the plan's chunks (one per small raster) with small ones that
    differ per level and need not nest."""
    for level in range(pyramid.levels):
        dims = pyramid.level_templates[level][name].dims
        chunks = tuple(
            draw(st.integers(5, 11) if d in ("x", "y") else st.integers(1, 2))
            for d in dims
        )
        enc = {"chunks": chunks}
        if draw(st.booleans()):
            enc["shards"] = tuple(c * draw(st.integers(1, 3)) for c in chunks)
        pyramid.encoding[f"/{level}"][name] = enc


@pytest.mark.regression("10d008e")
@examples(100)
@given(
    data=st.data(),
    variable=variables(),
    method=st.sampled_from(METHODS),
    factors=st.sampled_from(FACTORS),
    source=st.sampled_from(["numpy", "dask", "zarr"]),
    budget=BUDGETS,
    workers=st.integers(1, 4),
)
def test_write_stores_the_reference(
    data, variable, method, factors, source, budget, workers
):
    values, dims, fill = variable
    ds = _sourced(
        raster(values, dims, fill=fill), source, data.draw(st.integers(4, 11))
    )
    pyramid = create_pyramid(ds, factors=factors, method=method)
    data.draw(layouts(pyramid))
    kw = {"max_region_bytes": budget, "max_workers": workers}
    plan = pyramid.summary(**kw)
    store = MemoryStore()
    stats = pyramid.write(store, stats=True, **kw)

    for level, want in enumerate(levels_ref(values, dims, factors, method, fill)):
        np.testing.assert_array_equal(read(store, level), want, strict=True)
        arr = zarr.open_array(store, path=f"{level}/v")
        assert arr.metadata.dimension_names == dims
        assert (arr.chunks, arr.shards) == (
            pyramid.encoding[f"/{level}"]["v"]["chunks"],
            pyramid.encoding[f"/{level}"]["v"].get("shards"),
        )
        planned = plan["levels"][str(level)]["arrays"]["v"]
        objects = [k for k in store._store_dict if k.startswith(f"{level}/v/c/")]
        assert len(objects) <= planned["objects"]
        assert planned["nbytes"] == want.nbytes and planned["shape"] == want.shape

    passes = {k: v for k, v in plan["levels"].items() if "workers" in v}
    assert passes.keys() == stats.keys()
    for level, entry in passes.items():
        for key in ("workers", "regions", "region_shapes"):
            assert entry[key] == stats[level][key]
        assert entry["workers"] == workers


@examples(40)
@given(
    data=st.data(),
    variable=variables(dtypes=["float32", "uint8"]),
    method=st.sampled_from(METHODS),
    factors=st.sampled_from([f for f in FACTORS if len(f) > 2]),
    budget=BUDGETS,
)
def test_bytes_do_not_depend_on_the_write_plan(data, variable, method, factors, budget):
    """One call, or one call per level reading the level below back."""
    values, dims, fill = variable
    pyramid = create_pyramid(
        raster(values, dims, fill=fill), factors=factors, method=method
    )
    data.draw(layouts(pyramid))
    once = written(pyramid, max_region_bytes=budget, max_workers=2)
    stepwise = written(pyramid, levels=[0])
    for level in range(1, len(factors)):
        written(pyramid, stepwise, mode="a", levels=[level])
    assert stored_bytes(once) == stored_bytes(stepwise)


@st.composite
def edits(draw):
    """How a time series reaches its final state: the length of the first
    write, then appends, then rewrites of random ranges."""
    cuts = sorted(draw(st.sets(st.integers(1, 8), min_size=1, max_size=3)) | {9})
    ranges = st.tuples(st.integers(0, 8), st.integers(1, 9)).map(
        lambda r: slice(r[0], min(9, r[0] + r[1]))
    )
    return cuts, draw(st.lists(ranges, max_size=1))


@examples(20)
@given(
    data=st.data(),
    edit=edits(),
    method=st.sampled_from(METHODS),
    dtype=st.sampled_from(["f4", "i2"]),
    time_axis=st.integers(0, 2),
    budget=BUDGETS,
)
def test_appends_and_rewrites_equal_a_full_build(
    data, edit, method, dtype, time_axis, budget
):
    cuts, rewrites = edit
    fill = None if dtype == "f4" else 99
    dims = ["y", "x"]
    dims.insert(time_axis, "time")
    shape = [9 if d == "time" else 12 for d in dims]
    final = noise(tuple(shape), dtype)
    final[tuple(slice(0, 8) for _ in shape)] = np.nan if fill is None else fill
    draft = noise(tuple(shape), dtype, seed=1)

    def pyramid(values: np.ndarray, span: slice) -> Pyramid:
        ds = raster(values, tuple(dims), fill=fill)
        ds["count"] = ("time", np.arange(9))
        # without time: an append leaves the stored values alone
        ground = noise((12, 12)) if values is draft and not span.start else 0
        ds["elevation"] = (("y", "x"), np.broadcast_to(ground, (12, 12)))
        return create_pyramid(ds.isel(time=span), factors=[1, 2, 4], method=method)

    kw = {"max_region_bytes": budget, "max_workers": 3}
    first = pyramid(draft, slice(0, cuts[0]))
    data.draw(layouts(first))
    store = written(first, **kw)
    for a, b in zip(cuts, cuts[1:]):
        written(pyramid(draft, slice(a, b)), store, mode="a", append_dim="time", **kw)
    state = draft.copy()
    for span in [*rewrites, slice(0, 9)]:
        at = tuple(span if d == "time" else slice(None) for d in dims)
        for level, want in enumerate(
            levels_ref(state, tuple(dims), [1, 2, 4], method, fill)
        ):
            np.testing.assert_array_equal(read(store, level), want, strict=True)
        state[at] = final[at]
        written(pyramid(state, span), store, mode="a", region={"time": span}, **kw)
    for level, want in enumerate(
        levels_ref(final, tuple(dims), [1, 2, 4], method, fill)
    ):
        np.testing.assert_array_equal(read(store, level), want, strict=True)
        np.testing.assert_array_equal(read(store, level, "count"), np.arange(9))
    np.testing.assert_array_equal(read(store, 0, "elevation"), noise((12, 12)))


@pytest.mark.regression("cf8a4ed", "e5145d3")
@examples(40)
@given(
    variable=variables(),
    method=st.sampled_from([*XR_METHODS, "nearest"]),
    factors=st.sampled_from(FACTORS),
    lazy=st.booleans(),
)
def test_as_datatree_equals_write(variable, method, factors, lazy):
    values, dims, fill = variable
    ds = raster(values, dims, fill=fill).assign(
        row=("y", noise((values.shape[dims.index("y")],), "i2"))
    )
    ds = ds.assign(scalar=7)[["scalar", "v", "row"]]
    ds = ds.chunk({"y": 8}) if lazy else ds
    pyramid = create_pyramid(ds, factors=factors, method=method)
    store = written(pyramid)
    tree = pyramid.as_datatree()
    assert tree.attrs == pyramid.attrs
    for level in range(pyramid.levels):
        node = tree[str(level)].ds
        assert isinstance(node.v.data, dask.array.Array) == lazy
        for name in ("v", "row"):
            got, want = node[name].values, read(store, level, name)
            if got.dtype == "f8" and method in ("mean", "sum"):
                # xarray adds in another order; only f8 is too narrow to hide it
                np.testing.assert_allclose(got, want, rtol=1e-14, strict=True)
            else:
                np.testing.assert_array_equal(got, want, strict=True)
        for name in ("x", "y"):
            np.testing.assert_allclose(node[name], read(store, level, name), rtol=1e-12)


@st.composite
def grids(draw):
    """Regular grids of either orientation: degrees to kilometres per pixel."""
    sizes = [draw(st.integers(1, 64)) for _ in range(2)]
    steps = [
        draw(st.floats(1e-4, 1e4)) * draw(st.sampled_from([1, -1])) for _ in range(2)
    ]
    starts = [
        draw(st.floats(-1e6, 1e6)) if abs(s) > 1 else draw(st.floats(-180, 180))
        for s in steps
    ]
    return [a + s * np.arange(n) for a, s, n in zip(starts, steps, sizes)], steps


@given(grid=grids(), factors=st.sampled_from(FACTORS))
def test_level_grids_cover_the_same_ground(grid, factors):
    (x, y), (dx, dy) = grid
    ds = xr.Dataset(
        {"v": (("y", "x"), np.zeros((y.size, x.size), "u1"))}, {"x": x, "y": y}
    ).proj.assign_crs(spatial_ref="EPSG:3857")
    small = min(x.size, y.size)
    if small < factors[-1]:
        with pytest.raises(ValueError, match="cannot coarsen"):
            create_pyramid(ds, factors=factors)
        return
    if small == 1:
        with pytest.raises(ValueError, match="cannot infer resolution"):
            create_pyramid(ds, factors=factors)
        return
    pyramid = create_pyramid(ds, factors=factors)
    attrs = pyramid.attrs
    layout = attrs["multiscales"]["layout"]
    # compare in pixels: rounding in x scales with its magnitude, not with dx
    px = abs(dx) * 1e-3 * x.size, abs(dy) * 1e-3 * y.size
    west, south, east, north = attrs["spatial:bbox"]
    assert east - west == pytest.approx(abs(dx) * x.size, abs=px[0])
    assert north - south == pytest.approx(abs(dy) * y.size, abs=px[1])
    assert west == pytest.approx(x.min() - abs(dx) / 2, abs=px[0])
    assert south == pytest.approx(y.min() - abs(dy) / 2, abs=px[1])
    for level, (f, entry) in enumerate(zip(factors, layout, strict=True)):
        a, b, c, d, e, g = entry["spatial:transform"]
        assert (b, d) == (0, 0)
        assert [a, e] == pytest.approx([dx * f, dy * f], rel=1e-3)
        # the top-left corner never moves
        assert c == pytest.approx(x[0] - dx / 2, abs=px[0])
        assert g == pytest.approx(y[0] - dy / 2, abs=px[1])
        assert entry["spatial:shape"] == [y.size // f, x.size // f]
        template = pyramid.level_templates[level]
        assert template.v.shape == (y.size // f, x.size // f)
        for dim, full in (("x", x), ("y", y)):
            n = full.size // f
            np.testing.assert_allclose(
                template[dim], full[: n * f].reshape(n, f).mean(axis=1), rtol=1e-9
            )
        if level:
            step = f / factors[level - 1]
            assert entry["transform"] == {"scale": [step] * 2, "translation": [0, 0]}


@given(nx=st.integers(1, 10**6), ny=st.integers(1, 10**6), min_dim=st.integers(1, 2048))
def test_auto_levels_stop_at_min_dim(nx, ny, min_dim):
    n = min(nx, ny)
    factors = _resolve_factors("auto", None, n, min_dim)
    assert factors == [2**i for i in range(len(factors))]
    assert len(factors) == 1 or n // factors[-1] >= min_dim
    assert n // (2 * factors[-1]) < min_dim


@examples(40)
@given(
    data=st.data(),
    scale=st.sampled_from([1e-4, 0.01, 0.5, 2.0]),
    offset=st.sampled_from([0.0, -0.1, 273.15]),
    dtype=st.sampled_from(["int16", "uint16", "uint8", "int32"]),
    method=st.sampled_from(METHODS),
    source=st.sampled_from(["loaded", "dask", "lazy"]),
    budget=BUDGETS,
)
def test_decoded_and_raw_packed_sources_write_the_same(
    data, scale, offset, dtype, method, source, budget
):
    """Opening a scaled-integer file with or without ``mask_and_scale``."""
    info = np.iinfo(dtype)
    fill = data.draw(st.sampled_from([int(info.min), int(info.max), 0]))
    raw = noise((2, 12, 14), dtype)
    raw[:, :5, :5] = fill
    ds = raster(raw, ("time", "y", "x"), crs=None)
    ds["gain"] = ("time", raw[:, 6, 6])  # not spatial: packed through xarray
    for name in ("v", "gain"):
        ds[name].attrs = {
            "scale_factor": scale,
            "add_offset": offset,
            "_FillValue": fill,
        }
    src = MemoryStore()
    ds.to_zarr(
        src, zarr_format=3, consolidated=False, encoding={"v": {"chunks": (1, 5, 5)}}
    )
    stores = []
    for decode in (True, False):
        chunks = {} if source == "dask" else None
        opened = xr.open_zarr(
            src, consolidated=False, chunks=chunks, mask_and_scale=decode
        )
        opened = opened.load() if source == "loaded" else opened
        pyramid = create_pyramid(
            opened.proj.assign_crs(spatial_ref="EPSG:4326"), levels=3, method=method
        )
        stores.append(written(pyramid, max_region_bytes=budget, max_workers=2))
        if method != "mode" and decode:
            tree = pyramid.as_datatree()
            for level in range(3):
                np.testing.assert_array_equal(
                    tree[str(level)].ds.v.values, read(stores[0], level), strict=True
                )
    want = levels_ref(raw, ("time", "y", "x"), [1, 2, 4], method, fill)
    for level in range(3):
        for store in stores:
            np.testing.assert_array_equal(read(store, level), want[level], strict=True)
            arr = zarr.open_array(store, path=f"{level}/v")
            assert arr.attrs["scale_factor"] == scale
            assert arr.attrs["add_offset"] == offset
            assert arr.fill_value == fill
        np.testing.assert_array_equal(
            read(stores[0], level, "gain"), read(stores[1], level, "gain"), strict=True
        )

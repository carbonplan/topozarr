"""Chunk and shard sizes: ``recommend_encoding`` and the arithmetic below it."""

import math

import numpy as np
import pytest
import xarray as xr
import zarr
from hypothesis import given
from hypothesis import strategies as st
from reference import noise, raster, read, written
from zarr.storage import MemoryStore

from topozarr import create_pyramid, recommend_encoding
from topozarr.chunking import (
    VALID_CHUNKS_PER_SHARD,
    calculate_chunk_size,
    calculate_shard_size,
    fill_nonspatial_shards,
    get_ideal_1d,
    get_ideal_dim,
    snap_chunk_to_source,
)

TARGET = 512 * 1024
CPS = st.sampled_from(sorted(VALID_CHUNKS_PER_SHARD))


def _blank(shape, dims=("y", "x"), dtype="f4", crs="EPSG:4326") -> xr.Dataset:
    """A raster of any size that takes no memory."""
    data = np.broadcast_to(np.zeros(1, dtype), shape)
    ds = xr.Dataset(
        {"v": (dims, data)},
        coords={d: np.arange(float(n)) for d, n in zip(dims, shape)},
    )
    return ds if crs is None else ds.proj.assign_crs(spatial_ref=crs)


# --- arithmetic ---


@given(n=st.integers(1, 10**7), itemsize=st.sampled_from([1, 2, 4, 8]), cps=CPS)
def test_chunk_and_shard_bounds(n, itemsize, cps):
    ideal = get_ideal_dim(itemsize, TARGET)
    chunk = calculate_chunk_size(n, ideal)
    assert chunk == n if n <= ideal else ideal / 2 <= chunk <= ideal
    shard = calculate_shard_size(n, chunk, cps)
    assert shard % chunk == 0 and chunk <= shard <= min(n, cps * chunk)
    # no smaller than asked unless the dim has no more whole chunks
    assert shard == cps * chunk or n - shard < chunk


def test_ideal_sizes():
    assert get_ideal_dim(4, 4 * 500**2) == 500
    assert str(get_ideal_1d(8, 8 * 5000 + 1)) == "5000"  # whole: a chunk size
    assert calculate_chunk_size(100, 64) == 100  # small enough for one chunk
    assert get_ideal_dim(8, 1) == get_ideal_1d(8, 1) == 128  # floor
    assert calculate_chunk_size(129, 64) == 128  # floor
    assert calculate_chunk_size(2000, 512) == 500  # even split, not 512 + rest


@given(
    n=st.integers(1, 100_000),
    src=st.integers(1, 4096),
    cps=st.none() | CPS,
    itemsize=st.sampled_from([1, 2, 4, 8]),
    flex=st.booleans(),
)
def test_snapped_shards_nest_with_the_source(n, src, cps, itemsize, flex):
    ideal = get_ideal_dim(itemsize, TARGET)
    got = snap_chunk_to_source(n, ideal, src, cps, flex=flex)
    if n <= ideal:
        assert got is None  # one chunk: nothing to align
        return
    shards = {
        (c, k)
        for k in VALID_CHUNKS_PER_SHARD
        if k <= (cps or 1) and (flex or k == (cps or 1))
        for c in range(max(128, math.ceil(ideal / 2)), 2 * ideal + 1)
        if src % (k * c) == 0
    }
    if got is None:
        assert not shards  # never gives up while a dividing shard exists
        return
    chunk, k = got
    assert chunk >= 128 and ideal / 2 <= chunk <= 2 * ideal
    assert k in VALID_CHUNKS_PER_SHARD and k <= (cps or 1)
    if flex and shards:
        # dask can only write shards that divide its blocks
        assert src % (chunk * k) == 0
        assert k == max(found for _, found in shards)
    else:
        assert k == (cps or 1)
        assert src % (chunk * k) == 0 or (chunk * k) % src == 0


@pytest.mark.parametrize(
    ("src", "cps", "flex", "want"),
    [
        (3600, 4, True, (300, 4)),  # divides at the requested count
        (3600, None, True, (360, 1)),  # unsharded: the chunk itself divides
        (3600, 2, True, (360, 2)),  # an upper bound, never raised
        (750, 4, True, (375, 2)),  # lowered until a shard divides
        (256, 4, True, (256, 1)),
        (256, 4, False, (384, 4)),  # not dask: keep the count, use a multiple
        (128, 4, True, (352, 4)),  # no usable divisor: a multiple
        (1009, 4, True, None),  # prime
        (0, 4, True, None),
        (1, 4, True, (362, 4)),  # any chunk is a multiple of one pixel
    ],
)
def test_snap_worked_examples(src, cps, flex, want):
    kw = {} if flex else {"flex": False}  # dask-safe unless told otherwise
    assert snap_chunk_to_source(20_000, 362, src, cps, **kw) == want


@pytest.mark.parametrize(
    ("n", "ideal", "src", "cps", "want"),
    [
        (1000, 128, 128, 1, (128, 1)),  # the smallest chunk allowed
        (129, 128, 128, 1, (128, 1)),  # the first size that needs two
        (9000, 200, 301, 2, (301, 2)),  # only two source chunks split in two
    ],
)
def test_snap_at_the_limits(n, ideal, src, cps, want):
    assert snap_chunk_to_source(n, ideal, src, cps, flex=False) == want


def test_snap_accepts_half_the_ideal_chunk():
    """Rather than fewer chunks per shard."""
    assert snap_chunk_to_source(9000, 256, 256, 2) == (128, 2)


@given(
    spatial=st.tuples(st.integers(1, 1500), st.integers(1, 1500)),
    extra=st.lists(st.integers(1, 5000), max_size=3),
    itemsize=st.sampled_from([1, 4, 8]),
    cps=CPS,
)
def test_leftover_shard_budget_is_bounded(spatial, extra, itemsize, cps):
    chunks = [1] * len(extra) + list(spatial)
    shards = [1] * len(extra) + [cps * c for c in spatial]
    shape = (*extra, *shards[-2:])
    out = fill_nonspatial_shards(
        shards, chunks, shape, list(range(len(extra))), itemsize, TARGET, cps
    )
    assert out[-2:] == shards[-2:]
    assert all(1 <= o <= n and type(o) is int for o, n in zip(out, shape))
    if cps == 1:
        assert out == shards  # "one chunk per shard" stays literal
    if out != shards:
        assert math.prod(out) * itemsize <= TARGET * cps**2
        # 16 B of index per inner chunk: a literal 2 KB, not MAX_INNER_CHUNKS,
        # so raising that constant fails here
        assert math.prod(o // c for o, c in zip(out, chunks)) * 16 <= 2048


@pytest.mark.parametrize(
    ("shape", "nonspatial", "want"),
    [
        ((9, 318, 708), [0], [9, 318, 708]),  # fits in what is left of 8 MB
        ((25, 318, 708), [0], [9, 318, 708]),  # capped by bytes
        ((100, 6, 318, 708), [0, 1], [1, 6, 318, 708]),  # innermost first
        ((5000, 28, 56), [0], [128, 28, 56]),  # capped by inner chunk count
        ((4, 318, 708, 3), [0, 3], [3, 318, 708, 3]),
    ],
)
def test_leftover_shard_budget_examples(shape, nonspatial, want):
    shards = [1 if i in nonspatial else n for i, n in enumerate(shape)]
    chunks = [n // 2 if n == 708 else n for n in shards]
    assert (
        fill_nonspatial_shards(shards, chunks, shape, nonspatial, 4, TARGET, 4) == want
    )


# --- recommend_encoding ---


@st.composite
def flat_rasters(draw):
    """Any dim names and order, sizes from one pixel up, with extra dims."""
    x, y = draw(st.permutations(["x", "lon", "X", "easting"]))[:2]
    sizes = st.integers(1, 130) | st.integers(1000, 9000)
    shape = {x: draw(sizes), y: draw(sizes)}
    shape |= draw(
        st.dictionaries(
            st.sampled_from(["time", "band"]), st.integers(1, 400), max_size=2
        )
    )
    dims = tuple(draw(st.permutations(list(shape))))
    dtype = draw(st.sampled_from(["u1", "i2", "f4", "f8"]))
    return _blank([shape[d] for d in dims], dims, dtype, crs=None), x, y


@pytest.mark.regression("cf8a4ed")
@given(case=flat_rasters(), cps=st.none() | CPS, target=st.sampled_from([4096, TARGET]))
def test_recommended_encoding_is_always_writable(case, cps, target):
    ds, x, y = case
    enc = recommend_encoding(
        ds, x_dim=x, y_dim=y, chunks_per_shard=cps, target_chunk_bytes=target
    )
    v = enc.pop("v")
    for dim, n, chunk in zip(ds.v.dims, ds.v.shape, v["chunks"], strict=True):
        assert 1 <= chunk <= n
        assert dim in (x, y) or chunk == 1  # readers fetch one step at a time
    assert ("shards" in v) == (cps is not None)
    for n, chunk, shard in zip(ds.v.shape, v["chunks"], v.get("shards", ())):
        assert shard % chunk == 0 and shard <= n
    # coordinates are listed only when they need splitting, and never sharded
    assert set(enc) <= {x, y}
    for name, e in enc.items():
        assert set(e) == {"chunks"} and 128 <= e["chunks"][0] < ds.sizes[name]


def test_recommended_encoding_reaches_the_store():
    ds = raster(noise((300, 700)), crs=None).assign(profile=("x", noise((700,))))
    # variables to pass over come first
    ds = xr.Dataset({"label": ("t", ["a", "b"])}, {"t": [0, 1]}).merge(ds)
    enc = recommend_encoding(ds, target_chunk_bytes=4096, chunks_per_shard=2)
    assert enc["v"] == {"chunks": (128, 128), "shards": (256, 256)}
    # over one spatial dim: sized along it alone; over none: left to xarray
    assert enc["profile"] == {"chunks": (128,), "shards": (256,)}
    assert enc["x"] == {"chunks": (350,)}
    assert set(enc) == {"v", "profile", "x"}
    tall = recommend_encoding(raster(noise((700, 300))), target_chunk_bytes=4096)
    assert tall["y"] == {"chunks": (350,)} and "x" not in tall

    store = MemoryStore()
    ds.to_zarr(store, zarr_format=3, consolidated=False, encoding=enc)
    group = zarr.open_group(store, mode="r")
    for name, e in enc.items():
        assert group[name].chunks == e["chunks"]
        assert group[name].shards == e.get("shards")


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"chunks_per_shard": 3}, r"one of \[1, 2, 4, 8, 16, 32\], got 3"),
        ({"chunks_per_shard": 64}, "got 64"),
        ({"x_dim": "lon"}, "x_dim 'lon' not found"),
        ({"y_dim": "lat"}, "y_dim 'lat' not found"),
        ({"x_dim": "t"}, "nothing to encode"),
    ],
)
def test_recommend_encoding_rejects(kw, match):
    ds = raster(noise((4, 4)), crs=None).assign(series=("t", [1, 2]))
    with pytest.raises(ValueError, match=match):
        recommend_encoding(ds, **kw)


# --- sources with their own chunks ---


def _zarr_backed(shape, chunks) -> xr.Dataset:
    store = MemoryStore()
    group = zarr.open_group(store, mode="w")
    group.create_array(
        "v", shape=shape, chunks=chunks, dtype="f4", dimension_names=("y", "x")
    )
    for d, n in zip("yx", shape):
        group.create_array(d, data=np.arange(float(n)), dimension_names=(d,))
    ds = xr.open_zarr(store, consolidated=False, chunks=None)
    return ds.proj.assign_crs(spatial_ref="EPSG:4326")


@pytest.mark.regression("e6f6fb9")
@pytest.mark.parametrize("src", [256, 500, 750, 1000])
def test_dask_source_writes_without_safe_chunks_false(src):
    """Every level's shard divides its dask block, down to the level where no
    chunk of usable size can."""
    ds = _blank((2000, 2000)).chunk({"y": src, "x": src})
    pyramid = create_pyramid(ds, levels=2)
    assert pyramid.encoding["/0"] == recommend_encoding(ds)
    if src == 256:  # level 1 blocks are 128 px, below the chunk band
        pyramid = create_pyramid(ds, levels=1)
    for level in range(pyramid.levels):
        for shard in pyramid.encoding[f"/{level}"]["v"]["shards"]:
            assert (src >> level) % shard == 0
    pyramid.as_datatree().to_zarr(
        MemoryStore(), zarr_format=3, consolidated=False, encoding=pyramid.encoding
    )


def test_dask_blocks_too_small_to_align_need_align_chunks():
    ds = _blank((2000, 2000)).chunk({"y": 128, "x": 128})
    kw = {"zarr_format": 3, "consolidated": False, "encoding": recommend_encoding(ds)}
    with pytest.raises(ValueError, match="would overlap multiple Dask chunks"):
        ds.to_zarr(MemoryStore(), **kw)
    ds.to_zarr(MemoryStore(), align_chunks=True, **kw)


def test_dask_nonspatial_shards_divide_the_block():
    # air_temperature: 730 steps per block, shards would otherwise hold 128
    ds = _blank((2920, 25, 53), ("time", "y", "x")).chunk({"time": 730})
    pyramid = create_pyramid(ds, levels=2)
    shards = [pyramid.encoding[f"/{i}"]["v"]["shards"][0] for i in range(2)]
    assert shards == [73, 73]


def test_one_dask_block_along_time_keeps_the_full_shard():
    """Nothing to align to: the block spans the whole axis."""
    ds = _blank((25, 300, 300), ("time", "y", "x"))
    steps = recommend_encoding(ds)["v"]["shards"][0]
    assert 25 % steps  # no divisor of the block, and none is needed
    assert recommend_encoding(ds.chunk())["v"]["shards"][0] == steps


def test_lowered_spatial_shards_do_not_widen_time():
    """256 px blocks allow one chunk per shard, so time stays literal too."""
    ds = _blank((40, 1024, 1024), ("time", "y", "x")).chunk({"y": 256, "x": 256})
    v = recommend_encoding(ds)["v"]
    assert v == {"chunks": (1, 256, 256), "shards": (1, 256, 256)}


def test_unsharded_level_of_one_to_two_chunks_reuses_the_chunk():
    ds = _zarr_backed((1600, 1600), (1600, 1600))
    pyramid = create_pyramid(ds, factors=[1, 3], chunks_per_shard=None)
    (c0, _), (c1, _) = (pyramid.encoding[f"/{i}"]["v"]["chunks"] for i in range(2))
    assert c0 == c1 < 1600 // 3 < 2 * c0


def test_indivisible_dask_blocks_keep_nonspatial_alignment():
    """750 px blocks do not halve twice; time blocks still count."""
    ds = _blank((40, 1500, 1500), ("time", "y", "x"))
    ds = ds.chunk({"time": 10, "y": 750, "x": 750})
    v = create_pyramid(ds, factors=[1, 4]).encoding["/1"]["v"]
    assert v["shards"][0] > 1 and 10 % v["shards"][0] == 0


def test_zarr_source_snaps_level0_and_reuses_its_chunk():
    ds = _zarr_backed((2000, 2000), (1000, 1000))
    ds = ds.assign(label=("t", ["a", "b"]))[["label", "v"]]
    plain = recommend_encoding(_blank((2000, 2000)))["v"]
    pyramid = create_pyramid(ds, levels=3)
    level0, level1, level2 = (pyramid.encoding[f"/{i}"]["v"] for i in range(3))
    assert level0 == {"chunks": (250, 250), "shards": (1000, 1000)} != plain
    # the same chunk while a level still spans a level-0 shard, so shard grids
    # nest and one tile pass writes several levels
    assert level1["chunks"] == level0["chunks"]
    assert level2["chunks"] != level0["chunks"]
    assert pyramid.summary(max_workers=1)["tile_k"] >= 1

    unsharded = create_pyramid(ds, levels=2, chunks_per_shard=None).encoding
    assert unsharded["/0"]["v"] == {"chunks": (250, 250)}
    assert "shards" not in unsharded["/1"]["v"]


@pytest.mark.parametrize("dims", [("y", "x", "t"), ("x", "t", "y")])
def test_transposed_zarr_source_keeps_chunks_by_name(dims):
    """xarray transposes the data but not ``encoding["chunks"]``."""
    ds = _blank((4, 2000, 2000), ("t", "y", "x"), crs=None)
    src = MemoryStore()
    ds.to_zarr(
        src,
        zarr_format=3,
        consolidated=False,
        encoding={"v": {"chunks": (4, 500, 800)}},
    )
    ds = xr.open_zarr(src, consolidated=False, chunks=None)
    want = dict(zip(("t", "y", "x"), recommend_encoding(ds)["v"]["chunks"]))
    got = dict(zip(dims, recommend_encoding(ds.transpose(*dims))["v"]["chunks"]))
    assert got == want


def test_unchunked_source_levels_share_a_chunk():
    pyramid = create_pyramid(_blank((2300, 2300)), levels=2, chunks_per_shard=2)
    assert (
        pyramid.encoding["/1"]["v"]["chunks"] == pyramid.encoding["/0"]["v"]["chunks"]
    )


def test_variables_that_disagree_on_chunks_are_not_snapped():
    ds = _blank((2000, 2000)).chunk({"y": 1000, "x": 1000})
    ds["w"] = ds.v.chunk({"y": 500, "x": 500})
    plain = recommend_encoding(_blank((2000, 2000)))["v"]
    assert recommend_encoding(ds)["v"] == recommend_encoding(ds)["w"] == plain
    assert recommend_encoding(ds[["v"]])["v"] != plain


def test_written_layout_is_the_planned_one():
    data = noise((3, 300, 280))
    pyramid = create_pyramid(
        raster(data, ("band", "y", "x")), levels=2, target_chunk_bytes=2048
    )
    store = written(pyramid)
    for path, level in pyramid.encoding.items():
        for name, enc in level.items():
            arr = zarr.open_array(store, path=f"{path}/{name}")
            assert (arr.chunks, arr.shards) == (enc["chunks"], enc.get("shards"))
    np.testing.assert_array_equal(read(store, 0), data)

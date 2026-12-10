import pytest

from topozarr.chunking import (
    MAX_INNER_CHUNKS,
    calculate_chunk_size,
    calculate_shard_size,
    fill_nonspatial_shards,
    get_ideal_dim,
    snap_chunk_to_source,
)

MB = 512 * 1024  # default target_chunk_bytes


def _fill(shards, chunks, shape, nonspatial_idx, cps=4, itemsize=4):
    return fill_nonspatial_shards(
        shards, chunks, shape, nonspatial_idx, itemsize, MB, cps
    )


def test_chunk_and_shard_logic():
    itemsize = 4
    ideal_chunk = get_ideal_dim(itemsize, 1 * 1024 * 1024)

    dim_size = 2000

    chunk_size = calculate_chunk_size(dim_size, ideal_chunk)
    assert chunk_size == 500

    # chunks_per_shard=2 → 2 chunks per shard dim → shard=1000
    shard_size = calculate_shard_size(dim_size, chunk_size, 2)
    assert shard_size == 1000
    assert shard_size % chunk_size == 0


def test_small_dimension_handling():
    size = 100
    c = calculate_chunk_size(size, 512)
    assert c == 100
    # only 1 complete chunk fits, so shard is capped at 1 chunk regardless of chunks_per_shard
    s = calculate_shard_size(size, c, 4)
    assert s == 100


def test_chunk_size_overrides(create_dataset):
    from topozarr.coarsen import create_pyramid

    ds = create_dataset(nx=1000, ny=1000)

    pyramid_small = create_pyramid(ds, levels=1, target_chunk_bytes=1024)
    pyramid_large = create_pyramid(ds, levels=1, target_chunk_bytes=10 * 1024 * 1024)

    chunk_small = pyramid_small.encoding["/0"]["elevation"]["chunks"]
    chunk_large = pyramid_large.encoding["/0"]["elevation"]["chunks"]

    assert chunk_small[0] < chunk_large[0]


def test_shard_size_overrides(create_dataset):
    from topozarr.coarsen import create_pyramid

    ds = create_dataset(nx=1000, ny=1000)

    # chunks_per_shard=1 means shard dim == chunk dim
    pyramid = create_pyramid(ds, levels=1, chunks_per_shard=1)

    enc = pyramid.encoding["/0"]["elevation"]
    assert enc["chunks"] == enc["shards"]


def test_written_arrays_match_shard_encoding(create_dataset):
    import numpy as np
    import zarr

    from topozarr.coarsen import create_pyramid

    ds = create_dataset(nx=1000, ny=1000)
    pyramid = create_pyramid(ds, levels=2, target_chunk_bytes=1024)
    store = zarr.storage.MemoryStore()
    pyramid.write(store)

    root = zarr.open_group(store, mode="r")
    for level_path, level_encoding in pyramid.encoding.items():
        for var_name, var_enc in level_encoding.items():
            arr = root[f"{level_path.lstrip('/')}/{var_name}"]
            assert arr.chunks == var_enc["chunks"]
            # coordinate encodings carry chunks only
            assert arr.shards == var_enc.get("shards")

    # metadata alone doesn't prove the write path stored real data: check
    # level 0 (a verbatim copy) actually holds the source values, not a
    # zero-filled or corrupted array
    np.testing.assert_array_equal(root["0/elevation"][:], ds.elevation.values)


def test_disable_sharding(create_dataset):
    from topozarr.coarsen import create_pyramid

    ds = create_dataset(nx=1000, ny=1000)
    pyramid = create_pyramid(ds, levels=1, chunks_per_shard=None)
    enc = pyramid.encoding["/0"]["elevation"]

    assert "chunks" in enc
    assert "shards" not in enc


def test_snap_chunk_divides_source():
    # src chunk 3600, ideal 362, cps 4 → shard 1200 divides 3600, chunk 300
    c, cps = snap_chunk_to_source(20000, 362, 3600, 4)
    assert (c, cps) == (300, 4)
    assert 3600 % (c * cps) == 0


def test_snap_chunk_multiple_of_source():
    # src chunk 100: no divisor clears the 128 floor at any cps, so this falls
    # through to the multiple rule at the requested cps
    c, cps = snap_chunk_to_source(20000, 362, 100, 4)
    assert cps == 4
    assert (c * cps) % 100 == 0
    assert 181 <= c <= 724  # within [ideal/2, ideal*2]


def test_snap_chunk_no_candidate():
    # prime src chunk admits no nested shard within tolerance
    assert snap_chunk_to_source(20000, 362, 1009, 4) is None


def test_snap_chunk_no_sharding():
    # chunks_per_shard=None snaps the chunk itself
    c, cps = snap_chunk_to_source(20000, 362, 3600, None)
    assert (c, cps) == (360, 1)
    assert 3600 % c == 0


def test_snap_chunk_small_dim():
    # dim fits in one chunk → defer to heuristic
    assert snap_chunk_to_source(100, 362, 3600, 4) is None
    assert snap_chunk_to_source(300, 362, 3600, 4) is None


# --- chunks_per_shard flexing -------------------------------------------
#
# safe_chunks requires the write unit (the shard) to *divide* the dask block.
# At the requested cps a dividing shard usually does not exist -- the >= 128
# chunk floor rejects the small divisors -- so cps is an upper bound, flexed
# down until one does.


@pytest.mark.parametrize(
    "src_chunk,expected",
    [(500, (250, 2)), (750, (375, 2)), (256, (256, 1)), (1000, (250, 4))],
)
def test_snap_chunk_flexes_cps_down(src_chunk, expected):
    assert snap_chunk_to_source(2000, 362, src_chunk, 4) == expected
    chunk, cps = expected
    assert src_chunk % (chunk * cps) == 0  # the shard divides the dask block


def test_snap_chunk_never_flexes_up():
    # cps is an upper bound: a source that would admit a larger shard still
    # gets the requested one
    _, cps = snap_chunk_to_source(20000, 362, 3600, 2)
    assert cps == 2


def test_snap_chunk_prefers_divisor_over_multiple():
    # 500 admits a dividing shard only at cps 2; the old rule would have taken
    # a multiple at cps 4 instead, which safe_chunks rejects
    chunk, cps = snap_chunk_to_source(2000, 362, 500, 4)
    assert 500 % (chunk * cps) == 0


def test_snap_chunk_falls_back_to_multiple_when_no_divisor_fits():
    # src 128: the only divisor >= 128 is 128 itself, outside [181, 724]. The
    # multiple rule still aligns reads, at the cost of a dask-unsafe shard.
    chunk, cps = snap_chunk_to_source(2000, 362, 128, 4)
    assert cps == 4
    assert (chunk * cps) % 128 == 0
    assert 128 % (chunk * cps) != 0


@pytest.mark.parametrize("dask", [False, True])
def test_pyramid_level0_chunks_snap_to_source(create_dataset, dask):
    import xarray as xr
    import zarr

    from topozarr.coarsen import create_pyramid

    ds = create_dataset(nx=2000, ny=2000, add_crs=False)
    store = zarr.storage.MemoryStore()
    ds.to_zarr(
        store, consolidated=False, encoding={"elevation": {"chunks": (1000, 1000)}}
    )
    lazy = xr.open_dataset(
        store, engine="zarr", chunks={} if dask else None, consolidated=False
    )
    lazy = lazy.proj.assign_crs(spatial_ref="EPSG:4326")

    pyramid = create_pyramid(lazy, levels=2)
    enc0 = pyramid.encoding["/0"]["elevation"]
    # level-0 shard nests with the 1000-px source chunks
    for shard in enc0["shards"]:
        assert 1000 % shard == 0 or shard % 1000 == 0
    enc1 = pyramid.encoding["/1"]["elevation"]
    if dask:
        # level 1 has no source chunking to sniff -- its template is an
        # unchunked placeholder -- so the 1000-px blocks are carried down by the
        # cumulative factor, and its shard nests with the 500-px blocks a dask
        # write of it will see
        assert enc1["chunks"][0] != calculate_chunk_size(
            1000, get_ideal_dim(4, 512 * 1024)
        )
        for shard in enc1["shards"]:
            assert 500 % shard == 0
    else:
        # only level 0 reads the source; level 1 reuses its chunk so level-1
        # shards nest with level-0 shards and one tile pass covers both
        assert enc1["chunks"] == enc0["chunks"]
        for s0, s1 in zip(enc0["shards"], enc1["shards"]):
            assert (2 * s1) % s0 == 0


def test_non_dask_snap_keeps_chunks_per_shard():
    # 512-px source chunks (Meta CHM): flexing would give one chunk per shard;
    # without dask the shard is a multiple of the source chunk instead
    assert snap_chunk_to_source(65536, 724, 512, 4) == (512, 1)
    assert snap_chunk_to_source(65536, 724, 512, 4, flex=False) == (768, 4)
    # where a dividing shard exists at the requested chunks_per_shard, both agree
    assert snap_chunk_to_source(20000, 362, 3600, 4, flex=False) == (300, 4)
    assert snap_chunk_to_source(20000, 362, 3600, 4) == (300, 4)


def test_fill_nonspatial_spends_leftover_budget():
    # 318x708 spatial shard is 879 KB against an 8 MB budget, so the whole
    # 9-wide return_period axis fits in the remainder
    assert _fill([1, 318, 708], [1, 318, 354], (9, 318, 708), [0]) == [9, 318, 708]


def test_fill_nonspatial_capped_by_budget_not_dim_size():
    # same spatial shard, but 25 return periods exceed the leftover budget
    assert _fill([1, 318, 708], [1, 318, 354], (25, 318, 708), [0]) == [9, 318, 708]


def test_fill_nonspatial_noop_when_spatial_saturates_budget():
    # a global raster already fills the 8 MB budget spatially; time stays 1
    assert _fill([1, 1440, 1440], [1, 360, 360], (12, 18000, 36000), [0]) == [
        1,
        1440,
        1440,
    ]


def test_fill_nonspatial_noop_at_one_chunk_per_shard():
    # chunks_per_shard=1 means "one chunk per shard" and must stay literal
    assert _fill([1, 159, 354], [1, 159, 354], (9, 159, 354), [0], cps=1) == [
        1,
        159,
        354,
    ]


def test_fill_nonspatial_innermost_first():
    # budget covers 9 chunks: return_period (innermost) takes 6, time gets none
    assert _fill([1, 1, 318, 708], [1, 1, 318, 354], (100, 6, 318, 708), [0, 1]) == [
        1,
        6,
        318,
        708,
    ]


def test_fill_nonspatial_noop_without_nonspatial_dims():
    assert _fill([318, 708], [318, 354], (318, 708), []) == [318, 708]


def test_fill_nonspatial_capped_by_inner_chunk_count():
    # a 28x56 level leaves room for 1337 timesteps by bytes alone, but the
    # shard index costs 16 B per inner chunk, so the count is capped instead
    assert _fill([1, 28, 56], [1, 28, 56], (5000, 28, 56), [0]) == [
        MAX_INNER_CHUNKS,
        28,
        56,
    ]


def test_fill_nonspatial_inner_chunk_cap_accounts_for_spatial_chunks():
    # spatial already holds 16 inner chunks, so only 8 are left of the 128
    out = _fill([1, 1440, 1440], [1, 360, 360], (5000, 18000, 36000), [0], cps=16)
    assert out[0] == MAX_INNER_CHUNKS // 16


def _stacked_dataset(np, xr, nrp=8, ny=256, nx=256):
    ds = xr.Dataset(
        {
            "wind_speed": (
                ("return_period", "y", "x"),
                np.random.rand(nrp, ny, nx).astype("f4"),
            ),
            "ead": (("y", "x"), np.random.rand(ny, nx).astype("f4")),
        },
        coords={
            "x": np.linspace(0, nx - 1, nx),
            "y": np.linspace(0, ny - 1, ny),
            "return_period": np.arange(nrp),
        },
    )
    return ds.proj.assign_crs(spatial_ref="EPSG:4326")


def test_stacked_dims_shard_but_chunk_singly():
    import numpy as np
    import xarray as xr

    from topozarr.coarsen import create_pyramid

    pyramid = create_pyramid(_stacked_dataset(np, xr), levels=2)

    for level_enc in pyramid.encoding.values():
        enc = level_enc["wind_speed"]
        # chunk granularity along return_period is untouched, so readers still
        # range-GET a single return period out of the shard
        assert enc["chunks"][0] == 1
        assert enc["shards"][0] == 8
        # a purely spatial var gets the same spatial shard, with nothing to fill
        assert level_enc["ead"]["shards"] == enc["shards"][1:]


def test_stacked_dims_write_roundtrip():
    import numpy as np
    import xarray as xr
    import zarr

    from topozarr.coarsen import create_pyramid

    ds = _stacked_dataset(np, xr, nrp=6)
    pyramid = create_pyramid(ds, levels=2)
    store = zarr.storage.MemoryStore()
    pyramid.write(store)

    root = zarr.open_group(store, mode="r")
    for level_path, level_encoding in pyramid.encoding.items():
        for var_name, var_enc in level_encoding.items():
            arr = root[f"{level_path.lstrip('/')}/{var_name}"]
            assert arr.chunks == var_enc["chunks"]
            assert arr.shards == var_enc["shards"]

    np.testing.assert_array_equal(root["0/wind_speed"][:], ds.wind_speed.values)


def test_deep_pyramid_shard_index_stays_bounded():
    """A long non-spatial axis over a deep pyramid must not blow up the index.

    Spatial extent halves each level, so the byte budget alone would admit an
    ever-growing number of single-element chunks; the index cost scales with
    that count while the chunk it locates does not.
    """
    import math

    import numpy as np
    import xarray as xr

    from topozarr.coarsen import create_pyramid

    nt, ny, nx = 512, 64, 64
    ds = xr.Dataset(
        {"v": (("time", "y", "x"), np.zeros((nt, ny, nx), "f4"))},
        coords={
            "x": np.arange(nx),
            "y": np.arange(ny),
            "time": np.arange(nt),
        },
    ).proj.assign_crs(spatial_ref="EPSG:4326")

    pyramid = create_pyramid(ds, levels=3)
    for path, level_enc in pyramid.encoding.items():
        enc = level_enc["v"]
        inner = math.prod(
            s // c for s, c in zip(enc["shards"], enc["chunks"], strict=True)
        )
        # 16 B of shard index per inner chunk; the index must stay under 2 KB.
        # Deliberately a literal, not MAX_INNER_CHUNKS: raising the constant
        # should fail this, not move the goalposts with it.
        assert inner * 16 <= 2048, f"{path} shard holds {inner} chunks"
        # the cap must not smother the fill entirely
        assert enc["shards"][0] > 1


def test_calculate_shard_size():
    """calculate_shard_size must return values divisible by chunk_size and <= dim_size."""
    test_cases = [
        (815, 408, 4),  # only 1 complete chunk fits → shard=408
        (128, 64, 4),  # 2 complete chunks fit, capped at 2 → shard=128
    ]

    for dim_size, chunk_size, chunks_per_shard in test_cases:
        shard = calculate_shard_size(dim_size, chunk_size, chunks_per_shard)

        assert shard % chunk_size == 0, (
            f"shard {shard} not divisible by chunk {chunk_size}"
        )

        assert shard <= dim_size, f"shard {shard} exceeds dim {dim_size}"


def test_coord_arrays_are_chunked(create_dataset):
    import zarr

    from topozarr.coarsen import create_pyramid

    ds = create_dataset(nx=2000, ny=2000)
    pyramid = create_pyramid(ds, levels=2, target_chunk_bytes=8192)

    # f8 coords at an 8 KB target: 1024 elements per chunk, so 2000 splits in 2
    assert pyramid.encoding["/0"]["x"] == {"chunks": (1000,)}
    assert "shards" not in pyramid.encoding["/0"]["x"]

    store = zarr.storage.MemoryStore()
    pyramid.write(store)
    root = zarr.open_group(store, mode="r")
    assert root["0/x"].chunks == (1000,)
    assert root["0/y"].chunks == (1000,)
    # level 1 is half the size and fits in one chunk, so it is left alone
    assert "x" not in pyramid.encoding["/1"]


def test_small_coords_keep_xarray_default(create_dataset):
    from topozarr.coarsen import create_pyramid

    pyramid = create_pyramid(create_dataset(nx=64, ny=64), levels=2)
    assert "x" not in pyramid.encoding["/0"]
    assert "y" not in pyramid.encoding["/0"]


def test_recommend_encoding_chunks_coords(create_dataset):
    from topozarr.metadata import recommend_encoding

    enc = recommend_encoding(create_dataset(nx=2000, ny=2000), target_chunk_bytes=8192)
    assert enc["x"] == {"chunks": (1000,)}


def test_coarser_levels_reuse_level0_chunk_without_source_chunks(create_dataset):
    from topozarr.coarsen import create_pyramid

    # 2300 px is not a power of 2, so each level's own heuristic would pick a
    # different chunk (329 at level 0, 288 at level 1) and the shard grids
    # would not nest
    pyramid = create_pyramid(
        create_dataset(nx=2300, ny=2300), levels=3, chunks_per_shard=2
    )
    enc0, enc1 = (pyramid.encoding[f"/{i}"]["elevation"] for i in (0, 1))
    assert enc1["chunks"] == enc0["chunks"]
    assert pyramid.summary(max_workers=1)["tile_k"] >= 1

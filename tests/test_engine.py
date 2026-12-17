"""Region geometry, shard encoding and upload handling below ``Pyramid.write``."""

import asyncio
import importlib.util
import itertools
import math
import sys
import time
import types
from concurrent.futures import Future, ThreadPoolExecutor
from unittest import mock

import numpy as np
import pytest
import zarr
from hypothesis import given
from hypothesis import strategies as st
from reference import examples, noise, raster, read, stored_bytes, written
from zarr.codecs import (
    BytesCodec,
    Crc32cCodec,
    ShardingCodec,
    TransposeCodec,
    ZstdCodec,
)
from zarr.storage import MemoryStore

from topozarr import Pyramid, create_pyramid, engine

# --- geometry ---


@st.composite
def grids_and_boxes(draw):
    nd = draw(st.integers(1, 3))
    grid = tuple(draw(st.integers(1, 7)) for _ in range(nd))
    starts = [draw(st.integers(0, 12)) for _ in range(nd)]
    return grid, tuple(slice(a, a + draw(st.integers(1, 12))) for a in starts)


@given(case=grids_and_boxes())
def test_grid_regions_partition_the_box(case):
    """Every cell of the box once, and no region crosses a grid line (two
    regions sharing a shard would race)."""
    grid, box = case
    seen = np.zeros([b.stop for b in box], int)
    regions = list(engine.grid_regions(grid, box))
    for region in regions:
        seen[region] += 1
        for r, g in zip(region, grid):
            assert r.start < r.stop and r.start // g == (r.stop - 1) // g
    assert (seen[box] == 1).all() and seen.sum() == seen[box].size
    assert engine.count_regions(grid, box) == len(regions)


@given(
    axes=st.lists(
        st.tuples(st.integers(1, 12), st.integers(1, 12), st.integers(12, 60)),
        min_size=1,
        max_size=3,
    ),
    itemsize=st.sampled_from([1, 8]),
    budget=st.integers(1, 4000),
)
def test_copy_region_covers_whole_source_chunks_within_budget(axes, itemsize, budget):
    shard, source, shape = zip(*axes)
    got = engine.copy_region_shape(shard, shape, itemsize, source, budget)
    aligned = all(
        g == n or (g % s == 0 and g % c == 0)
        for g, s, c, n in zip(got, shard, source, shape)
    )
    smallest = [min(math.lcm(s, c), n) for s, c, n in axes]
    if math.prod(smallest) * itemsize <= budget:
        assert aligned and list(got) == smallest
    else:
        assert got == shard
    assert engine.copy_region_shape(shard, shape, itemsize, None, budget) == shard


def test_default_max_workers(monkeypatch):
    mb = 1024**2
    free = mock.Mock(available=2 * engine.REGION_MEM_FACTOR * mb * 3)
    monkeypatch.setattr(engine.psutil, "virtual_memory", lambda: free)
    monkeypatch.setattr(engine.os, "cpu_count", lambda: 4)
    assert engine.default_max_workers(mb) == 3  # half the free memory
    assert engine.default_max_workers(0) == 8  # two per CPU
    free.available = 6
    assert engine.default_max_workers(0) == 3  # an empty region counts as a byte
    free.available = 2 * engine.REGION_MEM_FACTOR * mb * 3
    assert engine.default_max_workers(2**40) == 1
    monkeypatch.setattr(engine.os, "cpu_count", lambda: None)
    assert engine.default_max_workers(0) == 8


def test_region_timer_adds_up():
    timer = engine.RegionTimer()
    timer.add(block_s=3.0, reduce_s=1.0)
    timer.add(write_s=0.5, skipped=True)
    timer.add(reduce_s=0.25)  # a partial entry, not a region
    assert timer.as_dict() == {
        "regions": 2,
        "skipped": 1,
        "read_s": 1.75,
        "reduce_s": 1.25,
        "write_s": 0.5,
    }


def test_tile_pass_times_each_phase(monkeypatch):
    clock = itertools.count()  # every reading is one second after the last
    monkeypatch.setattr(engine, "perf_counter", lambda: next(clock))
    values = noise((8, 8))
    dsts = [zarr.zeros((n, n), chunks=(n, n), dtype="f4") for n in (8, 4, 2)]
    timer = engine.RegionTimer()
    with ThreadPoolExecutor(1) as ex:
        futures = engine.write_tiles(
            values,
            dsts,
            [(), (2, 2), (2, 2)],
            tile_shape=(8, 8),
            method="mean",
            fill_value=None,
            executor=ex,
            timer=timer,
            skip_fill=True,
            ram=np.empty((1, 1), "f4"),
            ram_steps=[((2, 2), (1, 1))],
            ram_box=(slice(0, 1), slice(0, 1)),
        )
        for future in futures:
            future.result()
    got = timer.as_dict()
    # one read; two levels and the in-memory one reduced; three levels written
    assert (got["read_s"], got["reduce_s"], got["write_s"]) == (1, 3, 3)


def test_level_pass_times_reads_and_writes(monkeypatch):
    clock = itertools.count()
    monkeypatch.setattr(engine, "perf_counter", lambda: next(clock))
    src, dst = (zarr.zeros((n, n), chunks=(n, n), dtype="f4") for n in (8, 4))
    timer = engine.RegionTimer()
    with ThreadPoolExecutor(1) as ex:
        for future in engine.downsample_level(
            src, dst, stride=(2, 2), method="mean", executor=ex, timer=timer,
            skip_fill=False,
        ):  # fmt: skip
            future.result()
    got = timer.as_dict()
    # the block took three readings, one of them in the kernel
    assert (got["read_s"], got["reduce_s"], got["write_s"]) == (2, 1, 1)


def _fresh_engine(monkeypatch, **indexing):
    """``engine.py`` imported again with other names in ``zarr.core.indexing``."""
    moved = types.ModuleType("zarr.core.indexing")
    vars(moved).update(indexing)
    monkeypatch.setitem(sys.modules, "zarr.core.indexing", moved)
    spec = importlib.util.spec_from_file_location("engine_again", engine.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_import_survives_zarr_moving_its_internals(monkeypatch):
    order = engine.morton_order
    renamed = _fresh_engine(monkeypatch, morton_order_coords=order)  # zarr 3.4
    assert renamed._FAST_SHARDS and renamed.morton_order is order
    assert not _fresh_engine(monkeypatch)._FAST_SHARDS


# --- write_shard ---


@st.composite
def shard_layouts(draw):
    nd = draw(st.integers(1, 3))
    chunk = tuple(draw(st.integers(1, 4)) for _ in range(nd))
    shard = tuple(c * draw(st.integers(1, 4)) for c in chunk)
    shape = tuple(draw(st.integers(1, 2 * s)) for s in shard)
    return chunk, shard, shape


@examples(80)
@given(
    layout=shard_layouts(),
    dtype=st.sampled_from(["u1", "i2", "f4", "f8"]),
    fill=st.sampled_from([0, 3]),
    compressors=st.sampled_from(
        [(), (ZstdCodec(),), (ZstdCodec(level=5), Crc32cCodec())]
    ),
    endian=st.sampled_from(["little", "big"]),
    write_empty=st.booleans(),
    seed=st.integers(0, 99),
)
def test_write_shard_stores_the_bytes_zarr_would(
    layout, dtype, fill, compressors, endian, write_empty, seed
):
    """The fast path re-implements zarr's shard encoding; nothing may differ."""
    chunk, shard, shape = layout
    # about half the cells are fill, in runs, so some inner chunks are empty
    data = np.random.default_rng(seed).integers(0, 5, shape).astype(dtype)
    data[tuple(slice(0, max(1, n // 2)) for n in shape)] = fill

    stores = []
    for fast in (True, False):
        store = MemoryStore()
        with (
            mock.patch.object(engine, "_FAST_SHARDS", fast),
            zarr.config.set({"array.write_empty_chunks": write_empty}),
        ):
            arr = zarr.create_array(
                store,
                shape=shape,
                chunks=chunk,
                shards=shard,
                dtype=dtype,
                fill_value=fill,
                compressors=compressors,
                serializer=BytesCodec(endian=None if dtype == "u1" else endian),
            )
            arr[...] = 1  # stale data, so an all-fill shard has to be deleted
            for region in engine.shard_aligned_regions(arr):
                upload = engine.write_shard(arr, region, data[region])
                assert isinstance(upload, Future) == fast
                if upload is not None:
                    upload.result()
        stores.append(stored_bytes(store))
        np.testing.assert_array_equal(arr[...], data)
    assert stores[0] == stores[1]


def _array(**kw) -> zarr.Array:
    kw = {"shape": (8, 8), "chunks": (2, 2), "shards": (4, 4), "dtype": "f4"} | kw
    return zarr.create_array(MemoryStore(), fill_value=0, **kw)


def _sharded_by(**kw) -> zarr.Array:
    """An array whose only codec is a hand-built sharding codec."""
    codec = ShardingCodec(chunk_shape=(2, 2), **kw)
    return _array(chunks=(4, 4), shards=None, serializer=codec, compressors=())


@pytest.mark.parametrize(
    ("arr", "region"),
    [
        (_array(shards=None), (4, 4)),  # unsharded
        (_array(), (2, 4)),  # part of a shard
        (_array(zarr_format=2, shards=None), (4, 4)),
        (_array(filters=[TransposeCodec(order=(1, 0))]), (4, 4)),
        (_sharded_by(index_location="start"), (4, 4)),
    ],
    ids=["unsharded", "partial", "v2", "transposed", "index-first"],
)
def test_write_shard_leaves_other_layouts_to_zarr(arr, region):
    block = np.arange(1, math.prod(region) + 1, dtype="f4").reshape(region)
    at = tuple(slice(0, n) for n in region)
    assert engine.write_shard(arr, at, block) is None
    np.testing.assert_array_equal(arr[at], block)
    assert (arr[4:] == 0).all()


@pytest.mark.parametrize(
    ("owner", "name", "value"),
    [
        (ShardingCodec, "subchunk_write_order", "lexicographic"),  # zarr >= 3.4
        (ShardingCodec, "_get_index_chunk_spec", None),
        (BytesCodec, "_encode_sync", None),
    ],
)
def test_write_shard_checks_the_internals_it_uses(monkeypatch, owner, name, value):
    arr = _array()
    assert engine._sharding(arr) is not None
    if value is None:
        monkeypatch.delattr(owner, name)
    else:
        monkeypatch.setattr(owner, name, value, raising=False)
    # the codec object may hold a copy of its own
    vars(arr.metadata.codecs[0]).pop(name, None)
    assert engine._sharding(arr) is None


def test_write_shard_casts_other_dtypes_through_zarr():
    arr = _array()
    assert engine.write_shard(arr, np.s_[0:4, 0:4], np.ones((4, 4), "i2")) is None
    assert (arr[:4, :4] == 1).all()


# --- drivers ---


def test_drivers_default_to_the_whole_array():
    """``write_tiles`` and ``downsample_level`` called without a plan or box."""
    data = noise((10, 13))
    data[:4, :4] = np.nan
    group = zarr.open_group(MemoryStore(), mode="w")
    level0, level1, again = (
        group.create_array(n, shape=s, chunks=(2, 2), dtype="f4", fill_value=np.nan)
        for n, s in (("0", (10, 13)), ("1", (5, 6)), ("again", (5, 6)))
    )
    kw = {"method": "mean", "fill_value": None, "skip_fill": True}
    timer = engine.RegionTimer()
    with ThreadPoolExecutor(2) as ex:
        tiles = engine.write_tiles(
            data,
            [level0, level1],
            [(), (2, 2)],
            tile_shape=(4, 4),
            executor=ex,
            timer=timer,
            **kw,
        )
        for f in tiles:
            f.result()
        for f in engine.downsample_level(
            level0, again, stride=(2, 2), executor=ex, timer=timer, **kw
        ):
            f.result()
    np.testing.assert_array_equal(level0[...], data)
    want = data[:10, :12].reshape(5, 2, 6, 2).mean(axis=(1, 3), dtype="f8")
    np.testing.assert_array_equal(level1[...], want.astype("f4"))
    np.testing.assert_array_equal(again[...], level1[...])
    # 3x4 tiles, then 3x3 chunks of which the all-NaN corner is not written
    assert (timer.regions, timer.skipped) == (21, 1)


def test_downsample_level_rejects_mismatched_stride():
    arr = _array()
    with ThreadPoolExecutor(1) as ex, pytest.raises(ValueError, match="src ndim 2"):
        engine.downsample_level(
            arr, arr, stride=(2,), method="mean", executor=ex, skip_fill=True
        )


class _Recorder(MemoryStore):
    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.calls: list[tuple[str, str]] = []

    async def set(self, key, value):
        self.calls.append(("set", key))
        await super().set(key, value)

    async def delete(self, key):
        self.calls.append(("delete", key))
        await super().delete(key)


@pytest.mark.regression("e266651", "bf27b3f")
@pytest.mark.parametrize("budget", [1, 1 << 28], ids=["per-level", "one-pass"])
@pytest.mark.parametrize(("dtype", "fill"), [("f4", None), ("i2", -1)])
def test_all_fill_shards_cost_no_requests(budget, dtype, fill):
    """An ocean of NaN must not turn into one PUT or DELETE per shard."""
    data = np.full((64, 64), np.nan if fill is None else fill, dtype)
    data[:32, :32] = 1
    pyramid = create_pyramid(raster(data, fill=fill), levels=2)
    for level, n in (("/0", 32), ("/1", 16)):
        pyramid.encoding[level]["v"] = {"chunks": (n, n), "shards": (n, n)}
    store = written(pyramid, _Recorder(), max_region_bytes=budget)
    assert sorted(c for c in store.calls if "/v/c/" in c[1]) == [
        ("set", "0/v/c/0/0"),
        ("set", "1/v/c/0/0"),
    ]
    np.testing.assert_array_equal(read(store, 0), data)


# --- uploads in flight ---


def test_no_regions_is_done_at_once():
    with ThreadPoolExecutor(1) as ex:
        (done,) = engine._Uploads().submit(ex, lambda region: None, [])
        assert done.done() and done.result() is None


def _many_shards() -> Pyramid:
    """256 one-shard tiles, two levels deep."""
    pyramid = create_pyramid(raster(noise((256, 256))), levels=2)
    for level, n in (("/0", 16), ("/1", 8)):
        pyramid.encoding[level]["v"] = {"chunks": (n, n), "shards": (n, n)}
    return pyramid


@pytest.mark.regression("c13d79c")
def test_uploads_overlap_up_to_the_limit():
    class Slow(MemoryStore):
        now = peak = 0

        async def set(self, key, value):
            if "/v/c/" in key:
                Slow.now += 1
                Slow.peak = max(Slow.peak, Slow.now)
                await asyncio.sleep(0.01)
                Slow.now -= 1
            await super().set(key, value)

    written(_many_shards(), Slow(), max_workers=2)
    # per worker: sharing one queue would stop at one more than the limit
    limit = engine.MAX_UPLOADS_PER_WORKER
    assert limit + 1 < Slow.peak <= 2 * limit


@pytest.mark.regression("c13d79c")
@pytest.mark.parametrize("fail_at", [1, 40, 320], ids=["first", "middle", "last"])
def test_failed_upload_surfaces_once_nothing_is_in_flight(fail_at):
    class Flaky(MemoryStore):
        sets = 0
        returned = False
        late: list[str] = []

        async def set(self, key, value):
            if "/v/c/" in key:
                Flaky.sets += 1
                nth = Flaky.sets
                await asyncio.sleep(0.002)
                if nth == fail_at:
                    raise OSError("injected")
            if Flaky.returned:
                Flaky.late.append(key)
            await super().set(key, value)

    Flaky.late = []
    pyramid = _many_shards()
    with pytest.raises(OSError, match="injected"):
        pyramid.write(Flaky(), max_workers=2)
    Flaky.returned = True
    time.sleep(0.05)
    assert Flaky.late == []


@pytest.mark.parametrize(
    ("budget", "level"),
    [(4096, 0), (4096, 3), (1, 2)],
    ids=["tile-pass", "from-memory", "level-by-level"],
)
def test_failure_in_any_variable_surfaces(budget, level):
    """Not only in the last one: the store would silently lack data."""

    class Broken(MemoryStore):
        async def set(self, key, value):
            if key.startswith(f"{level}/v/c/"):
                raise OSError("injected")
            await super().set(key, value)

    ds = raster(noise((64, 64)))
    pyramid = create_pyramid(ds.assign(w=ds.v), levels=4)
    for enc in pyramid.encoding.values():
        enc["v"] = enc["w"] = {"chunks": (4, 4), "shards": (8, 8)}
    plan = pyramid.summary(max_workers=1, max_region_bytes=budget)
    assert plan["ram_level"] == (3 if budget > 1 else None)
    with pytest.raises(OSError, match="injected"):
        pyramid.write(Broken(), max_workers=1, max_region_bytes=budget)


@pytest.mark.regression("bf27b3f")
def test_failed_tile_cancels_the_queue(monkeypatch):
    calls = itertools.count()

    def boom(*args, **kwargs):
        if next(calls) == 0:
            raise RuntimeError("boom")
        time.sleep(0.001)
        return np.zeros((8, 8), "f4")

    monkeypatch.setattr(engine, "block_reduce", boom)
    pyramid = _many_shards()
    assert pyramid.summary(max_workers=2)["levels"]["1"]["regions"] == 256
    with pytest.raises(RuntimeError, match="boom"):
        pyramid.write(MemoryStore(), max_workers=2)
    assert next(calls) < 128

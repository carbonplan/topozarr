"""``Pyramid.write``: modes, level subsets, options, codecs and the dry run.

Which values it stores is covered by ``test_properties.py``.
"""

import importlib.util
import json
import math
import sys
from pathlib import Path
from time import perf_counter
from unittest import mock

import numpy as np
import pytest
import xarray as xr
import zarr
from reference import levels_ref, noise, raster, read, stored_bytes, written
from topozarr_core import DTYPES
from zarr.codecs import BytesCodec, TransposeCodec, ZstdCodec
from zarr.core.codec_pipeline import BatchedCodecPipeline
from zarr.registry import register_pipeline
from zarr.storage import MemoryStore

from topozarr import Pyramid, create_pyramid
from topozarr.engine import DEFAULT_PIPELINE, REGION_MEM_FACTOR
from topozarr.pyramid import ZARRS_PIPELINE, _codec_pipeline


def _pyramid(levels: int = 3, n: int = 32, **kw) -> Pyramid:
    return create_pyramid(raster(noise((n, n))), levels=levels, **kw)


def _small_shards(pyramid: Pyramid, chunk: int = 4, shard: int = 8) -> Pyramid:
    for level in pyramid.encoding.values():
        level["v"] = {"chunks": (chunk, chunk), "shards": (shard, shard)}
    return pyramid


# --- modes and level subsets ---


def test_subset_reads_the_level_below_from_the_store():
    store = written(_pyramid(), levels=[0])
    assert set(zarr.open_group(store)) == {"0"}
    written(_pyramid(), store, mode="a", levels=[2, 1, 1])  # any order, repeats
    written(_pyramid(), store, mode="a", levels=[0, 1])  # over existing levels
    written(_pyramid(), store, mode="a", levels=[0, 2])  # 2 from the stored 1
    assert stored_bytes(store) == stored_bytes(written(_pyramid()))


def test_mode_w_replaces_a_store_and_w_minus_refuses():
    store = written(_pyramid(levels=4))
    written(_pyramid(levels=2), store)
    assert stored_bytes(store) == stored_bytes(written(_pyramid(levels=2)))
    with pytest.raises(FileExistsError):
        _pyramid().write(store, mode="w-")


def test_pyramid_can_be_extended_with_a_coarser_level():
    store = written(_pyramid(levels=2))
    written(_pyramid(levels=3), store, mode="a", levels=[2])
    assert stored_bytes(store) == stored_bytes(written(_pyramid(levels=3)))


@pytest.mark.regression("334ceeb", "a8adb50")
@pytest.mark.parametrize(
    ("plan", "kw", "match"),
    [
        ({}, {"levels": [1, 3, 5], "mode": "a"}, r"levels \[3, 5\]; .*levels 0-2"),
        ({}, {"levels": [-1], "mode": "a"}, r"invalid levels \[-1\]"),
        ({}, {"levels": [], "mode": "a"}, "no levels to write"),
        # mode="w" empties the store, so a subset would lose the other levels
        ({}, {"levels": [1]}, r"levels=\[1\] with mode='w'.*pass mode='a'"),
        ({"levels": 2}, {"levels": [1], "mode": "a"}, "3 levels, pyramid has 2"),
        ({"method": "max"}, {"levels": [1], "mode": "a"}, "does not match this"),
        ({"n": 16}, {"levels": [1], "mode": "a"}, "does not match this pyramid"),
        ({}, {"max_workers": 0}, "max_workers must be >= 1, got 0"),
    ],
)
def test_write_rejects_without_touching_the_store(plan, kw, match):
    store = written(_pyramid())
    before = stored_bytes(store)
    with pytest.raises(ValueError, match=match):
        _pyramid(**plan).write(store, **kw)
    assert stored_bytes(store) == before


def test_subset_never_empties_a_store_of_another_zarr_format():
    store = MemoryStore()
    zarr.open_group(store, mode="w", zarr_format=2).create_array("old", data=np.ones(1))
    before = stored_bytes(store)
    with pytest.raises(ValueError, match="would truncate the store"):
        _pyramid().write(store, levels=[0])
    assert stored_bytes(store) == before


def test_store_is_zarr_v3_whatever_the_default():
    want = stored_bytes(written(_pyramid()))
    with zarr.config.set({"default_zarr_format": 2}):
        assert stored_bytes(written(_pyramid())) == want


def test_store_with_another_level_order_is_rejected():
    store = written(_pyramid())
    root = zarr.open_group(store)
    attrs = root.attrs.asdict()
    attrs["multiscales"]["layout"][2]["derived_from"] = "0"
    root.attrs.put(attrs)
    with pytest.raises(ValueError, match="store level 2 does not match"):
        written(_pyramid(), store, mode="a", levels=[1])


def test_attrs_of_any_type_reach_the_store():
    """Flag tables and ranges, as netCDF and GDAL readers hand them over."""
    ds = raster(noise((8, 8))).assign_coords(band=1, epoch=2)
    ds.v.attrs = {
        "flag_values": np.array([1, 2], "i1"),
        "valid_range": [np.float32(0), np.float32(100)],
        "STATISTICS": {"mean": np.float64(50), "bands": (1, np.int64(2))},
        "long_name": "elevation",
    }
    store = written(create_pyramid(ds, levels=2))
    for level in "01":
        attrs = zarr.open_array(store, path=f"{level}/v").attrs.asdict()
        assert set(attrs.pop("coordinates").split()) == {"band", "epoch", "spatial_ref"}
        assert attrs == {
            "flag_values": [1, 2],
            "valid_range": [0, 100],
            "STATISTICS": {"mean": 50, "bands": [1, 2]},
            "long_name": "elevation",
        }


@pytest.mark.parametrize("fill_value", [None, np.nan])
@pytest.mark.parametrize("missing", [np.nan, -np.inf, float(np.finfo("f8").min)])
def test_missing_value_json_cannot_hold(missing, fill_value):
    """Browsers refuse a whole store over one bare NaN or Infinity."""
    values = noise((8, 8))
    with np.errstate(over="ignore"):
        values[:2, :2] = np.float32(missing)
    ds = raster(values, fill=fill_value)
    ds.v.attrs["missing_value"] = missing
    store = written(create_pyramid(ds, levels=2))

    def refuse(token: str):
        raise ValueError(token)

    for key, value in stored_bytes(store).items():
        if key.endswith("zarr.json"):
            json.loads(value, parse_constant=refuse)
    # still no data to a reader
    for level, holes in ((0, 4), (1, 1)):
        got = xr.open_zarr(store, group=str(level), consolidated=False).v
        assert (
            np.isnan(got).sum() == holes and np.isfinite(got).sum() == got.size - holes
        )


@pytest.mark.parametrize("dtype", ["i2", "f4"])
@pytest.mark.parametrize("missing", [np.nan, np.array([np.nan]), "n/a"])
def test_missing_value_that_marks_no_pixel(dtype, missing):
    ds = raster(noise((8, 8), dtype))
    ds.v.attrs["missing_value"] = missing
    store = written(create_pyramid(ds, levels=2))
    want = levels_ref(ds.v.values, ds.v.dims, [1, 2], "mean")
    for level in range(2):
        attrs = zarr.open_array(store, path=f"{level}/v").attrs
        assert attrs.get("missing_value") == (
            "n/a" if isinstance(missing, str) else None
        )
        assert dtype == "f4" or "_FillValue" not in attrs
        np.testing.assert_array_equal(read(store, level), want[level], strict=True)


def test_level_without_its_predecessor():
    store = written(_pyramid(), levels=[0])
    with pytest.raises(ValueError, match=r"level 2 is coarsened .*arrays: \['v'\]"):
        _pyramid().write(store, mode="a", levels=[0, 2])


def test_kept_level_gets_the_georeference():
    """A level 0 written by another tool, e.g. as virtual references."""
    ds, store = raster(noise((32, 32))), MemoryStore()
    stale = {"multiscales": {"layout": []}, "spatial:bbox": [0], "proj:projjson": {}}
    ds.drop_vars("spatial_ref").assign_attrs(title="keep", **stale).to_zarr(
        store, group="0", zarr_format=3, consolidated=False
    )
    pyramid = create_pyramid(ds, levels=2)
    written(pyramid, store, mode="a", levels=[1])
    attrs = zarr.open_group(store, path="0").attrs.asdict()
    entry = pyramid.attrs["multiscales"]["layout"][0]
    assert attrs["title"] == "keep" and attrs["proj:code"] == "EPSG:4326"
    assert attrs["spatial:transform"] == entry["spatial:transform"]
    assert not stale.keys() & attrs.keys()


# --- options ---


def test_stats_and_progress_cover_every_region(monkeypatch):
    tqdm_auto = pytest.importorskip("tqdm.auto")
    bars = []

    class Bar(tqdm_auto.tqdm):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            bars.append(self)

    monkeypatch.setattr(tqdm_auto, "tqdm", Bar)
    # every level its own pass; one tile pass; a level held in memory
    cases = [(1, 3, ["0", "1", "2"]), (1 << 28, 3, ["2"]), (4096, 4, ["2", "3"])]
    for budget, levels, passes in cases:
        pyramid = _small_shards(_pyramid(levels, n=64))
        kw = {"max_workers": 1, "max_region_bytes": budget}
        plan = pyramid.summary(**kw)["levels"]
        start = perf_counter()
        stats = pyramid.write(MemoryStore(), stats=True, progress=True, **kw)
        elapsed = perf_counter() - start
        assert list(stats) == passes
        bar = bars.pop()
        assert bar.disable and bar.unit == "region"  # closed
        assert bar.n == bar.total == sum(plan[k]["regions"] for k in passes)
        for level, entry in stats.items():
            assert entry["regions"] == plan[level]["regions"]
            assert entry["skipped"] == 0
            times = [entry[k] for k in ("read_s", "reduce_s", "write_s")]
            # one worker: its time is part of the wall time (both rounded)
            assert min(times) >= 0 and sum(times) <= entry["wall_s"] + 0.01
            assert entry["wall_s"] <= elapsed + 0.01
            assert all(t == round(t, 3) for t in [*times, entry["wall_s"]])
        assert sum(e["read_s"] + e["write_s"] for e in stats.values()) > 0
    assert pyramid.summary(**kw)["ram_level"] == 3
    assert pyramid.write(MemoryStore()) is None and not bars  # both are opt-in


def test_progress_needs_tqdm(monkeypatch):
    monkeypatch.setitem(sys.modules, "tqdm.auto", None)
    with pytest.raises(ImportError, match="pip install tqdm"):
        _pyramid().write(MemoryStore(), progress=True)


def test_summary_numbers():
    """64x64 f4, shards of 8, one worker: every field worked out by hand."""
    pyramid = _small_shards(_pyramid(n=64))
    plan = pyramid.summary(max_workers=1, max_region_bytes=8 * 8 * 4)
    assert (plan["tile_k"], plan["ram_level"]) == (0, None)
    level0, level1, level2 = plan["levels"].values()
    assert level0["arrays"]["v"] == {
        "shape": (64, 64),
        "chunks": (4, 4),
        "shards": (8, 8),
        "objects": 64,
        "nbytes": 64 * 64 * 4,
    }
    assert [e["regions"] for e in (level0, level1, level2)] == [64, 16, 4]
    assert level0["region_shapes"] == {"v": (8, 8)}
    assert level0["est_peak_bytes"] == REGION_MEM_FACTOR * 8 * 8 * 4
    # a coarser level reads a block four times the shard it writes
    assert level1["est_peak_bytes"] == REGION_MEM_FACTOR * 16 * 16 * 4

    # with room for 32x32 tiles all levels fit one pass
    plan = pyramid.summary(max_workers=1, max_region_bytes=32 * 32 * 4)
    assert plan["tile_k"] == 2 and "workers" not in plan["levels"]["0"]
    assert plan["levels"]["2"]["region_shapes"] == {"v": (32, 32)}
    # five workers need five tiles: one level fewer in the pass. The next
    # level (16x16) is then held in memory, once
    plan = pyramid.summary(max_workers=5, max_region_bytes=32 * 32 * 4)
    assert (plan["tile_k"], plan["ram_level"]) == (1, 2)
    peak = plan["levels"]["1"]["est_peak_bytes"]
    assert peak == 5 * REGION_MEM_FACTOR * 16 * 16 * 4 + 16 * 16 * 4


def test_tiles_cover_whole_shards_of_every_level():
    """A level 1 shard spans 2 steps and 8 pixels: 16 pixels of level 0."""
    ds = raster(noise((8, 64, 64)), ("time", "y", "x"))
    pyramid = create_pyramid(ds, levels=2)
    for level in pyramid.encoding.values():
        level["v"] = {"chunks": (1, 8, 8), "shards": (2, 8, 8)}
    plan = pyramid.summary(max_workers=1, max_region_bytes=2 * 16 * 16 * 4)
    assert plan["tile_k"] == 1
    assert plan["levels"]["1"]["region_shapes"] == {"v": (2, 16, 16)}


def test_summary_of_a_partly_spatial_variable():
    """A per-column profile reads two inputs per output, not four."""
    ds = raster(noise((64, 64))).assign(row=("x", noise((64,))))
    pyramid = _small_shards(create_pyramid(ds, levels=2))
    for level in pyramid.encoding.values():
        level["row"] = {"chunks": (8,)}
    got = pyramid.summary(max_workers=1, levels=[1])["levels"]["1"]
    assert got["region_shapes"] == {"v": (8, 8), "row": (8,)}
    assert got["arrays"]["row"]["shards"] is None
    assert got["arrays"]["row"]["objects"] == math.ceil(32 / 8)
    assert pyramid._region_bytes(1, "row") == 8 * 4 * 2
    assert pyramid._region_bytes(1, "v") == 8 * 8 * 4 * 4
    sparse = _small_shards(create_pyramid(ds[["v"]], factors=[1, 4]))
    assert sparse._region_bytes(1, "v") == 8 * 8 * 4 * 16


@pytest.mark.regression("c13d79c")
def test_ram_level_is_only_used_when_safe():
    """Held in memory only if it fits the budget and all coarser levels are
    written in the same call."""
    pyramid = _small_shards(_pyramid(levels=4, n=64))
    kw = {"max_workers": 5, "max_region_bytes": 32 * 32 * 4}
    assert pyramid.summary(**kw)["ram_level"] == 2
    assert pyramid.summary(levels=[0, 1, 2], **kw)["ram_level"] is None
    assert pyramid.summary(levels=[0, 1, 3], **kw)["ram_level"] is None
    assert pyramid.summary(levels=[1, 2, 3], **kw)["tile_k"] == -1
    # level 0 alone in the tile pass
    plan = pyramid.summary(max_workers=17, max_region_bytes=2048)
    assert (plan["tile_k"], plan["ram_level"]) == (0, 1)
    # a 32x32 level fits twice a 2048 byte budget, and not twice one below it
    assert pyramid.summary(max_workers=17, max_region_bytes=2047)["ram_level"] == 2
    kw["max_region_bytes"] = 1
    assert pyramid.summary(**kw)["ram_level"] is None


def test_ram_level_of_an_odd_sized_raster():
    """The last tile ends with the raster, not on a window: nothing crosses."""
    pyramid = _small_shards(_pyramid(levels=3, n=63), shard=64, chunk=64)
    plan = pyramid.summary(max_workers=2, max_region_bytes=63 * 63 * 4)
    assert (plan["tile_k"], plan["ram_level"]) == (0, 1)


def test_levels_above_the_ram_level_are_not_read_back():
    class Reads(MemoryStore):
        chunks = 0

        async def get(self, key, *args, **kwargs):
            Reads.chunks += "/v/c/" in key
            return await super().get(key, *args, **kwargs)

    pyramid = _small_shards(_pyramid(levels=4, n=64))
    kw = {"max_workers": 5, "max_region_bytes": 32 * 32 * 4}
    assert pyramid.summary(**kw)["ram_level"] == 2
    written(pyramid, Reads(), **kw)
    assert Reads.chunks == 0


def test_last_tile_smaller_than_a_window():
    """9 pixels in tiles of 8: the ninth has no place on any coarser level."""
    data = noise((9, 16))
    pyramid = create_pyramid(raster(data), levels=3)
    for level, n in zip(pyramid.encoding.values(), (8, 4, 2)):
        level["v"] = {"chunks": (n, n)}
    assert pyramid.summary(max_workers=1)["tile_k"] == 2
    store = written(pyramid, max_workers=1)
    for level, want in enumerate(levels_ref(data, ("y", "x"), [1, 2, 4], "mean")):
        np.testing.assert_array_equal(read(store, level), want)


def test_region_shape_widens_to_source_chunks():
    ds = raster(noise((64, 64)), crs=None)
    src = MemoryStore()
    ds.to_zarr(
        src, zarr_format=3, consolidated=False, encoding={"v": {"chunks": (16, 64)}}
    )
    ds = xr.open_zarr(src, consolidated=False, chunks=None)
    ds = ds.proj.assign_crs(spatial_ref="EPSG:4326")
    pyramid = _small_shards(create_pyramid(ds, levels=1))
    shape = pyramid.summary(max_workers=1)["levels"]["0"]["region_shapes"]["v"]
    assert shape == (16, 64)  # each source chunk is read once


# --- codecs, pipelines, stores ---


def test_codecs_on_the_encoding_are_used():
    ds = raster(noise((16, 16))).assign(w=(("y", "x"), noise((16, 16), seed=1)))
    pyramid = create_pyramid(ds, levels=2, chunks_per_shard=None)
    codecs = {
        "compressors": (ZstdCodec(level=5),),
        "filters": (TransposeCodec(order=(1, 0)),),
        "serializer": BytesCodec(endian="big"),
    }
    for level in pyramid.encoding.values():
        level["v"] |= codecs
    group = zarr.open_group(written(pyramid), mode="r")
    for level in "01":
        for name, differs in (("v", False), ("w", True)):
            arr = group[f"{level}/{name}"]
            assert (arr.compressors != codecs["compressors"]) == differs
            assert (arr.filters != codecs["filters"]) == differs
            assert (arr.serializer != codecs["serializer"]) == differs
    np.testing.assert_array_equal(group["0/v"][...], ds.v)


@pytest.mark.parametrize(
    ("store", "pipeline"),
    [
        ("local.zarr", ZARRS_PIPELINE),
        (Path("local.zarr"), ZARRS_PIPELINE),
        (zarr.storage.LocalStore("local.zarr"), ZARRS_PIPELINE),
        ("s3://bucket/p.zarr", DEFAULT_PIPELINE),  # zarrs does not pool there
        (MemoryStore(), DEFAULT_PIPELINE),
    ],
    ids=["str", "path", "LocalStore", "url", "memory"],
)
def test_zarrs_is_used_for_local_stores(store, pipeline):
    pytest.importorskip("zarrs")
    with _codec_pipeline(store):
        assert zarr.config.get("codec_pipeline.path") == pipeline
    assert zarr.config.get("codec_pipeline.path") == DEFAULT_PIPELINE


def test_local_stores_work_without_zarrs(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with _codec_pipeline("local.zarr"):
        assert zarr.config.get("codec_pipeline.path") == DEFAULT_PIPELINE


def test_zarrs_and_zarr_python_store_the_same_values(tmp_path):
    data = noise((3, 70, 50))
    data[:, :40, :20] = np.nan
    pyramid = create_pyramid(raster(data, ("band", "y", "x")), levels=3)
    for level in pyramid.encoding.values():
        level["v"] = {"chunks": (1, 8, 8), "shards": (2, 16, 16)}
    store = written(pyramid)
    path = tmp_path / "p.zarr"
    with mock.patch("topozarr.pyramid._codec_pipeline", wraps=_codec_pipeline) as pick:
        pyramid.write(path)
    pick.assert_called_once_with(path)  # or the write would miss zarrs
    for level in range(3):
        np.testing.assert_array_equal(
            read(path, level), read(store, level), strict=True
        )


def test_a_configured_pipeline_is_kept(tmp_path):
    class Custom(BatchedCodecPipeline):
        writes = 0

        async def write(self, batch_info, value, *args, **kwargs):
            Custom.writes += value.shape == (16, 16)
            return await super().write(batch_info, value, *args, **kwargs)

    register_pipeline(Custom)
    path = f"{Custom.__module__}.{Custom.__qualname__}"
    for store in (MemoryStore(), tmp_path / "p.zarr"):
        Custom.writes = 0
        with zarr.config.set({"codec_pipeline.path": path}):
            _pyramid(levels=1, n=16).write(store)
        assert Custom.writes > 0


@pytest.mark.parametrize("dtype", DTYPES)
def test_every_kernel_dtype_can_be_written(dtype):
    data = noise((8, 8), dtype)
    store = written(create_pyramid(raster(data), levels=2, method="max"))
    want = data.reshape(4, 2, 4, 2).max(axis=(1, 3))
    np.testing.assert_array_equal(read(store, 1), want, strict=True)


def test_big_endian_source_is_rejected_before_writing():
    store = MemoryStore()
    with pytest.raises(TypeError, match="'v' has dtype >f4.*native byte order"):
        create_pyramid(raster(noise((8, 8), ">f4")), levels=2).write(store)
    assert not store._store_dict

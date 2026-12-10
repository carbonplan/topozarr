"""In-region pyramid bench against the network and CPU floor. Run on a Coiled VM in us-west-2.

python bench/real_data.py --case chm --size 65536 --out s3://carbonplan-scratch/topozarr-bench
python bench/real_data.py --case synthetic --size 32768 --store icechunk --engine zarr
python bench/real_data.py --case terrain --size 32768

Per case: wall, Mpx/s, peak RSS, CPU %, wire bytes (psutil), and floors:
  net    = max(rx_bytes / GET_GBps, tx_bytes / PUT_GBps), rates measured with
           parallel 8 MB obstore requests to the output bucket on this VM
  cpu    = reduce + zstd encode at this box's all-core rates
  reader = read L0 once through the same source, same tiles, nothing else
% floor = max(net, cpu) / wall. reader >> net means the source reader is the
bottleneck, not topozarr. Output is deleted after each case.
"""

import argparse
import json
import os
import resource
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import Any

import numpy as np
import obstore as obs
import psutil
import xarray as xr
import xproj  # noqa: F401
from obstore.store import S3Store

REGION = "us-west-2"
CLIENT = {"connect_timeout": "30s", "timeout": "300s"}
CHM = ("us-west-2.opendata.source.coop", "tge-labs/meta-chm-v2/zarr/chm.zarr.icechunk")
# Amazon, 512-aligned so tiles line up with the source chunk grid
CHM_ROW, CHM_COL = 17_150_464, 10_998_784
WORLD = 20037508.342789244


CORES = os.cpu_count() or 1


def _upsample(c: np.ndarray, s: int, size: int) -> np.ndarray:
    """Bilinear upsample of a (size // s + 2)² grid to size², separable."""
    f = np.arange(size, dtype=np.float32) / s
    i = f.astype(np.intp)
    f -= i
    t = c[i] * (1 - f)[:, None] + c[i + 1] * f[:, None]
    return t[:, i] * (1 - f) + t[:, i + 1] * f


def terrain(size: int, rng: np.random.Generator) -> np.ndarray:
    """1/f-ish elevation in metres at 0.1 m precision, with ~30% nodata in blobs."""
    a = np.zeros((size, size), np.float32)
    for s in (8192, 2048, 512, 128, 32, 8):
        c = rng.standard_normal((size // s + 2,) * 2, dtype=np.float32)
        a += _upsample(c, s, size) * (s / 8192) ** 0.8 * 400
    a += rng.standard_normal((size, size), dtype=np.float32) * 0.3
    np.round(a + 500, 1, out=a)
    m = sum(
        _upsample(rng.standard_normal((size // s + 2,) * 2, dtype=np.float32), s, size)
        for s in (4096, 1024)
    )
    a[m < np.quantile(m[::64, ::64], 0.3)] = np.nan
    return a


def source(size: int, data: str, dtype: str) -> np.ndarray:
    rng = np.random.default_rng(0)
    if data == "terrain":
        return terrain(size, rng).astype(dtype, copy=False)
    if data == "smooth":
        y = np.sin(np.arange(size) / 300.0)[:, None]
        x = np.cos(np.arange(size) / 500.0)[None, :]
        a = np.round((y + x) * 50, 1).astype(dtype)
    else:
        a = rng.random((size, size), dtype=np.float64).astype(dtype)
    # half the 512² blocks empty: exercises skip-fill and write_empty_chunks
    b = 512
    nb = size // b
    empty = rng.random((nb, nb)) < 0.5
    for i, j in zip(*np.nonzero(empty)):
        a[i * b : (i + 1) * b, j * b : (j + 1) * b] = np.nan
    return a


def peak_rss_gb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**30 if sys.platform == "darwin" else r / 2**20


def kernel_gbps(a: np.ndarray) -> float:
    from topozarr_core import block_reduce

    block_reduce(a[:1024, :1024], [2, 2], "mean")
    t = perf_counter()
    block_reduce(a, [2, 2], "mean")
    return a.nbytes / (perf_counter() - t) / 1e9


def zstd_gbps(a: np.ndarray, chunk_bytes: int = 500_000) -> float:
    """zarr's default codec (zstd level 0) over all cores, on chunk-sized pieces."""
    from numcodecs import Zstd

    codec = Zstd(level=0)
    flat = a.reshape(-1)
    step = chunk_bytes // a.itemsize
    pieces = [flat[i : i + step] for i in range(0, min(flat.size, 400 * step), step)]
    with ThreadPoolExecutor(CORES) as ex:
        list(ex.map(codec.encode, pieces[:CORES]))
        t = perf_counter()
        list(ex.map(codec.encode, pieces))
    return sum(p.nbytes for p in pieces) / (perf_counter() - t) / 1e9


def best(f: Any, *args: Any, n: int = 3) -> float:
    return max(f(*args) for _ in range(n))


def open_chm(size: int) -> xr.Dataset:
    import icechunk

    storage = icechunk.s3_storage(
        bucket=CHM[0], prefix=CHM[1], region=REGION, anonymous=True
    )
    repo = icechunk.Repository.open(
        storage, authorize_virtual_chunk_access={f"s3://{CHM[0]}/": None}
    )
    ds = xr.open_zarr(
        repo.readonly_session("main").store, group="1x", chunks=None, consolidated=False
    )
    res = 2 * WORLD / ds.sizes["x"]
    ds = ds.isel(y=slice(CHM_ROW, CHM_ROW + size), x=slice(CHM_COL, CHM_COL + size))
    return ds.assign_coords(
        x=-WORLD + (CHM_COL + np.arange(size) + 0.5) * res,
        y=WORLD - (CHM_ROW + np.arange(size) + 0.5) * res,
    ).proj.assign_crs(spatial_ref="EPSG:3857")


def open_source(case: str, size: int) -> xr.Dataset:
    if case == "chm":
        return open_chm(size)
    a = source(
        size, *(("terrain", "float32") if case == "terrain" else ("random", "float64"))
    )
    return xr.Dataset(
        {"v": (("y", "x"), a)},
        coords={"x": np.arange(size) * 10.0, "y": np.arange(size)[::-1] * 10.0},
    ).proj.assign_crs(spatial_ref="EPSG:32610")


def target(out: str, kind: str, run_id: str) -> tuple[Any, S3Store, Any]:
    """(zarr store, raw obstore for listing/cleanup, commit callback or None)."""
    from zarr.storage import ObjectStore

    bucket, _, prefix = out.removeprefix("s3://").partition("/")
    prefix = f"{prefix.strip('/')}/{run_id}"
    raw = S3Store(bucket, prefix=prefix, region=REGION, client_options=CLIENT)
    if kind == "zarr":
        return ObjectStore(raw), raw, None
    import icechunk

    repo = icechunk.Repository.create(
        icechunk.s3_storage(bucket=bucket, prefix=prefix, region=REGION)
    )
    session = repo.writable_session("main")
    return session.store, raw, lambda: session.commit("bench")


def stored_and_clean(raw: S3Store) -> int:
    metas = [m for batch in obs.list(raw) for m in batch]
    paths = [m["path"] for m in metas]
    for i in range(0, len(paths), 1000):
        obs.delete(raw, paths[i : i + 1000])
    return sum(m["size"] for m in metas)


def net_rates(raw: S3Store, total: int = 4 * 2**30) -> dict[str, float]:
    blob = np.random.default_rng(1).bytes(8 * 2**20)
    keys = [f"netbench/{i}" for i in range(total // len(blob))]
    with ThreadPoolExecutor(64) as ex:
        t = perf_counter()
        list(ex.map(lambda k: obs.put(raw, k, blob), keys))
        put = total / (perf_counter() - t) / 1e9
        t = perf_counter()
        list(ex.map(lambda k: obs.get(raw, k).bytes(), keys))
        get = total / (perf_counter() - t) / 1e9
    obs.delete(raw, keys)
    return {"PUT_GBps": put, "GET_GBps": get}


def reader_only(ds: xr.Dataset, pyramid: Any) -> float:
    """Wall to read L0 once in the pyramid's own tiles, on the same worker count."""
    from topozarr.engine import grid_regions

    name = next(iter(pyramid._coarsened_vars()))
    da = ds[name]
    tiles = pyramid._tile_plan(list(range(pyramid.levels)), [name], 256 * 2**20, CORES)[
        1
    ][name]
    regions = list(grid_regions(tiles, tuple(slice(0, n) for n in da.shape)))
    t = perf_counter()
    with ThreadPoolExecutor(CORES) as ex:
        list(ex.map(lambda r: np.asarray(da.variable[r]).sum(), regions))
    return perf_counter() - t


def run(args: argparse.Namespace) -> dict[str, Any]:
    from topozarr import create_pyramid

    if args.engine == "zarr":
        import topozarr.engine

        topozarr.engine._sharding = lambda dst: (
            None
        )  # A/B: every write through zarr-python
    if args.legacy_chunks:  # A/B: 0.4.2 snapping, which treats every source as dask
        import topozarr.coarsen
        import topozarr.metadata

        topozarr.coarsen.is_dask = topozarr.metadata.is_dask = lambda ds: True
    ds = open_source(args.case, args.size)
    pyramid = create_pyramid(ds, levels="auto", method="mean")
    da = ds[next(iter(pyramid._coarsened_vars()))]
    if args.l0_shard:  # experiment only: override level-0 spatial shards
        enc0 = pyramid.encoding["/0"][da.name]
        enc0["shards"] = (*enc0["shards"][:-2], args.l0_shard, args.l0_shard)
    store, raw, commit = target(args.out, args.store, uuid.uuid4().hex[:8])

    proc = psutil.Process()
    net0, cpu0 = psutil.net_io_counters(), proc.cpu_times()
    t = perf_counter()
    stats = pyramid.write(
        store, stats=True, max_region_bytes=args.max_region_mb * 2**20
    )
    if commit:
        commit()
    wall = perf_counter() - t
    net1, cpu1 = psutil.net_io_counters(), proc.cpu_times()
    cpu_pct = 100 * (cpu1.user + cpu1.system - cpu0.user - cpu0.system) / wall
    rx, tx = net1.bytes_recv - net0.bytes_recv, net1.bytes_sent - net0.bytes_sent
    stored = stored_and_clean(raw)

    rates = net_rates(raw)
    sample = np.asarray(
        da.variable[tuple(slice(0, min(n, 4096)) for n in da.shape)], dtype=da.dtype
    )
    if sample.ndim > 2:
        sample = sample.reshape(-1, sample.shape[-1])
    k, z = best(kernel_gbps, sample), best(zstd_gbps, sample)
    raw_all = da.nbytes * 4 / 3
    floors = {
        "net_s": max(rx / rates["GET_GBps"], tx / rates["PUT_GBps"]) / 1e9,
        "cpu_s": (raw_all - da.nbytes) / k / 1e9 + raw_all / z / 1e9,
    }
    reader = reader_only(ds, pyramid) if args.reader_floor else None
    l0 = stats[min(stats, key=int)]  # the tile pass reports under tile_k
    return {
        "case": f"{args.case} {args.size} {args.store} engine={args.engine} l0_shard={args.l0_shard} legacy_chunks={args.legacy_chunks} max_region_mb={args.max_region_mb}",
        "l0_encoding": pyramid.encoding["/0"][da.name],
        "wall_s": round(wall, 1),
        "Mpx_s": round(da.size / wall / 1e6, 1),
        "raw_GBps": round(da.nbytes / wall / 1e9, 3),
        "peak_rss_gb": round(peak_rss_gb(), 2),
        "cpu_pct": round(cpu_pct),
        "rx_gb": round(rx / 1e9, 2),
        "tx_gb": round(tx / 1e9, 2),
        "stored_gb": round(stored / 1e9, 2),
        **{k: round(v, 2) for k, v in rates.items()},
        **{k: round(v, 1) for k, v in floors.items()},
        "reader_only_s": None if reader is None else round(reader, 1),
        "pct_floor": round(100 * max(floors.values()) / wall, 1),
        "tile_pass": {
            k: l0[k] for k in ("workers", "wall_s", "read_s", "reduce_s", "write_s")
        },
        "level_wall_s": {k: v["wall_s"] for k, v in stats.items()},
        "outside_levels_s": round(wall - sum(v["wall_s"] for v in stats.values()), 1),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--case", choices=("synthetic", "terrain", "chm"), default="synthetic"
    )
    p.add_argument("--size", type=int, default=32768)
    p.add_argument("--store", choices=("zarr", "icechunk"), default="zarr")
    p.add_argument("--engine", choices=("fast", "zarr"), default="fast")
    p.add_argument("--out", default="s3://carbonplan-scratch/topozarr-bench")
    p.add_argument(
        "--reader-floor", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument(
        "--l0-shard", type=int, default=None, help="override L0 spatial shard size"
    )
    p.add_argument(
        "--dry", action="store_true", help="open + plan only (safe off-region)"
    )
    p.add_argument("--max-region-mb", type=int, default=256)
    p.add_argument("--legacy-chunks", action="store_true", help="0.4.2 chunk snapping")
    args = p.parse_args()
    if args.dry:
        from topozarr import create_pyramid

        print(
            create_pyramid(open_source(args.case, args.size), levels="auto").summary()
        )
        return
    print(json.dumps(run(args)), flush=True)


if __name__ == "__main__":
    main()

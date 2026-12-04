"""Streaming downsample driver: zarr-python for I/O, topozarr-core for compute."""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import product
from time import perf_counter
from typing import Any

import numpy as np
import psutil
import zarr
from topozarr_core import block_reduce

Region = tuple[slice, ...]

DEFAULT_MAX_REGION_BYTES = 256 * 1024 * 1024

# rough peak-memory multiplier per in-flight region: source block, contiguous
# copy, reduced output, and zarr codec buffers
REGION_MEM_FACTOR = 5


def default_max_workers(region_bytes: int) -> int:
    """Thread count bounded by CPU count and available memory.

    Peak memory is roughly ``workers * 5 * region_bytes``, so workers are
    capped at half the available RAM divided by that per-region footprint.
    """
    cpu = os.cpu_count() or 4
    mem_budget = psutil.virtual_memory().available // 2
    by_mem = mem_budget // max(1, REGION_MEM_FACTOR * region_bytes)
    return max(1, min(cpu * 2, int(by_mem)))


class RegionTimer:
    """Thread-safe accumulator of per-region timings.

    Seconds are summed across worker threads, so totals can exceed wall time;
    divide by the worker count for an average per-thread split. ``block_s``
    covers ``get_block`` (source read plus any reduction); ``reduce_s`` is the
    kernel portion of that, so read time is ``block_s - reduce_s``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.regions = 0
        self.skipped = 0
        self.block_s = 0.0
        self.reduce_s = 0.0
        self.write_s = 0.0

    def add(
        self,
        *,
        block_s: float = 0.0,
        reduce_s: float = 0.0,
        write_s: float = 0.0,
        skipped: bool = False,
    ) -> None:
        with self._lock:
            self.regions += 1 if block_s or write_s else 0
            self.skipped += 1 if skipped else 0
            self.block_s += block_s
            self.reduce_s += reduce_s
            self.write_s += write_s

    def as_dict(self) -> dict[str, float | int]:
        return {
            "regions": self.regions,
            "skipped": self.skipped,
            "read_s": round(self.block_s - self.reduce_s, 3),
            "reduce_s": round(self.reduce_s, 3),
            "write_s": round(self.write_s, 3),
        }


def _grid(region_shape: tuple[int, ...], box: Region) -> list[range]:
    """Per-axis starts of the ``region_shape`` grid cells that intersect ``box``."""
    return [range(b.start - b.start % r, b.stop, r) for r, b in zip(region_shape, box)]


def grid_regions(region_shape: tuple[int, ...], box: Region) -> Iterator[Region]:
    """Cells of the absolute ``region_shape`` grid that intersect ``box``,
    clipped to it."""
    for starts in product(*_grid(region_shape, box)):
        yield tuple(
            slice(max(a, b.start), min(a + r, b.stop))
            for a, r, b in zip(starts, region_shape, box)
        )


def count_regions(region_shape: tuple[int, ...], box: Region) -> int:
    return math.prod(len(g) for g in _grid(region_shape, box))


def shard_aligned_regions(
    arr: zarr.Array,
    region_shape: tuple[int, ...] | None = None,
    box: Region | None = None,
) -> Iterator[Region]:
    """Iterate output regions aligned to the array's shard (or chunk) grid.

    ``region_shape`` overrides the grid; it must be a per-axis multiple of
    the shard size so writes never straddle partial shards. ``box`` limits
    iteration to part of the array; regions stay on the absolute grid, so
    clipped edge regions still own their shards.
    """
    if region_shape is None:
        region_shape = arr.shards or arr.chunks
    if box is None:
        box = tuple(slice(0, n) for n in arr.shape)
    return grid_regions(region_shape, box)


def _is_all_fill(block: np.ndarray, fill_value: Any) -> bool:
    """True if every element of ``block`` equals ``fill_value`` (NaN-aware)."""
    if fill_value is None:
        return False
    if fill_value != fill_value:  # NaN fill
        return bool(np.isnan(block).all())
    return bool((block == fill_value).all())


def _write_regions(
    dst: zarr.Array,
    get_block: Callable[[Region], np.ndarray],
    executor: ThreadPoolExecutor,
    on_region: Callable[[], None] | None = None,
    timer: RegionTimer | None = None,
    box: Region | None = None,
    skip_fill: bool = True,
) -> list[Future[None]]:
    """Submit a write of every region of ``dst`` (within ``box``) via ``get_block``.

    Returns the pending futures for the caller to drain. With ``skip_fill``,
    regions whose block is entirely ``dst.fill_value`` are not written.
    Besides saving the encode + upload, this avoids zarr's delete-on-empty-chunk behavior, which issues
    a store delete per all-fill shard even on a fresh array.
    """
    fill_value = dst.fill_value

    def one(region: Region) -> None:
        t0 = perf_counter()
        block = get_block(region)
        t1 = perf_counter()
        skipped = skip_fill and _is_all_fill(block, fill_value)
        if not skipped:
            dst[region] = block
        if timer is not None:
            timer.add(
                block_s=t1 - t0,
                write_s=perf_counter() - t1,
                skipped=skipped,
            )
        if on_region is not None:
            on_region()

    return [
        executor.submit(one, region) for region in shard_aligned_regions(dst, box=box)
    ]


def copy_region_shape(
    shard: tuple[int, ...],
    shape: tuple[int, ...],
    itemsize: int,
    source_chunks: tuple[int, ...] | None,
    max_region_bytes: int,
) -> tuple[int, ...]:
    """Region shape for a source-to-dst copy: the dst shard grid, widened per
    axis to the lcm with the source chunk grid so each source chunk is read
    once. Falls back to the plain shard grid if the lcm region exceeds the
    memory budget.
    """
    if source_chunks is None:
        return shard
    region = tuple(
        min(math.lcm(s, c), n) for s, c, n in zip(shard, source_chunks, shape)
    )
    if math.prod(region) * itemsize > max_region_bytes:
        return shard
    return region


def write_tiles(
    values: Any,
    dsts: list[zarr.Array],
    strides: list[tuple[int, ...]],
    *,
    tile_shape: tuple[int, ...],
    method: str,
    fill_value: float | int | None,
    executor: ThreadPoolExecutor,
    on_region: Callable[[], None] | None = None,
    timer: RegionTimer | None = None,
    pack: Callable[[np.ndarray], np.ndarray] | None = None,
    box: Region | None = None,
    skip_fill: bool = True,
) -> list[Future[None]]:
    """Write ``dsts[0]`` from ``values`` and each ``dsts[j]`` by reducing the
    tile written to ``dsts[j-1]`` by ``strides[j]``, one source read per tile.

    ``tile_shape`` must cover whole shards of every ``dsts[j]`` once scaled
    by the cumulative stride, so no two tiles touch the same shard. Output
    matches level-by-level ``downsample_level`` (same kernel, same inputs).
    ``box`` places ``values`` inside ``dsts[0]`` (default: all of it); only
    axes with stride 1 may be offset.
    """
    if box is None:
        box = tuple(slice(0, n) for n in values.shape)

    def one(region: Region) -> None:
        t0 = perf_counter()
        block = values[
            tuple(
                slice(r.start - b.start, r.stop - b.start) for r, b in zip(region, box)
            )
        ]
        if not isinstance(values, np.ndarray):
            block = np.ascontiguousarray(block)
        if pack is not None:
            block = pack(block)
        read_s = perf_counter() - t0
        reduce_s = write_s = 0.0
        for j, dst in enumerate(dsts):
            if j:
                t0 = perf_counter()
                out = block_reduce(block, strides[j], method, fill_value)
                # clamp to dst: a trailing partial window yields kernel output
                # that the trimmed level shape drops
                region = tuple(
                    slice(s.start // f, min(s.start // f + o, n))
                    for s, f, o, n in zip(region, strides[j], out.shape, dst.shape)
                )
                if any(r.start >= r.stop for r in region):
                    break
                block = out[tuple(slice(0, r.stop - r.start) for r in region)]
                reduce_s += perf_counter() - t0
            t0 = perf_counter()
            # write shard by shard so all-fill shards are skipped, as in
            # _write_regions
            grid = dst.shards or dst.chunks
            for sub in grid_regions(grid, region):
                local = tuple(
                    slice(a.start - r.start, a.stop - r.start)
                    for a, r in zip(sub, region)
                )
                part = block[local]
                if not (skip_fill and _is_all_fill(part, dst.fill_value)):
                    dst[sub] = part
            write_s += perf_counter() - t0
        if timer is not None:
            timer.add(block_s=read_s + reduce_s, reduce_s=reduce_s, write_s=write_s)
        if on_region is not None:
            on_region()

    return [
        executor.submit(one, region)
        for region in shard_aligned_regions(dsts[0], tile_shape, box)
    ]


def downsample_level(
    src: zarr.Array,
    dst: zarr.Array,
    *,
    stride: tuple[int, ...],
    method: str,
    executor: ThreadPoolExecutor,
    fill_value: float | int | None = None,
    on_region: Callable[[], None] | None = None,
    timer: RegionTimer | None = None,
    box: Region | None = None,
    skip_fill: bool = True,
) -> list[Future[None]]:
    """Block-reduce ``src`` into ``dst`` by integer ``stride`` per axis.

    Streams shard-sized output regions through ``topozarr_core.block_reduce``
    with reads/writes via zarr-python. Matches
    ``xarray.coarsen(boundary="trim")`` shape and skipna semantics. ``box``
    limits the written part of ``dst``; offset it only on stride-1 axes, so
    src and dst share those coordinates.
    """
    if len(stride) != src.ndim or src.ndim != dst.ndim:
        raise ValueError(
            f"stride {stride} does not match src ndim {src.ndim} / dst ndim {dst.ndim}"
        )

    def get_block(region: Region) -> np.ndarray:
        in_sel = tuple(
            slice(s.start * f, min(s.stop * f, n))
            for s, f, n in zip(region, stride, src.shape)
        )
        block = np.ascontiguousarray(src[in_sel])
        t0 = perf_counter()
        out = block_reduce(block, stride, method, fill_value)
        if timer is not None:
            timer.add(reduce_s=perf_counter() - t0)
        return out

    return _write_regions(
        dst,
        get_block,
        executor,
        on_region=on_region,
        timer=timer,
        box=box,
        skip_fill=skip_fill,
    )

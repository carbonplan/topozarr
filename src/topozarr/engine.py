"""Streaming downsample driver: zarr-python for I/O, topozarr-core for compute."""

from __future__ import annotations

import asyncio
import math
import os
import threading
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from itertools import product
from time import perf_counter
from typing import Any

import numpy as np
import psutil
import zarr
from topozarr_core import block_reduce
from zarr.codecs import BytesCodec, ShardingCodec

# zarr internals used only by write_shard; if a release moves them, writes fall
# back to zarr's own pipeline instead of breaking import
try:
    from zarr.codecs.sharding import MAX_UINT_64
    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import default_buffer_prototype
    from zarr.core.codec_pipeline import fill_value_or_default
    from zarr.core.sync import _get_loop

    try:
        from zarr.core.indexing import morton_order_iter as morton_order
    except ImportError:  # renamed in zarr 3.4
        from zarr.core.indexing import (
            morton_order_coords as morton_order,  # ty: ignore[unresolved-import]
        )
    _FAST_SHARDS = True
except ImportError:
    _FAST_SHARDS = False

Region = tuple[slice, ...]

DEFAULT_MAX_REGION_BYTES = 256 * 1024 * 1024

DEFAULT_PIPELINE = "zarr.core.codec_pipeline.BatchedCodecPipeline"

# shard uploads a worker may have in flight: enough to overlap reads with writes,
# few enough that requests sharing a slow link finish within the client timeout
MAX_UPLOADS_PER_WORKER = 4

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


def _local(region: Region, box: Region) -> Region:
    """``region`` relative to the start of ``box``."""
    return tuple(
        slice(r.start - b.start, r.stop - b.start) for r, b in zip(region, box)
    )


def shard_aligned_regions(
    arr: zarr.Array, box: Region | None = None
) -> Iterator[Region]:
    """Iterate output regions aligned to the array's shard (or chunk) grid.

    ``box`` limits iteration to part of the array; regions stay on the absolute
    grid, so clipped edge regions still own their shards.
    """
    if box is None:
        box = tuple(slice(0, n) for n in arr.shape)
    return grid_regions(arr.shards or arr.chunks, box)


def _is_all_fill(block: np.ndarray, fill_value: Any) -> bool:
    """True if every element of ``block`` equals ``fill_value`` (NaN-aware)."""
    if fill_value != fill_value:  # NaN fill
        return bool(np.isnan(block).all())
    return bool((block == fill_value).all())


def round_block(x: np.ndarray, step: float, fill: Any = None) -> np.ndarray:
    """``x`` rounded to multiples of ``step`` in its own dtype, as a new array.

    NaN and infinities pass through. With a finite ``fill``, cells equal to it
    and valid cells that would round onto it keep their value, so the nodata
    mask does not change.
    """
    out = (np.round(x / step) * step).astype(x.dtype, copy=False)
    if fill is not None and np.isfinite(fill):
        out = np.where((x == fill) | (out == fill), x, out)
    return out


def _sharding(dst: zarr.Array) -> ShardingCodec | None:
    """The array's sharding codec if ``write_shard`` can encode it: bytes then
    bytes-to-bytes codecs, inside and for the index, index at the end."""
    if not _FAST_SHARDS or not hasattr(dst, "_async_array"):
        return None
    codecs = dst.metadata.codecs if dst.metadata.zarr_format == 3 else ()
    if len(codecs) != 1 or not isinstance(codecs[0], ShardingCodec):
        return None
    sc = codecs[0]
    if not hasattr(sc, "_get_index_chunk_spec"):
        return None

    def plain(chain: tuple[Any, ...]) -> bool:
        # after the bytes codec, zarr allows only bytes-to-bytes ones
        return isinstance(chain[0], BytesCodec) and all(
            hasattr(c, "_encode_sync") for c in chain
        )

    # zarr >= 3.4 can order chunks other than Morton; only Morton is encoded here
    if getattr(sc, "subchunk_write_order", "morton") != "morton":
        return None
    # an enum before zarr 3.4, a string since
    if getattr(sc.index_location, "value", sc.index_location) != "end":
        return None
    return sc if plain(sc.codecs) and plain(sc.index_codecs) else None


def write_shard(
    dst: zarr.Array, region: Region, block: np.ndarray
) -> Future[None] | None:
    """``dst[region] = block``. A region that is exactly one shard is encoded
    here with the array's own codec objects and stored with one ``set``,
    skipping zarr-python's async per-chunk pipeline; the bytes are the same
    (pinned by tests/test_output_hashes.py). That store call is not awaited: the
    returned future lets the caller encode the next shard meanwhile, which
    matters on high-latency stores. Anything else goes through zarr, as does
    any codec pipeline but zarr's default: zarrs is faster (it encodes a shard's
    chunks in parallel), and another one is the user's choice.
    """
    default = zarr.config.get("codec_pipeline.path") == DEFAULT_PIPELINE
    sc: Any = _sharding(dst) if default else None
    shard = dst.shards or ()
    whole = (
        sc is not None
        and block.dtype == dst.dtype
        and all(
            r.start % s == 0 and r.stop == min(r.start + s, n)
            for r, s, n in zip(region, shard, dst.shape)
        )
    )
    if not whole:
        dst[region] = block
        return None
    proto = default_buffer_prototype()
    spec = ArraySpec(
        shape=sc.chunk_shape,
        dtype=dst.metadata.dtype,
        fill_value=dst.metadata.fill_value,
        config=dst._async_array.config,
        prototype=proto,
    )
    fill = fill_value_or_default(spec)
    if block.shape == tuple(shard):
        padded = block
    else:
        # edge shards are padded with fill, as zarr does before encoding
        padded = np.full(shard, fill, dtype=dst.dtype)
        padded[tuple(slice(0, r.stop - r.start) for r in region)] = block
    cps = tuple(s // c for s, c in zip(shard, sc.chunk_shape))
    index = np.full((*cps, 2), MAX_UINT_64, dtype="<u8")
    parts, offset = [], 0
    for coords in morton_order(cps):
        # zarr never writes a chunk wholly past the array edge, even with
        # write_empty_chunks
        if any(
            i * c >= r.stop - r.start for i, c, r in zip(coords, sc.chunk_shape, region)
        ):
            continue
        sel = tuple(slice(i * c, (i + 1) * c) for i, c in zip(coords, sc.chunk_shape))
        chunk = np.ascontiguousarray(padded[sel])
        nd = proto.nd_buffer.from_numpy_array(chunk)
        # zarr's all_equal scans the whole chunk; a first element that differs
        # (under the same comparison) settles it for a dense chunk
        head = proto.nd_buffer.from_numpy_array(chunk.reshape(-1)[:1])
        if (
            not spec.config.write_empty_chunks
            and head.all_equal(fill)
            and nd.all_equal(fill)
        ):
            continue
        buf = sc.codecs[0]._encode_sync(nd, spec)
        for codec in sc.codecs[1:]:
            buf = codec._encode_sync(buf, spec)
        index[coords] = (offset, len(buf))
        offset += len(buf)
        parts.append(buf)
    key = dst.store_path / dst.metadata.encode_chunk_key(
        tuple(r.start // s for r, s in zip(region, shard))
    )
    if not parts:
        return asyncio.run_coroutine_threadsafe(key.delete(), _get_loop())
    ispec = sc._get_index_chunk_spec(cps)
    ibuf = sc.index_codecs[0]._encode_sync(
        proto.nd_buffer.from_numpy_array(index), ispec
    )
    for codec in sc.index_codecs[1:]:
        ibuf = codec._encode_sync(ibuf, ispec)
    buf = proto.buffer.create_zero_length().combine([*parts, ibuf])
    return asyncio.run_coroutine_threadsafe(key.set(buf), _get_loop())


class _Uploads:
    """Async shard uploads, at most ``MAX_UPLOADS_PER_WORKER`` per worker thread.

    A worker at the limit waits for its oldest upload; below it, it goes on
    reading and encoding, so on remote stores reads overlap writes. Once every
    region has finished or been cancelled, the uploads left over are waited
    on that same thread, so none lands after a failed write returns; ``done``
    then carries the first upload error, if any.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[int, deque[Future[None]]] = {}
        self._left: int
        self.done: Future[None] = Future()

    def add(self, upload: Future[None] | None) -> None:
        if upload is None:
            return
        with self._lock:
            pending = self._pending.setdefault(threading.get_ident(), deque())
        pending.append(upload)
        if len(pending) >= MAX_UPLOADS_PER_WORKER:
            pending.popleft().result()

    def submit(
        self, executor: ThreadPoolExecutor, fn: Callable[[Region], None], regions: Any
    ) -> list[Future[None]]:
        futures = [executor.submit(fn, r) for r in regions]
        self._left = len(futures)
        if not futures:
            self.done.set_result(None)
        for f in futures:
            f.add_done_callback(self._region_done)
        return [*futures, self.done]

    def _region_done(self, _: Future[None]) -> None:
        with self._lock:
            self._left -= 1
            if self._left:
                return
            rest = [f for v in self._pending.values() for f in v]
            self._pending.clear()
        wait(rest)
        err = next((f.exception() for f in rest if f.exception()), None)
        if err is None:
            self.done.set_result(None)
        else:
            self.done.set_exception(err)


def _write_regions(
    dst: zarr.Array,
    get_block: Callable[[Region], np.ndarray],
    executor: ThreadPoolExecutor,
    *,
    on_region: Callable[[], None] | None,
    timer: RegionTimer | None,
    box: Region | None,
    skip_fill: bool,
    round_step: float | None = None,
    round_fill: Any = None,
) -> list[Future[None]]:
    """Submit a write of every region of ``dst`` (within ``box``) via ``get_block``.

    Returns the pending futures for the caller to drain. With ``skip_fill``,
    regions whose block is entirely ``dst.fill_value`` are not written.
    Besides saving the encode + upload, this avoids zarr's delete-on-empty-chunk behavior, which issues
    a store delete per all-fill shard even on a fresh array. With
    ``round_step``, each block is written rounded (see ``round_block``).
    """
    fill_value = dst.fill_value

    def one(region: Region) -> None:
        t0 = perf_counter()
        block = get_block(region)
        t1 = perf_counter()
        skipped = skip_fill and _is_all_fill(block, fill_value)
        if not skipped:
            if round_step is not None:
                block = round_block(block, round_step, round_fill)
            uploads.add(write_shard(dst, region, block))
        if timer is not None:
            timer.add(
                block_s=t1 - t0,
                write_s=perf_counter() - t1,
                skipped=skipped,
            )
        if on_region is not None:
            on_region()

    uploads = _Uploads()
    return uploads.submit(executor, one, shard_aligned_regions(dst, box))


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


def reduce_region(
    block: np.ndarray,
    region: Region,
    stride: tuple[int, ...],
    shape: tuple[int, ...],
    method: str,
    fill_value: float | int | None,
) -> tuple[np.ndarray, Region] | None:
    """Reduce ``block`` (covering ``region``, which starts on a window) by
    ``stride`` into a level of ``shape``; None when nothing of it is left at
    that level."""
    out = block_reduce(block, stride, method, fill_value)
    # clamp: a block smaller than one window still yields a value, which the
    # trimmed level has no room for
    region = tuple(
        slice(s.start // f, min(s.start // f + o, n))
        for s, f, o, n in zip(region, stride, out.shape, shape)
    )
    if any(r.start >= r.stop for r in region):
        return None
    return out, region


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
    skip_fill: bool,
    ram: np.ndarray | None = None,
    ram_steps: Sequence[tuple[tuple[int, ...], tuple[int, ...]]] = (),
    ram_box: Region | None = None,
    round_steps: Sequence[float | None] = (),
) -> list[Future[None]]:
    """Write ``dsts[0]`` from ``values`` and each ``dsts[j]`` by reducing the
    tile written to ``dsts[j-1]`` by ``strides[j]``, one source read per tile.

    ``tile_shape`` must cover whole shards of every ``dsts[j]`` once scaled
    by the cumulative stride, so no two tiles touch the same shard. Output
    matches level-by-level ``downsample_level`` (same kernel, same inputs).
    ``box`` places ``values`` inside ``dsts[0]`` (default: all of it); only
    axes with stride 1 may be offset. With ``ram``, each tile is reduced on
    through ``ram_steps`` (stride, level shape) past the last dst and stored
    in ``ram``, which holds the ``ram_box`` part of that level.
    ``round_steps[j]`` rounds what is written to ``dsts[j]`` (see
    ``round_block``); the next level and ``ram`` are reduced from unrounded data.
    """
    if box is None:
        box = tuple(slice(0, n) for n in values.shape)

    def one(region: Region) -> None:
        t0 = perf_counter()
        block = values[_local(region, box)]
        if not isinstance(values, np.ndarray):
            block = np.ascontiguousarray(block)
        if pack is not None:
            block = pack(block)
        read_s = perf_counter() - t0
        reduce_s = write_s = 0.0
        for j, dst in enumerate(dsts):
            step = round_steps[j] if j < len(round_steps) else None
            if j:
                t0 = perf_counter()
                reduced = reduce_region(
                    block, region, strides[j], dst.shape, method, fill_value
                )
                reduce_s += perf_counter() - t0
                if reduced is None:
                    break
                block, region = reduced
            t0 = perf_counter()
            # write shard by shard so all-fill shards are skipped, as in
            # _write_regions
            grid = dst.shards or dst.chunks
            for sub in grid_regions(grid, region):
                part = block[_local(sub, region)]
                if not (skip_fill and _is_all_fill(part, dst.fill_value)):
                    if step is not None:
                        part = round_block(part, step, fill_value)
                    uploads.add(write_shard(dst, sub, part))
            write_s += perf_counter() - t0
        else:  # no break: every dst holds part of the tile, so ram may too
            if ram is not None:
                t0 = perf_counter()
                to_ram(block, region)
                reduce_s += perf_counter() - t0
        if timer is not None:
            timer.add(block_s=read_s + reduce_s, reduce_s=reduce_s, write_s=write_s)
        if on_region is not None:
            on_region()

    def to_ram(block: np.ndarray, region: Region) -> None:
        assert ram is not None and ram_box is not None
        for stride, shape in ram_steps:
            reduced = reduce_region(block, region, stride, shape, method, fill_value)
            if reduced is None:
                return
            block, region = reduced
        ram[_local(region, ram_box)] = block

    uploads = _Uploads()
    return uploads.submit(executor, one, grid_regions(tile_shape, box))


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
    skip_fill: bool,
    round_step: float | None = None,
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
        round_step=round_step,
        round_fill=fill_value,
    )


def write_block(
    block: np.ndarray,
    dst: zarr.Array,
    executor: ThreadPoolExecutor,
    *,
    box: Region,
    on_region: Callable[[], None] | None = None,
    timer: RegionTimer | None = None,
    skip_fill: bool,
    round_step: float | None = None,
    round_fill: Any = None,
) -> list[Future[None]]:
    """Write ``block``, the ``box`` part of ``dst`` held in memory, shard by shard."""
    return _write_regions(
        dst,
        lambda region: block[_local(region, box)],
        executor,
        on_region=on_region,
        timer=timer,
        box=box,
        skip_fill=skip_fill,
        round_step=round_step,
        round_fill=round_fill,
    )

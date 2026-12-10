"""Byte-identical output guard: every stored key and its bytes must match 0.4.2.

Regenerate (only on purpose, e.g. after an intended format change):
TOPOZARR_REGEN_HASHES=1 uv run pytest tests/test_output_hashes.py
"""

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import xproj  # noqa: F401 - registers .proj accessor
import zarr
from zarr.storage import MemoryStore

from topozarr import engine
from topozarr.coarsen import create_pyramid

HASHES = Path(__file__).parent / "output_hashes.json"
REGEN = os.environ.get("TOPOZARR_REGEN_HASHES") == "1"
NY, NX = 300, 260  # not powers of 2: ragged edge windows and partial chunks
KW = {"levels": 4, "target_chunk_bytes": 4096, "chunks_per_shard": 2}
# default plan, and a tiny budget that forces many tiles and per-level passes
WRITES = {
    "default": {"max_workers": 4},
    "tiny": {"max_workers": 4, "max_region_bytes": 8192},
}
FILLS = {"f4": None, "f8": None, "i2": -9999, "u1": 255}


def _field(shape: tuple[int, ...], dtype: str, fill: Any, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(shape[-2]), np.arange(shape[-1]), indexing="ij")
    smooth = np.sin(yy / 17.0) + np.cos(xx / 23.0)
    v = np.broadcast_to(smooth, shape) + rng.normal(0, 0.3, shape)
    # via f4: the last f8 bit of sin/cos differs between platforms
    v = (v * 20 + 50 if np.dtype(dtype).kind in "iu" else v.astype("f4")).astype(dtype)
    if np.dtype(dtype).kind in "iu":
        v = v.clip(0, 200).astype(dtype)
    hole = (Ellipsis, slice(10, 40), slice(5, 70))
    v[hole] = np.nan if fill is None else fill
    return v


def _ds(
    dtype: str = "f4", extra: dict[str, int] | None = None, seed: int = 0
) -> xr.Dataset:
    fill = FILLS[dtype]
    dims = {**(extra or {}), "y": NY, "x": NX}
    coords: dict[str, Any] = {
        "x": np.arange(NX) * 30.0,
        "y": np.arange(NY)[::-1] * 30.0,
    }
    for d, n in (extra or {}).items():
        coords[d] = pd.date_range("2020-01-01", periods=n) if d == "t" else np.arange(n)
    ds = xr.Dataset(
        {"v": (tuple(dims), _field(tuple(dims.values()), dtype, fill, seed))},
        coords=coords,
    )
    if fill is not None:
        ds["v"].encoding["_FillValue"] = fill
    return ds.proj.assign_crs(spatial_ref="EPSG:32610")


def _cf_packed() -> xr.Dataset:
    raw = _field((NY, NX), "u2", 0) + 1
    raw[10:40, 5:70] = 0
    ds = xr.Dataset(
        {"refl": (("y", "x"), raw * 1e-4 - 0.1)},
        coords={"x": np.arange(NX) * 30.0, "y": np.arange(NY) * 30.0},
    )
    ds["refl"].encoding = {
        "scale_factor": 1e-4,
        "add_offset": -0.1,
        "_FillValue": 0,
        "dtype": "uint16",
    }
    src = MemoryStore()
    ds.to_zarr(src, zarr_format=3, consolidated=False)
    return xr.open_zarr(src, consolidated=False, chunks=None).proj.assign_crs(
        spatial_ref="EPSG:32610"
    )


def _src_chunked() -> xr.Dataset:
    """Non-dask source with 300-px chunks: big enough that chunks_per_shard is
    kept rather than flexed to 1 (changes levels 0-1 vs 0.4.2)."""
    ny, nx = 1100, 1000
    ds = xr.Dataset(
        {"v": (("y", "x"), _field((ny, nx), "f4", None))},
        coords={"x": np.arange(nx) * 30.0, "y": np.arange(ny)[::-1] * 30.0},
    )
    src = MemoryStore()
    ds.to_zarr(
        src, zarr_format=3, consolidated=False, encoding={"v": {"chunks": (300, 300)}}
    )
    return xr.open_zarr(src, consolidated=False, chunks=None).proj.assign_crs(
        spatial_ref="EPSG:32610"
    )


def _full(ds: xr.Dataset, write: dict[str, Any], **kw: Any) -> MemoryStore:
    store = MemoryStore()
    create_pyramid(ds, **{**KW, **kw}).write(store, **write)
    return store


def _appended(write: dict[str, Any]) -> MemoryStore:
    ds = _ds("f4", {"t": 6})
    store = _full(ds.isel(t=slice(0, 2)), {})
    for sl in (slice(2, 3), slice(3, 6)):
        create_pyramid(ds.isel(t=sl), **KW).write(
            store, mode="a", append_dim="t", **write
        )
    return store


def _region(write: dict[str, Any]) -> MemoryStore:
    final = _ds("f4", {"t": 6})
    prelim = final.copy(deep=True)
    prelim["v"][2:4] = 0.5
    store = _full(prelim, {})
    create_pyramid(final.isel(t=slice(2, 4)), **KW).write(
        store, mode="a", region={"t": slice(2, 4)}, **write
    )
    return store


def _multi(write: dict[str, Any]) -> MemoryStore:
    ds = _ds("f4", {"band": 3})
    ds["elev"] = (("y", "x"), _field((NY, NX), "f8", None, seed=1))
    ds["count"] = (("band",), np.arange(3))
    return _full(ds, write)


CASES: dict[str, Callable[[dict[str, Any]], MemoryStore]] = {}
for _m in ("mean", "max", "min", "sum", "nearest", "mode"):
    for _d in FILLS:
        CASES[f"{_m}-{_d}"] = lambda w, m=_m, d=_d: _full(_ds(d), w, method=m)
CASES["mean-f4-unsharded"] = lambda w: _full(_ds("f4"), w, chunks_per_shard=None)
CASES["mean-f4-sparse"] = lambda w: _full(_ds("f4"), w, levels=None, factors=[1, 4, 16])
CASES["mean-f4-nd"] = lambda w: _full(_ds("f4", {"t": 2, "band": 3}), w)
CASES["mode-u1-nd"] = lambda w: _full(_ds("u1", {"band": 3}), w, method="mode")
CASES["mean-cf-packed"] = lambda w: _full(_cf_packed(), w)
CASES["mean-multi-var"] = _multi
# pinned after 0.4.2: both keep the level groups' coordinates attribute (#66)
CASES["append"] = _appended
CASES["region"] = _region
# pinned after 0.4.2: non-dask sources keep chunks_per_shard
CASES["mean-f4-src-chunks"] = lambda w: _full(
    _src_chunked(), w, target_chunk_bytes=65536, chunks_per_shard=4
)


def _write_empty(write: dict[str, Any]) -> MemoryStore:
    # edge shards: chunks wholly past the array edge are still not written
    with zarr.config.set({"array.write_empty_chunks": True}):
        return _full(_ds("f4"), write)


CASES["mean-f4-write-empty"] = _write_empty


def _digest(store: MemoryStore) -> str:
    """One hash over every stored key and its bytes."""
    h = hashlib.sha256()
    for k, v in sorted(store._store_dict.items()):
        b = v.to_bytes()
        h.update(f"{k}\0{len(b)}\0".encode())
        h.update(b)
    return h.hexdigest()[:16]


@pytest.fixture(scope="module")
def expected() -> dict[str, str]:
    found: dict[str, str] = json.loads(HASHES.read_text()) if HASHES.exists() else {}
    yield found
    if REGEN:
        HASHES.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n")


@pytest.mark.parametrize("write", WRITES)
@pytest.mark.parametrize("case", CASES)
def test_output_hashes(case: str, write: str, expected: dict[str, str]) -> None:
    key = f"{case}/{write}"
    got = _digest(CASES[case](WRITES[write]))
    if REGEN:
        expected[key] = got
        return
    assert got == expected[key], f"{key}: stored bytes differ from 0.4.2"


def test_fallback_without_zarr_internals(monkeypatch, expected) -> None:
    # if zarr moves the internals write_shard uses, writes go through zarr itself
    monkeypatch.setattr(engine, "_FAST_SHARDS", False)
    got = _digest(CASES["mean-f4"](WRITES["default"]))
    assert got == expected["mean-f4/default"]

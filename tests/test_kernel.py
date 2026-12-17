"""topozarr_core: ``block_reduce`` and ``pack`` against a numpy reference."""

import tracemalloc
from typing import get_args

import numpy as np
import pytest
import xarray as xr
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from reference import XR_METHODS, examples, reduce_ref
from topozarr_core import DTYPES, METHODS, block_reduce, pack

from topozarr import CoarseningMethod
from topozarr.pyramid import Packing

INT_DTYPES = [d for d in DTYPES if np.dtype(d).kind in "iu"]


def _elements(dtype: np.dtype) -> st.SearchStrategy:
    if dtype.kind == "f":
        special = st.sampled_from([float("nan"), float("inf"), -float("inf")])
        return special | st.floats(-1e6, 1e6, width=32)
    info = np.iinfo(dtype)
    return st.sampled_from([info.min, info.max, 0, 1, 2, 3]) | st.integers(
        int(info.min), int(info.max)
    )


@st.composite
def windows(draw, dtypes=DTYPES, max_dims=6):
    """An array built from a few distinct values (so fills, NaN, majorities and
    ties are common), a stride per axis that may exceed it, and a fill."""
    dtype = np.dtype(draw(st.sampled_from(dtypes)))
    shape = draw(hnp.array_shapes(max_dims=max_dims, max_side=7))
    if np.prod(shape) > 2000:
        shape = tuple(min(n, 3) for n in shape)
    palette = np.array(draw(st.lists(_elements(dtype), min_size=1, max_size=6)), dtype)
    seed = draw(st.integers(0, 2**16))
    a = np.random.default_rng(seed).choice(palette, shape)
    leading = st.integers(1, 3) if draw(st.booleans()) else st.just(1)
    stride = tuple(
        draw(st.integers(1, 9) if i >= len(shape) - 2 else leading)
        for i in range(len(shape))
    )
    fill = draw(st.none() | st.sampled_from(palette.tolist()))
    return a, stride, fill


@pytest.mark.regression("10d008e")
@examples(400)
@given(case=windows(), method=st.sampled_from(METHODS), skipna=st.booleans())
def test_block_reduce_matches_reference(case, method, skipna):
    """Exact for every dtype, method, rank, stride, fill and NaN pattern."""
    a, stride, fill = case
    before = a.copy()
    got = block_reduce(a, stride, method, fill, skipna)
    np.testing.assert_array_equal(
        got, reduce_ref(a, stride, method, fill, skipna), strict=True
    )
    np.testing.assert_array_equal(a, before)


@examples(60)
@given(
    case=windows(dtypes=["float32", "float64"], max_dims=4),
    method=st.sampled_from(XR_METHODS),
)
def test_reference_matches_xarray(case, method):
    """Anchors the reference itself to ``coarsen(boundary="trim")``."""
    a, stride, _ = case
    stride = tuple(min(s, n) for s, n in zip(stride, a.shape))
    dims = [f"d{i}" for i in range(a.ndim)]
    coarse = xr.DataArray(a, dims=dims).coarsen(dict(zip(dims, stride)), "trim")
    np.testing.assert_allclose(
        reduce_ref(a, stride, method), getattr(coarse, method)(), rtol=1e-5, atol=1
    )


NAN = float("nan")


@pytest.mark.regression("d72e7e5", "bf27b3f")
@pytest.mark.parametrize(
    ("method", "dtype", "window", "fill", "want"),
    [
        ("mean", "i2", [1, 2, 3, 4], None, 2),  # 2.5 ties to even
        ("mean", "i2", [5, 7, 5, 6], None, 6),  # 5.75 is not truncated
        ("mean", "i2", [-2, -2, -1, -2], None, -2),
        ("mean", "u1", [1, 255, 5, 6], 255, 4),
        ("mean", "f4", [NAN, 1, 2, 3], None, 2),
        ("mean", "f4", [-9999, -9999, NAN, NAN], -9999, -9999),
        ("mean", "i8", [2**53 + 1] * 4, None, 2**53 + 1),  # not an f8
        ("mean", "i8", [2**62 + 1, 4, 4, 4], 2**62 + 1, 4),
        ("mean", "i2", [0, 4, 4, 4], 0.0, 4),  # float fill on an int variable
        ("mean", "u1", [255, 4, 4, 4], 255.0, 4),
        ("mean", "i1", [-128, 4, 4, 4], -128.0, 4),
        ("sum", "u1", [200, 200, 0, 0], None, 255),  # saturates
        ("sum", "i1", [-100, -100, 0, 0], None, -128),
        ("sum", "f4", [NAN, NAN, NAN, NAN], None, 0),  # like nansum
        ("max", "u8", [2**63, 1, 2, 3], None, 2**63),
        ("min", "u1", [0, 3, 2, 9], 0, 2),
        ("nearest", "u1", [255, 1, 2, 3], 255, 255),  # fill is not skipped
        ("mode", "u1", [80, 10, 10, 80], None, 10),  # ties go to the lowest
        ("mode", "u1", [255, 255, 255, 3], 255, 3),
        ("mode", "f4", [NAN, NAN, NAN, 2], None, 2),
    ],
)
def test_block_reduce_worked_examples(method, dtype, window, fill, want):
    """Hand-computed, so a mistake shared with the reference would still show."""
    a = np.array(window, dtype).reshape(2, 2)
    got = block_reduce(a, (2, 2), method, fill)
    np.testing.assert_array_equal(got, np.array([[want]], dtype), strict=True)


def test_block_reduce_reads_any_memory_layout():
    base = np.random.default_rng(0).random((6, 12, 14))
    for view in (base[:, ::2, ::2], base[:, ::-1], base.T, np.asfortranarray(base)):
        view.flags.writeable = False
        np.testing.assert_array_equal(
            block_reduce(view, (1, 2, 2), "mean"),
            block_reduce(view.copy(order="C"), (1, 2, 2), "mean"),
        )


@pytest.mark.regression("bf27b3f")
@pytest.mark.parametrize(
    ("a", "stride", "method", "fill", "error", "match"),
    [
        (np.zeros((4, 4)), (2, 2), "median", None, ValueError, "'mean', .*\"median\""),
        (np.zeros((4, 4)), (2,), "mean", None, ValueError, "stride length 1"),
        (np.zeros((4, 4)), (2, 0), "mean", None, ValueError, "must be >= 1"),
        (np.zeros((0, 4)), (2, 2), "mean", None, ValueError, "zero-length axis"),
        (np.array(1.0), (), "mean", None, ValueError, "at least 1 dimension"),
        (np.zeros((2, 2), "f2"), (2, 2), "mean", None, TypeError, "dtype float16"),
        (np.zeros((2, 2), "c8"), (2, 2), "mean", None, TypeError, "dtype complex64"),
        (np.zeros((2, 2), "?"), (2, 2), "mode", None, TypeError, "dtype bool"),
        (np.zeros((2, 2), ">i2"), (2, 2), "max", None, TypeError, "dtype >i2"),
        # a NaN fill used to become 0 on integers and mask real zeros
        (np.zeros((2, 2), "i2"), (2, 2), "mean", NAN, ValueError, "representable"),
        (np.zeros((2, 2), "u1"), (2, 2), "mean", -9999, ValueError, "representable"),
        (np.zeros((2, 2), "u1"), (2, 2), "mean", 256.0, ValueError, "representable"),
        (np.zeros((2, 2), "i2"), (2, 2), "mean", 0.5, ValueError, "representable"),
    ],
)
def test_block_reduce_rejects(a, stride, method, fill, error, match):
    with pytest.raises(error, match=match):
        block_reduce(a, stride, method, fill)


@pytest.mark.regression("d65d6cc")
def test_method_names_agree():
    """The public Literal, the kernel and this suite's reference list them all."""
    assert set(get_args(CoarseningMethod)) == set(METHODS)
    assert set(METHODS) == {*XR_METHODS, "nearest", "mode"}


# --- CF packing ---


def pack_ref(x: np.ndarray, scale: float, offset: float, fill: int, dtype: str):
    """``round((x - offset) / scale)`` in the precision of ``x``, saturating."""
    info = np.iinfo(dtype)
    with np.errstate(all="ignore"):
        q = np.round((x - x.dtype.type(offset)) / x.dtype.type(scale))
    flat = [
        fill
        if np.isnan(v)
        else info.max
        if v >= float(info.max)
        else info.min
        if v <= float(info.min)
        else int(v)
        for v in q.ravel()
    ]
    return np.array(flat, dtype).reshape(x.shape)


@examples(200)
@given(
    x=hnp.arrays(
        st.sampled_from(["f4", "f8"]),
        hnp.array_shapes(max_dims=3, max_side=6),
        elements={"allow_nan": True, "allow_infinity": True},
    ),
    scale=st.floats(1e-6, 1e6) | st.floats(-1e6, -1e-6),
    offset=st.floats(-1e6, 1e6),
    dtype=st.sampled_from(INT_DTYPES),
)
@example(np.array([0.35], "f4"), 0.1, 0.0, "int16")  # a tie in f4 but not in f8
@example(np.array([0.5, 1.5, 2.5, -0.5]), 1.0, 0.0, "int8")
@example(np.array([1e30, -1e30, np.inf, -np.inf, np.nan]), 1.0, 0.0, "uint64")
def test_pack_matches_reference(x, scale, offset, dtype):
    fill = int(np.iinfo(dtype).max) - 1
    np.testing.assert_array_equal(
        pack(x, scale, offset, fill, dtype),
        pack_ref(x, scale, offset, fill, dtype),
        strict=True,
    )


def test_pack_makes_no_numpy_temporary():
    """Tiles are packed under a memory budget that has no room for one."""
    x = np.random.default_rng(0).normal(0, 100, (512, 1024))[:, ::2]
    before = x.copy()
    x.flags.writeable = False
    packing = Packing(0.01, 0.0, -32768, np.dtype("int16"))
    tracemalloc.start()
    out = packing(x)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert out.shape == x.shape and out.dtype == np.int16
    assert peak < x.nbytes // 4  # the Rust buffer is not traced
    np.testing.assert_array_equal(x, before)


@pytest.mark.parametrize(
    ("x", "fill", "dtype", "error", "match"),
    [
        (np.zeros(2, "i4"), 0, "int16", TypeError, "input dtype int32"),
        (np.zeros(2), 0, "float32", TypeError, "output dtype float32"),
        (np.zeros(2), 70000, "int16", OverflowError, None),
    ],
)
def test_pack_rejects(x, fill, dtype, error, match):
    with pytest.raises(error, match=match):
        pack(x, 1.0, 0.0, fill, dtype)

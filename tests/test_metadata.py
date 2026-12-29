"""GeoZarr attributes of pyramids and flat datasets, checked against the specs.

``schemas/`` holds pinned copies of the upstream convention schemas at the tags
declared in ``topozarr.metadata``.
"""

import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest
import xarray as xr
import zarr
from pyproj import CRS
from reference import noise, raster, written

from topozarr import ZarrLayerVarConfig, attach_geozarr_metadata, create_pyramid
from topozarr.metadata import (
    ALL_CONVENTIONS,
    MULTISCALES_CONVENTION,
    PROJ_CONVENTION,
    SPATIAL_CONVENTION,
    crs_attrs,
)

SCHEMA_DIR = Path(__file__).parent / "schemas"
LEVEL_CONVENTIONS = (PROJ_CONVENTION, SPATIAL_CONVENTION)
# HRRR's grid: no registry has a code for it
HRRR_WKT = CRS.from_proj4(
    "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 +R=6371229 +units=m"
).to_wkt()


def _schema(convention) -> dict:
    name = f"{convention.repo}-{convention.tag}.json"
    return json.loads((SCHEMA_DIR / name).read_text())


def _errors(schema: dict, node: dict) -> list[str]:
    found = jsonschema.Draft7Validator(schema).iter_errors(node)
    return [f"{list(e.absolute_path)}: {e.message}" for e in found]


def _assert_declares(node: dict, conventions) -> None:
    """Lists exactly ``conventions``, each entry as its schema spells it (the
    schemas pin urls and uuid as const), and satisfies their schemas."""
    entries = node["attributes"]["zarr_conventions"]
    assert [e["name"] for e in entries] == [c.name for c in conventions]
    for entry, convention in zip(entries, conventions):
        schema = _schema(convention)
        assert _errors(schema, node) == []
        assert _errors(schema["$defs"]["conventionMetadata"], entry) == []


PYRAMIDS = {
    "non_square": {"shape": (32, 48), "levels": 3},
    "north_up_utm": {
        "shape": (32, 32),
        "levels": 2,
        "crs": "EPSG:32610",
        "north_up": True,
    },
    "sparse_with_time": {
        "shape": (3, 48, 64),
        "dims": ("time", "y", "x"),
        "factors": [1, 2, 8],
    },
    "crs_as_wkt": {
        "shape": (32, 32),
        "levels": 2,
        "crs": CRS.from_epsg(32610).to_wkt(),
    },
    "crs_without_a_code": {"shape": (32, 32), "levels": 2, "crs": HRRR_WKT},
}


@pytest.fixture(params=PYRAMIDS.values(), ids=PYRAMIDS)
def pyramid(request):
    kw = dict(request.param)
    data = noise(kw.pop("shape"))
    plan = {k: kw.pop(k) for k in ("levels", "factors") if k in kw}
    return create_pyramid(raster(data, kw.pop("dims", ("y", "x")), **kw), **plan)


def test_vendored_schemas_are_the_declared_tags():
    assert {f"{c.repo}-{c.tag}.json" for c in ALL_CONVENTIONS} == {
        p.name for p in SCHEMA_DIR.glob("*.json")
    }
    for c in ALL_CONVENTIONS:
        assert _schema(c)["$id"] == c.schema_url


def test_written_groups_satisfy_the_schemas(pyramid, tmp_path):
    written(pyramid, tmp_path / "p.zarr")
    nodes = {
        path: json.loads((tmp_path / "p.zarr" / path / "zarr.json").read_text())
        for path in ["", *map(str, range(pyramid.levels))]
    }
    root = nodes.pop("")
    _assert_declares(root, ALL_CONVENTIONS)
    # spatial v1.0 forbids them next to a layout
    assert not {"spatial:transform", "spatial:shape"} & root["attributes"].keys()
    tree = pyramid.as_datatree()
    for path, node in nodes.items():
        # proj and spatial reach only direct child arrays, so levels repeat them
        _assert_declares(node, LEVEL_CONVENTIONS)
        attrs = node["attributes"]
        entry = root["attributes"]["multiscales"]["layout"][int(path)]
        assert entry["asset"] == path
        assert attrs["spatial:transform"] == entry["spatial:transform"]
        assert attrs["spatial:shape"] == entry["spatial:shape"]
        for key in ("proj:code", "proj:wkt2", "spatial:dimensions"):
            assert attrs.get(key) == root["attributes"].get(key)
        for key, value in tree[path].attrs.items():
            assert attrs[key] == value


@pytest.mark.conformance
def test_geozarr_toolkit_accepts_the_pyramid(pyramid):
    toolkit = pytest.importorskip("geozarr_toolkit")
    assert {"multiscales", "spatial", "proj"} <= set(
        toolkit.detect_conventions(pyramid.attrs)
    )
    tree = xr.open_datatree(written(pyramid), engine="zarr", consolidated=False)
    assert not any(toolkit.validate_group(tree).values())
    for node in tree.children.values():
        assert not any(toolkit.validate_attrs(node.attrs).values())


@pytest.mark.regression("c27cb9d")
def test_layout_of_a_sparse_pyramid():
    ds = raster(noise((2, 32, 64)), ("time", "y", "x"))
    multiscales = create_pyramid(ds, factors=[1, 2, 8], method="max").attrs[
        "multiscales"
    ]
    assert multiscales["resampling_method"] == "max"
    level0, level1, level2 = multiscales["layout"]
    assert level0 == {
        "asset": "0",
        "spatial:transform": [1.0, 0.0, -0.5, 0.0, 1.0, -0.5],
        "spatial:shape": [32, 64],
    }
    # scale is relative to derived_from, not cumulative, and covers every dim
    for level, scale in ((level1, 2.0), (level2, 4.0)):
        by_dim = dict(zip(ds.dims, level["transform"]["scale"], strict=True))
        assert by_dim == {"time": 1.0, "y": scale, "x": scale}
        assert level["transform"]["translation"] == [0.0] * 3
        assert level["resampling_method"] == "max"
    assert (level1["derived_from"], level2["derived_from"]) == ("0", "1")


@pytest.mark.parametrize(("north_up", "dy", "top"), [(False, 1, -0.5), (True, -1, 3.5)])
def test_flat_metadata(north_up, dy, top):
    ds = raster(noise((4, 8)), north_up=north_up).assign_attrs(title="keep")
    before = ds.copy(deep=True)
    hints = {"v": ZarrLayerVarConfig(colormap="blues", clim=[0.0, 1.0])}
    out = attach_geozarr_metadata(ds, layer_hints=hints)
    xr.testing.assert_identical(ds, before)
    attrs = dict(out.attrs)
    _assert_declares(
        {"attributes": attrs, "node_type": "group", "zarr_format": 3}, LEVEL_CONVENTIONS
    )
    del attrs["zarr_conventions"]
    assert attrs == {
        "title": "keep",
        "proj:code": "EPSG:4326",
        "proj:wkt2": CRS.from_epsg(4326).to_wkt(),
        "spatial:dimensions": ["y", "x"],
        "spatial:registration": "pixel",
        "spatial:transform": [1.0, 0.0, -0.5, 0.0, dy, top],
        "spatial:bbox": [-0.5, -0.5, 7.5, 3.5],
        "spatial:shape": [4, 8],
        "zarr-layer": {"v": {"clim": [0.0, 1.0], "colormap": "blues"}},
    }
    # a pyramid says the same, with the grid on its level 0
    root = dict(create_pyramid(ds, levels=2, layer_hints=hints).attrs)
    del root["zarr_conventions"]
    level0 = root.pop("multiscales")["layout"][0]
    assert level0.pop("asset") == "0"
    assert root | level0 | {"title": "keep"} == attrs


@pytest.mark.parametrize(
    ("crs", "code"),
    [
        ("EPSG:3857", "EPSG:3857"),
        ("OGC:CRS84", "OGC:CRS84"),
        (CRS.from_epsg(32610).to_wkt(), "EPSG:32610"),
        (HRRR_WKT, None),
        # a loose match says EPSG:2338
        (CRS.from_epsg(2370).to_wkt("WKT1_GDAL"), None),
    ],
    ids=["code", "other-authority", "wkt-of-a-code", "no-code", "near-match"],
)
def test_proj_code_is_a_code_or_absent(crs, code):
    attrs = crs_attrs(crs)
    assert attrs.get("proj:code") == code
    assert ("proj:code" in attrs) == (code is not None)
    assert CRS.from_wkt(attrs["proj:wkt2"]) == CRS.from_user_input(crs)


def test_flat_metadata_replaces_stale_attrs():
    ds = raster(noise((4, 8)), crs=HRRR_WKT)
    stale = {"proj:code": HRRR_WKT, "multiscales": {"layout": []}, "zarr-layer": {}}
    attrs = attach_geozarr_metadata(ds.assign_attrs(title="keep", **stale)).attrs
    assert not {"proj:code", "multiscales"} & attrs.keys()
    assert attrs["title"] == "keep" and attrs["zarr-layer"] == {}


def test_stale_array_attrs_are_dropped():
    """An array's own attrs override its group's, so they would misplace levels."""
    other = {"uuid": "0000", "name": "other"}
    keep = {"units": "K", "zarr-layer": {"clim": [0, 1]}}
    stale = {
        "spatial:transform": [1, 0, 0, 0, 1, 0],
        "spatial:shape": [16, 16],
        "proj:code": "EPSG:3857",
        "zarr_conventions": [SPATIAL_CONVENTION.attrs, other],
    }
    ds = raster(noise((16, 16)))
    ds.v.attrs = {**keep, **stale}
    ds.x.attrs = dict(stale)
    before = ds.copy(deep=True)
    pyramid = create_pyramid(ds, levels=3)
    group = zarr.open_group(written(pyramid), mode="r")
    tree = pyramid.as_datatree()
    found = {"flat": attach_geozarr_metadata(ds)}
    found |= {f"store {i}": group[str(i)] for i in range(3)}
    found |= {f"tree {i}": tree[str(i)] for i in range(3)}
    for where, node in found.items():
        v, x = dict(node["v"].attrs), dict(node["x"].attrs)
        assert not {k for k in {**v, **x} if k.startswith(("spatial:", "proj:"))}, where
        assert v["zarr_conventions"] == x["zarr_conventions"] == [other], where
        assert {k: v[k] for k in keep} == keep, where
    xr.testing.assert_identical(ds, before)


def test_groups_keep_other_conventions_declared():
    other = {"uuid": "0000", "name": "other"}
    ds = raster(noise((16, 16)))
    ds.attrs = {"other:x": 1, "zarr_conventions": [SPATIAL_CONVENTION.attrs, other]}
    pyramid = create_pyramid(ds, levels=2)
    group = zarr.open_group(written(pyramid), mode="r")
    tree = pyramid.as_datatree()
    for node in (
        attach_geozarr_metadata(ds),
        *(g[i] for g in (group, tree) for i in "01"),
    ):
        assert node.attrs["other:x"] == 1
        assert node.attrs["zarr_conventions"] == [
            *(c.attrs for c in LEVEL_CONVENTIONS),
            other,
        ]


def test_scale_follows_the_array_not_the_dataset():
    data = noise((2, 16, 16))
    coords = {d: np.arange(float(n)) for d, n in (("y", 16), ("x", 16), ("time", 2))}
    ds = xr.Dataset(coords=coords)
    ds["mask"] = (("y", "x"), data[0])
    ds["v"] = (("time", "y", "x"), data)
    ds = ds.proj.assign_crs(spatial_ref="EPSG:4326")
    assert tuple(ds.dims) != ds.v.dims
    layout = create_pyramid(ds, levels=2).attrs["multiscales"]["layout"]
    assert layout[1]["transform"] == {
        "scale": [1.0, 2.0, 2.0],
        "translation": [0.0, 0.0, 0.0],
    }


@pytest.mark.parametrize(
    ("start", "step", "n", "crs", "want"),
    [
        (170.5, 1, 32, "EPSG:4326", (170, -158)),
        (201.5, -1, 32, "EPSG:4326", (170, -158)),
        (-189.5, 1, 32, "EPSG:4326", (170, -158)),
        (5.5, 1, 350, "EPSG:4326", (5, -5)),
        (0, 1, 360, "EPSG:4326", (-0.5, 359.5)),
        (190.5, 1, 32, "EPSG:4326", (190, 222)),
        (148.5, 1, 32, "EPSG:4326", (148, 180)),
        (-179.5, 1, 32, "EPSG:4326", (-180, -148)),
        (170.5, 1, 32, "EPSG:3857", (170, 202)),
    ],
    ids=[
        "east", "descending", "west", "wide", "global", "past", "ends-at", "starts-at",
        "projected",
    ],
)  # fmt: skip
def test_bbox_across_the_antimeridian(start, step, n, crs, want):
    ds = raster(noise((8, n)), crs=crs).assign_coords(x=start + step * np.arange(n))
    for attrs in (
        create_pyramid(ds, levels=1).attrs,
        attach_geozarr_metadata(ds).attrs,
    ):
        west, _, east, _ = attrs["spatial:bbox"]
        assert (west, east) == want


def test_flat_metadata_takes_an_explicit_crs():
    ds = raster(noise((4, 4)), crs=None).rename(x="lon", y="lat")
    out = attach_geozarr_metadata(ds, x_dim="lon", y_dim="lat", crs="EPSG:3857")
    assert out.attrs["proj:code"] == "EPSG:3857"
    assert out.attrs["spatial:dimensions"] == ["lat", "lon"]


def test_flat_metadata_of_an_empty_time_series():
    """A store created before its first time step, to append to."""
    ds = raster(noise((2, 4, 8)), ("time", "y", "x"))
    empty = attach_geozarr_metadata(ds.isel(time=slice(0)))
    assert empty.attrs == attach_geozarr_metadata(ds).attrs


@pytest.mark.parametrize(
    ("ds", "kw", "match"),
    [
        (raster(noise((4, 4)), crs=None), {}, "missing a crs"),
        (raster(noise((4, 4))), {"x_dim": "lon"}, "x_dim 'lon' not found"),
        (raster(noise((4, 4))).rename(v="x_only").isel(y=0, drop=True).assign(
            y_only=("y", [1.0, 2.0])), {}, "nothing to georeference"),
        (raster(noise((1, 4))), {}, "cannot infer resolution"),
    ],
)  # fmt: skip
def test_flat_metadata_rejects(ds, kw, match):
    with pytest.raises(ValueError, match=match):
        attach_geozarr_metadata(ds, **kw)


def test_stale_root_attrs_do_not_reach_the_levels():
    """A source that is itself a level of an older pyramid."""
    stale = {"spatial:shape": [9, 9], "spatial:bbox": [0], "multiscales": {}}
    ds = raster(noise((16, 16))).assign_attrs(title="keep", **stale)
    pyramid = create_pyramid(ds, levels=2)
    group = zarr.open_group(written(pyramid), mode="r")
    for attrs in (group["1"].attrs.asdict(), pyramid.as_datatree()["1"].attrs):
        assert attrs["title"] == "keep" and attrs["spatial:shape"] == [8, 8]
        assert not {"spatial:bbox", MULTISCALES_CONVENTION.name} & attrs.keys()


@pytest.mark.regression("334ceeb")
@pytest.mark.parametrize(("n", "levels"), [(2, 2), (4, 3)])
def test_single_pixel_level_keeps_its_resolution(n, levels):
    """A length-1 coordinate has no spacing; level 0 supplies it."""
    pyramid = create_pyramid(raster(noise((n, n))), levels=levels)
    transform = pyramid.attrs["multiscales"]["layout"][-1]["spatial:transform"]
    np.testing.assert_allclose(transform, [n, 0, -0.5, 0, n, -0.5])

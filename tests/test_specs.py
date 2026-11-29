import json
from pathlib import Path

import jsonschema
import pytest
import xarray as xr
import zarr

from topozarr.coarsen import create_pyramid
from topozarr.metadata import ALL_CONVENTIONS, PROJ_CONVENTION, SPATIAL_CONVENTION


@pytest.mark.parametrize("method", ["mean", "max", "min", "sum", "nearest", "mode"])
def test_resampling_method(create_dataset, method):
    pyramid = create_pyramid(create_dataset(), levels=3, method=method)
    layout = pyramid.attrs["multiscales"]["layout"]

    assert pyramid.attrs["multiscales"]["resampling_method"] == method
    assert "resampling_method" not in layout[0]
    assert layout[1]["resampling_method"] == method


def test_translation_offsets(create_dataset):
    pyramid = create_pyramid(create_dataset(), levels=3)
    layout = pyramid.attrs["multiscales"]["layout"]

    assert "transform" not in layout[0]
    assert layout[1]["transform"]["translation"] == [0.0, 0.0]


@pytest.mark.parametrize("y_descending", [False, True])
def test_spatial_root_attrs(create_dataset, y_descending):
    nx, ny = 16, 16
    pyramid = create_pyramid(
        create_dataset(nx=nx, ny=ny, y_descending=y_descending), levels=2
    )
    attrs = pyramid.attrs

    assert attrs["spatial:dimensions"] == ["y", "x"]
    assert len(attrs["spatial:transform"]) == 6
    assert len(attrs["spatial:bbox"]) == 4
    assert attrs["spatial:shape"] == [ny, nx]
    assert attrs["spatial:registration"] == "pixel"

    x_res, _, c, _, y_res, f = attrs["spatial:transform"]
    assert x_res == pytest.approx(1.0)
    assert c == pytest.approx(-0.5)
    if y_descending:
        assert y_res == pytest.approx(-1.0)
        assert f == pytest.approx(ny - 0.5)
    else:
        assert y_res == pytest.approx(1.0)
        assert f == pytest.approx(-0.5)


def test_spatial_bbox_matches_across_y_orientation(create_dataset):
    up = create_pyramid(create_dataset(), levels=2).attrs["spatial:bbox"]
    down = create_pyramid(create_dataset(y_descending=True), levels=2).attrs[
        "spatial:bbox"
    ]
    assert up == pytest.approx(down)


def test_proj_attrs(create_dataset):
    pyramid = create_pyramid(create_dataset(), levels=2)
    attrs = pyramid.attrs

    assert attrs["proj:code"] == "EPSG:4326"
    assert isinstance(attrs["proj:wkt2"], str)
    assert "GEOGCRS" in attrs["proj:wkt2"] or "GEODCRS" in attrs["proj:wkt2"]


@pytest.mark.parametrize("y_descending", [False, True])
def test_spatial_per_level_attrs(create_dataset, y_descending):
    levels = 3
    pyramid = create_pyramid(
        create_dataset(nx=32, ny=32, y_descending=y_descending), levels=levels
    )
    layout = pyramid.attrs["multiscales"]["layout"]

    for entry in layout:
        assert "spatial:transform" in entry
        assert len(entry["spatial:transform"]) == 6
        assert "spatial:shape" in entry
        assert len(entry["spatial:shape"]) == 2

    t0 = layout[0]["spatial:transform"]
    t1 = layout[1]["spatial:transform"]
    assert t1[0] == pytest.approx(t0[0] * 2)  # x_res doubles
    assert t1[4] == pytest.approx(t0[4] * 2)  # y_res doubles
    assert t1[2] == pytest.approx(t0[2])  # origin stays the same
    assert t1[5] == pytest.approx(t0[5])

    assert layout[1]["spatial:shape"][0] == layout[0]["spatial:shape"][0] // 2
    assert layout[2]["spatial:shape"][0] == layout[1]["spatial:shape"][0] // 2


def test_transform_dims(create_dataset):
    """Transforms are created for every dimension, including non-spatial ones."""
    ds = create_dataset().expand_dims(time=5)
    pyramid = create_pyramid(ds, levels=2, x_dim="x", y_dim="y")

    l1 = pyramid.attrs["multiscales"]["layout"][1]["transform"]
    dim_map = dict(zip(ds.dims, zip(l1["scale"], l1["translation"])))

    assert dim_map["time"] == (1.0, 0.0)
    assert dim_map["x"] == (2.0, 0.0)
    assert dim_map["y"] == (2.0, 0.0)
    assert len(l1["scale"]) == len(ds.dims)


def _write_and_open(pyramid):
    store = zarr.storage.MemoryStore()
    pyramid.write(store)
    return xr.open_datatree(store, engine="zarr", consolidated=False)


CONFORMANCE_CASES = {
    "square": dict(nx=32, ny=32, levels=3),
    "non_square": dict(nx=48, ny=32, levels=3),
    "sparse_factors": dict(nx=64, ny=48, factors=[1, 2, 8]),
    "extra_dim": dict(nx=32, ny=32, extra_dims={"time": 3}, levels=3),
    "projected_crs_extra_dim": dict(
        nx=32, ny=32, epsg="EPSG:3857", extra_dims={"time": 2}, levels=2
    ),
}


def _build_case_pyramid(create_dataset, case):
    case = dict(case)
    nx = case.pop("nx")
    ny = case.pop("ny")
    epsg = case.pop("epsg", "EPSG:4326")
    extra_dims = case.pop("extra_dims", None)
    ds = create_dataset(nx=nx, ny=ny, epsg=epsg, extra_dims=extra_dims)
    return create_pyramid(ds, **case)


@pytest.mark.conformance
@pytest.mark.parametrize(
    "case", CONFORMANCE_CASES.values(), ids=CONFORMANCE_CASES.keys()
)
def test_geozarr_toolkit_detect_conventions(create_dataset, case):
    """geozarr conventions check"""
    geozarr_toolkit = pytest.importorskip("geozarr_toolkit")
    pyramid = _build_case_pyramid(create_dataset, case)
    detected = geozarr_toolkit.detect_conventions(pyramid.attrs)
    assert "multiscales" in detected, "multiscales convention not detected"
    assert "spatial" in detected, "spatial convention not detected"
    assert "proj" in detected, "proj convention not detected"


@pytest.mark.conformance
@pytest.mark.parametrize(
    "case", CONFORMANCE_CASES.values(), ids=CONFORMANCE_CASES.keys()
)
def test_geozarr_toolkit_per_level_validation(create_dataset, case):
    """per level validation"""
    validate_attrs = pytest.importorskip("geozarr_toolkit").validate_attrs
    pyramid = _build_case_pyramid(create_dataset, case)
    dt = _write_and_open(pyramid)
    for level_name, level_node in dt.children.items():
        errors = validate_attrs(level_node.attrs)
        for convention, errs in errors.items():
            assert errs == [], (
                f"Level {level_name} {convention} validation errors: {errs}"
            )


@pytest.mark.conformance
@pytest.mark.parametrize(
    "case", CONFORMANCE_CASES.values(), ids=CONFORMANCE_CASES.keys()
)
def test_geozarr_toolkit_group_validation(create_dataset, case):
    """validate full pyramid conventions"""
    validate_group = pytest.importorskip("geozarr_toolkit").validate_group
    pyramid = _build_case_pyramid(create_dataset, case)
    dt = _write_and_open(pyramid)
    errors = validate_group(dt)
    for convention, errs in errors.items():
        assert errs == [], f"{convention} validation errors: {errs}"


# --- tier 1: validate emitted metadata against the vendored convention schemas.
# The schemas are pinned copies of the upstream tags declared in
# topozarr.metadata. Nothing here touches the network; a scheduled job checks
# these copies against upstream (see docs/design.md).

SCHEMA_DIR = Path(__file__).parent / "schemas"


def _schema(convention) -> dict:
    return json.loads(
        (SCHEMA_DIR / f"{convention.repo}-{convention.tag}.json").read_text()
    )


def _nodes(pyramid, tmp_path) -> dict[str, dict]:
    """Written zarr.json for the root group and each level group."""
    store = tmp_path / "pyramid.zarr"
    pyramid.write(str(store))
    levels = len(pyramid.attrs["multiscales"]["layout"])
    paths = [""] + [str(i) for i in range(levels)]
    return {p or "/": json.loads((store / p / "zarr.json").read_text()) for p in paths}


def test_vendored_schemas_match_declared_tags():
    """Every declared convention has a vendored schema, and vice versa."""
    declared = {f"{c.repo}-{c.tag}.json" for c in ALL_CONVENTIONS}
    vendored = {p.name for p in SCHEMA_DIR.glob("*.json")}
    assert declared == vendored


@pytest.mark.parametrize(
    "convention", ALL_CONVENTIONS, ids=[c.name for c in ALL_CONVENTIONS]
)
def test_vendored_schema_id_matches_derived_url(convention):
    """The vendored schema's $id is the URL we emit, so the pin is self-checking."""
    assert _schema(convention)["$id"] == convention.schema_url


@pytest.mark.parametrize(
    "case", CONFORMANCE_CASES.values(), ids=CONFORMANCE_CASES.keys()
)
def test_root_validates_against_vendored_schemas(create_dataset, case, tmp_path):
    """The pyramid root declares all three conventions and satisfies each schema."""
    pyramid = _build_case_pyramid(create_dataset, case)
    root = _nodes(pyramid, tmp_path)["/"]

    for convention in ALL_CONVENTIONS:
        errors = sorted(
            jsonschema.Draft7Validator(_schema(convention)).iter_errors(root),
            key=lambda e: list(e.absolute_path),
        )
        assert not errors, f"{convention.name}: " + "; ".join(
            f"{list(e.absolute_path)}: {e.message}" for e in errors[:5]
        )


@pytest.mark.parametrize(
    "case", CONFORMANCE_CASES.values(), ids=CONFORMANCE_CASES.keys()
)
def test_conventions_entries_match_schema_consts(create_dataset, case, tmp_path):
    """Each zarr_conventions entry matches its own convention's metadata block.

    The upstream schemas pin schema_url/spec_url/uuid/name/description as
    ``const``, so this is what catches a stale tag or a renamed repo.
    """
    pyramid = _build_case_pyramid(create_dataset, case)
    entries = _nodes(pyramid, tmp_path)["/"]["attributes"]["zarr_conventions"]
    by_uuid = {e["uuid"]: e for e in entries}

    for convention in ALL_CONVENTIONS:
        entry = by_uuid[convention.uuid]
        block = _schema(convention)["$defs"]["conventionMetadata"]
        errors = list(jsonschema.Draft7Validator(block).iter_errors(entry))
        assert not errors, f"{convention.name}: " + "; ".join(
            e.message for e in errors[:5]
        )


@pytest.mark.parametrize(
    "case", CONFORMANCE_CASES.values(), ids=CONFORMANCE_CASES.keys()
)
def test_level_groups_carry_proj_and_spatial(create_dataset, case, tmp_path):
    """proj/spatial apply only to direct child arrays, so each level group declares them."""
    pyramid = _build_case_pyramid(create_dataset, case)
    nodes = _nodes(pyramid, tmp_path)
    schemas = [
        jsonschema.Draft7Validator(_schema(c))
        for c in (PROJ_CONVENTION, SPATIAL_CONVENTION)
    ]
    root = nodes["/"]["attributes"]
    for path, node in nodes.items():
        if path == "/":
            continue
        attrs = node["attributes"]
        entry = root["multiscales"]["layout"][int(path)]
        assert attrs["proj:code"] == root["proj:code"]
        assert attrs["spatial:transform"] == entry["spatial:transform"]
        assert attrs["spatial:shape"] == entry["spatial:shape"]
        for schema in schemas:
            assert not list(schema.iter_errors(node)), path


def test_datatree_level_groups_carry_proj(create_dataset):
    pyramid = create_pyramid(create_dataset(), levels=3)
    dt = pyramid.as_datatree()
    for child in dt.children.values():
        assert child.attrs["proj:code"] == pyramid.attrs["proj:code"]
